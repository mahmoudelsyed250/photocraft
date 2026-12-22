//! Three-tier bounded playback frame cache keyed by `(DocId, content_stamp, display_key, w, h)`.
//!
//! Pairs with L0 zero-copy VRAM textures (`GpuCanvas`), holds hot premultiplied RGBA8 frames in an
//! L1 RAM LRU (up to 1 GiB), and spills evicted frames asynchronously to a `flate2`-compressed
//! L2 temp SSD directory (up to 4 GiB on native targets, cleaned on close and exit).

use std::collections::{HashMap, VecDeque};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, mpsc};

use photocraft_doc::DocId;

/// Default memory ceiling for cached playback frames (`1 GiB`).
pub const MAX_PLAYBACK_CACHE_BYTES: usize = 1024 * 1024 * 1024;
/// Default compressed SSD spill ceiling on native targets (`4 GiB`).
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_DISK_CACHE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const MAX_STAMP_MEMO_ENTRIES: usize = 4_096;
const IDLE_PRERENDER_DELAY_SEC: f64 = 2.0;
const IDLE_PRERENDER_MAX_FRAMES: usize = 240;

/// Residency tier of a playback frame for cache lookups and the timeline ruler bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCacheTier {
    None,
    Disk,
    RamGpu,
}

/// Cache lookup key matching a frame's visual content, color display configuration, and dimensions.
pub type PlaybackCacheKey = (DocId, u64, u64, u32, u32);

struct CacheEntry {
    premul_rgba8: Vec<u8>,
    opaque: bool,
    last_use: u64,
}

#[derive(Default)]
struct StampMemo {
    entries: HashMap<(DocId, u64, usize), u64>,
    doc_rev: HashMap<DocId, u64>,
}

impl StampMemo {
    fn get_or_compute(&mut self, doc: &photocraft_doc::Document, revision: u64, frame: usize) -> u64 {
        let prev_rev = self.doc_rev.insert(doc.id, revision);
        if prev_rev.is_some_and(|r| r != revision) {
            self.entries.retain(|k, _| k.0 != doc.id);
        }
        if self.entries.len() > MAX_STAMP_MEMO_ENTRIES {
            self.entries.clear();
        }
        if let Some(&stamp) = self.entries.get(&(doc.id, revision, frame)) {
            return stamp;
        }
        let stamp = doc.content_stamp(frame);
        self.entries.insert((doc.id, revision, frame), stamp);
        stamp
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.doc_rev.clear();
    }

    fn retain_docs(&mut self, keep: impl Fn(DocId) -> bool) {
        self.entries.retain(|k, _| keep(k.0));
        self.doc_rev.retain(|&id, _| keep(id));
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct DiskEntry {
    path: PathBuf,
    disk_bytes: u64,
    last_use: u64,
}

#[cfg(not(target_arch = "wasm32"))]
struct DiskCacheIndex {
    base_dir: PathBuf,
    dir_created: bool,
    max_bytes: u64,
    total_bytes: u64,
    tick: u64,
    clear_gen: u64,
    doc_gen: HashMap<DocId, u64>,
    entries: HashMap<PlaybackCacheKey, DiskEntry>,
}

#[cfg(not(target_arch = "wasm32"))]
impl DiskCacheIndex {
    fn new(base_dir: PathBuf, max_bytes: u64) -> Self {
        Self {
            base_dir,
            dir_created: false,
            max_bytes,
            total_bytes: 0,
            tick: 0,
            clear_gen: 0,
            doc_gen: HashMap::new(),
            entries: HashMap::new(),
        }
    }

    fn gen_of(&self, doc_id: DocId) -> (u64, u64) {
        (self.clear_gen, self.doc_gen.get(&doc_id).copied().unwrap_or(0))
    }

    fn evict_for(&mut self, incoming: u64) {
        while self.total_bytes.saturating_add(incoming) > self.max_bytes {
            let victim = self.entries.iter().min_by_key(|(_, e)| e.last_use).map(|(&k, _)| k);
            let Some(k) = victim else { break };
            if let Some(removed) = self.entries.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.disk_bytes);
                let _ = std::fs::remove_file(&removed.path);
            }
        }
    }

    fn clear_all(&mut self) {
        self.clear_gen = self.clear_gen.wrapping_add(1);
        for (_, e) in self.entries.drain() {
            let _ = std::fs::remove_file(&e.path);
        }
        self.total_bytes = 0;
        self.doc_gen.clear();
        if self.dir_created {
            let _ = std::fs::remove_dir_all(&self.base_dir);
            self.dir_created = false;
        }
    }

    fn retain_docs(&mut self, keep: impl Fn(DocId) -> bool) {
        let mut removed_docs = Vec::new();
        let mut freed = 0u64;
        self.entries.retain(|k, e| {
            if keep(k.0) {
                true
            } else {
                freed = freed.saturating_add(e.disk_bytes);
                removed_docs.push(k.0);
                let _ = std::fs::remove_file(&e.path);
                false
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        for doc_id in removed_docs {
            let g = self.doc_gen.entry(doc_id).or_insert(0);
            *g = g.wrapping_add(1);
        }
        self.doc_gen.retain(|&id, _| keep(id));
    }

    fn clear_doc(&mut self, doc_id: DocId) {
        let g = self.doc_gen.entry(doc_id).or_insert(0);
        *g = g.wrapping_add(1);
        let mut freed = 0u64;
        self.entries.retain(|k, e| {
            if k.0 == doc_id {
                freed = freed.saturating_add(e.disk_bytes);
                let _ = std::fs::remove_file(&e.path);
                false
            } else {
                true
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct DiskWriteMsg {
    key: PlaybackCacheKey,
    premul: Vec<u8>,
    opaque: bool,
    epoch: (u64, u64),
}

#[cfg(not(target_arch = "wasm32"))]
struct DiskSpill {
    index: Arc<Mutex<DiskCacheIndex>>,
    tx: Option<mpsc::SyncSender<DiskWriteMsg>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
fn next_disk_dir() -> PathBuf {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("photocraft-pb-cache-{}-{id}", std::process::id()))
}

#[cfg(not(target_arch = "wasm32"))]
fn disk_entry_path(dir: &Path, key: PlaybackCacheKey) -> PathBuf {
    dir.join(format!("{}_{:016x}_{:016x}_{}x{}.pbc", key.0.0, key.1, key.2, key.3, key.4))
}

#[cfg(not(target_arch = "wasm32"))]
fn write_compressed_entry(index: &Arc<Mutex<DiskCacheIndex>>, msg: DiskWriteMsg) {
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;

    let (base_dir, max_bytes) = {
        let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if idx.gen_of(msg.key.0) != msg.epoch || idx.max_bytes == 0 {
            return;
        }
        if !idx.dir_created {
            if std::fs::create_dir_all(&idx.base_dir).is_err() {
                return;
            }
            idx.dir_created = true;
        }
        (idx.base_dir.clone(), idx.max_bytes)
    };
    let final_path = disk_entry_path(&base_dir, msg.key);
    let tmp_path = final_path.with_extension("pbc.tmp");
    let mut enc = DeflateEncoder::new(Vec::with_capacity(msg.premul.len() / 3 + 16), Compression::fast());
    if enc.write_all(&msg.premul).is_err() {
        return;
    }
    let Ok(compressed) = enc.finish() else { return };
    let total_len = (compressed.len() as u64).saturating_add(1);
    if total_len > max_bytes {
        return;
    }
    let write_res = std::fs::File::create(&tmp_path).and_then(|mut f| {
        f.write_all(&[u8::from(msg.opaque)])?;
        f.write_all(&compressed)
    });
    if write_res.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return;
    }
    let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if idx.gen_of(msg.key.0) != msg.epoch || !idx.dir_created {
        let _ = std::fs::remove_file(&tmp_path);
        return;
    }
    if std::fs::rename(&tmp_path, &final_path).is_err() {
        let _ = std::fs::remove_file(&tmp_path);
        return;
    }
    if let Some(prev) = idx.entries.remove(&msg.key) {
        idx.total_bytes = idx.total_bytes.saturating_sub(prev.disk_bytes);
    }
    idx.evict_for(total_len);
    idx.tick = idx.tick.saturating_add(1);
    let now_tick = idx.tick;
    idx.total_bytes = idx.total_bytes.saturating_add(total_len);
    idx.entries.insert(msg.key, DiskEntry { path: final_path, disk_bytes: total_len, last_use: now_tick });
}

#[cfg(not(target_arch = "wasm32"))]
fn read_compressed_entry(path: &Path, expected_len: usize) -> Option<(Vec<u8>, bool)> {
    use flate2::read::DeflateDecoder;
    use std::io::Read;

    let raw = std::fs::read(path).ok()?;
    let (&flag, payload) = raw.split_first()?;
    let mut dec = DeflateDecoder::new(payload);
    let mut out = Vec::with_capacity(expected_len);
    dec.read_to_end(&mut out).ok()?;
    (out.len() == expected_len).then_some((out, flag != 0))
}

#[cfg(not(target_arch = "wasm32"))]
impl DiskSpill {
    fn new(base_dir: PathBuf, max_bytes: u64) -> Self {
        Self {
            index: Arc::new(Mutex::new(DiskCacheIndex::new(base_dir, max_bytes))),
            tx: None,
            worker: None,
        }
    }

    fn ensure_worker(&mut self) -> Option<&mpsc::SyncSender<DiskWriteMsg>> {
        if self.tx.is_none() {
            let (tx, rx) = mpsc::sync_channel::<DiskWriteMsg>(8);
            let idx = self.index.clone();
            let handle = std::thread::Builder::new().name("pc-pb-disk-cache".into()).spawn(move || {
                while let Ok(msg) = rx.recv() {
                    write_compressed_entry(&idx, msg);
                }
            });
            match handle {
                Ok(h) => {
                    self.tx = Some(tx);
                    self.worker = Some(h);
                }
                Err(_) => return None,
            }
        }
        self.tx.as_ref()
    }

    fn spill(&mut self, key: PlaybackCacheKey, premul: Vec<u8>, opaque: bool) {
        let epoch = {
            let idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if idx.max_bytes == 0 {
                return;
            }
            idx.gen_of(key.0)
        };
        if let Some(tx) = self.ensure_worker() {
            let _ = tx.try_send(DiskWriteMsg { key, premul, opaque, epoch });
        }
    }

    fn contains(&self, key: PlaybackCacheKey) -> bool {
        self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entries.contains_key(&key)
    }

    fn load(&self, key: PlaybackCacheKey) -> Option<(Vec<u8>, bool)> {
        let expected_len = usize::try_from(key.3).ok()?.checked_mul(usize::try_from(key.4).ok()?)?.checked_mul(4)?;
        let path = {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.tick = idx.tick.saturating_add(1);
            let now_tick = idx.tick;
            let entry = idx.entries.get_mut(&key)?;
            entry.last_use = now_tick;
            entry.path.clone()
        };
        let loaded = read_compressed_entry(&path, expected_len);
        if loaded.is_none() {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(removed) = idx.entries.remove(&key) {
                idx.total_bytes = idx.total_bytes.saturating_sub(removed.disk_bytes);
            }
            let _ = std::fs::remove_file(&path);
        }
        loaded
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for DiskSpill {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear_all();
    }
}

/// Bounded L1 RAM LRU (+ optional native L2 compressed SSD spill) frame cache for playback.
pub struct PlaybackCache {
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
    entries: HashMap<PlaybackCacheKey, CacheEntry>,
    stamp_memo: std::sync::Mutex<StampMemo>,
    #[cfg(not(target_arch = "wasm32"))]
    disk: Option<DiskSpill>,
}

impl Default for PlaybackCache {
    fn default() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                max_bytes: MAX_PLAYBACK_CACHE_BYTES,
                total_bytes: 0,
                tick: 0,
                entries: HashMap::new(),
                stamp_memo: Default::default(),
                disk: Some(DiskSpill::new(next_disk_dir(), MAX_DISK_CACHE_BYTES)),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            Self::new(MAX_PLAYBACK_CACHE_BYTES)
        }
    }
}

impl PlaybackCache {
    /// Creates an empty RAM-only playback cache capped at `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            stamp_memo: Default::default(),
            #[cfg(not(target_arch = "wasm32"))]
            disk: None,
        }
    }

    /// Creates a playback cache with an isolated L2 compressed disk spill directory for tests.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn new_with_disk(max_ram_bytes: usize, max_disk_bytes: u64, dir: PathBuf) -> Self {
        Self {
            max_bytes: max_ram_bytes,
            total_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            stamp_memo: Default::default(),
            disk: Some(DiskSpill::new(dir, max_disk_bytes)),
        }
    }

    /// Returns cached `doc.content_stamp(frame)` memoized by `(doc_id, revision, frame)`.
    #[allow(dead_code)]
    pub fn cached_stamp(&mut self, doc: &photocraft_doc::Document, revision: u64, frame: usize) -> u64 {
        self.cached_stamp_shared(doc, revision, frame)
    }

    pub(crate) fn cached_stamp_shared(&self, doc: &photocraft_doc::Document, revision: u64, frame: usize) -> u64 {
        self.stamp_memo
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_or_compute(doc, revision, frame)
    }

    /// Returns the residency tier of `key` without mutating LRU order.
    pub fn tier_of(&self, key: PlaybackCacheKey) -> FrameCacheTier {
        if self.entries.contains_key(&key) {
            return FrameCacheTier::RamGpu;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.disk.as_ref().is_some_and(|d| d.contains(key)) {
            return FrameCacheTier::Disk;
        }
        FrameCacheTier::None
    }

    /// Returns `true` when `key` is resident in either L1 RAM or L2 SSD spill.
    pub fn contains(&self, key: PlaybackCacheKey) -> bool {
        self.tier_of(key) != FrameCacheTier::None
    }

    /// Returns cached `(premultiplied_rgba8, opaque)` for `key` if present, promoting L2 disk hits
    /// back into L1 RAM and refreshing LRU order.
    pub fn get(&mut self, key: PlaybackCacheKey) -> Option<(&[u8], bool)> {
        if self.entries.contains_key(&key) {
            self.tick = self.tick.saturating_add(1);
            let tick = self.tick;
            let entry = self.entries.get_mut(&key)?;
            entry.last_use = tick;
            return Some((&entry.premul_rgba8, entry.opaque));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((bytes, opaque)) = self.disk.as_ref().and_then(|d| d.load(key)) {
            self.insert(key, bytes, opaque);
            return self.entries.get(&key).map(|e| (&e.premul_rgba8[..], e.opaque));
        }
        None
    }

    /// Stores a premultiplied RGBA8 frame under `key`, evicting least-recently-used entries into
    /// the async L2 compressed SSD spill when configured. Frames larger than `max_bytes` are skipped.
    pub fn insert(&mut self, key: PlaybackCacheKey, premul_rgba8: Vec<u8>, opaque: bool) {
        let len = premul_rgba8.len();
        if len == 0 || len > self.max_bytes {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.premul_rgba8.len());
        }
        while self.total_bytes.saturating_add(len) > self.max_bytes {
            let Some(oldest_key) = self.entries.iter().min_by_key(|(_, e)| e.last_use).map(|(k, _)| *k) else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest_key) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.premul_rgba8.len());
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(disk) = self.disk.as_mut() {
                    disk.spill(oldest_key, evicted.premul_rgba8, evicted.opaque);
                }
            }
        }
        self.tick = self.tick.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(len);
        self.entries.insert(
            key,
            CacheEntry {
                premul_rgba8,
                opaque,
                last_use: self.tick,
            },
        );
    }

    /// Removes every cached frame across L1 RAM and L2 SSD spill.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.stamp_memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk) = self.disk.as_ref() {
            disk.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear_all();
        }
    }

    /// Removes cached frames belonging to `doc_id` from L1 RAM and L2 SSD spill.
    #[allow(dead_code)]
    pub fn clear_doc(&mut self, doc_id: DocId) {
        let mut freed = 0usize;
        self.entries.retain(|k, v| {
            if k.0 == doc_id {
                freed = freed.saturating_add(v.premul_rgba8.len());
                false
            } else {
                true
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        self.stamp_memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain_docs(|d| d != doc_id);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk) = self.disk.as_ref() {
            disk.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear_doc(doc_id);
        }
    }

    /// Retains cached frames only for open documents where `keep(doc_id)` returns `true`.
    pub fn retain_docs(&mut self, keep: impl Fn(DocId) -> bool) {
        let mut freed = 0usize;
        self.entries.retain(|k, v| {
            if keep(k.0) {
                true
            } else {
                freed = freed.saturating_add(v.premul_rgba8.len());
                false
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        self.stamp_memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain_docs(&keep);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk) = self.disk.as_ref() {
            disk.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain_docs(keep);
        }
    }

    /// Total cached byte size resident in L1 RAM.
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of cached entries resident in L1 RAM.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when L1 RAM is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Converts an `egui::ColorImage` into raw premultiplied RGBA8 bytes.
pub(crate) fn color_image_to_premul_rgba8(img: &egui::ColorImage) -> Vec<u8> {
    let mut out = Vec::with_capacity(img.pixels.len().saturating_mul(4));
    for c in &img.pixels {
        out.extend_from_slice(&c.to_array());
    }
    out
}

fn linked_key_mix(doc: &photocraft_doc::Document) -> u64 {
    if photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        u64::from(photocraft_engine::linked_seq_cache::preview_divisor()).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    } else {
        0
    }
}

fn ink_preview_key_for_doc(doc: &photocraft_doc::Document) -> u64 {
    if doc.mode == photocraft_color::ColorMode::Multichannel {
        u64::from(photocraft_compose::multichannel::spot_dot_gain().to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15) | (1 << 62)
    } else {
        0
    }
}

/// Returns target composite/cache dimensions for playback, scaled by the active linked-sequence
/// preview divisor only while playback is active on documents with linked video layers.
pub(crate) fn linked_playback_target_size(doc: &photocraft_doc::Document, base_w: u32, base_h: u32, playing: bool) -> (u32, u32) {
    if playing && photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        let div = u32::from(photocraft_engine::linked_seq_cache::preview_divisor());
        if div > 1 {
            return (base_w.div_ceil(div).max(1), base_h.div_ceil(div).max(1));
        }
    }
    (base_w.max(1), base_h.max(1))
}

/// Returns `true` when `doc` uses frame-based timeline animation features eligible for `PlaybackCache`.
pub(crate) fn doc_uses_playback_cache(doc: &photocraft_doc::Document) -> bool {
    doc.has_video_layers() || doc.has_active_anim_fx() || doc.has_active_anim_motion() || doc.has_active_anim_puppet()
}

struct FrameCacheQueryCtx {
    uses_cache: bool,
    linked_mix: u64,
    gpu_disp_key: Option<u64>,
    gpu_size: (u32, u32),
    cpu_disp_key: u64,
    cpu_size: (u32, u32),
    camera_view_active: bool,
}

impl FrameCacheQueryCtx {
    fn for_doc(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document) -> Self {
        let uses_cache = doc_uses_playback_cache(doc);
        let playing = app.ui.timeline.playing;
        let linked_mix = linked_key_mix(doc);
        let (display, cpu_display_key) = super::canvas_display(app, doc, None);
        let gpu_disp_key = app.gpu.as_ref().map(|_| {
            let k = display.as_deref().map_or(0, |d| d.texture_key) ^ ink_preview_key_for_doc(doc);
            (k ^ (1u64 << 63)) ^ linked_mix
        });
        let gpu_size = linked_playback_target_size(doc, doc.size.width, doc.size.height, playing);
        let (base_w, base_h) = if playing && photocraft_engine::video_cmds::doc_has_linked_video(doc) {
            let factor = doc.size.width.max(doc.size.height).div_ceil(super::MAX_TEXTURE.max(1)).max(1);
            ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1))
        } else {
            app.canvases
                .get(&super::cache_key(doc.id, None))
                .and_then(|c| c.texture.as_ref())
                .map(|t| t.size())
                .map_or_else(
                    || {
                        let factor = doc.size.width.max(doc.size.height).div_ceil(super::MAX_TEXTURE.max(1)).max(1);
                        ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1))
                    },
                    |[tw, th]| (tw as u32, th as u32),
                )
        };
        let cpu_size = linked_playback_target_size(doc, base_w, base_h, playing);
        Self {
            uses_cache,
            linked_mix,
            gpu_disp_key,
            gpu_size,
            cpu_disp_key: cpu_display_key ^ linked_mix,
            cpu_size,
            camera_view_active: app.ui.timeline.camera_view_active,
        }
    }

    fn tier_at(&self, app: &crate::PhotocraftApp, doc: &photocraft_doc::Document, revision: u64, frame: usize) -> FrameCacheTier {
        if self.uses_cache {
            let stamp = app.playback_cache.cached_stamp_shared(doc, revision, frame);
            let mut best = FrameCacheTier::None;
            if let Some(gpu_disp) = self.gpu_disp_key {
                let (gw, gh) = self.gpu_size;
                if app
                    .gpu
                    .as_ref()
                    .is_some_and(|g| g.has_cached_canvas_frame((doc.id.0, stamp, gpu_disp, [gw, gh])))
                {
                    return FrameCacheTier::RamGpu;
                }
                let tier = app.playback_cache.tier_of((doc.id, stamp, gpu_disp, gw, gh));
                if tier == FrameCacheTier::RamGpu {
                    return tier;
                }
                if tier == FrameCacheTier::Disk {
                    best = FrameCacheTier::Disk;
                }
            }
            let _ = self.linked_mix;
            let cpu_tier = app
                .playback_cache
                .tier_of((doc.id, stamp, self.cpu_disp_key, self.cpu_size.0, self.cpu_size.1));
            if cpu_tier == FrameCacheTier::RamGpu {
                return cpu_tier;
            }
            if cpu_tier == FrameCacheTier::Disk {
                best = FrameCacheTier::Disk;
            }
            if best != FrameCacheTier::None {
                return best;
            }
        }
        if self.camera_view_active && super::camera_overlay::is_camera_frame_cached(app, doc, frame) {
            return FrameCacheTier::RamGpu;
        }
        FrameCacheTier::None
    }
}

/// Unified three-tier cache query checking L0 VRAM, L1 RAM, L2 SSD spill, and camera preview cache.
#[allow(dead_code)]
pub(crate) fn frame_cache_tier(
    app: &mut crate::PhotocraftApp,
    doc: &photocraft_doc::Document,
    revision: u64,
    frame: usize,
) -> FrameCacheTier {
    frame_cache_tier_ref(app, doc, revision, frame)
}

pub(crate) fn frame_cache_tier_ref(
    app: &crate::PhotocraftApp,
    doc: &photocraft_doc::Document,
    revision: u64,
    frame: usize,
) -> FrameCacheTier {
    let q = FrameCacheQueryCtx::for_doc(app, doc);
    q.tier_at(app, doc, revision, frame)
}

/// Collects coalesced cache-bar runs for the visible ruler frame range in O(visible pixels).
pub(crate) fn collect_ruler_cache_runs(
    app: &crate::PhotocraftApp,
    doc: &photocraft_doc::Document,
    revision: u64,
    first_vis: usize,
    last_vis: usize,
    p: f32,
) -> Vec<crate::panels::timeline_ruler::CacheBarRun> {
    let q = FrameCacheQueryCtx::for_doc(app, doc);
    crate::panels::timeline_ruler::collect_cache_bar_runs(first_vis, last_vis, p, |f| q.tier_at(app, doc, revision, f))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreRenderMode {
    Idle,
    WorkArea,
}

struct PreRenderJob {
    mode: PreRenderMode,
    doc_id: DocId,
    revision: u64,
    queue: VecDeque<usize>,
    done: usize,
    total: usize,
    is_gpu: bool,
    encode_srgb: bool,
    gpu_disp_key: u64,
    size: [u32; 2],
    #[cfg(not(target_arch = "wasm32"))]
    cpu_rx: Option<mpsc::Receiver<(PlaybackCacheKey, Vec<u8>, bool)>>,
    #[cfg(not(target_arch = "wasm32"))]
    cpu_cancel: Option<Arc<AtomicBool>>,
}

/// Background idle and explicit Work Area pre-render coordinator.
#[derive(Default)]
pub(crate) struct PlaybackPreRender {
    job: Option<PreRenderJob>,
    idle_cooldown_until: f64,
}

fn work_area_frame_order(work_start: usize, work_end: usize, cur: usize, cap: usize) -> Vec<usize> {
    if work_start >= work_end {
        return Vec::new();
    }
    let anchor = cur.clamp(work_start, work_end - 1);
    let mut order = Vec::with_capacity((work_end - work_start).min(cap));
    for f in anchor..work_end {
        order.push(f);
        if order.len() >= cap {
            return order;
        }
    }
    for f in work_start..anchor {
        order.push(f);
        if order.len() >= cap {
            return order;
        }
    }
    order
}

impl PlaybackPreRender {
    pub(crate) fn is_idle_running(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.mode == PreRenderMode::Idle)
    }

    pub(crate) fn is_work_area_running(&self) -> Option<(usize, usize)> {
        self.job
            .as_ref()
            .filter(|j| j.mode == PreRenderMode::WorkArea)
            .map(|j| (j.done.min(j.total), j.total))
    }

    pub(crate) fn cancel(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(job) = self.job.take() {
            if let Some(flag) = job.cpu_cancel {
                flag.store(true, Ordering::Release);
            }
            drop(job.cpu_rx);
            return;
        }
        self.job = None;
    }

    pub(crate) fn start_work_area(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context) {
        self.start_mode(app, ctx, PreRenderMode::WorkArea, usize::MAX);
    }

    fn start_mode(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context, mode: PreRenderMode, cap: usize) {
        self.cancel();
        let Some((doc, revision)) = app.session.active().map(|st| (st.doc.clone(), st.revision)) else {
            return;
        };
        if !doc_uses_playback_cache(&doc) {
            return;
        }
        let Some(tl) = doc.timeline.as_ref() else {
            return;
        };
        let len = tl.duration.max(1);
        let ws = tl.work_start.min(len - 1);
        let we = tl.work_end.clamp(ws + 1, len);
        let ordered = work_area_frame_order(ws, we, tl.current, we - ws);

        let (display, cpu_display_key) = super::canvas_display(app, &doc, None);
        let encode_srgb = display.as_deref().is_some_and(|d| d.encode_srgb);
        let linked_mix = linked_key_mix(&doc);
        let gpu_disp_raw = display.as_deref().map_or(0, |d| d.texture_key) ^ ink_preview_key_for_doc(&doc);
        let gpu_disp_key = (gpu_disp_raw ^ (1u64 << 63)) ^ linked_mix;

        let is_gpu = app.gpu.as_ref().is_some_and(|g| {
            g.is_anim_gpu_ready()
                && g.supports_anim_gpu(&doc)
                && g.format_for(doc.depth, [doc.size.width, doc.size.height]) == eframe::wgpu::TextureFormat::Rgba8Unorm
                && u64::from(doc.size.width).saturating_mul(u64::from(doc.size.height)) <= 9_000_000
        });
        let (target_w, target_h, disp_key) = if is_gpu {
            (doc.size.width.max(1), doc.size.height.max(1), gpu_disp_key)
        } else {
            let factor = doc.size.width.max(doc.size.height).div_ceil(super::MAX_TEXTURE.max(1)).max(1);
            let (bw, bh) = ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1));
            (bw, bh, cpu_display_key ^ linked_mix)
        };

        let mut uncached: VecDeque<usize> = VecDeque::new();
        for f in ordered {
            let stamp = app.playback_cache.cached_stamp_shared(&doc, revision, f);
            let in_l0 = is_gpu
                && app
                    .gpu
                    .as_ref()
                    .is_some_and(|g| g.has_cached_canvas_frame((doc.id.0, stamp, disp_key, [target_w, target_h])));
            let in_l1_l2 = app.playback_cache.contains((doc.id, stamp, disp_key, target_w, target_h));
            if !in_l0 && !in_l1_l2 {
                uncached.push_back(f);
                if uncached.len() >= cap {
                    break;
                }
            }
        }
        if uncached.is_empty() {
            return;
        }
        let total = uncached.len();

        #[cfg(not(target_arch = "wasm32"))]
        let (cpu_rx, cpu_cancel) = if !is_gpu {
            let cancel = Arc::new(AtomicBool::new(false));
            let cancel_w = cancel.clone();
            let (tx, rx) = mpsc::channel();
            let frames: Vec<(usize, u64)> = uncached
                .iter()
                .map(|&f| (f, app.playback_cache.cached_stamp_shared(&doc, revision, f)))
                .collect();
            let doc_w = doc.clone();
            let disp_w = display.clone();
            let doc_id = doc.id;
            let spawned = std::thread::Builder::new().name("pc-pb-prerender".into()).spawn(move || {
                for (f, stamp) in frames {
                    if cancel_w.load(Ordering::Acquire) {
                        break;
                    }
                    let buf = photocraft_compose::render_reduced_at_frame(&doc_w, target_w, target_h, f);
                    let encoded = match disp_w.as_deref() {
                        Some(d) => d.texture_buffer(&buf),
                        None => std::borrow::Cow::Borrowed(&buf),
                    };
                    let premul = crate::gpu_canvas::premultiply_rgba8(&encoded.px);
                    let opaque = encoded.px.iter().all(|p| p[3] >= 0.999);
                    let key = (doc_id, stamp, disp_key, target_w, target_h);
                    if tx.send((key, premul, opaque)).is_err() {
                        break;
                    }
                }
            });
            if spawned.is_err() {
                return;
            }
            (Some(rx), Some(cancel))
        } else {
            (None, None)
        };

        self.job = Some(PreRenderJob {
            mode,
            doc_id: doc.id,
            revision,
            queue: uncached,
            done: 0,
            total,
            is_gpu,
            encode_srgb,
            gpu_disp_key: disp_key,
            size: [target_w, target_h],
            #[cfg(not(target_arch = "wasm32"))]
            cpu_rx,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_cancel,
        });
        ctx.request_repaint();
    }

    pub(crate) fn tick(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context, now: f64) {
        if let Some((doc_id, revision)) = self.job.as_ref().map(|j| (j.doc_id, j.revision)) {
            let still_valid = app.session.active().is_some_and(|st| st.doc.id == doc_id && st.revision == revision);
            if !still_valid {
                self.cancel();
                return;
            }
            let is_gpu = self.job.as_ref().is_some_and(|j| j.is_gpu);
            if is_gpu {
                self.tick_gpu(app, ctx);
            } else {
                self.tick_cpu(app, ctx);
            }
            return;
        }
        if !app.background_jobs || app.ui.timeline.playing || now < self.idle_cooldown_until {
            return;
        }
        if app.session.active().is_none_or(|st| !doc_uses_playback_cache(&st.doc) || st.doc.timeline.is_none()) {
            return;
        }
        if now - app.last_user_activity_time >= IDLE_PRERENDER_DELAY_SEC {
            self.start_mode(app, ctx, PreRenderMode::Idle, IDLE_PRERENDER_MAX_FRAMES);
            if self.job.is_none() {
                self.idle_cooldown_until = now + IDLE_PRERENDER_DELAY_SEC;
            }
        } else {
            let wait = (IDLE_PRERENDER_DELAY_SEC - (now - app.last_user_activity_time)).clamp(0.05, IDLE_PRERENDER_DELAY_SEC);
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(wait));
        }
    }

    fn tick_gpu(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context) {
        let Some(gpu) = app.gpu.clone() else {
            self.cancel();
            return;
        };
        let Some(job) = self.job.as_mut() else { return };
        let is_idle = job.mode == PreRenderMode::Idle;
        if is_idle && app.perf.ui_ms >= 12.0 {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
            return;
        }
        let Some(doc) = app.session.active().map(|st| st.doc.clone()) else {
            self.cancel();
            return;
        };
        let mut rendered_one = false;
        while let Some(frame) = job.queue.pop_front() {
            let stamp = app.playback_cache.cached_stamp_shared(&doc, job.revision, frame);
            let l0_key = (job.doc_id.0, stamp, job.gpu_disp_key, job.size);
            if gpu.has_cached_canvas_frame(l0_key) {
                job.done += 1;
                continue;
            }
            match gpu.render_anim_frame_to_cache(&doc, frame, job.encode_srgb, false, l0_key) {
                Ok(true) => {
                    job.done += 1;
                    rendered_one = true;
                    break;
                }
                Ok(false) | Err(_) => {
                    self.cancel();
                    return;
                }
            }
        }
        if job.queue.is_empty() {
            self.job = None;
            return;
        }
        if is_idle && rendered_one {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
        } else {
            ctx.request_repaint();
        }
    }

    fn tick_cpu(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut finished = false;
            let mut is_idle = false;
            if let Some(job) = self.job.as_mut() {
                is_idle = job.mode == PreRenderMode::Idle;
                if let Some(rx) = job.cpu_rx.as_ref() {
                    loop {
                        match rx.try_recv() {
                            Ok((k, premul, opaque)) => {
                                app.playback_cache.insert(k, premul, opaque);
                                job.done = job.done.saturating_add(1);
                            }
                            Err(mpsc::TryRecvError::Empty) => break,
                            Err(mpsc::TryRecvError::Disconnected) => {
                                finished = true;
                                break;
                            }
                        }
                    }
                } else {
                    finished = true;
                }
            }
            if finished {
                self.job = None;
            } else if is_idle {
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            } else {
                ctx.request_repaint();
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (app, ctx);
            self.job = None;
        }
    }
}

/// Immediate O(1) check whether `frame` of `doc` is already composited in `app.playback_cache`.
pub(crate) fn is_frame_in_playback_cache(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document, frame: usize) -> bool {
    if !doc_uses_playback_cache(doc) {
        return false;
    }
    let playing = app.ui.timeline.playing;
    let stamp = doc.content_stamp(frame);
    let linked_mix = linked_key_mix(doc);
    let (display, cpu_display_key) = super::canvas_display(app, doc, None);
    if app.gpu.is_some() {
        let gpu_display_key = display.as_deref().map_or(0, |d| d.texture_key) ^ ink_preview_key_for_doc(doc);
        let (gw, gh) = linked_playback_target_size(doc, doc.size.width, doc.size.height, playing);
        let gpu_key = (doc.id, stamp, (gpu_display_key ^ (1u64 << 63)) ^ linked_mix, gw, gh);
        if app.playback_cache.contains(gpu_key) {
            return true;
        }
    }
    let (base_w, base_h) = if playing && photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        let factor = doc.size.width.max(doc.size.height).div_ceil(super::MAX_TEXTURE.max(1)).max(1);
        ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1))
    } else {
        app.canvases
            .get(&super::cache_key(doc.id, None))
            .and_then(|c| c.texture.as_ref())
            .map(|t| t.size())
            .map_or_else(
                || {
                    let factor = doc.size.width.max(doc.size.height).div_ceil(super::MAX_TEXTURE.max(1)).max(1);
                    ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1))
                },
                |[tw, th]| (tw as u32, th as u32),
            )
    };
    let (w, h) = linked_playback_target_size(doc, base_w, base_h, playing);
    let cpu_key = (doc.id, stamp, cpu_display_key ^ linked_mix, w, h);
    app.playback_cache.contains(cpu_key)
}

/// Rebuilds an `egui::ColorImage` from raw premultiplied RGBA8 bytes without extra allocation passes.
pub(crate) fn premul_rgba8_to_color_image(w: u32, h: u32, premul: &[u8]) -> Option<egui::ColorImage> {
    let count = usize::try_from(w).ok()?.checked_mul(usize::try_from(h).ok()?)?;
    if premul.len() != count.checked_mul(4)? {
        return None;
    }
    let mut pixels = Vec::with_capacity(count);
    for &[r, g, b, a] in premul.as_chunks::<4>().0 {
        pixels.push(egui::Color32::from_rgba_premultiplied(r, g, b, a));
    }
    Some(egui::ColorImage::new([w as usize, h as usize], pixels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::{ColorMode, Document, FrameOverride, Layer, PixelFormat, SampleType, Size, Surface, VideoData};

    #[test]
    fn playback_cache_evicts_lru_within_budget() {
        let mut cache = PlaybackCache::new(10);
        let doc = DocId(1);
        cache.insert((doc, 1, 0, 1, 1), vec![1; 4], true);
        cache.insert((doc, 2, 0, 1, 1), vec![2; 4], true);
        // Touch entry 1 so entry 2 becomes least recently used.
        assert!(cache.get((doc, 1, 0, 1, 1)).is_some());
        cache.insert((doc, 3, 0, 1, 1), vec![3; 4], false);

        assert_eq!(cache.total_bytes(), 8);
        assert!(cache.get((doc, 1, 0, 1, 1)).is_some());
        assert!(cache.get((doc, 3, 0, 1, 1)).is_some());
        assert!(cache.get((doc, 2, 0, 1, 1)).is_none(), "LRU entry 2 should be evicted");
    }

    #[test]
    fn content_stamp_invalidates_only_when_visible_pixels_change() {
        let mut doc = Document::new("anim", Size::new(4, 4), ColorMode::Rgb, SampleType::U8);
        let bg = Layer::raster("Background", PixelFormat::RGBA8);
        doc.layers.push(bg);
        let mut anim = Layer::raster("Anim", PixelFormat::RGBA8);
        let mut s0 = Surface::new(PixelFormat::RGBA8);
        s0.write_pixel(0, 0, &[1.0, 0.0, 0.0, 1.0]);
        let mut v = VideoData::new(vec![s0], 12.0);
        v.extend_hold_by(0, 2);
        v.overrides.set(1, FrameOverride { opacity: Some(0.5), ..Default::default() });
        anim.video = Some(v);
        doc.layers.push(anim);

        let k0 = (doc.id, doc.content_stamp(0), 0, 4, 4);
        let k2 = (doc.id, doc.content_stamp(2), 0, 4, 4);
        let k1 = (doc.id, doc.content_stamp(1), 0, 4, 4);
        // Frames 0 and 2 hold identical drawing & overrides, while frame 1 differs.
        assert_eq!(k0, k2);
        assert_ne!(k0, k1);

        let mut cache = PlaybackCache::default();
        cache.insert(k0, vec![255; 64], true);
        assert!(cache.get(k2).is_some(), "held frame 2 reuses frame 0 cache key");

        // Modifying static Background invalidates the stamp immediately.
        doc.layers[0].surface_mut().expect("bg").write_pixel(1, 1, &[0.0, 0.0, 1.0, 1.0]);
        let k0_after = (doc.id, doc.content_stamp(0), 0, 4, 4);
        assert!(cache.get(k0_after).is_none());
    }

    static PREVIEW_QUALITY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn make_linked_video_doc(width: u32, height: u32) -> Document {
        let mut doc = Document::new("linked", Size::new(width, height), ColorMode::Rgb, SampleType::U8);
        let mut layer = Layer::raster("LinkedSeq", PixelFormat::RGBA8);
        let mut video = VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0);
        video.linked = Some(std::sync::Arc::new(photocraft_doc::LinkedSequence {
            files: vec!["frame_0001.png".to_string()],
            ..Default::default()
        }));
        layer.video = Some(video);
        doc.layers.push(layer);
        doc
    }

    #[test]
    fn linked_playback_target_size_scales_for_half_and_quarter_only_while_playing() {
        let _guard = PREVIEW_QUALITY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let doc = make_linked_video_doc(1920, 1080);

        photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Half);
        assert_eq!(linked_playback_target_size(&doc, 1920, 1080, false), (1920, 1080));
        assert_eq!(linked_playback_target_size(&doc, 1920, 1080, true), (960, 540));

        photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Quarter);
        assert_eq!(linked_playback_target_size(&doc, 1920, 1080, false), (1920, 1080));
        assert_eq!(linked_playback_target_size(&doc, 1920, 1080, true), (480, 270));

        photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Full);
    }

    #[test]
    fn is_frame_in_playback_cache_matches_reduced_size_keys_during_playback() {
        let _guard = PREVIEW_QUALITY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let doc = make_linked_video_doc(640, 360);
        app.ui.timeline.playing = true;

        photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Half);
        let (_, cpu_display_key) = super::super::canvas_display(&app, &doc, None);
        let key = (doc.id, doc.content_stamp(0), cpu_display_key ^ linked_key_mix(&doc), 320, 180);
        app.playback_cache.insert(key, vec![255; 320 * 180 * 4], true);

        assert!(is_frame_in_playback_cache(&app, &doc, 0));

        photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Full);
        assert!(!is_frame_in_playback_cache(&app, &doc, 0));
    }

    #[test]
    fn playback_cache_recognizes_static_layer_with_active_anim_fx() {
        use photocraft_doc::{AnimFxWave, LayerAnimFx, Timeline};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("static-anim-fx", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 48, current: 0, work_start: 0, work_end: 48, ..Default::default() });
        let mut layer = Layer::raster("StaticFx", PixelFormat::RGBA8);
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        doc.layers.push(layer);
        assert!(!doc.has_video_layers());
        assert!(doc.has_active_anim_fx());

        let (_, cpu_display_key) = super::super::canvas_display(&app, &doc, None);
        let key = (doc.id, doc.content_stamp(3), cpu_display_key, 64, 64);
        app.playback_cache.insert(key, vec![255; 64 * 64 * 4], true);

        assert!(is_frame_in_playback_cache(&app, &doc, 3));
        assert!(!is_frame_in_playback_cache(&app, &doc, 4));
    }

    #[test]
    fn playback_cache_recognizes_static_layer_with_active_anim_motion() {
        use photocraft_doc::{AnimChannelId, CameraInterp, LayerMotion, ScalarKey, Timeline};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("static-anim-motion", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 48, current: 0, work_start: 0, work_end: 48, ..Default::default() });
        let mut layer = Layer::raster("StaticMotion", PixelFormat::RGBA8);
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 10, value: 30.0, interp: CameraInterp::Linear, breakdown: false });
        layer.anim_motion = Some(Box::new(motion));
        doc.layers.push(layer);
        assert!(!doc.has_video_layers());
        assert!(!doc.has_active_anim_fx());
        assert!(doc.has_active_anim_motion());

        let (_, cpu_display_key) = super::super::canvas_display(&app, &doc, None);
        let key = (doc.id, doc.content_stamp(2), cpu_display_key, 64, 64);
        app.playback_cache.insert(key, vec![255; 64 * 64 * 4], true);

        assert!(is_frame_in_playback_cache(&app, &doc, 2));
        assert!(!is_frame_in_playback_cache(&app, &doc, 5));
    }

    #[test]
    fn playback_cache_recognizes_static_layer_with_active_anim_puppet() {
        use photocraft_doc::puppet::MAX_PUPPET_COORD_PX;
        use photocraft_doc::{CameraInterp, LayerPuppet, ScalarKey, Timeline};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("static-anim-puppet", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 48, current: 0, work_start: 0, work_end: 48, ..Default::default() });
        let mut layer = Layer::raster("StaticPuppet", PixelFormat::RGBA8);
        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([16.0, 32.0], Some("Root".into())).expect("root");
        let tip = rig.add_pin([48.0, 32.0], Some("Tip".into())).expect("tip");
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 10, value: -16.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        layer.anim_puppet = Some(Box::new(rig));
        doc.layers.push(layer);

        assert!(!doc.has_video_layers());
        assert!(!doc.has_active_anim_fx());
        assert!(!doc.has_active_anim_motion());
        assert!(doc.has_active_anim_puppet());
        assert!(doc_uses_playback_cache(&doc));

        let (_, cpu_display_key) = super::super::canvas_display(&app, &doc, None);
        let key = (doc.id, doc.content_stamp(2), cpu_display_key, 64, 64);
        app.playback_cache.insert(key, vec![255; 64 * 64 * 4], true);

        assert!(is_frame_in_playback_cache(&app, &doc, 2));
        assert!(!is_frame_in_playback_cache(&app, &doc, 5));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn playback_cache_spills_evicted_frames_compressed_to_disk_and_promotes_on_hit() {
        let dir = tempfile::tempdir().expect("tempdir");
        let doc1 = DocId(41);
        let doc2 = DocId(42);
        let k1 = (doc1, 100, 7, 4, 4);
        let k2 = (doc2, 200, 7, 4, 4);
        let p1: Vec<u8> = (0u8..64).collect();
        let p2: Vec<u8> = (64u8..128).collect();

        let mut cache = PlaybackCache::new_with_disk(64, 1 << 20, dir.path().to_path_buf());
        cache.insert(k1, p1.clone(), false);
        assert_eq!(cache.tier_of(k1), FrameCacheTier::RamGpu);

        // Inserting k2 evicts k1 from the 1-frame RAM LRU and spills it compressed to disk.
        cache.insert(k2, p2.clone(), true);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while cache.tier_of(k1) != FrameCacheTier::Disk && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(cache.tier_of(k1), FrameCacheTier::Disk);
        assert_eq!(cache.tier_of(k2), FrameCacheTier::RamGpu);

        // Reading k1 promotes it back into L1 RAM with exact bytes and opaque flag.
        let (got, opaque) = cache.get(k1).expect("disk hit must promote k1");
        assert_eq!(got, p1.as_slice());
        assert!(!opaque);
        assert_eq!(cache.tier_of(k1), FrameCacheTier::RamGpu);

        // Evict k1 again so disk holds doc1, then verify clear_doc removes its .pbc file.
        cache.insert(k2, p2, true);
        let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while cache.tier_of(k1) != FrameCacheTier::Disk && std::time::Instant::now() < deadline2 {
            std::thread::yield_now();
        }
        cache.clear_doc(doc1);
        assert_eq!(cache.tier_of(k1), FrameCacheTier::None);
        drop(cache);
        assert!(!dir.path().exists(), "Drop must clean up the L2 spill directory");
    }

    #[test]
    fn work_area_prerender_cancels_cleanly_without_moving_playhead() {
        use photocraft_doc::{AnimFxWave, LayerAnimFx, Timeline};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("prerender-cancel", Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 10, current: 3, work_start: 1, work_end: 8, ..Default::default() });
        let mut layer = Layer::raster("Fx", PixelFormat::RGBA8);
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        doc.layers.push(layer);
        app.session.open_document(doc, None);

        let ctx = egui::Context::default();
        let mut prerender = PlaybackPreRender::default();
        prerender.start_work_area(&mut app, &ctx);
        assert!(prerender.is_work_area_running().is_some());
        prerender.cancel();
        assert_eq!(prerender.is_work_area_running(), None);
        assert!(!prerender.is_idle_running());
        assert_eq!(app.session.active().and_then(|s| s.doc.timeline.as_ref()).map(|t| t.current), Some(3));
    }
}
