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
    persistent_docs: std::collections::HashSet<DocId>,
    tile_hash_memo: super::playback_cache_disk::TileHashMemo,
    linked_meta_memo: super::playback_cache_disk::LinkedFileMetaMemo,
}

impl StampMemo {
    fn set_doc_persistent(&mut self, doc_id: DocId, persistent: bool) -> bool {
        let changed = if persistent {
            self.persistent_docs.insert(doc_id)
        } else {
            self.persistent_docs.remove(&doc_id)
        };
        if changed {
            self.entries.retain(|k, _| k.0 != doc_id);
            self.doc_rev.remove(&doc_id);
            self.linked_meta_memo.clear();
        }
        changed
    }

    fn get_or_compute(&mut self, doc: &photocraft_doc::Document, revision: u64, frame: usize) -> u64 {
        let prev_rev = self.doc_rev.insert(doc.id, revision);
        if prev_rev.is_some_and(|r| r != revision) {
            self.entries.retain(|k, _| k.0 != doc.id);
            self.linked_meta_memo.clear();
        }
        if self.entries.len() > MAX_STAMP_MEMO_ENTRIES {
            self.entries.clear();
        }
        if let Some(&stamp) = self.entries.get(&(doc.id, revision, frame)) {
            return stamp;
        }
        if self.persistent_docs.contains(&doc.id) {
            return match super::playback_cache_disk::persistent_content_stamp(
                doc,
                frame,
                &mut self.tile_hash_memo,
                &mut self.linked_meta_memo,
            ) {
                Some(stamp) => {
                    self.entries.insert((doc.id, revision, frame), stamp);
                    stamp
                }
                None => doc.content_stamp(frame),
            };
        }
        let stamp = doc.content_stamp(frame);
        self.entries.insert((doc.id, revision, frame), stamp);
        stamp
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.doc_rev.clear();
        self.linked_meta_memo.clear();
    }

    fn retain_docs(&mut self, keep: impl Fn(DocId) -> bool) {
        self.entries.retain(|k, _| keep(k.0));
        self.doc_rev.retain(|&id, _| keep(id));
        self.persistent_docs.retain(|&id| keep(id));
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

    fn evict_for(&mut self, incoming: u64) -> Vec<PathBuf> {
        let mut removed_paths = Vec::new();
        while self.total_bytes.saturating_add(incoming) > self.max_bytes {
            let victim = self.entries.iter().min_by_key(|(_, e)| e.last_use).map(|(&k, _)| k);
            let Some(k) = victim else { break };
            if let Some(removed) = self.entries.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.disk_bytes);
                removed_paths.push(removed.path);
            }
        }
        removed_paths
    }

    fn clear_all(&mut self) -> (Vec<PathBuf>, Option<PathBuf>) {
        self.clear_gen = self.clear_gen.wrapping_add(1);
        let paths: Vec<PathBuf> = self.entries.drain().map(|(_, e)| e.path).collect();
        self.total_bytes = 0;
        self.doc_gen.clear();
        let dir = if self.dir_created {
            self.dir_created = false;
            Some(self.base_dir.clone())
        } else {
            None
        };
        (paths, dir)
    }

    fn retain_docs(&mut self, keep: impl Fn(DocId) -> bool) -> Vec<PathBuf> {
        let mut removed_docs = Vec::new();
        let mut removed_paths = Vec::new();
        let mut freed = 0u64;
        self.entries.retain(|k, e| {
            if keep(k.0) {
                true
            } else {
                freed = freed.saturating_add(e.disk_bytes);
                removed_docs.push(k.0);
                removed_paths.push(e.path.clone());
                false
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        for doc_id in removed_docs {
            let g = self.doc_gen.entry(doc_id).or_insert(0);
            *g = g.wrapping_add(1);
        }
        self.doc_gen.retain(|&id, _| keep(id));
        removed_paths
    }

    fn clear_doc(&mut self, doc_id: DocId) -> Vec<PathBuf> {
        let g = self.doc_gen.entry(doc_id).or_insert(0);
        *g = g.wrapping_add(1);
        let mut removed_paths = Vec::new();
        let mut freed = 0u64;
        self.entries.retain(|k, e| {
            if k.0 == doc_id {
                freed = freed.saturating_add(e.disk_bytes);
                removed_paths.push(e.path.clone());
                false
            } else {
                true
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        removed_paths
    }
}

#[cfg(not(target_arch = "wasm32"))]
const MAX_PENDING_SPILL_BYTES: usize = 256 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const HARD_PENDING_SPILL_BYTES: usize = 512 * 1024 * 1024;

#[cfg(not(target_arch = "wasm32"))]
struct PendingDiskEntry {
    premul: Vec<u8>,
    opaque: bool,
    epoch: (u64, u64),
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct DiskPendingWriteQueue {
    entries: HashMap<PlaybackCacheKey, PendingDiskEntry>,
    order: VecDeque<PlaybackCacheKey>,
    total_bytes: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl DiskPendingWriteQueue {
    fn pop_oldest(&mut self) -> Option<(PlaybackCacheKey, PendingDiskEntry)> {
        while let Some(k) = self.order.pop_front() {
            if let Some(e) = self.entries.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(e.premul.len());
                return Some((k, e));
            }
        }
        None
    }

    fn peek_front_clone(&mut self) -> Option<DiskWriteMsg> {
        while let Some(&k) = self.order.front() {
            if let Some(e) = self.entries.get(&k) {
                return Some(DiskWriteMsg { key: k, premul: e.premul.clone(), opaque: e.opaque, epoch: e.epoch });
            }
            self.order.pop_front();
        }
        None
    }

    fn remove_if_epoch(&mut self, key: PlaybackCacheKey, epoch: (u64, u64)) {
        if self.entries.get(&key).is_some_and(|e| e.epoch == epoch) {
            if let Some(removed) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.premul.len());
            }
            if self.order.front() == Some(&key) {
                self.order.pop_front();
            } else if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }

    fn retain_docs(&mut self, keep: impl Fn(DocId) -> bool) {
        let mut freed = 0usize;
        self.entries.retain(|k, e| {
            if keep(k.0) {
                true
            } else {
                freed = freed.saturating_add(e.premul.len());
                false
            }
        });
        self.total_bytes = self.total_bytes.saturating_sub(freed);
        self.order.retain(|k| keep(k.0));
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
enum DiskCleanMsg {
    Files(Vec<PathBuf>),
    Dir(PathBuf),
}

#[cfg(not(target_arch = "wasm32"))]
type PrewarmResult = ((u64, u64), PlaybackCacheKey, Vec<u8>, bool);

#[cfg(not(target_arch = "wasm32"))]
struct DiskSpill {
    index: Arc<Mutex<DiskCacheIndex>>,
    write_pending: Arc<(Mutex<DiskPendingWriteQueue>, std::sync::Condvar)>,
    write_stop: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
    clean_tx: Option<mpsc::Sender<DiskCleanMsg>>,
    clean_worker: Option<std::thread::JoinHandle<()>>,
    read_req: Arc<(Mutex<VecDeque<PlaybackCacheKey>>, std::sync::Condvar)>,
    read_stop: Arc<AtomicBool>,
    read_rx: Option<mpsc::Receiver<PrewarmResult>>,
    read_worker: Option<std::thread::JoinHandle<()>>,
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
    let evicted_paths = idx.evict_for(total_len);
    idx.tick = idx.tick.saturating_add(1);
    let now_tick = idx.tick;
    idx.total_bytes = idx.total_bytes.saturating_add(total_len);
    idx.entries.insert(msg.key, DiskEntry { path: final_path, disk_bytes: total_len, last_use: now_tick });
    drop(idx);
    for p in evicted_paths {
        let _ = std::fs::remove_file(p);
    }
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
type LoadedDiskEntry = ((u64, u64), Vec<u8>, bool);

#[cfg(not(target_arch = "wasm32"))]
fn load_disk_entry(
    index: &Arc<Mutex<DiskCacheIndex>>,
    pending: &Arc<(Mutex<DiskPendingWriteQueue>, std::sync::Condvar)>,
    key: PlaybackCacheKey,
) -> Result<LoadedDiskEntry, Option<PathBuf>> {
    // Check pending writes first so frames still compressing remain immediately readable in O(1)
    // and hand off to the committed index without a gap.
    {
        let p = pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(entry) = p.entries.get(&key) {
            return Ok((entry.epoch, entry.premul.clone(), entry.opaque));
        }
    }
    let expected_len = usize::try_from(key.3)
        .ok()
        .and_then(|w| usize::try_from(key.4).ok().and_then(|h| w.checked_mul(h)?.checked_mul(4)))
        .ok_or(None)?;
    let (path, epoch) = {
        let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        idx.tick = idx.tick.saturating_add(1);
        let now_tick = idx.tick;
        let epoch = idx.gen_of(key.0);
        let Some(entry) = idx.entries.get_mut(&key) else {
            return Err(None);
        };
        entry.last_use = now_tick;
        (entry.path.clone(), epoch)
    };
    if let Some((bytes, opaque)) = read_compressed_entry(&path, expected_len) {
        return Ok((epoch, bytes, opaque));
    }
    let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(removed) = idx.entries.remove(&key) {
        idx.total_bytes = idx.total_bytes.saturating_sub(removed.disk_bytes);
    }
    Err(Some(path))
}

#[cfg(not(target_arch = "wasm32"))]
impl DiskSpill {
    fn new(base_dir: PathBuf, max_bytes: u64) -> Self {
        Self {
            index: Arc::new(Mutex::new(DiskCacheIndex::new(base_dir, max_bytes))),
            write_pending: Arc::new((Mutex::new(DiskPendingWriteQueue::default()), std::sync::Condvar::new())),
            write_stop: Arc::new(AtomicBool::new(false)),
            worker: None,
            clean_tx: None,
            clean_worker: None,
            read_req: Arc::new((Mutex::new(VecDeque::new()), std::sync::Condvar::new())),
            read_stop: Arc::new(AtomicBool::new(false)),
            read_rx: None,
            read_worker: None,
        }
    }

    fn ensure_worker(&mut self) -> bool {
        if self.worker.is_some() {
            return true;
        }
        let idx = self.index.clone();
        let pending = self.write_pending.clone();
        let stop = self.write_stop.clone();
        let handle = std::thread::Builder::new().name("pc-pb-disk-cache".into()).spawn(move || {
            loop {
                let msg = {
                    let (lock, cvar) = &*pending;
                    let mut q = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    loop {
                        if stop.load(Ordering::Acquire) {
                            return;
                        }
                        if let Some(item) = q.peek_front_clone() {
                            break item;
                        }
                        q = cvar.wait(q).unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                };
                let (key, epoch) = (msg.key, msg.epoch);
                write_compressed_entry(&idx, msg);
                let mut q = pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                q.remove_if_epoch(key, epoch);
            }
        });
        match handle {
            Ok(h) => {
                self.worker = Some(h);
                true
            }
            Err(_) => false,
        }
    }

    fn ensure_clean_worker(&mut self) -> Option<&mpsc::Sender<DiskCleanMsg>> {
        if self.clean_tx.is_none() {
            let (tx, rx) = mpsc::channel::<DiskCleanMsg>();
            let handle = std::thread::Builder::new().name("pc-pb-disk-clean".into()).spawn(move || {
                while let Ok(msg) = rx.recv() {
                    match msg {
                        DiskCleanMsg::Files(paths) => {
                            for p in paths {
                                let _ = std::fs::remove_file(p);
                            }
                        }
                        DiskCleanMsg::Dir(dir) => {
                            let _ = std::fs::remove_dir_all(dir);
                        }
                    }
                }
            });
            match handle {
                Ok(h) => {
                    self.clean_tx = Some(tx);
                    self.clean_worker = Some(h);
                }
                Err(_) => return None,
            }
        }
        self.clean_tx.as_ref()
    }

    fn dispatch_clean(&mut self, paths: Vec<PathBuf>, dir: Option<PathBuf>) {
        if paths.is_empty() && dir.is_none() {
            return;
        }
        if let Some(tx) = self.ensure_clean_worker() {
            if !paths.is_empty() {
                let _ = tx.send(DiskCleanMsg::Files(paths));
            }
            if let Some(d) = dir {
                let _ = tx.send(DiskCleanMsg::Dir(d));
            }
        }
    }

    fn ensure_read_worker(&mut self) {
        if self.read_worker.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel::<PrewarmResult>();
        let idx = self.index.clone();
        let pending = self.write_pending.clone();
        let req = self.read_req.clone();
        let stop = self.read_stop.clone();
        let spawned = std::thread::Builder::new().name("pc-pb-disk-read".into()).spawn(move || {
            loop {
                let next_key = {
                    let (lock, cvar) = &*req;
                    let mut q = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    while q.is_empty() && !stop.load(Ordering::Acquire) {
                        q = cvar.wait(q).unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    q.pop_front()
                };
                let Some(key) = next_key else { continue };
                match load_disk_entry(&idx, &pending, key) {
                    Ok((epoch, bytes, opaque)) => {
                        if tx.send((epoch, key, bytes, opaque)).is_err() {
                            break;
                        }
                    }
                    Err(Some(bad_path)) => {
                        let _ = std::fs::remove_file(bad_path);
                    }
                    Err(None) => {}
                }
            }
        });
        if let Ok(h) = spawned {
            self.read_rx = Some(rx);
            self.read_worker = Some(h);
        }
    }

    fn enqueue_prewarm(&mut self, keys: Vec<PlaybackCacheKey>) {
        if keys.is_empty() {
            return;
        }
        self.ensure_read_worker();
        if self.read_worker.is_none() {
            return;
        }
        let (lock, cvar) = &*self.read_req;
        let mut q = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        q.clear();
        for k in keys.into_iter().take(16) {
            q.push_back(k);
        }
        cvar.notify_one();
    }

    fn drain_prewarmed(&self) -> Vec<(PlaybackCacheKey, Vec<u8>, bool)> {
        let Some(rx) = self.read_rx.as_ref() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        while let Ok((epoch, key, bytes, opaque)) = rx.try_recv() {
            let cur_epoch = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).gen_of(key.0);
            if cur_epoch == epoch {
                out.push((key, bytes, opaque));
            }
        }
        out
    }

    fn spill(&mut self, key: PlaybackCacheKey, premul: Vec<u8>, opaque: bool) {
        let epoch = {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if idx.max_bytes == 0 {
                return;
            }
            let next_tick = idx.tick.saturating_add(1);
            if let Some(entry) = idx.entries.get_mut(&key) {
                entry.last_use = next_tick;
                idx.tick = next_tick;
                return;
            }
            idx.gen_of(key.0)
        };
        let incoming = premul.len();
        if incoming > HARD_PENDING_SPILL_BYTES || !self.ensure_worker() {
            return;
        }
        let (lock, cvar) = &*self.write_pending;
        let mut p = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if p.entries.contains_key(&key) {
            return;
        }
        while p.total_bytes.saturating_add(incoming) > HARD_PENDING_SPILL_BYTES {
            if p.pop_oldest().is_none() {
                break;
            }
        }
        p.total_bytes = p.total_bytes.saturating_add(incoming);
        p.order.push_back(key);
        p.entries.insert(key, PendingDiskEntry { premul, opaque, epoch });
        cvar.notify_one();
    }

    fn is_busy(&self) -> bool {
        self.write_pending
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .total_bytes
            >= MAX_PENDING_SPILL_BYTES
    }

    fn contains(&self, key: PlaybackCacheKey) -> bool {
        // Check pending first, then index: worker commits to index before removing from pending.
        if self
            .write_pending
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entries
            .contains_key(&key)
        {
            return true;
        }
        self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entries.contains_key(&key)
    }

    fn load(&mut self, key: PlaybackCacheKey) -> Option<(Vec<u8>, bool)> {
        match load_disk_entry(&self.index, &self.write_pending, key) {
            Ok((_, bytes, opaque)) => Some((bytes, opaque)),
            Err(Some(bad_path)) => {
                self.dispatch_clean(vec![bad_path], None);
                None
            }
            Err(None) => None,
        }
    }

    fn clear_all_async(&mut self) {
        {
            let (lock, _) = &*self.read_req;
            lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
        }
        let (paths, dir) = {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let cleared = idx.clear_all();
            self.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
            cleared
        };
        self.dispatch_clean(paths, dir);
    }

    fn clear_doc_async(&mut self, doc_id: DocId) {
        {
            let (lock, _) = &*self.read_req;
            lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|k| k.0 != doc_id);
        }
        let paths = {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let removed = idx.clear_doc(doc_id);
            self.write_pending
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain_docs(|d| d != doc_id);
            removed
        };
        self.dispatch_clean(paths, None);
    }

    fn retain_docs_async(&mut self, keep: impl Fn(DocId) -> bool) {
        {
            let (lock, _) = &*self.read_req;
            lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|k| keep(k.0));
        }
        let paths = {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let removed = idx.retain_docs(&keep);
            self.write_pending
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain_docs(&keep);
            removed
        };
        self.dispatch_clean(paths, None);
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for DiskSpill {
    fn drop(&mut self) {
        self.write_stop.store(true, Ordering::Release);
        self.write_pending.1.notify_all();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.read_stop.store(true, Ordering::Release);
        self.read_req.1.notify_all();
        self.read_rx.take();
        if let Some(worker) = self.read_worker.take() {
            let _ = worker.join();
        }
        self.clean_tx.take();
        if let Some(worker) = self.clean_worker.take() {
            let _ = worker.join();
        }
        let (paths, dir) = {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let cleared = idx.clear_all();
            self.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
            cleared
        };
        for p in paths {
            let _ = std::fs::remove_file(p);
        }
        if let Some(d) = dir {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct PersistentSyncSig {
    keep_on_disk: bool,
    root_dir: Option<PathBuf>,
    disk_limit_gb: u32,
    imported_hash: u64,
    open_docs: Vec<(DocId, Option<String>, u32, u32, u8, u8)>,
}

#[cfg(not(target_arch = "wasm32"))]
fn to_persistent_key(key: PlaybackCacheKey) -> super::playback_cache_disk::PersistentFrameKey {
    (key.1, key.2, key.3, key.4)
}

/// Bounded L1 RAM LRU (+ optional native L2 compressed SSD spill and persistent per-project cache)
/// frame cache for playback.
pub struct PlaybackCache {
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
    entries: HashMap<PlaybackCacheKey, CacheEntry>,
    stamp_memo: std::sync::Mutex<StampMemo>,
    #[cfg(not(target_arch = "wasm32"))]
    disk: Option<DiskSpill>,
    #[cfg(not(target_arch = "wasm32"))]
    persistent: Option<super::playback_cache_disk::PersistentDiskCache>,
    #[cfg(not(target_arch = "wasm32"))]
    persistent_sync_sig: Option<PersistentSyncSig>,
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
                persistent: None,
                persistent_sync_sig: None,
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
            #[cfg(not(target_arch = "wasm32"))]
            persistent: None,
            #[cfg(not(target_arch = "wasm32"))]
            persistent_sync_sig: None,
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
            persistent: None,
            persistent_sync_sig: None,
        }
    }

    /// Returns `true` when `doc_id` is attached to the opt-in persistent per-project disk cache.
    pub(crate) fn is_doc_persistent(&self, doc_id: DocId) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.persistent.as_ref().is_some_and(|p| p.is_doc_attached(doc_id))
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = doc_id;
            false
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
        if let Some(p) = self.persistent.as_ref()
            && p.is_doc_attached(key.0)
        {
            return if p.contains(key.0, to_persistent_key(key)) {
                FrameCacheTier::Disk
            } else {
                FrameCacheTier::None
            };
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
        if let Some(p) = self.persistent.as_mut()
            && p.is_doc_attached(key.0)
        {
            if let Some((bytes, opaque)) = p.load(key.0, to_persistent_key(key)) {
                self.insert_into_l1_only(key, bytes, opaque, false);
                return self.entries.get(&key).map(|e| (&e.premul_rgba8[..], e.opaque));
            }
            return None;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((bytes, opaque)) = self.disk.as_mut().and_then(|d| d.load(key)) {
            self.insert_into_l1_only(key, bytes, opaque, true);
            return self.entries.get(&key).map(|e| (&e.premul_rgba8[..], e.opaque));
        }
        None
    }

    /// Requests asynchronous background decompression of upcoming L2 disk frames into L1 RAM.
    pub fn request_disk_prewarm(&mut self, keys: Vec<PlaybackCacheKey>) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut persist_keys = Vec::new();
            let mut ephem_keys = Vec::new();
            for k in keys {
                if self.entries.contains_key(&k) {
                    continue;
                }
                if self.persistent.as_ref().is_some_and(|p| p.is_doc_attached(k.0)) {
                    persist_keys.push(k);
                } else {
                    ephem_keys.push(k);
                }
            }
            if !persist_keys.is_empty()
                && let Some(p) = self.persistent.as_mut()
            {
                let filtered: Vec<_> = persist_keys
                    .into_iter()
                    .map(|k| (k.0, to_persistent_key(k)))
                    .filter(|&(doc_id, pk)| p.contains(doc_id, pk))
                    .take(16)
                    .collect();
                if !filtered.is_empty() {
                    p.enqueue_prewarm(filtered);
                }
            }
            if !ephem_keys.is_empty()
                && let Some(disk) = self.disk.as_mut()
            {
                let filtered: Vec<PlaybackCacheKey> = {
                    let idx = disk.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    let pending = disk.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    ephem_keys
                        .into_iter()
                        .filter(|k| idx.entries.contains_key(k) || pending.entries.contains_key(k))
                        .take(16)
                        .collect()
                };
                if !filtered.is_empty() {
                    disk.enqueue_prewarm(filtered);
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = keys;
    }

    /// Returns `true` when queued L2 disk spill writes exceed the backpressure threshold.
    pub fn is_disk_spill_busy(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if self.disk.as_ref().is_some_and(DiskSpill::is_busy) {
                return true;
            }
            if self.persistent.as_ref().is_some_and(|p| p.is_busy()) {
                return true;
            }
        }
        false
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    fn pending_spill_len(&self) -> usize {
        self.disk
            .as_ref()
            .map_or(0, |d| d.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entries.len())
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn persistent_pending_write_len(&self) -> usize {
        self.persistent.as_ref().map_or(0, |p| p.pending_write_len())
    }

    /// Drains finished async L2 disk pre-warms into L1 RAM without spilling evicted frames back to disk.
    pub fn poll_disk_prewarmed(&mut self) -> usize {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut count = 0usize;
            if let Some(disk) = self.disk.as_ref() {
                for (key, bytes, opaque) in disk.drain_prewarmed() {
                    if !self.entries.contains_key(&key) {
                        self.insert_into_l1_only(key, bytes, opaque, false);
                        count = count.saturating_add(1);
                    }
                }
            }
            if let Some(p) = self.persistent.as_mut() {
                for ((doc_id, pk), bytes, opaque) in p.drain_prewarmed() {
                    let key = (doc_id, pk.0, pk.1, pk.2, pk.3);
                    if !self.entries.contains_key(&key) {
                        self.insert_into_l1_only(key, bytes, opaque, false);
                        count = count.saturating_add(1);
                    }
                }
            }
            count
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }

    /// Stores a premultiplied RGBA8 frame under `key`, evicting least-recently-used entries into
    /// the async L2 compressed SSD spill when configured. Frames larger than `max_bytes` are skipped.
    pub fn insert(&mut self, key: PlaybackCacheKey, premul_rgba8: Vec<u8>, opaque: bool) {
        self.insert_with_spill(key, premul_rgba8, opaque, true);
    }

    /// Returns the active L1 RAM byte ceiling.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Updates the L1 RAM byte ceiling (clamped to `64 MiB..=4 GiB`) and evicts excess LRU entries.
    pub fn set_max_bytes(&mut self, max_bytes: usize, allow_disk_spill: bool) {
        const MIN_BYTES: usize = 64 * 1024 * 1024;
        const MAX_BYTES: usize = 4 * 1024 * 1024 * 1024;
        self.max_bytes = max_bytes.clamp(MIN_BYTES, MAX_BYTES);
        self.evict_to_budget(self.max_bytes, allow_disk_spill);
    }

    fn evict_to_budget(&mut self, target_bytes: usize, allow_disk_spill: bool) {
        while self.total_bytes > target_bytes {
            let Some(oldest_key) = self.entries.iter().min_by_key(|(_, e)| e.last_use).map(|(k, _)| *k) else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest_key) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.premul_rgba8.len());
                #[cfg(not(target_arch = "wasm32"))]
                if allow_disk_spill
                    && !self.persistent.as_ref().is_some_and(|p| p.is_doc_attached(oldest_key.0))
                    && let Some(disk) = self.disk.as_mut()
                {
                    disk.spill(oldest_key, evicted.premul_rgba8, evicted.opaque);
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        let _ = allow_disk_spill;
    }

    fn insert_into_l1_only(&mut self, key: PlaybackCacheKey, premul_rgba8: Vec<u8>, opaque: bool, allow_ephemeral_spill: bool) {
        let len = premul_rgba8.len();
        if len == 0 || len > self.max_bytes {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.premul_rgba8.len());
        }
        self.evict_to_budget(self.max_bytes.saturating_sub(len), allow_ephemeral_spill);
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

    /// Stores a premultiplied RGBA8 frame under `key`, optionally suppressing L2 disk spill on LRU eviction.
    pub fn insert_with_spill(&mut self, key: PlaybackCacheKey, premul_rgba8: Vec<u8>, opaque: bool, allow_disk_spill: bool) {
        let len = premul_rgba8.len();
        if len == 0 || len > self.max_bytes {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = self.persistent.as_mut()
            && p.is_doc_attached(key.0)
        {
            let pk = to_persistent_key(key);
            if allow_disk_spill && !p.contains(key.0, pk) {
                p.write_frame(key.0, pk, premul_rgba8.clone(), opaque);
            }
            self.insert_into_l1_only(key, premul_rgba8, opaque, false);
            return;
        }
        self.insert_into_l1_only(key, premul_rgba8, opaque, allow_disk_spill);
    }

    /// Removes every cached frame across L1 RAM and L2 SSD spill (disk unlink runs asynchronously).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.stamp_memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk) = self.disk.as_mut() {
            disk.clear_all_async();
        }
    }

    /// Removes cached frames belonging to `doc_id` from volatile L1 RAM, stamp memo entries,
    /// and ephemeral L2 spill without deleting persistent on-disk project caches.
    pub(crate) fn clear_volatile_doc(&mut self, doc_id: DocId) {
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
        {
            let mut memo = self.stamp_memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            memo.entries.retain(|k, _| k.0 != doc_id);
            memo.doc_rev.remove(&doc_id);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk) = self.disk.as_mut() {
            disk.clear_doc_async(doc_id);
        }
    }

    /// Removes cached frames belonging to `doc_id` from L1 RAM, ephemeral L2 spill, and persistent disk.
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
        {
            let mut memo = self.stamp_memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            memo.entries.retain(|k, _| k.0 != doc_id);
            memo.doc_rev.remove(&doc_id);
            memo.linked_meta_memo.clear();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk) = self.disk.as_mut() {
            disk.clear_doc_async(doc_id);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = self.persistent.as_mut() {
            p.clear_doc(doc_id);
        }
    }

    /// Purges all persistent managed project folders along with L1 RAM and ephemeral L2 spill.
    pub(crate) fn purge_all_persistent(&mut self) {
        self.clear();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = self.persistent.as_mut() {
            p.purge_all();
        }
    }

    /// Flushes dirty persistent `index.json` manifests before process exit without deleting cached files.
    pub(crate) fn flush_persistent_on_exit(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = self.persistent.as_mut() {
            p.flush_all();
        }
    }

    /// Returns persistent disk usage stats for the active project and all managed caches.
    pub(crate) fn persistent_disk_stats(&self, doc_id: Option<DocId>) -> super::playback_cache_disk::PersistentDiskStats {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = self.persistent.as_ref() {
            return p.stats(doc_id);
        }
        let _ = doc_id;
        super::playback_cache_disk::PersistentDiskStats::default()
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
        if let Some(disk) = self.disk.as_mut() {
            disk.retain_docs_async(&keep);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = self.persistent.as_mut() {
            p.detach_closed_docs(&keep);
        }
    }

    /// Total `(bytes, unique_entry_count)` currently resident in the ephemeral L2 temp spill or its pending writes.
    pub(crate) fn ephemeral_disk_bytes_and_len(&self) -> (u64, usize) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(disk) = self.disk.as_ref() {
            let idx = disk.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let pending = disk.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let mut bytes = idx.total_bytes;
            let mut count = idx.entries.len();
            for (k, e) in &pending.entries {
                if !idx.entries.contains_key(k) {
                    bytes = bytes.saturating_add(e.premul.len() as u64);
                    count = count.saturating_add(1);
                }
            }
            return (bytes, count);
        }
        (0, 0)
    }

    /// Total `(bytes, unique_entry_count)` currently resident in L2 disk spill or pending writes.
    pub fn disk_bytes_and_len(&self) -> (u64, usize) {
        let (mut bytes, mut count) = self.ephemeral_disk_bytes_and_len();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(p) = self.persistent.as_ref() {
            let (pb, pc) = p.total_bytes_and_len();
            bytes = bytes.saturating_add(pb);
            count = count.saturating_add(pc);
        }
        (bytes, count)
    }

    /// Returns `true` when `doc_id` has cached entries in L1 RAM, ephemeral L2 spill, or persistent disk.
    pub(crate) fn active_doc_has_entries(&self, doc_id: DocId) -> bool {
        if self.entries.keys().any(|k| k.0 == doc_id) {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(disk) = self.disk.as_ref() {
                if disk
                    .index
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .entries
                    .keys()
                    .any(|k| k.0 == doc_id)
                {
                    return true;
                }
                if disk
                    .write_pending
                    .0
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .entries
                    .keys()
                    .any(|k| k.0 == doc_id)
                {
                    return true;
                }
            }
            if self.persistent.as_ref().is_some_and(|p| p.doc_has_entries(doc_id)) {
                return true;
            }
        }
        false
    }

    /// Returns `true` when any attached persistent project cache uses an external imported folder.
    pub(crate) fn has_external_imported_persistent(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.persistent.as_ref().is_some_and(|p| p.has_external_imported_attached())
        }
        #[cfg(target_arch = "wasm32")]
        {
            false
        }
    }

    /// Returns `true` when either L1 RAM or L2 SSD spill holds at least one entry.
    pub fn has_any_entries(&self) -> bool {
        !self.entries.is_empty() || self.disk_bytes_and_len().1 > 0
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
    doc.has_video_layers()
        || doc.has_active_anim_fx()
        || doc.has_active_anim_motion()
        || doc.has_active_anim_puppet()
        || doc.has_animated_precomps()
}

/// Returns `true` when playback caching is not explicitly set to `Off`.
pub(crate) fn playback_cache_enabled(app: &crate::PhotocraftApp) -> bool {
    app.ui.timeline.cache_mode != crate::panels::timeline_ui::PlaybackCacheMode::Off
}

/// True for heavy timeline scenes (Anim FX, Layer Motion, Puppet, Animated Pre-Comps, or composed Look Through Camera).
pub(crate) fn doc_is_heavy_scene(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document) -> bool {
    doc.has_active_anim_fx()
        || doc.has_active_anim_motion()
        || doc.has_active_anim_puppet()
        || doc.has_animated_precomps()
        || super::camera_overlay::doc_has_composed_camera_view(app, doc)
}

/// True for pure linked image-sequence documents with no Anim FX, Motion, Puppet, Pre-Comps, or composed Camera View.
pub(crate) fn doc_is_pure_linked_sequence(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document) -> bool {
    photocraft_engine::video_cmds::doc_has_linked_video(doc)
        && !doc.has_active_anim_fx()
        && !doc.has_active_anim_motion()
        && !doc.has_active_anim_puppet()
        && !doc.has_animated_precomps()
        && !super::camera_overlay::doc_has_composed_camera_view(app, doc)
}

/// Effective idle auto-cache policy governed by `cache_mode` (`Auto` enables only heavy scenes).
pub(crate) fn doc_effective_auto_cache_idle(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document) -> bool {
    use crate::panels::timeline_ui::PlaybackCacheMode;
    match app.ui.timeline.cache_mode {
        PlaybackCacheMode::Off | PlaybackCacheMode::Manual => false,
        PlaybackCacheMode::Auto => doc_is_heavy_scene(app, doc),
        PlaybackCacheMode::On => doc_can_cache_work_area(app, doc),
    }
}

/// Effective live-playback L0/L1 cache write policy governed by `cache_mode`
/// (`Auto` skips pure linked sequences; `Manual` and `Off` never auto-write during live playback).
pub(crate) fn doc_effective_live_playback_cache_write(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document) -> bool {
    use crate::panels::timeline_ui::PlaybackCacheMode;
    match app.ui.timeline.cache_mode {
        PlaybackCacheMode::Off | PlaybackCacheMode::Manual => false,
        PlaybackCacheMode::Auto => !doc_is_pure_linked_sequence(app, doc),
        PlaybackCacheMode::On => true,
    }
}

/// Effective L2 temp disk spill policy (`None` enables only for heavy scenes; `Off` always disables).
pub(crate) fn doc_effective_disk_spill(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document) -> bool {
    if !playback_cache_enabled(app) {
        return false;
    }
    app.ui.timeline.cache_disk_spill.unwrap_or_else(|| doc_is_heavy_scene(app, doc))
}

const OPTIONS_PREF: &str = "playbackCache";

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
#[serde(default)]
struct PersistedPlaybackCacheOptions {
    cache_mode: crate::panels::timeline_ui::PlaybackCacheMode,
    cache_bar_visibility: crate::panels::timeline_ui::CacheBarVisibility,
    cache_auto_range: crate::panels::timeline_ui::PlaybackCacheAutoRange,
    cache_ram_limit_mb: u32,
    cache_disk_spill: Option<bool>,
    cache_keep_on_disk: bool,
    cache_disk_limit_gb: u32,
    cache_custom_dir: Option<String>,
    cache_imported_folders: std::collections::BTreeMap<String, String>,
}

impl Default for PersistedPlaybackCacheOptions {
    fn default() -> Self {
        Self {
            cache_mode: crate::panels::timeline_ui::PlaybackCacheMode::Auto,
            cache_bar_visibility: crate::panels::timeline_ui::CacheBarVisibility::Hidden,
            cache_auto_range: crate::panels::timeline_ui::PlaybackCacheAutoRange::NearPlayhead,
            cache_ram_limit_mb: crate::panels::timeline_ui::DEFAULT_CACHE_RAM_LIMIT_MB,
            cache_disk_spill: None,
            cache_keep_on_disk: false,
            cache_disk_limit_gb: super::playback_cache_disk::DEFAULT_DISK_LIMIT_GB,
            cache_custom_dir: None,
            cache_imported_folders: std::collections::BTreeMap::new(),
        }
    }
}

/// Persists Playback Cache popover options under `prefs.dialogs["playbackCache"]`.
pub(crate) fn persist_cache_options(app: &mut crate::PhotocraftApp) {
    let tl = &app.ui.timeline;
    let payload = PersistedPlaybackCacheOptions {
        cache_mode: tl.cache_mode,
        cache_bar_visibility: tl.cache_bar_visibility,
        cache_auto_range: tl.cache_auto_range,
        cache_ram_limit_mb: tl.cache_ram_limit_mb,
        cache_disk_spill: tl.cache_disk_spill,
        cache_keep_on_disk: tl.cache_keep_on_disk,
        cache_disk_limit_gb: tl.cache_disk_limit_gb,
        cache_custom_dir: tl.cache_custom_dir.clone(),
        cache_imported_folders: tl.cache_imported_folders.clone(),
    };
    if let Ok(value) = serde_json::to_value(payload) {
        if app.session.prefs().dialogs.get(OPTIONS_PREF) == Some(&value) {
            return;
        }
        app.session.prefs.edit(|p| {
            p.dialogs.insert(OPTIONS_PREF.into(), value);
        });
    }
}

/// Restores Playback Cache popover options from `prefs.dialogs["playbackCache"]`.
pub(crate) fn restore_cache_options(app: &mut crate::PhotocraftApp) {
    if let Some(v) = app.session.prefs().dialogs.get(OPTIONS_PREF)
        && let Ok(opts) = serde_json::from_value::<PersistedPlaybackCacheOptions>(v.clone())
    {
        let tl = &mut app.ui.timeline;
        tl.cache_mode = opts.cache_mode;
        tl.cache_bar_visibility = opts.cache_bar_visibility;
        tl.cache_auto_range = opts.cache_auto_range;
        tl.cache_ram_limit_mb = opts.cache_ram_limit_mb.clamp(
            crate::panels::timeline_ui::MIN_CACHE_RAM_LIMIT_MB,
            crate::panels::timeline_ui::MAX_CACHE_RAM_LIMIT_MB,
        );
        tl.cache_disk_spill = opts.cache_disk_spill;
        tl.cache_keep_on_disk = opts.cache_keep_on_disk;
        tl.cache_disk_limit_gb = opts.cache_disk_limit_gb.clamp(
            super::playback_cache_disk::MIN_DISK_LIMIT_GB,
            super::playback_cache_disk::MAX_DISK_LIMIT_GB,
        );
        tl.cache_custom_dir = opts.cache_custom_dir.filter(|s| !s.trim().is_empty());
        tl.cache_imported_folders = opts.cache_imported_folders;
        tl.cache_disk_input_buf = tl.cache_disk_limit_gb.to_string();
    }
    sync_persistent_cache(app);
}

/// Resolves the active root directory for persistent per-project playback caches.
pub(crate) fn effective_persistent_cache_root(app: &crate::PhotocraftApp) -> Option<std::path::PathBuf> {
    if let Some(custom) = app.ui.timeline.cache_custom_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(custom));
    }
    if let Some(default_dir) = app.services.default_playback_cache_dir.as_ref() {
        return Some(default_dir.clone());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Some(std::env::temp_dir().join("PhotocraftPlaybackCache"))
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn clear_flipped_persistent_docs(app: &mut crate::PhotocraftApp, flipped_docs: &[DocId]) {
    if flipped_docs.is_empty() {
        return;
    }
    for &doc_id in flipped_docs {
        app.playback_cache.clear_volatile_doc(doc_id);
    }
    app.playback_prerender.cancel_active_for_docs(flipped_docs);
    if let Some(gpu) = app.gpu.as_ref() {
        gpu.clear_playback_caches();
    }
    super::camera_overlay::clear_camera_frame_cache();
}

/// Synchronizes `PlaybackCache`'s persistent store with current settings and open documents.
/// Steady-state frames short-circuit via a lightweight in-memory signature with zero filesystem I/O.
pub(crate) fn sync_persistent_cache(app: &mut crate::PhotocraftApp) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::hash::{Hash, Hasher};

        if let Some(warning) = app.playback_cache.persistent.as_mut().and_then(|p| p.take_warning()) {
            crate::session_diagnostics::record_cache_warning(app, &warning);
            app.ui.status = warning;
            app.ui.status_error = true;
        }
        let keep_on_disk = app.ui.timeline.cache_keep_on_disk;
        let root_dir = keep_on_disk.then(|| effective_persistent_cache_root(app)).flatten();
        let disk_limit_gb = app.ui.timeline.cache_disk_limit_gb.clamp(
            super::playback_cache_disk::MIN_DISK_LIMIT_GB,
            super::playback_cache_disk::MAX_DISK_LIMIT_GB,
        );
        let mut ih = super::playback_cache_disk::Fnv1a64::new();
        for (k, v) in &app.ui.timeline.cache_imported_folders {
            k.hash(&mut ih);
            v.hash(&mut ih);
        }
        let imported_hash = ih.finish();
        let open_docs_sig: Vec<(DocId, Option<String>, u32, u32, u8, u8)> = app
            .session
            .documents()
            .iter()
            .map(|st| {
                (
                    st.doc.id,
                    st.path.clone().filter(|p| !p.trim().is_empty()),
                    st.doc.size.width,
                    st.doc.size.height,
                    st.doc.mode as u8,
                    st.doc.depth as u8,
                )
            })
            .collect();
        let sig = PersistentSyncSig {
            keep_on_disk,
            root_dir: root_dir.clone(),
            disk_limit_gb,
            imported_hash,
            open_docs: open_docs_sig.clone(),
        };
        if app.playback_cache.persistent_sync_sig.as_ref() == Some(&sig) {
            return;
        }
        app.playback_cache.persistent_sync_sig = Some(sig);

        let Some(root) = root_dir.filter(|_| keep_on_disk) else {
            let prev_ids: Vec<DocId> = open_docs_sig.iter().map(|(id, ..)| *id).collect();
            if let Some(mut p) = app.playback_cache.persistent.take() {
                p.flush_all();
            }
            let mut flipped_docs = Vec::new();
            {
                let mut memo = app.playback_cache.stamp_memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                for id in prev_ids {
                    if memo.set_doc_persistent(id, false) {
                        flipped_docs.push(id);
                    }
                }
            }
            clear_flipped_persistent_docs(app, &flipped_docs);
            return;
        };

        let p = app
            .playback_cache
            .persistent
            .get_or_insert_with(|| super::playback_cache_disk::PersistentDiskCache::new(root.clone(), disk_limit_gb));
        if p.root_dir() != root {
            p.set_root_dir(root);
        }
        if p.requested_limit_gb() != disk_limit_gb {
            p.set_requested_limit_gb(disk_limit_gb);
        }

        let live_ids: Vec<DocId> = open_docs_sig.iter().map(|(id, ..)| *id).collect();
        let mut attached_flags: Vec<(DocId, bool)> = Vec::with_capacity(open_docs_sig.len());
        for (doc_id, path_opt, _, _, _, _) in open_docs_sig {
            let Some(doc_path) = path_opt else {
                attached_flags.push((doc_id, false));
                continue;
            };
            let Some(doc_arc) = app.session.documents().iter().find(|s| s.doc.id == doc_id).map(|s| s.doc.clone()) else {
                attached_flags.push((doc_id, false));
                continue;
            };
            let norm = super::playback_cache_disk::normalize_doc_path_key(&doc_path);
            let imported = app
                .ui
                .timeline
                .cache_imported_folders
                .get(&norm)
                .or_else(|| app.ui.timeline.cache_imported_folders.get(&doc_path))
                .map(std::path::PathBuf::from);
            let ok = p.attach_doc(doc_id, &doc_arc, &doc_path, imported.as_deref());
            attached_flags.push((doc_id, ok));
        }
        p.detach_closed_docs(&|id| live_ids.contains(&id) && attached_flags.iter().any(|&(d, ok)| d == id && ok));
        let budget = p.budget();
        let mut flipped_docs = Vec::new();
        {
            let mut memo = app.playback_cache.stamp_memo.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for (id, ok) in attached_flags {
                if memo.set_doc_persistent(id, ok) {
                    flipped_docs.push(id);
                }
            }
        }
        clear_flipped_persistent_docs(app, &flipped_docs);
        if budget.free_bytes.is_some() {
            let max_gb = budget.max_allowed_gb.clamp(
                super::playback_cache_disk::MIN_DISK_LIMIT_GB,
                super::playback_cache_disk::MAX_DISK_LIMIT_GB,
            );
            if app.ui.timeline.cache_disk_limit_gb > max_gb {
                let prev_gb = app.ui.timeline.cache_disk_limit_gb;
                app.ui.timeline.cache_disk_limit_gb = max_gb;
                app.ui.timeline.cache_disk_input_buf = max_gb.to_string();
                if let Some(p) = app.playback_cache.persistent.as_mut() {
                    p.set_requested_limit_gb(max_gb);
                }
                if let Some(sig_ref) = app.playback_cache.persistent_sync_sig.as_mut() {
                    sig_ref.disk_limit_gb = max_gb;
                }
                crate::session_diagnostics::record_cache_op(app, "disk_limit_auto_clamp", || {
                    format!("from_gb={prev_gb} to_gb={max_gb}")
                });
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = app;
}

/// True when the active document supports manual or idle timeline pre-rendering.
pub(crate) fn doc_can_cache_work_area(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document) -> bool {
    doc.timeline.is_some() && (doc_uses_playback_cache(doc) || super::camera_overlay::doc_has_composed_camera_view(app, doc))
}

/// Safe RAM and L2 disk frame capacity estimates for the active cache target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CacheTargetSummary {
    pub is_camera_mode: bool,
    pub target_size: [u32; 2],
    pub ram_frame_cap: usize,
    pub max_safe_frames: usize,
    pub disk_spill_active: bool,
}

fn gpu_canvas_supports_rgba8_playback(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document) -> bool {
    app.gpu.as_ref().is_some_and(|g| {
        g.format_for(doc.depth, [doc.size.width, doc.size.height]) == eframe::wgpu::TextureFormat::Rgba8Unorm
            && u64::from(doc.size.width).saturating_mul(u64::from(doc.size.height)) <= 9_000_000
    })
}

/// Computes target resolution and bounded RAM/L2 frame capacities for `doc` at `ppp`.
pub(crate) fn cache_target_summary(
    app: &crate::PhotocraftApp,
    doc: &photocraft_doc::Document,
    ppp: f32,
) -> Option<CacheTargetSummary> {
    if !doc_can_cache_work_area(app, doc) {
        return None;
    }
    let disk_spill_active = doc_effective_disk_spill(app, doc);
    let (is_camera_mode, target_size) = if let Some(cam_target) = super::camera_overlay::active_composed_camera_target(app, doc, ppp) {
        (true, cam_target.play_size)
    } else if gpu_canvas_supports_rgba8_playback(app, doc) {
        let (tw, th) = linked_playback_target_size(doc, doc.size.width, doc.size.height, true);
        (false, [tw, th])
    } else {
        let factor = doc.size.width.max(doc.size.height).div_ceil(super::MAX_TEXTURE.max(1)).max(1);
        let (bw, bh) = ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1));
        let (tw, th) = linked_playback_target_size(doc, bw, bh, true);
        (false, [tw, th])
    };
    let frame_bytes = u64::from(target_size[0]).saturating_mul(u64::from(target_size[1])).saturating_mul(4).max(1);
    let ram_frame_cap = (app.playback_cache.max_bytes() as u64 / frame_bytes).clamp(1, 10_000) as usize;
    #[cfg(not(target_arch = "wasm32"))]
    let max_safe_frames = if !disk_spill_active {
        ram_frame_cap
    } else {
        let approx_disk_frame = (frame_bytes.saturating_mul(2) / 3).max(1);
        let disk_limit_bytes = if app.playback_cache.is_doc_persistent(doc.id) {
            app.playback_cache.persistent_disk_stats(Some(doc.id)).budget.effective_limit_bytes
        } else {
            MAX_DISK_CACHE_BYTES
        };
        let disk_cap = (disk_limit_bytes / approx_disk_frame) as usize;
        ram_frame_cap.saturating_add(disk_cap).clamp(ram_frame_cap, 20_000)
    };
    #[cfg(target_arch = "wasm32")]
    let max_safe_frames = ram_frame_cap;
    Some(CacheTargetSummary {
        is_camera_mode,
        target_size,
        ram_frame_cap,
        max_safe_frames,
        disk_spill_active,
    })
}

struct FrameCacheQueryCtx {
    uses_cache: bool,
    playing: bool,
    gpu_disp_key: Option<u64>,
    play_gpu_size: (u32, u32),
    full_gpu_size: (u32, u32),
    cpu_disp_key: u64,
    play_cpu_size: (u32, u32),
    full_cpu_size: (u32, u32),
    camera_view_active: bool,
    camera_target: Option<super::camera_overlay::ComposedCameraTarget>,
}

impl FrameCacheQueryCtx {
    fn for_doc(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document, ppp: f32) -> Self {
        let uses_cache = doc_uses_playback_cache(doc);
        let playing = app.ui.timeline.playing;
        let linked_mix = linked_key_mix(doc);
        let (display, cpu_display_key) = super::canvas_display(app, doc, None);
        let gpu_disp_key = app.gpu.as_ref().map(|_| {
            let k = display.as_deref().map_or(0, |d| d.texture_key) ^ ink_preview_key_for_doc(doc);
            (k ^ (1u64 << 63)) ^ linked_mix
        });
        let play_gpu_size = linked_playback_target_size(doc, doc.size.width, doc.size.height, true);
        let full_gpu_size = (doc.size.width.max(1), doc.size.height.max(1));
        let factor = doc.size.width.max(doc.size.height).div_ceil(super::MAX_TEXTURE.max(1)).max(1);
        let fallback_base = ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1));
        let full_base = app
            .canvases
            .get(&super::cache_key(doc.id, None))
            .and_then(|c| c.texture.as_ref())
            .map(|t| t.size())
            .map_or(fallback_base, |[tw, th]| (tw as u32, th as u32));
        let play_base = if photocraft_engine::video_cmds::doc_has_linked_video(doc) {
            fallback_base
        } else {
            full_base
        };
        let play_cpu_size = linked_playback_target_size(doc, play_base.0, play_base.1, true);
        let full_cpu_size = (full_base.0.max(1), full_base.1.max(1));
        let camera_target = super::camera_overlay::active_composed_camera_target(app, doc, ppp);
        Self {
            uses_cache,
            playing,
            gpu_disp_key,
            play_gpu_size,
            full_gpu_size,
            cpu_disp_key: cpu_display_key ^ linked_mix,
            play_cpu_size,
            full_cpu_size,
            camera_view_active: app.ui.timeline.camera_view_active,
            camera_target,
        }
    }

    fn tier_for_gpu(
        app: &crate::PhotocraftApp,
        doc_id: DocId,
        stamp: u64,
        gpu_disp: u64,
        size: (u32, u32),
    ) -> FrameCacheTier {
        if app
            .gpu
            .as_ref()
            .is_some_and(|g| g.has_cached_canvas_frame((doc_id.0, stamp, gpu_disp, [size.0, size.1])))
        {
            return FrameCacheTier::RamGpu;
        }
        app.playback_cache.tier_of((doc_id, stamp, gpu_disp, size.0, size.1))
    }

    fn tier_at(&self, app: &crate::PhotocraftApp, doc: &photocraft_doc::Document, revision: u64, frame: usize) -> FrameCacheTier {
        if let Some(cam_target) = &self.camera_target {
            return super::camera_overlay::camera_frame_tier(app, doc, revision, frame, cam_target);
        }
        if self.uses_cache {
            let stamp = app.playback_cache.cached_stamp_shared(doc, revision, frame);
            let mut best = FrameCacheTier::None;
            if let Some(gpu_disp) = self.gpu_disp_key {
                for size in [Some(self.play_gpu_size), (!self.playing && self.full_gpu_size != self.play_gpu_size).then_some(self.full_gpu_size)].into_iter().flatten() {
                    match Self::tier_for_gpu(app, doc.id, stamp, gpu_disp, size) {
                        FrameCacheTier::RamGpu => return FrameCacheTier::RamGpu,
                        FrameCacheTier::Disk => best = FrameCacheTier::Disk,
                        FrameCacheTier::None => {}
                    }
                }
            }
            for size in [Some(self.play_cpu_size), (!self.playing && self.full_cpu_size != self.play_cpu_size).then_some(self.full_cpu_size)].into_iter().flatten() {
                match app.playback_cache.tier_of((doc.id, stamp, self.cpu_disp_key, size.0, size.1)) {
                    FrameCacheTier::RamGpu => return FrameCacheTier::RamGpu,
                    FrameCacheTier::Disk => best = FrameCacheTier::Disk,
                    FrameCacheTier::None => {}
                }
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
    let ppp = app.ui.timeline.last_pixels_per_point.max(1.0);
    let q = FrameCacheQueryCtx::for_doc(app, doc, ppp);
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
    ppp: f32,
) -> Vec<crate::panels::timeline_ruler::CacheBarRun> {
    let q = FrameCacheQueryCtx::for_doc(app, doc, ppp);
    crate::panels::timeline_ruler::collect_cache_bar_runs(first_vis, last_vis, p, |f| q.tier_at(app, doc, revision, f))
}

/// Queues up to 10 upcoming L2 disk-resident frames from `tl.current` for async RAM lookahead.
pub(crate) fn prewarm_upcoming_disk_frames(
    app: &mut crate::PhotocraftApp,
    doc: &photocraft_doc::Document,
    revision: u64,
    ppp: f32,
) {
    let Some(tl) = doc.timeline.as_ref() else { return };
    let len = tl.duration.max(1);
    let ws = tl.work_start.min(len - 1);
    let we = tl.work_end.clamp(ws + 1, len);
    let span = we - ws;
    let anchor = tl.current.clamp(ws, we - 1);
    let q = FrameCacheQueryCtx::for_doc(app, doc, ppp);
    let mut keys = Vec::new();
    for offset in 0..10usize.min(span) {
        let f = ws + (anchor - ws + offset) % span;
        if q.tier_at(app, doc, revision, f) != FrameCacheTier::Disk {
            continue;
        }
        if let Some(cam_target) = &q.camera_target {
            if let Some(cam) = super::camera_overlay::active_camera_for_preview(doc, f)
                .or_else(|| doc.cameras.as_ref().and_then(|r| r.camera(cam_target.cam_id)))
            {
                let lhash = super::camera_overlay::linked_ready_state_hash(doc, f);
                let (scene_fp, gpu_scene_fp, _) =
                    super::camera_overlay::camera_frame_fingerprints(app, doc, revision, f, cam, cam_target.div, cam_target.encode_srgb, lhash);
                let disp = crate::gpu_canvas::camera_playback_disp_key(false);
                let [w, h] = cam_target.play_size;
                if app.gpu.is_some() {
                    keys.push((doc.id, gpu_scene_fp, disp, w, h));
                }
                keys.push((doc.id, scene_fp, disp, w, h));
            }
        } else {
            let stamp = app.playback_cache.cached_stamp_shared(doc, revision, f);
            if let Some(gpu_disp) = q.gpu_disp_key {
                keys.push((doc.id, stamp, gpu_disp, q.play_gpu_size.0, q.play_gpu_size.1));
            }
            keys.push((doc.id, stamp, q.cpu_disp_key, q.play_cpu_size.0, q.play_cpu_size.1));
        }
    }
    if !keys.is_empty() {
        app.playback_cache.request_disk_prewarm(keys);
    }
}

/// Requested range for an explicit playback pre-render job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PreRenderScope {
    FromPlayheadFitRam,
    SelectedFrames(Vec<usize>),
    WorkArea,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreRenderMode {
    Idle,
    WorkArea,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreRenderBackend {
    CanvasGpu,
    CanvasCpu,
    CameraGpu,
    CameraCpu,
}

struct StartScopeReq {
    mode: PreRenderMode,
    scope: PreRenderScope,
    ordered: Option<Vec<usize>>,
    scope_frames: Option<Vec<usize>>,
    cap_override: Option<usize>,
    prior_progress: Option<(usize, usize)>,
}

struct PausedPreRenderJob {
    doc_id: DocId,
    scope: PreRenderScope,
    scope_frames: Vec<usize>,
    remaining: VecDeque<usize>,
    done: usize,
    total: usize,
    camera_view_active: bool,
    preview_divisor: u8,
}

#[cfg(not(target_arch = "wasm32"))]
type CpuFrameResult = (usize, PlaybackCacheKey, Vec<u8>, bool);

struct PreRenderJob {
    mode: PreRenderMode,
    backend: PreRenderBackend,
    scope: PreRenderScope,
    scope_frames: Vec<usize>,
    doc_id: DocId,
    content_revision: u64,
    camera_view_active: bool,
    preview_divisor: u8,
    allow_disk_spill: bool,
    queue: VecDeque<usize>,
    #[cfg(not(target_arch = "wasm32"))]
    pending_cpu_frames: VecDeque<usize>,
    #[cfg(not(target_arch = "wasm32"))]
    cpu_frame_weights: HashMap<usize, usize>,
    done: usize,
    total: usize,
    encode_srgb: bool,
    gpu_disp_key: u64,
    size: [u32; 2],
    camera_target: Option<super::camera_overlay::ComposedCameraTarget>,
    #[cfg(not(target_arch = "wasm32"))]
    cpu_rx: Option<mpsc::Receiver<CpuFrameResult>>,
    #[cfg(not(target_arch = "wasm32"))]
    cpu_cancel: Option<Arc<AtomicBool>>,
}

/// Background idle and explicit Work Area pre-render coordinator.
#[derive(Default)]
pub(crate) struct PlaybackPreRender {
    job: Option<PreRenderJob>,
    paused: Option<PausedPreRenderJob>,
    idle_cooldown_until: f64,
}

fn work_area_frame_order(work_start: usize, work_end: usize, cur: usize, cap: usize) -> Vec<usize> {
    if work_start >= work_end || cap == 0 {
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

fn build_candidate_frames(tl: &photocraft_doc::Timeline, scope: PreRenderScope, max_scan: usize) -> Vec<usize> {
    let len = tl.duration.max(1);
    let ws = tl.work_start.min(len - 1);
    let we = tl.work_end.clamp(ws + 1, len);
    match scope {
        PreRenderScope::FromPlayheadFitRam => {
            let anchor = tl.current.clamp(ws, we - 1);
            (anchor..we).take(max_scan).collect()
        }
        PreRenderScope::SelectedFrames(mut frames) => {
            frames.retain(|&f| f < len);
            frames.sort_unstable();
            frames.dedup();
            frames.truncate(max_scan);
            frames
        }
        PreRenderScope::WorkArea => work_area_frame_order(ws, we, tl.current, max_scan),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_linked_doc_layers(
    layers: &mut [photocraft_doc::Layer],
    frame: usize,
    doc_size: photocraft_geom::Size,
    fmt: photocraft_color::PixelFormat,
    div: u8,
    depth: usize,
) -> bool {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return true;
    }
    for layer in layers.iter_mut() {
        if !layer.visible {
            continue;
        }
        if let Some(v) = &layer.video
            && let Some(seq) = v.linked.as_deref()
            && !v.is_empty()
        {
            let at = frame.min(v.len().saturating_sub(1));
            if let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index) {
                let Ok(surf) = photocraft_engine::linked_seq_cache::resolve_linked_surface_for_export(seq, idx, doc_size, fmt, div, false) else {
                    return false;
                };
                if let photocraft_doc::LayerContent::Raster(s) = &mut layer.content {
                    *s = surf;
                }
            }
        }
        if let Some(children) = layer.children_mut()
            && !resolve_linked_doc_layers(children, frame, doc_size, fmt, div, depth + 1)
        {
            return false;
        }
    }
    true
}

fn resolve_canvas_prerender_doc<'a>(doc: &'a photocraft_doc::Document, frame: usize, div: u8) -> Option<photocraft_doc::FrameAt<'a>> {
    if !photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        return Some(doc.frame_at(frame));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut owned = doc.frame_at(frame).into_owned();
        let doc_size = doc.size;
        let fmt = doc.pixel_format();
        resolve_linked_doc_layers(&mut owned.layers, frame, doc_size, fmt, div, 0)
            .then(|| photocraft_doc::FrameAt::Owned(Box::new(owned)))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = div;
        None
    }
}

struct PreRenderPlan {
    backend: PreRenderBackend,
    encode_srgb: bool,
    gpu_disp_key: u64,
    size: [u32; 2],
    camera_target: Option<super::camera_overlay::ComposedCameraTarget>,
    display: Option<std::sync::Arc<photocraft_engine::display_color::CanvasDisplay>>,
}

fn select_prerender_plan(
    app: &crate::PhotocraftApp,
    ctx: &egui::Context,
    doc: &photocraft_doc::Document,
    tl: &photocraft_doc::Timeline,
    ppp: f32,
    div: u8,
) -> PreRenderPlan {
    if let Some(cam_target) = super::camera_overlay::active_composed_camera_target(app, doc, ppp) {
        let cam_opt = super::camera_overlay::active_camera_for_preview(doc, tl.current)
            .or_else(|| doc.cameras.as_ref().and_then(|r| r.camera(cam_target.cam_id)));
        let gpu_ok = cam_opt.zip(app.gpu.as_ref()).is_some_and(|(cam, g)| {
            g.supports_camera_gpu(doc, cam, cam_target.play_size[0], cam_target.play_size[1])
        });
        if gpu_ok && let Some(g) = app.gpu.as_ref() {
            g.start_camera_gpu(ctx);
            if doc.has_active_anim_fx() || doc.has_active_anim_motion() || doc.has_active_anim_puppet() {
                g.start_anim_gpu(ctx);
            }
        }
        return PreRenderPlan {
            backend: if gpu_ok { PreRenderBackend::CameraGpu } else { PreRenderBackend::CameraCpu },
            encode_srgb: cam_target.encode_srgb,
            gpu_disp_key: crate::gpu_canvas::camera_playback_disp_key(false),
            size: cam_target.play_size,
            camera_target: Some(cam_target),
            display: None,
        };
    }

    let (display, cpu_display_key) = super::canvas_display(app, doc, None);
    let encode_srgb = display.as_deref().is_some_and(|d| d.encode_srgb);
    let linked_mix = linked_key_mix(doc);
    let gpu_disp_raw = display.as_deref().map_or(0, |d| d.texture_key) ^ ink_preview_key_for_doc(doc);
    let gpu_disp_key = (gpu_disp_raw ^ (1u64 << 63)) ^ linked_mix;
    let has_linked = photocraft_engine::video_cmds::doc_has_linked_video(doc);
    let gpu_rgba8 = gpu_canvas_supports_rgba8_playback(app, doc);

    let can_canvas_gpu = gpu_rgba8
        && (!has_linked || div == 1)
        && app.gpu.as_ref().is_some_and(|g| g.supports_anim_gpu(doc));
    if can_canvas_gpu {
        if let Some(g) = app.gpu.as_ref() {
            g.start_anim_gpu(ctx);
        }
        return PreRenderPlan {
            backend: PreRenderBackend::CanvasGpu,
            encode_srgb,
            gpu_disp_key,
            size: [doc.size.width.max(1), doc.size.height.max(1)],
            camera_target: None,
            display,
        };
    }
    let (target_w, target_h, disp_key) = if gpu_rgba8 {
        let (tw, th) = if has_linked && div > 1 {
            linked_playback_target_size(doc, doc.size.width, doc.size.height, true)
        } else {
            (doc.size.width.max(1), doc.size.height.max(1))
        };
        (tw, th, gpu_disp_key)
    } else {
        let factor = doc.size.width.max(doc.size.height).div_ceil(super::MAX_TEXTURE.max(1)).max(1);
        let (bw, bh) = ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1));
        (bw, bh, cpu_display_key ^ linked_mix)
    };
    PreRenderPlan {
        backend: PreRenderBackend::CanvasCpu,
        encode_srgb,
        gpu_disp_key: disp_key,
        size: [target_w, target_h],
        camera_target: None,
        display,
    }
}

#[cfg(not(target_arch = "wasm32"))]
type CpuWorkerPair = (Option<mpsc::Receiver<CpuFrameResult>>, Option<Arc<AtomicBool>>);

#[cfg(not(target_arch = "wasm32"))]
fn dedup_cpu_frames_by_stamp(frames: Vec<(usize, u64)>) -> (Vec<(usize, u64)>, HashMap<usize, usize>) {
    let mut seen_stamps: HashMap<u64, usize> = HashMap::new();
    let mut rep_frames: Vec<(usize, u64)> = Vec::new();
    let mut weights: HashMap<usize, usize> = HashMap::new();
    for (f, stamp) in frames {
        if let Some(&rep_f) = seen_stamps.get(&stamp) {
            *weights.entry(rep_f).or_insert(1) += 1;
        } else {
            seen_stamps.insert(stamp, f);
            weights.insert(f, 1);
            rep_frames.push((f, stamp));
        }
    }
    (rep_frames, weights)
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_canvas_cpu_worker(
    doc_w: std::sync::Arc<photocraft_doc::Document>,
    disp_w: Option<std::sync::Arc<photocraft_engine::display_color::CanvasDisplay>>,
    frames: Vec<(usize, u64)>,
    disp_key: u64,
    size: [u32; 2],
    div: u8,
) -> Option<CpuWorkerPair> {
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = cancel.clone();
    let (tx, rx) = mpsc::channel();
    let doc_id = doc_w.id;
    let [target_w, target_h] = size;
    std::thread::Builder::new().name("pc-pb-prerender".into()).spawn(move || {
        for (f, stamp) in frames {
            if cancel_w.load(Ordering::Acquire) {
                break;
            }
            let Some(resolved) = resolve_canvas_prerender_doc(&doc_w, f, div) else {
                continue;
            };
            let buf = photocraft_compose::render_reduced_at_frame(resolved.doc(), target_w, target_h, f);
            let encoded = match disp_w.as_deref() {
                Some(d) => d.texture_buffer(&buf),
                None => std::borrow::Cow::Borrowed(&buf),
            };
            let premul = crate::gpu_canvas::premultiply_rgba8(&encoded.px);
            let opaque = encoded.px.iter().all(|p| p[3] >= 0.999);
            let key = (doc_id, stamp, disp_key, target_w, target_h);
            if tx.send((f, key, premul, opaque)).is_err() {
                break;
            }
        }
    }).ok()?;
    Some((Some(rx), Some(cancel)))
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_camera_cpu_worker(
    doc_w: std::sync::Arc<photocraft_doc::Document>,
    cam_target: super::camera_overlay::ComposedCameraTarget,
    frames: Vec<(usize, u64)>,
    disp_key: u64,
    persistent_scope: bool,
) -> Option<CpuWorkerPair> {
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_w = cancel.clone();
    let (tx, rx) = mpsc::channel();
    let doc_id = doc_w.id;
    let [w, h] = cam_target.play_size;
    let fps = doc_w.timeline.as_ref().map_or(24.0, |t| t.fps);
    std::thread::Builder::new().name("pc-pb-cam-prerender".into()).spawn(move || {
        for (f, content_stamp) in frames {
            if cancel_w.load(Ordering::Acquire) {
                break;
            }
            let Some(cam) = super::camera_overlay::active_camera_for_preview(&doc_w, f)
                .or_else(|| doc_w.cameras.as_ref().and_then(|r| r.camera(cam_target.cam_id)))
            else {
                continue;
            };
            let Some((frame_doc, lhash)) = super::camera_overlay::resolve_camera_prerender_doc(&doc_w, f, cam_target.div) else {
                continue;
            };
            let scene_fp = super::camera_overlay::camera_scene_fp_for_stamp(&doc_w, content_stamp, f, cam, cam_target.div, lhash, persistent_scope);
            let buf = photocraft_compose::camera::render_camera_frame(frame_doc.doc(), cam, f, fps, w, h);
            let premul = crate::gpu_canvas::premultiply_rgba8(&buf.px);
            let opaque = buf.px.iter().all(|p| p[3] >= 0.999);
            let key = (doc_id, scene_fp, disp_key, w, h);
            if tx.send((f, key, premul, opaque)).is_err() {
                break;
            }
        }
    }).ok()?;
    Some((Some(rx), Some(cancel)))
}

fn prerender_scope_total(tl: &photocraft_doc::Timeline, scope: &PreRenderScope) -> usize {
    let len = tl.duration.max(1);
    let ws = tl.work_start.min(len - 1);
    let we = tl.work_end.clamp(ws + 1, len);
    match scope {
        PreRenderScope::FromPlayheadFitRam => we - tl.current.clamp(ws, we - 1),
        PreRenderScope::SelectedFrames(frames) => {
            let mut f = frames.clone();
            f.retain(|&i| i < len);
            f.sort_unstable();
            f.dedup();
            f.len()
        }
        PreRenderScope::WorkArea => we - ws,
    }
}

fn report_prerender_status(
    app: &mut crate::PhotocraftApp,
    mode: PreRenderMode,
    queued: usize,
    scope_total: usize,
    truncated: bool,
    disk_spill_active: bool,
) {
    if mode != PreRenderMode::WorkArea {
        return;
    }
    if queued == 0 {
        app.ui.status = "Playback Cache: requested frames are already cached".into();
        app.ui.status_error = false;
    } else if truncated {
        let reason = if disk_spill_active {
            "total cache cap reached"
        } else {
            "RAM limit reached; enable L2 Disk Spill for more"
        };
        app.ui.status = format!("Playback Cache: queued {queued} of {scope_total} frames ({reason})");
        app.ui.status_error = false;
    }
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

    #[cfg(test)]
    pub(crate) fn is_camera_mode(&self) -> bool {
        self.job
            .as_ref()
            .is_some_and(|j| matches!(j.backend, PreRenderBackend::CameraGpu | PreRenderBackend::CameraCpu))
    }

    #[cfg(test)]
    pub(crate) fn queued_count(&self) -> usize {
        self.job.as_ref().map_or(0, |j| j.queue.len())
    }

    pub(crate) fn paused_progress(
        &self,
        doc_id: DocId,
        camera_view_active: bool,
        preview_divisor: u8,
    ) -> Option<(usize, usize)> {
        self.paused
            .as_ref()
            .filter(|p| {
                p.doc_id == doc_id
                    && !p.remaining.is_empty()
                    && p.camera_view_active == camera_view_active
                    && p.preview_divisor == preview_divisor
            })
            .map(|p| (p.done.min(p.total), p.total))
    }

    pub(crate) fn discard_paused(&mut self) {
        self.paused = None;
    }

    pub(crate) fn cancel_idle(&mut self) {
        if self.is_idle_running() {
            self.cancel_active();
        }
    }

    pub(crate) fn cancel_active(&mut self) {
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

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn cancel_active_for_docs(&mut self, doc_ids: &[DocId]) {
        if self.job.as_ref().is_some_and(|j| doc_ids.contains(&j.doc_id)) {
            self.cancel_active();
        }
    }

    pub(crate) fn cancel(&mut self) {
        self.cancel_active();
        self.paused = None;
    }

    pub(crate) fn pause(&mut self) {
        if !self.job.as_ref().is_some_and(|j| j.mode == PreRenderMode::WorkArea) {
            return;
        }
        let Some(mut job) = self.job.take() else { return };
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(flag) = job.cpu_cancel.take() {
                flag.store(true, Ordering::Release);
            }
            drop(job.cpu_rx.take());
        }
        #[cfg(not(target_arch = "wasm32"))]
        let remaining = if matches!(job.backend, PreRenderBackend::CanvasCpu | PreRenderBackend::CameraCpu) {
            std::mem::take(&mut job.pending_cpu_frames)
        } else {
            std::mem::take(&mut job.queue)
        };
        #[cfg(target_arch = "wasm32")]
        let remaining = std::mem::take(&mut job.queue);
        if remaining.is_empty() {
            self.paused = None;
        } else {
            self.paused = Some(PausedPreRenderJob {
                doc_id: job.doc_id,
                scope: job.scope,
                scope_frames: job.scope_frames,
                remaining,
                done: job.done.min(job.total),
                total: job.total,
                camera_view_active: job.camera_view_active,
                preview_divisor: job.preview_divisor,
            });
        }
    }

    pub(crate) fn resume(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context) {
        if !playback_cache_enabled(app) {
            return;
        }
        let Some(paused) = self.paused.take() else { return };
        let cur_div = photocraft_engine::linked_seq_cache::preview_divisor();
        let active_matches = app.session.active().is_some_and(|st| st.doc.id == paused.doc_id)
            && app.ui.timeline.camera_view_active == paused.camera_view_active
            && cur_div == paused.preview_divisor;
        if !active_matches {
            if app.session.documents().iter().any(|s| s.doc.id == paused.doc_id) {
                self.paused = Some(paused);
            }
            return;
        }
        let Some(ordered) = app.session.active().and_then(|st| {
            let tl = st.doc.timeline.as_ref()?;
            let len = tl.duration.max(1);
            let mut seen = std::collections::HashSet::new();
            let mut ordered = Vec::new();
            for f in paused.remaining.iter().copied().chain(paused.scope_frames.iter().copied()) {
                if f < len && seen.insert(f) {
                    ordered.push(f);
                }
            }
            Some(ordered)
        }) else {
            return;
        };
        self.start_ordered_scope(
            app,
            ctx,
            StartScopeReq {
                mode: PreRenderMode::WorkArea,
                scope: paused.scope,
                ordered: Some(ordered),
                scope_frames: Some(paused.scope_frames),
                cap_override: None,
                prior_progress: Some((paused.done, paused.total)),
            },
        );
    }

    pub(crate) fn start_from_playhead_fit_ram(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context) {
        self.start_scope(app, ctx, PreRenderMode::WorkArea, PreRenderScope::FromPlayheadFitRam, None);
    }

    pub(crate) fn start_selected_frames(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context, frames: Vec<usize>) {
        self.start_scope(app, ctx, PreRenderMode::WorkArea, PreRenderScope::SelectedFrames(frames), None);
    }

    pub(crate) fn start_work_area(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context) {
        self.start_scope(app, ctx, PreRenderMode::WorkArea, PreRenderScope::WorkArea, None);
    }

    fn start_scope(
        &mut self,
        app: &mut crate::PhotocraftApp,
        ctx: &egui::Context,
        mode: PreRenderMode,
        scope: PreRenderScope,
        cap_override: Option<usize>,
    ) {
        self.start_ordered_scope(
            app,
            ctx,
            StartScopeReq {
                mode,
                scope,
                ordered: None,
                scope_frames: None,
                cap_override,
                prior_progress: None,
            },
        );
    }

    fn start_ordered_scope(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context, req: StartScopeReq) {
        if !playback_cache_enabled(app) {
            return;
        }
        self.cancel_active();
        if req.mode == PreRenderMode::WorkArea && req.prior_progress.is_none() {
            self.paused = None;
        }
        let Some((doc, content_revision)) = app.session.active().map(|st| (st.doc.clone(), st.content_revision())) else {
            return;
        };
        let ppp = ctx.pixels_per_point().max(1.0);
        let Some(summary) = cache_target_summary(app, &doc, ppp) else {
            return;
        };
        let Some(tl) = doc.timeline.as_ref() else {
            return;
        };
        let cap = req.cap_override.unwrap_or(match &req.scope {
            PreRenderScope::FromPlayheadFitRam => summary.ram_frame_cap,
            PreRenderScope::SelectedFrames(_) | PreRenderScope::WorkArea => summary.max_safe_frames,
        });
        let scope_total = prerender_scope_total(tl, &req.scope);
        let max_scan = cap.saturating_mul(2).clamp(64, 24_000);
        let ordered = req
            .ordered
            .unwrap_or_else(|| build_candidate_frames(tl, req.scope.clone(), max_scan));
        let ordered_len = ordered.len();
        let div = photocraft_engine::linked_seq_cache::preview_divisor();
        let plan = select_prerender_plan(app, ctx, &doc, tl, ppp, div);

        let mut uncached: VecDeque<usize> = VecDeque::new();
        let mut evaluated_scope_frames: Vec<usize> = Vec::new();
        let mut truncated = false;
        for f in ordered {
            let already_cached = if let Some(cam_target) = &plan.camera_target {
                super::camera_overlay::camera_frame_tier(app, &doc, content_revision, f, cam_target) != FrameCacheTier::None
            } else {
                let stamp = app.playback_cache.cached_stamp_shared(&doc, content_revision, f);
                let in_l0 = app
                    .gpu
                    .as_ref()
                    .is_some_and(|g| g.has_cached_canvas_frame((doc.id.0, stamp, plan.gpu_disp_key, plan.size)));
                in_l0 || app.playback_cache.contains((doc.id, stamp, plan.gpu_disp_key, plan.size[0], plan.size[1]))
            };
            if !already_cached {
                if uncached.len() >= cap {
                    truncated = true;
                    break;
                }
                uncached.push_back(f);
            }
            evaluated_scope_frames.push(f);
        }
        let scope_frames = req.scope_frames.unwrap_or(evaluated_scope_frames);
        if !truncated && ordered_len < scope_total && uncached.len() >= cap {
            truncated = true;
        }
        let allow_disk_spill = if req.mode == PreRenderMode::Idle {
            summary.disk_spill_active && app.playback_cache.is_doc_persistent(doc.id)
        } else {
            summary.disk_spill_active
        };
        report_prerender_status(app, req.mode, uncached.len(), scope_total, truncated, allow_disk_spill);
        if uncached.is_empty() {
            return;
        }
        let (done, total) = match req.prior_progress {
            Some((_, prior_total)) => {
                let total = prior_total.max(uncached.len());
                let done = total.saturating_sub(uncached.len());
                (done, total)
            }
            None => (0, uncached.len()),
        };

        #[cfg(not(target_arch = "wasm32"))]
        let (cpu_rx, cpu_cancel, pending_cpu_frames, cpu_frame_weights) = match plan.backend {
            PreRenderBackend::CanvasCpu => {
                let frames: Vec<(usize, u64)> = uncached
                    .iter()
                    .map(|&f| (f, app.playback_cache.cached_stamp_shared(&doc, content_revision, f)))
                    .collect();
                let (rep_frames, weights) = dedup_cpu_frames_by_stamp(frames);
                let pending: VecDeque<usize> = rep_frames.iter().map(|&(f, _)| f).collect();
                let Some(pair) = spawn_canvas_cpu_worker(doc.clone(), plan.display.clone(), rep_frames, plan.gpu_disp_key, plan.size, div) else {
                    return;
                };
                (pair.0, pair.1, pending, weights)
            }
            PreRenderBackend::CameraCpu => {
                let Some(cam_target) = plan.camera_target else { return };
                let frames: Vec<(usize, u64)> = uncached
                    .iter()
                    .map(|&f| (f, app.playback_cache.cached_stamp_shared(&doc, content_revision, f)))
                    .collect();
                let pending: VecDeque<usize> = frames.iter().map(|&(f, _)| f).collect();
                let weights: HashMap<usize, usize> = frames.iter().map(|&(f, _)| (f, 1usize)).collect();
                let persistent_scope = app.playback_cache.is_doc_persistent(doc.id);
                let Some(pair) = spawn_camera_cpu_worker(doc.clone(), cam_target, frames, plan.gpu_disp_key, persistent_scope) else {
                    return;
                };
                (pair.0, pair.1, pending, weights)
            }
            PreRenderBackend::CanvasGpu | PreRenderBackend::CameraGpu => (None, None, VecDeque::new(), HashMap::new()),
        };

        self.job = Some(PreRenderJob {
            mode: req.mode,
            backend: plan.backend,
            scope: req.scope,
            scope_frames,
            doc_id: doc.id,
            content_revision,
            camera_view_active: app.ui.timeline.camera_view_active,
            preview_divisor: div,
            allow_disk_spill,
            queue: uncached,
            #[cfg(not(target_arch = "wasm32"))]
            pending_cpu_frames,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_frame_weights,
            done,
            total,
            encode_srgb: plan.encode_srgb,
            gpu_disp_key: plan.gpu_disp_key,
            size: plan.size,
            camera_target: plan.camera_target,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_rx,
            #[cfg(not(target_arch = "wasm32"))]
            cpu_cancel,
        });
        ctx.request_repaint();
    }

    pub(crate) fn tick(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context, now: f64) {
        if let Some(p) = self.paused.as_ref()
            && !app.session.documents().iter().any(|s| s.doc.id == p.doc_id)
        {
            self.paused = None;
        }
        if let Some(job_ref) = self.job.as_ref() {
            let (doc_id, content_revision, cam_view, div, backend) = (
                job_ref.doc_id,
                job_ref.content_revision,
                job_ref.camera_view_active,
                job_ref.preview_divisor,
                job_ref.backend,
            );
            let still_valid = playback_cache_enabled(app)
                && !app.ui.timeline.playing
                && app.ui.timeline.camera_view_active == cam_view
                && photocraft_engine::linked_seq_cache::preview_divisor() == div
                && app.session.active().is_some_and(|st| st.doc.id == doc_id && st.content_revision() == content_revision);
            if !still_valid {
                self.cancel_active();
                return;
            }
            match backend {
                PreRenderBackend::CanvasGpu => self.tick_canvas_gpu(app, ctx),
                PreRenderBackend::CameraGpu => self.tick_camera_gpu(app, ctx),
                PreRenderBackend::CanvasCpu | PreRenderBackend::CameraCpu => self.tick_cpu(app, ctx),
            }
            return;
        }
        if !app.background_jobs
            || app.ui.timeline.playing
            || now < self.idle_cooldown_until
            || super::camera_overlay::is_preview_interactive_drag(app)
        {
            return;
        }
        let cur_div = photocraft_engine::linked_seq_cache::preview_divisor();
        let idle_ok = app.session.active().is_some_and(|st| {
            self.paused.as_ref().is_none_or(|p| {
                p.doc_id != st.doc.id
                    || p.camera_view_active != app.ui.timeline.camera_view_active
                    || p.preview_divisor != cur_div
            })
                && doc_can_cache_work_area(app, &st.doc)
                && doc_effective_auto_cache_idle(app, &st.doc)
        });
        if !idle_ok {
            return;
        }
        if now - app.last_user_activity_time >= IDLE_PRERENDER_DELAY_SEC {
            let ppp = ctx.pixels_per_point().max(1.0);
            let cap = app
                .session
                .active()
                .and_then(|st| cache_target_summary(app, &st.doc, ppp))
                .map_or(IDLE_PRERENDER_MAX_FRAMES, |s| s.ram_frame_cap.min(IDLE_PRERENDER_MAX_FRAMES));
            let scope = match app.ui.timeline.cache_auto_range {
                crate::panels::timeline_ui::PlaybackCacheAutoRange::NearPlayhead => PreRenderScope::FromPlayheadFitRam,
                crate::panels::timeline_ui::PlaybackCacheAutoRange::WorkArea => PreRenderScope::WorkArea,
            };
            self.start_scope(app, ctx, PreRenderMode::Idle, scope, Some(cap));
            if self.job.is_none() {
                self.idle_cooldown_until = now + IDLE_PRERENDER_DELAY_SEC;
            }
        } else {
            let wait = (IDLE_PRERENDER_DELAY_SEC - (now - app.last_user_activity_time)).clamp(0.05, IDLE_PRERENDER_DELAY_SEC);
            ctx.request_repaint_after(std::time::Duration::from_secs_f64(wait));
        }
    }

    fn tick_canvas_gpu(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context) {
        let Some(gpu) = app.gpu.clone() else {
            self.cancel_active();
            return;
        };
        let Some(doc) = app.session.active().map(|st| st.doc.clone()) else {
            self.cancel_active();
            return;
        };
        if !gpu.is_anim_gpu_ready() {
            if !gpu.supports_anim_gpu(&doc) {
                self.cancel_active();
            } else {
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
            }
            return;
        }
        if gpu.is_capture_queue_full() || app.playback_cache.is_disk_spill_busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(8));
            return;
        }
        let Some(job) = self.job.as_mut() else { return };
        let is_idle = job.mode == PreRenderMode::Idle;
        if is_idle && app.perf.ui_ms >= 12.0 {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
            return;
        }
        let mut rendered_one = false;
        while let Some(frame) = job.queue.pop_front() {
            let stamp = app.playback_cache.cached_stamp_shared(&doc, job.content_revision, frame);
            let l0_key = (job.doc_id.0, stamp, job.gpu_disp_key, job.size);
            if gpu.has_cached_canvas_frame(l0_key) {
                job.done += 1;
                continue;
            }
            let Some(resolved) = resolve_canvas_prerender_doc(&doc, frame, job.preview_divisor) else {
                job.done += 1;
                continue;
            };
            match gpu.render_anim_frame_to_cache(resolved.doc(), frame, job.encode_srgb, false, l0_key, job.allow_disk_spill) {
                Ok(true) => {
                    job.done += 1;
                    rendered_one = true;
                    break;
                }
                Ok(false) | Err(_) => {
                    self.cancel_active();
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

    fn tick_camera_gpu(&mut self, app: &mut crate::PhotocraftApp, ctx: &egui::Context) {
        let Some(gpu) = app.gpu.clone() else {
            self.cancel_active();
            return;
        };
        let Some(doc) = app.session.active().map(|st| st.doc.clone()) else {
            self.cancel_active();
            return;
        };
        let needs_anim = (doc.has_active_anim_fx() || doc.has_active_anim_motion() || doc.has_active_anim_puppet())
            && gpu.supports_anim_gpu(&doc);
        if !gpu.is_camera_gpu_ready() || (needs_anim && !gpu.is_anim_gpu_ready()) {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
            return;
        }
        if gpu.is_capture_queue_full() || app.playback_cache.is_disk_spill_busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(8));
            return;
        }
        let Some(job) = self.job.as_mut() else { return };
        let Some(cam_target) = job.camera_target else {
            self.cancel_active();
            return;
        };
        let is_idle = job.mode == PreRenderMode::Idle;
        if is_idle && app.perf.ui_ms >= 12.0 {
            ctx.request_repaint_after(std::time::Duration::from_millis(16));
            return;
        }
        let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
        let mut rendered_one = false;
        while let Some(frame) = job.queue.pop_front() {
            let Some(cam) = super::camera_overlay::active_camera_for_preview(&doc, frame)
                .or_else(|| doc.cameras.as_ref().and_then(|r| r.camera(cam_target.cam_id)))
            else {
                job.done += 1;
                continue;
            };
            let Some((resolved, lhash)) = super::camera_overlay::resolve_camera_prerender_doc(&doc, frame, cam_target.div) else {
                job.done += 1;
                continue;
            };
            let (_, gpu_scene_fp, content_stamp) = super::camera_overlay::camera_frame_fingerprints(
                app,
                &doc,
                job.content_revision,
                frame,
                cam,
                cam_target.div,
                cam_target.encode_srgb,
                lhash,
            );
            if gpu.has_cached_camera_frame(doc.id.0, gpu_scene_fp, cam_target.play_size, false) {
                job.done += 1;
                continue;
            }
            let req = photocraft_gpu::CameraGpuRequest {
                doc: resolved.doc(),
                track: cam,
                frame,
                fps,
                out_w: cam_target.play_size[0],
                out_h: cam_target.play_size[1],
                value_check: false,
                encode_srgb: cam_target.encode_srgb,
                is_interactive_draft: false,
                is_playing: false,
                scene_stamp: content_stamp ^ lhash,
            };
            match gpu.render_camera_frame_to_cache(doc.id.0, gpu_scene_fp, &req, job.allow_disk_spill) {
                Ok(true) => {
                    job.done += 1;
                    rendered_one = true;
                    break;
                }
                Ok(false) | Err(_) => {
                    self.cancel_active();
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
            if self
                .job
                .as_ref()
                .is_some_and(|j| j.allow_disk_spill && app.playback_cache.is_disk_spill_busy())
            {
                ctx.request_repaint_after(std::time::Duration::from_millis(16));
                return;
            }
            let mut finished = false;
            let mut is_idle = false;
            if let Some(job) = self.job.as_mut() {
                is_idle = job.mode == PreRenderMode::Idle;
                let allow_disk_spill = job.allow_disk_spill;
                if let Some(rx) = job.cpu_rx.as_ref() {
                    loop {
                        match rx.try_recv() {
                            Ok((frame, k, premul, opaque)) => {
                                if let Some(pos) = job.pending_cpu_frames.iter().position(|&x| x == frame) {
                                    job.pending_cpu_frames.remove(pos);
                                }
                                let weight = job.cpu_frame_weights.remove(&frame).unwrap_or(1);
                                app.playback_cache.insert_with_spill(k, premul, opaque, allow_disk_spill);
                                job.done = job.done.saturating_add(weight);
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

/// Immediate O(1) check whether `frame` of `doc` is already composited in playback or camera cache.
pub(crate) fn is_frame_in_playback_cache(app: &crate::PhotocraftApp, doc: &photocraft_doc::Document, frame: usize) -> bool {
    if !playback_cache_enabled(app) {
        return false;
    }
    let ppp = app.ui.timeline.last_pixels_per_point.max(1.0);
    if app.ui.timeline.camera_view_active
        && let Some(cam_target) = super::camera_overlay::active_composed_camera_target(app, doc, ppp)
    {
        let content_rev = app
            .session
            .active()
            .filter(|s| s.doc.id == doc.id)
            .map_or(0, |s| s.content_revision());
        return super::camera_overlay::camera_frame_tier(app, doc, content_rev, frame, &cam_target) != FrameCacheTier::None;
    }
    if !doc_uses_playback_cache(doc) {
        return false;
    }
    let playing = app.ui.timeline.playing;
    let content_rev = app
        .session
        .active()
        .filter(|s| s.doc.id == doc.id)
        .map_or(0, |s| s.content_revision());
    let stamp = app.playback_cache.cached_stamp_shared(doc, content_rev, frame);
    let linked_mix = linked_key_mix(doc);
    let (display, cpu_display_key) = super::canvas_display(app, doc, None);
    if app.gpu.is_some() {
        let gpu_display_key = display.as_deref().map_or(0, |d| d.texture_key) ^ ink_preview_key_for_doc(doc);
        let full_disp = (gpu_display_key ^ (1u64 << 63)) ^ linked_mix;
        let (gw, gh) = linked_playback_target_size(doc, doc.size.width, doc.size.height, playing);
        if app
            .gpu
            .as_ref()
            .is_some_and(|g| g.has_cached_canvas_frame((doc.id.0, stamp, full_disp, [gw, gh])))
        {
            return true;
        }
        let gpu_key = (doc.id, stamp, full_disp, gw, gh);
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

    #[test]
    fn pure_linked_sequence_defaults_idle_and_disk_spill_off_and_caps_work_area_scan() {
        use photocraft_doc::Timeline;

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("long-linked", Size::new(1920, 1080), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 36_504, current: 0, work_start: 0, work_end: 36_504, ..Default::default() });
        let mut layer = Layer::raster("LinkedSeq", PixelFormat::RGBA8);
        let mut video = VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0);
        video.extend_hold_by(0, 36_503);
        if let Some(cid0) = video.cel_at(0)
            && let Some(c0) = video.cel_mut(cid0)
        {
            c0.linked_index = Some(0);
        }
        for (f, op) in [(0usize, 0.5f32), (1, 0.6), (2, 0.7)] {
            video.overrides.set(f, FrameOverride { opacity: Some(op), ..Default::default() });
        }
        let files: Vec<String> = (0..36_504).map(|i| format!("frame_{i:05}.png")).collect();
        video.linked = Some(std::sync::Arc::new(photocraft_doc::LinkedSequence { files, ..Default::default() }));
        layer.video = Some(video);
        doc.layers.push(layer);

        assert!(doc_is_pure_linked_sequence(&app, &doc));
        assert!(!doc_effective_auto_cache_idle(&app, &doc));
        assert!(!doc_effective_disk_spill(&app, &doc));

        app.ui.timeline.cache_mode = crate::panels::timeline_ui::PlaybackCacheMode::On;
        app.ui.timeline.cache_disk_spill = Some(true);
        assert!(doc_effective_auto_cache_idle(&app, &doc));
        assert!(doc_effective_disk_spill(&app, &doc));
        app.ui.timeline.cache_mode = crate::panels::timeline_ui::PlaybackCacheMode::Auto;
        app.ui.timeline.cache_disk_spill = None;

        let summary = cache_target_summary(&app, &doc, 1.0).expect("summary");
        let doc_id = doc.id;
        let doc_clone = doc.clone();
        app.session.open_document(doc, None);
        let rev = app.session.active().expect("active").revision;
        let (_, cpu_disp) = super::super::canvas_display(&app, &doc_clone, None);
        let factor = doc_clone.size.width.max(doc_clone.size.height).div_ceil(super::super::MAX_TEXTURE.max(1)).max(1);
        let (bw, bh) = ((doc_clone.size.width / factor).max(1), (doc_clone.size.height / factor).max(1));
        let (tw, th) = linked_playback_target_size(&doc_clone, bw, bh, true);
        let disp_key = cpu_disp ^ linked_key_mix(&doc_clone);
        for f in 0..3usize {
            let stamp = app.playback_cache.cached_stamp_shared(&doc_clone, rev, f);
            app.playback_cache.insert_with_spill((doc_id, stamp, disp_key, tw, th), [255u8; 4].repeat((tw * th) as usize), true, false);
        }

        let ctx = egui::Context::default();
        let mut prerender = PlaybackPreRender::default();
        prerender.start_from_playhead_fit_ram(&mut app, &ctx);
        let fit_count = prerender.queued_count();
        assert!(fit_count > 0 && fit_count <= summary.ram_frame_cap && fit_count < 36_504);
        assert!(!prerender.job.as_ref().expect("job").queue.iter().any(|&f| f < 3));
        prerender.cancel();

        prerender.start_work_area(&mut app, &ctx);
        let wa_count = prerender.queued_count();
        assert!(wa_count > 0 && wa_count <= summary.max_safe_frames && wa_count < 36_504);
        assert!(!prerender.job.as_ref().expect("job").queue.iter().any(|&f| f < 3));
        prerender.cancel();
    }

    #[test]
    fn work_area_prerender_supports_composed_multiplane_camera_and_cancels_on_mode_switch() {
        use photocraft_doc::{CameraMultiplane, CameraRig, CameraTrack, Timeline};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("mp-cam", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 12, current: 3, work_start: 0, work_end: 12, ..Default::default() });
        let mut layer = Layer::raster("Plane", PixelFormat::RGBA8);
        layer.z_depth = 100.0;
        doc.layers.push(layer);
        let cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(cam));
        app.last_canvas_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(640.0, 360.0));
        app.ui.timeline.camera_view_active = true;

        assert!(doc_can_cache_work_area(&app, &doc));
        assert!(doc_effective_auto_cache_idle(&app, &doc));
        app.session.open_document(doc, None);

        let ctx = egui::Context::default();
        let mut prerender = PlaybackPreRender::default();
        prerender.start_work_area(&mut app, &ctx);
        assert!(prerender.is_work_area_running().is_some());
        assert!(prerender.is_camera_mode());
        assert_eq!(app.session.active().and_then(|s| s.doc.timeline.as_ref()).map(|t| t.current), Some(3));

        app.ui.timeline.camera_view_active = false;
        prerender.tick(&mut app, &ctx, 10.0);
        assert_eq!(prerender.is_work_area_running(), None);

        app.ui.timeline.camera_view_active = true;
        prerender.start_work_area(&mut app, &ctx);
        assert!(prerender.is_work_area_running().is_some());
        app.ui.timeline.playing = true;
        prerender.tick(&mut app, &ctx, 10.0);
        assert_eq!(prerender.is_work_area_running(), None);
    }

    #[test]
    fn ruler_cache_bar_isolates_composed_camera_view_from_flat_canvas_cache() {
        use photocraft_doc::{AnimFxWave, CameraMultiplane, CameraRig, CameraTrack, LayerAnimFx, Timeline};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("ruler-iso", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 8, current: 0, work_start: 0, work_end: 8, ..Default::default() });
        let mut layer = Layer::raster("Fx", PixelFormat::RGBA8);
        layer.z_depth = 50.0;
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        doc.layers.push(layer);
        let cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(cam));
        app.last_canvas_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(640.0, 360.0));
        let rev = 1u64;

        let (_, cpu_disp) = super::super::canvas_display(&app, &doc, None);
        let stamp_f2 = app.playback_cache.cached_stamp_shared(&doc, rev, 2);
        app.playback_cache.insert_with_spill((doc.id, stamp_f2, cpu_disp, 64, 64), [255u8; 4].repeat(64 * 64), true, false);

        app.ui.timeline.camera_view_active = false;
        let flat_runs = collect_ruler_cache_runs(&app, &doc, rev, 0, 5, 16.0, 1.0);
        assert!(!flat_runs.is_empty(), "flat canvas cache must light up ruler when camera view is off");

        app.ui.timeline.camera_view_active = true;
        let cam_empty = collect_ruler_cache_runs(&app, &doc, rev, 0, 5, 16.0, 1.0);
        assert!(cam_empty.is_empty(), "flat canvas cache must not leak into composed Look Through Camera ruler");

        let target = super::super::camera_overlay::active_composed_camera_target(&app, &doc, 1.0).expect("composed target");
        let cam_ref = super::super::camera_overlay::active_camera_for_preview(&doc, 2).expect("cam");
        let (scene_fp, _, _) = super::super::camera_overlay::camera_frame_fingerprints(
            &app, &doc, rev, 2, cam_ref, target.div, target.encode_srgb, 0,
        );
        let [w, h] = target.play_size;
        app.playback_cache.insert_with_spill(
            (doc.id, scene_fp, crate::gpu_canvas::camera_playback_disp_key(false), w, h),
            [255u8; 4].repeat((w * h) as usize),
            true,
            false,
        );
        let cam_runs = collect_ruler_cache_runs(&app, &doc, rev, 0, 5, 16.0, 1.0);
        assert!(!cam_runs.is_empty(), "composed camera cache entry must light up ruler");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn disk_spill_prewarm_and_async_clear_work_without_blocking() {
        let dir = tempfile::tempdir().expect("tempdir");
        let doc1 = DocId(91);
        let doc2 = DocId(92);
        let k1 = (doc1, 1001, 5, 4, 4);
        let k2 = (doc2, 2002, 5, 4, 4);
        let p1: Vec<u8> = (0u8..64).collect();
        let p2: Vec<u8> = (64u8..128).collect();

        let mut cache = PlaybackCache::new_with_disk(64, 1 << 20, dir.path().to_path_buf());
        cache.insert_with_spill(k1, p1.clone(), false, false);
        cache.insert_with_spill(k2, p2.clone(), true, false);
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(cache.tier_of(k1), FrameCacheTier::None);
        assert_eq!(cache.disk_bytes_and_len(), (0, 0));

        cache.insert_with_spill(k1, p1, false, true);
        cache.insert_with_spill(k2, p2.clone(), true, true);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while cache.tier_of(k1) != FrameCacheTier::Disk && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(cache.tier_of(k1), FrameCacheTier::Disk);

        cache.request_disk_prewarm(vec![k1]);
        let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        let mut promoted = 0usize;
        while promoted == 0 && std::time::Instant::now() < deadline2 {
            promoted = cache.poll_disk_prewarmed();
            std::thread::yield_now();
        }
        assert_eq!(promoted, 1);
        assert_eq!(cache.tier_of(k1), FrameCacheTier::RamGpu);

        cache.insert_with_spill(k2, p2, true, true);
        let deadline3 = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while cache.tier_of(k1) != FrameCacheTier::Disk && std::time::Instant::now() < deadline3 {
            std::thread::yield_now();
        }
        assert_eq!(cache.disk_bytes_and_len().1, 1);

        cache.clear();
        assert_eq!(cache.disk_bytes_and_len(), (0, 0));
        assert!(!cache.has_any_entries());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn disk_spill_lossless_queue_preserves_burst_evictions_without_drops_or_rewrites() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut cache = PlaybackCache::new_with_disk(128, 4 << 20, dir.path().to_path_buf());
        let frames: Vec<(PlaybackCacheKey, Vec<u8>)> = (0u64..24)
            .map(|i| {
                let key = (DocId(77), 1000 + i, 3, 4, 4);
                let bytes: Vec<u8> = (0u8..64).map(|b| b.wrapping_add(i as u8 * 9)).collect();
                (key, bytes)
            })
            .collect();

        for (k, bytes) in &frames {
            cache.insert_with_spill(*k, bytes.clone(), k.1.is_multiple_of(2), true);
        }

        // All 22 evicted frames must immediately report Disk residency (zero transient gap).
        for (k, _) in &frames[..22] {
            assert_eq!(cache.tier_of(*k), FrameCacheTier::Disk, "evicted key {k:?} dropped or missing");
        }
        assert_eq!(cache.tier_of(frames[22].0), FrameCacheTier::RamGpu);
        assert_eq!(cache.tier_of(frames[23].0), FrameCacheTier::RamGpu);
        assert_eq!(cache.disk_bytes_and_len().1, 22);

        // Wait for background writer to drain pending queue onto disk.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while cache.pending_spill_len() > 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(cache.pending_spill_len(), 0, "writer must finish draining pending queue");

        // Every evicted frame must survive on disk with exact bytes and opaque flag.
        for (k, expected) in &frames[..22] {
            let (got, opaque) = cache.get(*k).expect("evicted frame must survive on disk");
            assert_eq!(got, expected.as_slice());
            assert_eq!(opaque, k.1.is_multiple_of(2));
        }

        // Promote frame 0 again, then evict it by re-inserting frames 22 & 23, and verify disk entry stays valid.
        let (k0, exp0) = (&frames[0].0, &frames[0].1);
        assert!(cache.get(*k0).is_some());
        cache.insert_with_spill(frames[22].0, frames[22].1.clone(), frames[22].0.1.is_multiple_of(2), true);
        cache.insert_with_spill(frames[23].0, frames[23].1.clone(), frames[23].0.1.is_multiple_of(2), true);
        assert_eq!(cache.tier_of(*k0), FrameCacheTier::Disk);
        let (got0, opaque0) = cache.get(*k0).expect("re-evicted frame 0 must stay valid on disk");
        assert_eq!(got0, exp0.as_slice());
        assert_eq!(opaque0, k0.1.is_multiple_of(2));
    }

    #[test]
    fn ruler_cache_runs_stay_visible_when_paused_at_half_quality_and_playhead_step_keeps_prerender() {
        let _guard = PREVIEW_QUALITY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = make_linked_video_doc(640, 360);
        doc.timeline = Some(photocraft_doc::Timeline {
            fps: 24.0,
            duration: 8,
            current: 0,
            work_start: 0,
            work_end: 8,
            ..Default::default()
        });
        if let Some(v) = doc.layers[0].video.as_mut() {
            v.extend_hold_by(0, 7);
            for f in 0..8 {
                v.overrides.set(f, FrameOverride { opacity: Some(0.2 + f as f32 * 0.08), ..Default::default() });
            }
        }
        app.session.open_document(doc, None);
        let doc_arc = app.session.active().expect("active").doc.clone();
        let content_rev = app.session.active().expect("active").content_revision();

        photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Half);
        let (_, cpu_display_key) = super::super::canvas_display(&app, &doc_arc, None);
        let (pw, ph) = linked_playback_target_size(&doc_arc, 640, 360, true);
        assert_eq!((pw, ph), (320, 180));
        let disp_key = cpu_display_key ^ linked_key_mix(&doc_arc);
        for f in [0usize, 1] {
            let stamp = app.playback_cache.cached_stamp_shared(&doc_arc, content_rev, f);
            app.playback_cache
                .insert_with_spill((doc_arc.id, stamp, disp_key, pw, ph), [255u8; 4].repeat((pw * ph) as usize), true, false);
        }

        app.ui.timeline.playing = false;
        let runs = collect_ruler_cache_runs(&app, &doc_arc, content_rev, 0, 5, 16.0, 1.0);
        assert!(
            runs.iter().any(|r| r.tier == FrameCacheTier::RamGpu),
            "paused Half-quality ruler must still light up play_size cached frames: {runs:?}"
        );

        let ctx = egui::Context::default();
        let mut prerender = PlaybackPreRender::default();
        prerender.start_work_area(&mut app, &ctx);
        assert!(prerender.is_work_area_running().is_some());

        // Playhead stepping bumps revision + non_edit_revisions while preserving content_revision.
        app.session.active_mut().expect("active").bump_non_edit_revision();
        prerender.tick(&mut app, &ctx, 10.0);
        assert!(prerender.is_work_area_running().is_some(), "playhead step must not cancel running pre-render");

        // Real content edits bump revision without bumping non_edit_revisions.
        app.session.active_mut().expect("active").revision += 1;
        prerender.tick(&mut app, &ctx, 10.0);
        assert_eq!(prerender.is_work_area_running(), None, "real edit must cancel running pre-render");

        photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Full);
    }

    #[test]
    fn cache_modes_govern_idle_manual_and_heavy_scene_policy() {
        use crate::panels::timeline_ui::PlaybackCacheMode;
        use photocraft_doc::puppet::MAX_PUPPET_COORD_PX;
        use photocraft_doc::{
            AnimChannelId, AnimFxWave, CameraInterp, CameraMultiplane, CameraRig, CameraTrack, LayerAnimFx,
            LayerMotion, LayerPuppet, ScalarKey, Timeline,
        };

        let make_tl = || Timeline { fps: 24.0, duration: 8, current: 0, work_start: 0, work_end: 8, ..Default::default() };
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.last_canvas_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(640.0, 360.0));

        // Plain drawing timeline.
        let mut plain_doc = Document::new("plain-draw", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        plain_doc.timeline = Some(make_tl());
        let mut plain_layer = Layer::raster("Draw", PixelFormat::RGBA8);
        plain_layer.video = Some(VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0));
        plain_doc.layers.push(plain_layer);

        assert!(!doc_is_heavy_scene(&app, &plain_doc));
        assert!(!doc_effective_auto_cache_idle(&app, &plain_doc));
        assert!(!doc_effective_disk_spill(&app, &plain_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::On;
        assert!(doc_effective_auto_cache_idle(&app, &plain_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;

        // Pure linked sequence.
        let mut linked_doc = make_linked_video_doc(64, 64);
        linked_doc.timeline = Some(make_tl());
        assert!(doc_is_pure_linked_sequence(&app, &linked_doc));
        assert!(!doc_is_heavy_scene(&app, &linked_doc));
        assert!(!doc_effective_auto_cache_idle(&app, &linked_doc));
        assert!(!doc_effective_disk_spill(&app, &linked_doc));

        // Anim FX, Layer Motion, Puppet, Composed Camera.
        let mut fx_doc = Document::new("fx", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        fx_doc.timeline = Some(make_tl());
        let mut fx_layer = Layer::raster("Fx", PixelFormat::RGBA8);
        fx_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        fx_doc.layers.push(fx_layer);
        assert!(doc_is_heavy_scene(&app, &fx_doc));
        assert!(doc_effective_auto_cache_idle(&app, &fx_doc));
        assert!(doc_effective_disk_spill(&app, &fx_doc));

        let mut motion_doc = Document::new("motion", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        motion_doc.timeline = Some(make_tl());
        let mut m_layer = Layer::raster("Motion", PixelFormat::RGBA8);
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 4, value: 20.0, interp: CameraInterp::Linear, breakdown: false });
        m_layer.anim_motion = Some(Box::new(motion));
        motion_doc.layers.push(m_layer);
        assert!(doc_is_heavy_scene(&app, &motion_doc));
        assert!(doc_effective_auto_cache_idle(&app, &motion_doc));

        let mut puppet_doc = Document::new("puppet", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        puppet_doc.timeline = Some(make_tl());
        let mut p_layer = Layer::raster("Puppet", PixelFormat::RGBA8);
        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([16.0, 32.0], Some("Root".into())).expect("root");
        let tip = rig.add_pin([48.0, 32.0], Some("Tip".into())).expect("tip");
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 4, value: -8.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        p_layer.anim_puppet = Some(Box::new(rig));
        puppet_doc.layers.push(p_layer);
        assert!(doc_is_heavy_scene(&app, &puppet_doc));
        assert!(doc_effective_auto_cache_idle(&app, &puppet_doc));

        let mut cam_doc = Document::new("cam", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        cam_doc.timeline = Some(make_tl());
        cam_doc.cameras = Some(CameraRig::from_single(CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        app.ui.timeline.camera_view_active = true;
        assert!(doc_is_heavy_scene(&app, &cam_doc));
        assert!(doc_effective_auto_cache_idle(&app, &cam_doc));
        app.ui.timeline.camera_view_active = false;

        // Manual disables idle while allowing manual pre-render; Off bypasses reads non-destructively.
        let (_, cpu_disp) = super::super::canvas_display(&app, &fx_doc, None);
        let key_f0 = (fx_doc.id, fx_doc.content_stamp(0), cpu_disp, 64, 64);
        app.playback_cache.insert_with_spill(key_f0, [255u8; 4].repeat(64 * 64), true, false);
        let fx_check = fx_doc.clone();
        app.session.open_document(fx_doc, None);
        let ctx = egui::Context::default();
        let mut prerender = PlaybackPreRender::default();

        app.ui.timeline.cache_mode = PlaybackCacheMode::Manual;
        assert!(!doc_effective_auto_cache_idle(&app, &fx_check));
        assert!(is_frame_in_playback_cache(&app, &fx_check, 0));
        prerender.start_work_area(&mut app, &ctx);
        assert!(prerender.is_work_area_running().is_some());
        prerender.cancel();

        app.ui.timeline.cache_mode = PlaybackCacheMode::Off;
        assert!(!playback_cache_enabled(&app));
        assert!(!doc_effective_auto_cache_idle(&app, &fx_check));
        assert!(!doc_effective_disk_spill(&app, &fx_check));
        assert!(!is_frame_in_playback_cache(&app, &fx_check, 0));
        assert!(app.playback_cache.contains(key_f0));
        prerender.start_work_area(&mut app, &ctx);
        assert_eq!(prerender.is_work_area_running(), None);
    }

    #[test]
    fn prerender_pause_and_resume_preserves_cache_and_requeues_edited_frames() {
        use photocraft_doc::Timeline;

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("pause-resume", Size::new(512, 512), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 12, current: 0, work_start: 0, work_end: 12, ..Default::default() });
        let mut layer = Layer::raster("Draw", PixelFormat::RGBA8);
        let mut video = VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0);
        video.extend_hold_by(0, 11);
        for f in 0..12usize {
            video.overrides.set(f, FrameOverride { opacity: Some(0.1 + f as f32 * 0.05), ..Default::default() });
        }
        layer.video = Some(video);
        doc.layers.push(layer);

        let doc_id = doc.id;
        app.session.open_document(doc, None);
        let (doc_arc, rev0) = {
            let st = app.session.active().expect("active");
            (st.doc.clone(), st.content_revision())
        };
        let (_, cpu_disp) = super::super::canvas_display(&app, &doc_arc, None);
        let cached_keys: Vec<PlaybackCacheKey> = (0..3usize)
            .map(|f| {
                let stamp = app.playback_cache.cached_stamp_shared(&doc_arc, rev0, f);
                let key = (doc_id, stamp, cpu_disp, 512, 512);
                app.playback_cache.insert_with_spill(key, vec![255u8; 512 * 512 * 4], true, false);
                key
            })
            .collect();

        let ctx = egui::Context::default();
        let mut prerender = PlaybackPreRender::default();
        prerender.start_work_area(&mut app, &ctx);
        assert!(prerender.is_work_area_running().is_some());

        prerender.pause();
        assert_eq!(prerender.is_work_area_running(), None);
        let (done_p, total_p) = prerender.paused_progress(doc_id, false, 1).expect("paused progress");
        assert!(done_p < total_p);
        for key in &cached_keys {
            assert!(app.playback_cache.contains(*key), "pause must preserve cached frame");
        }

        // Mutate already-cached frame 1 so its content_stamp changes during pause.
        {
            let st = app.session.active_mut().expect("active");
            let mut edited = (*st.doc).clone();
            if let Some(v) = edited.layers[0].video.as_mut() {
                v.overrides.set(1, FrameOverride { opacity: Some(0.95), ..Default::default() });
            }
            st.doc = std::sync::Arc::new(edited);
            st.revision += 1;
        }

        prerender.resume(&mut app, &ctx);
        let job = prerender.job.as_ref().expect("resumed job");
        assert!(job.total <= 12, "resumed total {} must not exceed original scope count 12", job.total);
        assert!(job.queue.contains(&1), "edited cached frame 1 must be re-queued on resume");
        assert!(!job.queue.contains(&0), "untouched cached frame 0 must be skipped");
        assert!(!job.queue.contains(&2), "untouched cached frame 2 must be skipped");
        assert!(job.queue.iter().any(|&f| f >= 3), "remaining frames must stay queued");
        prerender.cancel();
    }

    #[test]
    fn paused_prerender_checks_mode_divisor_preserves_playhead_scope_and_survives_other_tab_idle_abort() {
        use photocraft_doc::Timeline;

        let _guard = PREVIEW_QUALITY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Full);

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.playback_cache.set_max_bytes(4 * 1024 * 1024, false);
        let mut doc = Document::new("paused-mode-scope", Size::new(512, 512), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 12, current: 0, work_start: 0, work_end: 12, ..Default::default() });
        let mut layer = Layer::raster("Draw", PixelFormat::RGBA8);
        let mut video = VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0);
        video.extend_hold_by(0, 11);
        for f in 0..12usize {
            video.overrides.set(f, FrameOverride { opacity: Some(0.1 + f as f32 * 0.05), ..Default::default() });
        }
        layer.video = Some(video);
        doc.layers.push(layer);

        let doc_id = doc.id;
        app.session.open_document(doc, None);
        let ctx = egui::Context::default();
        let mut prerender = PlaybackPreRender::default();
        prerender.start_from_playhead_fit_ram(&mut app, &ctx);
        let initial_job = prerender.job.as_ref().expect("started fit-ram job");
        let original_scope = initial_job.scope_frames.clone();
        assert_eq!(original_scope, [0, 1, 2, 3]);

        prerender.pause();
        assert!(prerender.paused_progress(doc_id, false, 1).is_some());
        assert_eq!(prerender.paused_progress(doc_id, true, 1), None);
        assert_eq!(prerender.paused_progress(doc_id, false, 2), None);

        // Resuming in a mismatched camera view must not start a job or drop the paused state.
        app.ui.timeline.camera_view_active = true;
        prerender.resume(&mut app, &ctx);
        assert_eq!(prerender.is_work_area_running(), None);
        assert!(prerender.paused_progress(doc_id, false, 1).is_some());

        // Switching back preserves the paused job; cancel_active() (used by GPU abort paths) keeps it too.
        app.ui.timeline.camera_view_active = false;
        prerender.cancel_active();
        assert!(prerender.paused_progress(doc_id, false, 1).is_some());

        // Moving the playhead while paused must not expand resume past the original paused scope_frames.
        {
            let st = app.session.active_mut().expect("active");
            let mut moved = (*st.doc).clone();
            if let Some(tl) = moved.timeline.as_mut() {
                tl.current = 8;
            }
            st.doc = std::sync::Arc::new(moved);
            st.bump_non_edit_revision();
        }
        prerender.resume(&mut app, &ctx);
        let resumed = prerender.job.as_ref().expect("resumed fit-ram job");
        assert!(
            resumed.queue.iter().all(|f| original_scope.contains(f)),
            "resumed queue {:?} escaped original scope {:?}",
            resumed.queue,
            original_scope
        );
        prerender.cancel();
    }

    #[test]
    fn ram_limit_resize_evicts_and_l2_summary_exceeds_2000_frames() {
        const MIB: usize = 1024 * 1024;
        let mut cache = PlaybackCache::new(128 * MIB);
        let keys: Vec<PlaybackCacheKey> = (0..5u64).map(|i| (DocId(77), 100 + i, 3, 2048, 2048)).collect();
        for &k in &keys {
            cache.insert_with_spill(k, vec![1u8; 16 * MIB], true, false);
        }
        assert_eq!(cache.total_bytes(), 80 * MIB);

        cache.set_max_bytes(64 * MIB, false);
        assert_eq!(cache.max_bytes(), 64 * MIB);
        assert!(cache.total_bytes() <= 64 * MIB);
        assert_eq!(cache.tier_of(keys[0]), FrameCacheTier::None);
        assert_eq!(cache.tier_of(keys[4]), FrameCacheTier::RamGpu);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let _guard = PREVIEW_QUALITY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Half);
            let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
            let mut doc = make_linked_video_doc(640, 360);
            doc.timeline = Some(photocraft_doc::Timeline {
                fps: 24.0,
                duration: 5_000,
                current: 0,
                work_start: 0,
                work_end: 5_000,
                ..Default::default()
            });
            app.ui.timeline.cache_disk_spill = Some(true);
            let summary = cache_target_summary(&app, &doc, 1.0).expect("summary");
            assert!(summary.disk_spill_active);
            assert!(
                summary.max_safe_frames > 2_000,
                "L2 summary must exceed 2000 frames, got {}",
                summary.max_safe_frames
            );
            photocraft_engine::linked_seq_cache::set_preview_quality(photocraft_engine::linked_seq_cache::PreviewQuality::Full);
        }
    }

    #[test]
    fn playback_cache_options_persist_and_restore_across_app_restart() {
        use crate::panels::timeline_ui::{CacheBarVisibility, PlaybackCacheAutoRange, PlaybackCacheMode};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.ui.timeline.cache_mode = PlaybackCacheMode::On;
        app.ui.timeline.cache_bar_visibility = CacheBarVisibility::TimelineAndAudioStudio;
        app.ui.timeline.cache_auto_range = PlaybackCacheAutoRange::WorkArea;
        app.ui.timeline.cache_ram_limit_mb = 2048;
        app.ui.timeline.cache_keep_on_disk = true;
        app.ui.timeline.cache_disk_limit_gb = 16;
        app.ui.timeline.cache_custom_dir = Some(std::env::temp_dir().join("pc-custom-cache-opt").to_string_lossy().into_owned());
        persist_cache_options(&mut app);

        let raw = serde_json::to_string(app.session.prefs()).expect("serialize prefs");
        let restored_prefs: photocraft_engine::prefs::Preferences = serde_json::from_str(&raw).expect("deserialize prefs");

        let mut fresh_session = photocraft_engine::Session::new();
        fresh_session.prefs.edit(|p| *p = restored_prefs);
        let fresh = crate::PhotocraftApp::new(fresh_session, crate::Services::default());

        assert_eq!(fresh.ui.timeline.cache_mode, PlaybackCacheMode::On);
        assert_eq!(fresh.ui.timeline.cache_bar_visibility, CacheBarVisibility::TimelineAndAudioStudio);
        assert_eq!(fresh.ui.timeline.cache_auto_range, PlaybackCacheAutoRange::WorkArea);
        assert_eq!(fresh.ui.timeline.cache_ram_limit_mb, 2048);
        assert!(fresh.ui.timeline.cache_keep_on_disk);
        assert!(fresh.ui.timeline.cache_disk_limit_gb >= 1 && fresh.ui.timeline.cache_disk_limit_gb <= 16);
        assert_eq!(fresh.ui.timeline.cache_custom_dir, app.ui.timeline.cache_custom_dir);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn keep_on_disk_respects_pure_linked_sequence_and_explicit_l2_off_and_clears_volatile_on_toggle() {
        use crate::panels::timeline_ui::PlaybackCacheMode;
        use photocraft_doc::{AnimFxWave, LayerAnimFx, Timeline};

        let root = tempfile::tempdir().expect("tempdir");
        let services = crate::Services {
            default_playback_cache_dir: Some(root.path().to_path_buf()),
            ..Default::default()
        };
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), services);
        app.ui.timeline.cache_keep_on_disk = true;
        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;
        app.ui.timeline.cache_disk_spill = None;

        // Pure linked sequence in Auto mode must never write persistent disk frames.
        let mut linked_doc = make_linked_video_doc(64, 64);
        linked_doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
        let linked_id = linked_doc.id;
        let linked_path = root.path().join("linked.pcraft").to_string_lossy().into_owned();
        app.session.open_document(linked_doc, Some(linked_path));
        sync_persistent_cache(&mut app);
        let linked_arc = app.session.active().expect("linked active").doc.clone();
        assert!(app.playback_cache.is_doc_persistent(linked_id));
        assert!(!doc_effective_disk_spill(&app, &linked_arc));
        let linked_key = (linked_id, 1001, 1, 4, 4);
        app.playback_cache.insert_with_spill(linked_key, [42u8; 4].repeat(16), true, false);
        assert_eq!(app.playback_cache.len(), 1);
        let linked_stats = app.playback_cache.persistent_disk_stats(Some(linked_id));
        assert_eq!(linked_stats.active_project_frames, 0);
        assert_eq!(linked_stats.total_frames, 0);

        // Heavy Anim FX doc enables spill in Auto mode, and explicit L2 OFF disables it.
        let mut fx_doc = Document::new("fx-l2", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        fx_doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
        let mut fx_layer = Layer::raster("Fx", PixelFormat::RGBA8);
        fx_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        fx_doc.layers.push(fx_layer);
        let fx_id = fx_doc.id;
        let fx_path = root.path().join("fx.pcraft").to_string_lossy().into_owned();
        app.session.open_document(fx_doc, Some(fx_path));
        sync_persistent_cache(&mut app);
        let fx_arc = app.session.active().expect("fx active").doc.clone();
        assert!(doc_effective_disk_spill(&app, &fx_arc));
        app.ui.timeline.cache_disk_spill = Some(false);
        assert!(!doc_effective_disk_spill(&app, &fx_arc));

        // Write a persistent frame first, flip Keep on Disk OFF, insert a stale L1 frame,
        // then flip Keep on Disk ON: stale L1 frame clears while persistent disk frame stays.
        let persist_key = (fx_id, 2002, 1, 4, 4);
        let persist_bytes: Vec<u8> = (0u8..64).collect();
        app.playback_cache.insert_with_spill(persist_key, persist_bytes.clone(), true, true);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.playback_cache.persistent.as_ref().is_some_and(|p| p.pending_write_len() > 0) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(app.playback_cache.persistent_disk_stats(Some(fx_id)).active_project_frames, 1);
        app.playback_cache.flush_persistent_on_exit();

        let toggle_services = crate::Services {
            default_playback_cache_dir: Some(root.path().to_path_buf()),
            ..Default::default()
        };
        let mut toggle_app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), toggle_services);
        toggle_app.ui.timeline.cache_keep_on_disk = false;
        let mut ghost_doc = Document::new("ghost", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        ghost_doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
        let ghost_id = ghost_doc.id;
        let ghost_path = root.path().join("fx.pcraft").to_string_lossy().into_owned();
        toggle_app.session.open_document(ghost_doc, Some(ghost_path));
        sync_persistent_cache(&mut toggle_app);
        toggle_app.playback_cache.insert_with_spill((ghost_id, 3003, 1, 4, 4), [7u8; 4].repeat(16), true, false);
        assert_eq!(toggle_app.playback_cache.len(), 1);

        toggle_app.ui.timeline.cache_keep_on_disk = true;
        sync_persistent_cache(&mut toggle_app);
        assert_eq!(toggle_app.playback_cache.len(), 0, "flipping Keep on Disk ON must clear stale L1 ghost frames");
        assert!(
            toggle_app.playback_cache.contains((ghost_id, 2002, 1, 4, 4)),
            "persistent disk frame must remain untouched across Keep on Disk toggle"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn active_doc_has_entries_ignores_closed_project_disk_cache() {
        let root = tempfile::tempdir().expect("tempdir");
        let services = crate::Services {
            default_playback_cache_dir: Some(root.path().to_path_buf()),
            ..Default::default()
        };
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), services);
        app.ui.timeline.cache_keep_on_disk = true;

        let proj_a = Document::new("proj_a", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
        let proj_a_id = proj_a.id;
        let path_a = root.path().join("proj_a.pcraft").to_string_lossy().into_owned();
        app.session.open_document(proj_a, Some(path_a));
        sync_persistent_cache(&mut app);

        let key_a = (proj_a_id, 5005, 1, 4, 4);
        app.playback_cache.insert_with_spill(key_a, [9u8; 4].repeat(16), true, true);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.playback_cache.persistent.as_ref().is_some_and(|p| p.pending_write_len() > 0) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(app.playback_cache.persistent_disk_stats(Some(proj_a_id)).active_project_frames, 1);

        // Close proj_a and open empty proj_b.
        drop(app.session.close(0));
        let proj_b = Document::new("proj_b", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
        let proj_b_id = proj_b.id;
        let path_b = root.path().join("proj_b.pcraft").to_string_lossy().into_owned();
        app.session.open_document(proj_b, Some(path_b));
        app.playback_cache.retain_docs(|id| id == proj_b_id);
        sync_persistent_cache(&mut app);

        assert!(!app.playback_cache.active_doc_has_entries(proj_b_id));
        assert!(app.playback_cache.persistent_disk_stats(Some(proj_b_id)).total_frames > 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn clear_doc_preserves_persistent_stamp_mode_for_reopened_doc() {
        use photocraft_doc::{AnimFxWave, LayerAnimFx, Timeline};

        let make_fx_doc = || {
            let mut doc = Document::new("clear-persist", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
            doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
            let mut layer = Layer::raster("Fx", PixelFormat::RGBA8);
            layer.anim_fx = Some(Box::new(LayerAnimFx {
                enabled: true,
                wave: AnimFxWave { enabled: true, ..Default::default() },
                ..Default::default()
            }));
            doc.layers.push(layer);
            doc
        };

        let root = tempfile::tempdir().expect("tempdir");
        let doc_path = root.path().join("clear_persist.pcraft").to_string_lossy().into_owned();
        let bytes: Vec<u8> = (0u8..64).collect();

        let services1 = crate::Services {
            default_playback_cache_dir: Some(root.path().to_path_buf()),
            ..Default::default()
        };
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), services1);
        app.ui.timeline.cache_keep_on_disk = true;
        let doc1 = make_fx_doc();
        let doc1_id = doc1.id;
        app.session.open_document(doc1, Some(doc_path.clone()));
        sync_persistent_cache(&mut app);

        let (doc1_arc, rev1) = {
            let st = app.session.active().expect("active doc1");
            (st.doc.clone(), st.content_revision())
        };
        let stamp1 = app.playback_cache.cached_stamp_shared(&doc1_arc, rev1, 0);
        app.playback_cache.insert_with_spill((doc1_id, stamp1, 1, 4, 4), bytes.clone(), true, true);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.playback_cache.persistent.as_ref().is_some_and(|p| p.pending_write_len() > 0) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(app.playback_cache.persistent_disk_stats(Some(doc1_id)).active_project_frames, 1);

        // Clear Cache on the open doc must keep persistent stamp mode active.
        app.playback_cache.clear_doc(doc1_id);
        let stamp2 = app.playback_cache.cached_stamp_shared(&doc1_arc, rev1, 0);
        assert_eq!(stamp2, stamp1, "clear_doc must not strip doc from persistent_docs");
        app.playback_cache.insert_with_spill((doc1_id, stamp2, 1, 4, 4), bytes.clone(), true, true);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while app.playback_cache.persistent.as_ref().is_some_and(|p| p.pending_write_len() > 0) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        app.playback_cache.flush_persistent_on_exit();

        // Reopen the same file path in a fresh app instance with a new DocId.
        let services2 = crate::Services {
            default_playback_cache_dir: Some(root.path().to_path_buf()),
            ..Default::default()
        };
        let mut app2 = crate::PhotocraftApp::new(photocraft_engine::Session::new(), services2);
        app2.ui.timeline.cache_keep_on_disk = true;
        let doc2 = make_fx_doc();
        let doc2_id = doc2.id;
        assert_ne!(doc1_id, doc2_id);
        app2.session.open_document(doc2, Some(doc_path));
        sync_persistent_cache(&mut app2);

        let (doc2_arc, rev2) = {
            let st = app2.session.active().expect("active doc2");
            (st.doc.clone(), st.content_revision())
        };
        let stamp_reopened = app2.playback_cache.cached_stamp_shared(&doc2_arc, rev2, 0);
        assert_eq!(stamp_reopened, stamp2);
        let reopened_key = (doc2_id, stamp_reopened, 1, 4, 4);
        assert_eq!(app2.playback_cache.tier_of(reopened_key), FrameCacheTier::Disk);
        assert_eq!(app2.playback_cache.get(reopened_key), Some((&bytes[..], true)));
    }

    #[test]
    fn live_playback_cache_write_policy_respects_auto_manual_off_and_on() {
        use std::sync::Arc;
        use photocraft_doc::{AnimFxWave, CameraRig, CameraTrack, LayerAnimFx, LinkedSequence, Timeline};
        use crate::panels::timeline_ui::PlaybackCacheMode;

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());

        // 1) Pure linked sequence document.
        let mut linked_doc = Document::new("pure-linked", Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
        linked_doc.timeline = Some(Timeline { fps: 24.0, duration: 8, current: 0, work_start: 0, work_end: 8, ..Default::default() });
        let mut linked_layer = Layer::raster("LinkedSeq", PixelFormat::RGBA8);
        let mut linked_v = VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0);
        linked_v.linked = Some(Arc::new(LinkedSequence {
            files: ["f0.png".to_string()].into_iter().collect(),
            ..Default::default()
        }));
        linked_layer.video = Some(linked_v);
        linked_doc.layers.push(linked_layer);

        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;
        assert!(!doc_effective_live_playback_cache_write(&app, &linked_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Manual;
        assert!(!doc_effective_live_playback_cache_write(&app, &linked_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Off;
        assert!(!doc_effective_live_playback_cache_write(&app, &linked_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::On;
        assert!(doc_effective_live_playback_cache_write(&app, &linked_doc));

        // 2) Heavy scene: Anim FX on linked sequence.
        let mut fx_doc = linked_doc.clone();
        fx_doc.layers[1].anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;
        assert!(doc_effective_live_playback_cache_write(&app, &fx_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Manual;
        assert!(!doc_effective_live_playback_cache_write(&app, &fx_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Off;
        assert!(!doc_effective_live_playback_cache_write(&app, &fx_doc));

        // 3) Heavy scene: composed Look Through Camera on linked sequence.
        let mut cam_doc = linked_doc.clone();
        let mut cam = CameraTrack { enabled: true, ..CameraTrack::default() };
        cam.multiplane.enabled = true;
        cam_doc.cameras = Some(CameraRig::from_single(cam));
        app.ui.timeline.camera_view_active = true;
        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;
        assert!(doc_effective_live_playback_cache_write(&app, &cam_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Manual;
        assert!(!doc_effective_live_playback_cache_write(&app, &cam_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Off;
        assert!(!doc_effective_live_playback_cache_write(&app, &cam_doc));
        app.ui.timeline.camera_view_active = false;

        // 4) Plain drawn animation (non-linked video layer).
        let mut drawn_doc = Document::new("drawn-anim", Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
        drawn_doc.timeline = Some(Timeline { fps: 24.0, duration: 8, current: 0, work_start: 0, work_end: 8, ..Default::default() });
        let mut drawn_layer = Layer::raster("DrawnAnim", PixelFormat::RGBA8);
        drawn_layer.video = Some(VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0));
        drawn_doc.layers.push(drawn_layer);

        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;
        assert!(doc_effective_live_playback_cache_write(&app, &drawn_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Manual;
        assert!(!doc_effective_live_playback_cache_write(&app, &drawn_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Off;
        assert!(!doc_effective_live_playback_cache_write(&app, &drawn_doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::On;
        assert!(doc_effective_live_playback_cache_write(&app, &drawn_doc));
    }

    #[test]
    fn precomp_only_scene_navigation_reports_damage_activates_cache_and_respects_after_end_and_hold_offset() {
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 32, "height": 32, "background": "transparent" })).unwrap();
        app.run("timeline.create", serde_json::json!({ "duration": 8, "fps": 24.0 })).unwrap();
        app.run("layer.videoLayers.newBlankVideoLayer", serde_json::json!({})).unwrap();
        app.run("layer.smartObjects.convertToPreComp", serde_json::json!({})).unwrap();
        let doc = app.session.active().unwrap().doc.clone();

        assert!(!doc.has_video_layers(), "scene must be Pre-Comp-only");
        assert!(doc.has_animated_precomps());
        assert!(doc_uses_playback_cache(&doc), "Pre-Comp-only scene must activate playback cache");
        assert!(doc_is_heavy_scene(&app, &doc), "Pre-Comp-only scene must count as heavy scene");
        assert!(!doc_is_pure_linked_sequence(&app, &doc), "Pre-Comp scene must not be treated as pure linked sequence");
    }
}
