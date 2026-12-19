//! Bounded in-memory LRU playback frame cache keyed by `(DocId, content_stamp, display_key, w, h)`.
//!
//! Stores premultiplied RGBA8 frames up to 1 GiB so looping playback and scrubbing across held
//! frames or previously visited frames run at full speed without re-compositing static or untouched
//! layers.

use std::collections::HashMap;

use photocraft_doc::DocId;

/// Default memory ceiling for cached playback frames (`1 GiB`).
pub const MAX_PLAYBACK_CACHE_BYTES: usize = 1024 * 1024 * 1024;

/// Cache lookup key matching a frame's visual content, color display configuration, and dimensions.
pub type PlaybackCacheKey = (DocId, u64, u64, u32, u32);

struct CacheEntry {
    premul_rgba8: Vec<u8>,
    opaque: bool,
    last_use: u64,
}

/// Bounded LRU frame cache for 2D animation playback.
pub struct PlaybackCache {
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
    entries: HashMap<PlaybackCacheKey, CacheEntry>,
}

impl Default for PlaybackCache {
    fn default() -> Self {
        Self::new(MAX_PLAYBACK_CACHE_BYTES)
    }
}

impl PlaybackCache {
    /// Creates an empty playback cache capped at `max_bytes`.
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    /// Returns `true` when `key` is already cached without mutating LRU order.
    pub fn contains(&self, key: PlaybackCacheKey) -> bool {
        self.entries.contains_key(&key)
    }

    /// Returns cached `(premultiplied_rgba8, opaque)` for `key` if present, refreshing LRU order.
    pub fn get(&mut self, key: PlaybackCacheKey) -> Option<(&[u8], bool)> {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        let entry = self.entries.get_mut(&key)?;
        entry.last_use = tick;
        Some((&entry.premul_rgba8, entry.opaque))
    }

    /// Stores a premultiplied RGBA8 frame under `key`, evicting least-recently-used entries until
    /// `total_bytes <= max_bytes`. Frames larger than `max_bytes` are skipped.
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

    /// Removes every cached frame.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    /// Removes cached frames belonging to `doc_id`.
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
    }

    /// Total cached byte size across all entries.
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of cached entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when empty.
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
}
