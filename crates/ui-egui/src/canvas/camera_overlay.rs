//! Canvas 2D Camera Viewfinder overlay, live Camera View projection (with Motion Blur + HUD-pinned
//! layers), workspace navigation separation, and interactive gizmo hosting.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use egui::{Color32, CornerRadius, Pos2, Rect, Stroke, pos2, vec2};
use photocraft_doc::{CameraPose, CameraTrack, Document};

use crate::PhotocraftApp;
use crate::canvas::{ViewXform, fit_view};
use crate::state::View;
use crate::theme::Tokens;

pub(crate) use super::camera_gizmo::{CameraDragSnapshot, CameraGizmoHandle, handle_camera_canvas_drag, paint_viewfinder_overlay};

pub(crate) const MAX_LIVE_PREVIEW_SIDE_PLAYING: u32 = 960;
pub(crate) const MAX_LIVE_PREVIEW_SIDE_PAUSED: u32 = 1600;
const PIP_MIN_WIDTH: f32 = 150.0;
const PIP_MAX_WIDTH: f32 = 520.0;
const PIP_HEADER_H: f32 = 20.0;
const PIP_PAD: f32 = 3.0;
const PIP_MARGIN: f32 = 12.0;

/// Active drag state for moving or resizing the floating GPU PiP Camera Monitor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CameraPipDrag {
    Move { start_pointer: Pos2, start_offset: [f32; 2] },
    Resize { start_pointer: Pos2, start_width: f32 },
}

/// Independent workspace pan/zoom inside `Look Through Camera` (never mutates camera keyframes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraViewWorkspaceNav {
    pub zoom_mul: f32,
    pub pan_pts: [f32; 2],
}

impl Default for CameraViewWorkspaceNav {
    fn default() -> Self {
        Self { zoom_mul: 1.0, pan_pts: [0.0, 0.0] }
    }
}

const MAX_PREVIEW_CACHE_SLOTS: usize = 4;
const MAX_CAMERA_FRAME_CACHE_BYTES: usize = 256 * 1024 * 1024;

type CameraFrameCacheKey = (photocraft_doc::DocId, u64, u32, u32);

struct CameraFrameCacheEntry {
    pixels: Arc<[Color32]>,
    tick: u64,
}

struct CameraFrameCache {
    entries: HashMap<CameraFrameCacheKey, CameraFrameCacheEntry>,
    total_bytes: usize,
    tick: u64,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
}

impl CameraFrameCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            tick: 0,
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }

    fn contains(&self, key: CameraFrameCacheKey) -> bool {
        self.entries.contains_key(&key)
    }

    fn get(&mut self, key: CameraFrameCacheKey) -> Option<Arc<[Color32]>> {
        self.tick = self.tick.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.tick = self.tick;
            #[cfg(test)]
            {
                self.hits = self.hits.saturating_add(1);
            }
            return Some(Arc::clone(&entry.pixels));
        }
        #[cfg(test)]
        {
            self.misses = self.misses.saturating_add(1);
        }
        None
    }

    fn insert(&mut self, key: CameraFrameCacheKey, pixels: Arc<[Color32]>) {
        let bytes = pixels.len().saturating_mul(std::mem::size_of::<Color32>());
        if bytes == 0 || bytes > MAX_CAMERA_FRAME_CACHE_BYTES {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            let prev_bytes = prev.pixels.len().saturating_mul(std::mem::size_of::<Color32>());
            self.total_bytes = self.total_bytes.saturating_sub(prev_bytes);
        }
        while self.total_bytes.saturating_add(bytes) > MAX_CAMERA_FRAME_CACHE_BYTES {
            let Some(victim) = self.entries.iter().min_by_key(|(_, e)| e.tick).map(|(&k, _)| k) else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&victim) {
                let evicted_bytes = evicted.pixels.len().saturating_mul(std::mem::size_of::<Color32>());
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
            }
        }
        self.tick = self.tick.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.insert(key, CameraFrameCacheEntry { pixels, tick: self.tick });
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.tick = 0;
        #[cfg(test)]
        {
            self.hits = 0;
            self.misses = 0;
        }
    }
}

fn camera_frame_cache() -> &'static Mutex<CameraFrameCache> {
    static CACHE: OnceLock<Mutex<CameraFrameCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(CameraFrameCache::new()))
}

/// Empties the CPU camera frame cache across all targets.
pub(crate) fn clear_camera_frame_cache() {
    camera_frame_cache().lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// Live `(total_bytes, entry_count)` currently resident in the CPU camera frame cache.
pub(crate) fn camera_frame_cache_stats_live() -> (usize, usize) {
    let c = camera_frame_cache().lock().unwrap_or_else(PoisonError::into_inner);
    (c.total_bytes, c.entries.len())
}

#[cfg(test)]
pub(crate) fn purge_camera_frame_cache() {
    clear_camera_frame_cache();
}

#[cfg(test)]
pub(crate) fn camera_frame_cache_stats() -> (u64, u64) {
    let c = camera_frame_cache().lock().unwrap_or_else(PoisonError::into_inner);
    (c.hits, c.misses)
}

/// Live transient Multiplane Studio drag preview (settings and/or layer Z override) without Undo spam.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MultiplaneLivePreview {
    pub camera_id: u64,
    pub multiplane: photocraft_doc::CameraMultiplane,
    pub layer_z_override: Option<(u64, f32)>,
}

/// Live transient Camera Post-FX slider drag preview without Undo spam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraPostFxLivePreview {
    pub camera_id: u64,
    pub post_fx: photocraft_doc::CameraPostFx,
}

/// Live transient Camera 2.5D Particles slider drag preview without Undo spam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraParticlesLivePreview {
    pub camera_id: u64,
    pub layer_index: usize,
    pub particles: photocraft_doc::CameraParticles,
}

/// Live transient keyframed Camera FX channel drag/resting preview without Undo spam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraFxLivePreview {
    pub camera_id: u64,
    pub frame: usize,
    pub channel: photocraft_doc::CameraFxChannelId,
    pub value: f32,
    pub dragging: bool,
}

/// Bucketed cache key `(camera_id, bucket_w, bucket_h)` for multi-viewport preview texture reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PreviewCacheKey {
    pub camera_id: u64,
    pub bucket_w: u32,
    pub bucket_h: u32,
}

impl PreviewCacheKey {
    pub(crate) fn from_req(camera_id: u64, req_w: u32, req_h: u32) -> Self {
        Self {
            camera_id,
            bucket_w: req_w.max(16).div_ceil(64) * 64,
            bucket_h: req_h.max(16).div_ceil(64) * 64,
        }
    }
}

/// Cached GPU texture for live `render_camera_frame` preview (shared across Look Through Camera,
/// PiP Monitor, and the dockable/floating Camera Monitor).
#[derive(Clone)]
pub(crate) struct CameraPreviewTexCache {
    scene_fingerprint: u64,
    out_w: u32,
    out_h: u32,
    pixels: Arc<[Color32]>,
    texture: egui::TextureHandle,
    grayscale_fingerprint: u64,
    grayscale_texture: Option<egui::TextureHandle>,
    last_render_time: f64,
}

impl std::fmt::Debug for CameraPreviewTexCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CameraPreviewTexCache")
            .field("scene_fingerprint", &self.scene_fingerprint)
            .field("out_w", &self.out_w)
            .field("out_h", &self.out_h)
            .field("grayscale_fingerprint", &self.grayscale_fingerprint)
            .field("last_render_time", &self.last_render_time)
            .finish()
    }
}

impl PartialEq for CameraPreviewTexCache {
    fn eq(&self, other: &Self) -> bool {
        self.scene_fingerprint == other.scene_fingerprint && self.out_w == other.out_w && self.out_h == other.out_h
    }
}

#[derive(Clone, Debug, PartialEq)]
struct CameraPreviewPoolEntry {
    key: PreviewCacheKey,
    cache: CameraPreviewTexCache,
    last_used: u64,
}

/// Up-to-4-slot LRU preview texture cache pool keyed by `(camera_id, bucket_w, bucket_h)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CameraPreviewCachePool {
    entries: Vec<CameraPreviewPoolEntry>,
    tick: u64,
}

impl CameraPreviewCachePool {
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    pub(crate) fn get(&self, key: PreviewCacheKey) -> Option<&CameraPreviewTexCache> {
        self.entries.iter().find(|e| e.key == key).map(|e| &e.cache)
    }

    pub(crate) fn get_mut_touch(&mut self, key: PreviewCacheKey) -> Option<&mut CameraPreviewTexCache> {
        let idx = self.entries.iter().position(|e| e.key == key)?;
        let used = self.next_tick();
        let entry = &mut self.entries[idx];
        entry.last_used = used;
        Some(&mut entry.cache)
    }

    /// Finds an already-rendered slot key for the same `(camera_id, scene_fp)` whose dimensions
    /// are at least `(min_w, min_h)` and match aspect ratio within 2%.
    pub(crate) fn find_reusable_key(
        &self,
        camera_id: u64,
        scene_fp: u64,
        min_w: u32,
        min_h: u32,
    ) -> Option<PreviewCacheKey> {
        if min_w == 0 || min_h == 0 {
            return None;
        }
        let target_ar = f64::from(min_w) / f64::from(min_h);
        self.entries
            .iter()
            .find(|e| {
                e.key.camera_id == camera_id
                    && e.cache.scene_fingerprint == scene_fp
                    && e.cache.out_w >= min_w
                    && e.cache.out_h >= min_h
                    && e.cache.out_h > 0
                    && {
                        let slot_ar = f64::from(e.cache.out_w) / f64::from(e.cache.out_h);
                        (slot_ar - target_ar).abs() <= 0.02 * target_ar.max(1e-3)
                    }
            })
            .map(|e| e.key)
    }

    /// Reuses an already-rendered slot for the same `(camera_id, scene_fp)` whose dimensions are
    /// at least `(min_w, min_h)` and match aspect ratio within 2%.
    #[cfg(test)]
    pub(crate) fn find_reusable_mut(
        &mut self,
        camera_id: u64,
        scene_fp: u64,
        min_w: u32,
        min_h: u32,
    ) -> Option<&mut CameraPreviewTexCache> {
        let key = self.find_reusable_key(camera_id, scene_fp, min_w, min_h)?;
        self.get_mut_touch(key)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upsert_color32(
        &mut self,
        key: PreviewCacheKey,
        ctx: &egui::Context,
        scene_fp: u64,
        now: f64,
        w: u32,
        h: u32,
        pixels: Arc<[Color32]>,
    ) {
        let w = w.max(1);
        let h = h.max(1);
        let img = egui::ColorImage::new([w as usize, h as usize], pixels.to_vec());
        let invalid_gray_fp = scene_fp.wrapping_add(1);
        let used = self.next_tick();

        if let Some(entry) = self.entries.iter_mut().find(|e| e.key == key) {
            entry.cache.scene_fingerprint = scene_fp;
            entry.cache.out_w = w;
            entry.cache.out_h = h;
            entry.cache.pixels = pixels;
            entry.cache.texture.set(img, egui::TextureOptions::LINEAR);
            entry.cache.grayscale_fingerprint = invalid_gray_fp;
            entry.cache.last_render_time = now;
            entry.last_used = used;
            return;
        }

        if self.entries.len() >= MAX_PREVIEW_CACHE_SLOTS
            && let Some((evict_idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used)
        {
            let entry = &mut self.entries[evict_idx];
            entry.key = key;
            entry.cache.scene_fingerprint = scene_fp;
            entry.cache.out_w = w;
            entry.cache.out_h = h;
            entry.cache.pixels = pixels;
            entry.cache.texture.set(img, egui::TextureOptions::LINEAR);
            entry.cache.grayscale_fingerprint = invalid_gray_fp;
            entry.cache.last_render_time = now;
            entry.last_used = used;
            return;
        }

        let tex_name = format!("camera-live-preview-{}-{}x{}", key.camera_id, key.bucket_w, key.bucket_h);
        let texture = ctx.load_texture(tex_name, img, egui::TextureOptions::LINEAR);
        self.entries.push(CameraPreviewPoolEntry {
            key,
            cache: CameraPreviewTexCache {
                scene_fingerprint: scene_fp,
                out_w: w,
                out_h: h,
                pixels,
                texture,
                grayscale_fingerprint: invalid_gray_fp,
                grayscale_texture: None,
                last_render_time: now,
            },
            last_used: used,
        });
    }

    #[cfg(test)]
    pub(crate) fn upsert_rendered(
        &mut self,
        key: PreviewCacheKey,
        ctx: &egui::Context,
        scene_fp: u64,
        now: f64,
        buf: &photocraft_compose::Buffer,
    ) {
        let w = buf.rect.width().max(1);
        let h = buf.rect.height().max(1);
        let pixels = buffer_to_color32(buf);
        self.upsert_color32(key, ctx, scene_fp, now, w, h, pixels);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Request parameters for the shared live camera preview texture cache.
pub(crate) struct CameraPreviewRequest<'a> {
    pub ctx: &'a egui::Context,
    pub idx: usize,
    pub cam_id: photocraft_doc::CameraId,
    pub frame: usize,
    pub req_w: u32,
    pub req_h: u32,
    pub value_check: bool,
    pub throttle_stroke: bool,
}

/// True when the camera preview requires the CPU/multiplane composed path instead of flat 2D GPU blit.
pub(crate) fn camera_needs_composed_preview(doc: &Document, cam: &CameraTrack) -> bool {
    cam.multiplane.enabled
        || cam.motion_blur.enabled
        || (cam.enabled && cam.post_fx.is_active())
        || (cam.enabled && cam.has_active_particles())
        || doc.has_camera_ignored_layers()
}

/// Per-frame `Look Through Camera` state passed between `begin_camera_view` and `finish_camera_view`.
#[derive(Clone, Debug)]
pub(crate) struct CameraViewFrameState {
    pub aperture: Rect,
    pub pre_view: View,
    pub camera_center_doc: [f32; 2],
    pub base_fit_zoom: f32,
    pub pose_zoom: f32,
    pub camera_id: photocraft_doc::CameraId,
    pub frame: usize,
}

/// Resolves the active 2D camera track for editing keyframes/settings (multi-camera rig + legacy fallback).
pub(crate) fn active_camera_for_edit(doc: &Document) -> Option<&CameraTrack> {
    doc.active_camera()
        .or_else(|| doc.timeline.as_ref().and_then(|tl| tl.camera.as_ref()))
}

/// Resolves the active 2D camera track at `frame` for preview/playback (respecting CameraCutTrack).
pub(crate) fn active_camera_for_preview(doc: &Document, frame: usize) -> Option<&CameraTrack> {
    doc.active_camera_at(frame)
        .or_else(|| doc.timeline.as_ref().and_then(|tl| tl.camera.as_ref()))
}

/// Effective base camera pose at `frame` for editing/UI (never bakes Shake into keyframes).
pub(crate) fn effective_edit_pose(app: &PhotocraftApp, cam: &CameraTrack, frame: usize, fps: f32) -> CameraPose {
    if let Some(drag) = &app.ui.timeline.camera_drag
        && drag.camera_id == cam.id.0
        && drag.frame == frame
    {
        return drag.current_pose;
    }
    if let Some((cid, f, pose)) = app.ui.timeline.camera_free_preview
        && cid == cam.id.0
        && f == frame
    {
        return pose;
    }
    cam.eval_base_at(frame, fps)
}

fn live_depth_preview_override(app: &PhotocraftApp, cam: &CameraTrack, frame: usize) -> Option<photocraft_doc::CameraDepthPose> {
    if let Some(dp) = app.ui.timeline.camera_preset_preview.as_ref().and_then(|p| p.depth_pose) {
        return Some(dp);
    }
    if let Some(drag) = &app.ui.timeline.camera_drag
        && drag.handle == CameraGizmoHandle::DollyZ
        && drag.camera_id == cam.id.0
        && drag.frame == frame
    {
        return Some(drag.current_depth_pose);
    }
    if let Some((cid, f, depth_pose)) = app.ui.timeline.camera_depth_free_preview
        && cid == cam.id.0
        && f == frame
    {
        return Some(depth_pose);
    }
    None
}

/// Effective 2.5D depth pose (`cam_z`, `focus_z`) at `frame`, honoring live DollyZ drag and depth preview.
pub(crate) fn effective_depth_pose(app: &PhotocraftApp, cam: &CameraTrack, frame: usize) -> photocraft_doc::CameraDepthPose {
    live_depth_preview_override(app, cam, frame).unwrap_or_else(|| cam.multiplane.eval_depth_at(frame))
}

fn camera_track_with_depth_preview(
    cam: &CameraTrack,
    frame: usize,
    preview_depth: photocraft_doc::CameraDepthPose,
) -> CameraTrack {
    let mut tmp = cam.clone();
    tmp.multiplane.ensure_depth_migrated();
    let cam_z = photocraft_doc::camera::clamp_depth_z(preview_depth.cam_z);
    let focus_z = photocraft_doc::camera::clamp_depth_z(preview_depth.focus_z);
    tmp.multiplane.cam_z = cam_z;
    tmp.multiplane.dof.focus_z = focus_z;
    if tmp.multiplane.has_any_depth_keys() {
        let f = frame.min(u32::MAX as usize) as u32;
        for (ch, val) in [
            (photocraft_doc::CameraTransformChannelId::CamZ, cam_z),
            (photocraft_doc::CameraTransformChannelId::FocusZ, focus_z),
        ] {
            if let Some(tr) = tmp.channel_track(ch) {
                let (interp, breakdown) = tr
                    .key_at(f)
                    .map_or((photocraft_doc::CameraInterp::Linear, false), |k| (k.interp, k.breakdown));
                tmp.set_channel_key(ch, photocraft_doc::ScalarKey { frame: f, value: val, interp, breakdown });
            }
        }
    }
    tmp
}

fn aperture_base_doc_size(doc: &Document, cam: &CameraTrack) -> (f64, f64) {
    let out_size = cam.output_size(doc.size);
    let dw = f64::from(doc.size.width.max(1));
    let dh = f64::from(doc.size.height.max(1));
    let ow = f64::from(out_size.width.max(1));
    let oh = f64::from(out_size.height.max(1));
    let iso = (dw / ow).min(dh / oh);
    (ow * iso, oh * iso)
}

fn fit_zoom_for_aperture(ap_doc_w: f64, ap_doc_h: f64, rect: Rect, ppp: f32, aspect: f32) -> f32 {
    let area_w = (rect.width() * 0.92).max(32.0);
    let area_h = (rect.height() * 0.92).max(32.0);
    let sx = if aspect.is_finite() && aspect > 0.0 { aspect } else { 1.0 };
    let zw = area_w * ppp / (ap_doc_w as f32 * sx).max(1.0);
    let zh = area_h * ppp / (ap_doc_h as f32).max(1.0);
    zw.min(zh).clamp(0.01, 256.0)
}

/// Adds deterministic handheld + impact shake offsets on top of `base` pose at `frame`.
fn pose_with_camera_shake(cam: &CameraTrack, base: CameraPose, frame: usize, fps: f32) -> CameraPose {
    if !cam.has_shake() {
        return base;
    }
    let safe_fps = if fps.is_finite() && fps > 0.0 { f64::from(fps) } else { 24.0 };
    let f = frame as f64;
    let t_sec = f / safe_fps;
    let (mut dx, mut dy, mut drot) = cam.eval_handheld_at_f64(f).eval_offset(t_sec);
    for imp in &cam.impact_shakes {
        let (ix, iy, ir) = imp.eval_offset(f, safe_fps);
        dx += ix;
        dy += iy;
        drot += ir;
    }
    let clamp_f = |v: f64, fallback: f32, lo: f32, hi: f32| -> f32 {
        let f32v = v as f32;
        if f32v.is_finite() { f32v.clamp(lo, hi) } else { fallback }
    };
    CameraPose {
        x: clamp_f(f64::from(base.x) + dx, base.x, -photocraft_doc::camera::MAX_CAMERA_OFFSET, photocraft_doc::camera::MAX_CAMERA_OFFSET),
        y: clamp_f(f64::from(base.y) + dy, base.y, -photocraft_doc::camera::MAX_CAMERA_OFFSET, photocraft_doc::camera::MAX_CAMERA_OFFSET),
        zoom: base.zoom,
        rotation: clamp_f(
            f64::from(base.rotation) + drot,
            base.rotation,
            -photocraft_doc::camera::MAX_CAMERA_ROTATION,
            photocraft_doc::camera::MAX_CAMERA_ROTATION,
        ),
    }
}

/// Effective final camera pose at `frame` for live preview, honoring active `camera_free_preview`
/// (with deterministic shake preserved on top).
pub(crate) fn effective_preview_pose(app: &PhotocraftApp, cam: &CameraTrack, frame: usize, fps: f32) -> CameraPose {
    if let Some(preview) = &app.ui.timeline.camera_preset_preview {
        return preview.pose;
    }
    if let Some((cid, f, preview_base)) = app.ui.timeline.camera_free_preview
        && cid == cam.id.0
        && f == frame
    {
        return pose_with_camera_shake(cam, preview_base, frame, fps);
    }
    cam.eval_final_at(frame, fps)
}

fn camera_track_with_preview(cam: &CameraTrack, frame: usize, preview_base: CameraPose) -> CameraTrack {
    let mut tmp = cam.clone();
    tmp.ensure_migrated();
    tmp.base_pose = preview_base;
    let f = frame.min(u32::MAX as usize) as u32;
    for (ch, val) in [
        (photocraft_doc::CameraTransformChannelId::X, preview_base.x),
        (photocraft_doc::CameraTransformChannelId::Y, preview_base.y),
        (photocraft_doc::CameraTransformChannelId::Zoom, preview_base.zoom),
        (photocraft_doc::CameraTransformChannelId::Rotation, preview_base.rotation),
    ] {
        if let Some(tr) = tmp.channel_track(ch) {
            let (interp, breakdown) = tr
                .key_at(f)
                .map_or((photocraft_doc::CameraInterp::Linear, false), |k| (k.interp, k.breakdown));
            tmp.set_channel_key(ch, photocraft_doc::ScalarKey { frame: f, value: val, interp, breakdown });
        }
    }
    tmp
}

/// Computes the temporary Camera View viewport and aperture rect when `camera_view_active` is on.
pub(crate) fn effective_camera_view(
    app: &PhotocraftApp,
    doc: &Document,
    rect: Rect,
    ppp: f32,
    aspect: f32,
) -> Option<(View, CameraViewFrameState)> {
    let lens_preview = app.ui.timeline.camera_preset_preview.as_ref().is_some_and(|p| p.lens_preview);
    if !app.ui.timeline.camera_view_active && !lens_preview {
        return None;
    }
    let tl = doc.timeline.as_ref()?;
    let default_cam = CameraTrack::default();
    let cam = if lens_preview {
        active_camera_for_preview(doc, tl.current).unwrap_or(&default_cam)
    } else {
        active_camera_for_preview(doc, tl.current).filter(|c| c.enabled)?
    };
    let pose = effective_preview_pose(app, cam, tl.current, tl.fps);
    let (ap_doc_w, ap_doc_h) = aperture_base_doc_size(doc, cam);
    let base_fit_zoom = fit_zoom_for_aperture(ap_doc_w, ap_doc_h, rect, ppp, aspect);
    let sx = if aspect.is_finite() && aspect > 0.0 { aspect } else { 1.0 };
    let ap_base_size = vec2((ap_doc_w as f32) * sx * base_fit_zoom / ppp, (ap_doc_h as f32) * base_fit_zoom / ppp);

    let nav = app.ui.timeline.camera_view_nav;
    let zoom_mul = nav.zoom_mul.clamp(0.1, 16.0);
    let aperture = Rect::from_center_size(rect.center() + vec2(nav.pan_pts[0], nav.pan_pts[1]), ap_base_size * zoom_mul);

    let mut cam_view = View {
        zoom: (base_fit_zoom * pose.zoom * zoom_mul).clamp(0.01, 256.0),
        rotation: -pose.rotation,
        ..View::default()
    };
    let camera_center_doc = [doc.size.width as f32 * 0.5 + pose.x, doc.size.height as f32 * 0.5 + pose.y];

    // Offset `center` so `camera_center_doc` lands at `aperture.center()`.
    let xf_tmp = ViewXform {
        rect,
        zoom: cam_view.zoom / ppp,
        center: camera_center_doc,
        flip: app.ui.view.flip_horizontal,
        rotation: cam_view.rotation,
        aspect,
    };
    let doc_shift = xf_tmp.unmap_vec(vec2(nav.pan_pts[0], nav.pan_pts[1])) / (cam_view.zoom / ppp);
    cam_view.center = if doc_shift.is_finite() {
        [camera_center_doc[0] - doc_shift.x, camera_center_doc[1] - doc_shift.y]
    } else {
        camera_center_doc
    };

    let state = CameraViewFrameState {
        aperture,
        pre_view: cam_view.clone(),
        camera_center_doc,
        base_fit_zoom,
        pose_zoom: pose.zoom,
        camera_id: cam.id,
        frame: tl.current,
    };
    Some((cam_view, state))
}

/// Applies temporary Camera View override for this frame and returns `(preview_state, saved_view)`.
pub(crate) fn begin_camera_view(
    app: &PhotocraftApp,
    doc: &Document,
    rect: Rect,
    ppp: f32,
    aspect: f32,
    view: &mut View,
) -> (Option<CameraViewFrameState>, View) {
    let saved = view.clone();
    let Some((cam_v, state)) = effective_camera_view(app, doc, rect, ppp, aspect) else {
        return (None, saved);
    };
    *view = cam_v;
    (Some(state), saved)
}

/// Applies one-shot `Fit Camera to View` to workspace `View` (never modifies camera keyframes).
pub(crate) fn apply_fit_camera_to_view(
    app: &mut PhotocraftApp,
    doc: &Document,
    rect: Rect,
    ppp: f32,
    aspect: f32,
    primary: bool,
    view: &mut View,
) {
    if !primary || !app.ui.timeline.camera_fit_requested {
        return;
    }
    app.ui.timeline.camera_fit_requested = false;
    if app.ui.timeline.camera_view_active {
        app.ui.timeline.camera_view_nav = CameraViewWorkspaceNav::default();
        return;
    }
    let Some(tl) = doc.timeline.as_ref() else {
        return;
    };
    let Some(cam) = active_camera_for_edit(doc) else {
        fit_view(view, doc, rect.size(), ppp, aspect);
        return;
    };
    let pose = effective_edit_pose(app, cam, tl.current, tl.fps);
    let corners = pose.viewport_corners_for_output(doc.size, cam.output_size(doc.size));
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for [x, y] in corners {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        fit_view(view, doc, rect.size(), ppp, aspect);
        return;
    }
    let sx = if aspect.is_finite() && aspect > 0.0 { f64::from(aspect) } else { 1.0 };
    let span_w = ((max_x - min_x) * sx).max(16.0);
    let span_h = (max_y - min_y).max(16.0);
    let area_w = f64::from((rect.width() * 0.85).max(32.0)) * f64::from(ppp);
    let area_h = f64::from((rect.height() * 0.85).max(32.0)) * f64::from(ppp);
    view.zoom = (area_w / span_w).min(area_h / span_h).clamp(0.01, 256.0) as f32;
    view.center = [((min_x + max_x) * 0.5) as f32, ((min_y + max_y) * 0.5) as f32];
    view.rotation = 0.0;
    view.zoom_animating = false;
    view.zoom_anchor = None;
}

fn update_camera_view_workspace_nav(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    rect: Rect,
    ppp: f32,
    aspect: f32,
    state: &CameraViewFrameState,
    post_view: &View,
) {
    let zoom_changed = (post_view.zoom - state.pre_view.zoom).abs() > 1e-5;
    let center_changed = (post_view.center[0] - state.pre_view.center[0]).abs() > 1e-4
        || (post_view.center[1] - state.pre_view.center[1]).abs() > 1e-4;
    if !zoom_changed && !center_changed {
        return;
    }
    let base_zoom = (state.base_fit_zoom * state.pose_zoom).max(1e-5);
    let new_zoom_mul = (post_view.zoom / base_zoom).clamp(0.1, 16.0);
    let post_xf = ViewXform {
        rect,
        zoom: post_view.zoom / ppp,
        center: post_view.center,
        flip: app.ui.view.flip_horizontal,
        rotation: post_view.rotation,
        aspect,
    };
    let screen_center = post_xf.to_screen(state.camera_center_doc[0], state.camera_center_doc[1]);
    let pan = screen_center - rect.center();
    if pan.is_finite() && new_zoom_mul.is_finite() {
        app.ui.timeline.camera_view_nav = CameraViewWorkspaceNav { zoom_mul: new_zoom_mul, pan_pts: [pan.x, pan.y] };
        ctx.request_repaint();
    }
}

struct SceneFingerprintInput<'a> {
    doc: &'a Document,
    content_stamp: u64,
    frame: usize,
    cam: &'a CameraTrack,
    pose: CameraPose,
    depth_pose: photocraft_doc::CameraDepthPose,
    preview_divisor: u8,
    linked_state_hash: u64,
    extra_override_hash: u64,
    persistent_scope: bool,
}

fn hash_scene_fingerprint(inp: &SceneFingerprintInput<'_>, h: &mut impl std::hash::Hasher) {
    if inp.persistent_scope {
        inp.cam.name.hash(h);
    } else {
        inp.doc.id.0.hash(h);
        inp.cam.id.0.hash(h);
    }
    inp.content_stamp.hash(h);
    inp.frame.hash(h);
    inp.cam.enabled.hash(h);
    inp.pose.hash_into(h);
    inp.depth_pose.hash_into(h);
    inp.cam.multiplane.hash_into(h);
    inp.cam.motion_blur.hash_into(h);
    inp.cam.post_fx.hash_into(h);
    inp.cam.particles.hash_into(h);
    inp.cam.hash_fx_at(inp.frame, h);
    inp.cam.aspect_preset.hash(h);
    inp.preview_divisor.hash(h);
    inp.linked_state_hash.hash(h);
    inp.extra_override_hash.hash(h);
    inp.doc.has_camera_ignored_layers().hash(h);
    inp.doc.has_depth_layers().hash(h);
}

fn live_preview_scene_fingerprint(inp: &SceneFingerprintInput<'_>) -> u64 {
    if inp.persistent_scope {
        let mut h = super::playback_cache_disk::Fnv1a64::new();
        hash_scene_fingerprint(inp, &mut h);
        h.finish()
    } else {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        hash_scene_fingerprint(inp, &mut h);
        h.finish()
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_linked_layers_walk(
    layers: &mut [photocraft_doc::Layer],
    source_doc: &Document,
    frame: usize,
    cur_frame: usize,
    doc_size: photocraft_geom::Size,
    fmt: photocraft_color::PixelFormat,
    div: u8,
    depth: usize,
    ordinal: &mut usize,
    hasher: &mut super::playback_cache_disk::Fnv1a64,
) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers.iter_mut() {
        let layer_ord = *ordinal;
        *ordinal = ordinal.saturating_add(1);
        if !layer.visible {
            continue;
        }
        if let Some(v) = &layer.video
            && v.linked.is_some()
            && !v.is_empty()
        {
            let at = frame.min(v.len().saturating_sub(1));
            if let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index) {
                layer_ord.hash(hasher);
                idx.hash(hasher);
                if let Some(surf) = photocraft_engine::video_cmds::resolve_video_frame_surface(v, frame, doc_size, fmt, div, false) {
                    true.hash(hasher);
                    if let photocraft_doc::LayerContent::Raster(s) = &mut layer.content {
                        *s = surf;
                    }
                } else {
                    false.hash(hasher);
                    if frame == cur_frame
                        && let Some(src_layer) = source_doc.layer(layer.id)
                        && let photocraft_doc::LayerContent::Raster(src_surf) = &src_layer.content
                        && let photocraft_doc::LayerContent::Raster(dst_surf) = &mut layer.content
                    {
                        *dst_surf = src_surf.clone();
                    }
                }
            }
        }
        if let Some(children) = layer.children_mut() {
            resolve_linked_layers_walk(children, source_doc, frame, cur_frame, doc_size, fmt, div, depth + 1, ordinal, hasher);
        }
    }
}

fn resolve_preview_document(doc: &Document, frame: usize, cur_frame: usize, div: u8) -> (photocraft_doc::FrameAt<'_>, u64) {
    if !photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        return (doc.frame_at(frame), 0);
    }
    let mut owned = doc.frame_at(frame).into_owned();
    let doc_size = doc.size;
    let fmt = doc.pixel_format();
    let mut h = super::playback_cache_disk::Fnv1a64::new();
    let mut ordinal = 0usize;
    resolve_linked_layers_walk(&mut owned.layers, doc, frame, cur_frame, doc_size, fmt, div, 0, &mut ordinal, &mut h);
    (photocraft_doc::FrameAt::Owned(Box::new(owned)), h.finish())
}

#[allow(clippy::too_many_arguments)]
fn resolve_linked_layers_export_walk(
    layers: &mut [photocraft_doc::Layer],
    frame: usize,
    doc_size: photocraft_geom::Size,
    fmt: photocraft_color::PixelFormat,
    div: u8,
    depth: usize,
    ordinal: &mut usize,
    hasher: &mut super::playback_cache_disk::Fnv1a64,
) -> bool {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return true;
    }
    for layer in layers.iter_mut() {
        let layer_ord = *ordinal;
        *ordinal = ordinal.saturating_add(1);
        if !layer.visible {
            continue;
        }
        if let Some(v) = &layer.video
            && let Some(seq) = v.linked.as_deref()
            && !v.is_empty()
        {
            let at = frame.min(v.len().saturating_sub(1));
            if let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index) {
                layer_ord.hash(hasher);
                idx.hash(hasher);
                let Ok(surf) = photocraft_engine::linked_seq_cache::resolve_linked_surface_for_export(seq, idx, doc_size, fmt, div, false) else {
                    return false;
                };
                true.hash(hasher);
                if let photocraft_doc::LayerContent::Raster(s) = &mut layer.content {
                    *s = surf;
                }
            }
        }
        if let Some(children) = layer.children_mut()
            && !resolve_linked_layers_export_walk(children, frame, doc_size, fmt, div, depth + 1, ordinal, hasher)
        {
            return false;
        }
    }
    true
}

/// Resolves `doc` at `frame` for composed camera pre-rendering without polluting the live 384 MiB
/// `linked_seq_cache`. Returns `None` if a visible linked cel cannot be decoded from disk.
pub(crate) fn resolve_camera_prerender_doc<'a>(doc: &'a Document, frame: usize, div: u8) -> Option<(photocraft_doc::FrameAt<'a>, u64)> {
    if !photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        return Some((doc.frame_at(frame), 0));
    }
    let mut owned = doc.frame_at(frame).into_owned();
    let doc_size = doc.size;
    let fmt = doc.pixel_format();
    let mut h = super::playback_cache_disk::Fnv1a64::new();
    let mut ordinal = 0usize;
    if !resolve_linked_layers_export_walk(&mut owned.layers, frame, doc_size, fmt, div, 0, &mut ordinal, &mut h) {
        return None;
    }
    Some((photocraft_doc::FrameAt::Owned(Box::new(owned)), h.finish()))
}

fn hash_ready_linked_walk(
    layers: &[photocraft_doc::Layer],
    frame: usize,
    depth: usize,
    ordinal: &mut usize,
    hasher: &mut super::playback_cache_disk::Fnv1a64,
) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers {
        let layer_ord = *ordinal;
        *ordinal = ordinal.saturating_add(1);
        let visible = layer
            .video
            .as_ref()
            .filter(|v| !v.is_empty())
            .and_then(|v| v.overrides.at(frame.min(v.len().saturating_sub(1))))
            .and_then(|o| o.visible)
            .unwrap_or(layer.visible);
        if !visible {
            continue;
        }
        if let Some(v) = &layer.video
            && v.linked.is_some()
            && !v.is_empty()
        {
            let at = frame.min(v.len().saturating_sub(1));
            if let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index) {
                layer_ord.hash(hasher);
                idx.hash(hasher);
                true.hash(hasher);
            }
        }
        if let photocraft_doc::LayerContent::Group(g) = &layer.content {
            hash_ready_linked_walk(&g.children, frame, depth + 1, ordinal, hasher);
        }
    }
}

/// Deterministic hash of `(layer_ordinal, idx, true)` for all visible linked layers at `frame`
/// without decoding or querying `linked_seq_cache`.
pub(crate) fn linked_ready_state_hash(doc: &Document, frame: usize) -> u64 {
    if !photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        return 0;
    }
    let mut h = super::playback_cache_disk::Fnv1a64::new();
    let mut ordinal = 0usize;
    hash_ready_linked_walk(&doc.layers, frame, 0, &mut ordinal, &mut h);
    h.finish()
}

fn buffer_to_color32(buf: &photocraft_compose::Buffer) -> Arc<[Color32]> {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let mut pixels = vec![Color32::TRANSPARENT; buf.px.len()];
    let convert = |out: &mut [Color32], src: &[[f32; 4]]| {
        for (o, p) in out.iter_mut().zip(src) {
            *o = Color32::from_rgba_unmultiplied(q(p[0]), q(p[1]), q(p[2]), q(p[3]));
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        pixels
            .par_chunks_mut(16 * 1024)
            .zip(buf.px.par_chunks(16 * 1024))
            .for_each(|(o, s)| convert(o, s));
    }
    #[cfg(target_arch = "wasm32")]
    convert(&mut pixels, &buf.px);
    Arc::from(pixels)
}

fn color32_to_grayscale_image(pixels: &[Color32], w: usize, h: usize) -> egui::ColorImage {
    let mut out = vec![Color32::TRANSPARENT; pixels.len()];
    let convert = |dst: &mut [Color32], src: &[Color32]| {
        for (o, &c) in dst.iter_mut().zip(src) {
            let [r, g, b, a] = c.to_array();
            let luma = (0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b))
                .round()
                .clamp(0.0, f32::from(a)) as u8;
            *o = Color32::from_rgba_premultiplied(luma, luma, luma, a);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(16 * 1024)
            .zip(pixels.par_chunks(16 * 1024))
            .for_each(|(o, s)| convert(o, s));
    }
    #[cfg(target_arch = "wasm32")]
    convert(&mut out, pixels);
    egui::ColorImage::new([w, h], out)
}

/// Canonical viewport-independent composed camera cache dimensions derived strictly from output
/// spec, motion state, and preview divisor (ignoring panel size, aperture, and display scale).
pub(crate) fn composed_camera_cache_dims(
    out_spec: photocraft_geom::Size,
    active_motion: bool,
    preview_divisor: u8,
) -> (u32, u32) {
    let max_side = if active_motion { MAX_LIVE_PREVIEW_SIDE_PLAYING } else { MAX_LIVE_PREVIEW_SIDE_PAUSED };
    let spec_w = out_spec.width.max(1);
    let spec_h = out_spec.height.max(1);
    let cap_scale = (f64::from(max_side) / f64::from(spec_w.max(spec_h))).min(1.0);
    let base_w = ((f64::from(spec_w) * cap_scale).round() as u32).clamp(16, max_side);
    let base_h = ((f64::from(spec_h) * cap_scale).round() as u32).clamp(16, max_side);
    if active_motion && preview_divisor > 1 {
        let div = u32::from(photocraft_engine::linked_seq_cache::normalize_divisor(preview_divisor));
        ((base_w / div).max(16), (base_h / div).max(16))
    } else {
        (base_w, base_h)
    }
}

pub(crate) fn preview_target_dims_with_quality(
    out_spec: photocraft_geom::Size,
    rect: Rect,
    ppp: f32,
    active_motion: bool,
    preview_divisor: u8,
) -> (u32, u32) {
    let (w, h) = preview_target_dims(out_spec, rect, ppp, active_motion);
    if active_motion && preview_divisor > 1 {
        let div = u32::from(photocraft_engine::linked_seq_cache::normalize_divisor(preview_divisor));
        ((w / div).max(16), (h / div).max(16))
    } else {
        (w, h)
    }
}

fn preview_target_dims(out_spec: photocraft_geom::Size, rect: Rect, ppp: f32, playing: bool) -> (u32, u32) {
    let max_side = if playing { MAX_LIVE_PREVIEW_SIDE_PLAYING } else { MAX_LIVE_PREVIEW_SIDE_PAUSED };
    let safe_ppp = if ppp.is_finite() && ppp > 0.0 { ppp } else { 1.0 };
    let spec_w = out_spec.width.max(1);
    let spec_h = out_spec.height.max(1);
    let target_px_w = (rect.width().max(1.0) * safe_ppp).round().max(16.0);
    let target_px_h = (rect.height().max(1.0) * safe_ppp).round().max(16.0);
    let fit_scale = (f64::from(target_px_w) / f64::from(spec_w))
        .min(f64::from(target_px_h) / f64::from(spec_h))
        .min(1.0);
    let cap_scale = (f64::from(max_side) / f64::from(spec_w.max(spec_h))).min(1.0);
    let scale = fit_scale.min(cap_scale);
    let out_w = ((f64::from(spec_w) * scale).round() as u32).clamp(16, max_side);
    let out_h = ((f64::from(spec_h) * scale).round() as u32).clamp(16, max_side);
    (out_w, out_h)
}

fn resolve_preview_texture_id(
    cache: &mut CameraPreviewTexCache,
    ctx: &egui::Context,
    value_check: bool,
) -> Option<egui::TextureId> {
    if !value_check {
        return Some(cache.texture.id());
    }
    if cache.grayscale_texture.is_none() || cache.grayscale_fingerprint != cache.scene_fingerprint {
        let gray_img = color32_to_grayscale_image(&cache.pixels, cache.out_w as usize, cache.out_h as usize);
        if let Some(gtex) = &mut cache.grayscale_texture {
            gtex.set(gray_img, egui::TextureOptions::LINEAR);
        } else {
            cache.grayscale_texture = Some(ctx.load_texture("camera-live-preview-gray", gray_img, egui::TextureOptions::LINEAR));
        }
        cache.grayscale_fingerprint = cache.scene_fingerprint;
    }
    cache.grayscale_texture.as_ref().map(egui::TextureHandle::id)
}

fn build_preview_override_camera(
    app: &PhotocraftApp,
    cam: &CameraTrack,
    frame: usize,
    fps: f32,
) -> (Option<CameraTrack>, CameraPose, photocraft_doc::CameraDepthPose) {
    let preset_preview = app.ui.timeline.camera_preset_preview.as_ref();
    let mp_live = app.ui.timeline.multiplane_live_preview.as_ref().filter(|p| p.camera_id == cam.id.0);
    let pf_live = app.ui.timeline.post_fx_live_preview.as_ref().filter(|p| p.camera_id == cam.id.0);
    let pt_live = app.ui.timeline.particles_live_preview.as_ref().filter(|p| p.camera_id == cam.id.0);
    let fx_live = app.ui.timeline.camera_fx_live_preview.as_ref().filter(|p| p.camera_id == cam.id.0 && p.frame == frame);
    let free_preview_base = app
        .ui
        .timeline
        .camera_free_preview
        .filter(|(cid, f, _)| *cid == cam.id.0 && *f == frame)
        .map(|(_, _, p)| p);
    let depth_override = live_depth_preview_override(app, cam, frame);

    let pose = if let Some(preview) = preset_preview {
        preview.pose
    } else if let Some(base) = free_preview_base {
        pose_with_camera_shake(cam, base, frame, fps)
    } else {
        cam.eval_final_at(frame, fps)
    };

    let needs_temp = preset_preview.is_some()
        || mp_live.is_some()
        || pf_live.is_some()
        || pt_live.is_some()
        || fx_live.is_some()
        || free_preview_base.is_some()
        || depth_override.is_some();
    if !needs_temp {
        return (None, pose, cam.multiplane.eval_depth_at(frame));
    }

    let mut temp = cam.clone();
    if let Some(mp) = mp_live {
        temp.multiplane = mp.multiplane.clone();
    }
    if let Some(pf) = pf_live {
        temp.post_fx = pf.post_fx;
    }
    if let Some(pt) = pt_live
        && let Some(slot) = temp.particle_layer_mut(pt.layer_index)
    {
        *slot = pt.particles;
    }
    if let Some(fx) = fx_live {
        let interp = temp
            .fx_track(fx.channel)
            .and_then(|t| t.key_at(frame as u32))
            .map_or(photocraft_doc::CameraInterp::Linear, |k| k.interp);
        temp.set_fx_key(
            fx.channel,
            photocraft_doc::motion::ScalarKey { frame: frame as u32, value: fx.value, interp, breakdown: false },
        );
    }
    if let Some(preview) = preset_preview {
        temp.enabled = true;
        temp.handheld.enabled = false;
        temp.impact_shakes.clear();
        temp = camera_track_with_preview(&temp, frame, preview.pose);
        if preview.enable_multiplane {
            temp.multiplane.enabled = true;
        }
        if let Some(dof) = preview.dof {
            temp.multiplane.dof = dof;
        }
        if let Some(haze) = preview.haze {
            temp.multiplane.haze = haze;
        }
    } else if let Some(base) = free_preview_base {
        temp = camera_track_with_preview(&temp, frame, base);
    }
    if let Some(dp) = depth_override {
        temp = camera_track_with_depth_preview(&temp, frame, dp);
    }
    let depth_pose = depth_override.unwrap_or_else(|| temp.multiplane.eval_depth_at(frame));
    (Some(temp), pose, depth_pose)
}

struct LivePreviewOverrides<'a> {
    layer_z: Option<(u64, f32)>,
    anim_fx: Option<&'a crate::panels::anim_fx_studio::AnimFxLivePreview>,
    motion: Option<&'a crate::panels::layer_motion_panel::LayerMotionLivePreview>,
    puppet: Option<&'a crate::panels::layer_motion_panel::PuppetLivePreview>,
    /// Camera whose track must drive synced Anim FX wind (live wind drag or a pinned non-active camera).
    camera_override: Option<&'a CameraTrack>,
    live_hash: u64,
}

fn camera_override_hash(cam: &CameraTrack, frame: usize) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    cam.id.0.hash(&mut h);
    cam.enabled.hash(&mut h);
    cam.particles.hash_into(&mut h);
    cam.hash_fx_at(frame, &mut h);
    h.finish()
}

fn compute_extra_override_hash(doc: &Document, ov: &LivePreviewOverrides<'_>, revision: u64, frame: usize) -> u64 {
    let z_hash = if let Some((lid, z)) = ov.layer_z {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        lid.hash(&mut h);
        z.to_bits().hash(&mut h);
        h.finish()
    } else {
        0
    };
    let anim_fx_hash = ov
        .anim_fx
        .filter(|p| doc.layer(photocraft_doc::LayerId(p.layer_id)).is_some())
        .map_or(0, |p| p.preview_hash(revision));
    let motion_hash = ov
        .motion
        .filter(|p| doc.layer(photocraft_doc::LayerId(p.layer_id)).is_some())
        .map_or(0, |p| p.preview_hash(revision));
    let puppet_hash = ov
        .puppet
        .filter(|p| doc.layer(photocraft_doc::LayerId(p.layer_id)).is_some())
        .map_or(0, |p| p.preview_hash(revision));
    let camera_hash = ov.camera_override.map_or(0, |cam| camera_override_hash(cam, frame));
    z_hash ^ anim_fx_hash ^ motion_hash ^ puppet_hash ^ camera_hash ^ ov.live_hash
}

fn apply_live_layer_z_override<'a>(
    frame_doc: photocraft_doc::FrameAt<'a>,
    layer_z_override: Option<(u64, f32)>,
) -> photocraft_doc::FrameAt<'a> {
    let Some((lid, z)) = layer_z_override else {
        return frame_doc;
    };
    let mut owned = frame_doc.into_owned();
    if let Some(path) = owned.path_of(photocraft_doc::LayerId(lid))
        && let Some(layer) = owned.layer_at_mut(&path)
    {
        layer.z_depth = photocraft_doc::camera::clamp_depth_z(z);
    }
    photocraft_doc::FrameAt::Owned(Box::new(owned))
}

fn apply_live_anim_fx_override<'a>(
    frame_doc: photocraft_doc::FrameAt<'a>,
    anim_fx_preview: Option<&crate::panels::anim_fx_studio::AnimFxLivePreview>,
    frame: usize,
) -> photocraft_doc::FrameAt<'a> {
    let Some(preview) = anim_fx_preview else {
        return frame_doc;
    };
    let layer_id = photocraft_doc::LayerId(preview.layer_id);
    if frame_doc.doc().layer(layer_id).is_none() {
        return frame_doc;
    }
    let mut owned = frame_doc.into_owned();
    if let Some(layer) = owned.layer_mut(layer_id) {
        let mut fx = preview.fx.clone();
        if let Some(v) = &layer.video
            && !v.is_empty()
            && let Some(ov_en) = v.overrides.at(frame.min(v.len().saturating_sub(1))).and_then(|o| o.fx_enabled)
        {
            fx.enabled = ov_en;
        }
        layer.anim_fx = Some(Box::new(fx));
    }
    photocraft_doc::FrameAt::Owned(Box::new(owned))
}

fn apply_live_layer_motion_override<'a>(
    frame_doc: photocraft_doc::FrameAt<'a>,
    motion_preview: Option<&crate::panels::layer_motion_panel::LayerMotionLivePreview>,
) -> photocraft_doc::FrameAt<'a> {
    let Some(preview) = motion_preview else {
        return frame_doc;
    };
    let layer_id = photocraft_doc::LayerId(preview.layer_id);
    if frame_doc.doc().layer(layer_id).is_none() {
        return frame_doc;
    }
    let mut owned = frame_doc.into_owned();
    if let Some(layer) = owned.layer_mut(layer_id) {
        layer.anim_motion = Some(Box::new(preview.motion.clone()));
    }
    photocraft_doc::FrameAt::Owned(Box::new(owned))
}

fn apply_live_puppet_override<'a>(
    frame_doc: photocraft_doc::FrameAt<'a>,
    puppet_preview: Option<&crate::panels::layer_motion_panel::PuppetLivePreview>,
) -> photocraft_doc::FrameAt<'a> {
    let Some(preview) = puppet_preview else {
        return frame_doc;
    };
    let layer_id = photocraft_doc::LayerId(preview.layer_id);
    if frame_doc.doc().layer(layer_id).is_none() {
        return frame_doc;
    }
    let mut owned = frame_doc.into_owned();
    if let Some(layer) = owned.layer_mut(layer_id) {
        layer.anim_puppet = Some(Box::new(preview.puppet.clone()));
    }
    photocraft_doc::FrameAt::Owned(Box::new(owned))
}

fn apply_live_overrides<'a>(
    frame_doc: photocraft_doc::FrameAt<'a>,
    ov: &LivePreviewOverrides<'_>,
    frame: usize,
) -> photocraft_doc::FrameAt<'a> {
    let frame_doc = apply_live_layer_z_override(frame_doc, ov.layer_z);
    let frame_doc = apply_live_anim_fx_override(frame_doc, ov.anim_fx, frame);
    let frame_doc = apply_live_layer_motion_override(frame_doc, ov.motion);
    let frame_doc = apply_live_puppet_override(frame_doc, ov.puppet);
    apply_live_camera_override(frame_doc, ov.camera_override)
}

fn apply_live_camera_override<'a>(frame_doc: photocraft_doc::FrameAt<'a>, camera: Option<&CameraTrack>) -> photocraft_doc::FrameAt<'a> {
    let Some(cam) = camera else {
        return frame_doc;
    };
    let mut owned = frame_doc.into_owned();
    owned.cameras = Some(photocraft_doc::CameraRig::from_single(cam.clone()));
    photocraft_doc::FrameAt::Owned(Box::new(owned))
}

/// Target specification for composed Look Through Camera preview and pre-rendering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ComposedCameraTarget {
    pub cam_id: photocraft_doc::CameraId,
    pub play_size: [u32; 2],
    pub paused_size: [u32; 2],
    pub div: u8,
    pub encode_srgb: bool,
}

/// Resolves the active composed Look Through Camera target dimensions and encoding, if any.
pub(crate) fn active_composed_camera_target(app: &PhotocraftApp, doc: &Document, ppp: f32) -> Option<ComposedCameraTarget> {
    if !app.ui.timeline.camera_view_active {
        return None;
    }
    let rect = if app.last_canvas_rect.is_positive() {
        app.last_canvas_rect
    } else {
        Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0))
    };
    let safe_ppp = if ppp.is_finite() { ppp.max(1.0) } else { 1.0 };
    let (_, st_cam) = effective_camera_view(app, doc, rect, safe_ppp, app.ui.view.display_aspect())?;
    let (cam_id, out_spec) = camera_view_needs_composed_preview(app, doc, &st_cam)?;
    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    let (pw, ph) = composed_camera_cache_dims(out_spec, true, div);
    let (qw, qh) = composed_camera_cache_dims(out_spec, false, div);
    let (display, _) = super::display::canvas_display(app, doc, None);
    let encode_srgb = display.is_some_and(|d| d.encode_srgb);
    Some(ComposedCameraTarget {
        cam_id,
        play_size: [pw, ph],
        paused_size: [qw, qh],
        div,
        encode_srgb,
    })
}

/// Returns `true` when Look Through Camera is active with a composed preview pipeline.
pub(crate) fn doc_has_composed_camera_view(app: &PhotocraftApp, doc: &Document) -> bool {
    active_composed_camera_target(app, doc, 1.0).is_some()
}

/// Pure scene fingerprint computation for background camera pre-render workers.
pub(crate) fn camera_scene_fp_for_stamp(
    doc: &Document,
    content_stamp: u64,
    frame: usize,
    cam: &CameraTrack,
    div: u8,
    linked_state_hash: u64,
    persistent_scope: bool,
) -> u64 {
    let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    let pose = cam.eval_final_at(frame, fps);
    let depth_pose = cam.multiplane.eval_depth_at(frame);
    live_preview_scene_fingerprint(&SceneFingerprintInput {
        doc,
        content_stamp,
        frame,
        cam,
        pose,
        depth_pose,
        preview_divisor: div,
        linked_state_hash,
        extra_override_hash: 0,
        persistent_scope,
    })
}

/// Computes `(scene_fp, gpu_scene_fp, content_stamp)` for a composed camera frame using the shared memo.
#[allow(clippy::too_many_arguments)]
pub(crate) fn camera_frame_fingerprints(
    app: &PhotocraftApp,
    doc: &Document,
    revision: u64,
    frame: usize,
    cam: &CameraTrack,
    div: u8,
    encode_srgb: bool,
    linked_state_hash: u64,
) -> (u64, u64, u64) {
    let content_stamp = app.playback_cache.cached_stamp_shared(doc, revision, frame);
    let persistent_scope = app.playback_cache.is_doc_persistent(doc.id);
    let scene_fp = camera_scene_fp_for_stamp(doc, content_stamp, frame, cam, div, linked_state_hash, persistent_scope);
    let gpu_scene_fp = scene_fp ^ if encode_srgb { 0x9e37_79b9_7f4a_7c15 } else { 0 };
    (scene_fp, gpu_scene_fp, content_stamp)
}

/// Returns the highest cache tier holding `frame` for the given composed camera `target`.
pub(crate) fn camera_frame_tier(
    app: &PhotocraftApp,
    doc: &Document,
    revision: u64,
    frame: usize,
    target: &ComposedCameraTarget,
) -> super::playback_cache::FrameCacheTier {
    use super::playback_cache::FrameCacheTier;
    let Some(cam) = active_camera_for_preview(doc, frame).or_else(|| doc.cameras.as_ref().and_then(|r| r.camera(target.cam_id))) else {
        return FrameCacheTier::None;
    };
    let linked_hash = linked_ready_state_hash(doc, frame);
    let (scene_fp, gpu_scene_fp, _) = camera_frame_fingerprints(app, doc, revision, frame, cam, target.div, target.encode_srgb, linked_hash);
    let sizes: &[[u32; 2]] = if !app.ui.timeline.playing && target.paused_size != target.play_size {
        &[target.play_size, target.paused_size]
    } else {
        std::slice::from_ref(&target.play_size)
    };
    let disp_key = crate::gpu_canvas::camera_playback_disp_key(false);
    let mut best = FrameCacheTier::None;
    for &[w, h] in sizes {
        if let Some(gpu) = app.gpu.as_ref() {
            if gpu.has_cached_camera_frame(doc.id.0, gpu_scene_fp, [w, h], false) {
                return FrameCacheTier::RamGpu;
            }
            match app.playback_cache.tier_of((doc.id, gpu_scene_fp, disp_key, w, h)) {
                FrameCacheTier::RamGpu => return FrameCacheTier::RamGpu,
                FrameCacheTier::Disk => best = FrameCacheTier::Disk,
                FrameCacheTier::None => {}
            }
        }
        if camera_frame_cache().lock().unwrap_or_else(PoisonError::into_inner).contains((doc.id, scene_fp, w, h)) {
            return FrameCacheTier::RamGpu;
        }
        match app.playback_cache.tier_of((doc.id, scene_fp, disp_key, w, h)) {
            FrameCacheTier::RamGpu => return FrameCacheTier::RamGpu,
            FrameCacheTier::Disk => best = FrameCacheTier::Disk,
            FrameCacheTier::None => {}
        }
    }
    best
}

/// Read-only check whether `frame` for `cam_id` is already cached at `size` across L0 VRAM,
/// L1/L2 `PlaybackCache`, or the CPU `camera_frame_cache()` LRU.
#[allow(clippy::too_many_arguments)]
fn camera_frame_cached_at_size(
    app: &PhotocraftApp,
    doc: &Document,
    content_rev: u64,
    frame: usize,
    cam_id: photocraft_doc::CameraId,
    size: [u32; 2],
    div: u8,
    encode_srgb: bool,
) -> bool {
    let Some(cam) = doc
        .cameras
        .as_ref()
        .and_then(|r| r.camera(cam_id))
        .or_else(|| active_camera_for_preview(doc, frame))
    else {
        return false;
    };
    let lhash = linked_ready_state_hash(doc, frame);
    let (scene_fp, gpu_scene_fp, _) = camera_frame_fingerprints(app, doc, content_rev, frame, cam, div, encode_srgb, lhash);
    let disp_key = crate::gpu_canvas::camera_playback_disp_key(false);
    if let Some(gpu) = app.gpu.as_ref()
        && (gpu.has_cached_camera_frame(doc.id.0, gpu_scene_fp, size, false)
            || app.playback_cache.contains((doc.id, gpu_scene_fp, disp_key, size[0], size[1])))
    {
        return true;
    }
    app.playback_cache.contains((doc.id, scene_fp, disp_key, size[0], size[1]))
        || camera_frame_cache().lock().unwrap_or_else(PoisonError::into_inner).contains((doc.id, scene_fp, size[0], size[1]))
}

/// Read-only check whether `frame` for the active Look Through Camera is already resident in
/// L0 GPU `camera_frame_cache`, L1/L2 `PlaybackCache`, or the CPU RAM `camera_frame_cache()` LRU
/// without triggering renders.
pub(crate) fn is_camera_frame_cached(app: &PhotocraftApp, doc: &Document, frame: usize) -> bool {
    let Some(cam) = active_camera_for_preview(doc, frame) else {
        return false;
    };
    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    let content_rev = app
        .session
        .active()
        .filter(|s| s.doc.id == doc.id)
        .map_or(0, |s| s.content_revision());
    let (w, h) = composed_camera_cache_dims(cam.output_size(doc.size), app.ui.timeline.playing, div);
    let encode_srgb = app.gpu.as_ref().is_some_and(|_| {
        super::display::canvas_display(app, doc, None).0.is_some_and(|d| d.encode_srgb)
    });
    camera_frame_cached_at_size(app, doc, content_rev, frame, cam.id, [w, h], div, encode_srgb)
}

/// Whether the user is actively scrubbing the timeline strip or ruler.
pub(crate) fn is_camera_scrubbing(app: &PhotocraftApp) -> bool {
    matches!(app.ui.timeline.strip_drag, Some(crate::timeline_ui::StripDrag::Scrub))
}

pub(crate) fn is_preview_interactive_drag(app: &PhotocraftApp) -> bool {
    app.ui.timeline.camera_drag.is_some()
        || app.ui.timeline.multiplane_ui.overhead_drag_cam.is_some()
        || app.ui.timeline.multiplane_ui.overhead_drag_layer.is_some()
        || app.ui.timeline.multiplane_live_preview.is_some()
        || app.ui.timeline.post_fx_live_preview.is_some()
        || app.ui.timeline.particles_live_preview.is_some()
        || app.ui.timeline.camera_fx_live_preview.as_ref().is_some_and(|p| p.dragging)
        || app.ui.timeline.anim_fx_live_preview.is_some()
        || app.ui.timeline.layer_motion_gizmo_drag.is_some()
        || app.ui.timeline.layer_motion_live_preview.as_ref().is_some_and(|p| p.dragging)
        || app.ui.timeline.puppet_pin_drag.is_some()
        || app.ui.timeline.puppet_live_preview.as_ref().is_some_and(|p| p.dragging)
        || app.ui.timeline.camera_preset_preview.is_some()
}

fn build_preview_override_camera_with_drag(
    app: &PhotocraftApp,
    cam: &CameraTrack,
    frame: usize,
    fps: f32,
    interactive_drag: bool,
) -> (Option<CameraTrack>, CameraPose, photocraft_doc::CameraDepthPose) {
    let (mut temp_cam, pose, depth_pose) = build_preview_override_camera(app, cam, frame, fps);
    if interactive_drag && temp_cam.as_ref().unwrap_or(cam).motion_blur.enabled {
        let mut overridden = temp_cam.unwrap_or_else(|| cam.clone());
        overridden.motion_blur.enabled = false;
        temp_cam = Some(overridden);
    }
    (temp_cam, pose, depth_pose)
}

fn camera_preview_throttle_remaining(
    pool: &CameraPreviewCachePool,
    pool_key: PreviewCacheKey,
    now: f64,
    stroke_active: bool,
    interactive_drag: bool,
) -> Option<f64> {
    let window = if stroke_active {
        0.05
    } else if interactive_drag {
        0.016
    } else {
        return None;
    };
    pool.get(pool_key).and_then(|c| {
        let elapsed = now - c.last_render_time;
        (now >= c.last_render_time && elapsed < window).then_some(window - elapsed)
    })
}

struct GpuCameraPreviewInput<'a> {
    ctx: &'a egui::Context,
    gpu: &'a crate::gpu_canvas::GpuCanvas,
    encode_srgb: bool,
    playing: bool,
    stroke_active: bool,
    doc: &'a Document,
    pre_resolved: Option<&'a photocraft_doc::FrameAt<'a>>,
    fp_doc: &'a Document,
    overrides: &'a LivePreviewOverrides<'a>,
    render_cam: &'a CameraTrack,
    frame: usize,
    fps: f32,
    req_w: u32,
    req_h: u32,
    value_check: bool,
    interactive_drag: bool,
    pool_key: PreviewCacheKey,
    scene_fp: u64,
    scene_stamp: u64,
    cache_enabled: bool,
    allow_live_cache_write: bool,
}

/// Which backend supplied the current camera preview texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CameraPreviewSource {
    GpuCached,
    GpuLive,
    Cpu,
}

fn try_gpu_camera_preview(
    playback_cache: &mut super::playback_cache::PlaybackCache,
    inp: &GpuCameraPreviewInput<'_>,
) -> Option<(egui::TextureId, CameraPreviewSource)> {
    let slot_key = (inp.pool_key.camera_id, inp.pool_key.bucket_w, inp.pool_key.bucket_h, inp.value_check);
    let gpu_scene_fp = inp.scene_fp ^ if inp.encode_srgb { 0x9e37_79b9_7f4a_7c15 } else { 0 };
    if inp.cache_enabled
        && let Some(tex_id) = inp.gpu.try_cached_camera_preview(slot_key, inp.doc.id.0, gpu_scene_fp, [inp.req_w, inp.req_h], inp.value_check)
    {
        return Some((tex_id, CameraPreviewSource::GpuCached));
    }
    let cam_pb_key = (inp.doc.id, gpu_scene_fp, crate::gpu_canvas::camera_playback_disp_key(inp.value_check), inp.req_w, inp.req_h);
    if inp.cache_enabled
        && !inp.interactive_drag
        && !inp.stroke_active
        && let Some((premul, _)) = playback_cache.get(cam_pb_key)
        && let Some(tex_id) = inp.gpu.upload_cached_camera_preview(
            slot_key,
            inp.doc.id.0,
            gpu_scene_fp,
            [inp.req_w, inp.req_h],
            inp.value_check,
            premul,
        )
    {
        return Some((tex_id, CameraPreviewSource::GpuCached));
    }
    if !inp.gpu.supports_camera_gpu(inp.fp_doc, inp.render_cam, inp.req_w, inp.req_h) {
        return None;
    }
    inp.gpu.start_camera_gpu(inp.ctx);
    if inp.fp_doc.has_active_anim_fx() || inp.fp_doc.has_active_anim_motion() || inp.fp_doc.has_active_anim_puppet() {
        inp.gpu.start_anim_gpu(inp.ctx);
    }
    if !inp.gpu.is_camera_gpu_ready() {
        return None;
    }
    let owned_doc;
    let resolved_doc = match inp.pre_resolved {
        Some(fd) => fd.doc(),
        None => {
            owned_doc = apply_live_overrides(inp.doc.frame_at(inp.frame), inp.overrides, inp.frame);
            owned_doc.doc()
        }
    };
    let gpu_req = photocraft_gpu::CameraGpuRequest {
        doc: resolved_doc,
        track: inp.render_cam,
        frame: inp.frame,
        fps: inp.fps,
        out_w: inp.req_w,
        out_h: inp.req_h,
        value_check: inp.value_check,
        encode_srgb: inp.encode_srgb,
        is_interactive_draft: inp.interactive_drag,
        is_playing: inp.playing,
        scene_stamp: inp.scene_stamp,
    };
    let store_vram_cache = inp.allow_live_cache_write && !inp.interactive_drag && !inp.stroke_active;
    let capture_for_ram = store_vram_cache && !playback_cache.contains(cam_pb_key);
    inp.gpu
        .render_camera_preview(slot_key, gpu_scene_fp, &gpu_req, store_vram_cache, capture_for_ram)
        .ok()
        .map(|tex_id| (tex_id, CameraPreviewSource::GpuLive))
}

fn wind_camera_override<'a>(doc: &Document, has_temp: bool, render_cam: &'a CameraTrack, frame: usize) -> Option<&'a CameraTrack> {
    (photocraft_doc::anim_fx::doc_has_camera_wind_sync(doc)
        && (has_temp || doc.active_camera_at(frame).map(|c| c.id) != Some(render_cam.id)))
    .then_some(render_cam)
}

/// Shared live camera preview texture provider for Look Through Camera, PiP, and Camera Monitor.
pub(crate) fn ensure_camera_preview_texture(app: &mut PhotocraftApp, req: &CameraPreviewRequest<'_>) -> Option<egui::TextureId> {
    ensure_camera_preview_texture_with_source(app, req).map(|(id, _)| id)
}

struct FastLinkedCacheLookupInput<'a> {
    ctx: &'a egui::Context,
    gpu_opt: Option<&'a crate::gpu_canvas::GpuCanvas>,
    doc: &'a Document,
    content_stamp: u64,
    frame: usize,
    cam: &'a CameraTrack,
    pose: CameraPose,
    depth_pose: photocraft_doc::CameraDepthPose,
    div: u8,
    encode_srgb: bool,
    req_w: u32,
    req_h: u32,
    pool_key: PreviewCacheKey,
    value_check: bool,
    diag_t0: Option<f64>,
}

fn try_fast_linked_camera_cache_hit(
    app: &mut PhotocraftApp,
    inp: &FastLinkedCacheLookupInput<'_>,
) -> Option<(egui::TextureId, CameraPreviewSource)> {
    let ready_lhash = linked_ready_state_hash(inp.doc, inp.frame);
    let persistent_scope = app.playback_cache.is_doc_persistent(inp.doc.id);
    let ready_scene_fp = live_preview_scene_fingerprint(&SceneFingerprintInput {
        doc: inp.doc,
        content_stamp: inp.content_stamp,
        frame: inp.frame,
        cam: inp.cam,
        pose: inp.pose,
        depth_pose: inp.depth_pose,
        preview_divisor: inp.div,
        linked_state_hash: ready_lhash,
        extra_override_hash: 0,
        persistent_scope,
    });
    let ready_gpu_scene_fp = ready_scene_fp ^ if inp.encode_srgb { 0x9e37_79b9_7f4a_7c15 } else { 0 };
    let slot_key = (inp.pool_key.camera_id, inp.pool_key.bucket_w, inp.pool_key.bucket_h, inp.value_check);
    let doc_id = inp.doc.id;
    let size = [inp.req_w, inp.req_h];
    if let Some(gpu) = inp.gpu_opt {
        let gpu_hit = gpu
            .try_cached_camera_preview(slot_key, doc_id.0, ready_gpu_scene_fp, size, inp.value_check)
            .or_else(|| {
                let cam_pb_key = (
                    doc_id,
                    ready_gpu_scene_fp,
                    crate::gpu_canvas::camera_playback_disp_key(inp.value_check),
                    inp.req_w,
                    inp.req_h,
                );
                let (premul, _) = app.playback_cache.get(cam_pb_key)?;
                gpu.upload_cached_camera_preview(slot_key, doc_id.0, ready_gpu_scene_fp, size, inp.value_check, premul)
            });
        if let Some(tex_id) = gpu_hit {
            if let Some(t0) = inp.diag_t0 {
                crate::session_diagnostics::note_camera_preview(
                    app,
                    crate::gpu_canvas::now_ms() - t0,
                    crate::session_diagnostics::CameraFrameSourceKind::GpuCached,
                );
            }
            return Some((tex_id, CameraPreviewSource::GpuCached));
        }
    }
    let mut ram_hit = camera_frame_cache()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get((doc_id, ready_scene_fp, inp.req_w, inp.req_h));
    if ram_hit.is_none() {
        let cpu_pb_key = (
            doc_id,
            ready_scene_fp,
            crate::gpu_canvas::camera_playback_disp_key(false),
            inp.req_w,
            inp.req_h,
        );
        if let Some((premul, _)) = app.playback_cache.get(cpu_pb_key)
            && premul.len() == (inp.req_w as usize).saturating_mul(inp.req_h as usize).saturating_mul(4)
        {
            let pixels: Arc<[Color32]> = premul
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&[r, g, b, a]| Color32::from_rgba_premultiplied(r, g, b, a))
                .collect();
            camera_frame_cache()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert((doc_id, ready_scene_fp, inp.req_w, inp.req_h), Arc::clone(&pixels));
            ram_hit = Some(pixels);
        }
    }
    let pixels = ram_hit?;
    let now = inp.ctx.input(|i| i.time);
    app.ui
        .timeline
        .camera_preview_cache
        .upsert_color32(inp.pool_key, inp.ctx, ready_scene_fp, now, inp.req_w, inp.req_h, pixels);
    let cache = app.ui.timeline.camera_preview_cache.get_mut_touch(inp.pool_key)?;
    let tex_id = resolve_preview_texture_id(cache, inp.ctx, inp.value_check)?;
    if let Some(t0) = inp.diag_t0 {
        crate::session_diagnostics::note_camera_preview(
            app,
            crate::gpu_canvas::now_ms() - t0,
            crate::session_diagnostics::CameraFrameSourceKind::CpuCached,
        );
    }
    Some((tex_id, CameraPreviewSource::Cpu))
}

/// While `CameraGpuRenderer` is actively compiling on its background thread for a GPU-supported
/// scene, avoid running a synchronous CPU `render_camera_frame` fallback; schedule a repaint and
/// return an already-cached pool texture if present (or `None` to keep the base canvas visible).
fn pending_camera_gpu_preview(
    preview_cache: &mut CameraPreviewCachePool,
    req: &CameraPreviewRequest<'_>,
    gpu_opt: Option<&crate::gpu_canvas::GpuCanvas>,
    fp_doc: &Document,
    render_cam: &CameraTrack,
    size: [u32; 2],
    pool_key: PreviewCacheKey,
) -> Option<Option<(egui::TextureId, CameraPreviewSource)>> {
    let gpu = gpu_opt?;
    if !gpu.is_camera_gpu_building() || !gpu.supports_camera_gpu(fp_doc, render_cam, size[0], size[1]) {
        return None;
    }
    req.ctx.request_repaint_after(std::time::Duration::from_millis(16));
    let cached = preview_cache
        .get_mut_touch(pool_key)
        .and_then(|cache| resolve_preview_texture_id(cache, req.ctx, req.value_check))
        .map(|id| (id, CameraPreviewSource::Cpu));
    Some(cached)
}

/// Like [`ensure_camera_preview_texture`], also returning which backend produced the preview texture.
pub(crate) fn ensure_camera_preview_texture_with_source(
    app: &mut PhotocraftApp,
    req: &CameraPreviewRequest<'_>,
) -> Option<(egui::TextureId, CameraPreviewSource)> {
    let diag_t0 = app.session_diag.is_tracking_camera().then(crate::gpu_canvas::now_ms);
    let stroke_active = req.throttle_stroke && app.live_stroke.is_some();
    let interactive_drag = is_preview_interactive_drag(app);
    let (doc_arc, content_stamp, revision, live_hash) = {
        let live = super::strokes::live_stroke(app, req.idx);
        let live_hash = live.map_or(0, |l| l.display_key().wrapping_mul(0x517c_c1b7_2722_0a95));
        let st = app.session.documents().get(req.idx)?;
        let content_rev = st.content_revision();
        let doc_arc = Arc::clone(live.map_or(&st.doc, |l| l.doc()));
        let content_stamp = if live.is_none() {
            app.playback_cache.cached_stamp_shared(&doc_arc, content_rev, req.frame)
        } else {
            doc_arc.content_stamp(req.frame)
        };
        (doc_arc, content_stamp, st.revision, live_hash)
    };
    let doc = &doc_arc;
    let tl = doc.timeline.as_ref()?;
    let default_cam = CameraTrack::default();
    let cam = doc
        .cameras
        .as_ref()
        .and_then(|r| r.camera(req.cam_id))
        .or_else(|| active_camera_for_preview(doc, req.frame))
        .or_else(|| app.ui.timeline.camera_preset_preview.as_ref().map(|_| &default_cam))?;

    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    let (temp_cam, pose, depth_pose) = build_preview_override_camera_with_drag(app, cam, req.frame, tl.fps, interactive_drag);
    let render_cam = temp_cam.as_ref().unwrap_or(cam);

    let req_w = req.req_w.max(16);
    let req_h = req.req_h.max(16);
    let pool_key = PreviewCacheKey::from_req(cam.id.0, req_w, req_h);
    let gpu_allowed = app.session.prefs().performance.effective_rendering_mode() != photocraft_engine::prefs::RenderingMode::Cpu;
    let gpu_opt = gpu_allowed.then(|| app.gpu.clone()).flatten();

    let cache_enabled = super::playback_cache::playback_cache_enabled(app);
    let has_linked = photocraft_engine::video_cmds::doc_has_linked_video(doc);
    let no_overrides = live_hash == 0
        && wind_camera_override(doc, temp_cam.is_some(), render_cam, req.frame).is_none()
        && app
            .ui
            .timeline
            .multiplane_live_preview
            .as_ref()
            .filter(|p| p.camera_id == cam.id.0)
            .and_then(|p| p.layer_z_override)
            .is_none()
        && app
            .ui
            .timeline
            .anim_fx_live_preview
            .as_ref()
            .is_none_or(|p| p.doc_id != doc.id.0)
        && app
            .ui
            .timeline
            .layer_motion_live_preview
            .as_ref()
            .is_none_or(|p| p.doc_id != doc.id.0 || p.frame != req.frame)
        && app
            .ui
            .timeline
            .puppet_live_preview
            .as_ref()
            .is_none_or(|p| p.doc_id != doc.id.0 || p.frame != req.frame);
    if cache_enabled && !interactive_drag && !stroke_active && has_linked && no_overrides {
        let fast_encode_srgb = gpu_opt
            .as_ref()
            .is_some_and(|_| super::display::canvas_display(app, doc, None).0.is_some_and(|d| d.encode_srgb));
        let hit = try_fast_linked_camera_cache_hit(
            app,
            &FastLinkedCacheLookupInput {
                ctx: req.ctx,
                gpu_opt: gpu_opt.as_ref(),
                doc,
                content_stamp,
                frame: req.frame,
                cam: render_cam,
                pose,
                depth_pose,
                div,
                encode_srgb: fast_encode_srgb,
                req_w,
                req_h,
                pool_key,
                value_check: req.value_check,
                diag_t0,
            },
        );
        if hit.is_some() {
            return hit;
        }
    }

    let overrides = LivePreviewOverrides {
        layer_z: app
            .ui
            .timeline
            .multiplane_live_preview
            .as_ref()
            .filter(|p| p.camera_id == cam.id.0)
            .and_then(|p| p.layer_z_override),
        anim_fx: app
            .ui
            .timeline
            .anim_fx_live_preview
            .as_ref()
            .filter(|p| p.doc_id == doc.id.0),
        motion: app
            .ui
            .timeline
            .layer_motion_live_preview
            .as_ref()
            .filter(|p| p.doc_id == doc.id.0 && p.frame == req.frame),
        puppet: app
            .ui
            .timeline
            .puppet_live_preview
            .as_ref()
            .filter(|p| p.doc_id == doc.id.0 && p.frame == req.frame),
        camera_override: wind_camera_override(doc, temp_cam.is_some(), render_cam, req.frame),
        live_hash,
    };

    let (pre_resolved, linked_state_hash) = if has_linked {
        let (frame_doc, lhash) = resolve_preview_document(doc, req.frame, tl.current, div);
        (Some(apply_live_overrides(frame_doc, &overrides, req.frame)), lhash)
    } else {
        (None, 0)
    };
    let fp_doc: &Document = pre_resolved.as_ref().map_or(doc.as_ref(), |fd| fd.doc());
    let extra_override_hash = compute_extra_override_hash(fp_doc, &overrides, revision, req.frame);
    let persistent_scope = app.playback_cache.is_doc_persistent(doc.id);
    let scene_fp = live_preview_scene_fingerprint(&SceneFingerprintInput {
        doc: fp_doc,
        content_stamp,
        frame: req.frame,
        cam: render_cam,
        pose,
        depth_pose,
        preview_divisor: div,
        linked_state_hash,
        extra_override_hash,
        persistent_scope,
    });

    let doc_id = doc.id;
    let playing = app.ui.timeline.playing;
    let allow_live_cache_write = super::playback_cache::doc_effective_live_playback_cache_write(app, doc);
    let allow_disk_spill = super::playback_cache::doc_effective_disk_spill(app, doc);
    let encode_srgb = gpu_opt
        .as_ref()
        .is_some_and(|_| super::display::canvas_display(app, fp_doc, None).0.is_some_and(|d| d.encode_srgb));

    if let Some(gpu) = gpu_opt.as_ref()
        && let Some((tex_id, src)) = try_gpu_camera_preview(
            &mut app.playback_cache,
            &GpuCameraPreviewInput {
                ctx: req.ctx,
                gpu,
                encode_srgb,
                playing,
                stroke_active,
                doc,
                pre_resolved: pre_resolved.as_ref(),
                fp_doc,
                overrides: &overrides,
                render_cam,
                frame: req.frame,
                fps: tl.fps,
                req_w,
                req_h,
                value_check: req.value_check,
                interactive_drag,
                pool_key,
                scene_fp,
                scene_stamp: content_stamp ^ linked_state_hash ^ extra_override_hash,
                cache_enabled,
                allow_live_cache_write,
            },
        )
    {
        if let Some(t0) = diag_t0 {
            let kind = match src {
                CameraPreviewSource::GpuCached => crate::session_diagnostics::CameraFrameSourceKind::GpuCached,
                CameraPreviewSource::GpuLive => crate::session_diagnostics::CameraFrameSourceKind::GpuLive,
                CameraPreviewSource::Cpu => crate::session_diagnostics::CameraFrameSourceKind::CpuCached,
            };
            crate::session_diagnostics::note_camera_preview(app, crate::gpu_canvas::now_ms() - t0, kind);
        }
        return Some((tex_id, src));
    }

    if let Some(pending) = pending_camera_gpu_preview(
        &mut app.ui.timeline.camera_preview_cache,
        req,
        gpu_opt.as_ref(),
        fp_doc,
        render_cam,
        [req_w, req_h],
        pool_key,
    ) {
        return pending;
    }

    let mut cpu_rendered = false;
    let half_res = stroke_active || interactive_drag;
    let target_w = if half_res { (req_w / 2).max(16) } else { req_w };
    let target_h = if half_res { (req_h / 2).max(16) } else { req_h };
    let now = req.ctx.input(|i| i.time);

    let cache_hit = app
        .ui
        .timeline
        .camera_preview_cache
        .get(pool_key)
        .is_some_and(|c| c.scene_fingerprint == scene_fp && c.out_w >= target_w && c.out_h >= target_h);

    let reusable_key = if cache_hit {
        None
    } else {
        app.ui.timeline.camera_preview_cache.find_reusable_key(cam.id.0, scene_fp, target_w, target_h)
    };

    if !cache_hit && reusable_key.is_none() {
        let mut ram_hit = (cache_enabled && !interactive_drag && !stroke_active)
            .then(|| camera_frame_cache().lock().unwrap_or_else(PoisonError::into_inner).get((doc_id, scene_fp, target_w, target_h)))
            .flatten();
        if cache_enabled && ram_hit.is_none() && !interactive_drag && !stroke_active {
            let cpu_pb_key = (doc_id, scene_fp, crate::gpu_canvas::camera_playback_disp_key(false), target_w, target_h);
            if let Some((premul, _)) = app.playback_cache.get(cpu_pb_key)
                && premul.len() == (target_w as usize).saturating_mul(target_h as usize).saturating_mul(4)
            {
                let pixels: Arc<[Color32]> = premul
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&[r, g, b, a]| Color32::from_rgba_premultiplied(r, g, b, a))
                    .collect();
                camera_frame_cache()
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert((doc_id, scene_fp, target_w, target_h), Arc::clone(&pixels));
                ram_hit = Some(pixels);
            }
        }
        if let Some(pixels) = ram_hit {
            app.ui
                .timeline
                .camera_preview_cache
                .upsert_color32(pool_key, req.ctx, scene_fp, now, target_w, target_h, pixels);
        } else if let Some(rem_sec) =
            camera_preview_throttle_remaining(&app.ui.timeline.camera_preview_cache, pool_key, now, stroke_active, interactive_drag)
        {
            let wait_ms = ((rem_sec * 1000.0).ceil() as u64).clamp(1, 100);
            req.ctx.request_repaint_after(std::time::Duration::from_millis(wait_ms));
        } else {
            let miss_doc;
            let resolved_doc = match pre_resolved.as_ref() {
                Some(fd) => fd.doc(),
                None => {
                    miss_doc = apply_live_overrides(doc.frame_at(req.frame), &overrides, req.frame);
                    miss_doc.doc()
                }
            };
            let _draft = if interactive_drag { Some(photocraft_compose::InteractiveDraftGuard::enter()) } else { None };
            cpu_rendered = true;
            let buf = photocraft_compose::camera::render_camera_frame(resolved_doc, render_cam, req.frame, tl.fps, target_w, target_h);
            drop(_draft);
            let w = buf.rect.width().max(1);
            let h = buf.rect.height().max(1);
            let pixels = buffer_to_color32(&buf);
            if allow_live_cache_write && !interactive_drag && !stroke_active {
                camera_frame_cache()
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert((doc_id, scene_fp, w, h), Arc::clone(&pixels));
                let mut premul = Vec::with_capacity(pixels.len().saturating_mul(4));
                let mut opaque = true;
                for c in pixels.iter() {
                    let arr = c.to_array();
                    opaque &= arr[3] == 255;
                    premul.extend_from_slice(&arr);
                }
                let cpu_pb_key = (doc_id, scene_fp, crate::gpu_canvas::camera_playback_disp_key(false), w, h);
                app.playback_cache.insert_with_spill(cpu_pb_key, premul, opaque, allow_disk_spill);
            }
            app.ui
                .timeline
                .camera_preview_cache
                .upsert_color32(pool_key, req.ctx, scene_fp, now, w, h, pixels);
        }
    }

    let cache = app.ui.timeline.camera_preview_cache.get_mut_touch(reusable_key.unwrap_or(pool_key))?;
    let res = resolve_preview_texture_id(cache, req.ctx, req.value_check).map(|id| (id, CameraPreviewSource::Cpu));
    if res.is_some()
        && let Some(t0) = diag_t0
    {
        let kind = if cpu_rendered {
            crate::session_diagnostics::CameraFrameSourceKind::CpuLive
        } else {
            crate::session_diagnostics::CameraFrameSourceKind::CpuCached
        };
        crate::session_diagnostics::note_camera_preview(app, crate::gpu_canvas::now_ms() - t0, kind);
    }
    res
}

pub(crate) fn camera_has_composed_fx_live(
    cam: &CameraTrack,
    fx_live: Option<CameraFxLivePreview>,
    frame: usize,
) -> (bool, bool) {
    if !cam.enabled {
        return (false, false);
    }
    let Some(fx) = fx_live.filter(|p| p.camera_id == cam.id.0 && p.frame == frame) else {
        return (cam.eval_post_fx_at(frame).is_active(), cam.has_active_particles_at(frame));
    };
    let mut temp = cam.clone();
    let interp = temp
        .fx_track(fx.channel)
        .and_then(|t| t.key_at(frame as u32))
        .map_or(photocraft_doc::CameraInterp::Linear, |k| k.interp);
    temp.set_fx_key(
        fx.channel,
        photocraft_doc::motion::ScalarKey { frame: frame as u32, value: fx.value, interp, breakdown: false },
    );
    (temp.eval_post_fx_at(frame).is_active(), temp.has_active_particles_at(frame))
}

fn camera_view_needs_composed_preview(
    app: &PhotocraftApp,
    doc: &Document,
    st_cam: &CameraViewFrameState,
) -> Option<(photocraft_doc::CameraId, photocraft_geom::Size)> {
    let has_preset_preview = app.ui.timeline.camera_preset_preview.is_some();
    let preset_needs_composed = app
        .ui
        .timeline
        .camera_preset_preview
        .as_ref()
        .is_some_and(|p| p.enable_multiplane || p.depth_pose.is_some());
    let pf_live = app.ui.timeline.post_fx_live_preview;
    let pt_live = app.ui.timeline.particles_live_preview;
    let fx_live = app.ui.timeline.camera_fx_live_preview;
    let default_cam = CameraTrack::default();
    let cam = doc
        .cameras
        .as_ref()
        .and_then(|r| r.camera(st_cam.camera_id))
        .or_else(|| active_camera_for_preview(doc, st_cam.frame))
        .or_else(|| has_preset_preview.then_some(&default_cam))?;
    let pf_live_active = pf_live.as_ref().is_some_and(|p| p.camera_id == cam.id.0 && cam.enabled && p.post_fx.is_active());
    let pt_live_active = pt_live.as_ref().is_some_and(|p| p.camera_id == cam.id.0 && cam.enabled && p.particles.is_active());
    let (fx_post_active, fx_pt_active) = camera_has_composed_fx_live(cam, fx_live, st_cam.frame);
    let needs_composed = preset_needs_composed
        || pf_live_active
        || pt_live_active
        || fx_post_active
        || fx_pt_active
        || camera_needs_composed_preview(doc, cam);
    if has_preset_preview && !needs_composed {
        return None;
    }
    needs_composed.then(|| (cam.id, cam.output_size(doc.size)))
}

/// Whether Look Through Camera can skip recompositing the base canvas this frame because the
/// composed camera preview immediately paints over the entire aperture.
pub(crate) fn camera_view_skips_base_canvas_refresh(app: &PhotocraftApp, doc: &Document, st_cam: &CameraViewFrameState) -> bool {
    (app.ui.timeline.playing || is_camera_scrubbing(app) || is_preview_interactive_drag(app))
        && app.live_stroke.is_none()
        && app.ui.dialogs.is_empty()
        && app.ui.transform.is_none()
        && !app.ui.view.pattern_preview
        && !doc.has_artboards()
        && !app.ui.timeline.onion.enabled
        && app.filter_preview.is_none()
        && app.live_adjust.is_none()
        && camera_view_needs_composed_preview(app, doc, st_cam).is_some()
}

fn paint_live_camera_frame_preview(
    app: &mut PhotocraftApp,
    painter: &egui::Painter,
    ctx: &egui::Context,
    rect: Rect,
    idx: usize,
    st_cam: &CameraViewFrameState,
) -> Option<CameraPreviewSource> {
    let aperture = st_cam.aperture;
    let frame = st_cam.frame;
    let (cam_id, out_spec) = {
        let st = app.session.documents().get(idx)?;
        camera_view_needs_composed_preview(app, &st.doc, st_cam)?
    };

    let active_motion = app.ui.timeline.playing || is_camera_scrubbing(app);
    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    let (mut req_w, mut req_h) = composed_camera_cache_dims(out_spec, active_motion, div);
    if super::playback_cache::playback_cache_enabled(app)
        && !active_motion
        && !is_preview_interactive_drag(app)
        && app.live_stroke.is_none()
    {
        let (play_w, play_h) = composed_camera_cache_dims(out_spec, true, div);
        if [play_w, play_h] != [req_w, req_h]
            && let Some((doc_arc, content_rev)) = app
                .session
                .documents()
                .get(idx)
                .map(|st| (Arc::clone(&st.doc), st.content_revision()))
        {
            let encode_srgb = app.gpu.as_ref().is_some_and(|_| {
                super::display::canvas_display(app, &doc_arc, None).0.is_some_and(|d| d.encode_srgb)
            });
            let paused_cached = camera_frame_cached_at_size(app, &doc_arc, content_rev, frame, cam_id, [req_w, req_h], div, encode_srgb);
            if !paused_cached
                && camera_frame_cached_at_size(app, &doc_arc, content_rev, frame, cam_id, [play_w, play_h], div, encode_srgb)
            {
                req_w = play_w;
                req_h = play_h;
            }
        }
    }
    let (tex_id, src) = ensure_camera_preview_texture_with_source(
        app,
        &CameraPreviewRequest {
            ctx,
            idx,
            cam_id,
            frame,
            req_w,
            req_h,
            value_check: false,
            throttle_stroke: true,
        },
    )?;

    let ap_clip = aperture.intersect(rect);
    if ap_clip.is_positive() {
        let p = painter.with_clip_rect(ap_clip);
        p.rect_filled(ap_clip, CornerRadius::ZERO, Color32::from_gray(24));
        let uv = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
        p.image(tex_id, aperture, uv, Color32::WHITE);
    }
    Some(src)
}

/// Paints live preview (if MB/HUD active), studio matte + safe guides, and restores user workspace view.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_camera_view(
    app: &mut PhotocraftApp,
    painter: &egui::Painter,
    rect: Rect,
    ctx: &egui::Context,
    idx: usize,
    primary: bool,
    ppp: f32,
    aspect: f32,
    state: Option<CameraViewFrameState>,
    saved: View,
    view: View,
) -> View {
    let Some(st_cam) = state else {
        return view;
    };
    if primary {
        update_camera_view_workspace_nav(app, ctx, rect, ppp, aspect, &st_cam, &view);
    }
    let preview_source = paint_live_camera_frame_preview(app, painter, ctx, rect, idx, &st_cam);
    let pf_live = app.ui.timeline.post_fx_live_preview;
    let fx_live = app.ui.timeline.camera_fx_live_preview;
    let cam_meta = app.session.documents().get(idx).and_then(|st| {
        let cam = st.doc.cameras.as_ref().and_then(|r| r.camera(st_cam.camera_id)).or_else(|| active_camera_for_preview(&st.doc, st_cam.frame))?;
        let mut guides = cam.safe_guides;
        guides.matte_opacity = crate::panels::timeline_camera::effective_matte_opacity(ctx, cam);
        let post_fx_active = if let Some(p) = pf_live.as_ref().filter(|p| p.camera_id == cam.id.0) {
            cam.enabled && p.post_fx.is_active()
        } else {
            camera_has_composed_fx_live(cam, fx_live, st_cam.frame).0
        };
        Some((guides, cam.motion_blur, post_fx_active))
    });
    let preset_preview = app.ui.timeline.camera_preset_preview.is_some();
    paint_camera_aperture_matte_with_source(painter, rect, st_cam.aperture, cam_meta, preset_preview, preview_source, &Tokens::get(ctx));
    if primary && let Some(slot) = app.ui.views.get_mut(idx) {
        *slot = saved.clone();
    }
    saved
}

pub(crate) fn paint_axis_aligned_safe_guides(painter: &egui::Painter, ap: Rect, guides: photocraft_doc::CameraSafeGuides, t: &Tokens) {
    let guide_stroke = Stroke::new(1.0, t.accent_text.gamma_multiply(0.55));
    let sub_stroke = Stroke::new(1.0, Color32::from_white_alpha(110));
    if guides.action_safe {
        let r = Rect::from_center_size(ap.center(), ap.size() * 0.90);
        painter.rect_stroke(r, CornerRadius::ZERO, guide_stroke, egui::StrokeKind::Inside);
    }
    if guides.title_safe {
        let r = Rect::from_center_size(ap.center(), ap.size() * 0.80);
        painter.rect_stroke(r, CornerRadius::ZERO, sub_stroke, egui::StrokeKind::Inside);
    }
    if guides.rule_of_thirds {
        for frac in [1.0 / 3.0, 2.0 / 3.0] {
            let x = ap.left() + ap.width() * frac;
            let y = ap.top() + ap.height() * frac;
            painter.line_segment([pos2(x, ap.top()), pos2(x, ap.bottom())], sub_stroke);
            painter.line_segment([pos2(ap.left(), y), pos2(ap.right(), y)], sub_stroke);
        }
    }
    if guides.center_cross {
        let c = ap.center();
        painter.line_segment([c - vec2(8.0, 0.0), c + vec2(8.0, 0.0)], guide_stroke);
        painter.line_segment([c - vec2(0.0, 8.0), c + vec2(0.0, 8.0)], guide_stroke);
    }
}

/// Paints the dark studio matte surrounding the Camera View aperture and active safe guides.
#[allow(dead_code)]
pub(crate) fn paint_camera_aperture_matte(
    painter: &egui::Painter,
    canvas_rect: Rect,
    aperture: Rect,
    cam_meta: Option<(photocraft_doc::CameraSafeGuides, photocraft_doc::CameraMotionBlur, bool)>,
    preset_preview: bool,
    t: &Tokens,
) {
    paint_camera_aperture_matte_with_source(painter, canvas_rect, aperture, cam_meta, preset_preview, None, t);
}

fn paint_camera_aperture_matte_with_source(
    painter: &egui::Painter,
    canvas_rect: Rect,
    aperture: Rect,
    cam_meta: Option<(photocraft_doc::CameraSafeGuides, photocraft_doc::CameraMotionBlur, bool)>,
    preset_preview: bool,
    preview_source: Option<CameraPreviewSource>,
    t: &Tokens,
) {
    let ap = aperture.intersect(canvas_rect);
    let (guides, mb, post_fx_active) = cam_meta.unwrap_or_default();
    let matte_alpha = ((u16::from(guides.matte_opacity.min(100)) * 235) / 100) as u8;
    let matte = Color32::from_black_alpha(matte_alpha);
    if ap.top() > canvas_rect.top() {
        painter.rect_filled(Rect::from_min_max(canvas_rect.min, pos2(canvas_rect.right(), ap.top())), CornerRadius::ZERO, matte);
    }
    if ap.bottom() < canvas_rect.bottom() {
        painter.rect_filled(Rect::from_min_max(pos2(canvas_rect.left(), ap.bottom()), canvas_rect.max), CornerRadius::ZERO, matte);
    }
    if ap.left() > canvas_rect.left() {
        painter.rect_filled(Rect::from_min_max(pos2(canvas_rect.left(), ap.top()), pos2(ap.left(), ap.bottom())), CornerRadius::ZERO, matte);
    }
    if ap.right() < canvas_rect.right() {
        painter.rect_filled(Rect::from_min_max(pos2(ap.right(), ap.top()), pos2(canvas_rect.right(), ap.bottom())), CornerRadius::ZERO, matte);
    }
    let clipped = painter.with_clip_rect(canvas_rect);
    paint_axis_aligned_safe_guides(&clipped, aperture, guides, t);
    clipped.rect_stroke(aperture, CornerRadius::ZERO, Stroke::new(1.5, t.accent), egui::StrokeKind::Outside);

    let tag_origin = pos2(ap.left().max(canvas_rect.left()) + 6.0, ap.top().max(canvas_rect.top()) + 6.0);
    let tag_rect = Rect::from_min_size(tag_origin, vec2(74.0, 16.0));
    clipped.rect_filled(tag_rect, CornerRadius::from(3.0), t.accent_soft);
    clipped.text(tag_rect.center(), egui::Align2::CENTER_CENTER, "CAM VIEW", egui::FontId::monospace(9.5), t.accent_text);

    let mut next_x = tag_rect.right() + 4.0;
    if preset_preview {
        let prev_rect = Rect::from_min_size(pos2(next_x, tag_rect.top()), vec2(58.0, 16.0));
        clipped.rect_filled(prev_rect, CornerRadius::from(3.0), t.card);
        clipped.rect_stroke(prev_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.warning), egui::StrokeKind::Inside);
        clipped.text(prev_rect.center(), egui::Align2::CENTER_CENTER, "PREVIEW", egui::FontId::monospace(9.0), t.warning);
        next_x = prev_rect.right() + 4.0;
    }

    if mb.enabled {
        let mb_rect = Rect::from_min_size(pos2(next_x, tag_rect.top()), vec2(52.0, 16.0));
        clipped.rect_filled(mb_rect, CornerRadius::from(3.0), t.card);
        clipped.rect_stroke(mb_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.accent), egui::StrokeKind::Inside);
        clipped.text(
            mb_rect.center(),
            egui::Align2::CENTER_CENTER,
            format!("MB {}x", mb.samples),
            egui::FontId::monospace(9.0),
            t.accent_text,
        );
        next_x = mb_rect.right() + 4.0;
    }

    if post_fx_active {
        let fx_rect = Rect::from_min_size(pos2(next_x, tag_rect.top()), vec2(28.0, 16.0));
        clipped.rect_filled(fx_rect, CornerRadius::from(3.0), t.card);
        clipped.rect_stroke(fx_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.warning), egui::StrokeKind::Inside);
        clipped.text(fx_rect.center(), egui::Align2::CENTER_CENTER, "FX", egui::FontId::monospace(9.0), t.warning);
        next_x = fx_rect.right() + 4.0;
    }

    if let Some(src) = preview_source {
        let (label, width, stroke_color, text_color) = match src {
            CameraPreviewSource::GpuCached => ("GPU CACHE", 60.0, t.accent, t.accent_text),
            CameraPreviewSource::GpuLive => ("GPU", 30.0, t.accent, t.accent_text),
            CameraPreviewSource::Cpu => ("CPU", 30.0, t.warning, t.warning),
        };
        let src_rect = Rect::from_min_size(pos2(next_x, tag_rect.top()), vec2(width, 16.0));
        clipped.rect_filled(src_rect, CornerRadius::from(3.0), t.card);
        clipped.rect_stroke(src_rect, CornerRadius::from(3.0), Stroke::new(1.0, stroke_color), egui::StrokeKind::Inside);
        clipped.text(src_rect.center(), egui::Align2::CENTER_CENTER, label, egui::FontId::monospace(9.0), text_color);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PipGeometry {
    card_rect: Rect,
    header_rect: Rect,
    monitor_rect: Rect,
    resize_rect: Rect,
    clamped_offset: [f32; 2],
}

fn compute_pip_geometry(canvas_rect: Rect, out_size: photocraft_geom::Size, req_width: f32, offset: [f32; 2]) -> Option<PipGeometry> {
    if canvas_rect.width() < 180.0 || canvas_rect.height() < 140.0 {
        return None;
    }
    let ow = out_size.width.max(1) as f32;
    let oh = out_size.height.max(1) as f32;
    let aspect = (ow / oh).clamp(0.25, 4.0);
    let margin = PIP_MARGIN
        .min(((canvas_rect.width() - PIP_MIN_WIDTH) * 0.5).max(4.0))
        .min(((canvas_rect.height() - 100.0) * 0.5).max(4.0))
        .max(4.0);
    let max_card_w = (canvas_rect.width() - margin * 2.0).max(48.0);
    let max_card_h = (canvas_rect.height() - margin * 2.0).max(60.0);
    let max_mon_w = (max_card_w - PIP_PAD * 2.0).max(32.0);
    let max_mon_h = (max_card_h - PIP_HEADER_H - PIP_PAD * 2.0).max(32.0);

    let safe_req = if req_width.is_finite() { req_width.clamp(PIP_MIN_WIDTH, PIP_MAX_WIDTH) } else { 240.0 };
    let mut mon_w = (safe_req - PIP_PAD * 2.0).clamp(32.0, max_mon_w);
    let mut mon_h = mon_w / aspect;
    if mon_h > max_mon_h {
        mon_h = max_mon_h;
        mon_w = (mon_h * aspect).clamp(32.0, max_mon_w);
    }
    let card_w = mon_w + PIP_PAD * 2.0;
    let card_h = PIP_HEADER_H + mon_h + PIP_PAD * 2.0;

    let anchor_x = canvas_rect.right() - margin - card_w;
    let anchor_y = canvas_rect.bottom() - margin - card_h;
    let ox = if offset[0].is_finite() { offset[0] } else { 0.0 };
    let oy = if offset[1].is_finite() { offset[1] } else { 0.0 };
    let min_x = canvas_rect.left() + margin;
    let max_x = (canvas_rect.right() - margin - card_w).max(min_x);
    let min_y = canvas_rect.top() + margin;
    let max_y = (canvas_rect.bottom() - margin - card_h).max(min_y);
    let x = (anchor_x + ox).clamp(min_x, max_x);
    let y = (anchor_y + oy).clamp(min_y, max_y);

    let card_rect = Rect::from_min_size(pos2(x, y), vec2(card_w, card_h));
    let header_rect = Rect::from_min_size(card_rect.min, vec2(card_w, PIP_HEADER_H));
    let monitor_rect = Rect::from_min_size(pos2(card_rect.left() + PIP_PAD, card_rect.top() + PIP_HEADER_H + PIP_PAD), vec2(mon_w, mon_h));
    let resize_rect = Rect::from_min_size(card_rect.min, vec2(12.0, 12.0));
    Some(PipGeometry { card_rect, header_rect, monitor_rect, resize_rect, clamped_offset: [x - anchor_x, y - anchor_y] })
}

/// Returns whether the floating PiP Camera Monitor owns the current pointer or wheel interaction.
/// Preserves active strokes or drags that started outside the PiP and crossed over it.
pub(crate) fn pip_owns_pointer(app: &PhotocraftApp, ctx: &egui::Context, response: &egui::Response) -> bool {
    if !app.ui.timeline.camera_pip_monitor {
        return false;
    }
    if app.ui.timeline.camera_pip_drag.is_some() {
        return true;
    }
    let Some(pip_r) = app.ui.timeline.camera_pip_rect else {
        return false;
    };
    let down_or_pressed = ctx.input(|i| i.pointer.any_down() || i.pointer.any_pressed());
    if down_or_pressed {
        ctx.input(|i| i.pointer.press_origin())
            .or_else(|| response.interact_pointer_pos())
            .is_some_and(|p| pip_r.contains(p))
    } else {
        response
            .hover_pos()
            .or_else(|| ctx.input(|i| i.pointer.hover_pos()))
            .is_some_and(|p| pip_r.contains(p))
    }
}

/// Cancels any active PiP move/resize drag and restores its pre-drag offset or width.
pub(crate) fn cancel_pip_drag(tl_ui: &mut crate::panels::timeline_ui::TimelineUi) {
    if let Some(drag) = tl_ui.camera_pip_drag.take() {
        match drag {
            CameraPipDrag::Move { start_offset, .. } => tl_ui.camera_pip_offset = start_offset,
            CameraPipDrag::Resize { start_width, .. } => tl_ui.camera_pip_width = start_width,
        }
    }
}

fn update_active_pip_drag(app: &mut PhotocraftApp, ctx: &egui::Context, aspect: f32) {
    let Some(drag) = app.ui.timeline.camera_pip_drag else {
        return;
    };
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        cancel_pip_drag(&mut app.ui.timeline);
        return;
    }
    if ctx.input(|i| !i.pointer.primary_down()) {
        app.ui.timeline.camera_pip_drag = None;
        return;
    }
    let Some(cur) = ctx.input(|i| i.pointer.latest_pos()) else {
        return;
    };
    match drag {
        CameraPipDrag::Move { start_pointer, start_offset } => {
            let d = cur - start_pointer;
            app.ui.timeline.camera_pip_offset = [start_offset[0] + d.x, start_offset[1] + d.y];
            ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
        }
        CameraPipDrag::Resize { start_pointer, start_width } => {
            let dx = start_pointer.x - cur.x;
            let dy = (start_pointer.y - cur.y) * aspect;
            let delta = if dx.abs() >= dy.abs() { dx } else { dy };
            app.ui.timeline.camera_pip_width = (start_width + delta).clamp(PIP_MIN_WIDTH, PIP_MAX_WIDTH);
            ctx.set_cursor_icon(egui::CursorIcon::ResizeNwSe);
        }
    }
}

struct PipRenderInput<'a> {
    doc: &'a Document,
    cam: &'a CameraTrack,
    idx: usize,
    frame: usize,
    monitor_rect: Rect,
    pose: CameraPose,
}

fn paint_pip_monitor_image(app: &mut PhotocraftApp, ui: &egui::Ui, painter: &egui::Painter, inp: &PipRenderInput<'_>) {
    painter.rect_filled(inp.monitor_rect, CornerRadius::ZERO, Color32::from_gray(22));

    let preset_needs_composed = app
        .ui
        .timeline
        .camera_preset_preview
        .as_ref()
        .is_some_and(|p| p.enable_multiplane || p.depth_pose.is_some());
    let pf_live_active = app
        .ui
        .timeline
        .post_fx_live_preview
        .as_ref()
        .is_some_and(|p| p.camera_id == inp.cam.id.0 && inp.cam.enabled && p.post_fx.is_active());
    let pt_live_active = app
        .ui
        .timeline
        .particles_live_preview
        .as_ref()
        .is_some_and(|p| p.camera_id == inp.cam.id.0 && inp.cam.enabled && p.particles.is_active());
    let (fx_post_active, fx_pt_active) = camera_has_composed_fx_live(inp.cam, app.ui.timeline.camera_fx_live_preview, inp.frame);
    if preset_needs_composed
        || pf_live_active
        || pt_live_active
        || fx_post_active
        || fx_pt_active
        || camera_needs_composed_preview(inp.doc, inp.cam)
    {
        let out_spec = inp.cam.output_size(inp.doc.size);
        let ppp = ui.ctx().pixels_per_point().max(1.0);
        let active_motion = app.ui.timeline.playing || is_camera_scrubbing(app);
        let div = photocraft_engine::linked_seq_cache::preview_divisor();
        let (req_w, req_h) = preview_target_dims_with_quality(out_spec, inp.monitor_rect, ppp, active_motion, div);
        if let Some(tex_id) = ensure_camera_preview_texture(
            app,
            &CameraPreviewRequest {
                ctx: ui.ctx(),
                idx: inp.idx,
                cam_id: inp.cam.id,
                frame: inp.frame,
                req_w,
                req_h,
                value_check: false,
                throttle_stroke: true,
            },
        ) {
            let uv = Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0));
            painter.with_clip_rect(inp.monitor_rect).image(tex_id, inp.monitor_rect, uv, Color32::WHITE);
            return;
        }
    }

    let (ap_doc_w, ap_doc_h) = aperture_base_doc_size(inp.doc, inp.cam);
    let pip_zoom = ((inp.monitor_rect.width() / ap_doc_w as f32).min(inp.monitor_rect.height() / ap_doc_h as f32) * inp.pose.zoom).clamp(0.005, 256.0);
    let center = [inp.doc.size.width as f32 * 0.5 + inp.pose.x, inp.doc.size.height as f32 * 0.5 + inp.pose.y];

    let gpu_base = if app.gpu.is_some() {
        app.navigator_gpu
            .get(&inp.doc.id)
            .copied()
            .filter(|p| p.doc_size == [inp.doc.size.width, inp.doc.size.height])
    } else {
        None
    };
    if let Some(base_params) = gpu_base {
        let pip_params = crate::gpu_canvas::ViewParams {
            zoom: pip_zoom,
            center,
            rotation: (-inp.pose.rotation).to_radians(),
            shadow: false,
            pixel_grid: false,
            offset: [0.0, 0.0],
            view_key: egui::Id::unique(("pc-cam-pip", ui.ctx().viewport_id(), inp.idx)).value(),
            ..base_params
        };
        crate::gpu_canvas::GpuCanvas::paint(&painter.with_clip_rect(inp.monitor_rect), inp.monitor_rect, pip_params);
    } else if let Some(tex) = crate::canvas::navigator_texture(app, ui.ctx(), inp.idx) {
        let pip_xf = ViewXform {
            rect: inp.monitor_rect,
            zoom: pip_zoom,
            center,
            flip: false,
            rotation: -inp.pose.rotation,
            aspect: 1.0,
        };
        super::paint_mapped_image_at(
            &painter.with_clip_rect(inp.monitor_rect),
            &pip_xf,
            tex,
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
            [0.0, 0.0],
            [inp.doc.size.width as f32, inp.doc.size.height as f32],
            Color32::WHITE,
        );
    }
}

#[derive(Default)]
struct PipHeaderCollect {
    close: bool,
    enter_view: bool,
    open_monitor: bool,
}

fn paint_pip_header_and_handles(
    app: &mut PhotocraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    geom: PipGeometry,
    cam_name: &str,
    t: &Tokens,
    out: &mut PipHeaderCollect,
) {
    let hr = geom.header_rect;
    painter.rect_filled(hr, CornerRadius { nw: 4, ne: 4, sw: 0, se: 0 }, t.field);
    painter.line_segment([pos2(hr.left(), hr.bottom()), pos2(hr.right(), hr.bottom())], Stroke::new(1.0, t.card_border));

    // Top-left 12x12 NW-SE resize grip.
    let rr = geom.resize_rect;
    let resize_resp = ui.interact(rr, ui.make_persistent_id("cam-pip-resize"), egui::Sense::click_and_drag());
    let grip_col = if resize_resp.hovered() || matches!(app.ui.timeline.camera_pip_drag, Some(CameraPipDrag::Resize { .. })) {
        t.accent_text
    } else {
        t.text_dim
    };
    painter.line_segment([pos2(rr.left() + 3.0, rr.top() + 9.0), pos2(rr.left() + 9.0, rr.top() + 3.0)], Stroke::new(1.2, grip_col));
    painter.line_segment([pos2(rr.left() + 3.0, rr.top() + 5.5), pos2(rr.left() + 5.5, rr.top() + 3.0)], Stroke::new(1.2, grip_col));
    if resize_resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeNwSe);
    }
    if resize_resp.drag_started_by(egui::PointerButton::Primary)
        && let Some(start_pointer) = ui.ctx().input(|i| i.pointer.press_origin()).or_else(|| resize_resp.interact_pointer_pos())
    {
        app.ui.timeline.camera_pip_drag = Some(CameraPipDrag::Resize {
            start_pointer,
            start_width: app.ui.timeline.camera_pip_width,
        });
    }

    // Header right buttons: `View`, `Open Camera Monitor`, and `x`.
    let close_rect = Rect::from_min_size(pos2(hr.right() - 18.0, hr.center().y - 7.5), vec2(15.0, 15.0));
    let monitor_rect = Rect::from_min_size(pos2(close_rect.left() - 18.0, hr.center().y - 7.5), vec2(15.0, 15.0));
    let view_rect = Rect::from_min_size(pos2(monitor_rect.left() - 36.0, hr.center().y - 7.5), vec2(33.0, 15.0));

    let view_resp = ui.interact(view_rect, ui.make_persistent_id("cam-pip-view"), egui::Sense::click());
    painter.rect_filled(view_rect, CornerRadius::from(2.5), if view_resp.hovered() { t.accent } else { t.accent_soft });
    painter.rect_stroke(view_rect, CornerRadius::from(2.5), Stroke::new(1.0, t.accent), egui::StrokeKind::Inside);
    painter.text(
        view_rect.center(),
        egui::Align2::CENTER_CENTER,
        tl!("View"),
        egui::FontId::monospace(8.5),
        if view_resp.hovered() { t.primary_text } else { t.accent_text },
    );
    view_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Look Through Camera from PiP")));
    if view_resp.on_hover_text(tl!("Switch to Look Through Camera view")).clicked() {
        out.enter_view = true;
    }

    let mon_resp = ui.interact(monitor_rect, ui.make_persistent_id("cam-pip-open-monitor"), egui::Sense::click());
    let mon_tint = if mon_resp.hovered() { t.accent_text } else { t.text_dim };
    crate::icons::paint(ui, monitor_rect, "maximize-2", 10.0, mon_tint);
    mon_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Open Camera Monitor")));
    if mon_resp.on_hover_text(tl!("Open Camera Monitor")).clicked() {
        out.open_monitor = true;
    }

    let close_resp = ui.interact(close_rect, ui.make_persistent_id("cam-pip-close"), egui::Sense::click());
    let close_tint = if close_resp.hovered() { t.danger } else { t.text_dim };
    crate::icons::paint(ui, close_rect, "x", 10.0, close_tint);
    close_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Close PiP Camera Monitor")));
    if close_resp.on_hover_text(tl!("Close PiP Camera Monitor")).clicked() {
        out.close = true;
    }

    // Draggable header title strip.
    let drag_rect = Rect::from_min_max(pos2(rr.right() + 2.0, hr.top()), pos2((view_rect.left() - 3.0).max(rr.right() + 12.0), hr.bottom()));
    let title = format!("CAM MONITOR - {cam_name}");
    painter
        .with_clip_rect(drag_rect)
        .text(pos2(drag_rect.left() + 2.0, drag_rect.center().y), egui::Align2::LEFT_CENTER, title, egui::FontId::monospace(9.0), t.text);
    let drag_resp = ui.interact(drag_rect, ui.make_persistent_id("cam-pip-drag"), egui::Sense::click_and_drag());
    if drag_resp.hovered() && app.ui.timeline.camera_pip_drag.is_none() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }
    if drag_resp.drag_started_by(egui::PointerButton::Primary)
        && let Some(start_pointer) = ui.ctx().input(|i| i.pointer.press_origin()).or_else(|| drag_resp.interact_pointer_pos())
    {
        app.ui.timeline.camera_pip_drag = Some(CameraPipDrag::Move {
            start_pointer,
            start_offset: geom.clamped_offset,
        });
    }
}

fn apply_pip_header_actions(app: &mut PhotocraftApp, collect: PipHeaderCollect, existing_cam: Option<(u64, bool)>) {
    if collect.close {
        app.ui.timeline.camera_pip_monitor = false;
        app.ui.timeline.camera_pip_drag = None;
        app.ui.timeline.camera_pip_rect = None;
        return;
    }
    if collect.open_monitor {
        if let Err(err) = app.run("window.panel.cameraMonitor", serde_json::json!({ "show": true })) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
        return;
    }
    if !collect.enter_view {
        return;
    }
    let has_enabled_cam = existing_cam.is_some_and(|(_, enabled)| enabled);
    let can_enter = if has_enabled_cam {
        true
    } else {
        let payload = match existing_cam {
            Some((cid, _)) => serde_json::json!({ "cameraId": cid, "enabled": true }),
            None => serde_json::json!({ "enabled": true }),
        };
        match app.run("animation.camera.enable", payload) {
            Ok(_) => true,
            Err(err) => {
                app.ui.status = err;
                app.ui.status_error = true;
                false
            }
        }
    };
    if can_enter {
        app.ui.timeline.camera_view_active = true;
        app.ui.timeline.camera_edit_on_canvas = false;
        app.ui.timeline.camera_drag = None;
        app.ui.timeline.camera_free_preview = None;
        app.ui.timeline.camera_depth_free_preview = None;
        app.ui.timeline.multiplane_live_preview = None;
        app.ui.timeline.post_fx_live_preview = None;
        app.ui.timeline.particles_live_preview = None;
        app.ui.timeline.camera_fx_live_preview = None;
        app.ui.timeline.camera_drag_to_frame = false;
        app.ui.timeline.camera_frame_box_drag = None;
        app.ui.timeline.camera_pip_drag = None;
        app.ui.timeline.camera_pip_rect = None;
        app.ui.timeline.camera_view_nav = CameraViewWorkspaceNav::default();
        app.ui.timeline.layer_motion_ui.edit_on_canvas = false;
        app.ui.timeline.layer_motion_gizmo_drag = None;
        app.ui.timeline.layer_motion_banner_rect = None;
        app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas = false;
        app.ui.timeline.puppet_pin_drag = None;
        app.ui.timeline.puppet_banner_rect = None;
    }
}

/// Paints the floating zero-copy GPU (with CPU fallback) PiP Camera Monitor over a canvas corner.
pub(crate) fn paint_camera_pip_monitor(
    app: &mut PhotocraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    doc: &Document,
    idx: usize,
    canvas_rect: Rect,
    t: &Tokens,
) {
    app.ui.timeline.camera_pip_rect = None;
    let lens_preview = app.ui.timeline.camera_preset_preview.as_ref().is_some_and(|p| p.lens_preview);
    if !app.ui.timeline.camera_pip_monitor || app.ui.timeline.camera_view_active || lens_preview {
        app.ui.timeline.camera_pip_drag = None;
        return;
    }
    let Some(tl) = doc.timeline.as_ref() else {
        app.ui.timeline.camera_pip_drag = None;
        return;
    };
    let preset_preview = app.ui.timeline.camera_preset_preview.is_some();
    let default_cam = CameraTrack::default();
    let preview_cam = active_camera_for_preview(doc, tl.current);
    let existing_cam = preview_cam.map(|c| (c.id.0, c.enabled));
    let cam = if let Some(c) = preview_cam {
        c
    } else if preset_preview {
        &default_cam
    } else {
        app.ui.timeline.camera_pip_drag = None;
        return;
    };

    let out_size = cam.output_size(doc.size);
    let aspect = (out_size.width.max(1) as f32 / out_size.height.max(1) as f32).clamp(0.25, 4.0);
    update_active_pip_drag(app, ui.ctx(), aspect);

    let Some(geom) = compute_pip_geometry(canvas_rect, out_size, app.ui.timeline.camera_pip_width, app.ui.timeline.camera_pip_offset) else {
        app.ui.timeline.camera_pip_drag = None;
        return;
    };
    app.ui.timeline.camera_pip_offset = geom.clamped_offset;
    app.ui.timeline.camera_pip_rect = Some(geom.card_rect);

    let pose = effective_preview_pose(app, cam, tl.current, tl.fps);
    let border_col = if preset_preview { t.warning } else { t.accent };
    painter.rect_filled(geom.card_rect, CornerRadius::from(4.0), t.card);
    let render_inp = PipRenderInput { doc, cam, idx, frame: tl.current, monitor_rect: geom.monitor_rect, pose };
    paint_pip_monitor_image(app, ui, painter, &render_inp);

    let mon_clipped = painter.with_clip_rect(geom.monitor_rect);
    paint_axis_aligned_safe_guides(&mon_clipped, geom.monitor_rect, cam.safe_guides, t);
    mon_clipped.rect_stroke(geom.monitor_rect, CornerRadius::ZERO, Stroke::new(1.0, t.card_border), egui::StrokeKind::Inside);

    let (badge_txt, badge_col, badge_w) = if preset_preview {
        ("PREVIEW", t.warning, 52.0)
    } else if !cam.enabled {
        ("OFF", t.text_dim, 34.0)
    } else {
        ("LIVE", t.accent_text, 36.0)
    };
    let badge_r = Rect::from_min_size(geom.monitor_rect.min + vec2(4.0, 4.0), vec2(badge_w, 14.0));
    mon_clipped.rect_filled(badge_r, CornerRadius::from(2.5), t.card.gamma_multiply(0.86));
    mon_clipped.rect_stroke(badge_r, CornerRadius::from(2.5), Stroke::new(1.0, badge_col), egui::StrokeKind::Inside);
    mon_clipped.text(badge_r.center(), egui::Align2::CENTER_CENTER, badge_txt, egui::FontId::monospace(8.5), badge_col);

    let mut collect = PipHeaderCollect::default();
    paint_pip_header_and_handles(app, ui, painter, geom, &cam.name, t, &mut collect);
    painter.rect_stroke(geom.card_rect, CornerRadius::from(4.0), Stroke::new(1.2, border_col), egui::StrokeKind::Inside);
    apply_pip_header_actions(app, collect, existing_cam);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pip_monitor_geometry_clamps_inside_canvas_and_respects_aspect() {
        let canvas = Rect::from_min_max(pos2(100.0, 50.0), pos2(1100.0, 750.0));

        // 16:9 landscape aspect with extreme offsets in all four directions.
        let wide = photocraft_geom::Size::new(1920, 1080);
        for off in [[0.0, 0.0], [-9999.0, -9999.0], [9999.0, 9999.0], [-400.0, 5000.0], [f32::NAN, f32::INFINITY]] {
            let g = compute_pip_geometry(canvas, wide, 280.0, off).expect("valid 16:9 PiP geometry");
            assert!(canvas.contains_rect(g.card_rect), "16:9 card escaped canvas for offset {off:?}: {:?}", g.card_rect);
            let ratio = g.monitor_rect.width() / g.monitor_rect.height();
            assert!((ratio - (16.0 / 9.0)).abs() < 0.02, "expected 16:9 ratio, got {ratio}");
        }

        // 9:16 portrait aspect respects vertical clamping and aspect ratio.
        let tall = photocraft_geom::Size::new(1080, 1920);
        for off in [[0.0, 0.0], [-5000.0, -5000.0], [5000.0, 5000.0]] {
            let g = compute_pip_geometry(canvas, tall, 320.0, off).expect("valid 9:16 PiP geometry");
            assert!(canvas.contains_rect(g.card_rect), "9:16 card escaped canvas for offset {off:?}: {:?}", g.card_rect);
            let ratio = g.monitor_rect.width() / g.monitor_rect.height();
            assert!((ratio - (9.0 / 16.0)).abs() < 0.02, "expected 9:16 ratio, got {ratio}");
        }

        // Too-small canvas returns None cleanly.
        let tiny = Rect::from_min_size(pos2(0.0, 0.0), vec2(150.0, 120.0));
        assert!(compute_pip_geometry(tiny, wide, 240.0, [0.0, 0.0]).is_none());
    }

    #[test]
    fn cancel_pip_drag_restores_start_offset_and_width() {
        // Cancelling a Move drag restores start_offset and clears camera_pip_drag.
        let mut tl = crate::panels::timeline_ui::TimelineUi {
            camera_pip_offset: [-140.0, -65.0],
            camera_pip_drag: Some(CameraPipDrag::Move {
                start_pointer: pos2(600.0, 400.0),
                start_offset: [-24.0, -12.0],
            }),
            ..Default::default()
        };
        cancel_pip_drag(&mut tl);
        assert!(tl.camera_pip_drag.is_none());
        assert_eq!(tl.camera_pip_offset, [-24.0, -12.0]);

        // Cancelling a Resize drag restores start_width and clears camera_pip_drag.
        tl.camera_pip_width = 420.0;
        tl.camera_pip_drag = Some(CameraPipDrag::Resize {
            start_pointer: pos2(300.0, 300.0),
            start_width: 240.0,
        });
        cancel_pip_drag(&mut tl);
        assert!(tl.camera_pip_drag.is_none());
        assert!((tl.camera_pip_width - 240.0).abs() < 1e-4);

        // No active drag leaves offset and width unchanged.
        cancel_pip_drag(&mut tl);
        assert_eq!(tl.camera_pip_offset, [-24.0, -12.0]);
        assert!((tl.camera_pip_width - 240.0).abs() < 1e-4);
    }

    #[test]
    fn preview_cache_pool_keeps_distinct_cameras_and_sizes() {
        let ctx = egui::Context::default();
        let buf = photocraft_compose::Buffer::filled(photocraft_geom::Rect::from_xywh(0, 0, 16, 16), [0.2, 0.4, 0.6, 1.0]);
        let mut pool = CameraPreviewCachePool::default();

        // 4 distinct (camera_id, bucket_size) slots coexist without evicting each other.
        let k1 = PreviewCacheKey::from_req(1, 240, 135); // PiP (256x192)
        let k2 = PreviewCacheKey::from_req(1, 640, 360); // Monitor (640x384)
        let k3 = PreviewCacheKey::from_req(1, 1200, 675); // Look Through Camera (1216x704)
        let k4 = PreviewCacheKey::from_req(2, 640, 360); // Second camera at same size

        pool.upsert_rendered(k1, &ctx, 101, 1.0, &buf);
        pool.upsert_rendered(k2, &ctx, 102, 2.0, &buf);
        pool.upsert_rendered(k3, &ctx, 103, 3.0, &buf);
        pool.upsert_rendered(k4, &ctx, 104, 4.0, &buf);

        assert_eq!(pool.len(), 4);
        assert_eq!(pool.get(k1).map(|c| c.scene_fingerprint), Some(101));
        assert_eq!(pool.get(k2).map(|c| c.scene_fingerprint), Some(102));
        assert_eq!(pool.get(k3).map(|c| c.scene_fingerprint), Some(103));
        assert_eq!(pool.get(k4).map(|c| c.scene_fingerprint), Some(104));

        // Touch k1 so k2 becomes the least-recently-used slot.
        assert!(pool.get_mut_touch(k1).is_some());

        // Inserting a 5th distinct slot evicts LRU (k2) while keeping k1, k3, k4, k5.
        let k5 = PreviewCacheKey::from_req(3, 320, 180);
        pool.upsert_rendered(k5, &ctx, 105, 5.0, &buf);

        assert_eq!(pool.len(), 4);
        assert!(pool.get(k2).is_none(), "LRU slot k2 should have been evicted");
        assert_eq!(pool.get(k1).map(|c| c.scene_fingerprint), Some(101));
        assert_eq!(pool.get(k3).map(|c| c.scene_fingerprint), Some(103));
        assert_eq!(pool.get(k4).map(|c| c.scene_fingerprint), Some(104));
        assert_eq!(pool.get(k5).map(|c| c.scene_fingerprint), Some(105));
    }

    #[test]
    fn post_fx_live_preview_overrides_camera_triggers_interactive_drag_and_clears_on_escape() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 64, "height": 64, "background": "transparent" })).unwrap();
        app.run("timeline.create", serde_json::json!({ "duration": 6, "fps": 24.0 })).unwrap();
        app.run("animation.camera.enable", serde_json::json!({ "enabled": true })).unwrap();

        let cam = {
            let doc = &app.session.active().expect("active doc").doc;
            active_camera_for_edit(doc).expect("active camera").clone()
        };
        assert_eq!(cam.post_fx, photocraft_doc::CameraPostFx::default());
        assert!(!is_preview_interactive_drag(&app));

        let preview_pf = photocraft_doc::CameraPostFx {
            enabled: true,
            bloom: photocraft_doc::CameraBloom {
                enabled: true,
                intensity: 1.45,
                radius_px: 32.0,
                ..photocraft_doc::CameraBloom::default()
            },
            ..photocraft_doc::CameraPostFx::default()
        };
        app.ui.timeline.post_fx_live_preview = Some(CameraPostFxLivePreview {
            camera_id: cam.id.0,
            post_fx: preview_pf,
        });

        let (temp_cam, _, _) = build_preview_override_camera(&app, &cam, 0, 24.0);
        let temp_cam = temp_cam.expect("post_fx_live_preview must build override CameraTrack");
        assert_eq!(temp_cam.post_fx, preview_pf);
        assert!(is_preview_interactive_drag(&app));

        let ctx = egui::Context::default();
        ctx.begin_pass(egui::RawInput {
            events: vec![egui::Event::Key {
                key: egui::Key::Escape,
                physical_key: Some(egui::Key::Escape),
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        });
        let handled = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        let _ = ctx.end_pass();

        assert!(handled, "Escape must cancel active post_fx_live_preview");
        assert!(app.ui.timeline.post_fx_live_preview.is_none());
        assert!(!is_preview_interactive_drag(&app));

        let committed_pf = active_camera_for_edit(&app.session.active().expect("active doc").doc)
            .expect("active camera")
            .post_fx;
        assert_eq!(committed_pf, photocraft_doc::CameraPostFx::default());
    }

    #[test]
    fn particles_live_preview_overrides_camera_triggers_interactive_drag_and_clears_on_escape() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 64, "height": 64, "background": "transparent" })).unwrap();
        app.run("timeline.create", serde_json::json!({ "duration": 6, "fps": 24.0 })).unwrap();
        app.run("animation.camera.enable", serde_json::json!({ "enabled": true })).unwrap();

        let cam = {
            let doc = &app.session.active().expect("active doc").doc;
            active_camera_for_edit(doc).expect("active camera").clone()
        };
        assert_eq!(cam.particles, photocraft_doc::CameraParticles::default());
        assert!(!is_preview_interactive_drag(&app));

        let preview_pt = photocraft_doc::CameraParticles {
            enabled: true,
            kind: photocraft_doc::ParticleKind::Sakura,
            count: 320,
            size_px: 10.0,
            opacity: 0.9,
            ..photocraft_doc::CameraParticles::default()
        };
        app.ui.timeline.particles_live_preview = Some(CameraParticlesLivePreview {
            camera_id: cam.id.0,
            layer_index: 0,
            particles: preview_pt,
        });

        let (temp_cam, _, _) = build_preview_override_camera(&app, &cam, 0, 24.0);
        let temp_cam = temp_cam.expect("particles_live_preview must build override CameraTrack");
        assert_eq!(temp_cam.particles, preview_pt);
        assert!(is_preview_interactive_drag(&app));

        let ctx = egui::Context::default();
        ctx.begin_pass(egui::RawInput {
            events: vec![egui::Event::Key {
                key: egui::Key::Escape,
                physical_key: Some(egui::Key::Escape),
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        });
        let handled = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        let _ = ctx.end_pass();

        assert!(handled, "Escape must cancel active particles_live_preview");
        assert!(app.ui.timeline.particles_live_preview.is_none());
        assert!(!is_preview_interactive_drag(&app));

        let committed_pt = active_camera_for_edit(&app.session.active().expect("active doc").doc)
            .expect("active camera")
            .particles;
        assert_eq!(committed_pt, photocraft_doc::CameraParticles::default());
    }

    #[test]
    fn camera_frame_cache_hits_across_revisions_and_bypasses_motion_blur_during_drag() {
        static TEST_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let _guard = TEST_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(PoisonError::into_inner);
        purge_camera_frame_cache();

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 64, "height": 64, "background": "transparent" })).unwrap();
        app.run("timeline.create", serde_json::json!({ "duration": 12, "fps": 24.0 })).unwrap();
        app.run("animation.camera.enable", serde_json::json!({ "enabled": true })).unwrap();

        let cam_id = {
            let st = app.session.active_mut().expect("active doc");
            let doc = std::sync::Arc::make_mut(&mut st.doc);
            let cam = doc
                .cameras
                .as_mut()
                .and_then(|r| r.active_camera_mut())
                .or_else(|| doc.timeline.as_mut().and_then(|tl| tl.camera.as_mut()))
                .expect("active camera");
            cam.motion_blur.enabled = true;
            cam.motion_blur.samples = 4;
            cam.set_key(photocraft_doc::CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..Default::default() });
            cam.set_key(photocraft_doc::CameraKey { frame: 8, x: 12.0, y: 0.0, zoom: 1.2, rotation: 0.0, ..Default::default() });
            cam.id
        };

        let fp_for_frame0 = |app: &PhotocraftApp| {
            let st = app.session.active().expect("active doc");
            let cam = active_camera_for_preview(&st.doc, 0).expect("camera");
            let pose = cam.eval_final_at(0, 24.0);
            let depth_pose = cam.multiplane.eval_depth_at(0);
            live_preview_scene_fingerprint(&SceneFingerprintInput {
                doc: &st.doc,
                content_stamp: st.doc.content_stamp(0),
                frame: 0,
                cam,
                pose,
                depth_pose,
                preview_divisor: 1,
                linked_state_hash: 0,
                extra_override_hash: 0,
                persistent_scope: false,
            })
        };

        let rev_before = app.session.active().expect("doc").revision;
        let fp_before = fp_for_frame0(&app);

        let ctx = egui::Context::default();
        // Render frame 0 -> populates CameraFrameCache (0 hits, 1 miss).
        assert!(ensure_camera_preview_texture(
            &mut app,
            &CameraPreviewRequest {
                ctx: &ctx,
                idx: 0,
                cam_id,
                frame: 0,
                req_w: 64,
                req_h: 64,
                value_check: false,
                throttle_stroke: false,
            },
        )
        .is_some());
        assert_eq!(camera_frame_cache_stats(), (0, 1));

        // Scrub playhead to frame 4 (bumps revision) and render frame 4 -> overwrites single pool slot (0 hits, 2 misses).
        app.run("timeline.goto", serde_json::json!({ "frame": 4 })).unwrap();
        let rev_after_scrub = app.session.active().expect("doc").revision;
        assert_ne!(rev_before, rev_after_scrub, "timeline.goto must bump document revision");
        assert_eq!(
            fp_before,
            fp_for_frame0(&app),
            "live_preview_scene_fingerprint must stay identical across playhead revision bumps for the same frame/content"
        );
        assert!(ensure_camera_preview_texture(
            &mut app,
            &CameraPreviewRequest {
                ctx: &ctx,
                idx: 0,
                cam_id,
                frame: 4,
                req_w: 64,
                req_h: 64,
                value_check: false,
                throttle_stroke: false,
            },
        )
        .is_some());
        assert_eq!(camera_frame_cache_stats(), (0, 2));

        // Scrub back to frame 0 (another revision bump): CameraPreviewCachePool misses, CameraFrameCache hits!
        app.run("timeline.goto", serde_json::json!({ "frame": 0 })).unwrap();
        assert!(ensure_camera_preview_texture(
            &mut app,
            &CameraPreviewRequest {
                ctx: &ctx,
                idx: 0,
                cam_id,
                frame: 0,
                req_w: 64,
                req_h: 64,
                value_check: false,
                throttle_stroke: false,
            },
        )
        .is_some());
        assert_eq!(
            camera_frame_cache_stats(),
            (1, 2),
            "scrubbing back to frame 0 across revision bumps must hit CameraFrameCache without re-rendering"
        );

        // Interactive drag disables motion_blur in preview override and restores it once drag ends.
        let cam = active_camera_for_preview(&app.session.active().expect("doc").doc, 0)
            .expect("camera")
            .clone();
        assert!(cam.motion_blur.enabled);

        app.ui.timeline.post_fx_live_preview = Some(CameraPostFxLivePreview {
            camera_id: cam.id.0,
            post_fx: cam.post_fx,
        });
        assert!(is_preview_interactive_drag(&app));
        let (drag_override, _, _) = build_preview_override_camera_with_drag(&app, &cam, 0, 24.0, true);
        assert!(
            !drag_override.as_ref().unwrap_or(&cam).motion_blur.enabled,
            "interactive_drag must disable motion_blur in preview override"
        );

        app.ui.timeline.post_fx_live_preview = None;
        assert!(!is_preview_interactive_drag(&app));
        let (idle_override, _, _) = build_preview_override_camera_with_drag(&app, &cam, 0, 24.0, false);
        assert!(
            idle_override.as_ref().unwrap_or(&cam).motion_blur.enabled,
            "ending interactive_drag must restore motion_blur"
        );

        purge_camera_frame_cache();
    }

    #[test]
    fn camera_frame_cache_single_pass_color32_and_premul_grayscale_preserve_alpha() {
        let samples: [[f32; 4]; 8] = [
            [1.0, 0.0, 0.0, 1.0],   // opaque red
            [0.0, 1.0, 0.0, 1.0],   // opaque green
            [0.0, 0.0, 1.0, 1.0],   // opaque blue
            [1.0, 1.0, 1.0, 1.0],   // opaque white
            [0.9, 0.2, 0.1, 0.5],   // semi-transparent warm
            [0.1, 0.8, 0.4, 0.25],  // semi-transparent cool
            [0.6, 0.5, 0.9, 0.75],  // semi-transparent violet
            [0.8, 0.4, 0.2, 0.0],   // fully transparent
        ];
        let mut buf = photocraft_compose::Buffer::transparent(photocraft_geom::Rect::from_xywh(0, 0, 4, 2));
        buf.px.copy_from_slice(&samples);

        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let pixels = buffer_to_color32(&buf);
        assert_eq!(pixels.len(), samples.len());
        for (idx, (&actual, &src)) in pixels.iter().zip(&samples).enumerate() {
            let expected = Color32::from_rgba_unmultiplied(q(src[0]), q(src[1]), q(src[2]), q(src[3]));
            assert_eq!(actual, expected, "buffer_to_color32 mismatch at pixel {idx}: src={src:?}");
        }

        // CameraFrameCache accounts bytes accurately and returns cheap Arc clones on hit.
        let mut cache = CameraFrameCache::new();
        cache.insert((photocraft_doc::DocId(1), 77, 4, 2), Arc::clone(&pixels));
        assert_eq!(cache.total_bytes, samples.len() * std::mem::size_of::<Color32>());
        let hit = cache.get((photocraft_doc::DocId(1), 77, 4, 2)).expect("expected cache hit");
        assert!(Arc::ptr_eq(&pixels, &hit), "CameraFrameCache::get must share Arc allocation on hit");

        // Premultiplied grayscale preserves alpha exactly, stays neutral (r == g == b <= a), and has zero color cast.
        let gray = color32_to_grayscale_image(&pixels, 4, 2);
        assert_eq!(gray.size, [4, 2]);
        for (idx, (&gpx, &orig)) in gray.pixels.iter().zip(pixels.iter()).enumerate() {
            let [r, g, b, a] = gpx.to_array();
            let [or, og, ob, oa] = orig.to_array();
            assert_eq!(a, oa, "grayscale must preserve exact alpha at pixel {idx}");
            assert!(r == g && g == b, "grayscale must have zero color cast at pixel {idx}: {gpx:?}");
            assert!(r <= a, "premultiplied grayscale luma ({r}) must not exceed alpha ({a}) at pixel {idx}");
            let expected_luma = (0.2126 * f32::from(or) + 0.7152 * f32::from(og) + 0.0722 * f32::from(ob))
                .round()
                .clamp(0.0, f32::from(oa)) as u8;
            assert_eq!(r, expected_luma, "unexpected premultiplied luma at pixel {idx}");
        }
        assert_eq!(gray.pixels[3], Color32::WHITE);
        assert_eq!(gray.pixels[7], Color32::TRANSPARENT);
    }

    #[test]
    fn camera_fx_live_preview_enables_composed_preview_from_zero() {
        use photocraft_doc::{CameraFxChannelId, ParticleLayerSlot};

        let mut cam = CameraTrack { id: photocraft_doc::CameraId(7), enabled: true, ..Default::default() };
        cam.post_fx.enabled = true;
        cam.post_fx.bloom.enabled = true;
        cam.post_fx.bloom.intensity = 0.0;
        let bloom_prev = CameraFxLivePreview {
            camera_id: cam.id.0,
            frame: 0,
            channel: CameraFxChannelId::BloomIntensity,
            value: 1.5,
            dragging: true,
        };
        assert!(camera_has_composed_fx_live(&cam, Some(bloom_prev), 0).0, "BloomIntensity live preview must enable composed Post-FX");

        let mut pt_cam = CameraTrack { id: photocraft_doc::CameraId(8), enabled: true, ..Default::default() };
        pt_cam.particles.enabled = true;
        pt_cam.particles.count = 0;
        pt_cam.particles.opacity = 0.8;
        assert!(!camera_has_composed_fx_live(&pt_cam, None, 0).1, "count=0 particles must start inactive");
        let pt_prev = CameraFxLivePreview {
            camera_id: pt_cam.id.0,
            frame: 0,
            channel: CameraFxChannelId::ParticleCount(ParticleLayerSlot::L1),
            value: 200.0,
            dragging: true,
        };
        assert!(camera_has_composed_fx_live(&pt_cam, Some(pt_prev), 0).1, "ParticleCount live preview from 0 to 200 must enable composed particles");
        assert!(!camera_has_composed_fx_live(&pt_cam, Some(pt_prev), 2).1, "mismatched frame must ignore live FX preview");
    }

    #[test]
    fn camera_view_skips_base_canvas_refresh_only_during_composed_playback_or_drag() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 64, "height": 64, "background": "transparent" })).unwrap();
        app.run("timeline.create", serde_json::json!({ "duration": 12, "fps": 24.0 })).unwrap();
        app.run("animation.camera.enable", serde_json::json!({ "enabled": true })).unwrap();

        let cam_id = {
            let st = app.session.active_mut().expect("active doc");
            let doc = std::sync::Arc::make_mut(&mut st.doc);
            let cam = doc.cameras.as_mut().and_then(|r| r.active_camera_mut()).expect("active camera");
            cam.id
        };
        let st_cam = CameraViewFrameState {
            aperture: Rect::from_min_size(Pos2::ZERO, vec2(64.0, 64.0)),
            pre_view: View::default(),
            camera_center_doc: [32.0, 32.0],
            base_fit_zoom: 1.0,
            pose_zoom: 1.0,
            camera_id: cam_id,
            frame: 0,
        };

        // Plain camera with no multiplane / Post-FX / particles must not skip base refresh.
        app.ui.timeline.playing = true;
        let doc = app.session.active().expect("doc").doc.clone();
        assert!(!camera_view_skips_base_canvas_refresh(&app, &doc, &st_cam));

        // Enable Post-FX so composed preview covers the aperture.
        {
            let st = app.session.active_mut().expect("active doc");
            let d = std::sync::Arc::make_mut(&mut st.doc);
            let cam = d.cameras.as_mut().and_then(|r| r.active_camera_mut()).expect("active camera");
            cam.post_fx.enabled = true;
            cam.post_fx.vignette.enabled = true;
            cam.post_fx.vignette.intensity = 0.5;
        }
        let doc = app.session.active().expect("doc").doc.clone();
        assert!(camera_view_skips_base_canvas_refresh(&app, &doc, &st_cam));

        // Paused without drag must resume base refresh.
        app.ui.timeline.playing = false;
        assert!(!camera_view_skips_base_canvas_refresh(&app, &doc, &st_cam));

        // Onion Skin enabled must keep base refresh active even while playing.
        app.ui.timeline.playing = true;
        app.ui.timeline.onion.enabled = true;
        assert!(!camera_view_skips_base_canvas_refresh(&app, &doc, &st_cam));
        app.ui.timeline.onion.enabled = false;

        // Live stroke active must keep base refresh active even while playing.
        app.ui.tool = crate::Tool::Brush;
        app.drag = Some(crate::canvas::Drag::new(
            crate::Tool::Brush,
            [16.0, 16.0],
            vec![[16.0, 16.0, 1.0]],
            egui::Modifiers::NONE,
            false,
        ));
        app.live_stroke = crate::canvas::strokes::begin_live_stroke(&app);
        assert!(app.live_stroke.is_some(), "expected live stroke to start on brush drag");
        assert!(!camera_view_skips_base_canvas_refresh(&app, &doc, &st_cam));
        app.live_stroke = None;
        app.drag = None;
        assert!(camera_view_skips_base_canvas_refresh(&app, &doc, &st_cam));
    }

    #[test]
    fn camera_preview_unifies_play_scrub_quality_skips_base_on_scrub_and_reuses_larger_slot() {
        let hd = photocraft_geom::Size::new(1920, 1080);
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 900.0));
        let full_motion = preview_target_dims_with_quality(hd, rect, 1.0, true, 1);
        let half_motion = preview_target_dims_with_quality(hd, rect, 1.0, true, 2);
        let quarter_motion = preview_target_dims_with_quality(hd, rect, 1.0, true, 4);
        assert_eq!(full_motion, (960, 540));
        assert_eq!(half_motion, (480, 270));
        assert_eq!(quarter_motion, (240, 135));
        assert_eq!(preview_target_dims_with_quality(hd, rect, 1.0, false, 4), (1600, 900));

        // Scrub drag must skip base canvas refresh even when playing is false.
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 64, "height": 64, "background": "transparent" })).unwrap();
        app.run("timeline.create", serde_json::json!({ "duration": 12, "fps": 24.0 })).unwrap();
        app.run("animation.camera.enable", serde_json::json!({ "enabled": true })).unwrap();
        let cam_id = {
            let st = app.session.active_mut().expect("active doc");
            let d = std::sync::Arc::make_mut(&mut st.doc);
            let cam = d.cameras.as_mut().and_then(|r| r.active_camera_mut()).expect("active camera");
            cam.post_fx.enabled = true;
            cam.post_fx.vignette.enabled = true;
            cam.post_fx.vignette.intensity = 0.5;
            cam.id
        };
        let st_cam = CameraViewFrameState {
            aperture: Rect::from_min_size(Pos2::ZERO, vec2(64.0, 64.0)),
            pre_view: View::default(),
            camera_center_doc: [32.0, 32.0],
            base_fit_zoom: 1.0,
            pose_zoom: 1.0,
            camera_id: cam_id,
            frame: 0,
        };
        let doc = app.session.active().expect("doc").doc.clone();
        app.ui.timeline.playing = false;
        app.ui.timeline.strip_drag = Some(crate::timeline_ui::StripDrag::Scrub);
        assert!(camera_view_skips_base_canvas_refresh(&app, &doc, &st_cam));
        app.ui.timeline.strip_drag = None;
        assert!(!camera_view_skips_base_canvas_refresh(&app, &doc, &st_cam));

        // Pool slot reuse hits a larger same-aspect slot for the same (camera_id, scene_fp).
        let ctx = egui::Context::default();
        let mut pool = CameraPreviewCachePool::default();
        let key = PreviewCacheKey::from_req(cam_id.0, 640, 360);
        let pixels: Arc<[Color32]> = vec![Color32::WHITE; 640 * 360].into();
        pool.upsert_color32(key, &ctx, 42, 1.0, 640, 360, pixels);
        assert!(pool.find_reusable_mut(cam_id.0, 42, 320, 180).is_some());
        assert!(pool.find_reusable_mut(cam_id.0, 99, 320, 180).is_none());
        assert!(pool.find_reusable_mut(cam_id.0 + 1, 42, 320, 180).is_none());
        assert!(pool.find_reusable_mut(cam_id.0, 42, 800, 450).is_none());
        assert!(pool.find_reusable_mut(cam_id.0, 42, 320, 320).is_none());
    }

    #[test]
    fn camera_frame_tier_matches_aperture_ppp_and_clear_empties_cpu_cache() {
        use photocraft_doc::{CameraMultiplane, CameraRig, CameraTrack, Timeline};
        use super::super::playback_cache::FrameCacheTier;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("cam-tier", photocraft_geom::Size::new(1920, 1080), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 6, current: 0, work_start: 0, work_end: 6, ..Default::default() });
        let cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(cam));
        app.last_canvas_rect = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 450.0));
        app.ui.timeline.camera_view_active = true;

        let t1 = active_composed_camera_target(&app, &doc, 1.0).expect("target ppp=1");
        let t2 = active_composed_camera_target(&app, &doc, 2.0).expect("target ppp=2");
        assert!(t2.paused_size[0] >= t1.paused_size[0] && t2.paused_size[1] >= t1.paused_size[1]);

        let rev = 1u64;
        let cam_ref = active_camera_for_preview(&doc, 1).expect("cam");
        let (scene_fp, _, _) = camera_frame_fingerprints(&app, &doc, rev, 1, cam_ref, t1.div, t1.encode_srgb, 0);
        let [w, h] = t1.play_size;
        app.playback_cache.insert_with_spill(
            (doc.id, scene_fp, crate::gpu_canvas::camera_playback_disp_key(false), w, h),
            [255u8; 4].repeat((w * h) as usize),
            true,
            false,
        );
        assert_eq!(camera_frame_tier(&app, &doc, rev, 1, &t1), FrameCacheTier::RamGpu);
        assert_eq!(camera_frame_tier(&app, &doc, rev, 2, &t1), FrameCacheTier::None);

        let px: Arc<[Color32]> = vec![Color32::WHITE; 4 * 4].into();
        camera_frame_cache().lock().unwrap_or_else(PoisonError::into_inner).insert((doc.id, 0xDEAD_BEEF_1234, 4, 4), px);
        assert!(camera_frame_cache_stats_live().1 > 0);
        clear_camera_frame_cache();
        assert_eq!(camera_frame_cache_stats_live(), (0, 0));
    }

    #[test]
    fn composed_camera_cache_dims_stay_invariant_across_panel_resizes() {
        use photocraft_doc::{CameraMultiplane, CameraRig, CameraTrack, Timeline};

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("cam-inv", photocraft_geom::Size::new(1920, 1080), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 6, current: 0, work_start: 0, work_end: 6, ..Default::default() });
        let cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(cam));
        app.ui.timeline.camera_view_active = true;

        app.last_canvas_rect = Rect::from_min_size(Pos2::ZERO, vec2(320.0, 180.0));
        let t_small = active_composed_camera_target(&app, &doc, 1.0).expect("small target");

        app.last_canvas_rect = Rect::from_min_size(Pos2::ZERO, vec2(1920.0, 1080.0));
        let t_large = active_composed_camera_target(&app, &doc, 2.0).expect("large target");

        assert_eq!(t_small.play_size, t_large.play_size);
        assert_eq!(t_small.paused_size, t_large.paused_size);
    }

    #[test]
    fn paused_camera_view_reuses_cached_play_size_and_hits_linked_cache_without_decode() {
        use photocraft_doc::{CameraMultiplane, CameraRig, CameraTrack, Layer, LinkedSequence, PixelFormat, Surface, Timeline, VideoData};

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new(
            "cam-linked-paused",
            photocraft_geom::Size::new(1920, 1080),
            photocraft_color::ColorMode::Rgb,
            photocraft_color::SampleType::U8,
        );
        doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
        let mut layer = Layer::raster("LinkedPlane", PixelFormat::RGBA8);
        layer.z_depth = 50.0;
        let mut video = VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0);
        if let Some(cid0) = video.cel_at(0)
            && let Some(c0) = video.cel_mut(cid0)
        {
            c0.linked_index = Some(0);
        }
        video.linked = Some(Arc::new(LinkedSequence {
            base_dir: "/nonexistent/photocraft/linked-dir".to_string(),
            files: vec!["missing_0001.png".to_string()],
            ..Default::default()
        }));
        layer.video = Some(video);
        doc.layers.push(layer);
        let cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(cam));
        app.last_canvas_rect = Rect::from_min_size(Pos2::ZERO, vec2(1600.0, 900.0));
        app.ui.timeline.camera_view_active = true;
        app.ui.timeline.playing = false;

        let target = active_composed_camera_target(&app, &doc, 1.0).expect("composed target");
        assert_ne!(target.play_size, target.paused_size);
        app.session.open_document(doc, None);
        let doc_arc = app.session.active().expect("active").doc.clone();
        let content_rev = app.session.active().expect("active").content_revision();
        let cam_ref = active_camera_for_preview(&doc_arc, 0).expect("cam");
        let lhash = linked_ready_state_hash(&doc_arc, 0);
        let (scene_fp, gpu_scene_fp, _) =
            camera_frame_fingerprints(&app, &doc_arc, content_rev, 0, cam_ref, target.div, target.encode_srgb, lhash);
        let [pw, ph] = target.play_size;
        let disp_key = crate::gpu_canvas::camera_playback_disp_key(false);
        app.playback_cache
            .insert_with_spill((doc_arc.id, scene_fp, disp_key, pw, ph), [200u8, 120, 60, 255].repeat((pw * ph) as usize), true, false);
        if app.gpu.is_some() {
            app.playback_cache.insert_with_spill(
                (doc_arc.id, gpu_scene_fp, disp_key, pw, ph),
                [200u8, 120, 60, 255].repeat((pw * ph) as usize),
                true,
                false,
            );
        }

        assert!(camera_frame_cached_at_size(
            &app,
            &doc_arc,
            content_rev,
            0,
            target.cam_id,
            target.play_size,
            target.div,
            target.encode_srgb
        ));
        assert!(!camera_frame_cached_at_size(
            &app,
            &doc_arc,
            content_rev,
            0,
            target.cam_id,
            target.paused_size,
            target.div,
            target.encode_srgb
        ));

        let ctx = egui::Context::default();
        let hit = ensure_camera_preview_texture_with_source(
            &mut app,
            &CameraPreviewRequest {
                ctx: &ctx,
                idx: 0,
                cam_id: target.cam_id,
                frame: 0,
                req_w: pw,
                req_h: ph,
                value_check: false,
                throttle_stroke: false,
            },
        );
        assert!(matches!(hit, Some((_, CameraPreviewSource::Cpu))));
    }

    #[test]
    fn camera_live_cache_write_respects_off_manual_and_auto_modes() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{CameraKey, CameraMultiplane, CameraRig, CameraTrack, Layer, Timeline};
        use super::super::playback_cache::doc_effective_live_playback_cache_write;
        use crate::timeline_ui::PlaybackCacheMode;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("cam-cache-mode", photocraft_geom::Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
        let mut layer = Layer::raster("Plane", PixelFormat::RGBA8);
        layer.z_depth = 20.0;
        doc.layers.push(layer);
        let mut cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        cam.set_key(CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..Default::default() });
        cam.set_key(CameraKey { frame: 1, x: 10.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..Default::default() });
        let cam_id = cam.id;
        doc.cameras = Some(CameraRig::from_single(cam));
        app.ui.timeline.camera_view_active = true;

        app.ui.timeline.cache_mode = PlaybackCacheMode::Off;
        assert!(!doc_effective_live_playback_cache_write(&app, &doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Manual;
        assert!(!doc_effective_live_playback_cache_write(&app, &doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;
        assert!(doc_effective_live_playback_cache_write(&app, &doc));
        app.ui.timeline.cache_mode = PlaybackCacheMode::On;
        assert!(doc_effective_live_playback_cache_write(&app, &doc));

        // In Manual mode, rendering an uncached frame does not populate PlaybackCache or camera_frame_cache().
        app.ui.timeline.cache_mode = PlaybackCacheMode::Manual;
        let doc_id = doc.id;
        app.session.open_document(doc, None);
        let ctx = egui::Context::default();
        assert!(
            ensure_camera_preview_texture(
                &mut app,
                &CameraPreviewRequest {
                    ctx: &ctx,
                    idx: 0,
                    cam_id,
                    frame: 0,
                    req_w: 64,
                    req_h: 64,
                    value_check: false,
                    throttle_stroke: false,
                },
            )
            .is_some()
        );
        assert_eq!(app.playback_cache.len(), 0);
        assert!(
            !camera_frame_cache()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entries
                .keys()
                .any(|&(id, _, _, _)| id == doc_id),
            "Manual mode must not insert live camera frames into camera_frame_cache()"
        );

        // Pre-populating frame 1 in PlaybackCache still hits in Manual mode without inserting extra entries.
        let (scene_fp_1, disp_key) = {
            let st = app.session.active().expect("active doc");
            let cam_ref = active_camera_for_preview(&st.doc, 1).expect("cam");
            let div = photocraft_engine::linked_seq_cache::preview_divisor();
            let (fp, _, _) = camera_frame_fingerprints(&app, &st.doc, st.content_revision(), 1, cam_ref, div, false, 0);
            (fp, crate::gpu_canvas::camera_playback_disp_key(false))
        };
        let pb_key_1 = (doc_id, scene_fp_1, disp_key, 64, 64);
        app.playback_cache
            .insert_with_spill(pb_key_1, [12u8, 34, 56, 255].repeat(64 * 64), true, false);
        assert_eq!(app.playback_cache.len(), 1);

        assert!(
            ensure_camera_preview_texture(
                &mut app,
                &CameraPreviewRequest {
                    ctx: &ctx,
                    idx: 0,
                    cam_id,
                    frame: 1,
                    req_w: 64,
                    req_h: 64,
                    value_check: false,
                    throttle_stroke: false,
                },
            )
            .is_some()
        );
        assert_eq!(app.playback_cache.len(), 1);
        let hit_px = camera_frame_cache()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get((doc_id, scene_fp_1, 64, 64))
            .expect("pre-populated PlaybackCache entry must be hit in Manual mode");
        assert_eq!(hit_px[0], Color32::from_rgba_premultiplied(12, 34, 56, 255));
    }

    #[test]
    fn camera_preview_preserves_channel_tangents_and_does_not_create_unkeyed_tracks() {
        use photocraft_doc::{
            CameraDepthPose, CameraInterp, CameraMultiplane, CameraPose, CameraTrack,
            CameraTransformChannelId, ScalarKey,
        };

        let mut cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        cam.set_channel_key(
            CameraTransformChannelId::X,
            ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::EaseInOut, breakdown: true },
        );
        cam.set_channel_key(
            CameraTransformChannelId::X,
            ScalarKey { frame: 10, value: 100.0, interp: CameraInterp::Linear, breakdown: false },
        );
        cam.set_channel_key(
            CameraTransformChannelId::CamZ,
            ScalarKey { frame: 0, value: 25.0, interp: CameraInterp::EaseOut, breakdown: false },
        );

        let preview_pose = CameraPose { x: 42.0, y: -15.0, zoom: 1.25, rotation: 0.3 };
        let previewed = camera_track_with_preview(&cam, 0, preview_pose);
        let x_key = previewed
            .channel_track(CameraTransformChannelId::X)
            .and_then(|tr| tr.key_at(0))
            .expect("X key at frame 0");
        assert!((x_key.value - 42.0).abs() < 1e-3);
        assert_eq!(x_key.interp, CameraInterp::EaseInOut);
        assert!(x_key.breakdown);
        assert!(previewed.channel_track(CameraTransformChannelId::Y).is_none());
        assert!(previewed.channel_track(CameraTransformChannelId::Zoom).is_none());
        assert!(previewed.channel_track(CameraTransformChannelId::Rotation).is_none());
        assert!((previewed.base_pose.y - (-15.0)).abs() < 1e-3);
        assert!((previewed.base_pose.zoom - 1.25).abs() < 1e-3);
        assert!((previewed.base_pose.rotation - 0.3).abs() < 1e-3);

        let depth_previewed = camera_track_with_depth_preview(
            &cam,
            0,
            CameraDepthPose { cam_z: 180.0, focus_z: 320.0 },
        );
        let cam_z_key = depth_previewed
            .channel_track(CameraTransformChannelId::CamZ)
            .and_then(|tr| tr.key_at(0))
            .expect("CamZ key at frame 0");
        assert!((cam_z_key.value - 180.0).abs() < 1e-3);
        assert_eq!(cam_z_key.interp, CameraInterp::EaseOut);
        assert!(depth_previewed.channel_track(CameraTransformChannelId::FocusZ).is_none());
    }
}
