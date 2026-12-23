//! Opt-in persistent per-project L2 playback frame cache with deterministic cross-restart
//! content hashing, volume free-space safety caps, and atomic `index.json` + `.pbc` storage.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

use photocraft_doc::adjust::{Adjustment, CurvePoint, GradientSource, HueRange, LevelsChannel, LutSource};
use photocraft_doc::effects::{Bevel, BevelContour, BevelTexture, Contour, Effect, FxCommon, FxPaint, Glow, Gradient, GradientInterpolation, Shadow};
use photocraft_doc::{
    DocId, Document, Effects, Fill, Layer, LayerContent, LayerMask, MAX_GROUP_DEPTH, Path as DocPath, Surface, VectorMask, VideoData,
};
use photocraft_raster::Tile;
use serde::{Deserialize, Serialize};

/// On-disk format version for persistent project cache manifests (`index.json`).
pub const CACHE_FORMAT_VERSION: u32 = 1;
/// Minimum user-selectable persistent disk limit in GiB.
pub const MIN_DISK_LIMIT_GB: u32 = 1;
/// Maximum user-selectable persistent disk limit in GiB.
pub const MAX_DISK_LIMIT_GB: u32 = 100;
/// Default persistent disk limit in GiB.
pub const DEFAULT_DISK_LIMIT_GB: u32 = 8;

const GIB: u64 = 1024 * 1024 * 1024;
const SAFETY_RESERVE_THRESHOLD: u64 = 100 * GIB;
const SAFETY_RESERVE_FIXED: u64 = 10 * GIB;
#[cfg(not(target_arch = "wasm32"))]
const SPACE_RECHECK_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TILE_HASH_MEMO_ENTRIES: usize = 16_384;
const MAX_LINKED_META_MEMO_ENTRIES: usize = 16_384;

/// Persistent frame key without session-local `DocId`: `(stamp, disp_key, width, height)`.
pub(crate) type PersistentFrameKey = (u64, u64, u32, u32);

/// Deterministic 64-bit FNV-1a hasher stable across process restarts and platforms.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fnv1a64(u64);

impl Default for Fnv1a64 {
    fn default() -> Self {
        Self::new()
    }
}

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;

    pub(crate) const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }
}

impl Hasher for Fnv1a64 {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(Self::PRIME);
        }
        self.0 = h;
    }
}

/// Bounded memo of immutable tile pixel hashes keyed by pointer with `Weak` ABA protection.
#[derive(Default)]
pub(crate) struct TileHashMemo {
    entries: HashMap<usize, (Weak<Tile>, u64)>,
}

impl TileHashMemo {
    fn hash_tile(&mut self, tile: &Arc<Tile>) -> Option<u64> {
        let ptr = Arc::as_ptr(tile) as usize;
        let weak = Arc::downgrade(tile);
        if let Some((stored_weak, digest)) = self.entries.get(&ptr)
            && stored_weak.ptr_eq(&weak)
        {
            return Some(*digest);
        }
        let bytes = tile.try_bytes().ok()?;
        let mut h = Fnv1a64::new();
        h.write(&bytes);
        let digest = h.finish();
        if self.entries.len() >= MAX_TILE_HASH_MEMO_ENTRIES {
            self.entries.clear();
        }
        self.entries.insert(ptr, (weak, digest));
        Some(digest)
    }
}

/// Bounded memo of `(file_len, modified_unix_nanos)` for linked sequence frame files,
/// invalidated on document content revision change to catch external edits without stat storms.
#[derive(Default)]
pub(crate) struct LinkedFileMetaMemo {
    entries: HashMap<PathBuf, Option<(u64, u128)>>,
}

impl LinkedFileMetaMemo {
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    fn metadata_for(&mut self, base_dir: &str, rel_file: &str) -> Option<(u64, u128)> {
        let full = if Path::new(rel_file).is_absolute() || base_dir.is_empty() {
            PathBuf::from(rel_file)
        } else {
            Path::new(base_dir).join(rel_file)
        };
        if let Some(&cached) = self.entries.get(&full) {
            return cached;
        }
        let meta = read_file_meta(&full);
        if self.entries.len() >= MAX_LINKED_META_MEMO_ENTRIES {
            self.entries.clear();
        }
        self.entries.insert(full, meta);
        meta
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_file_meta(path: &Path) -> Option<(u64, u128)> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((meta.len(), modified))
}

#[cfg(target_arch = "wasm32")]
fn read_file_meta(_path: &Path) -> Option<(u64, u128)> {
    None
}

/// Free-space-aware persistent disk cap computed for the cache root volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VolumeDiskBudget {
    pub free_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
    pub existing_cache_bytes: u64,
    pub max_allowed_gb: u32,
    pub effective_limit_bytes: u64,
}

impl Default for VolumeDiskBudget {
    fn default() -> Self {
        compute_volume_disk_budget(DEFAULT_DISK_LIMIT_GB, 0, None)
    }
}

fn volume_reserve_bytes(total_bytes: u64) -> u64 {
    if total_bytes >= SAFETY_RESERVE_THRESHOLD {
        SAFETY_RESERVE_FIXED
    } else {
        total_bytes / 10
    }
}

/// Computes the safe persistent cache cap reserving 10 GiB on volumes >= 100 GiB or 10% on
/// smaller volumes, counting `existing_cache_bytes` toward available headroom.
pub(crate) fn compute_volume_disk_budget(
    requested_gb: u32,
    existing_cache_bytes: u64,
    volume_space: Option<(u64, u64)>,
) -> VolumeDiskBudget {
    let clamped_req = requested_gb.clamp(MIN_DISK_LIMIT_GB, MAX_DISK_LIMIT_GB);
    let req_bytes = u64::from(clamped_req).saturating_mul(GIB);
    match volume_space {
        Some((free, total)) => {
            let reserve = volume_reserve_bytes(total);
            let room = existing_cache_bytes.saturating_add(free).saturating_sub(reserve);
            let max_allowed_gb = (room / GIB).min(u64::from(MAX_DISK_LIMIT_GB)) as u32;
            let effective_limit_bytes = req_bytes.min(room);
            VolumeDiskBudget {
                free_bytes: Some(free),
                total_bytes: Some(total),
                existing_cache_bytes,
                max_allowed_gb,
                effective_limit_bytes,
            }
        }
        None => VolumeDiskBudget {
            free_bytes: None,
            total_bytes: None,
            existing_cache_bytes,
            max_allowed_gb: MAX_DISK_LIMIT_GB,
            effective_limit_bytes: req_bytes,
        },
    }
}

/// Measures the volume hosting `dir` (resolving missing child paths to the nearest existing ancestor).
pub(crate) fn measure_volume_disk_budget(dir: &Path, requested_gb: u32, existing_cache_bytes: u64) -> VolumeDiskBudget {
    #[cfg(not(target_arch = "wasm32"))]
    let space = photocraft_raster::spill::volume_free_space(dir);
    #[cfg(target_arch = "wasm32")]
    let space = {
        let _ = dir;
        None
    };
    compute_volume_disk_budget(requested_gb, existing_cache_bytes, space)
}

/// Normalizes a saved document path for stable cache-folder and imported-folder lookup keys.
pub(crate) fn normalize_doc_path_key(path: &str) -> String {
    let canonical = std::fs::canonicalize(path)
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string());
    if cfg!(windows) {
        canonical.strip_prefix(r"\\?\").unwrap_or(&canonical).to_ascii_lowercase()
    } else {
        canonical
    }
}

fn sanitize_ascii_stem(name: &str) -> String {
    let stem = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(name);
    let mut out = String::with_capacity(32);
    let mut last_dash = false;
    for ch in stem.chars() {
        if out.len() >= 32 {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            last_dash = false;
        } else if matches!(ch, '_' | '-' | ' ' | '.') && !out.is_empty() && !last_dash {
            out.push('_');
            last_dash = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "project".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Readable per-project cache subfolder name: `<sanitized_stem>__<8_hex_fnv1a>`.
pub(crate) fn project_folder_name(doc_path: &str) -> String {
    let norm = normalize_doc_path_key(doc_path);
    let mut h = Fnv1a64::new();
    norm.hash(&mut h);
    let hash8 = (h.finish() & 0xffff_ffff) as u32;
    let stem = sanitize_ascii_stem(doc_path);
    format!("{stem}__{hash8:08x}")
}

/// Persistent summary returned for UI disk usage displays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PersistentDiskStats {
    pub active_project_bytes: u64,
    pub active_project_frames: usize,
    pub total_bytes: u64,
    pub total_frames: usize,
    pub budget: VolumeDiskBudget,
}

/// Result of validating a user-selected cache folder for in-place import linking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImportValidation {
    pub entry_count: usize,
    pub project_name: String,
    pub name_mismatch: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedEntryRecord {
    stamp: u64,
    disp_key: u64,
    w: u32,
    h: u32,
    file_name: String,
    disk_bytes: u64,
    last_use: u64,
    opaque: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ProjectIndex {
    format_version: u32,
    project_name: String,
    doc_path: String,
    width: u32,
    height: u32,
    color_mode: String,
    depth: String,
    #[serde(default)]
    entries: Vec<PersistedEntryRecord>,
}

fn doc_mode_string(doc: &Document) -> String {
    format!("{:?}", doc.mode)
}

fn doc_depth_string(doc: &Document) -> String {
    format!("{:?}", doc.depth)
}

/// Validates that `folder/index.json` is readable, format-compatible, and matches `doc`.
pub(crate) fn validate_import_folder(folder: &Path, doc: &Document) -> Result<ImportValidation, String> {
    if !folder.is_dir() {
        return Err("Selected path is not a folder".into());
    }
    let _ = std::fs::read_dir(folder).map_err(|e| format!("Cache folder is not readable: {e}"))?;
    let index_path = folder.join("index.json");
    let raw = std::fs::read_to_string(&index_path)
        .map_err(|e| format!("Missing or unreadable index.json: {e}"))?;
    let index: ProjectIndex = serde_json::from_str(&raw)
        .map_err(|e| format!("Corrupt index.json: {e}"))?;
    if index.format_version != CACHE_FORMAT_VERSION {
        return Err(format!(
            "Incompatible cache format version {} (expected {CACHE_FORMAT_VERSION})",
            index.format_version
        ));
    }
    let mode = doc_mode_string(doc);
    let depth = doc_depth_string(doc);
    if index.width != doc.size.width || index.height != doc.size.height {
        return Err(format!(
            "Dimension mismatch: cache is {}x{}, document is {}x{}",
            index.width, index.height, doc.size.width, doc.size.height
        ));
    }
    if index.color_mode != mode || index.depth != depth {
        return Err(format!(
            "Format mismatch: cache is {}/{}, document is {mode}/{depth}",
            index.color_mode, index.depth
        ));
    }
    let doc_stem = sanitize_ascii_stem(&doc.name);
    let cache_stem = sanitize_ascii_stem(&index.project_name);
    let name_mismatch = !cache_stem.eq_ignore_ascii_case(&doc_stem);
    Ok(ImportValidation {
        entry_count: index.entries.len(),
        project_name: index.project_name,
        name_mismatch,
    })
}

/// Verifies `dir` can be created and written to before storing it as the custom cache root.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn verify_writable_dir(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("Cannot create cache folder: {e}"))?;
    let probe = dir.join(format!(".pc-cache-probe-{}", std::process::id()));
    std::fs::write(&probe, b"ok").map_err(|e| format!("Cache folder is not writable: {e}"))?;
    let _ = std::fs::remove_file(&probe);
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic cross-restart content stamp hashing
// ---------------------------------------------------------------------------

/// Computes a deterministic, cross-restart content stamp for `frame` without relying on
/// session-local `DocId`, `LayerId`, `CameraId`, or `Arc::as_ptr` addresses. Returns `None`
/// if any referenced tile cannot be read (e.g. unreadable scratch tile).
pub(crate) fn persistent_content_stamp(
    doc: &Document,
    frame: usize,
    tile_memo: &mut TileHashMemo,
    linked_memo: &mut LinkedFileMetaMemo,
) -> Option<u64> {
    let mut h = Fnv1a64::new();
    CACHE_FORMAT_VERSION.hash(&mut h);
    doc.size.width.hash(&mut h);
    doc.size.height.hash(&mut h);
    (doc.mode as u8).hash(&mut h);
    (doc.depth as u8).hash(&mut h);
    match doc.icc_profile.as_deref() {
        Some(bytes) => {
            true.hash(&mut h);
            bytes.len().hash(&mut h);
            h.write(bytes);
        }
        None => false.hash(&mut h),
    }
    canon_f32_bits(doc.global_light.angle).hash(&mut h);
    canon_f32_bits(doc.global_light.altitude).hash(&mut h);
    hash_color_table(&doc.color_table, &mut h);
    hash_duotone(&doc.duotone, &mut h);

    let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    let scene_duration = doc.timeline.as_ref().map_or(24, |t| t.duration.max(1));
    let timeline_step = doc.timeline.as_ref().map_or(1, |t| t.step.max(1));
    hash_active_camera_at(doc, frame, fps, &mut h);

    let mut stack: Vec<(&Layer, usize)> = doc.layers.iter().map(|l| (l, 0usize)).collect();
    while let Some((l, depth)) = stack.pop() {
        hash_layer_persistent(doc, l, frame, fps, scene_duration, timeline_step, tile_memo, linked_memo, &mut h)?;
        if depth < MAX_GROUP_DEPTH
            && let LayerContent::Group(g) = &l.content
        {
            for child in &g.children {
                stack.push((child, depth + 1));
            }
        }
    }
    Some(h.finish())
}

fn hash_color_table(table: &Option<photocraft_doc::ColorTable>, h: &mut impl Hasher) {
    if let Some(t) = table {
        true.hash(h);
        t.colors.len().hash(h);
        for c in &t.colors {
            h.write(c);
        }
        t.transparent.hash(h);
    } else {
        false.hash(h);
    }
}

fn hash_duotone(duotone: &Option<photocraft_doc::Duotone>, h: &mut impl Hasher) {
    if let Some(d) = duotone {
        true.hash(h);
        d.inks.len().hash(h);
        for ink in &d.inks {
            ink.name.hash(h);
            hash_f32_slice(&ink.color, h);
            hash_curve_points(&ink.curve, h);
        }
        match d.psd_raw.as_deref() {
            Some(raw) => {
                true.hash(h);
                raw.len().hash(h);
                h.write(raw);
            }
            None => false.hash(h),
        }
    } else {
        false.hash(h);
    }
}

fn hash_active_camera_at(doc: &Document, frame: usize, fps: f32, h: &mut impl Hasher) {
    if let Some(cam) = doc.active_camera_at(frame).filter(|c| c.enabled) {
        1u8.hash(h);
        cam.name.hash(h);
        cam.aspect_preset.hash(h);
        cam.eval_final_at(frame, fps).hash_into(h);
        cam.motion_blur.hash_into(h);
        cam.multiplane.hash_into(h);
        if cam.multiplane.enabled {
            cam.multiplane.eval_depth_at(frame).hash_into(h);
        }
        if cam.motion_blur.enabled && cam.motion_blur.shutter_angle > 0.0 {
            let half = 0.5 * f64::from(cam.motion_blur.shutter_angle) / 360.0;
            cam.eval_final_at_f64((frame as f64) - half, fps).hash_into(h);
            cam.eval_final_at_f64((frame as f64) + half, fps).hash_into(h);
        }
        cam.post_fx.hash_into(h);
        cam.particles.hash_into(h);
        cam.hash_fx_at(frame, h);
        let eff_post_fx = cam.eval_post_fx_at(frame);
        if cam.has_active_particles_at(frame)
            || (eff_post_fx.is_active() && eff_post_fx.film_grain.enabled && eff_post_fx.film_grain.animated)
        {
            frame.hash(h);
        }
    } else {
        0u8.hash(h);
    }
}

#[allow(clippy::too_many_arguments)]
fn hash_layer_persistent(
    doc: &Document,
    l: &Layer,
    frame: usize,
    fps: f32,
    scene_duration: usize,
    timeline_step: u32,
    tile_memo: &mut TileHashMemo,
    linked_memo: &mut LinkedFileMetaMemo,
    h: &mut impl Hasher,
) -> Option<()> {
    let props = doc.props_at(l, frame);
    props.visible.hash(h);
    canon_f32_bits(props.opacity).hash(h);
    (props.blend as u8).hash(h);
    props.fx_enabled.hash(h);
    hash_layer_anim_fx(doc, l, frame, fps, scene_duration, timeline_step, props.fx_enabled, tile_memo, h)?;
    if let Some(m) = l.anim_motion.as_deref().filter(|m| m.is_active()) {
        true.hash(h);
        m.hash_at(frame, l.z_depth, h);
    } else {
        false.hash(h);
    }
    if let Some(p) = l.anim_puppet.as_deref().filter(|p| p.is_active()) {
        true.hash(h);
        p.hash_at(frame, h);
    } else {
        false.hash(h);
    }
    canon_f32_bits(l.fill_opacity).hash(h);
    l.clipped.hash(h);
    l.ignore_camera.hash(h);
    canon_f32_bits(l.z_depth).hash(h);
    l.maintain_size.hash(h);
    l.excluded_channels.hash(h);
    l.advanced.hash(h);
    l.blend_if.hash(h);
    hash_effects(&l.effects, h);
    hash_layer_mask(&l.mask, tile_memo, h)?;
    hash_vector_mask(&l.vector_mask, h);
    if let Some(fc) = &l.fill_cache {
        true.hash(h);
        hash_surface_pixels(&fc.surface, tile_memo, h)?;
    } else {
        false.hash(h);
    }
    if let Some(v) = &l.video {
        true.hash(h);
        hash_video_persistent(v, frame, tile_memo, linked_memo, h)?;
    } else {
        false.hash(h);
        hash_layer_content_persistent(&l.content, tile_memo, h)?;
    }
    Some(())
}

fn hash_light_rays_persistent(doc: &Document, r: &photocraft_doc::AnimFxLightRays, h: &mut impl Hasher) {
    r.enabled.hash(h);
    canon_f32_bits(r.source_x).hash(h);
    canon_f32_bits(r.source_y).hash(h);
    canon_f32_bits(r.intensity).hash(h);
    canon_f32_bits(r.length).hash(h);
    canon_f32_bits(r.threshold).hash(h);
    r.samples.hash(h);
    canon_f32_bits(r.shimmer_amount).hash(h);
    canon_f32_bits(r.shimmer_speed).hash(h);
    for c in r.color_rgb {
        canon_f32_bits(c).hash(h);
    }
    r.blend_additive.hash(h);
    r.occluder_layer.and_then(|id| doc.path_of(id)).hash(h);
    canon_f32_bits(r.occluder_strength).hash(h);
    r.occluder_invert.hash(h);
}

#[allow(clippy::too_many_arguments)]
fn hash_layer_anim_fx(
    doc: &Document,
    l: &Layer,
    frame: usize,
    fps: f32,
    scene_duration: usize,
    timeline_step: u32,
    fx_enabled: bool,
    tile_memo: &mut TileHashMemo,
    h: &mut impl Hasher,
) -> Option<()> {
    let Some(fx) = l.anim_fx.as_deref() else {
        false.hash(h);
        return Some(());
    };
    true.hash(h);
    fx.enabled.hash(h);
    fx.timing.hash_into(h);
    fx.wave.hash_into(h);
    fx.turbulence.hash_into(h);
    hash_light_rays_persistent(doc, &fx.light_rays, h);
    fx.water.hash_into(h);
    fx.cel_shading.hash_into(h);
    fx.line_boil.hash_into(h);
    fx.drift.hash_into(h);
    if let Some(m) = &fx.motion_mask {
        true.hash(h);
        m.enabled.hash(h);
        m.invert.hash(h);
        canon_f32_bits(m.feather_px).hash(h);
        m.matte_pins_motion.hash(h);
        m.matte_layer.and_then(|id| doc.path_of(id)).hash(h);
        hash_surface_pixels(&m.surface, tile_memo, h)?;
    } else {
        false.hash(h);
    }
    if fx_enabled && fx.has_any_effect() {
        let eff_fx: std::borrow::Cow<'_, photocraft_doc::LayerAnimFx> =
            if let Some(m) = l.anim_motion.as_deref().filter(|m| m.is_active() && m.has_fx_keys()) {
                std::borrow::Cow::Owned(m.eval_fx_at(fx, frame))
            } else {
                std::borrow::Cow::Borrowed(fx)
            };
        let (phase, env) = eff_fx.timing.eval_time_and_envelope_stepped(frame, fps, scene_duration, timeline_step);
        if eff_fx.uses_continuous_phase() {
            canon_f32_bits(phase).hash(h);
        }
        canon_f32_bits(env).hash(h);
        if eff_fx.wave.enabled && eff_fx.wave.sync_camera_wind {
            let q_frame = eff_fx.timing.effective_step_frame(frame, timeline_step);
            let layer_z = l
                .anim_motion
                .as_deref()
                .filter(|m| m.is_active())
                .and_then(|m| m.eval_transform_at(frame, l.z_depth).depth_z)
                .unwrap_or(l.z_depth);
            let wind_bits = photocraft_doc::anim_fx::eval_camera_wind_at(doc, layer_z, q_frame, fps).map(|w| canon_f32_bits(w.total_wind_x));
            wind_bits.hash(h);
        }
        if eff_fx.line_boil.enabled {
            eff_fx.line_boil.eval_step_seed(frame, timeline_step).hash(h);
        }
    }
    Some(())
}

fn hash_surface_pixels(s: &Surface, tile_memo: &mut TileHashMemo, h: &mut impl Hasher) -> Option<()> {
    let f = s.format();
    (f.mode as u8).hash(h);
    (f.sample as u8).hash(h);
    f.alpha.hash(h);
    let def = s.default_bytes();
    def.len().hash(h);
    h.write(def);
    let mut tiles: Vec<((i32, i32), &Arc<Tile>)> = s.tiles().map(|(c, t)| ((c.tx, c.ty), t)).collect();
    tiles.sort_unstable_by_key(|(coord, _)| *coord);
    tiles.len().hash(h);
    for ((tx, ty), tile) in tiles {
        tx.hash(h);
        ty.hash(h);
        let digest = tile_memo.hash_tile(tile)?;
        digest.hash(h);
    }
    Some(())
}

fn canon_f32_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn canon_f64_bits(v: f64) -> u64 {
    if v.is_nan() || v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() }
}

fn hash_f32_slice(vals: &[f32], h: &mut impl Hasher) {
    for &v in vals {
        canon_f32_bits(v).hash(h);
    }
}

fn hash_color(c: &photocraft_color::Color, h: &mut impl Hasher) {
    (c.mode as u8).hash(h);
    hash_f32_slice(&c.c, h);
    canon_f32_bits(c.alpha).hash(h);
}

fn hash_point(p: photocraft_geom::Point, h: &mut impl Hasher) {
    canon_f64_bits(p.x).hash(h);
    canon_f64_bits(p.y).hash(h);
}

fn hash_path(path: &DocPath, h: &mut impl Hasher) {
    (path.fill_rule as u8).hash(h);
    path.inverted.hash(h);
    path.subpaths.len().hash(h);
    for sp in &path.subpaths {
        sp.closed.hash(h);
        (sp.op as u8).hash(h);
        sp.knots.len().hash(h);
        for k in &sp.knots {
            hash_point(k.anchor, h);
            hash_point(k.in_ctrl, h);
            hash_point(k.out_ctrl, h);
            k.smooth.hash(h);
        }
    }
}

fn hash_layer_mask(mask: &Option<LayerMask>, tile_memo: &mut TileHashMemo, h: &mut impl Hasher) -> Option<()> {
    if let Some(m) = mask {
        true.hash(h);
        m.enabled.hash(h);
        m.linked.hash(h);
        canon_f32_bits(m.density).hash(h);
        canon_f32_bits(m.feather).hash(h);
        hash_surface_pixels(&m.surface, tile_memo, h)?;
    } else {
        false.hash(h);
    }
    Some(())
}

fn hash_vector_mask(mask: &Option<VectorMask>, h: &mut impl Hasher) {
    if let Some(vm) = mask {
        true.hash(h);
        vm.enabled.hash(h);
        vm.linked.hash(h);
        canon_f32_bits(vm.density).hash(h);
        canon_f32_bits(vm.feather).hash(h);
        hash_path(&vm.path, h);
    } else {
        false.hash(h);
    }
}

fn hash_video_persistent(
    v: &VideoData,
    frame: usize,
    tile_memo: &mut TileHashMemo,
    linked_memo: &mut LinkedFileMetaMemo,
    h: &mut impl Hasher,
) -> Option<()> {
    v.show_altered.hash(h);
    let at = frame.min(v.len().saturating_sub(1));
    let cel_id = v.cel_at(at);
    cel_id.hash(h);
    let linked_idx = cel_id.and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index);
    linked_idx.hash(h);
    if let Some(seq) = &v.linked {
        true.hash(h);
        seq.base_dir.hash(h);
        seq.files.len().hash(h);
        if let Some(idx) = linked_idx
            && let Some(file_name) = seq.files.get(idx as usize)
        {
            true.hash(h);
            file_name.hash(h);
            linked_memo.metadata_for(&seq.base_dir, file_name).hash(h);
        } else {
            false.hash(h);
        }
        seq.center_align.hash(h);
        canon_f64_bits(seq.scale).hash(h);
        for m in seq.transform {
            canon_f64_bits(m).hash(h);
        }
    } else {
        false.hash(h);
    }
    let shown = if v.show_altered || v.original_frames.is_none() {
        v.frame(at)
    } else {
        v.original_frames.as_ref().and_then(|f| f.get(at))
    };
    if let Some(surface) = shown {
        true.hash(h);
        hash_surface_pixels(surface, tile_memo, h)?;
    } else {
        false.hash(h);
    }
    Some(())
}

fn hash_fx_common(c: &FxCommon, h: &mut impl Hasher) {
    c.enabled.hash(h);
    (c.blend as u8).hash(h);
    canon_f32_bits(c.opacity).hash(h);
}

fn hash_curve_points(pts: &[CurvePoint], h: &mut impl Hasher) {
    pts.len().hash(h);
    for p in pts {
        canon_f32_bits(p.input).hash(h);
        canon_f32_bits(p.output).hash(h);
    }
}

fn hash_contour(c: &Contour, h: &mut impl Hasher) {
    match c {
        Contour::Linear => 0u8.hash(h),
        Contour::Custom { name, points, corners } => {
            1u8.hash(h);
            name.hash(h);
            hash_curve_points(points, h);
            corners.hash(h);
        }
    }
}

fn hash_gradient(g: &Gradient, h: &mut impl Hasher) {
    g.stops.len().hash(h);
    for (loc, col) in &g.stops {
        canon_f32_bits(*loc).hash(h);
        hash_color(col, h);
    }
    g.opacity_stops.len().hash(h);
    for (loc, op) in &g.opacity_stops {
        canon_f32_bits(*loc).hash(h);
        canon_f32_bits(*op).hash(h);
    }
    (g.style as u8).hash(h);
    canon_f32_bits(g.angle).hash(h);
    canon_f32_bits(g.scale).hash(h);
    g.reverse.hash(h);
    g.align.hash(h);
    canon_f32_bits(g.offset.0).hash(h);
    canon_f32_bits(g.offset.1).hash(h);
}

fn hash_opt_gradient_interp(interp: &Option<GradientInterpolation>, h: &mut impl Hasher) {
    if let Some(gi) = interp {
        true.hash(h);
        gi.method.hash(h);
        canon_f32_bits(gi.smoothness).hash(h);
        gi.stops.len().hash(h);
        for (loc, col) in &gi.stops {
            canon_f32_bits(*loc).hash(h);
            hash_color(col, h);
        }
    } else {
        false.hash(h);
    }
}

fn hash_fx_paint(p: &FxPaint, h: &mut impl Hasher) {
    match p {
        FxPaint::Color(c) => {
            0u8.hash(h);
            hash_color(c, h);
        }
        FxPaint::Gradient(g) => {
            1u8.hash(h);
            hash_gradient(g, h);
        }
        FxPaint::Pattern { name, id, scale } => {
            2u8.hash(h);
            name.hash(h);
            id.hash(h);
            canon_f32_bits(*scale).hash(h);
        }
    }
}

fn hash_shadow(s: &Shadow, h: &mut impl Hasher) {
    hash_fx_common(&s.common, h);
    hash_color(&s.color, h);
    canon_f32_bits(s.angle).hash(h);
    s.use_global_light.hash(h);
    canon_f32_bits(s.distance).hash(h);
    canon_f32_bits(s.spread).hash(h);
    canon_f32_bits(s.size).hash(h);
    hash_contour(&s.contour, h);
    s.anti_alias.hash(h);
    canon_f32_bits(s.noise).hash(h);
    s.knocks_out.hash(h);
}

fn hash_glow(g: &Glow, h: &mut impl Hasher) {
    hash_fx_common(&g.common, h);
    hash_fx_paint(&g.paint, h);
    (g.technique as u8).hash(h);
    canon_f32_bits(g.spread).hash(h);
    canon_f32_bits(g.size).hash(h);
    hash_contour(&g.contour, h);
    g.anti_alias.hash(h);
    canon_f32_bits(g.range).hash(h);
    canon_f32_bits(g.jitter).hash(h);
    canon_f32_bits(g.noise).hash(h);
    (g.source as u8).hash(h);
}

fn hash_bevel_contour(bc: &Option<BevelContour>, h: &mut impl Hasher) {
    if let Some(c) = bc {
        true.hash(h);
        hash_contour(&c.contour, h);
        canon_f32_bits(c.range).hash(h);
        c.anti_alias.hash(h);
    } else {
        false.hash(h);
    }
}

fn hash_bevel_texture(bt: &Option<BevelTexture>, h: &mut impl Hasher) {
    if let Some(t) = bt {
        true.hash(h);
        t.name.hash(h);
        t.id.hash(h);
        canon_f32_bits(t.scale).hash(h);
        canon_f32_bits(t.depth).hash(h);
        t.invert.hash(h);
        t.link.hash(h);
        canon_f32_bits(t.phase.0).hash(h);
        canon_f32_bits(t.phase.1).hash(h);
    } else {
        false.hash(h);
    }
}

fn hash_bevel(b: &Bevel, h: &mut impl Hasher) {
    b.enabled.hash(h);
    (b.style as u8).hash(h);
    (b.technique as u8).hash(h);
    canon_f32_bits(b.depth).hash(h);
    b.up.hash(h);
    canon_f32_bits(b.size).hash(h);
    canon_f32_bits(b.soften).hash(h);
    canon_f32_bits(b.angle).hash(h);
    canon_f32_bits(b.altitude).hash(h);
    b.use_global_light.hash(h);
    hash_contour(&b.gloss_contour, h);
    b.gloss_anti_alias.hash(h);
    hash_fx_common(&b.highlight, h);
    hash_color(&b.highlight_color, h);
    hash_fx_common(&b.shadow, h);
    hash_color(&b.shadow_color, h);
    hash_bevel_contour(&b.contour, h);
    hash_bevel_texture(&b.texture, h);
}

fn hash_effect(effect: &Effect, h: &mut impl Hasher) {
    match effect {
        Effect::DropShadow(s) => {
            0u8.hash(h);
            hash_shadow(s, h);
        }
        Effect::InnerShadow(s) => {
            1u8.hash(h);
            hash_shadow(s, h);
        }
        Effect::OuterGlow(g) => {
            2u8.hash(h);
            hash_glow(g, h);
        }
        Effect::InnerGlow(g) => {
            3u8.hash(h);
            hash_glow(g, h);
        }
        Effect::Stroke(st) => {
            4u8.hash(h);
            hash_fx_common(&st.common, h);
            canon_f32_bits(st.size).hash(h);
            (st.position as u8).hash(h);
            hash_fx_paint(&st.paint, h);
            st.overprint.hash(h);
        }
        Effect::ColorOverlay { common, color } => {
            5u8.hash(h);
            hash_fx_common(common, h);
            hash_color(color, h);
        }
        Effect::GradientOverlay { common, gradient, dither, interpolation } => {
            6u8.hash(h);
            hash_fx_common(common, h);
            hash_gradient(gradient, h);
            dither.hash(h);
            hash_opt_gradient_interp(interpolation, h);
        }
        Effect::PatternOverlay { common, name, id, scale, angle, link, phase } => {
            7u8.hash(h);
            hash_fx_common(common, h);
            name.hash(h);
            id.hash(h);
            canon_f32_bits(*scale).hash(h);
            canon_f32_bits(*angle).hash(h);
            link.hash(h);
            canon_f32_bits(phase.0).hash(h);
            canon_f32_bits(phase.1).hash(h);
        }
        Effect::Satin(sa) => {
            8u8.hash(h);
            hash_fx_common(&sa.common, h);
            hash_color(&sa.color, h);
            canon_f32_bits(sa.angle).hash(h);
            canon_f32_bits(sa.distance).hash(h);
            canon_f32_bits(sa.size).hash(h);
            hash_contour(&sa.contour, h);
            sa.anti_alias.hash(h);
            sa.invert.hash(h);
        }
        Effect::BevelEmboss(b) => {
            9u8.hash(h);
            hash_bevel(b, h);
        }
    }
}

fn hash_effects(effects: &Effects, h: &mut impl Hasher) {
    effects.enabled.hash(h);
    if let Some((rx, ry)) = effects.reference {
        true.hash(h);
        canon_f64_bits(rx).hash(h);
        canon_f64_bits(ry).hash(h);
    } else {
        false.hash(h);
    }
    effects.items.len().hash(h);
    for item in &effects.items {
        hash_effect(item, h);
    }
}

fn hash_fill(fill: &Fill, h: &mut impl Hasher) {
    match fill {
        Fill::Solid(c) => {
            0u8.hash(h);
            hash_color(c, h);
        }
        Fill::Gradient { stops, angle, scale, style, reverse, opacity_stops, midpoints, offset, dither, align } => {
            1u8.hash(h);
            stops.len().hash(h);
            for (loc, col) in stops {
                canon_f32_bits(*loc).hash(h);
                hash_color(col, h);
            }
            canon_f32_bits(*angle).hash(h);
            canon_f32_bits(*scale).hash(h);
            (*style as u8).hash(h);
            reverse.hash(h);
            opacity_stops.len().hash(h);
            for (loc, op) in opacity_stops {
                canon_f32_bits(*loc).hash(h);
                canon_f32_bits(*op).hash(h);
            }
            midpoints.len().hash(h);
            hash_f32_slice(midpoints, h);
            canon_f32_bits(offset.0).hash(h);
            canon_f32_bits(offset.1).hash(h);
            dither.hash(h);
            align.hash(h);
        }
        Fill::Pattern { name, scale, id, angle, link, phase } => {
            2u8.hash(h);
            name.hash(h);
            canon_f32_bits(*scale).hash(h);
            id.hash(h);
            canon_f32_bits(*angle).hash(h);
            link.hash(h);
            canon_f32_bits(phase.0).hash(h);
            canon_f32_bits(phase.1).hash(h);
        }
    }
}

fn hash_levels_channel(ch: &LevelsChannel, h: &mut impl Hasher) {
    canon_f32_bits(ch.in_black).hash(h);
    canon_f32_bits(ch.in_white).hash(h);
    canon_f32_bits(ch.gamma).hash(h);
    canon_f32_bits(ch.out_black).hash(h);
    canon_f32_bits(ch.out_white).hash(h);
}

fn hash_hue_range(r: &HueRange, h: &mut impl Hasher) {
    canon_f32_bits(r.hue).hash(h);
    canon_f32_bits(r.saturation).hash(h);
    canon_f32_bits(r.lightness).hash(h);
    hash_f32_slice(&r.bounds, h);
}

fn hash_f32_rgb_stops(stops: &[(f32, [f32; 3])], h: &mut impl Hasher) {
    stops.len().hash(h);
    for (loc, rgb) in stops {
        canon_f32_bits(*loc).hash(h);
        hash_f32_slice(rgb, h);
    }
}

fn hash_gradient_source(src: &Option<GradientSource>, h: &mut impl Hasher) {
    if let Some(s) = src {
        true.hash(h);
        hash_f32_rgb_stops(&s.stops, h);
        s.midpoints.len().hash(h);
        hash_f32_slice(&s.midpoints, h);
        canon_f32_bits(s.smoothness).hash(h);
        s.method.hash(h);
    } else {
        false.hash(h);
    }
}

fn hash_lut_source(src: &Option<LutSource>, h: &mut impl Hasher) {
    if let Some(s) = src {
        true.hash(h);
        (s.format as u8).hash(h);
        s.bytes.len().hash(h);
        h.write(&s.bytes);
    } else {
        false.hash(h);
    }
}

fn hash_adjustment(adj: &Adjustment, h: &mut impl Hasher) {
    match adj {
        Adjustment::BrightnessContrast { brightness, contrast, legacy } => {
            0u8.hash(h);
            canon_f32_bits(*brightness).hash(h);
            canon_f32_bits(*contrast).hash(h);
            legacy.hash(h);
        }
        Adjustment::Levels { master, per_channel, space, black } => {
            1u8.hash(h);
            hash_levels_channel(master, h);
            for ch in per_channel {
                hash_levels_channel(ch, h);
            }
            (*space as u8).hash(h);
            hash_levels_channel(black, h);
        }
        Adjustment::Curves { master, per_channel, space, black, pencil } => {
            2u8.hash(h);
            hash_curve_points(master, h);
            for ch in per_channel {
                hash_curve_points(ch, h);
            }
            (*space as u8).hash(h);
            hash_curve_points(black, h);
            pencil.hash(h);
        }
        Adjustment::Exposure { exposure, offset, gamma } => {
            3u8.hash(h);
            canon_f32_bits(*exposure).hash(h);
            canon_f32_bits(*offset).hash(h);
            canon_f32_bits(*gamma).hash(h);
        }
        Adjustment::Vibrance { vibrance, saturation } => {
            4u8.hash(h);
            canon_f32_bits(*vibrance).hash(h);
            canon_f32_bits(*saturation).hash(h);
        }
        Adjustment::HueSaturation { hue, saturation, lightness, colorize, ranges } => {
            5u8.hash(h);
            canon_f32_bits(*hue).hash(h);
            canon_f32_bits(*saturation).hash(h);
            canon_f32_bits(*lightness).hash(h);
            colorize.hash(h);
            for r in ranges {
                hash_hue_range(r, h);
            }
        }
        Adjustment::ColorBalance { shadows, midtones, highlights, preserve_luminosity } => {
            6u8.hash(h);
            hash_f32_slice(shadows, h);
            hash_f32_slice(midtones, h);
            hash_f32_slice(highlights, h);
            preserve_luminosity.hash(h);
        }
        Adjustment::BlackWhite { weights, tint } => {
            7u8.hash(h);
            hash_f32_slice(weights, h);
            if let Some(t) = tint {
                true.hash(h);
                hash_f32_slice(t, h);
            } else {
                false.hash(h);
            }
        }
        Adjustment::PhotoFilter { color, density, preserve_luminosity } => {
            8u8.hash(h);
            hash_f32_slice(color, h);
            canon_f32_bits(*density).hash(h);
            preserve_luminosity.hash(h);
        }
        Adjustment::ChannelMixer { matrix, monochrome } => {
            9u8.hash(h);
            for row in matrix {
                hash_f32_slice(row, h);
            }
            monochrome.hash(h);
        }
        Adjustment::ColorLookup { name, lut, size, tetrahedral, dither, source } => {
            10u8.hash(h);
            name.hash(h);
            match lut.as_deref() {
                Some(vals) => {
                    true.hash(h);
                    vals.len().hash(h);
                    hash_f32_slice(vals, h);
                }
                None => false.hash(h),
            }
            size.hash(h);
            tetrahedral.hash(h);
            dither.hash(h);
            hash_lut_source(source, h);
        }
        Adjustment::Invert => 11u8.hash(h),
        Adjustment::Posterize { levels } => {
            12u8.hash(h);
            levels.hash(h);
        }
        Adjustment::Threshold { level } => {
            13u8.hash(h);
            canon_f32_bits(*level).hash(h);
        }
        Adjustment::GradientMap { stops, reverse, dither, source } => {
            14u8.hash(h);
            hash_f32_rgb_stops(stops, h);
            reverse.hash(h);
            dither.hash(h);
            hash_gradient_source(source, h);
        }
        Adjustment::SelectiveColor { relative, adjustments } => {
            15u8.hash(h);
            relative.hash(h);
            for row in adjustments {
                hash_f32_slice(row, h);
            }
        }
        Adjustment::Unsupported { psd_key, raw } => {
            16u8.hash(h);
            psd_key.hash(h);
            raw.len().hash(h);
            h.write(raw);
        }
    }
}

fn hash_layer_content_persistent(content: &LayerContent, tile_memo: &mut TileHashMemo, h: &mut impl Hasher) -> Option<()> {
    match content {
        LayerContent::Raster(s) => {
            0u8.hash(h);
            hash_surface_pixels(s, tile_memo, h)?;
        }
        LayerContent::Group(g) => {
            1u8.hash(h);
            g.children.len().hash(h);
            g.artboard.is_some().hash(h);
        }
        LayerContent::Adjustment(a) => {
            2u8.hash(h);
            hash_adjustment(a, h);
        }
        LayerContent::Fill(f) => {
            3u8.hash(h);
            hash_fill(f, h);
        }
        LayerContent::Text(t) => {
            4u8.hash(h);
            t.text.hash(h);
            t.font_family.hash(h);
            canon_f32_bits(t.size_pt).hash(h);
            hash_color(&t.color, h);
            if let Some(c) = &t.cache {
                true.hash(h);
                hash_surface_pixels(c, tile_memo, h)?;
            } else {
                false.hash(h);
            }
        }
        LayerContent::Shape(s) => {
            5u8.hash(h);
            hash_path(&s.path, h);
            canon_f32_bits(s.density).hash(h);
            canon_f32_bits(s.feather).hash(h);
            if let Some(c) = &s.cache {
                true.hash(h);
                hash_surface_pixels(c, tile_memo, h)?;
            } else {
                false.hash(h);
            }
        }
        LayerContent::Smart(s) => {
            6u8.hash(h);
            s.filters_enabled.hash(h);
            s.smart_filters.len().hash(h);
            for v in s.transform.m {
                canon_f64_bits(v).hash(h);
            }
            s.stack_mode.hash(h);
            match &s.source {
                photocraft_doc::SmartSource::Embedded { file_name, bytes } => {
                    0u8.hash(h);
                    file_name.hash(h);
                    bytes.len().hash(h);
                    h.write(bytes);
                }
                photocraft_doc::SmartSource::Linked { path } => {
                    1u8.hash(h);
                    path.hash(h);
                }
            }
            if let Some(c) = &s.cache {
                true.hash(h);
                hash_surface_pixels(c, tile_memo, h)?;
            } else {
                false.hash(h);
            }
        }
    }
    Some(())
}

// ---------------------------------------------------------------------------
// Native PersistentDiskCache implementation
// ---------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::{
        Arc, CACHE_FORMAT_VERSION, DocId, Document, HashMap, MAX_DISK_LIMIT_GB, MIN_DISK_LIMIT_GB, Path, PathBuf, PersistedEntryRecord, PersistentDiskStats,
        PersistentFrameKey, ProjectIndex, SPACE_RECHECK_BYTES, VolumeDiskBudget, doc_depth_string, doc_mode_string, measure_volume_disk_budget,
        normalize_doc_path_key, project_folder_name, sanitize_ascii_stem, volume_reserve_bytes,
    };
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Condvar, Mutex, mpsc};
    use std::time::{Duration, Instant};

    const MAX_PENDING_WRITE_BYTES: usize = 256 * 1024 * 1024;
    const HARD_PENDING_WRITE_BYTES: usize = 512 * 1024 * 1024;
    const INDEX_FLUSH_INTERVAL: Duration = Duration::from_secs(2);

    struct PersistentEntry {
        file_name: String,
        disk_bytes: u64,
        last_use: u64,
        opaque: bool,
    }

    struct AttachedProject {
        doc_path_norm: String,
        project_dir: PathBuf,
        is_imported: bool,
        managed_in_root: bool,
        manifest: ProjectIndex,
        entries: HashMap<PersistentFrameKey, PersistentEntry>,
        total_bytes: u64,
        dirty_index: bool,
        lru_dirty: bool,
        last_flush: Instant,
        epoch: u64,
    }

    struct UnattachedProject {
        project_dir: PathBuf,
        manifest: ProjectIndex,
        entries: HashMap<PersistentFrameKey, PersistentEntry>,
        total_bytes: u64,
        dirty_index: bool,
    }

    struct PersistentIndex {
        root_dir: PathBuf,
        requested_limit_gb: u32,
        budget: VolumeDiskBudget,
        tick: u64,
        bytes_written_since_space_check: u64,
        last_warning: Option<String>,
        warning_emitted: bool,
        attached: HashMap<DocId, AttachedProject>,
        unattached: HashMap<PathBuf, UnattachedProject>,
    }

    impl PersistentIndex {
        fn new(root_dir: PathBuf, requested_limit_gb: u32) -> Self {
            let mut this = Self {
                root_dir,
                requested_limit_gb: requested_limit_gb.clamp(MIN_DISK_LIMIT_GB, MAX_DISK_LIMIT_GB),
                budget: VolumeDiskBudget::default(),
                tick: 0,
                bytes_written_since_space_check: 0,
                last_warning: None,
                warning_emitted: false,
                attached: HashMap::new(),
                unattached: HashMap::new(),
            };
            this.scan_root_siblings();
            this.refresh_budget();
            this
        }

        fn managed_bytes(&self) -> u64 {
            let att: u64 = self
                .attached
                .values()
                .filter(|p| p.managed_in_root)
                .map(|p| p.total_bytes)
                .fold(0u64, u64::saturating_add);
            let unatt: u64 = self.unattached.values().map(|p| p.total_bytes).fold(0u64, u64::saturating_add);
            att.saturating_add(unatt)
        }

        fn total_bytes_and_len(&self) -> (u64, usize) {
            let mut bytes = 0u64;
            let mut count = 0usize;
            for p in self.attached.values() {
                bytes = bytes.saturating_add(p.total_bytes);
                count = count.saturating_add(p.entries.len());
            }
            for p in self.unattached.values() {
                bytes = bytes.saturating_add(p.total_bytes);
                count = count.saturating_add(p.entries.len());
            }
            (bytes, count)
        }

        fn refresh_budget(&mut self) -> VolumeDiskBudget {
            let existing = self.managed_bytes();
            self.budget = measure_volume_disk_budget(&self.root_dir, self.requested_limit_gb, existing);
            self.bytes_written_since_space_check = 0;
            self.budget
        }

        fn emit_warning(&mut self, msg: String) {
            if !self.warning_emitted {
                self.last_warning = Some(msg);
                self.warning_emitted = true;
            }
        }

        fn clear_warning_gate(&mut self) {
            self.warning_emitted = false;
        }

        fn scan_root_siblings(&mut self) {
            self.unattached.clear();
            let Ok(read_dir) = std::fs::read_dir(&self.root_dir) else { return };
            let attached_dirs: Vec<PathBuf> = self.attached.values().map(|p| p.project_dir.clone()).collect();
            for entry in read_dir.flatten() {
                let path = entry.path();
                if !path.is_dir() || attached_dirs.iter().any(|d| d == &path) {
                    continue;
                }
                if let Some((manifest, entries, total_bytes, dirty)) = load_project_index(&path, false) {
                    let max_use = entries.values().map(|e| e.last_use).max().unwrap_or(0);
                    self.tick = self.tick.max(max_use);
                    self.unattached.insert(
                        path.clone(),
                        UnattachedProject {
                            project_dir: path,
                            manifest,
                            entries,
                            total_bytes,
                            dirty_index: dirty,
                        },
                    );
                }
            }
        }

        fn evict_for_write(&mut self, incoming: u64) -> (Vec<PathBuf>, u64) {
            let limit = self.budget.effective_limit_bytes;
            let reserve = self.budget.total_bytes.map_or(0, volume_reserve_bytes);
            let managed = self.managed_bytes();
            let initial_over = managed.saturating_add(incoming) > limit;
            let initial_under = self
                .budget
                .free_bytes
                .is_some_and(|free| free < reserve.saturating_add(incoming));
            if !initial_over && !initial_under {
                return (Vec::new(), 0);
            }
            enum VictimKey {
                Attached(DocId, PersistentFrameKey),
                Unattached(PathBuf, PersistentFrameKey),
            }
            let mut candidates: Vec<(u64, u64, VictimKey)> = Vec::new();
            for (&doc_id, proj) in &self.attached {
                if !proj.managed_in_root {
                    continue;
                }
                for (&key, e) in &proj.entries {
                    candidates.push((e.last_use, e.disk_bytes, VictimKey::Attached(doc_id, key)));
                }
            }
            for (dir, proj) in &self.unattached {
                for (&key, e) in &proj.entries {
                    candidates.push((e.last_use, e.disk_bytes, VictimKey::Unattached(dir.clone(), key)));
                }
            }
            candidates.sort_unstable_by_key(|(last_use, _, _)| *last_use);
            let mut removed_paths = Vec::new();
            let mut freed = 0u64;
            let mut cur_managed = managed;
            for (_, _, victim) in candidates {
                let over_cap = cur_managed.saturating_add(incoming) > limit;
                let under_reserve = self
                    .budget
                    .free_bytes
                    .is_some_and(|free| free.saturating_add(freed) < reserve.saturating_add(incoming));
                if !over_cap && !under_reserve {
                    break;
                }
                match victim {
                    VictimKey::Attached(doc_id, key) => {
                        if let Some(proj) = self.attached.get_mut(&doc_id)
                            && let Some(e) = proj.entries.remove(&key)
                        {
                            proj.total_bytes = proj.total_bytes.saturating_sub(e.disk_bytes);
                            proj.dirty_index = true;
                            cur_managed = cur_managed.saturating_sub(e.disk_bytes);
                            freed = freed.saturating_add(e.disk_bytes);
                            removed_paths.push(proj.project_dir.join(e.file_name));
                        }
                    }
                    VictimKey::Unattached(dir, key) => {
                        if let Some(proj) = self.unattached.get_mut(&dir)
                            && let Some(e) = proj.entries.remove(&key)
                        {
                            proj.total_bytes = proj.total_bytes.saturating_sub(e.disk_bytes);
                            proj.dirty_index = true;
                            cur_managed = cur_managed.saturating_sub(e.disk_bytes);
                            freed = freed.saturating_add(e.disk_bytes);
                            removed_paths.push(proj.project_dir.join(e.file_name));
                        }
                    }
                }
            }
            (removed_paths, freed)
        }

        fn take_dirty_manifests(&mut self, force: bool) -> Vec<(PathBuf, ProjectIndex, bool)> {
            let now = Instant::now();
            let mut out = Vec::new();
            for proj in self.attached.values_mut() {
                let take = (proj.dirty_index && (force || now.duration_since(proj.last_flush) >= INDEX_FLUSH_INTERVAL))
                    || (force && proj.lru_dirty);
                if take {
                    let structural = proj.dirty_index;
                    proj.dirty_index = false;
                    proj.lru_dirty = false;
                    proj.last_flush = now;
                    out.push((proj.project_dir.clone(), build_manifest(&proj.manifest, &proj.entries), structural));
                }
            }
            for proj in self.unattached.values_mut() {
                if proj.dirty_index {
                    proj.dirty_index = false;
                    out.push((proj.project_dir.clone(), build_manifest(&proj.manifest, &proj.entries), true));
                }
            }
            out
        }

        fn detach_one(&mut self, doc_id: DocId) -> Option<(PathBuf, ProjectIndex, bool)> {
            let proj = self.attached.remove(&doc_id)?;
            let flush = (proj.dirty_index || proj.lru_dirty).then(|| {
                let structural = proj.dirty_index;
                (proj.project_dir.clone(), build_manifest(&proj.manifest, &proj.entries), structural)
            });
            if proj.managed_in_root && (!proj.entries.is_empty() || proj.project_dir.join("index.json").is_file()) {
                self.unattached.insert(
                    proj.project_dir.clone(),
                    UnattachedProject {
                        project_dir: proj.project_dir,
                        manifest: proj.manifest,
                        entries: proj.entries,
                        total_bytes: proj.total_bytes,
                        dirty_index: false,
                    },
                );
            }
            flush
        }
    }

    fn is_inside_root(path: &Path, root: &Path) -> bool {
        path.parent().is_some_and(|p| p == root) || path.starts_with(root)
    }

    fn entry_file_name(key: PersistentFrameKey) -> String {
        format!("{:016x}_{:016x}_{}x{}.pbc", key.0, key.1, key.2, key.3)
    }

    fn build_manifest(base: &ProjectIndex, entries: &HashMap<PersistentFrameKey, PersistentEntry>) -> ProjectIndex {
        let mut records: Vec<PersistedEntryRecord> = entries
            .iter()
            .map(|(&(stamp, disp_key, w, h), e)| PersistedEntryRecord {
                stamp,
                disp_key,
                w,
                h,
                file_name: e.file_name.clone(),
                disk_bytes: e.disk_bytes,
                last_use: e.last_use,
                opaque: e.opaque,
            })
            .collect();
        records.sort_unstable_by_key(|r| (r.stamp, r.disp_key, r.w, r.h));
        ProjectIndex {
            format_version: CACHE_FORMAT_VERSION,
            project_name: base.project_name.clone(),
            doc_path: base.doc_path.clone(),
            width: base.width,
            height: base.height,
            color_mode: base.color_mode.clone(),
            depth: base.depth.clone(),
            entries: records,
        }
    }

    fn write_manifest_atomic(dir: &Path, manifest: &ProjectIndex) -> std::io::Result<()> {
        let json = serde_json::to_vec(manifest).map_err(std::io::Error::other)?;
        std::fs::create_dir_all(dir)?;
        let tmp = dir.join("index.json.tmp");
        let dst = dir.join("index.json");
        std::fs::write(&tmp, json)?;
        let mut last_err = None;
        for attempt in 0..3 {
            match std::fs::rename(&tmp, &dst) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    last_err = Some(e);
                    if attempt < 2 {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        }
        let _ = std::fs::remove_file(&tmp);
        Err(last_err.unwrap_or_else(|| std::io::Error::other("manifest rename failed")))
    }

    fn flush_manifests_restoring_dirty(
        index: &Arc<Mutex<PersistentIndex>>,
        manifests: Vec<(PathBuf, ProjectIndex, bool)>,
    ) {
        for (dir, man, structural) in manifests {
            if write_manifest_atomic(&dir, &man).is_err() {
                let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                for proj in idx.attached.values_mut() {
                    if proj.project_dir == dir {
                        if structural {
                            proj.dirty_index = true;
                        } else {
                            proj.lru_dirty = true;
                        }
                    }
                }
                if let Some(proj) = idx.unattached.get_mut(&dir) {
                    proj.dirty_index = true;
                }
            }
        }
    }

    fn sweep_stale_tmp(dir: &Path) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for entry in rd.flatten() {
            let name = entry.file_name();
            if name.to_str().is_some_and(|n| n.ends_with(".pbc.tmp") || n == "index.json.tmp") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    type LoadedProjectIndex = (ProjectIndex, HashMap<PersistentFrameKey, PersistentEntry>, u64, bool);

    fn load_project_index(dir: &Path, sweep_tmp: bool) -> Option<LoadedProjectIndex> {
        if sweep_tmp {
            sweep_stale_tmp(dir);
        }
        let raw = std::fs::read_to_string(dir.join("index.json")).ok()?;
        let manifest: ProjectIndex = serde_json::from_str(&raw).ok()?;
        if manifest.format_version != CACHE_FORMAT_VERSION {
            return None;
        }
        let mut entries = HashMap::with_capacity(manifest.entries.len());
        let mut total_bytes = 0u64;
        let mut dirty = false;
        for rec in &manifest.entries {
            // Only accept plain file names inside the project folder.
            if rec.file_name.contains('/') || rec.file_name.contains('\\') || !rec.file_name.ends_with(".pbc") {
                dirty = true;
                continue;
            }
            let file_path = dir.join(&rec.file_name);
            if !file_path.is_file() {
                dirty = true;
                continue;
            }
            let key = (rec.stamp, rec.disp_key, rec.w, rec.h);
            total_bytes = total_bytes.saturating_add(rec.disk_bytes);
            entries.insert(
                key,
                PersistentEntry {
                    file_name: rec.file_name.clone(),
                    disk_bytes: rec.disk_bytes,
                    last_use: rec.last_use,
                    opaque: rec.opaque,
                },
            );
        }
        Some((manifest, entries, total_bytes, dirty))
    }

    fn delete_managed_project_dir(dir: &Path) {
        let index_path = dir.join("index.json");
        if let Ok(raw) = std::fs::read_to_string(&index_path)
            && let Ok(manifest) = serde_json::from_str::<ProjectIndex>(&raw)
        {
            for rec in manifest.entries {
                if !rec.file_name.contains('/') && !rec.file_name.contains('\\') && rec.file_name.ends_with(".pbc") {
                    let _ = std::fs::remove_file(dir.join(rec.file_name));
                }
            }
        }
        sweep_stale_tmp(dir);
        let _ = std::fs::remove_file(&index_path);
        let _ = std::fs::remove_dir(dir);
    }

    struct PendingWrite {
        doc_id: DocId,
        key: PersistentFrameKey,
        epoch: u64,
        premul: Vec<u8>,
        opaque: bool,
    }

    #[derive(Default)]
    struct PendingWriteQueue {
        entries: HashMap<(DocId, PersistentFrameKey), PendingWrite>,
        order: VecDeque<(DocId, PersistentFrameKey)>,
        total_bytes: usize,
    }

    impl PendingWriteQueue {
        fn pop_oldest(&mut self) -> Option<PendingWrite> {
            while let Some(k) = self.order.pop_front() {
                if let Some(e) = self.entries.remove(&k) {
                    self.total_bytes = self.total_bytes.saturating_sub(e.premul.len());
                    return Some(e);
                }
            }
            None
        }

        fn peek_front_clone(&mut self) -> Option<PendingWrite> {
            while let Some(&k) = self.order.front() {
                if let Some(e) = self.entries.get(&k) {
                    return Some(PendingWrite {
                        doc_id: e.doc_id,
                        key: e.key,
                        epoch: e.epoch,
                        premul: e.premul.clone(),
                        opaque: e.opaque,
                    });
                }
                self.order.pop_front();
            }
            None
        }

        fn remove_if_epoch(&mut self, doc_id: DocId, key: PersistentFrameKey, epoch: u64) {
            let map_key = (doc_id, key);
            if self.entries.get(&map_key).is_some_and(|e| e.epoch == epoch) {
                if let Some(removed) = self.entries.remove(&map_key) {
                    self.total_bytes = self.total_bytes.saturating_sub(removed.premul.len());
                }
                if self.order.front() == Some(&map_key) {
                    self.order.pop_front();
                } else if let Some(pos) = self.order.iter().position(|&k| k == map_key) {
                    self.order.remove(pos);
                }
            }
        }

        fn retain_doc(&mut self, keep: impl Fn(DocId) -> bool) {
            let mut freed = 0usize;
            self.entries.retain(|(d, _), e| {
                if keep(*d) {
                    true
                } else {
                    freed = freed.saturating_add(e.premul.len());
                    false
                }
            });
            self.total_bytes = self.total_bytes.saturating_sub(freed);
            self.order.retain(|(d, _)| keep(*d));
        }
    }

    enum CleanMsg {
        Files(Vec<PathBuf>),
    }

    type PrewarmKey = (DocId, PersistentFrameKey);
    type PrewarmResult = (u64, PrewarmKey, Vec<u8>, bool);

    fn abort_write_after_eviction(
        index: &Arc<Mutex<PersistentIndex>>,
        managed_in_root: bool,
        evicted_bytes: u64,
        had_evictions: bool,
        warning: String,
    ) {
        let dirty_err = {
            let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if managed_in_root && let Some(free) = idx.budget.free_bytes.as_mut() {
                *free = free.saturating_add(evicted_bytes);
            }
            idx.emit_warning(warning);
            if had_evictions { idx.take_dirty_manifests(false) } else { Vec::new() }
        };
        flush_manifests_restoring_dirty(index, dirty_err);
    }

    fn write_one_persistent_frame(index: &Arc<Mutex<PersistentIndex>>, msg: &PendingWrite) {
        use flate2::Compression;
        use flate2::write::DeflateEncoder;
        use std::io::Write;

        let recheck = {
            let idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(proj) = idx.attached.get(&msg.doc_id) else { return };
            if proj.epoch != msg.epoch {
                return;
            }
            if idx.bytes_written_since_space_check >= SPACE_RECHECK_BYTES || idx.budget.free_bytes.is_none() {
                Some((idx.root_dir.clone(), idx.requested_limit_gb, idx.managed_bytes()))
            } else {
                None
            }
        };
        if let Some((root_dir, req_gb, existing)) = recheck {
            let measured = measure_volume_disk_budget(&root_dir, req_gb, existing);
            let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.budget = measured;
            idx.bytes_written_since_space_check = 0;
        }

        let (project_dir, managed_in_root) = {
            let idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(proj) = idx.attached.get(&msg.doc_id) else { return };
            if proj.epoch != msg.epoch {
                return;
            }
            if proj.managed_in_root && idx.budget.effective_limit_bytes == 0 {
                drop(idx);
                let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                idx.emit_warning("Playback Cache: disk reserve reached; skipping persistent write".into());
                return;
            }
            (proj.project_dir.clone(), proj.managed_in_root)
        };

        let mut enc = DeflateEncoder::new(Vec::with_capacity(msg.premul.len() / 3 + 16), Compression::fast());
        if enc.write_all(&msg.premul).is_err() {
            return;
        }
        let Ok(compressed) = enc.finish() else { return };
        let total_len = (compressed.len() as u64).saturating_add(1);

        let (evicted_paths, evicted_bytes) = {
            let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if idx.attached.get(&msg.doc_id).is_none_or(|p| p.epoch != msg.epoch) {
                return;
            }
            if managed_in_root && total_len > idx.budget.effective_limit_bytes {
                idx.emit_warning("Playback Cache: frame exceeds effective disk cache limit".into());
                return;
            }
            let (evicted, freed) = if managed_in_root {
                idx.evict_for_write(total_len)
            } else {
                (Vec::new(), 0)
            };
            if managed_in_root {
                let reserve = idx.budget.total_bytes.map_or(0, volume_reserve_bytes);
                let still_low = idx
                    .budget
                    .free_bytes
                    .is_some_and(|free| free.saturating_add(freed) < reserve.saturating_add(total_len));
                let still_over = idx.managed_bytes().saturating_add(total_len) > idx.budget.effective_limit_bytes;
                if still_low || still_over {
                    if let Some(free) = idx.budget.free_bytes.as_mut() {
                        *free = free.saturating_add(freed);
                    }
                    let dirty = idx.take_dirty_manifests(false);
                    idx.emit_warning("Playback Cache: volume free-space safety reserve reached; pausing disk writes".into());
                    drop(idx);
                    for p in evicted {
                        let _ = std::fs::remove_file(p);
                    }
                    flush_manifests_restoring_dirty(index, dirty);
                    return;
                }
            }
            (evicted, freed)
        };

        let had_evictions = !evicted_paths.is_empty();
        for p in evicted_paths {
            let _ = std::fs::remove_file(p);
        }

        if let Err(e) = std::fs::create_dir_all(&project_dir) {
            abort_write_after_eviction(
                index,
                managed_in_root,
                evicted_bytes,
                had_evictions,
                format!("Playback Cache: cannot create cache folder ({e})"),
            );
            return;
        }
        let file_name = entry_file_name(msg.key);
        let final_path = project_dir.join(&file_name);
        let tmp_path = project_dir.join(format!("{file_name}.tmp"));
        let write_res = std::fs::File::create(&tmp_path).and_then(|mut f| {
            f.write_all(&[u8::from(msg.opaque)])?;
            f.write_all(&compressed)
        });
        if let Err(e) = write_res {
            let _ = std::fs::remove_file(&tmp_path);
            abort_write_after_eviction(
                index,
                managed_in_root,
                evicted_bytes,
                had_evictions,
                format!("Playback Cache: disk write failed ({e})"),
            );
            return;
        }

        let dirty_after = {
            let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if idx.attached.get(&msg.doc_id).is_none_or(|p| p.epoch != msg.epoch) {
                let _ = std::fs::remove_file(&tmp_path);
                if managed_in_root && let Some(free) = idx.budget.free_bytes.as_mut() {
                    *free = free.saturating_add(evicted_bytes);
                }
                if had_evictions { idx.take_dirty_manifests(false) } else { Vec::new() }
            } else if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
                let _ = std::fs::remove_file(&tmp_path);
                if managed_in_root && let Some(free) = idx.budget.free_bytes.as_mut() {
                    *free = free.saturating_add(evicted_bytes);
                }
                idx.emit_warning(format!("Playback Cache: disk commit failed ({e})"));
                if had_evictions { idx.take_dirty_manifests(false) } else { Vec::new() }
            } else {
                idx.clear_warning_gate();
                idx.bytes_written_since_space_check = idx.bytes_written_since_space_check.saturating_add(total_len);
                if managed_in_root && let Some(free) = idx.budget.free_bytes.as_mut() {
                    *free = free.saturating_add(evicted_bytes).saturating_sub(total_len);
                }
                idx.tick = idx.tick.saturating_add(1);
                let now_tick = idx.tick;
                if let Some(proj) = idx.attached.get_mut(&msg.doc_id) {
                    if let Some(prev) = proj.entries.remove(&msg.key) {
                        proj.total_bytes = proj.total_bytes.saturating_sub(prev.disk_bytes);
                    }
                    proj.total_bytes = proj.total_bytes.saturating_add(total_len);
                    proj.entries.insert(
                        msg.key,
                        PersistentEntry {
                            file_name,
                            disk_bytes: total_len,
                            last_use: now_tick,
                            opaque: msg.opaque,
                        },
                    );
                    proj.dirty_index = true;
                }
                idx.take_dirty_manifests(false)
            }
        };
        flush_manifests_restoring_dirty(index, dirty_after);
    }

    fn read_compressed_file(path: &Path, expected_len: usize) -> Option<(Vec<u8>, bool)> {
        use flate2::read::DeflateDecoder;
        use std::io::Read;

        let raw = std::fs::read(path).ok()?;
        let (&flag, payload) = raw.split_first()?;
        let mut dec = DeflateDecoder::new(payload);
        let mut out = Vec::with_capacity(expected_len);
        dec.read_to_end(&mut out).ok()?;
        (out.len() == expected_len).then_some((out, flag != 0))
    }

    type LoadedPersistent = (u64, Vec<u8>, bool);

    fn load_persistent_entry(
        index: &Arc<Mutex<PersistentIndex>>,
        pending: &Arc<(Mutex<PendingWriteQueue>, Condvar)>,
        doc_id: DocId,
        key: PersistentFrameKey,
    ) -> Result<LoadedPersistent, Option<PathBuf>> {
        {
            let p = pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = p.entries.get(&(doc_id, key)) {
                return Ok((entry.epoch, entry.premul.clone(), entry.opaque));
            }
        }
        let expected_len = usize::try_from(key.2)
            .ok()
            .and_then(|w| usize::try_from(key.3).ok().and_then(|h| w.checked_mul(h)?.checked_mul(4)))
            .ok_or(None)?;
        let (path, epoch) = {
            let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.tick = idx.tick.saturating_add(1);
            let now_tick = idx.tick;
            let Some(proj) = idx.attached.get_mut(&doc_id) else {
                return Err(None);
            };
            let epoch = proj.epoch;
            let Some(entry) = proj.entries.get_mut(&key) else {
                return Err(None);
            };
            entry.last_use = now_tick;
            proj.lru_dirty = true;
            (proj.project_dir.join(&entry.file_name), epoch)
        };
        if let Some((bytes, opaque)) = read_compressed_file(&path, expected_len) {
            return Ok((epoch, bytes, opaque));
        }
        let mut idx = index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(proj) = idx.attached.get_mut(&doc_id)
            && proj.epoch == epoch
            && let Some(removed) = proj.entries.remove(&key)
        {
            proj.total_bytes = proj.total_bytes.saturating_sub(removed.disk_bytes);
            proj.dirty_index = true;
        }
        Err(Some(path))
    }

    pub(crate) struct PersistentDiskCache {
        index: Arc<Mutex<PersistentIndex>>,
        write_pending: Arc<(Mutex<PendingWriteQueue>, Condvar)>,
        write_stop: Arc<AtomicBool>,
        write_worker: Option<std::thread::JoinHandle<()>>,
        clean_tx: Option<mpsc::Sender<CleanMsg>>,
        clean_worker: Option<std::thread::JoinHandle<()>>,
        read_req: Arc<(Mutex<VecDeque<PrewarmKey>>, Condvar)>,
        read_stop: Arc<AtomicBool>,
        read_rx: Option<mpsc::Receiver<PrewarmResult>>,
        read_worker: Option<std::thread::JoinHandle<()>>,
    }

    impl PersistentDiskCache {
        pub(crate) fn new(root_dir: PathBuf, requested_limit_gb: u32) -> Self {
            Self {
                index: Arc::new(Mutex::new(PersistentIndex::new(root_dir, requested_limit_gb))),
                write_pending: Arc::new((Mutex::new(PendingWriteQueue::default()), Condvar::new())),
                write_stop: Arc::new(AtomicBool::new(false)),
                write_worker: None,
                clean_tx: None,
                clean_worker: None,
                read_req: Arc::new((Mutex::new(VecDeque::new()), Condvar::new())),
                read_stop: Arc::new(AtomicBool::new(false)),
                read_rx: None,
                read_worker: None,
            }
        }

        pub(crate) fn root_dir(&self) -> PathBuf {
            self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).root_dir.clone()
        }

        pub(crate) fn requested_limit_gb(&self) -> u32 {
            self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).requested_limit_gb
        }

        pub(crate) fn budget(&self) -> VolumeDiskBudget {
            self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).budget
        }

        pub(crate) fn set_requested_limit_gb(&mut self, gb: u32) -> VolumeDiskBudget {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.requested_limit_gb = gb.clamp(MIN_DISK_LIMIT_GB, MAX_DISK_LIMIT_GB);
            idx.clear_warning_gate();
            idx.refresh_budget()
        }

        pub(crate) fn set_root_dir(&mut self, root_dir: PathBuf) -> VolumeDiskBudget {
            self.flush_all();
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.root_dir = root_dir.clone();
            idx.clear_warning_gate();
            for proj in idx.attached.values_mut() {
                if !proj.is_imported {
                    proj.managed_in_root = is_inside_root(&proj.project_dir, &root_dir);
                }
            }
            idx.scan_root_siblings();
            idx.refresh_budget()
        }

        pub(crate) fn attach_doc(&mut self, doc_id: DocId, doc: &Document, doc_path: &str, imported_folder: Option<&Path>) -> bool {
            let doc_path_norm = normalize_doc_path_key(doc_path);
            let is_imported = imported_folder.is_some();
            let mode = doc_mode_string(doc);
            let depth = doc_depth_string(doc);
            let (project_dir, root_dir, flush_prev) = {
                let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let target_dir = match imported_folder {
                    Some(p) => p.to_path_buf(),
                    None => idx.root_dir.join(project_folder_name(doc_path)),
                };
                if let Some(existing) = idx.attached.get(&doc_id)
                    && existing.doc_path_norm == doc_path_norm
                    && existing.project_dir == target_dir
                    && existing.is_imported == is_imported
                    && existing.manifest.width == doc.size.width
                    && existing.manifest.height == doc.size.height
                    && existing.manifest.color_mode == mode
                    && existing.manifest.depth == depth
                {
                    return true;
                }
                let flush_prev = idx.detach_one(doc_id);
                (target_dir, idx.root_dir.clone(), flush_prev)
            };
            if let Some(prev) = flush_prev {
                flush_manifests_restoring_dirty(&self.index, vec![prev]);
            }
            self.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain_doc(|d| d != doc_id);
            self.read_req.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|(d, _)| *d != doc_id);

            let raw_loaded = load_project_index(&project_dir, !is_imported);
            let matches_doc = |man: &ProjectIndex| {
                man.width == doc.size.width && man.height == doc.size.height && man.color_mode == mode && man.depth == depth
            };
            let (manifest, entries, total_bytes, dirty_index) = match raw_loaded {
                Some((man, entries, total_bytes, dirty)) if matches_doc(&man) => {
                    if is_imported {
                        sweep_stale_tmp(&project_dir);
                    }
                    (man, entries, total_bytes, dirty)
                }
                other => {
                    if is_imported {
                        return false;
                    }
                    let had_stale = other.is_some();
                    if had_stale {
                        delete_managed_project_dir(&project_dir);
                    }
                    (
                        ProjectIndex {
                            format_version: CACHE_FORMAT_VERSION,
                            project_name: sanitize_ascii_stem(doc_path),
                            doc_path: doc_path.to_string(),
                            width: doc.size.width,
                            height: doc.size.height,
                            color_mode: mode,
                            depth,
                            entries: Vec::new(),
                        },
                        HashMap::new(),
                        0,
                        had_stale,
                    )
                }
            };
            let managed_in_root = !is_imported || is_inside_root(&project_dir, &root_dir);
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.unattached.remove(&project_dir);
            let max_use = entries.values().map(|e| e.last_use).max().unwrap_or(0);
            idx.tick = idx.tick.max(max_use).saturating_add(1);
            let epoch = idx.tick;
            let last_flush = if entries.is_empty() {
                Instant::now().checked_sub(INDEX_FLUSH_INTERVAL).unwrap_or_else(Instant::now)
            } else {
                Instant::now()
            };
            idx.attached.insert(
                doc_id,
                AttachedProject {
                    doc_path_norm,
                    project_dir,
                    is_imported,
                    managed_in_root,
                    manifest,
                    entries,
                    total_bytes,
                    dirty_index,
                    lru_dirty: false,
                    last_flush,
                    epoch,
                },
            );
            idx.refresh_budget();
            true
        }

        pub(crate) fn detach_closed_docs(&mut self, keep: &impl Fn(DocId) -> bool) {
            let to_flush: Vec<(PathBuf, ProjectIndex, bool)> = {
                let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let closed: Vec<DocId> = idx.attached.keys().copied().filter(|&d| !keep(d)).collect();
                closed.into_iter().filter_map(|d| idx.detach_one(d)).collect()
            };
            self.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain_doc(keep);
            self.read_req.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|(d, _)| keep(*d));
            flush_manifests_restoring_dirty(&self.index, to_flush);
        }

        pub(crate) fn doc_has_entries(&self, doc_id: DocId) -> bool {
            if self
                .write_pending
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entries
                .keys()
                .any(|&(d, _)| d == doc_id)
            {
                return true;
            }
            self.index
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .attached
                .get(&doc_id)
                .is_some_and(|p| !p.entries.is_empty())
        }

        pub(crate) fn has_external_imported_attached(&self) -> bool {
            self.index
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .attached
                .values()
                .any(|p| !p.managed_in_root)
        }

        pub(crate) fn is_doc_attached(&self, doc_id: DocId) -> bool {
            self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).attached.contains_key(&doc_id)
        }

        pub(crate) fn contains(&self, doc_id: DocId, key: PersistentFrameKey) -> bool {
            if self
                .write_pending
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .entries
                .contains_key(&(doc_id, key))
            {
                return true;
            }
            self.index
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .attached
                .get(&doc_id)
                .is_some_and(|p| p.entries.contains_key(&key))
        }

        pub(crate) fn load(&mut self, doc_id: DocId, key: PersistentFrameKey) -> Option<(Vec<u8>, bool)> {
            match load_persistent_entry(&self.index, &self.write_pending, doc_id, key) {
                Ok((_, bytes, opaque)) => Some((bytes, opaque)),
                Err(Some(bad_path)) => {
                    self.dispatch_clean(vec![bad_path]);
                    None
                }
                Err(None) => None,
            }
        }

        pub(crate) fn write_frame(&mut self, doc_id: DocId, key: PersistentFrameKey, premul: Vec<u8>, opaque: bool) {
            let epoch = {
                let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let next_tick = idx.tick.saturating_add(1);
                let Some(proj) = idx.attached.get_mut(&doc_id) else { return };
                if let Some(entry) = proj.entries.get_mut(&key) {
                    entry.last_use = next_tick;
                    proj.lru_dirty = true;
                    idx.tick = next_tick;
                    return;
                }
                proj.epoch
            };
            let incoming = premul.len();
            if incoming == 0 || incoming > HARD_PENDING_WRITE_BYTES || !self.ensure_write_worker() {
                return;
            }
            let (lock, cvar) = &*self.write_pending;
            let mut q = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let map_key = (doc_id, key);
            if q.entries.contains_key(&map_key) {
                return;
            }
            while q.total_bytes.saturating_add(incoming) > HARD_PENDING_WRITE_BYTES {
                if q.pop_oldest().is_none() {
                    break;
                }
            }
            q.total_bytes = q.total_bytes.saturating_add(incoming);
            q.order.push_back(map_key);
            q.entries.insert(map_key, PendingWrite { doc_id, key, epoch, premul, opaque });
            cvar.notify_one();
        }

        pub(crate) fn is_busy(&self) -> bool {
            self.write_pending
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .total_bytes
                >= MAX_PENDING_WRITE_BYTES
        }

        #[cfg(test)]
        pub(crate) fn pending_write_len(&self) -> usize {
            self.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entries.len()
        }

        #[cfg(test)]
        pub(crate) fn backdate_last_flush_for_test(&mut self, doc_id: DocId) {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(proj) = idx.attached.get_mut(&doc_id) {
                proj.last_flush = Instant::now() - INDEX_FLUSH_INTERVAL - Duration::from_secs(1);
            }
        }

        #[cfg(test)]
        pub(crate) fn set_effective_limit_bytes_for_test(&mut self, limit_bytes: u64) {
            let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            idx.budget.effective_limit_bytes = limit_bytes;
            idx.budget.free_bytes = Some(100 * super::GIB);
            idx.budget.total_bytes = Some(100 * super::GIB);
            idx.bytes_written_since_space_check = 0;
        }

        pub(crate) fn enqueue_prewarm(&mut self, items: Vec<(DocId, PersistentFrameKey)>) {
            if items.is_empty() {
                return;
            }
            self.ensure_read_worker();
            if self.read_worker.is_none() {
                return;
            }
            let (lock, cvar) = &*self.read_req;
            let mut q = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            q.clear();
            for item in items.into_iter().take(16) {
                q.push_back(item);
            }
            cvar.notify_one();
        }

        pub(crate) fn drain_prewarmed(&mut self) -> Vec<(PrewarmKey, Vec<u8>, bool)> {
            let Some(rx) = self.read_rx.as_ref() else {
                return Vec::new();
            };
            let mut out = Vec::new();
            while let Ok((epoch, (doc_id, key), bytes, opaque)) = rx.try_recv() {
                let ok = self
                    .index
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .attached
                    .get(&doc_id)
                    .is_some_and(|p| p.epoch == epoch);
                if ok {
                    out.push(((doc_id, key), bytes, opaque));
                }
            }
            out
        }

        pub(crate) fn clear_doc(&mut self, doc_id: DocId) {
            self.read_req.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain(|(d, _)| *d != doc_id);
            self.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).retain_doc(|d| d != doc_id);
            let dir_to_clear = {
                let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                idx.tick = idx.tick.saturating_add(1);
                let new_epoch = idx.tick;
                let Some(proj) = idx.attached.get_mut(&doc_id) else { return };
                proj.epoch = new_epoch;
                proj.entries.clear();
                proj.total_bytes = 0;
                proj.dirty_index = false;
                proj.lru_dirty = false;
                let dir = proj.project_dir.clone();
                idx.clear_warning_gate();
                idx.refresh_budget();
                dir
            };
            delete_managed_project_dir(&dir_to_clear);
        }

        pub(crate) fn purge_all(&mut self) {
            let (root_dir, attached_dirs, managed_ids) = {
                let mut idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                idx.tick = idx.tick.saturating_add(1);
                let mut next_gen = idx.tick;
                let mut dirs = Vec::new();
                let mut managed_ids = std::collections::HashSet::new();
                for (&doc_id, proj) in &mut idx.attached {
                    if proj.managed_in_root {
                        next_gen = next_gen.saturating_add(1);
                        proj.epoch = next_gen;
                        proj.entries.clear();
                        proj.total_bytes = 0;
                        proj.dirty_index = false;
                        proj.lru_dirty = false;
                        dirs.push(proj.project_dir.clone());
                        managed_ids.insert(doc_id);
                    }
                }
                idx.tick = next_gen;
                idx.unattached.clear();
                idx.clear_warning_gate();
                (idx.root_dir.clone(), dirs, managed_ids)
            };
            self.read_req
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|(d, _)| !managed_ids.contains(d));
            self.write_pending
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain_doc(|d| !managed_ids.contains(&d));
            if let Ok(rd) = std::fs::read_dir(&root_dir) {
                for entry in rd.flatten() {
                    let path = entry.path();
                    if path.is_dir() && path.join("index.json").is_file() {
                        delete_managed_project_dir(&path);
                    }
                }
            }
            for dir in attached_dirs {
                if dir.join("index.json").is_file() {
                    delete_managed_project_dir(&dir);
                }
            }
            self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).refresh_budget();
        }

        pub(crate) fn flush_all(&mut self) {
            let dirty = self
                .index
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take_dirty_manifests(true);
            flush_manifests_restoring_dirty(&self.index, dirty);
        }

        pub(crate) fn stats(&self, active_doc_id: Option<DocId>) -> PersistentDiskStats {
            let idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let (mut total_bytes, mut total_frames) = idx.total_bytes_and_len();
            let (mut active_project_bytes, mut active_project_frames) = active_doc_id
                .and_then(|id| idx.attached.get(&id))
                .map_or((0, 0), |p| (p.total_bytes, p.entries.len()));
            let pending = self.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for ((doc_id, key), e) in &pending.entries {
                let already = idx.attached.get(doc_id).is_some_and(|p| p.entries.contains_key(key));
                if !already {
                    let bytes = e.premul.len() as u64;
                    total_bytes = total_bytes.saturating_add(bytes);
                    total_frames = total_frames.saturating_add(1);
                    if active_doc_id == Some(*doc_id) {
                        active_project_bytes = active_project_bytes.saturating_add(bytes);
                        active_project_frames = active_project_frames.saturating_add(1);
                    }
                }
            }
            PersistentDiskStats {
                active_project_bytes,
                active_project_frames,
                total_bytes,
                total_frames,
                budget: idx.budget,
            }
        }

        pub(crate) fn total_bytes_and_len(&self) -> (u64, usize) {
            let idx = self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let (mut bytes, mut count) = idx.total_bytes_and_len();
            let pending = self.write_pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            for ((doc_id, key), e) in &pending.entries {
                let already = idx.attached.get(doc_id).is_some_and(|p| p.entries.contains_key(key));
                if !already {
                    bytes = bytes.saturating_add(e.premul.len() as u64);
                    count = count.saturating_add(1);
                }
            }
            (bytes, count)
        }

        pub(crate) fn take_warning(&mut self) -> Option<String> {
            self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner).last_warning.take()
        }

        fn ensure_write_worker(&mut self) -> bool {
            if self.write_worker.is_some() {
                return true;
            }
            let idx = self.index.clone();
            let pending = self.write_pending.clone();
            let stop = self.write_stop.clone();
            let handle = std::thread::Builder::new().name("pc-pb-persist-write".into()).spawn(move || {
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
                            let (next_q, _) = cvar
                                .wait_timeout(q, Duration::from_millis(500))
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            q = next_q;
                            if q.entries.is_empty() {
                                drop(q);
                                let dirty = idx.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take_dirty_manifests(false);
                                flush_manifests_restoring_dirty(&idx, dirty);
                                q = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            }
                        }
                    };
                    let (doc_id, key, epoch) = (msg.doc_id, msg.key, msg.epoch);
                    write_one_persistent_frame(&idx, &msg);
                    let mut q = pending.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.remove_if_epoch(doc_id, key, epoch);
                }
            });
            match handle {
                Ok(h) => {
                    self.write_worker = Some(h);
                    true
                }
                Err(_) => false,
            }
        }

        fn ensure_clean_worker(&mut self) -> Option<&mpsc::Sender<CleanMsg>> {
            if self.clean_tx.is_none() {
                let (tx, rx) = mpsc::channel::<CleanMsg>();
                let handle = std::thread::Builder::new().name("pc-pb-persist-clean".into()).spawn(move || {
                    while let Ok(CleanMsg::Files(paths)) = rx.recv() {
                        for p in paths {
                            let _ = std::fs::remove_file(p);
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

        fn dispatch_clean(&mut self, paths: Vec<PathBuf>) {
            if paths.is_empty() {
                return;
            }
            if let Some(tx) = self.ensure_clean_worker() {
                let _ = tx.send(CleanMsg::Files(paths));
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
            let spawned = std::thread::Builder::new().name("pc-pb-persist-read".into()).spawn(move || {
                loop {
                    let next = {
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
                    let Some((doc_id, key)) = next else { continue };
                    match load_persistent_entry(&idx, &pending, doc_id, key) {
                        Ok((epoch, bytes, opaque)) => {
                            if tx.send((epoch, (doc_id, key), bytes, opaque)).is_err() {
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
    }

    impl Drop for PersistentDiskCache {
        fn drop(&mut self) {
            self.write_stop.store(true, Ordering::Release);
            self.write_pending.1.notify_all();
            if let Some(worker) = self.write_worker.take() {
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
            // Flush committed index.json manifests atomically while preserving all cached files.
            self.flush_all();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::PersistentDiskCache;

#[cfg(test)]
mod tests {
    use super::{
        Document, GIB, Layer, LinkedFileMetaMemo, PersistentDiskCache, PersistentFrameKey, Surface, TileHashMemo, VideoData,
        compute_volume_disk_budget, persistent_content_stamp, project_folder_name, validate_import_folder,
    };
    use photocraft_doc::{AnimFxWave, ColorMode, LayerAnimFx, PixelFormat, SampleType, Size, Timeline};

    #[test]
    fn volume_disk_budget_enforces_10gb_or_10pct_reserve_and_adds_existing_cache() {
        let a = compute_volume_disk_budget(60, 0, Some((35 * GIB, 500 * GIB)));
        assert_eq!(a.max_allowed_gb, 25);
        assert_eq!(a.effective_limit_bytes, 25 * GIB);

        let b = compute_volume_disk_budget(60, 5 * GIB, Some((35 * GIB, 500 * GIB)));
        assert_eq!(b.max_allowed_gb, 30);
        assert_eq!(b.effective_limit_bytes, 30 * GIB);

        let c = compute_volume_disk_budget(60, 0, Some((20 * GIB, 60 * GIB)));
        assert_eq!(c.max_allowed_gb, 14);
        assert_eq!(c.effective_limit_bytes, 14 * GIB);

        let d = compute_volume_disk_budget(100, 0, Some((300 * GIB, 500 * GIB)));
        assert_eq!(d.max_allowed_gb, 100);
        assert_eq!(d.effective_limit_bytes, 100 * GIB);
    }

    fn make_test_anim_doc(name: &str) -> Document {
        let mut doc = Document::new(name, Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
        let mut s0 = Surface::new(PixelFormat::RGBA8);
        s0.write_pixel(0, 0, &[1.0, 0.0, 0.0, 1.0]);
        let mut s1 = Surface::new(PixelFormat::RGBA8);
        s1.write_pixel(1, 1, &[0.0, 1.0, 0.0, 1.0]);
        let mut layer = Layer::raster("Anim", PixelFormat::RGBA8);
        layer.video = Some(VideoData::new(vec![s0, s1], 24.0));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        doc.layers.push(layer);
        doc
    }

    #[test]
    fn persistent_content_stamp_is_stable_across_reopened_doc_ids_and_invalidates_on_edit() {
        let d1 = make_test_anim_doc("shot_a");
        let mut d2 = make_test_anim_doc("shot_a");
        assert_ne!(d1.id, d2.id);
        assert_ne!(d1.layers[0].id, d2.layers[0].id);

        let mut tm1 = TileHashMemo::default();
        let mut lm1 = LinkedFileMetaMemo::default();
        let mut tm2 = TileHashMemo::default();
        let mut lm2 = LinkedFileMetaMemo::default();

        let s1_f0 = persistent_content_stamp(&d1, 0, &mut tm1, &mut lm1).expect("d1 f0");
        let s2_f0 = persistent_content_stamp(&d2, 0, &mut tm2, &mut lm2).expect("d2 f0");
        let s1_f1 = persistent_content_stamp(&d1, 1, &mut tm1, &mut lm1).expect("d1 f1");
        let s2_f1 = persistent_content_stamp(&d2, 1, &mut tm2, &mut lm2).expect("d2 f1");
        assert_eq!(s1_f0, s2_f0);
        assert_eq!(s1_f1, s2_f1);
        assert_ne!(s1_f0, s1_f1);

        d2.layers[0].video.as_mut().expect("video").cels[2].surface.write_pixel(2, 2, &[0.0, 0.0, 1.0, 1.0]);
        let s2_f0_after = persistent_content_stamp(&d2, 0, &mut tm2, &mut lm2).expect("d2 f0 after");
        let s2_f1_after = persistent_content_stamp(&d2, 1, &mut tm2, &mut lm2).expect("d2 f1 after");
        assert_eq!(s2_f0_after, s1_f0);
        assert_ne!(s2_f1_after, s1_f1);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn persistent_disk_cache_survives_drop_reopen_import_and_active_doc_clear() {
        let root = tempfile::tempdir().expect("tempdir");
        let unmanaged_file = root.path().join("keep_me.txt");
        std::fs::write(&unmanaged_file, b"user data").expect("write unmanaged");

        let doc_a = make_test_anim_doc("proj_a");
        let doc_b = make_test_anim_doc("proj_b");
        let path_a = root.path().join("proj_a.pcraft").to_string_lossy().into_owned();
        let path_b = root.path().join("proj_b.pcraft").to_string_lossy().into_owned();
        let key_a: PersistentFrameKey = (101, 1, 4, 4);
        let key_b: PersistentFrameKey = (202, 1, 4, 4);
        let bytes_a: Vec<u8> = (0u8..64).collect();
        let bytes_b: Vec<u8> = (64u8..128).collect();

        {
            let mut cache = PersistentDiskCache::new(root.path().to_path_buf(), 8);
            assert!(cache.attach_doc(doc_a.id, &doc_a, &path_a, None));
            assert!(cache.attach_doc(doc_b.id, &doc_b, &path_b, None));
            cache.write_frame(doc_a.id, key_a, bytes_a.clone(), true);
            cache.write_frame(doc_b.id, key_b, bytes_b.clone(), false);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while cache.pending_write_len() > 0 && std::time::Instant::now() < deadline {
                std::thread::yield_now();
            }
            assert_eq!(cache.pending_write_len(), 0);
        }

        // Reopen with brand-new DocIds and verify instant disk hits without re-rendering.
        let doc_a2 = make_test_anim_doc("proj_a");
        let doc_b2 = make_test_anim_doc("proj_b");
        assert_ne!(doc_a.id, doc_a2.id);
        assert_ne!(doc_b.id, doc_b2.id);

        let mut reopened = PersistentDiskCache::new(root.path().to_path_buf(), 8);
        assert!(reopened.attach_doc(doc_a2.id, &doc_a2, &path_a, None));
        assert!(reopened.attach_doc(doc_b2.id, &doc_b2, &path_b, None));
        assert!(reopened.contains(doc_a2.id, key_a));
        assert!(reopened.contains(doc_b2.id, key_b));
        assert_eq!(reopened.load(doc_a2.id, key_a), Some((bytes_a, true)));
        assert_eq!(reopened.load(doc_b2.id, key_b), Some((bytes_b.clone(), false)));

        // Clearing active project A removes A only and keeps B intact.
        reopened.clear_doc(doc_a2.id);
        assert!(!reopened.contains(doc_a2.id, key_a));
        assert!(reopened.contains(doc_b2.id, key_b));
        drop(reopened);

        // Relocate B's folder and validate import matching + rejection on mismatch.
        let orig_b_dir = root.path().join(project_folder_name(&path_b));
        let moved_b_dir = root.path().join("relocated_b");
        std::fs::rename(&orig_b_dir, &moved_b_dir).expect("rename b");

        let ok = validate_import_folder(&moved_b_dir, &doc_b2).expect("matching import");
        assert_eq!(ok.entry_count, 1);

        let wrong_size = Document::new("proj_b", Size::new(16, 8), ColorMode::Rgb, SampleType::U8);
        assert!(validate_import_folder(&moved_b_dir, &wrong_size).is_err());

        let wrong_depth = Document::new("proj_b", Size::new(8, 8), ColorMode::Rgb, SampleType::U16);
        assert!(validate_import_folder(&moved_b_dir, &wrong_depth).is_err());

        // Linking relocated folder hits B in place; purge_all removes managed folders only.
        let mut after_move = PersistentDiskCache::new(root.path().to_path_buf(), 8);
        assert!(after_move.attach_doc(doc_b2.id, &doc_b2, &path_b, Some(&moved_b_dir)));
        assert_eq!(after_move.load(doc_b2.id, key_b), Some((bytes_b, false)));
        after_move.purge_all();
        assert!(!moved_b_dir.exists());
        assert!(unmanaged_file.exists(), "purge_all must never delete unmanaged files");
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait_pending_writes(cache: &PersistentDiskCache) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while cache.pending_write_len() > 0 && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(cache.pending_write_len(), 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn pseudo_random_bytes(seed: u32, len: usize) -> Vec<u8> {
        let mut s = seed.wrapping_mul(0x9e37_79b9).wrapping_add(1);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 24) as u8
            })
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn persistent_read_does_not_dirty_manifest_on_ui_and_eviction_handles_shrink_cleanly() {
        let root = tempfile::tempdir().expect("tempdir");
        let doc = make_test_anim_doc("lru_evict");
        let doc_path = root.path().join("lru_evict.pcraft").to_string_lossy().into_owned();
        let proj_dir = root.path().join(project_folder_name(&doc_path));
        let index_path = proj_dir.join("index.json");

        let k0: PersistentFrameKey = (10, 1, 16, 16);
        let k1: PersistentFrameKey = (11, 1, 16, 16);
        let k2: PersistentFrameKey = (12, 1, 16, 16);
        let k3: PersistentFrameKey = (13, 1, 16, 16);
        let b0 = pseudo_random_bytes(1, 1024);
        let b1 = pseudo_random_bytes(2, 1024);
        let b2 = pseudo_random_bytes(3, 1024);
        let b3 = pseudo_random_bytes(4, 1024);

        let mut cache = PersistentDiskCache::new(root.path().to_path_buf(), 8);
        assert!(cache.attach_doc(doc.id, &doc, &doc_path, None));
        cache.write_frame(doc.id, k0, b0.clone(), true);
        cache.write_frame(doc.id, k1, b1, true);
        cache.write_frame(doc.id, k2, b2, true);
        wait_pending_writes(&cache);
        cache.flush_all();

        let raw_before = std::fs::read_to_string(&index_path).expect("read index before");
        // Read k0 so its LRU tick becomes newer than k1 and k2 without dirtying structural manifest.
        assert_eq!(cache.load(doc.id, k0), Some((b0, true)));
        cache.backdate_last_flush_for_test(doc.id);
        let _ = cache.drain_prewarmed();
        let raw_after_read = std::fs::read_to_string(&index_path).expect("read index after drain");
        assert_eq!(raw_after_read, raw_before, "drain_prewarmed must never rewrite index.json on read touches");

        // Shrink effective limit so only 2 of the ~1030-byte compressed frames fit, then write k3.
        let man_before: super::ProjectIndex = serde_json::from_str(&raw_before).expect("parse index");
        let max_entry_bytes = man_before.entries.iter().map(|e| e.disk_bytes).max().unwrap_or(1030);
        cache.set_requested_limit_gb(1);
        cache.set_effective_limit_bytes_for_test(max_entry_bytes.saturating_mul(2).saturating_add(64));
        cache.write_frame(doc.id, k3, b3, true);
        wait_pending_writes(&cache);

        // Oldest entries (k1, k2) must be evicted while touched k0 and new k3 stay present.
        assert!(!cache.contains(doc.id, k1));
        assert!(!cache.contains(doc.id, k2));
        assert!(cache.contains(doc.id, k0));
        assert!(cache.contains(doc.id, k3));

        let raw_after_evict = std::fs::read_to_string(&index_path).expect("read index after evict");
        let man_after: super::ProjectIndex = serde_json::from_str(&raw_after_evict).expect("parse index after evict");
        let stamps: Vec<u64> = man_after.entries.iter().map(|e| e.stamp).collect();
        assert_eq!(stamps, [10, 13], "manifest must contain only k0 and k3 after eviction");
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn persistent_doc_resize_updates_manifest_and_external_import_survives_purge_all() {
        let root = tempfile::tempdir().expect("root tempdir");
        let ext_root = tempfile::tempdir().expect("external tempdir");

        let doc8 = make_test_anim_doc("resize_proj");
        let doc_path = root.path().join("resize_proj.pcraft").to_string_lossy().into_owned();
        let k8: PersistentFrameKey = (1, 1, 8, 8);
        let k16: PersistentFrameKey = (2, 1, 16, 16);
        let bytes8: Vec<u8> = (0u8..64).collect();
        let bytes16: Vec<u8> = (0u8..255).chain(std::iter::once(7u8)).collect();

        // Prepare an external imported cache folder strictly outside root_dir.
        let ext_doc = make_test_anim_doc("ext_proj");
        let ext_path = ext_root.path().join("ext_proj.pcraft").to_string_lossy().into_owned();
        let ext_proj_dir = ext_root.path().join(project_folder_name(&ext_path));
        let k_ext: PersistentFrameKey = (99, 1, 8, 8);
        let bytes_ext: Vec<u8> = (10u8..74).collect();
        {
            let mut ext_cache = PersistentDiskCache::new(ext_root.path().to_path_buf(), 8);
            assert!(ext_cache.attach_doc(ext_doc.id, &ext_doc, &ext_path, None));
            ext_cache.write_frame(ext_doc.id, k_ext, bytes_ext.clone(), true);
            wait_pending_writes(&ext_cache);
        }
        let ext_index_before = std::fs::read_to_string(ext_proj_dir.join("index.json")).expect("ext index");

        {
            let mut cache = PersistentDiskCache::new(root.path().to_path_buf(), 8);
            assert!(cache.attach_doc(doc8.id, &doc8, &doc_path, None));
            cache.write_frame(doc8.id, k8, bytes8, true);
            wait_pending_writes(&cache);

            // Live resize 8x8 -> 16x16 must discard stale managed folder and accept new 16x16 frames.
            let mut doc16 = doc8.clone();
            doc16.size = Size::new(16, 16);
            assert!(cache.attach_doc(doc16.id, &doc16, &doc_path, None));
            assert!(!cache.contains(doc16.id, k8));
            cache.write_frame(doc16.id, k16, bytes16.clone(), true);
            wait_pending_writes(&cache);
        }

        let mut reopened_doc16 = make_test_anim_doc("resize_proj");
        reopened_doc16.size = Size::new(16, 16);
        let ext_doc2 = make_test_anim_doc("ext_proj");
        let mut wrong_ext = make_test_anim_doc("ext_proj");
        wrong_ext.size = Size::new(32, 32);

        let mut reopened = PersistentDiskCache::new(root.path().to_path_buf(), 8);
        assert!(reopened.attach_doc(reopened_doc16.id, &reopened_doc16, &doc_path, None));
        assert!(reopened.contains(reopened_doc16.id, k16));
        assert_eq!(reopened.load(reopened_doc16.id, k16), Some((bytes16, true)));

        // Incompatible external imported folder must be rejected without modifying disk.
        assert!(!reopened.attach_doc(wrong_ext.id, &wrong_ext, &ext_path, Some(&ext_proj_dir)));
        assert_eq!(
            std::fs::read_to_string(ext_proj_dir.join("index.json")).expect("ext index unchanged"),
            ext_index_before
        );

        // Matching external imported folder must survive purge_all both in memory and on disk.
        assert!(reopened.attach_doc(ext_doc2.id, &ext_doc2, &ext_path, Some(&ext_proj_dir)));
        assert!(reopened.has_external_imported_attached());
        reopened.purge_all();
        assert!(!reopened.contains(reopened_doc16.id, k16));
        assert!(reopened.contains(ext_doc2.id, k_ext));
        assert_eq!(reopened.load(ext_doc2.id, k_ext), Some((bytes_ext, true)));
        assert!(ext_proj_dir.join("index.json").is_file());
    }

    #[test]
    fn persistent_content_stamp_is_stable_with_occluder_and_matte_layer_ids_across_reopen() {
        use photocraft_doc::{AnimFxLightRays, AnimFxMask};

        let make_doc = || {
            let mut doc = Document::new("refs", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
            doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
            let l0 = Layer::raster("Occluder", PixelFormat::RGBA8);
            let l0_id = l0.id;
            let mut l1 = Layer::raster("Rays", PixelFormat::RGBA8);
            l1.anim_fx = Some(Box::new(LayerAnimFx {
                enabled: true,
                light_rays: AnimFxLightRays { enabled: true, occluder_layer: Some(l0_id), ..Default::default() },
                motion_mask: Some(AnimFxMask { matte_layer: Some(l0_id), ..AnimFxMask::default() }),
                ..Default::default()
            }));
            doc.layers.push(l0);
            doc.layers.push(l1);
            doc
        };

        let d1 = make_doc();
        let mut d2 = make_doc();
        assert_ne!(d1.layers[0].id, d2.layers[0].id);
        assert_ne!(d1.layers[1].id, d2.layers[1].id);

        let mut tm1 = TileHashMemo::default();
        let mut lm1 = LinkedFileMetaMemo::default();
        let mut tm2 = TileHashMemo::default();
        let mut lm2 = LinkedFileMetaMemo::default();
        let s1 = persistent_content_stamp(&d1, 0, &mut tm1, &mut lm1).expect("d1 stamp");
        let s2 = persistent_content_stamp(&d2, 0, &mut tm2, &mut lm2).expect("d2 stamp");
        assert_eq!(s1, s2);

        d2.layers[1].anim_fx.as_mut().expect("fx").light_rays.occluder_layer = None;
        let s2_cleared = persistent_content_stamp(&d2, 0, &mut tm2, &mut lm2).expect("d2 cleared stamp");
        assert_ne!(s1, s2_cleared);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn persistent_stats_total_includes_pending_and_first_write_creates_manifest() {
        let root = tempfile::tempdir().expect("tempdir");
        let doc = make_test_anim_doc("stats_pending");
        let doc_path = root.path().join("stats_pending.pcraft").to_string_lossy().into_owned();
        let proj_dir = root.path().join(project_folder_name(&doc_path));
        let index_path = proj_dir.join("index.json");

        let mut cache = PersistentDiskCache::new(root.path().to_path_buf(), 8);
        assert!(cache.attach_doc(doc.id, &doc, &doc_path, None));

        for i in 0u64..4 {
            let key: PersistentFrameKey = (200 + i, 1, 16, 16);
            cache.write_frame(doc.id, key, pseudo_random_bytes(10 + i as u32, 1024), true);
        }

        let initial = cache.stats(Some(doc.id));
        assert!(
            initial.active_project_bytes <= initial.total_bytes,
            "active bytes {} exceeded total bytes {}",
            initial.active_project_bytes,
            initial.total_bytes
        );
        assert!(
            initial.active_project_frames <= initial.total_frames,
            "active frames {} exceeded total frames {}",
            initial.active_project_frames,
            initial.total_frames
        );

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while cache.pending_write_len() > 0 && std::time::Instant::now() < deadline {
            let s = cache.stats(Some(doc.id));
            assert!(s.active_project_bytes <= s.total_bytes);
            assert!(s.active_project_frames <= s.total_frames);
            let (total_bytes, total_frames) = cache.total_bytes_and_len();
            assert!(total_bytes > 0);
            assert!(total_frames >= 1);
            std::thread::yield_now();
        }
        assert_eq!(cache.pending_write_len(), 0);

        let final_stats = cache.stats(Some(doc.id));
        assert_eq!(final_stats.active_project_frames, 4);
        assert_eq!(final_stats.total_frames, 4);
        assert!(final_stats.active_project_bytes <= final_stats.total_bytes);
        assert!(
            index_path.is_file(),
            "first persistent write to a fresh project must create index.json without calling flush_all()"
        );
    }
}
