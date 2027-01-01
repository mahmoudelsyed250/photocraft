use photocraft_geom::Affine;

use super::composite::texture_ctx;
use super::ctx::{Ctx, PREPARE_DEPTH};
use super::extents::{effect_shape_with_motion, effect_source_bounds, layer_bounds};
use super::motion::{affine_is_identity, has_descendant_motion, transform_rect_bounds};
use super::{Layer, LayerContent, Rect, Surface, advanced, effects};

// ---------------------------------------------------------------------------------------------
// Layer-effect map cache

/// Order-independent identity of a layer's pixels, masks, effects, Advanced Blending and Blend If
/// and (for groups) children.
/// Pixels are identified by their copy-on-write tile pointers. `pin` sees every tile hashed: a
/// cache entry keeps a [`std::sync::Weak`] to each, which reserves the tile's address (so no
/// other tile can reuse it and match the key) without keeping its pixels alive (#4530).
pub(crate) fn layer_identity(layer: &Layer, h: &mut std::collections::hash_map::DefaultHasher, pin: &mut dyn FnMut(&std::sync::Arc<photocraft_raster::Tile>)) {
    use std::hash::{Hash, Hasher};
    fn surface_fp(s: &Surface, pin: &mut dyn FnMut(&std::sync::Arc<photocraft_raster::Tile>)) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        s.format().hash(&mut h);
        // Missing tiles read the default pixel, so tile identity alone is not pixel identity.
        for sample in s.default_pixel() {
            sample.to_bits().hash(&mut h);
        }
        let tiles = s.tiles().fold(s.tile_count() as u64, |acc, (c, t)| {
            pin(t);
            let mut x = (std::sync::Arc::as_ptr(t) as usize as u64) ^ ((c.tx as u64) << 40) ^ ((c.ty as u32 as u64) << 8);
            x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            acc.wrapping_add(x ^ (x >> 29))
        });
        tiles.hash(&mut h);
        h.finish()
    }
    layer.id.0.hash(h);
    // What the maps depend on: `fill_opacity` shades them; layer `opacity` is applied when the
    // maps are composited and `visible` only skips the lookup entirely, so neither belongs in
    // the key (an opacity drag must not rebuild shadows over the whole layer; the GPU's
    // `fx::shape_key` keeps them out for the same reason).
    layer.fill_opacity.to_bits().hash(h);
    match &layer.content {
        LayerContent::Group(g) => {
            for c in &g.children {
                // A styled group's maps come from its children's composite, so how each child
                // composites (unlike the group's own visibility and opacity) shapes them.
                (c.visible, c.opacity.to_bits(), c.clipped).hash(h);
                format!("{:?}", c.blend).hash(h);
                layer_identity(c, h, pin);
            }
            format!("{:?}{:?}", g.artboard, g.frame_stroke).hash(h);
            format!("{:?}", layer.frame).hash(h);
        }
        LayerContent::Fill(f) => {
            format!("{f:?}").hash(h);
            // The cached pixels are what shapes the maps while they match the fill: a
            // pixel-only rewrite of the cache (Image › Transform, crop) leaves `f` alone, and
            // the stale maps would keep shadowing the pre-rewrite shape.
            if let Some(c) = &layer.fill_cache
                && c.fill == *f
            {
                surface_fp(&c.surface, pin).hash(h);
            }
        }
        LayerContent::Adjustment(a) => format!("{a:?}").hash(h),
        _ => layer.surface().map_or(0, |s| surface_fp(s, pin)).hash(h),
    }
    if let Some(m) = &layer.mask {
        (surface_fp(&m.surface, pin), m.enabled, m.density.to_bits(), m.feather.to_bits()).hash(h);
    }
    if let Some(vm) = &layer.vector_mask {
        format!("{vm:?}").hash(h);
    }
    format!("{:?}", layer.effects).hash(h);
    // Transparency Shapes Layer picks the shape (content or the whole layer); a group child's
    // Blend If and knockout change the composite a styled group's shape comes from.
    layer.advanced.hash(h);
    layer.blend_if.hash(h);
    layer.track_matte.hash(h);
    layer.matte_hidden.hash(h);
    if let Some(fx) = layer.anim_fx.as_deref() {
        true.hash(h);
        fx.hash_scalars_into(h);
        if let Some(m) = &fx.motion_mask {
            surface_fp(&m.surface, pin).hash(h);
        }
    } else {
        false.hash(h);
    }
    layer.anim_motion.as_deref().map(|m| m.enabled).hash(h);
    if let Some(p) = layer.anim_puppet.as_deref() {
        true.hash(h);
        p.enabled.hash(h);
        p.mode.hash(h);
        p.hash_rest_config_into(h);
    } else {
        false.hash(h);
    }
    h.write_u8(0xfe);
}

struct FxEntry {
    maps: std::sync::Arc<effects::FxMaps>,
    /// The tiles the key identifies (see [`layer_identity`]): their addresses, not their pixels.
    _pin: Vec<std::sync::Weak<photocraft_raster::Tile>>,
    bytes: usize,
}

/// Global cache of effect maps (bounded by bytes), one slot per layer state. Slots are filled
/// with `set`, never `get_or_init`: nothing may block on a build (see `cached_effect_maps`).
type FxSlot = std::sync::Arc<std::sync::OnceLock<FxEntry>>;

struct FxCache {
    map: std::collections::HashMap<u64, FxSlot>,
    order: std::collections::VecDeque<u64>,
    bytes: usize,
}

/// Default effect-cache budget (Preferences › Performance can change it).
pub const DEFAULT_FX_CACHE_BUDGET: usize = 768 << 20;

static FX_CACHE_BUDGET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(DEFAULT_FX_CACHE_BUDGET);

/// Set the memory budget (bytes) of the layer-effect map cache; entries over it are evicted
/// oldest-first on the next build.
pub fn set_effect_cache_budget(bytes: usize) {
    FX_CACHE_BUDGET.store(bytes.max(1 << 20), std::sync::atomic::Ordering::Relaxed);
}

/// The current effect-cache budget in bytes.
pub fn effect_cache_budget() -> usize {
    FX_CACHE_BUDGET.load(std::sync::atomic::Ordering::Relaxed)
}

/// Bytes currently held by the effect-map cache.
pub fn effect_cache_bytes() -> usize {
    fx_cache().lock().unwrap_or_else(|e| e.into_inner()).bytes
}

/// Drop every cached effect map (Edit › Purge › All). Returns the bytes released.
pub fn purge_effect_cache() -> usize {
    let mut c = fx_cache().lock().unwrap_or_else(|e| e.into_inner());
    let freed = c.bytes;
    c.map.clear();
    c.order.clear();
    c.bytes = 0;
    freed
}

/// Discard derived pixels and their source pins once after each new scratch read failure.
/// This lets closing the affected document release its failed tiles instead of keeping them
/// in a cache. Caches never admit results built from unreadable tiles, so healthy documents'
/// caches are not purged again on every call while one document stays unreadable.
pub fn discard_unreadable_pixel_caches() {
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let generation = photocraft_raster::spill::read_error_generation();
    if SEEN.swap(generation, std::sync::atomic::Ordering::AcqRel) != generation && photocraft_raster::spill::any_failed() {
        purge_effect_cache();
        super::bounds::purge();
        super::masks::purge();
        super::shape_split::purge();
        super::puppet::purge_puppet_cache();
    }
}

fn fx_cache() -> &'static std::sync::Mutex<FxCache> {
    static C: std::sync::OnceLock<std::sync::Mutex<FxCache>> = std::sync::OnceLock::new();
    C.get_or_init(|| std::sync::Mutex::new(FxCache { map: Default::default(), order: Default::default(), bytes: 0 }))
}

fn join_rect(a: Rect, b: Rect) -> Rect {
    if a.is_empty() {
        b
    } else if b.is_empty() {
        a
    } else {
        a.union(&b)
    }
}

fn tight_untransformed_effect_source_bounds(layer: &Layer, cx: &Ctx) -> Rect {
    if advanced::shapeless(layer) || matches!(layer.content, LayerContent::Fill(_)) {
        return cx.canvas;
    }
    let unbounded = Rect::new(i32::MIN / 4, i32::MIN / 4, i32::MAX / 4, i32::MAX / 4);
    let base = if layer.frame.is_some() {
        layer_bounds(layer, cx.canvas)
    } else {
        match &layer.content {
            LayerContent::Group(g) if g.artboard.is_some() => layer_bounds(layer, cx.canvas),
            LayerContent::Group(_) if has_descendant_motion(layer, 0) => effect_source_bounds(layer, cx.canvas),
            LayerContent::Group(g) => {
                let mut acc = layer_bounds(layer, cx.canvas);
                for c in g.children.iter().filter(|c| c.visible) {
                    let m = if effects::has_effects(c) { effects::margin(c) } else { 0 };
                    let b = effect_source_bounds(c, unbounded);
                    let b = if b.is_empty() { b } else { b.inflate(m) };
                    acc = join_rect(acc, b);
                }
                acc
            }
            _ => layer_bounds(layer, unbounded),
        }
    };
    let mut out = base;
    if layer.has_active_anim_puppet() {
        out = join_rect(out, crate::puppet::puppet_bounds_at(layer, cx.canvas, cx.anim_frame));
    }
    if layer.has_active_anim_fx() {
        out = join_rect(out, crate::anim_fx::anim_fx_bounds_at(layer, cx.canvas, cx.anim_frame));
    }
    out
}

/// Where `layer`'s effect maps are built (see [`effect_maps`]) and whether that is clipped to the
/// rectangle being rendered rather than the whole region.
///
/// Transparency Shapes Layer off makes the region the whole canvas whatever the layer holds: on a
/// 1920 × 103675 webtoon page each such layer's maps took about 2.4 GB, and a render held them for
/// every layer at once (60 GB with 25 stroked type layers, #1909). When its effects are local
/// ([`effects::maps_are_local`]), such a layer's maps are built over the render rectangle padded
/// by twice the effect reach instead, which gives the same pixels there. So are any layer's local
/// maps when the render's whole-region maps wouldn't fit in the effect cache ([`fx_over_budget`]).
/// Only when `rect`, what
/// the caller composites the layer over, lies within the render rectangle: a group's effect shape
/// (or anything else rendering children over a wider area) gets the whole region.
#[cfg(test)]
pub(crate) fn effect_region(layer: &Layer, rect: Rect, cx: &Ctx) -> (Rect, bool) {
    effect_region_with_motion(layer, rect, Affine::IDENTITY, cx)
}

/// [`effect_region`] projected through `world_affine` when non-identity so transformed 4K layers
/// keep tight drop-shadow regions instead of allocating full-canvas effect maps.
pub(crate) fn effect_region_with_motion(layer: &Layer, rect: Rect, world_affine: Affine, cx: &Ctx) -> (Rect, bool) {
    let m = effects::margin(layer);
    let has_spatial = !affine_is_identity(&world_affine);
    let region = if has_spatial || layer.has_active_anim_motion() || layer.has_active_anim_puppet() || layer.has_active_anim_fx() {
        let base = tight_untransformed_effect_source_bounds(layer, cx);
        let moved = if has_spatial { transform_rect_bounds(base, &world_affine) } else { base };
        if moved.is_empty() { Rect::EMPTY } else { moved.inflate(m).intersect(&cx.canvas.inflate(m)) }
    } else {
        effect_source_bounds(layer, cx.canvas).inflate(m).intersect(&cx.canvas.inflate(m))
    };
    let clip = *cx.fx_clip.lock().unwrap_or_else(|e| e.into_inner());
    match clip {
        Some(c) if c.contains_rect(&rect) && (advanced::shapeless(layer) || cx.fx_over_budget) && effects::maps_are_local(layer) => {
            let part = region.intersect(&c.inflate(m.saturating_mul(2)));
            (part, part != region)
        }
        _ => (region, false),
    }
}

/// Whether the effect maps of the visible layers of `layers` (groups included), each over its
/// whole region, would take more than the effect cache budget together. A render needs all of
/// them, so when they don't fit, building one evicts the next one needed and every render builds
/// them all again, seconds even for a small rect (#8330). Counted as [`effects::FxMaps::bytes`]
/// counts the built maps ([`effects::map_count`] arrays over each region).
pub(crate) fn fx_over_budget(layers: &[Layer], canvas: Rect) -> bool {
    fx_region_bytes(layers, canvas) > effect_cache_budget() as u64
}

/// The bytes [`fx_over_budget`] compares with the budget.
pub(crate) fn fx_region_bytes(layers: &[Layer], canvas: Rect) -> u64 {
    fn bytes(layers: &[Layer], canvas: Rect, depth: u32) -> u64 {
        let mut total = 0u64;
        for l in layers.iter().filter(|l| l.visible) {
            if effects::has_effects(l) {
                let m = effects::margin(l);
                let region = effect_source_bounds(l, canvas).inflate(m).intersect(&canvas.inflate(m));
                let maps = effects::map_count(l) as u64;
                let px = u64::from(region.width()) * u64::from(region.height());
                total = total.saturating_add(maps.saturating_mul(px).saturating_mul(4));
            }
            if let LayerContent::Group(g) = &l.content
                && depth < PREPARE_DEPTH
            {
                total = total.saturating_add(bytes(&g.children, canvas, depth + 1));
            }
        }
        total
    }
    bytes(layers, canvas, 0)
}

/// Most bytes one layer's effect maps and source may take to build, whatever the cache budget.
const MAX_FX_BUILD_BYTES: u64 = if cfg!(target_pointer_width = "64") { 4 << 30 } else { 512 << 20 };

/// Whether `layer` or any visible descendant group child has active procedural Anim FX.
fn layer_tree_has_active_anim_fx(layer: &Layer, depth: u32) -> bool {
    if layer.has_active_anim_fx() {
        return true;
    }
    if depth >= PREPARE_DEPTH {
        return false;
    }
    if let LayerContent::Group(g) = &layer.content {
        return g.children.iter().any(|c| c.visible && layer_tree_has_active_anim_fx(c, depth + 1));
    }
    false
}

/// Whether `layer` or any visible descendant group child has active keyframed motion.
fn layer_tree_has_active_anim_motion(layer: &Layer, depth: u32) -> bool {
    if layer.has_active_anim_motion() {
        return true;
    }
    if depth >= PREPARE_DEPTH {
        return false;
    }
    if let LayerContent::Group(g) = &layer.content {
        return g.children.iter().any(|c| c.visible && layer_tree_has_active_anim_motion(c, depth + 1));
    }
    false
}

/// Whether `layer` or any visible descendant group child has an active Puppet Warp rig.
fn layer_tree_has_active_anim_puppet(layer: &Layer, depth: u32) -> bool {
    if layer.has_active_anim_puppet() {
        return true;
    }
    if depth >= PREPARE_DEPTH {
        return false;
    }
    if let LayerContent::Group(g) = &layer.content {
        return g.children.iter().any(|c| c.visible && layer_tree_has_active_anim_puppet(c, depth + 1));
    }
    false
}

fn hash_layer_tree_puppet(layer: &Layer, frame: usize, depth: u32, h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    if let Some(p) = layer.anim_puppet.as_deref().filter(|p| p.is_active()) {
        true.hash(h);
        p.hash_at(frame, h);
    } else {
        false.hash(h);
    }
    if depth >= PREPARE_DEPTH {
        return;
    }
    if let LayerContent::Group(g) = &layer.content {
        for c in g.children.iter().filter(|c| c.visible) {
            hash_layer_tree_puppet(c, frame, depth + 1, h);
        }
    }
}

fn canon_f64_bits(v: f64) -> u64 {
    if v.is_nan() || v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() }
}

fn canon_f32_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn hash_layer_tree_motion(layer: &Layer, frame: usize, depth: u32, h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    if let Some(m) = layer.anim_motion.as_deref().filter(|m| m.is_active()) {
        true.hash(h);
        if depth == 0 {
            m.enabled.hash(h);
            let fx_count = m.tracks.iter().filter(|(ch, t)| ch.is_fx() && !t.is_empty()).count();
            fx_count.hash(h);
            for (&ch, track) in &m.tracks {
                if !ch.is_fx() || track.is_empty() {
                    continue;
                }
                ch.hash(h);
                let (def, min, max) = ch.bounds();
                canon_f32_bits(track.eval_at(frame, def, min, max)).hash(h);
            }
        } else {
            m.hash_at(frame, layer.z_depth, h);
        }
    } else {
        false.hash(h);
    }
    if depth >= PREPARE_DEPTH {
        return;
    }
    if let LayerContent::Group(g) = &layer.content {
        for c in g.children.iter().filter(|c| c.visible) {
            hash_layer_tree_motion(c, frame, depth + 1, h);
        }
    }
}

fn hash_layer_tree_anim_fx_time(layer: &Layer, cx: &Ctx, depth: u32, h: &mut impl std::hash::Hasher) {
    use std::hash::Hash;
    if let Some(fx) = crate::anim_fx::effective_anim_fx(layer, cx.anim_frame)
        && fx.is_active()
    {
        let (phase, env) = fx.timing.eval_time_and_envelope(cx.anim_frame, cx.anim_fps, cx.anim_duration);
        (true, canon_f32_bits(phase), canon_f32_bits(env)).hash(h);
        if fx.line_boil.enabled {
            let tl_step = cx.doc.and_then(|d| d.timeline.as_ref()).map_or(1, |t| t.step.max(1));
            (true, fx.line_boil.eval_step_seed(cx.anim_frame, tl_step)).hash(h);
        }
    } else {
        false.hash(h);
    }
    if depth >= PREPARE_DEPTH {
        return;
    }
    if let LayerContent::Group(g) = &layer.content {
        for c in g.children.iter().filter(|c| c.visible) {
            hash_layer_tree_anim_fx_time(c, cx, depth + 1, h);
        }
    }
}

/// The layer's effect maps over its region (layer bounds grown by the effect reach, within the
/// canvas grown likewise; see [`effect_region_with_motion`]), built once per layer state and shared
/// by every tile. `rect` is what the caller composites the layer over.
pub(crate) fn effect_maps(layer: &Layer, rect: Rect, cx: &Ctx) -> std::sync::Arc<effects::FxMaps> {
    effect_maps_with_motion(layer, rect, Affine::IDENTITY, cx)
}

/// [`effect_maps`] for a layer composited with `world_affine`, keying the cache on the evaluated
/// transform and motion pose so held frames share cached maps.
pub(crate) fn effect_maps_with_motion(layer: &Layer, rect: Rect, world_affine: Affine, cx: &Ctx) -> std::sync::Arc<effects::FxMaps> {
    use std::hash::{Hash, Hasher};
    let (mut region, clipped) = effect_region_with_motion(layer, rect, world_affine, cx);
    // Non-local effects keep their whole source region, which a few distant pixels stretch over
    // the canvas: past the cap the effects are left out instead of allocating it.
    let region_px = u64::from(region.width()) * u64::from(region.height());
    if (effects::map_count(layer) as u64 + 1).saturating_mul(region_px).saturating_mul(4) > MAX_FX_BUILD_BYTES {
        region = Rect::EMPTY;
    }
    static NO_CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *NO_CACHE.get_or_init(|| std::env::var_os("PHOTOCRAFT_FX_NOCACHE").is_some()) {
        let shape = if region.is_empty() { Vec::new() } else { effect_shape_with_motion(layer, region, world_affine, cx) };
        return std::sync::Arc::new(effects::build_maps_prepared(layer, shape, region, &cx.light, &texture_ctx(layer, region, cx), cx.patterns));
    }
    let has_spatial = !affine_is_identity(&world_affine);
    let has_fx_tree = layer_tree_has_active_anim_fx(layer, 0);
    let has_motion_tree = layer_tree_has_active_anim_motion(layer, 0);
    let has_puppet_tree = layer_tree_has_active_anim_puppet(layer, 0);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    cx.layer_keys.identity(layer, cx.doc).hash(&mut h);
    if has_fx_tree {
        (cx.anim_frame, cx.anim_fps.to_bits(), cx.anim_duration).hash(&mut h);
        hash_layer_tree_anim_fx_time(layer, cx, 0, &mut h);
    }
    if has_motion_tree || has_spatial {
        for v in world_affine.m {
            canon_f64_bits(v).hash(&mut h);
        }
        hash_layer_tree_motion(layer, cx.anim_frame, 0, &mut h);
    }
    if has_puppet_tree {
        hash_layer_tree_puppet(layer, cx.anim_frame, 0, &mut h);
    }
    (region.x0, region.y0, region.x1, region.y1).hash(&mut h);
    (cx.light.angle.to_bits(), cx.light.altitude.to_bits()).hash(&mut h);
    let key = h.finish();
    // Prepared for this render (see `prepare_effects`): no global lookup, no build.
    if let Some((m, _)) = cx.fx_maps.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return m.clone();
    }
    let maps = cached_effect_maps(layer, region, world_affine, key, cx);
    cx.fx_maps.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_insert((maps, clipped)).0.clone()
}

fn build_fx_slot_maps(layer: &Layer, region: Rect, world_affine: Affine, key: u64, cx: &Ctx, slot: &FxSlot) -> std::sync::Arc<effects::FxMaps> {
    let generation = photocraft_raster::spill::read_error_generation();
    let shape: Vec<f32> = if region.is_empty() { Vec::new() } else { effect_shape_with_motion(layer, region, world_affine, cx) };
    let maps = effects::build_maps_prepared(layer, shape, region, &cx.light, &texture_ctx(layer, region, cx), cx.patterns);
    let mut pin = Vec::new();
    let mut readable = true;
    layer_identity(layer, &mut std::collections::hash_map::DefaultHasher::new(), &mut |t| {
        readable &= t.scratch_health().is_ok();
        pin.push(std::sync::Arc::downgrade(t));
    });
    // The maps, plus what each reserved tile address keeps allocated.
    let bytes = maps.bytes().saturating_add(pin.len().saturating_mul(std::mem::size_of::<photocraft_raster::Tile>() + 2 * std::mem::size_of::<usize>()));
    let maps = std::sync::Arc::new(maps);
    if !readable || photocraft_raster::spill::check_since(generation).is_err() {
        // Built from a scratch placeholder: use it for this frame, never cache it.
        return maps;
    }
    if slot.set(FxEntry { maps: maps.clone(), _pin: pin, bytes }).is_ok() {
        // Counted exactly once, by the build that filled the slot, and only while the
        // slot is still cached (eviction may have dropped it meanwhile).
        let mut c = fx_cache().lock().unwrap_or_else(|e| e.into_inner());
        if c.map.get(&key).is_some_and(|s| std::sync::Arc::ptr_eq(s, slot)) {
            c.bytes += bytes;
        }
    }
    // A concurrent build that finished first wins, so every tile shares one map.
    slot.get().map_or(maps, |e| e.maps.clone())
}

fn evict_fx_cache_over_budget(key: u64) {
    let mut c = fx_cache().lock().unwrap_or_else(|e| e.into_inner());
    let budget = effect_cache_budget();
    while c.bytes > budget && c.order.len() > 1 {
        let Some(old) = c.order.pop_front() else { break };
        if old == key {
            c.order.push_back(old);
            continue;
        }
        if let Some(s) = c.map.remove(&old) {
            c.bytes = c.bytes.saturating_sub(s.get().map_or(0, |e| e.bytes));
        }
    }
    // The current entry alone over the budget: its callers hold the maps, the cache must not.
    if c.bytes > budget
        && let Some(s) = c.map.remove(&key)
    {
        c.order.retain(|k| *k != key);
        c.bytes = c.bytes.saturating_sub(s.get().map_or(0, |e| e.bytes));
    }
}

/// The layer's effect maps from the global cache, built on a miss.
///
/// Never waits for another thread's build (#276): this can run on a Rayon worker inside a tile,
/// and the build itself runs Rayon work. A worker waiting on that work may steal another tile of
/// the same layer; had it blocked on a once-init held further up its own stack, it would deadlock.
/// Instead a miss builds the maps here and the first finished build is kept. Renders build every
/// layer's maps before their parallel tiles (`prepare_effects`), so tiles rarely miss.
fn cached_effect_maps(layer: &Layer, region: Rect, world_affine: Affine, key: u64, cx: &Ctx) -> std::sync::Arc<effects::FxMaps> {
    let slot = {
        let mut c = fx_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = c.map.get(&key) {
            s.clone()
        } else {
            let s: FxSlot = Default::default();
            c.map.insert(key, s.clone());
            c.order.push_back(key);
            s
        }
    };
    let maps = match slot.get() {
        Some(e) => e.maps.clone(),
        None => build_fx_slot_maps(layer, region, world_affine, key, cx, &slot),
    };
    // Evict the oldest entries over budget (never the one just used).
    evict_fx_cache_over_budget(key);
    maps
}

#[cfg(test)]
mod tests {
    use photocraft_color::{BlendMode, Color, ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{AnimFxWave, Document, Effect, FxCommon, Layer, LayerAnimFx, Shadow, Size, Timeline};
    use photocraft_geom::{Affine, Rect};
    use photocraft_raster::Surface;

    use super::*;
    use crate::pattern::{PREPARED_PATTERN_BYTES, PreparedPatterns};

    #[test]
    fn anim_fx_with_layer_style_keeps_tight_effect_region_and_matches_single_tile() {
        let mut doc = Document::new("anim-fx-style-tight", Size::new(512, 512), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 5, work_start: 0, work_end: 24, ..Default::default() });
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(200, 200, 240, 240), &[0.2, 0.7, 0.9, 1.0]);
        let mut layer = Layer::new("WaveStyled", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, amplitude_px: 8.0, wavelength_px: 40.0, ..Default::default() },
            ..Default::default()
        }));
        layer.effects.enabled = true;
        layer.effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon { enabled: true, blend: BlendMode::Multiply, opacity: 0.75 },
            color: Color::BLACK,
            angle: 135.0,
            use_global_light: false,
            distance: 6.0,
            spread: 0.0,
            size: 6.0,
            contour: Default::default(),
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        doc.layers.push(layer);

        let patterns = PreparedPatterns::new(&doc.patterns, PREPARED_PATTERN_BYTES).in_mode(doc.pixel_format().mode);
        let cx = Ctx::for_doc_at_frame(&doc, &patterns, 5);
        let (region, _) = effect_region_with_motion(&doc.layers[0], doc.bounds(), Affine::IDENTITY, &cx);
        assert!(!region.is_empty(), "effect region must cover the painted wave layer");
        assert!(
            region.width() < doc.size.width && region.height() < doc.size.height,
            "Anim FX + Layer Style effect region {region:?} must stay strictly smaller than full 512x512 canvas"
        );

        let multi = crate::render_tiled_at_frame(&doc, doc.bounds(), 128, 5);
        let single = crate::render_tiled_at_frame(&doc, doc.bounds(), 512, 5);
        assert_eq!(multi.rect, single.rect);
        assert_eq!(multi.px.len(), single.px.len());
        for (a, b) in multi.px.iter().zip(&single.px) {
            assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-5), "multi-tile {a:?} != single-tile {b:?}");
        }
    }
}
