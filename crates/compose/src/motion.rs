//! Per-layer keyframed transform evaluation and CPU resampling for [`photocraft_doc::LayerMotion`].
//!
//! Handles rest-pose pivot derivation, hierarchical affine composition for PassThrough cutout rigs,
//! bounded premultiplied bilinear resampling (with a 4 MP working-grid cap), and tight bounds
//! projection.

use photocraft_doc::{Document, Layer, LayerContent, LayerId, LayerTransformPose};
use photocraft_geom::{Affine, Point, Rect};

use crate::Buffer;
use crate::camera::{PremulGrid, px_to_premul, sample_bilinear_premul_grid, unpremultiply};
use crate::ctx::Ctx;

/// Maximum pixels in a single transformed-layer working buffer (4 MP) so hostile scales (e.g.
/// `0.01`) never blow RAM.
pub(crate) const MAX_MOTION_WORK_PIXELS: u64 = 4_194_304;

/// Maximum pixels decoded per strip when downsampling a >4 MP source rect.
const DOWNSAMPLE_STRIP_PIXELS: u64 = 524_288;

/// Tile area threshold below which we avoid spawning nested Rayon tasks.
const SMALL_TILE_PIXELS: u64 = (crate::RENDER_TILE as u64) * (crate::RENDER_TILE as u64);

/// Default rest-pose pivot in document pixels: center of `layer`'s rest-pose bounds, falling back
/// to the center of `canvas` when the layer has empty bounds.
pub fn default_layer_pivot(layer: &Layer, canvas: Rect) -> [f64; 2] {
    let r = crate::extents::layer_bounds(layer, canvas);
    let target = if r.is_empty() { canvas } else { r };
    if target.is_empty() {
        return [0.0, 0.0];
    }
    [(f64::from(target.x0) + f64::from(target.x1)) * 0.5, (f64::from(target.y0) + f64::from(target.y1)) * 0.5]
}

/// Evaluates `layer`'s local transform pose at `frame` (identity when `anim_motion` is absent or
/// disabled).
pub fn layer_local_pose(layer: &Layer, frame: usize) -> LayerTransformPose {
    match layer.anim_motion.as_deref() {
        Some(m) if m.enabled => m.eval_transform_at(frame, layer.z_depth),
        _ => LayerTransformPose::default(),
    }
}

/// Evaluates `layer`'s local 2D affine transform at `frame` around its explicit or default pivot.
pub fn layer_local_affine(layer: &Layer, canvas: Rect, frame: usize) -> Affine {
    let pose = layer_local_pose(layer, frame);
    if pose.is_identity_spatial() {
        Affine::IDENTITY
    } else {
        pose.to_affine(default_layer_pivot(layer, canvas))
    }
}

/// Effective multiplane Z depth of `layer` at `frame`, honoring any keyed `DepthZ` track.
pub fn layer_effective_z(layer: &Layer, frame: usize) -> f32 {
    layer_local_pose(layer, frame).depth_z.unwrap_or(layer.z_depth)
}

/// World-space 2D affine transform of `layer_id` at `frame`, composing every ancestor from root
/// down to `layer_id` via `child_local.then(&parent_world)` so child local transforms apply before
/// parent group transforms around their pivots.
pub fn layer_world_affine(doc: &Document, layer_id: LayerId, frame: usize) -> Affine {
    let Some(path) = doc.path_of(layer_id) else {
        return Affine::IDENTITY;
    };
    let canvas = doc.bounds();
    let mut world = Affine::IDENTITY;
    for len in 1..=path.len() {
        let Some(prefix) = path.get(..len) else {
            break;
        };
        let Some(ancestor) = doc.layer_at(prefix) else {
            break;
        };
        let local = layer_local_affine(ancestor, canvas, frame);
        if !affine_is_identity(&local) {
            world = local.then(&world);
        }
    }
    world
}

/// True when `aff` matches [`Affine::IDENTITY`] within `1e-5` across all 6 coefficients.
pub(crate) fn affine_is_identity(aff: &Affine) -> bool {
    const ID: [f64; 6] = Affine::IDENTITY.m;
    aff.m.iter().zip(ID).all(|(&a, b)| a.is_finite() && (a - b).abs() < 1e-5)
}

/// Integer floor/ceil bounding box of `rect`'s 4 corners transformed through `aff`, clamped safely
/// to `i32` quarter-range bounds so subsequent `width`/`height`/`inflate` cannot overflow.
pub fn transform_rect_bounds(rect: Rect, aff: &Affine) -> Rect {
    if rect.is_empty() {
        return Rect::EMPTY;
    }
    let corners = [
        Point::new(f64::from(rect.x0), f64::from(rect.y0)),
        Point::new(f64::from(rect.x1), f64::from(rect.y0)),
        Point::new(f64::from(rect.x1), f64::from(rect.y1)),
        Point::new(f64::from(rect.x0), f64::from(rect.y1)),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for c in corners {
        let p = aff.apply(c);
        if !p.x.is_finite() || !p.y.is_finite() {
            return Rect::EMPTY;
        }
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    let lo = f64::from(i32::MIN / 4);
    let hi = f64::from(i32::MAX / 4);
    let x0 = min_x.floor().clamp(lo, hi) as i32;
    let y0 = min_y.floor().clamp(lo, hi) as i32;
    let x1 = max_x.ceil().clamp(lo, hi) as i32;
    let y1 = max_y.ceil().clamp(lo, hi) as i32;
    if x1 <= x0 || y1 <= y0 { Rect::EMPTY } else { Rect::new(x0, y0, x1, y1) }
}

/// True when any visible descendant inside a group carries active keyframed motion.
pub(crate) fn has_descendant_motion(layer: &Layer, depth: u32) -> bool {
    if depth >= crate::ctx::PREPARE_DEPTH {
        return false;
    }
    if let LayerContent::Group(g) = &layer.content {
        return g.children.iter().any(|c| c.visible && (c.has_active_anim_motion() || has_descendant_motion(c, depth + 1)));
    }
    false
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

fn rest_source_bounds(layer: &Layer, cx: &Ctx) -> Option<Rect> {
    if matches!(layer.content, LayerContent::Fill(_)) {
        return Some(cx.canvas.inflate(2));
    }
    if !crate::extents::transparent_outside(layer) || has_descendant_motion(layer, 0) {
        return None;
    }
    let unbounded = Rect::new(i32::MIN / 4, i32::MIN / 4, i32::MAX / 4, i32::MAX / 4);
    let mut b = match &layer.content {
        LayerContent::Group(_) => crate::extents::effect_source_bounds(layer, unbounded),
        _ => crate::extents::layer_bounds(layer, unbounded),
    };
    if layer.has_active_anim_puppet() {
        b = join_rect(b, crate::puppet::puppet_bounds_at(layer, cx.canvas, cx.anim_frame));
    }
    if layer.has_active_anim_fx() {
        b = join_rect(b, crate::anim_fx::anim_fx_bounds_at(layer, cx.canvas, cx.anim_frame));
    }
    Some(if b.is_empty() { Rect::EMPTY } else { b.inflate(2) })
}

fn work_grid_dims(src_rect: Rect) -> (u32, u32, bool) {
    let rw = src_rect.width().max(1);
    let rh = src_rect.height().max(1);
    let area = u64::from(rw).saturating_mul(u64::from(rh));
    if area <= MAX_MOTION_WORK_PIXELS {
        return (rw, rh, false);
    }
    let scale = (MAX_MOTION_WORK_PIXELS as f64 / area as f64).sqrt();
    let mut gw = ((f64::from(rw) * scale).floor() as u32).max(1);
    let mut gh = ((f64::from(rh) * scale).floor() as u32).max(1);
    while u64::from(gw).saturating_mul(u64::from(gh)) > MAX_MOTION_WORK_PIXELS {
        if gw >= gh && gw > 1 {
            gw -= 1;
        } else if gh > 1 {
            gh -= 1;
        } else {
            break;
        }
    }
    (gw, gh, true)
}

fn fill_premul_adaptive(src: &[[f32; 4]], dst: &mut [[f32; 4]]) {
    #[cfg(not(target_arch = "wasm32"))]
    if (src.len() as u64) > SMALL_TILE_PIXELS {
        use rayon::prelude::*;
        dst.par_chunks_mut(16 * 1024)
            .zip(src.par_chunks(16 * 1024))
            .for_each(|(d_chunk, s_chunk)| {
                for (d, &s) in d_chunk.iter_mut().zip(s_chunk) {
                    *d = px_to_premul(s);
                }
            });
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = px_to_premul(s);
    }
}

fn precompute_premul_scratch(px: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let mut out = photocraft_raster::scratch::take(px.len(), [0.0f32; 4]);
    fill_premul_adaptive(px, &mut out);
    out
}

fn pure_integer_translation(world_affine: &Affine) -> Option<(i32, i32)> {
    let [a, b, c, d, tx, ty] = world_affine.m;
    if (a - 1.0).abs() > 1e-6
        || b.abs() > 1e-6
        || c.abs() > 1e-6
        || (d - 1.0).abs() > 1e-6
        || !tx.is_finite()
        || !ty.is_finite()
    {
        return None;
    }
    let lo = f64::from(i32::MIN / 4);
    let hi = f64::from(i32::MAX / 4);
    let itx = tx.round().clamp(lo, hi) as i32;
    let ity = ty.round().clamp(lo, hi) as i32;
    if (tx - f64::from(itx)).abs() <= 1e-4 && (ty - f64::from(ity)).abs() <= 1e-4 {
        Some((itx, ity))
    } else {
        None
    }
}

fn render_integer_translated_content(layer: &Layer, rect: Rect, itx: i32, ity: i32, cx: &Ctx) -> Option<Buffer> {
    let src_rect = Rect::new(
        rect.x0.saturating_sub(itx),
        rect.y0.saturating_sub(ity),
        rect.x1.saturating_sub(itx),
        rect.y1.saturating_sub(ity),
    );
    if src_rect.is_empty() {
        return Some(Buffer::transparent(rect));
    }
    let clipped = match rest_source_bounds(layer, cx) {
        Some(bounds) => src_rect.intersect(&bounds),
        None => src_rect,
    };
    if clipped.is_empty() {
        return Some(Buffer::transparent(rect));
    }
    if clipped == src_rect && src_rect.width() == rect.width() && src_rect.height() == rect.height() {
        let mut buf = crate::content::render_content_untransformed(layer, src_rect, cx)?;
        buf.rect = rect;
        return Some(buf);
    }
    let src = crate::content::render_content_untransformed(layer, clipped, cx)?;
    let mut out = Buffer::transparent(rect);
    let dst_w = rect.width() as usize;
    let src_w = clipped.width() as usize;
    let rows = clipped.height() as usize;
    let dx0 = (clipped.x0 + itx - rect.x0) as usize;
    let dy0 = (clipped.y0 + ity - rect.y0) as usize;
    for row in 0..rows {
        let src_start = row * src_w;
        let dst_start = (dy0 + row) * dst_w + dx0;
        if let (Some(s_slice), Some(d_slice)) = (
            src.px.get(src_start..src_start + src_w),
            out.px.get_mut(dst_start..dst_start + src_w),
        ) {
            d_slice.copy_from_slice(s_slice);
        }
    }
    Some(out)
}

#[derive(Clone, Copy)]
struct DownGrid {
    src_rect: Rect,
    w: usize,
    h: usize,
    inv_scale_x: f64,
    inv_scale_y: f64,
}

impl DownGrid {
    fn new(src_rect: Rect, gw: u32, gh: u32) -> Self {
        let rw = f64::from(src_rect.width().max(1));
        let rh = f64::from(src_rect.height().max(1));
        let w = gw.max(1) as usize;
        let h = gh.max(1) as usize;
        Self { src_rect, w, h, inv_scale_x: rw / (w as f64), inv_scale_y: rh / (h as f64) }
    }

    #[inline]
    fn doc_x(self, gx: usize) -> f64 {
        f64::from(self.src_rect.x0) + (gx as f64 + 0.5) * self.inv_scale_x - 0.5
    }

    #[inline]
    fn doc_y(self, gy: usize) -> f64 {
        f64::from(self.src_rect.y0) + (gy as f64 + 0.5) * self.inv_scale_y - 0.5
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_downsampled_band(
    layer: &Layer,
    grid: DownGrid,
    cx: &Ctx,
    gy_start: usize,
    gy_end: usize,
    sy0: i32,
    sy1: i32,
    tile_w: i32,
    out: &mut [[f32; 4]],
) -> Option<()> {
    let mut gx = 0usize;
    while gx < grid.w {
        let sx0 = (grid.doc_x(gx).floor() as i32).clamp(grid.src_rect.x0, grid.src_rect.x1 - 1);
        let mut gx_end = gx + 1;
        let mut sx1 = (sx0 + 2).min(grid.src_rect.x1);
        while gx_end < grid.w {
            let next_x = (grid.doc_x(gx_end).floor() as i32).clamp(grid.src_rect.x0, grid.src_rect.x1 - 1);
            let next_x1 = (next_x + 2).min(grid.src_rect.x1);
            if next_x1.saturating_sub(sx0) > tile_w {
                break;
            }
            sx1 = next_x1;
            gx_end += 1;
        }
        let strip_rect = Rect::new(sx0, sy0, sx1, sy1);
        let strip = crate::content::render_content_untransformed(layer, strip_rect, cx)?;
        let premul = precompute_premul_scratch(&strip.px);
        let pgrid = PremulGrid { rect: strip_rect, stride: strip_rect.width() as usize, px: &premul };
        for y in gy_start..gy_end {
            let dy = grid.doc_y(y);
            let row_off = y * grid.w;
            for x in gx..gx_end {
                let dx = grid.doc_x(x);
                if let Some(dst) = out.get_mut(row_off + x) {
                    *dst = sample_bilinear_premul_grid(pgrid, dx, dy);
                }
            }
        }
        photocraft_raster::scratch::give(premul);
        gx = gx_end;
    }
    Some(())
}

fn render_downscaled_premul(layer: &Layer, src_rect: Rect, gw: u32, gh: u32, cx: &Ctx) -> Option<Vec<[f32; 4]>> {
    let grid = DownGrid::new(src_rect, gw, gh);
    let mut premul = vec![[0.0f32; 4]; grid.w.saturating_mul(grid.h)];
    let rw = src_rect.width().max(1);
    let tile_w = (DOWNSAMPLE_STRIP_PIXELS.min(16_384) as u32).min(rw).max(1) as i32;
    let max_strip_h = (DOWNSAMPLE_STRIP_PIXELS / u64::from(tile_w.max(1) as u32)).clamp(1, 256) as i32;
    let mut gy = 0usize;
    while gy < grid.h {
        let sy0 = (grid.doc_y(gy).floor() as i32).clamp(src_rect.y0, src_rect.y1 - 1);
        let mut gy_end = gy + 1;
        let mut sy1 = (sy0 + 2).min(src_rect.y1);
        while gy_end < grid.h {
            let next_y = (grid.doc_y(gy_end).floor() as i32).clamp(src_rect.y0, src_rect.y1 - 1);
            let next_y1 = (next_y + 2).min(src_rect.y1);
            if next_y1.saturating_sub(sy0) > max_strip_h {
                break;
            }
            sy1 = next_y1;
            gy_end += 1;
        }
        fill_downsampled_band(layer, grid, cx, gy, gy_end, sy0, sy1, tile_w, &mut premul)?;
        gy = gy_end;
    }
    Some(premul)
}

/// Renders `layer`'s content in rest-pose space and resamples it through `world_affine` over `rect`
/// using premultiplied bilinear interpolation, capping intermediate buffers at
/// [`MAX_MOTION_WORK_PIXELS`].
pub(crate) fn render_transformed_content(layer: &Layer, rect: Rect, world_affine: Affine, cx: &Ctx) -> Option<Buffer> {
    if matches!(layer.content, LayerContent::Adjustment(_)) {
        return None;
    }
    if rect.is_empty() {
        return Some(Buffer::transparent(rect));
    }
    if let Some((itx, ity)) = pure_integer_translation(&world_affine) {
        return render_integer_translated_content(layer, rect, itx, ity, cx);
    }
    let inv = world_affine.inverse()?;
    let mapped = transform_rect_bounds(rect, &inv);
    if mapped.is_empty() {
        return Some(Buffer::transparent(rect));
    }
    let mut src_rect = mapped.inflate(2);
    if let Some(bounds) = rest_source_bounds(layer, cx) {
        if bounds.is_empty() {
            return Some(Buffer::transparent(rect));
        }
        src_rect = src_rect.intersect(&bounds);
    }
    if src_rect.is_empty() {
        return Some(Buffer::transparent(rect));
    }

    let (gw, gh, downscaled) = work_grid_dims(src_rect);
    let (premul, from_scratch) = if downscaled {
        (render_downscaled_premul(layer, src_rect, gw, gh, cx)?, false)
    } else {
        let src = crate::content::render_content_untransformed(layer, src_rect, cx)?;
        (precompute_premul_scratch(&src.px), true)
    };
    let grid_rect = if downscaled { Rect::from_xywh(0, 0, gw, gh) } else { src_rect };
    let scale_x = f64::from(gw) / f64::from(src_rect.width().max(1));
    let scale_y = f64::from(gh) / f64::from(src_rect.height().max(1));
    let src_x0 = f64::from(src_rect.x0);
    let src_y0 = f64::from(src_rect.y0);
    let src_x1 = src_x0 + f64::from(src_rect.width());
    let src_y1 = src_y0 + f64::from(src_rect.height());
    let max_sx = gw.saturating_sub(1) as f64;
    let max_sy = gh.saturating_sub(1) as f64;

    let mut out = Buffer::transparent(rect);
    let ow = rect.width() as usize;
    {
        let pgrid = PremulGrid { rect: grid_rect, stride: grid_rect.width() as usize, px: &premul };
        let eval_row = |ry: usize, row: &mut [[f32; 4]]| {
            let y = f64::from(rect.y0 + ry as i32) + 0.5;
            for (rx, dst) in row.iter_mut().enumerate() {
                let x = f64::from(rect.x0 + rx as i32) + 0.5;
                let sp = inv.apply(Point::new(x, y));
                let (sx, sy) = if downscaled {
                    let mut sx = (sp.x - src_x0) * scale_x - 0.5;
                    let mut sy = (sp.y - src_y0) * scale_y - 0.5;
                    if (src_x0..=src_x1).contains(&sp.x) && (src_y0..=src_y1).contains(&sp.y) {
                        sx = sx.clamp(0.0, max_sx);
                        sy = sy.clamp(0.0, max_sy);
                    }
                    (sx, sy)
                } else {
                    (sp.x - 0.5, sp.y - 0.5)
                };
                *dst = unpremultiply(sample_bilinear_premul_grid(pgrid, sx, sy));
            }
        };

        let out_area = u64::from(rect.width()).saturating_mul(u64::from(rect.height()));
        #[cfg(not(target_arch = "wasm32"))]
        let ran_par = if out_area > SMALL_TILE_PIXELS {
            use rayon::prelude::*;
            out.px.par_chunks_mut(ow).enumerate().for_each(|(ry, row)| eval_row(ry, row));
            true
        } else {
            false
        };
        #[cfg(target_arch = "wasm32")]
        let ran_par = {
            let _ = out_area;
            false
        };
        if !ran_par {
            for (ry, row) in out.px.chunks_mut(ow).enumerate() {
                eval_row(ry, row);
            }
        }
    }
    if from_scratch {
        photocraft_raster::scratch::give(premul);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use photocraft_color::{BlendMode, Color, ColorMode, PixelFormat, SampleType};
    use photocraft_doc::effects::{Contour, Effect, FxCommon, Shadow};
    use photocraft_doc::{
        AnimChannelId, AnimFxTiming, AnimFxWave, CameraInterp, Document, Layer, LayerAnimFx, LayerContent, LayerMotion, ScalarKey, Timeline,
    };
    use photocraft_geom::{Point, Rect, Size};
    use photocraft_raster::Surface;

    use super::*;
    use crate::fx_cache::{effect_maps_with_motion, purge_effect_cache};
    use crate::{Ctx, cmyk, pattern, render_at_frame, render_tiled_at_frame};

    fn make_doc(w: u32, h: u32, duration: usize) -> Document {
        let mut doc = Document::new("motion-test", Size::new(w, h), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration, current: 0, work_start: 0, work_end: duration, ..Default::default() });
        doc
    }

    fn alpha_centroid(buf: &Buffer) -> (f64, f64, f64) {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sw = 0.0;
        let w = buf.rect.width() as usize;
        for (i, p) in buf.px.iter().enumerate() {
            let a = f64::from(p[3]);
            if a > 1e-4 {
                let x = f64::from(buf.rect.x0 + (i % w) as i32) + 0.5;
                let y = f64::from(buf.rect.y0 + (i / w) as i32) + 0.5;
                sx += x * a;
                sy += y * a;
                sw += a;
            }
        }
        if sw > 0.0 { (sx / sw, sy / sw, sw) } else { (0.0, 0.0, 0.0) }
    }

    #[test]
    fn layer_motion_translates_scales_rotates_around_pivot_and_multiplies_opacity() {
        let mut doc = make_doc(64, 64, 24);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        // 8x4 red bar at x=28..36, y=16..20 (center = (32, 18)).
        surf.fill_rect(Rect::new(28, 16, 36, 20), &[1.0, 0.0, 0.0, 1.0]);
        let mut layer = Layer::new("Bar", LayerContent::Raster(surf));
        layer.opacity = 0.8;

        let mut motion = LayerMotion { enabled: true, pivot: Some([32.0, 32.0]), ..Default::default() };
        // Frame 0: translate (+10, +6).
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 10.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 0, value: 6.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::ScaleX, ScalarKey { frame: 0, value: 1.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::ScaleY, ScalarKey { frame: 0, value: 1.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::Opacity, ScalarKey { frame: 0, value: 0.5, interp: CameraInterp::Hold, breakdown: false });

        // Frame 4: 90 deg rotation around pivot (32, 32), zero translation.
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 4, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 4, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 4, value: 90.0, interp: CameraInterp::Hold, breakdown: false });

        // Frame 8: 2x scale around pivot (32, 32), rotation 0, opacity 1.0.
        motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 8, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::ScaleX, ScalarKey { frame: 8, value: 2.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::ScaleY, ScalarKey { frame: 8, value: 2.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::Opacity, ScalarKey { frame: 8, value: 1.0, interp: CameraInterp::Hold, breakdown: false });

        layer.anim_motion = Some(Box::new(motion));
        doc.layers.push(layer);

        // Frame 0: bar moves to x=38..46, y=22..26 with effective opacity = 0.8 * 0.5 = 0.4.
        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let p_in = f0.get(42, 24);
        assert!((p_in[0] - 1.0).abs() < 1e-3 && (p_in[3] - 0.4).abs() < 1e-2, "expected translated alpha 0.4, got {p_in:?}");
        assert!(f0.get(32, 18)[3] < 1e-3, "rest-pose position should be empty after translation");

        // Frame 4: 90 deg rotation around (32, 32) maps center (32, 18) -> offset (0, -14) -> (+14, 0) -> (46, 32).
        let f4 = render_at_frame(&doc, doc.bounds(), 4);
        let p_rot = f4.get(46, 32);
        assert!((p_rot[0] - 1.0).abs() < 1e-3 && (p_rot[3] - 0.4).abs() < 1e-2, "expected rotated bar at (46, 32), got {p_rot:?}");
        assert!(f4.get(32, 18)[3] < 1e-3);

        // Tile independence: tile=16 vs tile=256 produce identical pixels.
        let tiled_small = render_tiled_at_frame(&doc, doc.bounds(), 16, 4);
        let tiled_big = render_tiled_at_frame(&doc, doc.bounds(), 256, 4);
        assert_eq!(tiled_small.px, tiled_big.px, "motion rendering must be tile-independent");

        // Frame 8: 2x scale around (32, 32) maps [28..36] x [16..20] -> [24..40] x [0..8] with alpha 0.8.
        let f8 = render_at_frame(&doc, doc.bounds(), 8);
        let p_scale = f8.get(32, 4);
        assert!((p_scale[0] - 1.0).abs() < 1e-3 && (p_scale[3] - 0.8).abs() < 1e-2, "expected 2x scaled bar at (32, 4), got {p_scale:?}");
        assert!(f8.get(32, 18)[3] < 1e-3);

        // Disabling motion restores exact rest pose.
        doc.layers[0].anim_motion.as_mut().expect("motion").enabled = false;
        let rest = render_at_frame(&doc, doc.bounds(), 4);
        let p_rest = rest.get(32, 18);
        assert!((p_rest[0] - 1.0).abs() < 1e-3 && (p_rest[3] - 0.8).abs() < 1e-2, "disabled motion must restore rest pose, got {p_rest:?}");
    }

    #[test]
    fn cutout_rig_passthrough_group_composes_hierarchy_without_clipping() {
        let mut doc = make_doc(128, 128, 24);

        // Hand painted off-canvas at x=-24..-16, y=56..64 (rest centroid = (-20, 60)).
        let mut hand_surf = Surface::new(PixelFormat::RGBA8);
        hand_surf.fill_rect(Rect::new(-24, 56, -16, 64), &[0.2, 0.9, 0.3, 1.0]);
        let hand = Layer::new("Hand", LayerContent::Raster(hand_surf));
        let hand_id = hand.id;

        // Forearm PassThrough group rotates +90 deg around elbow (-20, 40) -> maps (-20, 60) to (-40, 40).
        let mut forearm = Layer::group("Forearm", vec![hand]);
        assert_eq!(forearm.blend, BlendMode::PassThrough);
        let mut forearm_motion = LayerMotion { enabled: true, pivot: Some([-20.0, 40.0]), ..Default::default() };
        forearm_motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 0, value: 90.0, interp: CameraInterp::Hold, breakdown: false });
        forearm.anim_motion = Some(Box::new(forearm_motion));

        // Arm PassThrough group translates (+100, +24) and rotates +45 deg around shoulder (10, 40).
        let mut arm = Layer::group("Arm", vec![forearm]);
        assert_eq!(arm.blend, BlendMode::PassThrough);
        let mut arm_motion = LayerMotion { enabled: true, pivot: Some([10.0, 40.0]), ..Default::default() };
        arm_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 100.0, interp: CameraInterp::Hold, breakdown: false });
        arm_motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 0, value: 24.0, interp: CameraInterp::Hold, breakdown: false });
        arm_motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 0, value: 45.0, interp: CameraInterp::Hold, breakdown: false });
        arm.anim_motion = Some(Box::new(arm_motion));

        doc.layers.push(arm);

        let expected = layer_world_affine(&doc, hand_id, 0).apply(Point::new(-20.0, 60.0));
        assert!(
            expected.x > 16.0 && expected.x < 112.0 && expected.y > 16.0 && expected.y < 112.0,
            "off-canvas hand should land comfortably on-canvas: {expected:?}"
        );

        let rendered = render_at_frame(&doc, doc.bounds(), 0);
        let (cx, cy, weight) = alpha_centroid(&rendered);
        assert!(weight > 50.0, "off-canvas art transformed onto canvas must render without clipping, weight={weight}");
        assert!(
            (cx - expected.x).abs() < 1.0 && (cy - expected.y).abs() < 1.0,
            "rendered centroid ({cx:.2}, {cy:.2}) must match layer_world_affine ({:.2}, {:.2})",
            expected.x,
            expected.y
        );
    }

    #[test]
    fn layer_motion_keyed_anim_fx_and_drop_shadow_follow_transform_with_held_cache() {
        purge_effect_cache();

        // Part A: keying FxWaveAmplitude changes Wave displacement across frames.
        let mut fx_doc = make_doc(64, 64, 24);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(28, 12, 36, 52), &[0.9, 0.3, 0.1, 1.0]);
        let mut fx_layer = Layer::new("Wavy", LayerContent::Raster(surf));
        fx_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 0.0, phase_offset: 0.25, seamless_loop: false, ..Default::default() },
            wave: AnimFxWave { enabled: true, amplitude_px: 0.0, wavelength_px: 32.0, frequency_hz: 1.0, angle_deg: 90.0, ..Default::default() },
            ..Default::default()
        }));
        let mut fx_motion = LayerMotion::default();
        fx_motion.set_key(AnimChannelId::FxWaveAmplitude, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        fx_motion.set_key(AnimChannelId::FxWaveAmplitude, ScalarKey { frame: 4, value: 12.0, interp: CameraInterp::Hold, breakdown: false });
        fx_layer.anim_motion = Some(Box::new(fx_motion));
        fx_doc.layers.push(fx_layer);

        let fx_f0 = render_at_frame(&fx_doc, fx_doc.bounds(), 0);
        let fx_f4 = render_at_frame(&fx_doc, fx_doc.bounds(), 4);
        let max_diff = fx_f0
            .px
            .iter()
            .zip(&fx_f4.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff > 0.25, "keyed FxWaveAmplitude must alter rendered displacement, max_diff={max_diff}");

        // Part B: Drop Shadow moves with transformed layer and fx_cache reuses maps across held frames.
        let mut ds_doc = make_doc(96, 96, 24);
        let mut box_surf = Surface::new(PixelFormat::RGBA8);
        box_surf.fill_rect(Rect::new(16, 16, 32, 32), &[1.0, 1.0, 1.0, 1.0]);
        let mut ds_layer = Layer::new("Box", LayerContent::Raster(box_surf));
        ds_layer.effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            color: Color::rgb(0.0, 0.0, 0.0),
            angle: 135.0,
            use_global_light: false,
            distance: 8.0,
            spread: 0.0,
            size: 2.0,
            contour: Contour::Linear,
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        let mut ds_motion = LayerMotion::default();
        ds_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        ds_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 2, value: 36.0, interp: CameraInterp::Hold, breakdown: false });
        ds_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 6, value: 48.0, interp: CameraInterp::Hold, breakdown: false });
        ds_layer.anim_motion = Some(Box::new(ds_motion));
        ds_doc.layers.push(ds_layer);

        let r0 = render_at_frame(&ds_doc, ds_doc.bounds(), 0);
        let r2 = render_at_frame(&ds_doc, ds_doc.bounds(), 2);
        // At frame 0, shadow casts down-right from [16..32] around (36, 36); at frame 2, around (72, 36).
        assert!(r0.get(36, 36)[3] > 0.2, "expected drop shadow at rest pose around (36, 36), got {:?}", r0.get(36, 36));
        assert!(r2.get(36, 36)[3] < 0.05, "rest-pose shadow should move away at frame 2, got {:?}", r2.get(36, 36));
        assert!(r2.get(72, 36)[3] > 0.2, "drop shadow must follow transformed layer to (72, 36), got {:?}", r2.get(72, 36));

        // Held frames 2 and 4 share the exact same cached FxMaps allocation.
        let patterns = pattern::PreparedPatterns::new(&ds_doc.patterns, pattern::PREPARED_PATTERN_BYTES);
        let cx2 = Ctx::for_doc_at_frame(&ds_doc, &patterns, 2);
        let cx4 = Ctx::for_doc_at_frame(&ds_doc, &patterns, 4);
        let cx6 = Ctx::for_doc_at_frame(&ds_doc, &patterns, 6);
        let w2 = layer_local_affine(&ds_doc.layers[0], ds_doc.bounds(), 2);
        let w4 = layer_local_affine(&ds_doc.layers[0], ds_doc.bounds(), 4);
        let w6 = layer_local_affine(&ds_doc.layers[0], ds_doc.bounds(), 6);
        let m2 = effect_maps_with_motion(&ds_doc.layers[0], ds_doc.bounds(), w2, &cx2);
        let m4 = effect_maps_with_motion(&ds_doc.layers[0], ds_doc.bounds(), w4, &cx4);
        let m6 = effect_maps_with_motion(&ds_doc.layers[0], ds_doc.bounds(), w6, &cx6);
        assert!(Arc::ptr_eq(&m2, &m4), "held motion frames must reuse cached FxMaps");
        assert!(!Arc::ptr_eq(&m2, &m6), "moved motion frame must build distinct FxMaps");
    }

    #[test]
    fn cmyk_doc_with_active_anim_motion_defers_to_rgb_compositor() {
        let mut doc = Document::new("cmyk-motion", Size::new(32, 32), ColorMode::Cmyk, SampleType::U8);
        let mut layer = Layer::raster("Ink", PixelFormat::CMYKA8);
        layer.surface_mut().expect("cmyk").fill_rect(Rect::new(4, 4, 20, 20), &[0.5, 0.2, 0.0, 0.1, 1.0]);
        doc.layers.push(layer);

        assert!(cmyk::supports(&doc));
        assert!(cmyk::split::supports(&doc));

        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 8.0, interp: CameraInterp::Linear, breakdown: false });
        doc.layers[0].anim_motion = Some(Box::new(motion));

        assert!(!cmyk::supports(&doc), "cmyk::supports must return false when anim_motion is active");
        assert!(!cmyk::split::supports(&doc), "cmyk::split::supports must return false when anim_motion is active");

        doc.layers[0].anim_motion.as_mut().expect("motion").enabled = false;
        assert!(cmyk::supports(&doc));
        assert!(cmyk::split::supports(&doc));
    }

    #[test]
    fn opacity_fade_reuses_drop_shadow_fx_cache_and_offcanvas_wave_slides_in() {
        purge_effect_cache();

        // (a) Animating Opacity from 0.2 to 0.9 on a Drop Shadow layer reuses the exact same Arc<FxMaps>.
        let mut ds_doc = make_doc(64, 64, 24);
        let mut box_surf = Surface::new(PixelFormat::RGBA8);
        box_surf.fill_rect(Rect::new(16, 16, 36, 36), &[1.0, 0.9, 0.2, 1.0]);
        let mut ds_layer = Layer::new("FadeBox", LayerContent::Raster(box_surf));
        ds_layer.effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            color: Color::rgb(0.0, 0.0, 0.0),
            angle: 135.0,
            use_global_light: false,
            distance: 6.0,
            spread: 0.0,
            size: 2.0,
            contour: Contour::Linear,
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        let mut fade_motion = LayerMotion::default();
        fade_motion.set_key(AnimChannelId::Opacity, ScalarKey { frame: 0, value: 0.2, interp: CameraInterp::Linear, breakdown: false });
        fade_motion.set_key(AnimChannelId::Opacity, ScalarKey { frame: 10, value: 0.9, interp: CameraInterp::Linear, breakdown: false });
        ds_layer.anim_motion = Some(Box::new(fade_motion));
        ds_doc.layers.push(ds_layer);

        let patterns = pattern::PreparedPatterns::new(&ds_doc.patterns, pattern::PREPARED_PATTERN_BYTES);
        let cx0 = Ctx::for_doc_at_frame(&ds_doc, &patterns, 0);
        let cx5 = Ctx::for_doc_at_frame(&ds_doc, &patterns, 5);
        let cx10 = Ctx::for_doc_at_frame(&ds_doc, &patterns, 10);
        let w0 = layer_local_affine(&ds_doc.layers[0], ds_doc.bounds(), 0);
        let w5 = layer_local_affine(&ds_doc.layers[0], ds_doc.bounds(), 5);
        let w10 = layer_local_affine(&ds_doc.layers[0], ds_doc.bounds(), 10);
        let m0 = effect_maps_with_motion(&ds_doc.layers[0], ds_doc.bounds(), w0, &cx0);
        let m5 = effect_maps_with_motion(&ds_doc.layers[0], ds_doc.bounds(), w5, &cx5);
        let m10 = effect_maps_with_motion(&ds_doc.layers[0], ds_doc.bounds(), w10, &cx10);
        assert!(Arc::ptr_eq(&m0, &m5), "opacity fade must reuse cached Drop Shadow FxMaps at mid frame");
        assert!(Arc::ptr_eq(&m0, &m10), "opacity fade must reuse cached Drop Shadow FxMaps across full fade");

        let r0 = render_at_frame(&ds_doc, ds_doc.bounds(), 0);
        let r10 = render_at_frame(&ds_doc, ds_doc.bounds(), 10);
        assert!(r0.get(26, 26)[3] < 0.3 && r10.get(26, 26)[3] > 0.8, "opacity fade must still modulate rendered alpha");

        // (b) Off-canvas raster art with Wave Anim FX slid onto canvas via LayerMotion retains displaced Wave pixels.
        let mut wave_doc = make_doc(64, 64, 24);
        let mut off_surf = Surface::new(PixelFormat::RGBA8);
        off_surf.fill_rect(Rect::new(-40, 12, -32, 52), &[0.2, 0.7, 1.0, 1.0]);
        let mut off_layer = Layer::new("OffCanvasWave", LayerContent::Raster(off_surf));
        off_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 0.0, phase_offset: 0.25, seamless_loop: false, ..Default::default() },
            wave: AnimFxWave { enabled: true, amplitude_px: 10.0, wavelength_px: 32.0, frequency_hz: 1.0, angle_deg: 90.0, ..Default::default() },
            ..Default::default()
        }));
        let mut slide_motion = LayerMotion::default();
        slide_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 68.0, interp: CameraInterp::Hold, breakdown: false });
        off_layer.anim_motion = Some(Box::new(slide_motion));
        wave_doc.layers.push(off_layer);

        let with_wave = render_at_frame(&wave_doc, wave_doc.bounds(), 0);
        let (_, _, wave_weight) = alpha_centroid(&with_wave);
        assert!(wave_weight > 200.0, "off-canvas wavy layer slid onto canvas must render full pixels, weight={wave_weight}");

        wave_doc.layers[0].anim_fx.as_deref_mut().expect("anim_fx").enabled = false;
        let without_wave = render_at_frame(&wave_doc, wave_doc.bounds(), 0);
        let max_diff = with_wave
            .px
            .iter()
            .zip(&without_wave.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff > 0.3, "off-canvas art slid onto canvas must retain visible Wave displacement, max_diff={max_diff}");
    }

    #[test]
    fn integer_translation_fast_path_matches_general_resample_and_handles_partial_overlap() {
        let mut doc = make_doc(64, 64, 24);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        // Interior multi-color patch with opaque and semi-transparent quadrants.
        surf.fill_rect(Rect::new(10, 20, 20, 30), &[0.9, 0.1, 0.2, 1.0]);
        surf.fill_rect(Rect::new(20, 20, 30, 30), &[0.1, 0.8, 0.3, 0.5]);
        surf.fill_rect(Rect::new(10, 30, 20, 40), &[0.2, 0.3, 0.95, 1.0]);
        surf.fill_rect(Rect::new(20, 30, 30, 40), &[0.95, 0.85, 0.1, 0.75]);
        // Partially off-canvas patch after (+17, -9): moves to x=57..77, y=-5..15 (clips right & top).
        surf.fill_rect(Rect::new(40, 4, 60, 24), &[0.75, 0.2, 0.85, 1.0]);
        surf.fill_rect(Rect::new(42, 12, 50, 20), &[0.15, 0.65, 0.9, 0.6]);

        let rest_layer = Layer::new("MultiColor", LayerContent::Raster(surf));
        doc.layers.push(rest_layer);
        let rest_rendered = render_at_frame(&doc, doc.bounds(), 0);

        // Integer translation (+17, -9) triggers pure integer-translation fast path.
        let mut int_motion = LayerMotion { enabled: true, ..Default::default() };
        int_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 17.0, interp: CameraInterp::Hold, breakdown: false });
        int_motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 0, value: -9.0, interp: CameraInterp::Hold, breakdown: false });
        doc.layers[0].anim_motion = Some(Box::new(int_motion));

        let fast_full = render_at_frame(&doc, doc.bounds(), 0);
        let fast_tiled = render_tiled_at_frame(&doc, doc.bounds(), 16, 0);
        assert_eq!(fast_full.px, fast_tiled.px, "integer fast path must be tile-independent across full and clipped tiles");

        // Subpixel-perturbed translation (+17.001, -9.0) bypasses fast path and exercises general resample + scratch.
        let mut sub_motion = LayerMotion { enabled: true, ..Default::default() };
        sub_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 17.001, interp: CameraInterp::Hold, breakdown: false });
        sub_motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 0, value: -9.0, interp: CameraInterp::Hold, breakdown: false });
        doc.layers[0].anim_motion = Some(Box::new(sub_motion));
        let general_full = render_at_frame(&doc, doc.bounds(), 0);

        // Every pixel must match the general path within 1e-2 in premultiplied space (and straight space where covered).
        for y in 0..64 {
            for x in 0..64 {
                let f = fast_full.get(x, y);
                let g = general_full.get(x, y);
                let fp = px_to_premul(f);
                let gp = px_to_premul(g);
                for c in 0..4 {
                    assert!(
                        (fp[c] - gp[c]).abs() < 1e-2,
                        "premul mismatch at ({x}, {y}) ch={c}: fast={f:?}, general={g:?}"
                    );
                }
                if f[3] > 0.01 {
                    for c in 0..4 {
                        assert!(
                            (f[c] - g[c]).abs() < 1e-2,
                            "straight mismatch at covered ({x}, {y}) ch={c}: fast={f:?}, general={g:?}"
                        );
                    }
                }
            }
        }

        // Exact interior & clipped-overlap pixels match the untransformed source patch bit-for-bit.
        for y in 20..40 {
            for x in 10..30 {
                assert_eq!(
                    fast_full.get(x + 17, y - 9),
                    rest_rendered.get(x, y),
                    "interior pixel ({x}, {y}) -> ({}, {}) must match source bit-for-bit",
                    x + 17,
                    y - 9
                );
            }
        }
        for y in 9..24 {
            for x in 40..47 {
                assert_eq!(
                    fast_full.get(x + 17, y - 9),
                    rest_rendered.get(x, y),
                    "partially-clipped overlap pixel ({x}, {y}) -> ({}, {}) must match source bit-for-bit",
                    x + 17,
                    y - 9
                );
            }
        }
        assert_eq!(fast_full.get(15, 25), [0.0; 4], "vacated rest-pose region must be transparent");
    }
}
