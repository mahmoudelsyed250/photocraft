//! Bilinear and bicubic resampling, motion blur, crop-first rendering, and HUD-pinned compositing for 2D cameras.

use photocraft_doc::{CameraPose, CameraTrack, Document, Layer, LayerContent};
use photocraft_geom::{Point, Rect, Size};

use crate::Buffer;

pub(crate) const CROP_RENDER_MAX_PIXELS: u64 = 4_194_304;

/// Resampling filter quality for 2D camera rendering and playblast export.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CameraResampleQuality {
    #[default]
    Bilinear,
    Bicubic,
}

pub(crate) fn clamp_px(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
pub(crate) fn px_to_premul(p: [f32; 4]) -> [f32; 4] {
    let a = clamp_px(p[3]);
    [clamp_px(p[0]) * a, clamp_px(p[1]) * a, clamp_px(p[2]) * a, a]
}

fn read_premul(src: &Buffer, x: i32, y: i32) -> [f32; 4] {
    if x < src.rect.x0 || x >= src.rect.x1 || y < src.rect.y0 || y >= src.rect.y1 {
        return [0.0; 4];
    }
    px_to_premul(src.get(x, y))
}

#[inline]
fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

#[derive(Clone, Copy)]
pub(crate) struct PremulGrid<'a> {
    pub(crate) rect: Rect,
    pub(crate) stride: usize,
    pub(crate) px: &'a [[f32; 4]],
}

impl PremulGrid<'_> {
    #[inline]
    fn read(self, x: i32, y: i32) -> [f32; 4] {
        if x < self.rect.x0 || x >= self.rect.x1 || y < self.rect.y0 || y >= self.rect.y1 {
            return [0.0; 4];
        }
        let idx = (y - self.rect.y0) as usize * self.stride + (x - self.rect.x0) as usize;
        self.px.get(idx).copied().unwrap_or([0.0; 4])
    }
}

pub(crate) fn precompute_premul(px: &[[f32; 4]]) -> Vec<[f32; 4]> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        let mut out = vec![[0.0f32; 4]; px.len()];
        out.par_chunks_mut(16 * 1024)
            .zip(px.par_chunks(16 * 1024))
            .for_each(|(dst, src)| {
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = px_to_premul(s);
                }
            });
        out
    }
    #[cfg(target_arch = "wasm32")]
    {
        px.iter().copied().map(px_to_premul).collect()
    }
}

pub(crate) fn sample_bicubic_premul_grid(grid: PremulGrid<'_>, sx: f64, sy: f64) -> [f32; 4] {
    if !sx.is_finite() || !sy.is_finite() {
        return [0.0; 4];
    }
    let x0 = sx.floor();
    let y0 = sy.floor();
    let fx = (sx - x0) as f32;
    let fy = (sy - y0) as f32;
    let ix = x0.clamp(f64::from(i32::MIN + 4), f64::from(i32::MAX - 4)) as i32;
    let iy = y0.clamp(f64::from(i32::MIN + 4), f64::from(i32::MAX - 4)) as i32;
    let wx = catmull_rom_weights(fx);
    let wy = catmull_rom_weights(fy);

    let mut acc = [0.0f32; 4];
    let interior = ix > grid.rect.x0 && ix + 2 < grid.rect.x1 && iy > grid.rect.y0 && iy + 2 < grid.rect.y1;
    if interior {
        let x_start = (ix - 1 - grid.rect.x0) as usize;
        let y_start = (iy - 1 - grid.rect.y0) as usize;
        for (ry, &wy_val) in wy.iter().enumerate() {
            let row_off = (y_start + ry) * grid.stride + x_start;
            let Some(row_slice) = grid.px.get(row_off..row_off + 4) else {
                continue;
            };
            let mut row_acc = [0.0f32; 4];
            for (&p, &wx_val) in row_slice.iter().zip(&wx) {
                row_acc[0] += p[0] * wx_val;
                row_acc[1] += p[1] * wx_val;
                row_acc[2] += p[2] * wx_val;
                row_acc[3] += p[3] * wx_val;
            }
            acc[0] += row_acc[0] * wy_val;
            acc[1] += row_acc[1] * wy_val;
            acc[2] += row_acc[2] * wy_val;
            acc[3] += row_acc[3] * wy_val;
        }
    } else {
        for (ry, &wy_val) in wy.iter().enumerate() {
            let sy_i = iy - 1 + ry as i32;
            let mut row_acc = [0.0f32; 4];
            for (rx, &wx_val) in wx.iter().enumerate() {
                let p = grid.read(ix - 1 + rx as i32, sy_i);
                row_acc[0] += p[0] * wx_val;
                row_acc[1] += p[1] * wx_val;
                row_acc[2] += p[2] * wx_val;
                row_acc[3] += p[3] * wx_val;
            }
            acc[0] += row_acc[0] * wy_val;
            acc[1] += row_acc[1] * wy_val;
            acc[2] += row_acc[2] * wy_val;
            acc[3] += row_acc[3] * wy_val;
        }
    }
    let a = acc[3].clamp(0.0, 1.0);
    [acc[0].clamp(0.0, a), acc[1].clamp(0.0, a), acc[2].clamp(0.0, a), a]
}

pub(crate) fn sample_bilinear_premul_grid(grid: PremulGrid<'_>, sx: f64, sy: f64) -> [f32; 4] {
    if !sx.is_finite() || !sy.is_finite() {
        return [0.0; 4];
    }
    let x0 = sx.floor();
    let y0 = sy.floor();
    let fx = (sx - x0) as f32;
    let fy = (sy - y0) as f32;
    let ix = x0.clamp(f64::from(i32::MIN + 2), f64::from(i32::MAX - 2)) as i32;
    let iy = y0.clamp(f64::from(i32::MIN + 2), f64::from(i32::MAX - 2)) as i32;

    let (p00, p10, p01, p11) = if ix >= grid.rect.x0 && ix + 1 < grid.rect.x1 && iy >= grid.rect.y0 && iy + 1 < grid.rect.y1 {
        let off0 = (iy - grid.rect.y0) as usize * grid.stride + (ix - grid.rect.x0) as usize;
        let off1 = off0 + grid.stride;
        (
            grid.px.get(off0).copied().unwrap_or([0.0; 4]),
            grid.px.get(off0 + 1).copied().unwrap_or([0.0; 4]),
            grid.px.get(off1).copied().unwrap_or([0.0; 4]),
            grid.px.get(off1 + 1).copied().unwrap_or([0.0; 4]),
        )
    } else {
        (grid.read(ix, iy), grid.read(ix + 1, iy), grid.read(ix, iy + 1), grid.read(ix + 1, iy + 1))
    };

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
        p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
    ]
}

fn sample_bilinear_premul(src: &Buffer, sx: f64, sy: f64) -> [f32; 4] {
    if !sx.is_finite() || !sy.is_finite() {
        return [0.0; 4];
    }
    let x0 = sx.floor();
    let y0 = sy.floor();
    let fx = (sx - x0) as f32;
    let fy = (sy - y0) as f32;
    let ix = x0.clamp(f64::from(i32::MIN + 2), f64::from(i32::MAX - 2)) as i32;
    let iy = y0.clamp(f64::from(i32::MIN + 2), f64::from(i32::MAX - 2)) as i32;

    let p00 = read_premul(src, ix, iy);
    let p10 = read_premul(src, ix + 1, iy);
    let p01 = read_premul(src, ix, iy + 1);
    let p11 = read_premul(src, ix + 1, iy + 1);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
        p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
    ]
}

pub(crate) fn unpremultiply(premul: [f32; 4]) -> [f32; 4] {
    let a = premul[3];
    if a <= 1e-6 {
        return [0.0; 4];
    }
    let inv_a = 1.0 / a;
    [(premul[0] * inv_a).clamp(0.0, 1.0), (premul[1] * inv_a).clamp(0.0, 1.0), (premul[2] * inv_a).clamp(0.0, 1.0), a.clamp(0.0, 1.0)]
}

fn resample_poses(src: &Buffer, doc_size: Size, poses: &[CameraPose], out_w: u32, out_h: u32, is_doc_crop: bool, quality: CameraResampleQuality) -> Buffer {
    if out_w == 0 || out_h == 0 || src.rect.is_empty() || doc_size.is_empty() || poses.is_empty() {
        return Buffer::transparent(Rect::EMPTY);
    }
    let pixels = u64::from(out_w).saturating_mul(u64::from(out_h));
    if pixels > crate::MAX_RENDER_PIXELS {
        return Buffer::transparent(Rect::EMPTY);
    }
    let mut out = Buffer::transparent(Rect::from_xywh(0, 0, out_w, out_h));
    let out_size = Size::new(out_w, out_h);
    let affines: Vec<_> = poses.iter().map(|p| p.doc_from_viewport_affine(doc_size, out_size)).collect();
    let (scale_x, scale_y, src_x0, src_y0) = if is_doc_crop {
        (1.0, 1.0, 0.0, 0.0)
    } else {
        (
            f64::from(src.rect.width()) / f64::from(doc_size.width),
            f64::from(src.rect.height()) / f64::from(doc_size.height),
            f64::from(src.rect.x0),
            f64::from(src.rect.y0),
        )
    };
    let inv_samples = 1.0 / affines.len() as f32;
    let ow = out_w as usize;
    let premul_buf = if quality == CameraResampleQuality::Bicubic || affines.len() > 1 {
        Some(precompute_premul(&src.px))
    } else {
        None
    };
    let premul_grid = premul_buf.as_deref().map(|px| PremulGrid {
        rect: src.rect,
        stride: src.rect.width() as usize,
        px,
    });

    let render_row = |oy: usize, row: &mut [[f32; 4]]| {
        let py = oy as f64 + 0.5;
        for (ox, dst) in row.iter_mut().enumerate() {
            let vp_pt = Point::new(ox as f64 + 0.5, py);
            let mut acc = [0.0f32; 4];
            for aff in &affines {
                let doc_pt = aff.apply(vp_pt);
                let sx = src_x0 + doc_pt.x * scale_x - 0.5;
                let sy = src_y0 + doc_pt.y * scale_y - 0.5;
                let s = match (quality, premul_grid) {
                    (CameraResampleQuality::Bicubic, Some(grid)) => sample_bicubic_premul_grid(grid, sx, sy),
                    (CameraResampleQuality::Bilinear, Some(grid)) => sample_bilinear_premul_grid(grid, sx, sy),
                    (_, None) => sample_bilinear_premul(src, sx, sy),
                };
                acc[0] += s[0];
                acc[1] += s[1];
                acc[2] += s[2];
                acc[3] += s[3];
            }
            *dst = unpremultiply([acc[0] * inv_samples, acc[1] * inv_samples, acc[2] * inv_samples, acc[3] * inv_samples]);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.px.par_chunks_mut(ow).enumerate().for_each(|(oy, row)| render_row(oy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (oy, row) in out.px.chunks_mut(ow).enumerate() {
            render_row(oy, row);
        }
    }
    out
}

/// Resamples `src` (representing `doc_size`) through `pose` into an `out_w × out_h` buffer.
pub fn apply_camera_to_buffer(src: &Buffer, doc_size: Size, pose: CameraPose, out_w: u32, out_h: u32) -> Buffer {
    apply_camera_to_buffer_with_quality(src, doc_size, pose, out_w, out_h, CameraResampleQuality::Bilinear)
}

/// Resamples `src` (representing `doc_size`) through `pose` using `quality`.
pub fn apply_camera_to_buffer_with_quality(
    src: &Buffer,
    doc_size: Size,
    pose: CameraPose,
    out_w: u32,
    out_h: u32,
    quality: CameraResampleQuality,
) -> Buffer {
    resample_poses(src, doc_size, &[pose], out_w, out_h, false, quality)
}

/// Resamples `src` across multiple sub-frame `poses` and averages them in premultiplied alpha.
pub fn apply_camera_motion_blur_to_buffer(src: &Buffer, doc_size: Size, poses: &[CameraPose], out_w: u32, out_h: u32) -> Buffer {
    apply_camera_motion_blur_to_buffer_with_quality(src, doc_size, poses, out_w, out_h, CameraResampleQuality::Bilinear)
}

/// Resamples `src` across multiple sub-frame `poses` using `quality` and averages them in premultiplied alpha.
pub fn apply_camera_motion_blur_to_buffer_with_quality(
    src: &Buffer,
    doc_size: Size,
    poses: &[CameraPose],
    out_w: u32,
    out_h: u32,
    quality: CameraResampleQuality,
) -> Buffer {
    resample_poses(src, doc_size, poses, out_w, out_h, false, quality)
}

pub(crate) fn hide_ignored_layers(layers: &mut [Layer]) {
    for l in layers {
        if l.ignore_camera {
            l.visible = false;
            continue;
        }
        if let LayerContent::Group(g) = &mut l.content {
            hide_ignored_layers(&mut g.children);
        }
    }
}

fn keep_only_ignored_layers(layers: &mut [Layer], ancestor_ignored: bool) -> bool {
    let mut any_visible = false;
    for l in layers {
        if !l.visible {
            continue;
        }
        let own_ignored = ancestor_ignored || l.ignore_camera;
        if own_ignored {
            any_visible = true;
            continue;
        }
        if let LayerContent::Group(g) = &mut l.content {
            let child_visible = keep_only_ignored_layers(&mut g.children, false);
            l.visible = child_visible;
            any_visible |= child_visible;
        } else {
            l.visible = false;
        }
    }
    any_visible
}

fn extract_hud_doc(doc: &Document) -> Document {
    let mut hud = doc.clone();
    keep_only_ignored_layers(&mut hud.layers, false);
    hud
}

fn split_scene_and_hud(doc: &Document) -> (Document, Document) {
    let mut scene = doc.clone();
    hide_ignored_layers(&mut scene.layers);
    let hud = extract_hud_doc(doc);
    (scene, hud)
}

pub(crate) fn composite_straight_over_slice(dst: &mut [[f32; 4]], over: &[[f32; 4]]) {
    for (d, s) in dst.iter_mut().zip(over.iter()) {
        let sa = clamp_px(s[3]);
        if sa <= 1e-6 {
            continue;
        }
        let da = clamp_px(d[3]);
        let inv_sa = 1.0 - sa;
        let out_a = sa + da * inv_sa;
        if out_a <= 1e-6 {
            *d = [0.0; 4];
            continue;
        }
        let inv_out = 1.0 / out_a;
        for c in 0..3 {
            let premul = clamp_px(s[c]) * sa + clamp_px(d[c]) * da * inv_sa;
            d[c] = (premul * inv_out).clamp(0.0, 1.0);
        }
        d[3] = out_a.clamp(0.0, 1.0);
    }
}

pub(crate) fn composite_straight_over(dst: &mut Buffer, over: &Buffer) {
    let len = dst.px.len().min(over.px.len());
    let (Some(dst_px), Some(over_px)) = (dst.px.get_mut(..len), over.px.get(..len)) else {
        return;
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst_px
            .par_chunks_mut(16 * 1024)
            .zip(over_px.par_chunks(16 * 1024))
            .for_each(|(d, o)| composite_straight_over_slice(d, o));
    }
    #[cfg(target_arch = "wasm32")]
    {
        composite_straight_over_slice(dst_px, over_px);
    }
}

fn collect_shutter_poses(track: &CameraTrack, frame: usize, fps: f32) -> Vec<CameraPose> {
    if !track.enabled {
        return vec![CameraPose::default()];
    }
    if !track.motion_blur.enabled || track.motion_blur.shutter_angle <= 0.0 {
        return vec![track.eval_final_at(frame, fps)];
    }
    let samples = track.motion_blur.samples.clamp(photocraft_doc::camera::MIN_MOTION_BLUR_SAMPLES, photocraft_doc::camera::MAX_MOTION_BLUR_SAMPLES);
    let half = 0.5 * f64::from(track.motion_blur.shutter_angle.clamp(0.0, 360.0)) / 360.0;
    let center = frame as f64;
    let denom = f64::from(samples.saturating_sub(1).max(1));
    (0..samples)
        .map(|i| {
            let t = -half + (2.0 * half) * (f64::from(i) / denom);
            track.eval_final_at_f64((center + t).max(0.0), fps)
        })
        .collect()
}

fn render_scene_through_poses(scene_doc: &Document, poses: &[CameraPose], frame: usize, out_w: u32, out_h: u32, quality: CameraResampleQuality) -> Buffer {
    let out_size = Size::new(out_w, out_h);
    let pad = match quality {
        CameraResampleQuality::Bilinear => 2,
        CameraResampleQuality::Bicubic => 3,
    };
    let mut crop_rect = Rect::EMPTY;
    for pose in poses {
        crop_rect = crop_rect.union(&pose.viewport_doc_bounds(scene_doc.size, out_size, pad));
    }
    if crop_rect.is_empty() {
        return Buffer::transparent(Rect::from_xywh(0, 0, out_w, out_h));
    }
    let crop_pixels = u64::from(crop_rect.width()).saturating_mul(u64::from(crop_rect.height()));
    if crop_pixels <= CROP_RENDER_MAX_PIXELS {
        if quality == CameraResampleQuality::Bilinear {
            let min_ratio = (f64::from(crop_rect.width()) / f64::from(out_w.max(1)))
                .min(f64::from(crop_rect.height()) / f64::from(out_h.max(1)));
            if min_ratio >= 2.0 {
                let reduce = (min_ratio / 1.5).max(1.0);
                let src_w = ((f64::from(scene_doc.size.width) / reduce).ceil() as u32).clamp(1, scene_doc.size.width.max(1));
                let src_h = ((f64::from(scene_doc.size.height) / reduce).ceil() as u32).clamp(1, scene_doc.size.height.max(1));
                if u64::from(src_w).saturating_mul(u64::from(src_h)).saturating_mul(2) <= crop_pixels {
                    let src = crate::render_reduced_at_frame(scene_doc, src_w, src_h, frame);
                    return resample_poses(&src, scene_doc.size, poses, out_w, out_h, false, quality);
                }
            }
        }
        let src = crate::render_at_frame(scene_doc, crop_rect, frame);
        resample_poses(&src, scene_doc.size, poses, out_w, out_h, true, quality)
    } else {
        let src_w = out_w.saturating_mul(2).clamp(1, scene_doc.size.width.max(1));
        let src_h = out_h.saturating_mul(2).clamp(1, scene_doc.size.height.max(1));
        let src = crate::render_reduced_at_frame(scene_doc, src_w, src_h, frame);
        resample_poses(&src, scene_doc.size, poses, out_w, out_h, false, quality)
    }
}

fn render_hud_screen_space(hud_doc: &Document, frame: usize, out_w: u32, out_h: u32, quality: CameraResampleQuality) -> Buffer {
    if out_w == hud_doc.size.width && out_h == hud_doc.size.height && hud_doc.size.area() <= CROP_RENDER_MAX_PIXELS {
        return crate::render_at_frame(hud_doc, hud_doc.bounds(), frame);
    }
    let hud_src = if quality == CameraResampleQuality::Bilinear
        && hud_doc.size.width >= out_w.saturating_mul(2)
        && hud_doc.size.height >= out_h.saturating_mul(2)
    {
        let sw = out_w.saturating_mul(2).clamp(1, hud_doc.size.width.max(1));
        let sh = out_h.saturating_mul(2).clamp(1, hud_doc.size.height.max(1));
        crate::render_reduced_at_frame(hud_doc, sw, sh, frame)
    } else if hud_doc.size.area() <= CROP_RENDER_MAX_PIXELS {
        crate::render_at_frame(hud_doc, hud_doc.bounds(), frame)
    } else {
        let sw = out_w.clamp(1, hud_doc.size.width.max(1));
        let sh = out_h.clamp(1, hud_doc.size.height.max(1));
        crate::render_reduced_at_frame(hud_doc, sw, sh, frame)
    };
    apply_camera_to_buffer_with_quality(&hud_src, hud_doc.size, CameraPose::default(), out_w, out_h, quality)
}

/// Renders a frame-resolved [`Document`] through `track` (crop-first scene + motion blur + pinned HUD layers).
pub fn render_camera_frame(doc: &Document, track: &CameraTrack, frame: usize, fps: f32, out_w: u32, out_h: u32) -> Buffer {
    render_camera_frame_with_quality(doc, track, frame, fps, out_w, out_h, CameraResampleQuality::Bilinear)
}

/// Clones `doc` with `track` as its only camera when any layer syncs Anim FX wave to camera wind, so
/// live drag previews and pinned non-active cameras drive the wind (borrows otherwise).
fn doc_with_wind_track<'a>(doc: &'a Document, track: &CameraTrack) -> std::borrow::Cow<'a, Document> {
    if !photocraft_doc::anim_fx::doc_has_camera_wind_sync(doc) {
        return std::borrow::Cow::Borrowed(doc);
    }
    let mut owned = doc.clone();
    owned.cameras = Some(photocraft_doc::CameraRig::from_single(track.clone()));
    std::borrow::Cow::Owned(owned)
}

/// Renders a frame-resolved [`Document`] through `track` with the requested [`CameraResampleQuality`].
pub fn render_camera_frame_with_quality(
    doc: &Document,
    track: &CameraTrack,
    frame: usize,
    fps: f32,
    out_w: u32,
    out_h: u32,
    quality: CameraResampleQuality,
) -> Buffer {
    if out_w == 0 || out_h == 0 || doc.size.is_empty() {
        return Buffer::transparent(Rect::EMPTY);
    }
    let ref_h = track.output_size(doc.size).height.max(1);
    let post_fx = track.eval_post_fx_at(frame);
    if track.enabled && track.multiplane.enabled {
        let mut out = crate::multiplane::render_multiplane_frame_with_quality(doc, track, frame, fps, out_w, out_h, quality);
        if post_fx.is_active() {
            crate::camera_post_fx::apply_camera_post_fx(&mut out, &post_fx, frame, ref_h);
        }
        if doc.has_camera_ignored_layers() {
            let hud_doc = extract_hud_doc(doc);
            let hud_buf = render_hud_screen_space(&hud_doc, frame, out_w, out_h, quality);
            composite_straight_over(&mut out, &hud_buf);
        }
        return out;
    }
    let wind_doc = doc_with_wind_track(doc, track);
    let doc = &*wind_doc;
    let poses = collect_shutter_poses(track, frame, fps);
    let render_2d_particles = |dst: &mut Buffer| {
        if track.enabled && track.has_active_particles_at(frame) {
            let shutter_2d: Vec<(CameraPose, photocraft_doc::CameraDepthPose)> =
                poses.iter().copied().map(|p| (p, photocraft_doc::CameraDepthPose::default())).collect();
            let projected = crate::particles::evaluate_particles_for_camera(
                doc.size,
                Size::new(out_w, out_h),
                track,
                &shutter_2d,
                frame,
                fps,
                false,
            );
            crate::particles::rasterize_particles(dst, &projected);
        }
    };
    if !doc.has_camera_ignored_layers() {
        let mut out = render_scene_through_poses(doc, &poses, frame, out_w, out_h, quality);
        render_2d_particles(&mut out);
        if track.enabled && post_fx.is_active() {
            crate::camera_post_fx::apply_camera_post_fx(&mut out, &post_fx, frame, ref_h);
        }
        return out;
    }
    let (scene_doc, hud_doc) = split_scene_and_hud(doc);
    let mut out = render_scene_through_poses(&scene_doc, &poses, frame, out_w, out_h, quality);
    render_2d_particles(&mut out);
    if track.enabled && post_fx.is_active() {
        crate::camera_post_fx::apply_camera_post_fx(&mut out, &post_fx, frame, ref_h);
    }
    let hud_buf = render_hud_screen_space(&hud_doc, frame, out_w, out_h, quality);
    composite_straight_over(&mut out, &hud_buf);
    out
}

#[cfg(test)]
mod tests {
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{CameraKey, CameraMotionBlur};
    use photocraft_raster::Surface;

    use super::*;

    #[test]
    fn camera_pan_shifts_sampled_pixels_cleanly() {
        let size = Size::new(16, 16);
        let mut src = Buffer::transparent(Rect::from_xywh(0, 0, 16, 16));
        src.px[8 * 16 + 10] = [1.0, 0.0, 0.0, 1.0];

        // Camera pans +4 px to the right -> pixel at x=10 moves to out x=6.
        let pose = CameraPose { x: 4.0, y: 0.0, zoom: 1.0, rotation: 0.0 };
        let res = apply_camera_to_buffer(&src, size, pose, 16, 16);
        let shifted = res.get(6, 8);
        assert!(shifted[0] > 0.9 && shifted[3] > 0.9, "expected red pixel at (6, 8), got {shifted:?}");
        assert!(res.get(10, 8)[3] < 0.05, "old location (10, 8) should be empty");
    }

    #[test]
    fn ignore_camera_pins_hud_layer_while_scene_pans_and_blurs() {
        let mut doc = Document::new("hud-test", Size::new(32, 32), ColorMode::Rgb, SampleType::U8);

        // Scene layer: red square at (16, 16).
        let mut scene_surf = Surface::new(PixelFormat::RGBA8);
        scene_surf.fill_rect(Rect::from_xywh(14, 14, 4, 4), &[1.0, 0.0, 0.0, 1.0]);
        let scene_layer = Layer::new("Scene", LayerContent::Raster(scene_surf));

        // HUD layer: green pixel pinned at (2, 2) with ignore_camera = true.
        let mut hud_surf = Surface::new(PixelFormat::RGBA8);
        hud_surf.fill_rect(Rect::from_xywh(2, 2, 2, 2), &[0.0, 1.0, 0.0, 1.0]);
        let mut hud_layer = Layer::new("HUD", LayerContent::Raster(hud_surf));
        hud_layer.ignore_camera = true;

        doc.layers.push(scene_layer);
        doc.layers.push(hud_layer);

        let mut cam = CameraTrack::default();
        cam.set_key(CameraKey { frame: 0, x: 8.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..Default::default() });
        cam.motion_blur = CameraMotionBlur { enabled: true, samples: 4, shutter_angle: 180.0 };

        let out = render_camera_frame(&doc, &cam, 0, 24.0, 32, 32);
        // HUD green pixel remains pinned at (2, 2).
        let hud_px = out.get(2, 2);
        assert!(hud_px[1] > 0.9 && hud_px[3] > 0.9, "HUD pixel must stay pinned at (2, 2), got {hud_px:?}");
        // Scene red square panned left by 8 px: (16, 16) -> (8, 16).
        let scene_px = out.get(8, 16);
        assert!(scene_px[0] > 0.9 && scene_px[3] > 0.9, "Scene pixel should pan to (8, 16), got {scene_px:?}");
    }

    #[test]
    fn crop_first_matches_full_render_when_zoomed_in() {
        let mut doc = Document::new("crop-parity", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::from_xywh(28, 28, 8, 8), &[0.2, 0.6, 0.9, 1.0]);
        doc.layers.push(Layer::new("Art", LayerContent::Raster(surf)));

        let mut cam = CameraTrack::default();
        cam.set_key(CameraKey { frame: 0, x: 4.0, y: -2.0, zoom: 2.5, rotation: 12.0, ..Default::default() });

        let crop_res = render_camera_frame(&doc, &cam, 0, 24.0, 64, 64);
        let full_src = crate::render(&doc, doc.bounds());
        let full_res = apply_camera_to_buffer(&full_src, doc.size, cam.eval_final_at(0, 24.0), 64, 64);

        for (a, b) in crop_res.px.iter().zip(full_res.px.iter()) {
            for c in 0..4 {
                assert!((a[c] - b[c]).abs() < 1e-4, "crop-first diverged from full render: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn bicubic_resampling_clamps_ringing_and_matches_crop_first() {
        let mut doc = Document::new("bicubic-parity", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::from_xywh(24, 24, 16, 16), &[0.9, 0.25, 0.1, 1.0]);
        doc.layers.push(Layer::new("Art", LayerContent::Raster(surf)));

        let mut cam = CameraTrack::default();
        cam.set_key(CameraKey { frame: 0, x: 3.3, y: -1.7, zoom: 2.25, rotation: 8.5, ..Default::default() });

        let crop_res = render_camera_frame_with_quality(&doc, &cam, 0, 24.0, 64, 64, CameraResampleQuality::Bicubic);
        let full_src = crate::render(&doc, doc.bounds());
        let full_res = apply_camera_to_buffer_with_quality(
            &full_src,
            doc.size,
            cam.eval_final_at(0, 24.0),
            64,
            64,
            CameraResampleQuality::Bicubic,
        );

        for (a, b) in crop_res.px.iter().zip(full_res.px.iter()) {
            for c in 0..4 {
                assert!(a[c].is_finite() && (0.0..=1.0).contains(&a[c]), "bicubic channel out of range: {a:?}");
                assert!((a[c] - b[c]).abs() < 1e-4, "bicubic crop-first diverged: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn bilinear_small_preview_downscales_cleanly_while_bicubic_stays_exact() {
        let mut doc = Document::new("preview-downscale", Size::new(256, 256), ColorMode::Rgb, SampleType::U8);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::from_xywh(128, 96, 64, 64), &[0.9, 0.2, 0.1, 1.0]);
        doc.layers.push(Layer::new("Art", LayerContent::Raster(surf)));

        let mut cam = CameraTrack::default();
        // Pan +32 px right in doc space -> box [128..192, 96..160] moves to doc [96..160, 96..160] -> 64x64 out [24..40, 24..40].
        cam.set_key(CameraKey { frame: 0, x: 32.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..Default::default() });

        let bilinear = render_camera_frame_with_quality(&doc, &cam, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let bicubic = render_camera_frame_with_quality(&doc, &cam, 0, 24.0, 64, 64, CameraResampleQuality::Bicubic);
        let full_src = crate::render(&doc, doc.bounds());
        let bicubic_ref = apply_camera_to_buffer_with_quality(
            &full_src,
            doc.size,
            cam.eval_final_at(0, 24.0),
            64,
            64,
            CameraResampleQuality::Bicubic,
        );

        for p in &bilinear.px {
            assert!(p.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)), "bilinear pixel out of range: {p:?}");
        }
        let shifted = bilinear.get(32, 32);
        assert!(
            shifted[0] > 0.85 && shifted[1] < 0.25 && shifted[3] > 0.95,
            "expected shifted red square at (32, 32) in 64x64 bilinear preview, got {shifted:?}"
        );
        assert!(bilinear.get(50, 32)[3] < 0.05, "unshifted location should be empty in bilinear preview");

        for (a, b) in bicubic.px.iter().zip(bicubic_ref.px.iter()) {
            for c in 0..4 {
                assert!(a[c].is_finite() && (0.0..=1.0).contains(&a[c]), "bicubic pixel out of range: {a:?}");
                assert!((a[c] - b[c]).abs() < 1e-4, "bicubic must stay on exact crop-first: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn camera_2d_render_uses_passed_track_for_synced_camera_wind() {
        use photocraft_doc::{AnimFxWave, CameraParticles, CameraRig, LayerAnimFx};

        let mut doc = Document::new("cam2d-wind", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::from_xywh(28, 8, 8, 48), &[1.0, 0.2, 0.1, 1.0]);
        let mut layer = Layer::new("Flag", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 5.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                sync_camera_wind: true,
                camera_wind_response: 1.5,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers.push(layer);
        let calm = CameraTrack {
            enabled: true,
            particles: CameraParticles { enabled: true, wind_px_s: 0.0, gust_strength: 0.0, ..Default::default() },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(calm.clone()));
        assert!(!calm.multiplane.enabled);

        let mut windy = calm.clone();
        windy.particles.wind_px_s = 600.0;
        let out_calm = render_camera_frame(&doc, &calm, 5, 24.0, 64, 64);
        let out_windy = render_camera_frame(&doc, &windy, 5, 24.0, 64, 64);
        let diff = out_calm
            .px
            .iter()
            .zip(&out_windy.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(diff > 0.1, "2D camera render must take synced wind from the passed track, diff={diff}");
    }
}
