//! Bilinear resampling of a composited frame [`Buffer`] through a 2D [`CameraPose`].

use photocraft_doc::CameraPose;
use photocraft_geom::{Point, Rect, Size};

use crate::Buffer;

fn clamp_px(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

fn read_premul(src: &Buffer, x: i32, y: i32) -> [f32; 4] {
    if x < src.rect.x0 || x >= src.rect.x1 || y < src.rect.y0 || y >= src.rect.y1 {
        return [0.0; 4];
    }
    let p = src.get(x, y);
    let a = clamp_px(p[3]);
    [clamp_px(p[0]) * a, clamp_px(p[1]) * a, clamp_px(p[2]) * a, a]
}

fn sample_bilinear_straight(src: &Buffer, sx: f64, sy: f64) -> [f32; 4] {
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

    let r = p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
    let g = p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
    let b = p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
    let a = p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11;
    if a <= 1e-6 {
        return [0.0; 4];
    }
    let inv_a = 1.0 / a;
    [(r * inv_a).clamp(0.0, 1.0), (g * inv_a).clamp(0.0, 1.0), (b * inv_a).clamp(0.0, 1.0), a.clamp(0.0, 1.0)]
}

/// Resamples `src` (representing `doc_size`) through `pose` into an `out_w × out_h` buffer.
pub fn apply_camera_to_buffer(src: &Buffer, doc_size: Size, pose: CameraPose, out_w: u32, out_h: u32) -> Buffer {
    if out_w == 0 || out_h == 0 || src.rect.is_empty() || doc_size.is_empty() {
        return Buffer::transparent(Rect::EMPTY);
    }
    let pixels = u64::from(out_w).saturating_mul(u64::from(out_h));
    if pixels > crate::MAX_RENDER_PIXELS {
        return Buffer::transparent(Rect::EMPTY);
    }
    let mut out = Buffer::transparent(Rect::from_xywh(0, 0, out_w, out_h));
    let aff = pose.doc_from_viewport_affine(doc_size, Size::new(out_w, out_h));
    let scale_x = f64::from(src.rect.width()) / f64::from(doc_size.width);
    let scale_y = f64::from(src.rect.height()) / f64::from(doc_size.height);
    let src_x0 = f64::from(src.rect.x0);
    let src_y0 = f64::from(src.rect.y0);
    let ow = out_w as usize;

    for oy in 0..out_h {
        let row_start = (oy as usize) * ow;
        for ox in 0..out_w {
            let doc_pt = aff.apply(Point::new(f64::from(ox) + 0.5, f64::from(oy) + 0.5));
            let sx = src_x0 + doc_pt.x * scale_x - 0.5;
            let sy = src_y0 + doc_pt.y * scale_y - 0.5;
            if let Some(dst) = out.px.get_mut(row_start + ox as usize) {
                *dst = sample_bilinear_straight(src, sx, sy);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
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
}
