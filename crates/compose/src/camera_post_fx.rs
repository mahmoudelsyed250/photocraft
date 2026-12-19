//! Fast, deterministic, resolution-independent, Rayon-parallel CPU camera Post-FX pipeline.
//!
//! Optical execution order:
//! 1. Chromatic Aberration (radial or horizontal R/B channel shift without transparent-edge fringing)
//! 2. Anime HDR Bloom (half-res soft-knee bright-pass + separable 1D Gaussian blur + halo composite)
//! 3. Single-pass Vignette + Deterministic Film Grain + Anti-aliased Cinema Letterbox

use photocraft_doc::camera::{
    CameraBloom, CameraChromaticAberration, CameraPostFx, MAX_POST_FX_BLOOM_INTENSITY, MAX_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_CA_STRENGTH_PX,
    MAX_POST_FX_GRAIN_SIZE, MAX_POST_FX_LETTERBOX_PCT, MIN_POST_FX_BLOOM_RADIUS_PX, MIN_POST_FX_GRAIN_SIZE,
};

use crate::Buffer;

#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn finite_clamp(v: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if v.is_finite() { v.clamp(min, max) } else { fallback }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn tri_noise(h: u64) -> f32 {
    let u1 = ((h & 0xFFFF_FFFF) as f32) / (u32::MAX as f32);
    let u2 = ((h >> 32) as f32) / (u32::MAX as f32);
    u1 - u2
}

#[inline]
fn sample_bilinear_channel_alpha(src: &[[f32; 4]], w: usize, h: usize, sx: f32, sy: f32, ch: usize) -> (f32, f32) {
    let max_x = w.saturating_sub(1) as f32;
    let max_y = h.saturating_sub(1) as f32;
    let cx = if sx.is_finite() { sx.clamp(0.0, max_x) } else { 0.0 };
    let cy = if sy.is_finite() { sy.clamp(0.0, max_y) } else { 0.0 };
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;

    let p00 = src.get(y0 * w + x0).copied().unwrap_or([0.0; 4]);
    let p10 = src.get(y0 * w + x1).copied().unwrap_or([0.0; 4]);
    let p01 = src.get(y1 * w + x0).copied().unwrap_or([0.0; 4]);
    let p11 = src.get(y1 * w + x1).copied().unwrap_or([0.0; 4]);

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    let a00 = clamp01(p00[3]);
    let a10 = clamp01(p10[3]);
    let a01 = clamp01(p01[3]);
    let a11 = clamp01(p11[3]);
    let a = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
    if a <= 1e-6 {
        return (0.0, 0.0);
    }
    let val = (clamp01(p00[ch]) * a00 * w00
        + clamp01(p10[ch]) * a10 * w10
        + clamp01(p01[ch]) * a01 * w01
        + clamp01(p11[ch]) * a11 * w11)
        / a;
    (val.clamp(0.0, 1.0), a.clamp(0.0, 1.0))
}

fn apply_chromatic_aberration(px: &mut [[f32; 4]], w: usize, h: usize, ca: &CameraChromaticAberration, res_scale: f32) {
    let strength = finite_clamp(ca.strength_px, 2.5, 0.0, MAX_POST_FX_CA_STRENGTH_PX);
    if !ca.enabled || strength <= 1e-4 {
        return;
    }
    let shift = strength * res_scale;
    if shift <= 1e-4 {
        return;
    }
    let mut src = photocraft_raster::scratch::take(px.len(), [0.0f32; 4]);
    src.copy_from_slice(px);
    let radial = ca.radial;
    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    let process_row = |y: usize, row: &mut [[f32; 4]]| {
        let ny = ((y as f32 + 0.5) * inv_h) * 2.0 - 1.0;
        let row_off = y * w;
        for (x, dst) in row.iter_mut().enumerate() {
            let center = src.get(row_off + x).copied().unwrap_or([0.0; 4]);
            let ca_a = clamp01(center[3]);
            if ca_a <= 1e-6 {
                continue;
            }
            let nx = ((x as f32 + 0.5) * inv_w) * 2.0 - 1.0;
            let (ox, oy) = if radial { (nx * shift, ny * shift) } else { (shift, 0.0) };
            let (r_v, r_a) = sample_bilinear_channel_alpha(&src, w, h, x as f32 + ox, y as f32 + oy, 0);
            let (b_v, b_a) = sample_bilinear_channel_alpha(&src, w, h, x as f32 - ox, y as f32 - oy, 2);
            let c0 = clamp01(center[0]);
            let c1 = clamp01(center[1]);
            let c2 = clamp01(center[2]);
            let r = (c0 + (r_v - c0) * r_a).clamp(0.0, 1.0);
            let b = (c2 + (b_v - c2) * b_a).clamp(0.0, 1.0);
            *dst = [r, c1, b, ca_a];
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        px.par_chunks_mut(w).enumerate().for_each(|(y, row)| process_row(y, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (y, row) in px.chunks_mut(w).enumerate() {
            process_row(y, row);
        }
    }
    photocraft_raster::scratch::give(src);
}

#[inline]
fn bright_pass_pixel(p: [f32; 4], threshold: f32, knee: f32, tint: [f32; 3]) -> [f32; 3] {
    let a = clamp01(p[3]);
    if a <= 1e-6 {
        return [0.0; 3];
    }
    let pr = clamp01(p[0]) * a;
    let pg = clamp01(p[1]) * a;
    let pb = clamp01(p[2]) * a;
    let luma = 0.2126 * pr + 0.7152 * pg + 0.0722 * pb;
    if luma <= 1e-6 {
        return [0.0; 3];
    }
    let soft = (luma - threshold + knee).clamp(0.0, 2.0 * knee);
    let contrib = (luma - threshold).max(soft * soft / (4.0 * knee));
    if contrib <= 0.0 {
        return [0.0; 3];
    }
    let scale = contrib / luma;
    [pr * scale * tint[0], pg * scale * tint[1], pb * scale * tint[2]]
}

fn gaussian_half_kernel_1d(radius: f32) -> Vec<f32> {
    let r = (radius.ceil() as usize).clamp(1, 64);
    let sigma = (radius / 2.5).max(0.35);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut weights = Vec::with_capacity(r + 1);
    weights.push(1.0f32);
    let mut sum = 1.0f32;
    for d in 1..=r {
        let df = d as f32;
        let w = (-df * df * inv_2s2).exp();
        weights.push(w);
        sum += 2.0 * w;
    }
    let inv = 1.0 / sum.max(1e-6);
    for w in &mut weights {
        *w *= inv;
    }
    weights
}

fn blur_rgb_horiz_row(src_row: &[[f32; 3]], dst_row: &mut [[f32; 3]], weights: &[f32]) {
    let w = src_row.len();
    if w == 0 {
        return;
    }
    let max_x = w - 1;
    let w0 = weights.first().copied().unwrap_or(1.0);
    for (x, dst) in dst_row.iter_mut().enumerate() {
        let c = src_row.get(x).copied().unwrap_or([0.0; 3]);
        let mut acc = [c[0] * w0, c[1] * w0, c[2] * w0];
        for (d, &wt) in weights.iter().enumerate().skip(1) {
            let lx = x.saturating_sub(d);
            let rx = x.saturating_add(d).min(max_x);
            let lp = src_row.get(lx).copied().unwrap_or([0.0; 3]);
            let rp = src_row.get(rx).copied().unwrap_or([0.0; 3]);
            acc[0] += (lp[0] + rp[0]) * wt;
            acc[1] += (lp[1] + rp[1]) * wt;
            acc[2] += (lp[2] + rp[2]) * wt;
        }
        *dst = acc;
    }
}

fn blur_rgb_vert_row(src: &[[f32; 3]], w: usize, h: usize, y: usize, dst_row: &mut [[f32; 3]], weights: &[f32]) {
    if w == 0 || h == 0 {
        return;
    }
    let max_y = h - 1;
    let w0 = weights.first().copied().unwrap_or(1.0);
    if let Some(center) = src.get(y * w..(y + 1) * w) {
        for (dst, &c) in dst_row.iter_mut().zip(center) {
            *dst = [c[0] * w0, c[1] * w0, c[2] * w0];
        }
    }
    for (d, &wt) in weights.iter().enumerate().skip(1) {
        let uy = y.saturating_sub(d);
        let dy = y.saturating_add(d).min(max_y);
        let (Some(up), Some(dn)) = (src.get(uy * w..(uy + 1) * w), src.get(dy * w..(dy + 1) * w)) else {
            continue;
        };
        for ((dst, &u), &b) in dst_row.iter_mut().zip(up).zip(dn) {
            dst[0] += (u[0] + b[0]) * wt;
            dst[1] += (u[1] + b[1]) * wt;
            dst[2] += (u[2] + b[2]) * wt;
        }
    }
}

fn blur_rgb_separable(src: &[[f32; 3]], w: usize, h: usize, radius: f32) -> Vec<[f32; 3]> {
    let weights = gaussian_half_kernel_1d(radius);
    let mut tmp = vec![[0.0f32; 3]; w * h];

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        tmp.par_chunks_mut(w)
            .zip(src.par_chunks(w))
            .for_each(|(dst_row, src_row)| blur_rgb_horiz_row(src_row, dst_row, &weights));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (dst_row, src_row) in tmp.chunks_mut(w).zip(src.chunks(w)) {
            blur_rgb_horiz_row(src_row, dst_row, &weights);
        }
    }

    let mut out = vec![[0.0f32; 3]; w * h];
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| blur_rgb_vert_row(&tmp, w, h, y, row, &weights));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (y, row) in out.chunks_mut(w).enumerate() {
            blur_rgb_vert_row(&tmp, w, h, y, row, &weights);
        }
    }

    out
}

fn downsample_rgb_2x(src: &[[f32; 3]], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<[f32; 3]> {
    let mut dst = vec![[0.0f32; 3]; dw * dh];
    let ds_row = |qy: usize, row: &mut [[f32; 3]]| {
        let sy0 = qy * sh / dh;
        let sy1 = ((qy + 1) * sh / dh).max(sy0 + 1).min(sh);
        for (qx, out_px) in row.iter_mut().enumerate() {
            let sx0 = qx * sw / dw;
            let sx1 = ((qx + 1) * sw / dw).max(sx0 + 1).min(sw);
            let mut acc = [0.0f32; 3];
            let mut count = 0u32;
            for sy in sy0..sy1 {
                let row_off = sy * sw;
                for sx in sx0..sx1 {
                    let s = src.get(row_off + sx).copied().unwrap_or([0.0; 3]);
                    acc[0] += s[0];
                    acc[1] += s[1];
                    acc[2] += s[2];
                    count += 1;
                }
            }
            if count > 0 {
                let inv = 1.0 / count as f32;
                *out_px = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
            }
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.par_chunks_mut(dw).enumerate().for_each(|(qy, row)| ds_row(qy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (qy, row) in dst.chunks_mut(dw).enumerate() {
            ds_row(qy, row);
        }
    }
    dst
}

#[inline]
fn sample_bilinear_rgb(src: &[[f32; 3]], w: usize, h: usize, sx: f32, sy: f32) -> [f32; 3] {
    let max_x = w.saturating_sub(1) as f32;
    let max_y = h.saturating_sub(1) as f32;
    let cx = if sx.is_finite() { sx.clamp(0.0, max_x) } else { 0.0 };
    let cy = if sy.is_finite() { sy.clamp(0.0, max_y) } else { 0.0 };
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));
    let tx = cx - x0 as f32;
    let ty = cy - y0 as f32;

    let p00 = src.get(y0 * w + x0).copied().unwrap_or([0.0; 3]);
    let p10 = src.get(y0 * w + x1).copied().unwrap_or([0.0; 3]);
    let p01 = src.get(y1 * w + x0).copied().unwrap_or([0.0; 3]);
    let p11 = src.get(y1 * w + x1).copied().unwrap_or([0.0; 3]);

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
    ]
}

fn apply_bloom(px: &mut [[f32; 4]], w: usize, h: usize, bloom: &CameraBloom, res_scale: f32) {
    let intensity = finite_clamp(bloom.intensity, 0.65, 0.0, MAX_POST_FX_BLOOM_INTENSITY);
    if !bloom.enabled || intensity <= 1e-4 {
        return;
    }
    let threshold = finite_clamp(bloom.threshold, 0.72, 0.0, 1.0);
    let soft_knee = finite_clamp(bloom.soft_knee, 0.35, 0.0, 1.0);
    let radius_px = finite_clamp(bloom.radius_px, 24.0, MIN_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_BLOOM_RADIUS_PX);
    let tint = [
        finite_clamp(bloom.tint_rgb[0], 1.0, 0.0, 1.0),
        finite_clamp(bloom.tint_rgb[1], 0.96, 0.0, 1.0),
        finite_clamp(bloom.tint_rgb[2], 0.90, 0.0, 1.0),
    ];
    let knee = (threshold * soft_knee).max(1e-4);

    let (bw, bh) = if w >= 4 && h >= 4 { (w / 2, h / 2) } else { (w, h) };
    let mut bright = vec![[0.0f32; 3]; bw * bh];

    let extract_row = |by: usize, row: &mut [[f32; 3]]| {
        if bw == w && bh == h {
            let row_off = by * w;
            for (bx, dst) in row.iter_mut().enumerate() {
                let p = px.get(row_off + bx).copied().unwrap_or([0.0; 4]);
                *dst = bright_pass_pixel(p, threshold, knee, tint);
            }
        } else {
            let sy0 = by * h / bh;
            let sy1 = ((by + 1) * h / bh).max(sy0 + 1).min(h);
            for (bx, dst) in row.iter_mut().enumerate() {
                let sx0 = bx * w / bw;
                let sx1 = ((bx + 1) * w / bw).max(sx0 + 1).min(w);
                let mut acc = [0.0f32; 3];
                let mut count = 0u32;
                for sy in sy0..sy1 {
                    let row_off = sy * w;
                    for sx in sx0..sx1 {
                        let p = px.get(row_off + sx).copied().unwrap_or([0.0; 4]);
                        let b = bright_pass_pixel(p, threshold, knee, tint);
                        acc[0] += b[0];
                        acc[1] += b[1];
                        acc[2] += b[2];
                        count += 1;
                    }
                }
                if count > 0 {
                    let inv = 1.0 / count as f32;
                    *dst = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
                }
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        bright.par_chunks_mut(bw).enumerate().for_each(|(by, row)| extract_row(by, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (by, row) in bright.chunks_mut(bw).enumerate() {
            extract_row(by, row);
        }
    }

    if !bright.iter().any(|b| b[0] > 1e-6 || b[1] > 1e-6 || b[2] > 1e-6) {
        return;
    }

    let blur_r = (radius_px * res_scale * (bw as f32 / w as f32)).clamp(0.5, 64.0);
    let (blurred, gw, gh) = if blur_r > 12.0 && bw >= 128 && bh >= 128 {
        let qw = (bw / 2).max(1);
        let qh = (bh / 2).max(1);
        let q = downsample_rgb_2x(&bright, bw, bh, qw, qh);
        (blur_rgb_separable(&q, qw, qh, blur_r * 0.5), qw, qh)
    } else {
        (blur_rgb_separable(&bright, bw, bh, blur_r), bw, bh)
    };

    let sx_scale = gw as f32 / w as f32;
    let sy_scale = gh as f32 / h as f32;

    let composite_row = |y: usize, row: &mut [[f32; 4]]| {
        let by_f = (y as f32 + 0.5) * sy_scale - 0.5;
        for (x, p) in row.iter_mut().enumerate() {
            let bx_f = (x as f32 + 0.5) * sx_scale - 0.5;
            let glow = sample_bilinear_rgb(&blurred, gw, gh, bx_f, by_f);
            let g = [glow[0] * intensity, glow[1] * intensity, glow[2] * intensity];
            if g[0] <= 1e-6 && g[1] <= 1e-6 && g[2] <= 1e-6 {
                continue;
            }
            let a = clamp01(p[3]);
            let base = [clamp01(p[0]), clamp01(p[1]), clamp01(p[2])];
            if a >= 1.0 - 1e-6 {
                p[0] = (base[0] + g[0] * (1.0 - base[0] * 0.35)).clamp(0.0, 1.0);
                p[1] = (base[1] + g[1] * (1.0 - base[1] * 0.35)).clamp(0.0, 1.0);
                p[2] = (base[2] + g[2] * (1.0 - base[2] * 0.35)).clamp(0.0, 1.0);
                p[3] = 1.0;
            } else {
                let g_luma = 0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2];
                let out_a = (a + g_luma.clamp(0.0, 1.0) * (1.0 - a)).clamp(0.0, 1.0);
                if out_a <= 1e-6 {
                    *p = [0.0; 4];
                } else {
                    let inv_a = 1.0 / out_a;
                    p[0] = ((base[0] * a + g[0]) * inv_a).clamp(0.0, 1.0);
                    p[1] = ((base[1] * a + g[1]) * inv_a).clamp(0.0, 1.0);
                    p[2] = ((base[2] * a + g[2]) * inv_a).clamp(0.0, 1.0);
                    p[3] = out_a;
                }
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        px.par_chunks_mut(w).enumerate().for_each(|(y, row)| composite_row(y, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (y, row) in px.chunks_mut(w).enumerate() {
            composite_row(y, row);
        }
    }
}

fn apply_vignette_grain_letterbox(px: &mut [[f32; 4]], w: usize, h: usize, post_fx: &CameraPostFx, frame: usize, res_scale: f32) {
    let vig = &post_fx.vignette;
    let vig_intensity = finite_clamp(vig.intensity, 0.38, 0.0, 1.0);
    let vig_active = vig.enabled && vig_intensity > 1e-4;
    let vig_roundness = finite_clamp(vig.roundness, 0.75, 0.0, 1.0);
    let vig_feather = finite_clamp(vig.feather, 0.55, 0.05, 1.0);
    let vig_inner = (1.0 - vig_feather).clamp(0.0, 0.95);
    let vig_inv_span = 1.0 / (1.0 - vig_inner).max(1e-4);
    let vig_col = [clamp01(vig.color_rgb[0]), clamp01(vig.color_rgb[1]), clamp01(vig.color_rgb[2])];

    let grain = &post_fx.film_grain;
    let grain_amount = finite_clamp(grain.amount, 0.12, 0.0, 1.0);
    let grain_active = grain.enabled && grain_amount > 1e-4;
    let grain_size = finite_clamp(grain.size, 1.25, MIN_POST_FX_GRAIN_SIZE, MAX_POST_FX_GRAIN_SIZE);
    let grain_cell = (grain_size * res_scale).max(1.0);
    let inv_grain_cell = 1.0 / grain_cell;
    let grain_frame_seed = grain
        .seed
        .wrapping_add(if grain.animated { (frame as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) } else { 0 });
    let grain_colored = grain.colored;

    let lb = &post_fx.letterbox;
    let lb_height_pct = finite_clamp(lb.height_pct, 12.0, 0.0, MAX_POST_FX_LETTERBOX_PCT);
    let lb_opacity = finite_clamp(lb.opacity, 1.0, 0.0, 1.0);
    let lb_active = lb.enabled && lb_height_pct > 1e-4 && lb_opacity > 1e-4;
    let lb_bar_h = (h as f32 * (lb_height_pct / 100.0)).clamp(0.0, h as f32 * 0.45);
    let lb_col = [clamp01(lb.color_rgb[0]), clamp01(lb.color_rgb[1]), clamp01(lb.color_rgb[2])];

    if !vig_active && !grain_active && !lb_active {
        return;
    }

    let inv_w = 1.0 / w as f32;
    let inv_h = 1.0 / h as f32;

    let process_row = |y: usize, row: &mut [[f32; 4]]| {
        let ny = ((y as f32 + 0.5) * inv_h) * 2.0 - 1.0;
        let ny_abs = ny.abs();
        let ny_sq = ny * ny;
        let gy = ((y as f32) * inv_grain_cell).floor() as u64;
        let gy_mix = grain_frame_seed ^ gy.wrapping_mul(0x94d0_49bb_1331_11eb);

        let lb_sa = if lb_active {
            let top_cov = (lb_bar_h - y as f32).clamp(0.0, 1.0);
            let bot_cov = (lb_bar_h - (h - 1 - y) as f32).clamp(0.0, 1.0);
            (lb_opacity * top_cov.max(bot_cov)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        for (x, p) in row.iter_mut().enumerate() {
            let mut r = clamp01(p[0]);
            let mut g = clamp01(p[1]);
            let mut b = clamp01(p[2]);
            let mut a = clamp01(p[3]);

            if a > 1e-6 {
                if vig_active {
                    let nx = ((x as f32 + 0.5) * inv_w) * 2.0 - 1.0;
                    let d_box = nx.abs().max(ny_abs);
                    let d_circ = (nx * nx + ny_sq).sqrt() * std::f32::consts::FRAC_1_SQRT_2;
                    let d = d_box + (d_circ - d_box) * vig_roundness;
                    let t = ((d - vig_inner) * vig_inv_span).clamp(0.0, 1.0);
                    let v = t * t * (3.0 - 2.0 * t);
                    let mix = (v * vig_intensity).clamp(0.0, 1.0);
                    r += (vig_col[0] - r) * mix;
                    g += (vig_col[1] - g) * mix;
                    b += (vig_col[2] - b) * mix;
                }

                if grain_active {
                    let gx = ((x as f32) * inv_grain_cell).floor() as u64;
                    let base_h = splitmix64(gy_mix ^ gx.wrapping_mul(0x517c_c1b7_2722_0a95));
                    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                    let mid_weight = 1.0 - (2.0 * luma - 1.0).abs() * 0.35;
                    let amp = grain_amount * 0.25 * mid_weight;
                    if grain_colored {
                        let nl = tri_noise(base_h);
                        let nr = (nl * 0.7 + tri_noise(splitmix64(base_h ^ 0xA5A5_1111)) * 0.3) * amp;
                        let ng = (nl * 0.7 + tri_noise(splitmix64(base_h ^ 0x5A5A_2222)) * 0.3) * amp;
                        let nb = (nl * 0.7 + tri_noise(splitmix64(base_h ^ 0x3C3C_3333)) * 0.3) * amp;
                        r = (r + nr).clamp(0.0, 1.0);
                        g = (g + ng).clamp(0.0, 1.0);
                        b = (b + nb).clamp(0.0, 1.0);
                    } else {
                        let n = tri_noise(base_h) * amp;
                        r = (r + n).clamp(0.0, 1.0);
                        g = (g + n).clamp(0.0, 1.0);
                        b = (b + n).clamp(0.0, 1.0);
                    }
                }
            }

            if lb_sa > 1e-6 {
                let inv_sa = 1.0 - lb_sa;
                let out_a = lb_sa + a * inv_sa;
                if out_a <= 1e-6 {
                    r = 0.0;
                    g = 0.0;
                    b = 0.0;
                    a = 0.0;
                } else {
                    let inv_out = 1.0 / out_a;
                    r = ((lb_col[0] * lb_sa + r * a * inv_sa) * inv_out).clamp(0.0, 1.0);
                    g = ((lb_col[1] * lb_sa + g * a * inv_sa) * inv_out).clamp(0.0, 1.0);
                    b = ((lb_col[2] * lb_sa + b * a * inv_sa) * inv_out).clamp(0.0, 1.0);
                    a = out_a.clamp(0.0, 1.0);
                }
            }

            *p = [r, g, b, a];
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        px.par_chunks_mut(w).enumerate().for_each(|(y, row)| process_row(y, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (y, row) in px.chunks_mut(w).enumerate() {
            process_row(y, row);
        }
    }
}

/// Applies camera-level cinematic Post-FX in optical order:
/// Chromatic Aberration -> Anime HDR Bloom -> Vignette + Film Grain + Letterbox.
pub fn apply_camera_post_fx(buf: &mut Buffer, post_fx: &CameraPostFx, frame: usize, ref_height: u32) {
    if !post_fx.is_active() || buf.rect.is_empty() {
        return;
    }
    let w = buf.rect.width() as usize;
    let h = buf.rect.height() as usize;
    let total = w.saturating_mul(h);
    let Some(px) = buf.px.get_mut(..total) else {
        return;
    };
    let res_scale = (h as f32 / ref_height.max(1) as f32).clamp(0.05, 4.0);

    apply_chromatic_aberration(px, w, h, &post_fx.chromatic_aberration, res_scale);
    apply_bloom(px, w, h, &post_fx.bloom, res_scale);
    apply_vignette_grain_letterbox(px, w, h, post_fx, frame, res_scale);
}

#[cfg(test)]
mod tests {
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{
        CameraBloom, CameraChromaticAberration, CameraFilmGrain, CameraLetterbox, CameraPostFx, CameraTrack, CameraVignette, Document, Layer,
        LayerContent,
    };
    use photocraft_geom::{Rect, Size};
    use photocraft_raster::Surface;

    use super::*;

    #[test]
    fn camera_post_fx_bloom_ca_vignette_grain_letterbox_and_hud_preservation() {
        // 1. Disabled post_fx is a bit-exact no-op.
        let mut base = Buffer::filled(Rect::from_xywh(0, 0, 32, 32), [0.3, 0.5, 0.7, 1.0]);
        let before = base.px.clone();
        let disabled = CameraPostFx {
            enabled: false,
            bloom: CameraBloom { enabled: true, ..CameraBloom::default() },
            ..CameraPostFx::default()
        };
        apply_camera_post_fx(&mut base, &disabled, 0, 32);
        assert_eq!(base.px, before, "disabled post_fx must be a bit-exact no-op");

        // 2. Bloom radiates warm glow around a bright spot without NaN/Inf.
        let mut bloom_buf = Buffer::filled(Rect::from_xywh(0, 0, 64, 64), [0.05, 0.05, 0.05, 1.0]);
        for y in 28..36 {
            for x in 28..36 {
                bloom_buf.px[y * 64 + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        let bloom_fx = CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: 0.7,
                soft_knee: 0.3,
                intensity: 1.5,
                radius_px: 16.0,
                tint_rgb: [1.0, 0.9, 0.75],
            },
            ..CameraPostFx::default()
        };
        apply_camera_post_fx(&mut bloom_buf, &bloom_fx, 0, 64);
        for p in &bloom_buf.px {
            assert!(p.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)), "bloom produced invalid pixel: {p:?}");
        }
        let halo = bloom_buf.get(24, 32);
        assert!(halo[0] > 0.08 && halo[0] > halo[2], "expected warm bloom halo around bright spot, got {halo:?}");

        // 3. Chromatic Aberration shifts R and B channels apart cleanly without black-border fringing.
        let mut ca_buf = Buffer::transparent(Rect::from_xywh(0, 0, 64, 32));
        for y in 8..24 {
            for x in 20..44 {
                let c = if x >= 32 { 1.0 } else { 0.2 };
                ca_buf.px[y * 64 + x] = [c, c, c, 1.0];
            }
        }
        let ca_fx = CameraPostFx {
            enabled: true,
            chromatic_aberration: CameraChromaticAberration { enabled: true, strength_px: 3.0, radial: false },
            ..CameraPostFx::default()
        };
        apply_camera_post_fx(&mut ca_buf, &ca_fx, 0, 32);
        // Right across the dark->bright vertical edge at x=31, R samples rightward (brighter) and B samples leftward (darker).
        let edge_px = ca_buf.get(31, 16);
        assert!(edge_px[0] > edge_px[2] + 0.3, "expected CA R>B split across edge, got {edge_px:?}");
        // Left border of opaque patch (x=20) borders transparent pixels on the left: B must NOT get darkened to black!
        let left_border = ca_buf.get(20, 16);
        assert!(left_border[2] >= 0.19, "CA caused black-border fringing on transparent edge: {left_border:?}");

        // 4. Vignette darkens corners while leaving center bright.
        let mut vig_buf = Buffer::filled(Rect::from_xywh(0, 0, 64, 64), [0.8, 0.8, 0.8, 1.0]);
        let vig_fx = CameraPostFx {
            enabled: true,
            vignette: CameraVignette {
                enabled: true,
                intensity: 0.75,
                roundness: 0.75,
                feather: 0.5,
                color_rgb: [0.0, 0.0, 0.0],
            },
            ..CameraPostFx::default()
        };
        apply_camera_post_fx(&mut vig_buf, &vig_fx, 0, 64);
        let center_v = vig_buf.get(32, 32);
        let corner_v = vig_buf.get(0, 0);
        assert!((center_v[0] - 0.8).abs() < 1e-4, "vignette center should remain untouched, got {center_v:?}");
        assert!(corner_v[0] < 0.3, "vignette corner should be significantly darkened, got {corner_v:?}");

        // 5. Film Grain is deterministic (same frame = bit-exact; animated changes across frames; static stays identical).
        let grain_base = Buffer::filled(Rect::from_xywh(0, 0, 32, 32), [0.5, 0.5, 0.5, 1.0]);
        let grain_anim = CameraPostFx {
            enabled: true,
            film_grain: CameraFilmGrain { enabled: true, amount: 0.3, size: 1.5, colored: false, animated: true, seed: 42 },
            ..CameraPostFx::default()
        };
        let mut g_f5_a = grain_base.clone();
        let mut g_f5_b = grain_base.clone();
        let mut g_f6 = grain_base.clone();
        apply_camera_post_fx(&mut g_f5_a, &grain_anim, 5, 32);
        apply_camera_post_fx(&mut g_f6, &grain_anim, 6, 32);
        apply_camera_post_fx(&mut g_f5_b, &grain_anim, 5, 32);
        assert_eq!(g_f5_a.px, g_f5_b.px, "same frame forward/backward grain must be bit-exact");
        assert_ne!(g_f5_a.px, g_f6.px, "animated film grain must vary across frames");

        let grain_static = CameraPostFx {
            enabled: true,
            film_grain: CameraFilmGrain { enabled: true, amount: 0.3, size: 1.5, colored: true, animated: false, seed: 42 },
            ..CameraPostFx::default()
        };
        let mut gs_0 = grain_base.clone();
        let mut gs_9 = grain_base.clone();
        apply_camera_post_fx(&mut gs_0, &grain_static, 0, 32);
        apply_camera_post_fx(&mut gs_9, &grain_static, 9, 32);
        assert_eq!(gs_0.px, gs_9.px, "non-animated film grain must stay identical across frames");

        // 6. Letterbox paints solid top/bottom bars while leaving middle pixels untouched.
        let mut lb_buf = Buffer::filled(Rect::from_xywh(0, 0, 40, 100), [0.4, 0.6, 0.8, 1.0]);
        let lb_fx = CameraPostFx {
            enabled: true,
            letterbox: CameraLetterbox { enabled: true, height_pct: 15.0, opacity: 1.0, color_rgb: [0.0, 0.0, 0.0] },
            ..CameraPostFx::default()
        };
        apply_camera_post_fx(&mut lb_buf, &lb_fx, 0, 100);
        assert_eq!(lb_buf.get(20, 5), [0.0, 0.0, 0.0, 1.0], "top letterbox bar must be solid black");
        assert_eq!(lb_buf.get(20, 95), [0.0, 0.0, 0.0, 1.0], "bottom letterbox bar must be solid black");
        assert_eq!(lb_buf.get(20, 50), [0.4, 0.6, 0.8, 1.0], "middle frame pixel must stay untouched");

        // 7. End-to-end render_camera_frame with ignore_camera = true HUD in the top bar:
        //    HUD must stay crisp and unaffected by Post-FX and Letterbox!
        let mut doc = Document::new("postfx-hud", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        let mut scene_surf = Surface::new(PixelFormat::RGBA8);
        scene_surf.fill_rect(Rect::from_xywh(0, 0, 64, 64), &[0.6, 0.6, 0.6, 1.0]);
        doc.layers.push(Layer::new("Scene", LayerContent::Raster(scene_surf)));

        let mut hud_surf = Surface::new(PixelFormat::RGBA8);
        hud_surf.fill_rect(Rect::from_xywh(4, 2, 4, 4), &[0.0, 1.0, 0.0, 1.0]);
        let mut hud_layer = Layer::new("HUD", LayerContent::Raster(hud_surf));
        hud_layer.ignore_camera = true;
        doc.layers.push(hud_layer);

        let cam = CameraTrack {
            enabled: true,
            post_fx: CameraPostFx {
                enabled: true,
                vignette: CameraVignette { enabled: true, intensity: 0.9, ..CameraVignette::default() },
                letterbox: CameraLetterbox { enabled: true, height_pct: 20.0, opacity: 1.0, color_rgb: [0.0, 0.0, 0.0] },
                ..CameraPostFx::default()
            },
            ..CameraTrack::default()
        };
        let rendered = crate::camera::render_camera_frame(&doc, &cam, 0, 24.0, 64, 64);
        // Non-HUD pixel in the top bar (x=40, y=3) is solid black letterbox.
        let bar_px = rendered.get(40, 3);
        assert!(bar_px[0] < 0.01 && bar_px[1] < 0.01 && bar_px[2] < 0.01 && bar_px[3] > 0.99, "expected black letterbox at (40,3), got {bar_px:?}");
        // HUD pixel inside the top bar (x=5, y=3) stays pure green, untouched by vignette or letterbox!
        let hud_px = rendered.get(5, 3);
        assert!(hud_px[0] < 0.01 && hud_px[1] > 0.99 && hud_px[2] < 0.01 && hud_px[3] > 0.99, "HUD must stay crisp over Post-FX/Letterbox, got {hud_px:?}");
    }

    #[test]
    fn bloom_empty_bright_pass_noops_and_large_radius_quarter_res_glows_cleanly() {
        // 1. Empty bright-pass (dark 0.1 buffer with high 0.95 threshold) is a bit-exact no-op.
        let mut dark = Buffer::filled(Rect::from_xywh(0, 0, 64, 64), [0.1, 0.1, 0.1, 1.0]);
        let before = dark.px.clone();
        let high_thresh = CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: 0.95,
                soft_knee: 0.1,
                intensity: 2.0,
                radius_px: 32.0,
                tint_rgb: [1.0, 0.95, 0.9],
            },
            ..CameraPostFx::default()
        };
        apply_camera_post_fx(&mut dark, &high_thresh, 0, 64);
        assert_eq!(dark.px, before, "empty bright-pass bloom must be a bit-exact no-op");

        // 2. Large-radius bloom (radius_px = 48.0 on 256x256 -> quarter-res fast path) radiates a smooth symmetric halo.
        let mut big = Buffer::filled(Rect::from_xywh(0, 0, 256, 256), [0.05, 0.05, 0.05, 1.0]);
        for y in 120..136 {
            for x in 120..136 {
                big.px[y * 256 + x] = [1.0, 1.0, 1.0, 1.0];
            }
        }
        let large_bloom = CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: 0.7,
                soft_knee: 0.25,
                intensity: 1.5,
                radius_px: 48.0,
                tint_rgb: [1.0, 0.92, 0.8],
            },
            ..CameraPostFx::default()
        };
        apply_camera_post_fx(&mut big, &large_bloom, 0, 256);
        for p in &big.px {
            assert!(p.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)), "quarter-res bloom produced invalid pixel: {p:?}");
        }
        let left = big.get(104, 128);
        let right = big.get(151, 128);
        let top = big.get(128, 104);
        let bottom = big.get(128, 151);
        assert!(left[0] > 0.08 && left[0] > left[2], "expected warm halo on left, got {left:?}");
        assert!((left[0] - right[0]).abs() < 0.02, "expected horizontal symmetry: {left:?} vs {right:?}");
        assert!((top[0] - bottom[0]).abs() < 0.02, "expected vertical symmetry: {top:?} vs {bottom:?}");
    }
}
