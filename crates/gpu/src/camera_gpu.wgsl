// PhotoCraft GPU Camera, 2.5D Multiplane, Particles & Post-FX Renderer.
//
// Strictly core WGSL 1.0 (Capabilities::empty(), textureLoad + explicit bilinear filtering,
// zero optional extensions, single-return switches for DX12 FXC compatibility).
//
// Pass overview:
// - Pass 1: fs_plane_resample      (up to 16 shutter samples in premultiplied RGBA)
// - Pass 2: fs_downsample_2x, fs_blur_rgba_h, fs_blur_rgba_v (DoF + HDR Bloom separable blur)
// - Pass 3: fs_plane_composite     (unpremul + Atmospheric Haze + 26 Photoshop blend modes + additive particles)
// - Pass 4: vs_particle, fs_particle (instanced Z-interleaved 2.5D particles: Rain/Snow/Dust/Sakura/Embers/WindMist)
// - Pass 5: fs_post_ca, fs_post_bloom_extract, fs_post_bloom_composite, fs_post_vig_grain_lb
// - Pass 6: fs_camera_output       (HUD-pinned layer composite + optional Rec.709 Value Check -> premul sRGB RGBA8)

const EDGE: f32 = 1e-4;
const PI: f32 = 3.14159265359;
const FRAC_1_SQRT_2: f32 = 0.70710678118;
const F32_MAX: f32 = 0x1.fffffep+127f;

const M_NORMAL: u32 = 1u;

const COMP_FLAG_PARTICLE_ADDITIVE: u32 = 1u;
const COMP_FLAG_HDR: u32 = 2u;

const VGL_FLAG_VIG: u32 = 1u;
const VGL_FLAG_GRAIN: u32 = 2u;
const VGL_FLAG_GRAIN_COLORED: u32 = 4u;
const VGL_FLAG_LETTERBOX: u32 = 8u;

struct PlaneResampleUniform {
    roi_src: vec4<f32>,          // roi_x0, roi_y0, src_w, src_h
    counts: vec4<u32>,           // sample_count (1..=16), total_shutter_samples, 0, 0
    aff_row0: array<vec4<f32>, 16>, // (a, c, e, 0) mapping viewport_xy -> premul texel sx
    aff_row1: array<vec4<f32>, 16>, // (b, d, f, 0) mapping viewport_xy -> premul texel sy
};

struct BlurUniform {
    params: vec4<i32>,           // src_w, src_h, dst_w, dst_h
    extra: vec4<i32>,            // radius, 0, 0, 0
    weights: array<vec4<f32>, 17>,
};

struct PlaneCompositeUniform {
    roi: vec4<i32>,              // roi_x0, roi_y0, roi_w, roi_h
    src_dims: vec4<i32>,         // src_w, src_h, mode_index, flags
    haze_alpha: vec4<f32>,       // haze_factor, near_alpha * motion_opacity, 0, 0
    haze_rgb: vec4<f32>,         // hr, hg, hb, 0
};

struct ParticleUniform {
    viewport: vec4<f32>,         // out_w, out_h, 0, 0
};

struct PostCaUniform {
    params: vec4<f32>,           // w, h, shift, 0
    flags: vec4<u32>,            // radial, 0, 0, 0
};

struct PostBloomUniform {
    params: vec4<f32>,           // threshold, knee, intensity, 0
    tint: vec4<f32>,             // tint_r, tint_g, tint_b, 0
    dims: vec4<u32>,             // src_w, src_h, dst_w, dst_h
};

struct PostVglUniform {
    dims_seed: vec4<u32>,        // w, h, frame_seed, flags
    vig_a: vec4<f32>,            // intensity, roundness, inner, inv_span
    vig_col: vec4<f32>,          // r, g, b, 0
    grain_p: vec4<f32>,          // amount, inv_cell, 0, 0
    lb_a: vec4<f32>,             // bar_h, opacity, 0, 0
    lb_col: vec4<f32>,           // r, g, b, 0
};

struct CameraOutputUniform {
    hud_row0: vec4<f32>,         // a, c, e, 0 (viewport_xy -> hud premul texel sx)
    hud_row1: vec4<f32>,         // b, d, f, 0 (viewport_xy -> hud premul texel sy)
    hud_dims: vec4<i32>,         // hud_w, hud_h, 0, 0
    flags: vec4<u32>,            // has_hud, value_check, encode_srgb, 0
};

@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var<uniform> u_resample: PlaneResampleUniform;
@group(0) @binding(3) var<uniform> u_blur: BlurUniform;
@group(0) @binding(4) var<uniform> u_comp: PlaneCompositeUniform;
@group(0) @binding(5) var<uniform> u_particle: ParticleUniform;
@group(0) @binding(6) var<uniform> u_ca: PostCaUniform;
@group(0) @binding(7) var<uniform> u_bloom: PostBloomUniform;
@group(0) @binding(8) var<uniform> u_vgl: PostVglUniform;
@group(0) @binding(9) var<uniform> u_out: CameraOutputUniform;

// ---- Common Helpers ------------------------------------------------------------------------

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

fn inside_i32(p: vec2<i32>, sz: vec2<i32>) -> bool {
    return p.x >= 0 && p.y >= 0 && p.x < sz.x && p.y < sz.y;
}

fn load_oob_zero(t: texture_2d<f32>, sz: vec2<i32>, p: vec2<i32>) -> vec4<f32> {
    if (inside_i32(p, sz)) {
        return textureLoad(t, p, 0);
    }
    return vec4<f32>(0.0);
}

// Bilinear sample on a premultiplied-alpha texture with transparent-zero out-of-bounds.
fn sample_premul_oob_bilinear(t: texture_2d<f32>, sz: vec2<i32>, coord: vec2<f32>) -> vec4<f32> {
    if (sz.x <= 0 || sz.y <= 0) {
        return vec4<f32>(0.0);
    }
    let f = floor(coord);
    let ix = i32(f.x);
    let iy = i32(f.y);
    let fx = coord.x - f.x;
    let fy = coord.y - f.y;
    let p00 = load_oob_zero(t, sz, vec2<i32>(ix, iy));
    let p10 = load_oob_zero(t, sz, vec2<i32>(ix + 1, iy));
    let p01 = load_oob_zero(t, sz, vec2<i32>(ix, iy + 1));
    let p11 = load_oob_zero(t, sz, vec2<i32>(ix + 1, iy + 1));
    return mix(mix(p00, p10, fx), mix(p01, p11, fx), fy);
}

// Bilinear sample on a premultiplied or RGB texture with edge clamping.
fn sample_clamped_bilinear(t: texture_2d<f32>, sz: vec2<i32>, coord: vec2<f32>) -> vec4<f32> {
    if (sz.x <= 0 || sz.y <= 0) {
        return vec4<f32>(0.0);
    }
    let max_c = vec2<f32>(f32(sz.x - 1), f32(sz.y - 1));
    let c = clamp(coord, vec2<f32>(0.0), max_c);
    let f = floor(c);
    let ix = i32(f.x);
    let iy = i32(f.y);
    let ix1 = min(ix + 1, sz.x - 1);
    let iy1 = min(iy + 1, sz.y - 1);
    let fx = c.x - f.x;
    let fy = c.y - f.y;
    let p00 = textureLoad(t, vec2<i32>(ix, iy), 0);
    let p10 = textureLoad(t, vec2<i32>(ix1, iy), 0);
    let p01 = textureLoad(t, vec2<i32>(ix, iy1), 0);
    let p11 = textureLoad(t, vec2<i32>(ix1, iy1), 0);
    return mix(mix(p00, p10, fx), mix(p01, p11, fx), fy);
}

fn unpremul(p: vec4<f32>) -> vec4<f32> {
    let a = clamp(p.a, 0.0, 1.0);
    if (a <= 1e-6) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(clamp(p.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0)), a);
}

fn smoothstep01(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn blur_weight(idx: i32) -> f32 {
    let clamped = clamp(idx, 0, 67);
    let v = u_blur.weights[clamped >> 2];
    let lane = clamped & 3;
    var r = v.x;
    switch lane {
        case 1: { r = v.y; }
        case 2: { r = v.z; }
        case 3: { r = v.w; }
        default: { r = v.x; }
    }
    return r;
}

fn composite_over_straight(base: vec4<f32>, over: vec4<f32>) -> vec4<f32> {
    let sa = clamp(over.a, 0.0, 1.0);
    if (sa <= 1e-6) {
        return base;
    }
    let da = clamp(base.a, 0.0, 1.0);
    let inv_sa = 1.0 - sa;
    let out_a = clamp(sa + da * inv_sa, 0.0, 1.0);
    if (out_a <= 1e-6) {
        return vec4<f32>(0.0);
    }
    let rgb = clamp(
        (clamp(over.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * sa
            + clamp(base.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * da * inv_sa) / out_a,
        vec3<f32>(0.0),
        vec3<f32>(1.0),
    );
    return vec4<f32>(rgb, out_a);
}

// ---- Pass 0: Straight-Alpha to Premultiplied Handoff ---------------------------------------

@fragment
fn fs_straight_to_premul(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lp = vec2<i32>(floor(pos.xy));
    let c = textureLoad(tex_a, lp, 0);
    let a = select(0.0, clamp(c.a, 0.0, 1.0), c.a > 0.0);
    // Preserve HDR highlights (> 1.0) for Rgba16Float while zeroing negative or NaN RGB.
    let r = select(0.0, c.r, c.r > 0.0);
    let g = select(0.0, c.g, c.g > 0.0);
    let b = select(0.0, c.b, c.b > 0.0);
    return vec4<f32>(r * a, g * a, b * a, a);
}

// ---- Pass 1: Plane Resample & Motion Blur --------------------------------------------------

@fragment
fn fs_plane_resample(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let vp_pt = u_resample.roi_src.xy + pos.xy;
    let src_sz = vec2<i32>(i32(u_resample.roi_src.z), i32(u_resample.roi_src.w));
    let count = min(u_resample.counts.x, 16u);
    let denom = f32(max(u_resample.counts.y, 1u));
    var acc = vec4<f32>(0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let r0 = u_resample.aff_row0[i];
        let r1 = u_resample.aff_row1[i];
        let sx = r0.x * vp_pt.x + r0.y * vp_pt.y + r0.z;
        let sy = r1.x * vp_pt.x + r1.y * vp_pt.y + r1.z;
        acc = acc + sample_premul_oob_bilinear(tex_a, src_sz, vec2<f32>(sx, sy));
    }
    return acc / denom;
}

// ---- Pass 2: GPU Separable 1D Gaussian DoF / Bloom Blur & 2x Downsample --------------------

@fragment
fn fs_downsample_2x(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dp = vec2<i32>(floor(pos.xy));
    let sw = max(u_blur.params.x, 1);
    let sh = max(u_blur.params.y, 1);
    let dw = max(u_blur.params.z, 1);
    let dh = max(u_blur.params.w, 1);
    let sx0 = (dp.x * sw) / dw;
    let sx1 = min(max(((dp.x + 1) * sw) / dw, sx0 + 1), sw);
    let sy0 = (dp.y * sh) / dh;
    let sy1 = min(max(((dp.y + 1) * sh) / dh, sy0 + 1), sh);
    var acc = vec4<f32>(0.0);
    var cnt = 0.0;
    for (var sy = sy0; sy < sy1; sy = sy + 1) {
        for (var sx = sx0; sx < sx1; sx = sx + 1) {
            acc = acc + textureLoad(tex_a, vec2<i32>(sx, sy), 0);
            cnt = cnt + 1.0;
        }
    }
    return select(vec4<f32>(0.0), acc / cnt, cnt > 0.0);
}

@fragment
fn fs_blur_rgba_h(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(pos.xy));
    let sw = max(u_blur.params.x, 1);
    let sh = max(u_blur.params.y, 1);
    let max_x = sw - 1;
    let cy = clamp(p.y, 0, sh - 1);
    let cx = clamp(p.x, 0, max_x);
    let rad = clamp(u_blur.extra.x, 0, 64);
    var acc = textureLoad(tex_a, vec2<i32>(cx, cy), 0) * blur_weight(0);
    for (var d = 1; d <= rad; d = d + 1) {
        let w = blur_weight(d);
        let lx = max(cx - d, 0);
        let rx = min(cx + d, max_x);
        acc = acc + (textureLoad(tex_a, vec2<i32>(lx, cy), 0) + textureLoad(tex_a, vec2<i32>(rx, cy), 0)) * w;
    }
    return acc;
}

@fragment
fn fs_blur_rgba_v(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(pos.xy));
    let sw = max(u_blur.params.x, 1);
    let sh = max(u_blur.params.y, 1);
    let max_y = sh - 1;
    let cx = clamp(p.x, 0, sw - 1);
    let cy = clamp(p.y, 0, max_y);
    let rad = clamp(u_blur.extra.x, 0, 64);
    var acc = textureLoad(tex_a, vec2<i32>(cx, cy), 0) * blur_weight(0);
    for (var d = 1; d <= rad; d = d + 1) {
        let w = blur_weight(d);
        let uy = max(cy - d, 0);
        let dy = min(cy + d, max_y);
        acc = acc + (textureLoad(tex_a, vec2<i32>(cx, uy), 0) + textureLoad(tex_a, vec2<i32>(cx, dy), 0)) * w;
    }
    return acc;
}

// ---- Pass 3: Photoshop Blend Modes + Haze + Plane Composite --------------------------------

fn color_burn(cb: f32, cs: f32) -> f32 {
    if (cb >= 1.0 - EDGE) { return 1.0; }
    if (cs <= 0.0) { return 0.0; }
    return 1.0 - min((1.0 - cb) / cs, 1.0);
}

fn color_dodge(cb: f32, cs: f32) -> f32 {
    if (cb <= EDGE) { return 0.0; }
    if (cs >= 1.0) { return 1.0; }
    return min(cb / (1.0 - cs), 1.0);
}

fn hard_light(cb: f32, cs: f32) -> f32 {
    if (cs <= 0.5) { return cb * 2.0 * cs; }
    let s = 2.0 * cs - 1.0;
    return cb + s - cb * s;
}

fn soft_light_ps(cb: f32, cs: f32) -> f32 {
    if (cs <= 0.5) { return 2.0 * cb * cs + cb * cb * (1.0 - 2.0 * cs); }
    let b = max(cb, 0.0);
    var d = sqrt(b);
    if (b <= 0.25) { d = ((16.0 * b - 12.0) * b + 4.0) * b; }
    return 2.0 * cb * (1.0 - cs) + d * (2.0 * cs - 1.0);
}

fn vivid_light_ps(cb: f32, cs: f32) -> f32 {
    if (cs <= 0.5) {
        if (cs <= 0.0) { return 0.0; }
        return 1.0 - min((1.0 - cb) / (2.0 * cs), 1.0);
    }
    if (cs >= 1.0) { return 1.0; }
    return min(cb / (2.0 * (1.0 - cs)), 1.0);
}

fn vivid_light_generic(cb: f32, cs: f32) -> f32 {
    if (cs <= 0.5) {
        if (cb >= 1.0 - EDGE) { return 1.0; }
        if (cs <= 0.0) { return 0.0; }
        return 1.0 - min((1.0 - cb) / (2.0 * cs), 1.0);
    }
    if (cb <= EDGE) { return 0.0; }
    if (cs >= 1.0) { return 1.0; }
    return min(cb / (2.0 * (1.0 - cs)), 1.0);
}

// Single-return switch for DX12 FXC X3507 safety (mirrors anim_gpu.wgsl & psblend.rs).
fn blend_channel(mode: u32, cb: f32, cs: f32, hdr: bool) -> f32 {
    let hi = select(1.0, F32_MAX, hdr);
    var r = cs;
    switch mode {
        case 3u: { r = min(cb, cs); }
        case 4u: { r = cb * cs; }
        case 5u: { r = color_burn(cb, cs); }
        case 6u: { r = max(cb + cs - 1.0, 0.0); }
        case 8u: { r = max(cb, cs); }
        case 9u: { r = cb + cs - cb * cs; }
        case 10u: { r = color_dodge(cb, cs); }
        case 11u: { r = min(cb + cs, hi); }
        case 13u: { r = hard_light(cs, cb); }
        case 14u: { r = soft_light_ps(cb, cs); }
        case 15u: { r = hard_light(cb, cs); }
        case 16u: { r = vivid_light_ps(cb, cs); }
        case 17u: { r = clamp(cb + 2.0 * cs - 1.0, 0.0, 1.0); }
        case 18u: {
            if (cs <= 0.5) { r = min(cb, 2.0 * cs); } else { r = max(cb, 2.0 * cs - 1.0); }
        }
        case 19u: {
            r = select(0.0, 1.0, vivid_light_generic(cb, cs) >= 0.5 - 1e-6);
        }
        case 20u: { r = abs(cb - cs); }
        case 21u: { r = cb + cs - 2.0 * cb * cs; }
        case 22u: { r = max(cb - cs, 0.0); }
        case 23u: {
            if (cs <= 0.0) { r = select(1.0, 0.0, cb <= 0.0); } else { r = min(cb / cs, hi); }
        }
        case 28u: {
            if (cs >= 1.0) { r = 1.0; } else { r = min(cb * cb / (1.0 - cs), 1.0); }
        }
        case 29u: {
            if (cb >= 1.0) { r = 1.0; } else { r = min(cs * cs / (1.0 - cb), 1.0); }
        }
        case 30u: { r = 1.0 - abs(1.0 - cb - cs); }
        case 31u: {
            let b = u32(floor(clamp(cb, 0.0, 1.0) * 255.0 + 0.5));
            let s = u32(floor(clamp(cs, 0.0, 1.0) * 255.0 + 0.5));
            r = f32(b ^ s) / 255.0;
        }
        case 32u: {
            if (cs <= 0.0) { r = 0.0; } else { r = max(1.0 - (1.0 - cb) / cs, 0.0); }
        }
        case 33u: {
            if (cs >= 1.0) { r = 1.0; } else { r = min(cb / (1.0 - cs), 1.0); }
        }
        default: { r = cs; }
    }
    return r;
}

fn lum(c: vec3<f32>) -> f32 { return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b; }

fn clip_color(c: vec3<f32>, top: f32) -> vec3<f32> {
    let l = lum(c);
    let n = min(min(c.r, c.g), c.b);
    let x = max(max(c.r, c.g), c.b);
    var out = c;
    if (n < 0.0) {
        let d = l - n;
        if (l > 0.0 && d > 0.0) { out = l + (out - l) * l / d; } else { out = vec3<f32>(l); }
    }
    if (x > top) {
        let d = x - l;
        if (l < top && d > 0.0) { out = l + (out - l) * (top - l) / d; } else { out = vec3<f32>(l); }
    }
    return out;
}

fn set_lum(c: vec3<f32>, l: f32, top: f32) -> vec3<f32> { return clip_color(c + (l - lum(c)), top); }
fn sat(c: vec3<f32>) -> f32 { return max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b); }

fn set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    if (mx > mn) { return (c - mn) * s / (mx - mn); }
    return vec3<f32>(0.0);
}

fn blend_rgb(mode: u32, cb: vec3<f32>, cs: vec3<f32>, hdr: bool) -> vec3<f32> {
    let top = select(1.0, F32_MAX, hdr);
    var out = cs;
    switch mode {
        case 24u: { out = set_lum(set_sat(cs, sat(cb)), lum(cb), top); }
        case 25u: { out = set_lum(set_sat(cb, sat(cs)), lum(cb), top); }
        case 26u: { out = set_lum(cs, lum(cb), top); }
        case 27u: { out = set_lum(cb, lum(cs), top); }
        case 7u: { out = select(cb, cs, lum(cs) < lum(cb)); }
        case 12u: { out = select(cb, cs, lum(cs) > lum(cb)); }
        default: {
            out = vec3<f32>(
                blend_channel(mode, cb.r, cs.r, hdr),
                blend_channel(mode, cb.g, cs.g, hdr),
                blend_channel(mode, cb.b, cs.b, hdr),
            );
        }
    }
    return out;
}

fn composite_ps_blend(mode: u32, b: vec4<f32>, s: vec4<f32>, hdr: bool) -> vec4<f32> {
    let sa = clamp(s.a, 0.0, 1.0);
    if (sa <= 1e-6) {
        return b;
    }
    let ab = clamp(b.a, 0.0, 1.0);
    let ao = ab + (1.0 - ab) * sa;
    if (ao <= 1e-6) {
        return vec4<f32>(0.0);
    }
    if (mode == M_NORMAL) {
        let rgb = ((1.0 - sa) * ab * b.rgb + sa * s.rgb) / ao;
        return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(ao, 0.0, 1.0));
    }
    let bl = blend_rgb(mode, b.rgb, s.rgb, hdr);
    let wb = ab * (1.0 - sa) / ao;
    let wbs = ab * sa / ao;
    let ws = (1.0 - ab) * sa / ao;
    return vec4<f32>(clamp(wb * b.rgb + wbs * bl + ws * s.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(ao, 0.0, 1.0));
}

@fragment
fn fs_plane_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lp = vec2<i32>(floor(pos.xy));
    let b = textureLoad(tex_a, lp, 0);
    let roi_org = u_comp.roi.xy;
    let roi_sz = u_comp.roi.zw;
    let local = lp - roi_org;
    if (local.x < 0 || local.y < 0 || local.x >= roi_sz.x || local.y >= roi_sz.y) {
        return b;
    }

    let src_sz = u_comp.src_dims.xy;
    let flags = u32(u_comp.src_dims.w);
    var pm: vec4<f32>;
    if (src_sz.x == roi_sz.x && src_sz.y == roi_sz.y) {
        pm = textureLoad(tex_b, local, 0);
    } else {
        let sx = (f32(local.x) + 0.5) * (f32(src_sz.x) / f32(max(roi_sz.x, 1))) - 0.5;
        let sy = (f32(local.y) + 0.5) * (f32(src_sz.y) / f32(max(roi_sz.y, 1))) - 0.5;
        pm = sample_clamped_bilinear(tex_b, src_sz, vec2<f32>(sx, sy));
    }

    // Additive particle layer composite (matches particles.rs::blend_particle_pixel additive path).
    if ((flags & COMP_FLAG_PARTICLE_ADDITIVE) != 0u) {
        let add_rgb = max(pm.rgb, vec3<f32>(0.0));
        let add_a = clamp(pm.a, 0.0, 1.0);
        if (add_rgb.r <= 1e-6 && add_rgb.g <= 1e-6 && add_rgb.b <= 1e-6 && add_a <= 1e-6) {
            return b;
        }
        let da = clamp(b.a, 0.0, 1.0);
        let d_rgb = clamp(b.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        if (da >= 1.0 - 1e-6) {
            return vec4<f32>(clamp(d_rgb + add_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
        }
        let out_a = clamp(da + add_a * (1.0 - da), 0.0, 1.0);
        if (out_a <= 1e-6) {
            return vec4<f32>(0.0);
        }
        return vec4<f32>(clamp((d_rgb * da + add_rgb) / out_a, vec3<f32>(0.0), vec3<f32>(1.0)), out_a);
    }

    var s = unpremul(pm);
    if (s.a <= 1e-6) {
        return b;
    }
    let h = clamp(u_comp.haze_alpha.x, 0.0, 1.0);
    if (h > 1e-6) {
        let hr = clamp(u_comp.haze_rgb.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        s = vec4<f32>(clamp(mix(s.rgb, hr, h), vec3<f32>(0.0), vec3<f32>(1.0)), s.a);
    }
    let na = clamp(u_comp.haze_alpha.y, 0.0, 1.0);
    s.a = clamp(s.a * na, 0.0, 1.0);
    if (s.a <= 1e-6) {
        return b;
    }
    let mode = u32(u_comp.src_dims.z);
    let hdr = (flags & COMP_FLAG_HDR) != 0u;
    return composite_ps_blend(mode, b, s, hdr);
}

// ---- Pass 4: GPU Instanced 2.5D Particles --------------------------------------------------

struct ParticleInstIn {
    @location(0) pos_vel: vec4<f32>,     // sx, sy, vx, vy
    @location(1) shape: vec4<f32>,       // radius_px, dof_blur_px, rot_rad, aspect_y
    @location(2) color_alpha: vec4<f32>, // r, g, b, alpha
    @location(3) flags: vec2<u32>,       // kind_u32, additive_u32
};

struct ParticleVOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) pos_vel: vec4<f32>,
    @location(1) @interpolate(flat) shape: vec4<f32>,
    @location(2) @interpolate(flat) color_alpha: vec4<f32>,
    @location(3) @interpolate(flat) flags: vec2<u32>,
};

fn particle_quad_corner(vi: u32) -> vec2<f32> {
    var c = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
    );
    return c[vi];
}

fn snow_half_stretch(eff_r: f32, speed_mag: f32) -> f32 {
    let stretch_t = clamp((speed_mag - 140.0) / 420.0, 0.0, 1.0);
    return clamp(stretch_t * (speed_mag * 0.016 + eff_r * 1.4), 0.0, 140.0);
}

fn particle_bound(kind: u32, radius_px: f32, dof_blur_px: f32, vx: f32, vy: f32, aspect_y: f32) -> f32 {
    var b = radius_px + dof_blur_px + 2.0;
    switch kind {
        case 0u: { // Rain
            let speed_mag = length(vec2<f32>(vx, vy));
            let streak_len = clamp(radius_px * 6.5 + speed_mag * 0.024, 6.0, 450.0);
            let half_w = clamp(radius_px * 0.22 + dof_blur_px * 0.42, 0.42, 24.0);
            let aa = max(1.0 + dof_blur_px * 0.45, 1.0);
            b = streak_len * 0.5 + half_w + aa * 0.5 + 1.5;
        }
        case 1u: { // Snow
            let eff_r = max(radius_px, 0.4) + dof_blur_px * 0.75;
            let half_stretch = snow_half_stretch(eff_r, length(vec2<f32>(vx, vy)));
            b = eff_r + half_stretch + 1.5;
        }
        case 2u: { // Dust
            b = (max(radius_px, 0.4) + dof_blur_px * 0.75) * 1.45 + 1.5;
        }
        case 3u: { // Sakura
            let asp = clamp(aspect_y, 0.28, 0.85);
            let rx_axis = max(radius_px * 1.15 + dof_blur_px * 0.55, 0.5);
            let ry_axis = max(radius_px * asp + dof_blur_px * 0.55, 0.4);
            b = max(rx_axis, ry_axis) + 1.5;
        }
        case 4u: { // Embers
            b = (max(radius_px, 0.5) + dof_blur_px * 0.65) * 2.0 + 1.5;
        }
        case 5u: { // WindMist
            let speed_mag = length(vec2<f32>(vx, vy));
            let eff_r = max(radius_px, 0.8) + dof_blur_px * 0.85;
            let rx_axis = clamp(eff_r * 4.5 + speed_mag * 0.045, eff_r * 2.5, 420.0);
            let ry_axis = clamp(eff_r * 0.95, 1.2, 160.0);
            b = max(rx_axis, ry_axis) * 1.55 + 2.0;
        }
        default: {
            b = radius_px + dof_blur_px + 2.0;
        }
    }
    return b;
}

@vertex
fn vs_particle(@builtin(vertex_index) vi: u32, inst: ParticleInstIn) -> ParticleVOut {
    let kind = inst.flags.x;
    let radius_px = inst.shape.x;
    let dof_blur_px = inst.shape.y;
    let vel = inst.pos_vel.zw;
    let speed_mag = length(vel);
    let corner = particle_quad_corner(vi);
    var px = inst.pos_vel.xy;
    switch kind {
        case 0u: { // Rain: tight velocity-oriented streak quad
            let dir = select(vec2<f32>(0.0, 1.0), vel / max(speed_mag, 1e-4), speed_mag > 1e-3);
            let perp = vec2<f32>(-dir.y, dir.x);
            let streak_len = clamp(radius_px * 6.5 + speed_mag * 0.024, 6.0, 450.0);
            let half_w = clamp(radius_px * 0.22 + dof_blur_px * 0.42, 0.42, 24.0);
            let aa = max(1.0 + dof_blur_px * 0.45, 1.0);
            let half_along = streak_len * 0.5 + 1.5;
            let half_perp = half_w + aa * 0.5 + 1.5;
            px = inst.pos_vel.xy + dir * (corner.x * half_along) + perp * (corner.y * half_perp);
        }
        case 1u: { // Snow: oriented stretched capsule quad
            let dir = select(vec2<f32>(1.0, 0.0), vel / max(speed_mag, 1e-4), speed_mag > 1e-3);
            let perp = vec2<f32>(-dir.y, dir.x);
            let eff_r = max(radius_px, 0.4) + dof_blur_px * 0.75;
            let half_stretch = snow_half_stretch(eff_r, speed_mag);
            let half_along = half_stretch + eff_r + 1.5;
            let half_perp = eff_r + 1.5;
            px = inst.pos_vel.xy + dir * (corner.x * half_along) + perp * (corner.y * half_perp);
        }
        case 5u: { // WindMist: oriented elongated mist wisp quad
            let dir = select(vec2<f32>(1.0, 0.0), vel / max(speed_mag, 1e-4), speed_mag > 1e-3);
            let perp = vec2<f32>(-dir.y, dir.x);
            let eff_r = max(radius_px, 0.8) + dof_blur_px * 0.85;
            let rx_axis = clamp(eff_r * 4.5 + speed_mag * 0.045, eff_r * 2.5, 420.0);
            let ry_axis = clamp(eff_r * 0.95, 1.2, 160.0);
            let half_along = rx_axis * 1.55 + 2.0;
            let half_perp = ry_axis * 1.55 + 2.0;
            px = inst.pos_vel.xy + dir * (corner.x * half_along) + perp * (corner.y * half_perp);
        }
        default: {
            let bound = particle_bound(kind, radius_px, dof_blur_px, vel.x, vel.y, inst.shape.w);
            px = inst.pos_vel.xy + corner * bound;
        }
    }
    let out_w = max(u_particle.viewport.x, 1.0);
    let out_h = max(u_particle.viewport.y, 1.0);
    let ndc = vec2<f32>((px.x / out_w) * 2.0 - 1.0, 1.0 - (px.y / out_h) * 2.0);
    return ParticleVOut(vec4<f32>(ndc, 0.0, 1.0), inst.pos_vel, inst.shape, inst.color_alpha, inst.flags);
}

@fragment
fn fs_particle(in: ParticleVOut) -> @location(0) vec4<f32> {
    let r = in.pos.xy - in.pos_vel.xy;
    let radius_px = in.shape.x;
    let dof_blur_px = in.shape.y;
    let rot_rad = in.shape.z;
    let aspect_y = in.shape.w;
    let kind = in.flags.x;
    let additive = in.flags.y != 0u;
    var px_rgb = clamp(in.color_alpha.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let alpha = clamp(in.color_alpha.a, 0.0, 1.0);
    var cov = 0.0;

    switch kind {
        case 0u: { // Rain
            let speed_mag = length(in.pos_vel.zw);
            let dir = select(vec2<f32>(0.0, 1.0), in.pos_vel.zw / max(speed_mag, 1e-4), speed_mag > 1e-3);
            let streak_len = clamp(radius_px * 6.5 + speed_mag * 0.024, 6.0, 450.0);
            let half_len = streak_len * 0.5;
            let base_w = max(radius_px * 0.22, 0.42);
            let half_w = clamp(radius_px * 0.22 + dof_blur_px * 0.42, 0.42, 24.0);
            let dof_atten = clamp(pow(base_w / half_w, 0.85), 0.20, 1.0);
            let aa = max(1.0 + dof_blur_px * 0.45, 1.0);
            let along = r.x * dir.x + r.y * dir.y;
            if (abs(along) < half_len) {
                let u_taper = clamp((along + half_len) / max(streak_len, 1e-4), 0.0, 1.0);
                let local_half_w = half_w * (0.45 + 0.55 * u_taper);
                let perp = abs(r.x * (-dir.y) + r.y * dir.x);
                if (perp < local_half_w + aa * 0.5) {
                    let edge_cov = smoothstep01((local_half_w + aa * 0.5 - perp) / aa);
                    let tip_weight = 0.35 + 0.65 * u_taper;
                    let taper = pow(max(sin(PI * u_taper), 0.0), 0.85) * tip_weight;
                    cov = edge_cov * taper * alpha * dof_atten;
                }
            }
        }
        case 1u: { // Snow
            let base_r = max(radius_px, 0.4);
            let eff_r = base_r + dof_blur_px * 0.75;
            let speed_mag = length(in.pos_vel.zw);
            let half_stretch = snow_half_stretch(eff_r, speed_mag);
            let dir = select(vec2<f32>(1.0, 0.0), in.pos_vel.zw / max(speed_mag, 1e-4), speed_mag > 1e-3);
            let dof_atten = clamp(pow(base_r / eff_r, 1.35), 0.18, 1.0);
            let stretch_atten = clamp(eff_r / (eff_r + half_stretch * 0.45), 0.32, 1.0);
            let outer = eff_r + 1.0;
            var d = length(r);
            var long_fade = 1.0;
            if (half_stretch > 0.01) {
                let along = r.x * dir.x + r.y * dir.y;
                let perp = r.x * (-dir.y) + r.y * dir.x;
                let clamped_along = clamp(along, -half_stretch, half_stretch);
                d = length(vec2<f32>(along - clamped_along, perp));
                let u_s = clamp((clamped_along + half_stretch) / (2.0 * half_stretch), 0.0, 1.0);
                long_fade = 0.55 + 0.45 * max(sin(PI * u_s), 0.0);
            }
            if (d < outer) {
                let inv_r = 1.0 / max(eff_r, 0.5);
                let soft_edge = clamp(0.35 + (dof_blur_px * inv_r) * 0.55, 0.25, 0.95);
                let t = clamp(d * inv_r, 0.0, 1.0);
                let shape_v = smoothstep01((1.0 - t) / soft_edge);
                let aa = clamp(eff_r + 0.5 - d, 0.0, 1.0);
                cov = min(shape_v, aa) * long_fade * alpha * dof_atten * stretch_atten;
            }
        }
        case 2u: { // Dust
            let base_r = max(radius_px, 0.4);
            let eff_r = base_r + dof_blur_px * 0.75;
            let atten = clamp(pow(base_r / eff_r, 1.2), 0.20, 1.0);
            let outer = eff_r * 1.45 + 1.0;
            let d2 = dot(r, r);
            if (d2 < outer * outer) {
                let inv_r2 = 1.0 / max(eff_r * eff_r, 0.25);
                let gauss = exp(-2.8 * d2 * inv_r2);
                let fade = clamp(outer - sqrt(d2), 0.0, 1.0);
                cov = gauss * fade * alpha * atten;
            }
        }
        case 3u: { // Sakura
            let asp = clamp(aspect_y, 0.28, 0.85);
            let rx_axis = max(radius_px * 1.15 + dof_blur_px * 0.55, 0.5);
            let ry_axis = max(radius_px * asp + dof_blur_px * 0.55, 0.4);
            let base_area = (radius_px * 1.15) * (radius_px * asp);
            let eff_area = max(rx_axis * ry_axis, 0.1);
            let atten = clamp(pow(max(base_area, 0.0) / eff_area, 0.7), 0.20, 1.0);
            let s_r = sin(rot_rad);
            let c_r = cos(rot_rad);
            let lx = r.x * c_r + r.y * s_r;
            let ly = -r.x * s_r + r.y * c_r;
            let en = length(vec2<f32>(lx / rx_axis, ly / ry_axis));
            let aa_norm = clamp((1.0 + dof_blur_px * 0.65) / max(min(rx_axis, ry_axis), 0.5), 0.08, 0.95);
            let edge = 1.0 + aa_norm * 0.35;
            if (en < edge) {
                cov = smoothstep01((edge - en) / aa_norm) * alpha * atten;
            }
        }
        case 4u: { // Embers
            let base_r = max(radius_px, 0.5);
            let eff_r = base_r + dof_blur_px * 0.65;
            let halo_r = eff_r * 2.0;
            let atten = clamp(pow(base_r / eff_r, 1.15), 0.22, 1.0);
            let outer = halo_r + 1.0;
            let d2 = dot(r, r);
            if (d2 < outer * outer) {
                let core_r = max(eff_r * 0.55, 0.35);
                let core = exp(-2.4 * d2 / (core_r * core_r));
                let halo = exp(-3.2 * d2 / max(halo_r * halo_r, 0.25)) * 0.55;
                let fade = clamp(outer - sqrt(d2), 0.0, 1.0);
                cov = min(core + halo, 1.0) * fade * alpha * atten;
                let heat = clamp(core * 0.55, 0.0, 0.65);
                px_rgb = px_rgb + (vec3<f32>(1.0) - px_rgb) * heat;
            }
        }
        case 5u: { // WindMist
            let speed_mag = length(in.pos_vel.zw);
            let dir = select(vec2<f32>(1.0, 0.0), in.pos_vel.zw / max(speed_mag, 1e-4), speed_mag > 1e-3);
            let base_r = max(radius_px, 0.8);
            let eff_r = base_r + dof_blur_px * 0.85;
            let rx_axis = clamp(eff_r * 4.5 + speed_mag * 0.045, eff_r * 2.5, 420.0);
            let ry_axis = clamp(eff_r * 0.95, 1.2, 160.0);
            let atten = clamp(pow(base_r / eff_r, 0.85), 0.18, 1.0);
            let along = r.x * dir.x + r.y * dir.y;
            let perp = r.x * (-dir.y) + r.y * dir.x;
            let nx = along / max(rx_axis, 0.5);
            let ny = perp / max(ry_axis, 0.5);
            let q2 = nx * nx + ny * ny;
            if (q2 < 2.4025) {
                let gauss = exp(-2.6 * q2);
                let fade = smoothstep01((1.55 - sqrt(q2)) / 0.55);
                cov = gauss * fade * 0.55 * alpha * atten;
            }
        }
        default: {
            cov = 0.0;
        }
    }

    cov = clamp(cov, 0.0, 1.0);
    if (cov <= 1e-6) {
        discard;
    }
    if (additive) {
        let add_rgb = px_rgb * cov;
        let cov_luma = clamp(max(dot(add_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), cov * 0.5), 0.0, 1.0);
        return vec4<f32>(add_rgb, cov_luma);
    }
    return vec4<f32>(px_rgb * cov, cov);
}

// ---- Pass 5: GPU Camera Post-FX Chain ------------------------------------------------------

fn sample_bilinear_channel_alpha_ca(sz: vec2<i32>, sx: f32, sy: f32, ch: u32) -> vec2<f32> {
    let max_c = vec2<f32>(f32(max(sz.x - 1, 0)), f32(max(sz.y - 1, 0)));
    let c = clamp(vec2<f32>(sx, sy), vec2<f32>(0.0), max_c);
    let f = floor(c);
    let x0 = i32(f.x);
    let y0 = i32(f.y);
    let x1 = min(x0 + 1, sz.x - 1);
    let y1 = min(y0 + 1, sz.y - 1);
    let tx = c.x - f.x;
    let ty = c.y - f.y;

    let p00 = textureLoad(tex_a, vec2<i32>(x0, y0), 0);
    let p10 = textureLoad(tex_a, vec2<i32>(x1, y0), 0);
    let p01 = textureLoad(tex_a, vec2<i32>(x0, y1), 0);
    let p11 = textureLoad(tex_a, vec2<i32>(x1, y1), 0);

    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;

    let a00 = clamp(p00.a, 0.0, 1.0);
    let a10 = clamp(p10.a, 0.0, 1.0);
    let a01 = clamp(p01.a, 0.0, 1.0);
    let a11 = clamp(p11.a, 0.0, 1.0);
    let a = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
    if (a <= 1e-6) {
        return vec2<f32>(0.0, 0.0);
    }
    let c00 = clamp(select(p00.b, p00.r, ch == 0u), 0.0, 1.0);
    let c10 = clamp(select(p10.b, p10.r, ch == 0u), 0.0, 1.0);
    let c01 = clamp(select(p01.b, p01.r, ch == 0u), 0.0, 1.0);
    let c11 = clamp(select(p11.b, p11.r, ch == 0u), 0.0, 1.0);
    let val = (c00 * a00 * w00 + c10 * a10 * w10 + c01 * a01 * w01 + c11 * a11 * w11) / a;
    return vec2<f32>(clamp(val, 0.0, 1.0), clamp(a, 0.0, 1.0));
}

@fragment
fn fs_post_ca(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lp = vec2<i32>(floor(pos.xy));
    let sz = vec2<i32>(max(i32(u_ca.params.x), 1), max(i32(u_ca.params.y), 1));
    let center = textureLoad(tex_a, lp, 0);
    let ca_a = clamp(center.a, 0.0, 1.0);
    if (ca_a <= 1e-6) {
        return center;
    }
    let shift = u_ca.params.z;
    let nx = ((f32(lp.x) + 0.5) / u_ca.params.x) * 2.0 - 1.0;
    let ny = ((f32(lp.y) + 0.5) / u_ca.params.y) * 2.0 - 1.0;
    let radial = u_ca.flags.x != 0u;
    let ox = select(shift, nx * shift, radial);
    let oy = select(0.0, ny * shift, radial);
    let r_s = sample_bilinear_channel_alpha_ca(sz, f32(lp.x) + ox, f32(lp.y) + oy, 0u);
    let b_s = sample_bilinear_channel_alpha_ca(sz, f32(lp.x) - ox, f32(lp.y) - oy, 2u);
    let c0 = clamp(center.r, 0.0, 1.0);
    let c1 = clamp(center.g, 0.0, 1.0);
    let c2 = clamp(center.b, 0.0, 1.0);
    let r = clamp(c0 + (r_s.x - c0) * r_s.y, 0.0, 1.0);
    let b = clamp(c2 + (b_s.x - c2) * b_s.y, 0.0, 1.0);
    return vec4<f32>(r, c1, b, ca_a);
}

fn bright_pass_pixel(p: vec4<f32>, threshold: f32, knee: f32, tint: vec3<f32>) -> vec3<f32> {
    let a = clamp(p.a, 0.0, 1.0);
    if (a <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let pr = clamp(p.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * a;
    let luma = dot(pr, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (luma <= 1e-6) {
        return vec3<f32>(0.0);
    }
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let contrib = max(luma - threshold, (soft * soft) / (4.0 * knee));
    if (contrib <= 0.0) {
        return vec3<f32>(0.0);
    }
    let scale = contrib / luma;
    return pr * scale * tint;
}

@fragment
fn fs_post_bloom_extract(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let bp = vec2<i32>(floor(pos.xy));
    let sw = max(i32(u_bloom.dims.x), 1);
    let sh = max(i32(u_bloom.dims.y), 1);
    let bw = max(i32(u_bloom.dims.z), 1);
    let bh = max(i32(u_bloom.dims.w), 1);
    let threshold = u_bloom.params.x;
    let knee = max(u_bloom.params.y, 1e-4);
    let tint = u_bloom.tint.rgb;

    if (bw == sw && bh == sh) {
        let p = textureLoad(tex_a, bp, 0);
        return vec4<f32>(bright_pass_pixel(p, threshold, knee, tint), 1.0);
    }

    let sx0 = (bp.x * sw) / bw;
    let sx1 = min(max(((bp.x + 1) * sw) / bw, sx0 + 1), sw);
    let sy0 = (bp.y * sh) / bh;
    let sy1 = min(max(((bp.y + 1) * sh) / bh, sy0 + 1), sh);
    var acc = vec3<f32>(0.0);
    var cnt = 0.0;
    for (var sy = sy0; sy < sy1; sy = sy + 1) {
        for (var sx = sx0; sx < sx1; sx = sx + 1) {
            let p = textureLoad(tex_a, vec2<i32>(sx, sy), 0);
            acc = acc + bright_pass_pixel(p, threshold, knee, tint);
            cnt = cnt + 1.0;
        }
    }
    return vec4<f32>(select(vec3<f32>(0.0), acc / cnt, cnt > 0.0), 1.0);
}

@fragment
fn fs_post_bloom_composite(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lp = vec2<i32>(floor(pos.xy));
    let p = textureLoad(tex_a, lp, 0);
    let w = f32(max(u_bloom.dims.x, 1u));
    let h = f32(max(u_bloom.dims.y, 1u));
    let gw = i32(max(u_bloom.dims.z, 1u));
    let gh = i32(max(u_bloom.dims.w, 1u));
    let bx_f = (f32(lp.x) + 0.5) * (f32(gw) / w) - 0.5;
    let by_f = (f32(lp.y) + 0.5) * (f32(gh) / h) - 0.5;
    let glow = sample_clamped_bilinear(tex_b, vec2<i32>(gw, gh), vec2<f32>(bx_f, by_f)).rgb;
    let g = glow * u_bloom.params.z;
    if (g.r <= 1e-6 && g.g <= 1e-6 && g.b <= 1e-6) {
        return p;
    }
    let a = clamp(p.a, 0.0, 1.0);
    let base = clamp(p.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (a >= 1.0 - 1e-6) {
        return vec4<f32>(clamp(base + g * (vec3<f32>(1.0) - base * 0.35), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    let g_luma = dot(g, vec3<f32>(0.2126, 0.7152, 0.0722));
    let out_a = clamp(a + clamp(g_luma, 0.0, 1.0) * (1.0 - a), 0.0, 1.0);
    if (out_a <= 1e-6) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(clamp((base * a + g) / out_a, vec3<f32>(0.0), vec3<f32>(1.0)), out_a);
}

fn hash_u32(v_in: u32) -> u32 {
    var x = v_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn tri_noise_u32(h: u32) -> f32 {
    let h1 = hash_u32(h);
    let h2 = hash_u32(h ^ 0x9e3779b9u);
    let u1 = f32(h1 & 0x00ffffffu) * (1.0 / 16777215.0);
    let u2 = f32(h2 & 0x00ffffffu) * (1.0 / 16777215.0);
    return u1 - u2;
}

@fragment
fn fs_post_vig_grain_lb(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lp = vec2<i32>(floor(pos.xy));
    let w = max(u_vgl.dims_seed.x, 1u);
    let h = max(u_vgl.dims_seed.y, 1u);
    let seed = u_vgl.dims_seed.z;
    let flags = u_vgl.dims_seed.w;

    let p = textureLoad(tex_a, lp, 0);
    var rgb = clamp(p.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    var a = clamp(p.a, 0.0, 1.0);

    if (a > 1e-6) {
        if ((flags & VGL_FLAG_VIG) != 0u) {
            let nx = ((f32(lp.x) + 0.5) / f32(w)) * 2.0 - 1.0;
            let ny = ((f32(lp.y) + 0.5) / f32(h)) * 2.0 - 1.0;
            let d_box = max(abs(nx), abs(ny));
            let d_circ = sqrt(nx * nx + ny * ny) * FRAC_1_SQRT_2;
            let d = d_box + (d_circ - d_box) * u_vgl.vig_a.y;
            let t = clamp((d - u_vgl.vig_a.z) * u_vgl.vig_a.w, 0.0, 1.0);
            let v = t * t * (3.0 - 2.0 * t);
            let mix_k = clamp(v * u_vgl.vig_a.x, 0.0, 1.0);
            rgb = rgb + (u_vgl.vig_col.rgb - rgb) * mix_k;
        }

        if ((flags & VGL_FLAG_GRAIN) != 0u) {
            let gx = u32(max(floor(f32(lp.x) * u_vgl.grain_p.y), 0.0));
            let gy = u32(max(floor(f32(lp.y) * u_vgl.grain_p.y), 0.0));
            let base_h = hash_u32(seed ^ (gy * 0x94d049bbu) ^ (gx * 0x517cc1b7u));
            let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let mid_weight = 1.0 - abs(2.0 * luma - 1.0) * 0.35;
            let amp = u_vgl.grain_p.x * 0.25 * mid_weight;
            if ((flags & VGL_FLAG_GRAIN_COLORED) != 0u) {
                let nl = tri_noise_u32(base_h);
                let nr = (nl * 0.7 + tri_noise_u32(base_h ^ 0xa5a51111u) * 0.3) * amp;
                let ng = (nl * 0.7 + tri_noise_u32(base_h ^ 0x5a5a2222u) * 0.3) * amp;
                let nb = (nl * 0.7 + tri_noise_u32(base_h ^ 0x3c3c3333u) * 0.3) * amp;
                rgb = clamp(rgb + vec3<f32>(nr, ng, nb), vec3<f32>(0.0), vec3<f32>(1.0));
            } else {
                let n = tri_noise_u32(base_h) * amp;
                rgb = clamp(rgb + vec3<f32>(n), vec3<f32>(0.0), vec3<f32>(1.0));
            }
        }
    }

    if ((flags & VGL_FLAG_LETTERBOX) != 0u) {
        let bar_h = u_vgl.lb_a.x;
        let top_cov = clamp(bar_h - f32(lp.y), 0.0, 1.0);
        let bot_cov = clamp(bar_h - f32(i32(h) - 1 - lp.y), 0.0, 1.0);
        let lb_sa = clamp(u_vgl.lb_a.y * max(top_cov, bot_cov), 0.0, 1.0);
        if (lb_sa > 1e-6) {
            let inv_sa = 1.0 - lb_sa;
            let out_a = lb_sa + a * inv_sa;
            if (out_a <= 1e-6) {
                rgb = vec3<f32>(0.0);
                a = 0.0;
            } else {
                rgb = clamp((u_vgl.lb_col.rgb * lb_sa + rgb * a * inv_sa) / out_a, vec3<f32>(0.0), vec3<f32>(1.0));
                a = clamp(out_a, 0.0, 1.0);
            }
        }
    }

    return vec4<f32>(rgb, a);
}

// ---- Pass 6: HUD Over + Value Check + Premultiplied sRGB Output Encode ---------------------

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let hi = 1.055 * pow(max(c, vec3<f32>(1e-12)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, c * 12.92, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_camera_output(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lp = vec2<i32>(floor(pos.xy));
    var c = textureLoad(tex_a, lp, 0);

    if (u_out.flags.x != 0u) {
        let hud_sz = u_out.hud_dims.xy;
        let sx = u_out.hud_row0.x * pos.x + u_out.hud_row0.y * pos.y + u_out.hud_row0.z;
        let sy = u_out.hud_row1.x * pos.x + u_out.hud_row1.y * pos.y + u_out.hud_row1.z;
        let hud_pm = sample_premul_oob_bilinear(tex_b, hud_sz, vec2<f32>(sx, sy));
        let hud_straight = unpremul(hud_pm);
        c = composite_over_straight(c, hud_straight);
    }

    let a = clamp(c.a, 0.0, 1.0);
    var rgb = clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (u_out.flags.z != 0u) {
        rgb = clamp(srgb_encode(rgb), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (u_out.flags.y != 0u) {
        let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        rgb = vec3<f32>(luma);
    }
    return vec4<f32>(rgb * a, a);
}
