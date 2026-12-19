// PhotoCraft Shared Native GPU Adjustment Pass.
//
// Strictly core WGSL 1.0 (Capabilities::empty(), filterable: false + textureLoad,
// zero optional extensions, single-return switches for DX12 FXC X3507 compatibility).
// Mirrors `compose.wgsl::adjust()`, `psblend::blend_rgb_fill()`, and `anim_gpu.wgsl` mask sampling.

const EDGE: f32 = 1e-4;
const F32_MAX: f32 = 0x1.fffffep+127f;
const M_NORMAL: u32 = 1u;

const AF_HDR: u32 = 1u;
const AF_HAS_MASK: u32 = 2u;
const AF_MASK_TEX: u32 = 4u;
const AF_MASK_LINKED: u32 = 8u;
const AF_HAS_AFFINE: u32 = 16u;

struct AdjustUniform {
    dst_rect: vec4<f32>,    // x0, y0, w, h
    mask_rect: vec4<f32>,   // x0, y0, w, h
    inv_row0: vec4<f32>,    // a, c, e, 0 (linked mask inverse affine row 0)
    inv_row1: vec4<f32>,    // b, d, f, 0 (linked mask inverse affine row 1)
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    p3: vec4<f32>,
    params: vec4<f32>,      // opacity, fill_opacity, mask_density, mask_default
    kind: i32,
    blend_mode: u32,
    flags: u32,
    quant_steps: f32,
};

@group(0) @binding(0) var backdrop_tex: texture_2d<f32>;
@group(0) @binding(1) var mask_tex: texture_2d<f32>;
@group(0) @binding(2) var lut_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> u_adj: AdjustUniform;

// ---- Vertex Entry --------------------------------------------------------------------------

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

// ---- Math & Mask Sampling Helpers ----------------------------------------------------------

fn inside_i32(p: vec2<i32>, sz: vec2<i32>) -> bool {
    return p.x >= 0 && p.y >= 0 && p.x < sz.x && p.y < sz.y;
}

fn round_half_up(x: f32) -> f32 {
    return floor(x + 0.5);
}

fn rem_euclid(x: f32, m: f32) -> f32 {
    return x - floor(x / m) * m;
}

fn load_r_oob(sz: vec2<i32>, p: vec2<i32>, def_val: f32) -> f32 {
    if (inside_i32(p, sz)) {
        return textureLoad(mask_tex, p, 0).r;
    }
    return def_val;
}

fn sample_r_bilinear_oob(sz: vec2<i32>, coord: vec2<f32>, def_val: f32) -> f32 {
    if (sz.x <= 0 || sz.y <= 0) {
        return def_val;
    }
    let f = floor(coord);
    let ix = i32(f.x);
    let iy = i32(f.y);
    let fx = coord.x - f.x;
    let fy = coord.y - f.y;
    let p00 = load_r_oob(sz, vec2<i32>(ix, iy), def_val);
    let p10 = load_r_oob(sz, vec2<i32>(ix + 1, iy), def_val);
    let p01 = load_r_oob(sz, vec2<i32>(ix, iy + 1), def_val);
    let p11 = load_r_oob(sz, vec2<i32>(ix + 1, iy + 1), def_val);
    return mix(mix(p00, p10, fx), mix(p01, p11, fx), fy);
}

fn eval_mask(doc_pt: vec2<f32>, flags: u32) -> f32 {
    if ((flags & AF_HAS_MASK) == 0u) {
        return 1.0;
    }
    var v = u_adj.params.w;
    if ((flags & AF_MASK_TEX) != 0u) {
        let m_sz = vec2<i32>(i32(u_adj.mask_rect.z), i32(u_adj.mask_rect.w));
        let linked = (flags & AF_MASK_LINKED) != 0u;
        let has_aff = (flags & AF_HAS_AFFINE) != 0u;
        if (linked && has_aff) {
            let src_pt = vec2<f32>(
                u_adj.inv_row0.x * doc_pt.x + u_adj.inv_row0.y * doc_pt.y + u_adj.inv_row0.z,
                u_adj.inv_row1.x * doc_pt.x + u_adj.inv_row1.y * doc_pt.y + u_adj.inv_row1.z,
            );
            let coord = src_pt - u_adj.mask_rect.xy - vec2<f32>(0.5);
            v = sample_r_bilinear_oob(m_sz, coord, u_adj.params.w);
        } else {
            let mp = vec2<i32>(floor(doc_pt)) - vec2<i32>(i32(u_adj.mask_rect.x), i32(u_adj.mask_rect.y));
            if (inside_i32(mp, m_sz)) {
                v = textureLoad(mask_tex, mp, 0).r;
            }
        }
    }
    return 1.0 - u_adj.params.z * (1.0 - clamp(v, 0.0, 1.0));
}

// ---- LUT Helpers ---------------------------------------------------------------------------

fn lut(row: i32, v: f32) -> f32 {
    let x = clamp(v, 0.0, 1.0) * 4095.0;
    let i = i32(floor(x));
    let j = min(i + 1, 4095);
    let f = x - f32(i);
    return textureLoad(lut_tex, vec2<i32>(i, row), 0).r * (1.0 - f)
        + textureLoad(lut_tex, vec2<i32>(j, row), 0).r * f;
}

fn lut_at(i: i32) -> f32 {
    return textureLoad(lut_tex, vec2<i32>(i % 4096, i / 4096), 0).r;
}

fn lut3(n: i32, r: i32, g: i32, b: i32) -> vec3<f32> {
    let i = ((b * n + g) * n + r) * 3;
    return vec3<f32>(lut_at(i), lut_at(i + 1), lut_at(i + 2));
}

fn bayer4(p: vec2<i32>) -> f32 {
    var m = array<f32, 16>(
        0.0, 8.0, 2.0, 10.0,
        12.0, 4.0, 14.0, 6.0,
        3.0, 11.0, 1.0, 9.0,
        15.0, 7.0, 13.0, 5.0,
    );
    return (m[(p.y & 3) * 4 + (p.x & 3)] + 0.5) / 16.0 - 0.5;
}

// ---- Color Transfer & Luminosity Helpers ---------------------------------------------------

fn srgb_to_linear(v: f32) -> f32 {
    if (v <= 0.04045) { return v / 12.92; }
    return pow((v + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb(v: f32) -> f32 {
    if (v <= 0.0031308) { return v * 12.92; }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn t_decode(v: f32, g: f32) -> f32 {
    if (g <= 0.0) { return srgb_to_linear(max(v, 0.0)); }
    return pow(max(v, 0.0), g);
}

fn t_encode(v: f32, g: f32) -> f32 {
    if (g <= 0.0) { return linear_to_srgb(max(v, 0.0)); }
    return pow(max(v, 0.0), 1.0 / g);
}

fn lum(c: vec3<f32>) -> f32 {
    return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b;
}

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

fn set_lum(c: vec3<f32>, l: f32, top: f32) -> vec3<f32> {
    return clip_color(c + (l - lum(c)), top);
}

fn sat(c: vec3<f32>) -> f32 {
    return max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b);
}

fn set_sat(c: vec3<f32>, s: f32) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    if (mx > mn) { return (c - mn) * s / (mx - mn); }
    return vec3<f32>(0.0);
}

// ---- Photoshop Adjustment Math (mirrors compose.wgsl::adjust) ------------------------------

fn vibrance_lin(c: vec3<f32>, v: f32, b0: vec4<f32>, b1: vec3<f32>) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    if (mx <= 0.0 || mx - mn <= 1e-9) { return c; }
    let t = 1.0 - mn / mx;
    let shape = t * (1.0 - t) * (2.0 - t + t * t) * mx * max(1.0 - mx, 0.0);
    var t2: f32;
    var v2: f32;
    if (v < 0.0) {
        let a = -v;
        t2 = t * (1.0 - a / 4.0) * (1.0 - a + a * t * (1.0 + t) / 2.0);
        v2 = mx - a * shape;
    } else {
        let d = mx - mn;
        var h: f32;
        if (mx == c.r) { h = rem_euclid((c.g - c.b) / d, 6.0); }
        else if (mx == c.g) { h = (c.b - c.r) / d + 2.0; }
        else { h = (c.r - c.g) / d + 4.0; }
        h = h * 60.0;
        var w = 0.0;
        if (h <= 30.0) { w = 1.0; }
        else if (h < 45.0) { w = (45.0 - h) / 15.0; }
        else if (h >= 300.0) { w = (h - 300.0) / 60.0; }
        let a = v * (1.0 - w) + 0.64 * pow(v, 1.6) * w;
        let boost = (b0.x * a + b0.y * a * a) * pow(t, b0.z) * pow(1.0 - t, b0.w)
            * exp((b1.x + b1.y * a + b1.z * (1.0 - t)) * max(1.0 - mx, 0.0));
        t2 = min(t * (1.0 + boost), 1.0);
        v2 = mx + v / 4.0 * shape;
    }
    let m2 = v2 * (1.0 - t2);
    let k = (v2 - m2) / (mx - mn);
    return vec3<f32>(m2) + (c - vec3<f32>(mn)) * k;
}

fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    let l = (mx + mn) / 2.0;
    if (abs(mx - mn) < 1e-7) { return vec3<f32>(0.0, 0.0, l); }
    let d = mx - mn;
    var s: f32;
    if (l > 0.5) { s = d / (2.0 - mx - mn); } else { s = d / (mx + mn); }
    var h: f32;
    if (mx == c.r) {
        h = rem_euclid((c.g - c.b) / d, 6.0);
    } else if (mx == c.g) {
        h = (c.b - c.r) / d + 2.0;
    } else {
        h = (c.r - c.g) / d + 4.0;
    }
    return vec3<f32>(h / 6.0, s, l);
}

fn hue_ch(p: f32, q: f32, t0: f32) -> f32 {
    let t = rem_euclid(t0, 1.0);
    if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
    if (t < 0.5) { return q; }
    if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
    return p;
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> vec3<f32> {
    if (s <= 0.0) { return vec3<f32>(l); }
    var q: f32;
    if (l < 0.5) { q = l * (1.0 + s); } else { q = l + s - l * s; }
    let p = 2.0 * l - q;
    return vec3<f32>(hue_ch(p, q, h + 1.0 / 3.0), hue_ch(p, q, h), hue_ch(p, q, h - 1.0 / 3.0));
}

fn posterize(v: f32, n: f32) -> f32 {
    let x = round_half_up(clamp(v, 0.0, 1.0) * 255.0);
    let bin = min(floor(x * n / 256.0), n - 1.0);
    return floor(bin * 255.0 / (n - 1.0)) / 255.0;
}

fn posterize16(v: f32, n: f32) -> f32 {
    let x = floor(clamp(v, 0.0, 1.0) * 32768.0 + 0.5);
    let bin = min(floor(x * n / 32768.0), n - 1.0);
    let step = floor(bin * 32768.0 / (n - 1.0));
    return floor((step * 255.0 + 16384.0) / 32768.0) / 255.0;
}

fn color_lookup(c: vec3<f32>, n: i32, tetra: bool) -> vec3<f32> {
    let m = f32(n - 1);
    let pos = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * m;
    let i0 = min(vec3<i32>(floor(pos)), vec3<i32>(n - 2));
    let f = pos - vec3<f32>(i0);
    let r = i0.x;
    let g = i0.y;
    let b = i0.z;
    if (tetra) {
        let c000 = lut3(n, r, g, b);
        let c111 = lut3(n, r + 1, g + 1, b + 1);
        if (f.x > f.y) {
            if (f.y > f.z) {
                return (1.0 - f.x) * c000 + (f.x - f.y) * lut3(n, r + 1, g, b) + (f.y - f.z) * lut3(n, r + 1, g + 1, b) + f.z * c111;
            } else if (f.x > f.z) {
                return (1.0 - f.x) * c000 + (f.x - f.z) * lut3(n, r + 1, g, b) + (f.z - f.y) * lut3(n, r + 1, g, b + 1) + f.y * c111;
            }
            return (1.0 - f.z) * c000 + (f.z - f.x) * lut3(n, r, g, b + 1) + (f.x - f.y) * lut3(n, r + 1, g, b + 1) + f.y * c111;
        }
        if (f.z > f.y) {
            return (1.0 - f.z) * c000 + (f.z - f.y) * lut3(n, r, g, b + 1) + (f.y - f.x) * lut3(n, r, g + 1, b + 1) + f.x * c111;
        } else if (f.z > f.x) {
            return (1.0 - f.y) * c000 + (f.y - f.z) * lut3(n, r, g + 1, b) + (f.z - f.x) * lut3(n, r, g + 1, b + 1) + f.x * c111;
        }
        return (1.0 - f.y) * c000 + (f.y - f.x) * lut3(n, r, g + 1, b) + (f.x - f.z) * lut3(n, r + 1, g + 1, b) + f.z * c111;
    }
    let c00 = mix(lut3(n, r, g, b), lut3(n, r + 1, g, b), f.x);
    let c10 = mix(lut3(n, r, g + 1, b), lut3(n, r + 1, g + 1, b), f.x);
    let c01 = mix(lut3(n, r, g, b + 1), lut3(n, r + 1, g, b + 1), f.x);
    let c11 = mix(lut3(n, r, g + 1, b + 1), lut3(n, r + 1, g + 1, b + 1), f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

fn selective_row(r: i32, w: f32, c: vec3<f32>, relative: bool) -> vec3<f32> {
    let k = lut_at(r * 4 + 3) / 100.0;
    var d = vec3<f32>(lut_at(r * 4), lut_at(r * 4 + 1), lut_at(r * 4 + 2)) / 100.0 + k;
    if (relative) {
        d = d * (1.0 - c);
    } else {
        d = d * select(min(2.0 * (1.0 - c), vec3<f32>(1.0)), min(2.0 * c, vec3<f32>(1.0)), d > vec3<f32>(0.0));
    }
    return select(vec3<f32>(0.0), d * w, w > 0.0);
}

fn selective_color(c: vec3<f32>, relative: bool) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    let md = c.r + c.g + c.b - mx - mn;
    var delta = selective_row(0, select(0.0, mx - md, c.r >= mx), c, relative);
    delta = delta + selective_row(1, select(0.0, md - mn, c.b <= mn), c, relative);
    delta = delta + selective_row(2, select(0.0, mx - md, c.g >= mx), c, relative);
    delta = delta + selective_row(3, select(0.0, md - mn, c.r <= mn), c, relative);
    delta = delta + selective_row(4, select(0.0, mx - md, c.b >= mx), c, relative);
    delta = delta + selective_row(5, select(0.0, md - mn, c.g <= mn), c, relative);
    delta = delta + selective_row(6, max((mn - 0.5) * 2.0, 0.0), c, relative);
    delta = delta + selective_row(7, clamp(1.0 - abs(mx - 0.5) - abs(mn - 0.5), 0.0, 1.0), c, relative);
    delta = delta + selective_row(8, max((0.5 - mx) * 2.0, 0.0), c, relative);
    return clamp(c - delta, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn exposure_ch(v: f32, p: vec4<f32>, hdr: bool) -> f32 {
    if (hdr) {
        let lin = v * p.x + p.y;
        if (p.z == 1.0) { return lin; }
        return sign(lin) * pow(abs(lin), 1.0 / p.z);
    }
    let lin = pow(max(t_decode(v, p.w) * p.x + p.y, 0.0), 1.0 / p.z);
    return clamp(t_encode(lin, p.w), 0.0, 1.0);
}

fn levels_float(record: i32, v: f32) -> f32 {
    let base = record * 5;
    let t = (v - lut_at(base)) / max(lut_at(base + 1) - lut_at(base), 0.000001);
    let mapped = sign(t) * pow(abs(t), 1.0 / lut_at(base + 2));
    return lut_at(base + 3) + mapped * (lut_at(base + 4) - lut_at(base + 3));
}

fn tone_channel(row: i32, v: f32, identity: f32, extrapolate: f32) -> f32 {
    if (identity > 0.5) { return v; }
    if (extrapolate > 0.5 && abs(v) <= 3.0e38) {
        if (v < 0.0) {
            let a = textureLoad(lut_tex, vec2<i32>(0, row), 0).r;
            let b = textureLoad(lut_tex, vec2<i32>(16, row), 0).r;
            return a + v * (b - a) * (4095.0 / 16.0);
        }
        if (v > 1.0) {
            let a = textureLoad(lut_tex, vec2<i32>(4079, row), 0).r;
            let b = textureLoad(lut_tex, vec2<i32>(4095, row), 0).r;
            return b + (v - 1.0) * (b - a) * (4095.0 / 16.0);
        }
    }
    return lut(row, v);
}

fn eval_hue_saturation(c: vec3<f32>, p0: vec4<f32>, p1: vec4<f32>, hdr: bool) -> vec3<f32> {
    let hsl = rgb_to_hsl(c);
    var dh = 0.0;
    var ds = 0.0;
    var dl = 0.0;
    if (p1.x > 0.5) {
        dh = lut(0, hsl.x);
        ds = lut(1, hsl.x);
        dl = lut(2, hsl.x);
    }
    let sat_v = clamp(p0.y + ds, -1.0, 1.0);
    let light = clamp(p0.z, -1.0, 1.0);
    if (p0.w > 0.5) {
        var ll = hsl.z * (1.0 + light);
        if (light > 0.0) { ll = hsl.z + (1.0 - hsl.z) * light; }
        return hsl_to_rgb(rem_euclid(p0.x, 360.0) / 360.0, min(abs(sat_v), 1.0), ll);
    }
    var lc = c * (1.0 + light);
    if (light > 0.0) { lc = c + (1.0 - c) * light; }
    let lh = rgb_to_hsl(lc);
    let hh = rem_euclid(lh.x + (p0.x + dh) / 360.0, 1.0);
    var rgb: vec3<f32>;
    if (hdr) {
        var k: f32;
        if (sat_v <= 0.0) {
            k = 1.0 - floor(-sat_v * 256.0 + 1e-4) / 256.0;
        } else {
            let steps = min(u32(floor(sat_v * 254.0 + 1e-4)), 254u);
            k = f32(min(65280u / (255u - steps), 32767u)) / 256.0;
        }
        let d = (max(max(lc.r, lc.g), lc.b) - min(min(lc.r, lc.g), lc.b)) * k;
        let lo = lh.z - d / 2.0;
        let hi = lh.z + d / 2.0;
        rgb = vec3<f32>(hue_ch(lo, hi, hh + 1.0 / 3.0), hue_ch(lo, hi, hh), hue_ch(lo, hi, hh - 1.0 / 3.0));
    } else {
        var ss: f32;
        if (sat_v > 0.0) {
            ss = clamp(lh.y / max(1.0 - sat_v, 1.0 / 512.0), 0.0, 1.0);
        } else {
            ss = clamp(lh.y * (1.0 + sat_v), 0.0, 1.0);
        }
        rgb = hsl_to_rgb(hh, ss, lh.z);
    }
    let rl = clamp(dl, -1.0, 1.0);
    if (rl > 0.0) {
        rgb = rgb + (vec3<f32>(max(rgb.r, max(rgb.g, rgb.b))) - rgb) * rl;
    } else if (rl < 0.0) {
        rgb = rgb + (vec3<f32>(min(rgb.r, min(rgb.g, rgb.b))) - rgb) * -rl;
    }
    return rgb;
}

fn eval_black_white(c: vec3<f32>, p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32>, hdr: bool) -> vec3<f32> {
    var w = array<f32, 6>(p0.x, p0.y, p0.z, p0.w, p1.x, p1.y);
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let mid = c.r + c.g + c.b - mx - mn;
    var primary = 4;
    if (c.r >= c.g && c.r >= c.b) { primary = 0; } else if (c.g >= c.b) { primary = 2; }
    var secondary = 5;
    if (c.b <= c.r && c.b <= c.g) { secondary = 1; } else if (c.r <= c.g) { secondary = 3; }
    let g = clamp(mn + (mid - mn) * w[secondary] / 100.0 + (mx - mid) * w[primary] / 100.0, 0.0, select(1.0, 16.0, hdr));
    if (p1.z > 0.5) {
        if (hdr) { return set_lum(p2.rgb, g, F32_MAX); }
        return clamp(set_lum(p2.rgb, g, 1.0), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return vec3<f32>(g);
}

// Single-return switch for DX12 FXC X3507 safety.
fn eval_adjust(c: vec3<f32>, adj_px: vec2<i32>, hdr: bool) -> vec3<f32> {
    let p0 = u_adj.p0;
    let p1 = u_adj.p1;
    let p2 = u_adj.p2;
    let p3 = u_adj.p3;
    var out = c;
    switch u_adj.kind {
        case 1: {
            out = vec3<f32>(1.0) - c;
        }
        case 2: {
            var white = lum(c) * 255.0 >= p0.x;
            if (p0.y > 0.5) {
                let q = select(32768.0, 255.0, p0.y < 1.5);
                let v = floor(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)) * q + 0.5);
                let s = 30.0 * v.r + 59.0 * v.g + 11.0 * v.b;
                white = select(s >= 100.0 * p0.z, s > 100.0 * p0.x - 50.0, p0.y < 1.5);
            }
            out = vec3<f32>(select(0.0, 1.0, white));
        }
        case 3: {
            if (p0.y > 0.5) {
                out = vec3<f32>(posterize16(c.r, p0.x), posterize16(c.g, p0.x), posterize16(c.b, p0.x));
            } else {
                out = vec3<f32>(posterize(c.r, p0.x), posterize(c.g, p0.x), posterize(c.b, p0.x));
            }
        }
        case 4: {
            let v = (c + p0.x - p0.z) * p0.y + p0.z + p0.w;
            if (hdr) { out = v; } else { out = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)); }
        }
        case 6: {
            out = vec3<f32>(exposure_ch(c.r, p0, hdr), exposure_ch(c.g, p0, hdr), exposure_ch(c.b, p0, hdr));
        }
        case 7: {
            out = vec3<f32>(
                tone_channel(0, c.r, p0.x, p0.w),
                tone_channel(1, c.g, p0.y, p0.w),
                tone_channel(2, c.b, p0.z, p0.w),
            );
        }
        case 8: {
            out = eval_hue_saturation(c, p0, p1, hdr);
        }
        case 9: {
            var l = vec3<f32>(t_decode(c.r, p0.z), t_decode(c.g, p0.z), t_decode(c.b, p0.z));
            if (p0.x != 0.0) { l = vibrance_lin(l, p0.x, p1, p2.xyz); }
            if (p0.y != 0.0) {
                let g = 0.288 * l.r + 0.712 * l.g;
                l = clamp(vec3<f32>(g) + (1.0 + p0.y) * (l - vec3<f32>(g)), vec3<f32>(0.0), vec3<f32>(p0.w));
            }
            l = clamp(l, vec3<f32>(0.0), vec3<f32>(p0.w));
            out = vec3<f32>(t_encode(l.r, p0.z), t_encode(l.g, p0.z), t_encode(l.b, p0.z));
        }
        case 10: {
            let lo = select(0.0, -F32_MAX, hdr);
            let hi = select(1.0, F32_MAX, hdr);
            let r = clamp(dot(p0.xyz, c) + p0.w, lo, hi);
            if (p3.x > 0.5) {
                out = vec3<f32>(r);
            } else {
                out = vec3<f32>(r, clamp(dot(p1.xyz, c) + p1.w, lo, hi), clamp(dot(p2.xyz, c) + p2.w, lo, hi));
            }
        }
        case 11: {
            if (hdr) {
                out = vec3<f32>(dot(p0.xyz, c), dot(p1.xyz, c), dot(p2.xyz, c));
            } else {
                let g = p3.y;
                let lin = vec3<f32>(t_decode(c.r, g), t_decode(c.g, g), t_decode(c.b, g));
                var f = vec3<f32>(t_encode(dot(p0.xyz, lin), g), t_encode(dot(p1.xyz, lin), g), t_encode(dot(p2.xyz, lin), g));
                if (p3.x > 0.5) { f = set_lum(f, lum(c), 1.0); }
                out = clamp(f, vec3<f32>(0.0), vec3<f32>(1.0));
            }
        }
        case 12: {
            out = eval_black_white(c, p0, p1, p2, hdr);
        }
        case 13: {
            var t = lum(c);
            if (p0.x > 0.5) { t = 1.0 - t; }
            var o = vec3<f32>(lut(0, t), lut(1, t), lut(2, t));
            if (p0.y > 0.5) { o = clamp(o + bayer4(adj_px) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0)); }
            out = o;
        }
        case 15: {
            out = selective_color(c, p0.x > 0.5);
        }
        case 16: {
            var o = color_lookup(c, i32(p0.x), p0.y > 0.5);
            if (p0.z > 0.5) { o = clamp(o + bayer4(adj_px) / 255.0, vec3<f32>(0.0), vec3<f32>(1.0)); }
            out = o;
        }
        case 17: {
            out = vec3<f32>(
                levels_float(0, levels_float(1, c.r)),
                levels_float(0, levels_float(2, c.g)),
                levels_float(0, levels_float(3, c.b)),
            );
        }
        default: {
            out = c;
        }
    }
    return out;
}

// ---- Photoshop Blend Modes (26 non-Dissolve modes, mirrors psblend.rs) ---------------------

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

fn fill_is_special(mode: u32) -> bool {
    return mode == 5u || mode == 6u || mode == 10u || mode == 11u || mode == 16u || mode == 17u || mode == 19u || mode == 20u;
}

// ---- Fragment Entry ------------------------------------------------------------------------

@fragment
fn fs_adjust_apply(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lp = vec2<i32>(floor(pos.xy));
    let b = textureLoad(backdrop_tex, lp, 0);
    if (b.a <= 0.0) {
        return b;
    }

    let flags = u_adj.flags;
    let doc_i = lp + vec2<i32>(i32(u_adj.dst_rect.x), i32(u_adj.dst_rect.y));
    let doc_pt = vec2<f32>(f32(doc_i.x) + 0.5, f32(doc_i.y) + 0.5);
    let mask_v = eval_mask(doc_pt, flags);

    let mode = u_adj.blend_mode;
    let f = clamp(u_adj.params.y, 0.0, 1.0);
    let special = f < 1.0 && fill_is_special(mode);
    let eff_op = select(u_adj.params.x * f, u_adj.params.x, special);
    let k = clamp(eff_op * mask_v, 0.0, 1.0);
    if (k <= 0.0) {
        return b;
    }

    let hdr = (flags & AF_HDR) != 0u;
    let adj_rgb = eval_adjust(b.rgb, doc_i, hdr);

    var bl = adj_rgb;
    if (mode != M_NORMAL) {
        var cs = adj_rgb;
        if (special) {
            var neutral = 0.0;
            if (mode == 5u || mode == 6u) { neutral = 1.0; }
            if (mode == 16u || mode == 17u) { neutral = 0.5; }
            cs = vec3<f32>(neutral) + (adj_rgb - vec3<f32>(neutral)) * f;
        }
        bl = blend_rgb(mode, b.rgb, cs, hdr);
        if (special && mode == 19u) {
            bl = clamp((b.rgb - f * (vec3<f32>(1.0) - adj_rgb)) / (1.0 - f), vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }

    var out_rgb = b.rgb * (1.0 - k) + bl * k;
    if (u_adj.quant_steps > 0.0) {
        out_rgb = floor(out_rgb * u_adj.quant_steps + 0.5) / u_adj.quant_steps;
    }
    return vec4<f32>(out_rgb, b.a);
}
