// PhotoCraft GPU Animation Compositor (LayerPuppet, LayerAnimFx, LayerMotion).
//
// Self-contained WGSL passes matching photocraft-compose (CPU oracle):
// - Pass 1: GPU Puppet Warp (vs_puppet, fs_puppet, fs_puppet_mask)
// - Pass 2: GPU Separable 1D Gaussian Blur / Downsample / Upsample (fs_blur_r, fs_blur_alpha)
// - Pass 3: GPU Anim FX Chain (fs_anim_drift, fs_anim_motion, fs_anim_cel, fs_anim_water,
//           fs_anim_emit, fs_anim_rays)
// - Pass 4: GPU Layer/Group Compose & Clipping (fs_compose)
//
// Accumulator targets store straight-alpha RGBA in `acc_format` (Rgba32Float or Rgba16Float).
// All sampling of potentially non-filterable float textures uses `textureLoad` + explicit
// premultiplied bilinear interpolation so every adapter works without FLOAT32_FILTERABLE.

const TAU: f32 = 6.28318530718;
const FRAC_1_SQRT_2: f32 = 0.70710678118;
const EDGE: f32 = 1e-4;
const F32_MAX: f32 = 0x1.fffffep+127f;

// Compose flags (match anim_gpu.rs)
const CF_SOLID: u32 = 1u;
const CF_HAS_SRC: u32 = 2u;
const CF_HAS_AFFINE: u32 = 4u;
const CF_HAS_MASK: u32 = 8u;
const CF_MASK_TEX: u32 = 16u;
const CF_MASK_LINKED: u32 = 32u;
const CF_ATOP: u32 = 64u;
const CF_HDR: u32 = 128u;
const CF_PASSTHROUGH_MIX: u32 = 256u;
const CF_BLIT_MASKED: u32 = 512u;

const M_NORMAL: u32 = 1u;

// Style uniform bitflags (match anim_gpu.rs)
const SF_HDR: u32 = 1u;
const SF_SEED_FROM_R: u32 = 1u;
const SF_CENTER_INVERT: u32 = 2u;
const SF_PREMERGE: u32 = 4u;
const SF_BLEND_INTERIOR: u32 = 8u;
const SF_MUL_SHAPE_ALPHA: u32 = 16u;

struct PuppetUniform {
    target_rect: vec4<f32>,   // origin.x, origin.y, size.x, size.y
    src_info: vec4<f32>,      // src_size.x, src_size.y, has_src, is_mask
    default_color: vec4<f32>, // straight RGBA or (default_r, 0, 0, 1)
};

struct BlurUniform {
    dir_rad: vec4<i32>,       // dir_x, dir_y, radius_or_factor, src_w
    dims: vec4<i32>,          // src_h, dst_w, dst_h, mode (0=gauss, 1=box_down, 2=bilinear_up)
    weights: array<vec4<f32>, 17>,
};

struct DriftUniform {
    work_size_offset: vec4<f32>, // work_w, work_h, offset_x, offset_y
    wrap_flags: vec4<u32>,       // wrap_x, wrap_y, 0, 0
};

struct MotionUniform {
    work_origin_size: vec4<f32>, // work_x0, work_y0, work_w, work_h
    anchor_rect: vec4<f32>,      // x0, y0, x1, y1
    wave_a: vec4<f32>,           // amp_env, inv_wavelength, dir_x, dir_y
    wave_b: vec4<f32>,           // perp_x, perp_y, sway_bias, theta
    wave_c: vec4<f32>,           // anchor_softness, anchor_mode, wave_enabled, 0
    turb_a: vec4<f32>,           // strength_env, inv_scale, swirl, loop_x
    turb_b: vec4<f32>,           // loop_y, octaves, turb_enabled, 0
    boil_a: vec4<f32>,           // amp_env, inv_scale, boil_enabled, 0
    seeds: vec4<u32>,            // turb_seed, boil_step_seed, mask_mode, mask_invert
    mask_origin_size: vec4<f32>, // mask_x0, mask_y0, mask_w, mask_h
    mask_info: vec4<f32>,        // mask_default_or_uniform, 0, 0, 0
};

struct CelUniform {
    dirs: vec4<f32>,         // l_dir.x, l_dir.y, s_dir.x, s_dir.y
    shadow_p: vec4<f32>,     // shadow_width_px, shadow_softness, shadow_opacity_env, preserve_lineart
    shadow_color: vec4<f32>, // r, g, b, 0
    rim_p: vec4<f32>,        // rim_width_px, rim_softness, rim_intensity_env, 0
    rim_color: vec4<f32>,    // r, g, b, 0
    dims_flags: vec4<u32>,   // work_w, work_h, flags, 0
};

struct WaterUniform {
    work_origin_size: vec4<f32>, // work_x0, work_y0, work_w, work_h
    geom: vec4<f32>,             // canvas_x0, cw, horizon_px, below_span
    wave: vec4<f32>,             // amp_env, freq, persp, theta
    style: vec4<f32>,            // shimmer_env, tint_opacity, refl_opacity_env, fade_depth
    tint_rgb: vec4<f32>,         // r, g, b, 0
};

struct RaysUniform {
    work_origin_size: vec4<f32>, // work_x0, work_y0, work_w, work_h
    source_len: vec4<f32>,       // sx, sy, max_len, intensity_env
    params: vec4<f32>,           // threshold, decay, shimmer_amount, theta
    color_rgb: vec4<f32>,        // r, g, b, inv_span
    counts: vec4<u32>,           // samples, blend_additive, has_occluder, occluder_invert
    occluder: vec4<f32>,         // strength, 0, 0, 0
};

struct MaskCombineUniform {
    work_origin_size: vec4<f32>, // work_x0, work_y0, work_w, work_h
    mask_origin_size: vec4<f32>, // mask_x0, mask_y0, mask_w, mask_h
    params: vec4<f32>,           // default_val, has_mask_tex, invert_matte, 0
};

struct ComposeUniform {
    dst_origin_size: vec4<f32>,  // dst_x0, dst_y0, dst_w, dst_h
    src_origin_size: vec4<f32>,  // src_x0, src_y0, src_w, src_h
    mask_origin_size: vec4<f32>, // mask_x0, mask_y0, mask_w, mask_h
    inv_row0: vec4<f32>,         // a, c, e, 0
    inv_row1: vec4<f32>,         // b, d, f, 0
    solid_color: vec4<f32>,      // solid RGBA or default pixel
    params: vec4<f32>,           // opacity, fill_opacity, mask_density, mask_default
    mode_flags: vec4<u32>,       // mode_index, flags, 0, 0
};

struct StyleUniform {
    rect_info: vec4<f32>,   // fx_x0, fx_y0, fx_w, fx_h
    dst_offset: vec4<f32>,  // dst_x0, dst_y0, shift_x, shift_y
    color_a: vec4<f32>,     // r, g, b, opacity
    params_a: vec4<f32>,    // fill_opacity, range_inv, noise_amount, see_through
    params_b: vec4<f32>,    // width_px, step_px, extra_0, extra_1
    flags: vec4<u32>,       // mode_index, style_op, bitflags, jfa_invert
};

@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var tex_c: texture_2d<f32>;
@group(0) @binding(3) var<uniform> u_puppet: PuppetUniform;
@group(0) @binding(4) var<uniform> u_blur: BlurUniform;
@group(0) @binding(5) var<uniform> u_drift: DriftUniform;
@group(0) @binding(6) var<uniform> u_motion: MotionUniform;
@group(0) @binding(7) var<uniform> u_cel: CelUniform;
@group(0) @binding(8) var<uniform> u_water: WaterUniform;
@group(0) @binding(9) var<uniform> u_rays: RaysUniform;
@group(0) @binding(10) var<uniform> u_compose: ComposeUniform;
@group(0) @binding(11) var<uniform> u_mask_combine: MaskCombineUniform;
@group(0) @binding(12) var<uniform> u_style: StyleUniform;

// ---- Common Helpers ------------------------------------------------------------------------

@vertex
fn vs_fullscreen(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
}

fn inside_i32(p: vec2<i32>, sz: vec2<i32>) -> bool {
    return p.x >= 0 && p.y >= 0 && p.x < sz.x && p.y < sz.y;
}

fn rem_euclid_i32(x: i32, m: i32) -> i32 {
    let r = x % m;
    return select(r, r + m, r < 0);
}

fn to_premul(c: vec4<f32>) -> vec4<f32> {
    let a = clamp(c.a, 0.0, 1.0);
    return vec4<f32>(c.rgb * a, a);
}

fn unpremul(p: vec4<f32>) -> vec4<f32> {
    let a = clamp(p.a, 0.0, 1.0);
    if (a <= 1e-6) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(p.rgb / a, a);
}

fn load_premul_oob(t: texture_2d<f32>, sz: vec2<i32>, p: vec2<i32>, def_premul: vec4<f32>) -> vec4<f32> {
    if (inside_i32(p, sz)) {
        return to_premul(textureLoad(t, p, 0));
    }
    return def_premul;
}

// Premultiplied bilinear sample at texel-space coordinate `coord` (0.0 = center of texel 0).
fn sample_premul_bilinear(t: texture_2d<f32>, sz: vec2<i32>, coord: vec2<f32>, def_straight: vec4<f32>) -> vec4<f32> {
    if (sz.x <= 0 || sz.y <= 0) {
        return def_straight;
    }
    let f = floor(coord);
    let ix = i32(f.x);
    let iy = i32(f.y);
    let fx = coord.x - f.x;
    let fy = coord.y - f.y;
    let def_pm = to_premul(def_straight);
    let p00 = load_premul_oob(t, sz, vec2<i32>(ix, iy), def_pm);
    let p10 = load_premul_oob(t, sz, vec2<i32>(ix + 1, iy), def_pm);
    let p01 = load_premul_oob(t, sz, vec2<i32>(ix, iy + 1), def_pm);
    let p11 = load_premul_oob(t, sz, vec2<i32>(ix + 1, iy + 1), def_pm);
    let top = mix(p00, p10, fx);
    let bot = mix(p01, p11, fx);
    return unpremul(mix(top, bot, fy));
}

fn sample_r_bilinear_oob(t: texture_2d<f32>, sz: vec2<i32>, coord: vec2<f32>, def_val: f32) -> f32 {
    if (sz.x <= 0 || sz.y <= 0) {
        return def_val;
    }
    let f = floor(coord);
    let ix = i32(f.x);
    let iy = i32(f.y);
    let fx = coord.x - f.x;
    let fy = coord.y - f.y;
    let v00 = select(def_val, textureLoad(t, vec2<i32>(ix, iy), 0).r, inside_i32(vec2<i32>(ix, iy), sz));
    let v10 = select(def_val, textureLoad(t, vec2<i32>(ix + 1, iy), 0).r, inside_i32(vec2<i32>(ix + 1, iy), sz));
    let v01 = select(def_val, textureLoad(t, vec2<i32>(ix, iy + 1), 0).r, inside_i32(vec2<i32>(ix, iy + 1), sz));
    let v11 = select(def_val, textureLoad(t, vec2<i32>(ix + 1, iy + 1), 0).r, inside_i32(vec2<i32>(ix + 1, iy + 1), sz));
    let top = mix(v00, v10, fx);
    let bot = mix(v01, v11, fx);
    return mix(top, bot, fy);
}

fn sample_r_bilinear_clamped(t: texture_2d<f32>, sz: vec2<i32>, coord: vec2<f32>) -> f32 {
    if (sz.x <= 0 || sz.y <= 0) {
        return 0.0;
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
    let v00 = textureLoad(t, vec2<i32>(ix, iy), 0).r;
    let v10 = textureLoad(t, vec2<i32>(ix1, iy), 0).r;
    let v01 = textureLoad(t, vec2<i32>(ix, iy1), 0).r;
    let v11 = textureLoad(t, vec2<i32>(ix1, iy1), 0).r;
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

fn smoothstep_unit(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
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
    let rgb = clamp((clamp(over.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * sa + clamp(base.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * da * inv_sa) / out_a, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, out_a);
}

// ---- Pass 1: GPU Puppet Warp ---------------------------------------------------------------

struct PuppetVertIn {
    @location(0) dst_xy: vec2<f32>,
    @location(1) rest_uv: vec2<f32>,
};

struct PuppetVOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) rest_uv: vec2<f32>,
};

@vertex
fn vs_puppet(in: PuppetVertIn) -> PuppetVOut {
    let nx = ((in.dst_xy.x - u_puppet.target_rect.x) / max(u_puppet.target_rect.z, 1.0)) * 2.0 - 1.0;
    let ny = 1.0 - ((in.dst_xy.y - u_puppet.target_rect.y) / max(u_puppet.target_rect.w, 1.0)) * 2.0;
    return PuppetVOut(vec4<f32>(nx, ny, 0.0, 1.0), in.rest_uv);
}

@fragment
fn fs_puppet(in: PuppetVOut) -> @location(0) vec4<f32> {
    var c = u_puppet.default_color;
    if (u_puppet.src_info.z > 0.5 && in.rest_uv.x >= 0.0 && in.rest_uv.y >= 0.0 && in.rest_uv.x <= 1.0 && in.rest_uv.y <= 1.0) {
        let sz = vec2<i32>(i32(u_puppet.src_info.x), i32(u_puppet.src_info.y));
        let coord = in.rest_uv * u_puppet.src_info.xy - vec2<f32>(0.5);
        c = sample_premul_bilinear(tex_a, sz, coord, u_puppet.default_color);
    }
    if (c.a <= 1e-6) {
        discard;
    }
    return c;
}

@fragment
fn fs_puppet_mask(in: PuppetVOut) -> @location(0) vec4<f32> {
    var v = u_puppet.default_color.r;
    if (u_puppet.src_info.z > 0.5 && in.rest_uv.x >= 0.0 && in.rest_uv.y >= 0.0 && in.rest_uv.x <= 1.0 && in.rest_uv.y <= 1.0) {
        let sz = vec2<i32>(i32(u_puppet.src_info.x), i32(u_puppet.src_info.y));
        let coord = in.rest_uv * u_puppet.src_info.xy - vec2<f32>(0.5);
        v = sample_r_bilinear_oob(tex_a, sz, coord, u_puppet.default_color.r);
    }
    return vec4<f32>(clamp(v, 0.0, 1.0), 0.0, 0.0, 1.0);
}

// ---- Pass 2: GPU Separable 1D Gaussian Blur ------------------------------------------------

fn blur_weight(idx: i32) -> f32 {
    let vi = idx / 4;
    let ci = idx % 4;
    let v = u_blur.weights[vi];
    var r = v.x;
    switch ci {
        case 0: { r = v.x; }
        case 1: { r = v.y; }
        case 2: { r = v.z; }
        default: { r = v.w; }
    }
    return r;
}

fn read_blur_channel(p: vec2<i32>, use_alpha: bool) -> f32 {
    let clamped = clamp(p, vec2<i32>(0), vec2<i32>(u_blur.dir_rad.w - 1, u_blur.dims.x - 1));
    let px = textureLoad(tex_a, clamped, 0);
    return clamp(select(px.r, px.a, use_alpha), 0.0, 1.0);
}

fn run_blur_pass(pos: vec4<f32>, use_alpha: bool) -> f32 {
    let dst_p = vec2<i32>(floor(pos.xy));
    let src_sz = vec2<i32>(u_blur.dir_rad.w, u_blur.dims.x);
    let mode = u_blur.dims.w;
    if (mode == 1) {
        // Box downsample by `factor = u_blur.dir_rad.z`.
        let factor = max(u_blur.dir_rad.z, 1);
        let sx0 = dst_p.x * factor;
        let sy0 = dst_p.y * factor;
        let sx1 = min(sx0 + factor, src_sz.x);
        let sy1 = min(sy0 + factor, src_sz.y);
        var sum = 0.0;
        var count = 0.0;
        for (var sy = sy0; sy < sy1; sy = sy + 1) {
            for (var sx = sx0; sx < sx1; sx = sx + 1) {
                sum = sum + read_blur_channel(vec2<i32>(sx, sy), use_alpha);
                count = count + 1.0;
            }
        }
        return select(0.0, sum / count, count > 0.0);
    }
    if (mode == 2) {
        // Bilinear upsample from src_sz to dst_sz.
        let dst_w = max(f32(u_blur.dims.y), 1.0);
        let dst_h = max(f32(u_blur.dims.z), 1.0);
        let sx = (f32(dst_p.x) + 0.5) * (f32(src_sz.x) / dst_w) - 0.5;
        let sy = (f32(dst_p.y) + 0.5) * (f32(src_sz.y) / dst_h) - 0.5;
        return clamp(sample_r_bilinear_clamped(tex_a, src_sz, vec2<f32>(sx, sy)), 0.0, 1.0);
    }
    // Mode 0: Separable 1D Gaussian blur.
    let dir = u_blur.dir_rad.xy;
    let rad = clamp(u_blur.dir_rad.z, 0, 64);
    var acc = read_blur_channel(dst_p, use_alpha) * blur_weight(0);
    for (var d = 1; d <= rad; d = d + 1) {
        let w = blur_weight(d);
        let off = dir * d;
        acc = acc + (read_blur_channel(dst_p - off, use_alpha) + read_blur_channel(dst_p + off, use_alpha)) * w;
    }
    return clamp(acc, 0.0, 1.0);
}

@fragment
fn fs_blur_r(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(run_blur_pass(pos, false), 0.0, 0.0, 1.0);
}

@fragment
fn fs_blur_alpha(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(run_blur_pass(pos, true), 0.0, 0.0, 1.0);
}

// ---- Pass 3a: Anim FX Drift / Scroll -------------------------------------------------------

fn read_wrapped_premul(coord: vec2<i32>, sz: vec2<i32>, wrap_x: bool, wrap_y: bool) -> vec4<f32> {
    var x = coord.x;
    var y = coord.y;
    if (wrap_x) {
        x = rem_euclid_i32(x, sz.x);
    } else if (x < 0 || x >= sz.x) {
        return vec4<f32>(0.0);
    }
    if (wrap_y) {
        y = rem_euclid_i32(y, sz.y);
    } else if (y < 0 || y >= sz.y) {
        return vec4<f32>(0.0);
    }
    return to_premul(textureLoad(tex_a, vec2<i32>(x, y), 0));
}

@fragment
fn fs_anim_drift(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = floor(pos.xy);
    let sz = vec2<i32>(i32(u_drift.work_size_offset.x), i32(u_drift.work_size_offset.y));
    let sx = p.x - u_drift.work_size_offset.z;
    let sy = p.y - u_drift.work_size_offset.w;
    let x0_f = floor(sx);
    let y0_f = floor(sy);
    let fx = sx - x0_f;
    let fy = sy - y0_f;
    let ix0 = i32(x0_f);
    let iy0 = i32(y0_f);
    let wx = u_drift.wrap_flags.x != 0u;
    let wy = u_drift.wrap_flags.y != 0u;
    let p00 = read_wrapped_premul(vec2<i32>(ix0, iy0), sz, wx, wy);
    let p10 = read_wrapped_premul(vec2<i32>(ix0 + 1, iy0), sz, wx, wy);
    let p01 = read_wrapped_premul(vec2<i32>(ix0, iy0 + 1), sz, wx, wy);
    let p11 = read_wrapped_premul(vec2<i32>(ix0 + 1, iy0 + 1), sz, wx, wy);
    let top = mix(p00, p10, fx);
    let bot = mix(p01, p11, fx);
    return unpremul(mix(top, bot, fy));
}

// ---- Pass 3b: Anim FX Motion (Wave + Turbulence + Line Boil) -------------------------------

fn hash_grid_2d(ix: i32, iy: i32, seed: u32) -> u32 {
    var h = (bitcast<u32>(ix) * 0x9e3779b1u) ^ (bitcast<u32>(iy) * 0x85ebca77u) ^ (seed * 0xc2b2ae3du);
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    h = h * 0x297a2d39u;
    return h ^ (h >> 15u);
}

fn grad_dot_2d(h: u32, dx: f32, dy: f32) -> f32 {
    var r = 0.0;
    switch (h & 7u) {
        case 0u: { r = dx; }
        case 1u: { r = -dx; }
        case 2u: { r = dy; }
        case 3u: { r = -dy; }
        case 4u: { r = (dx + dy) * FRAC_1_SQRT_2; }
        case 5u: { r = (-dx + dy) * FRAC_1_SQRT_2; }
        case 6u: { r = (dx - dy) * FRAC_1_SQRT_2; }
        default: { r = (-dx - dy) * FRAC_1_SQRT_2; }
    }
    return r;
}

fn fade_quintic(t: f32) -> f32 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn grad_noise_2d(x: f32, y: f32, seed: u32) -> f32 {
    let ix = i32(floor(x));
    let iy = i32(floor(y));
    let fx = x - f32(ix);
    let fy = y - f32(iy);
    let u = fade_quintic(fx);
    let v = fade_quintic(fy);
    let g00 = grad_dot_2d(hash_grid_2d(ix, iy, seed), fx, fy);
    let g10 = grad_dot_2d(hash_grid_2d(ix + 1, iy, seed), fx - 1.0, fy);
    let g01 = grad_dot_2d(hash_grid_2d(ix, iy + 1, seed), fx, fy - 1.0);
    let g11 = grad_dot_2d(hash_grid_2d(ix + 1, iy + 1, seed), fx - 1.0, fy - 1.0);
    let nx0 = g00 + (g10 - g00) * u;
    let nx1 = g01 + (g11 - g01) * u;
    return nx0 + (nx1 - nx0) * v;
}

fn fbm_2d(x: f32, y: f32, octaves: u32, seed: u32) -> f32 {
    var sum = 0.0;
    var amp = 1.0;
    var freq = 1.0;
    var norm = 0.0;
    let oct = min(octaves, 8u);
    for (var o = 0u; o < oct; o = o + 1u) {
        sum = sum + grad_noise_2d(x * freq, y * freq, seed + o * 0x9e3779b9u) * amp;
        norm = norm + amp;
        amp = amp * 0.5;
        freq = freq * 2.0;
    }
    return select(0.0, sum / norm, norm > 0.0);
}

fn anchor_weight(mode: u32, softness: f32, x: f32, y: f32, r: vec4<f32>) -> f32 {
    if (mode == 0u) {
        return 1.0;
    }
    let w = max((r.z - r.x) - 1.0, 1.0);
    let h = max((r.w - r.y) - 1.0, 1.0);
    var t = 1.0;
    switch mode {
        case 1u: { t = ((r.w - 1.0) - y) / h; } // Bottom
        case 2u: { t = (y - r.y) / h; }         // Top
        case 3u: { t = (x - r.x) / w; }         // Left
        case 4u: { t = ((r.z - 1.0) - x) / w; } // Right
        case 5u: {                              // Center
            let cx = r.x + 0.5 * w;
            let cy = r.y + 0.5 * h;
            let rx = max(0.5 * w, 1.0);
            let ry = max(0.5 * h, 1.0);
            t = length(vec2<f32>((x - cx) / rx, (y - cy) / ry));
        }
        default: { t = 1.0; }
    }
    t = clamp(t, 0.0, 1.0);
    if (t <= 0.0) {
        return 0.0;
    }
    let span = max(clamp(softness, 0.0, 1.0), 0.05);
    let u = clamp(t / span, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}

fn eval_motion_mask(doc_p: vec2<i32>) -> f32 {
    let mode = u_motion.seeds.z;
    if (mode == 0u) {
        return 1.0;
    }
    if (mode == 1u) {
        return u_motion.mask_info.x;
    }
    let m_org = vec2<i32>(i32(u_motion.mask_origin_size.x), i32(u_motion.mask_origin_size.y));
    let m_sz = vec2<i32>(i32(u_motion.mask_origin_size.z), i32(u_motion.mask_origin_size.w));
    let mp = doc_p - m_org;
    var v = u_motion.mask_info.x;
    if (inside_i32(mp, m_sz)) {
        v = textureLoad(tex_c, mp, 0).r;
    }
    v = clamp(v, 0.0, 1.0);
    if (u_motion.seeds.w != 0u) {
        v = clamp(1.0 - v, 0.0, 1.0);
    }
    return v;
}

@fragment
fn fs_anim_mask_combine(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let doc_x = u_mask_combine.work_origin_size.x + f32(gp.x);
    let doc_y = u_mask_combine.work_origin_size.y + f32(gp.y);
    var painted = clamp(u_mask_combine.params.x, 0.0, 1.0);
    if (u_mask_combine.params.y >= 0.5) {
        let mp = vec2<i32>(
            i32(floor(doc_x - u_mask_combine.mask_origin_size.x)),
            i32(floor(doc_y - u_mask_combine.mask_origin_size.y)),
        );
        let m_sz = vec2<i32>(i32(u_mask_combine.mask_origin_size.z), i32(u_mask_combine.mask_origin_size.w));
        if (inside_i32(mp, m_sz)) {
            painted = clamp(textureLoad(tex_a, mp, 0).r, 0.0, 1.0);
        }
    }
    let occ_a = clamp(textureLoad(tex_b, gp, 0).a, 0.0, 1.0);
    let matte_w = select(occ_a, 1.0 - occ_a, u_mask_combine.params.z >= 0.5);
    let out_w = clamp(painted * matte_w, 0.0, 1.0);
    return vec4<f32>(out_w, 0.0, 0.0, 1.0);
}

@fragment
fn fs_anim_motion(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let work_sz = vec2<i32>(i32(u_motion.work_origin_size.z), i32(u_motion.work_origin_size.w));
    let doc_i = gp + vec2<i32>(i32(u_motion.work_origin_size.x), i32(u_motion.work_origin_size.y));
    let mw = eval_motion_mask(doc_i);
    if (mw <= 1e-6) {
        return textureLoad(tex_a, gp, 0);
    }
    let doc_x = f32(doc_i.x);
    let doc_y = f32(doc_i.y);

    var dx = 0.0;
    var dy = 0.0;

    // Wave / Wind Sway
    if (u_motion.wave_c.z > 0.5 && u_motion.wave_a.x > 1e-6) {
        let aw = anchor_weight(u32(u_motion.wave_c.y), u_motion.wave_c.x, doc_x, doc_y, u_motion.anchor_rect);
        if (aw > 0.0) {
            let s = (doc_x * u_motion.wave_a.z + doc_y * u_motion.wave_a.w) * u_motion.wave_a.y;
            let osc = sin(TAU * s - u_motion.wave_b.w) + u_motion.wave_b.z;
            let mag = osc * u_motion.wave_a.x * aw;
            dx = dx + u_motion.wave_b.x * mag;
            dy = dy + u_motion.wave_b.y * mag;
        }
    }

    // Swirl Turbulence
    if (u_motion.turb_b.z > 0.5 && u_motion.turb_a.x > 1e-6) {
        let u = doc_x * u_motion.turb_a.y + u_motion.turb_a.w;
        let v = doc_y * u_motion.turb_a.y + u_motion.turb_b.x;
        let oct = u32(u_motion.turb_b.y);
        let seed = u_motion.seeds.x;
        let nx = fbm_2d(u, v, oct, seed);
        let ny = fbm_2d(u + 17.3, v + 31.7, oct, seed + 1013u);
        let swirl = u_motion.turb_a.z;
        let curl_mix = abs(swirl);
        var tx = nx;
        var ty = ny;
        if (curl_mix > 1e-4) {
            let eps = 0.05;
            let inv = 0.25 / eps;
            let c_seed = seed + 2027u;
            let cu = u + 5.1;
            let cv = v - 9.4;
            let dndx = (fbm_2d(cu + eps, cv, oct, c_seed) - fbm_2d(cu - eps, cv, oct, c_seed)) * inv;
            let dndy = (fbm_2d(cu, cv + eps, oct, c_seed) - fbm_2d(cu, cv - eps, oct, c_seed)) * inv;
            let dir_mix = 1.0 - curl_mix;
            tx = nx * dir_mix + dndy * swirl;
            ty = ny * dir_mix - dndx * swirl;
        }
        dx = dx + tx * u_motion.turb_a.x;
        dy = dy + ty * u_motion.turb_a.x;
    }

    // Stepped Line Boil
    if (u_motion.boil_a.z > 0.5 && u_motion.boil_a.x > 1e-6) {
        let bu = doc_x * u_motion.boil_a.y;
        let bv = doc_y * u_motion.boil_a.y;
        let bseed = u_motion.seeds.y;
        dx = dx + fbm_2d(bu, bv, 2u, bseed) * u_motion.boil_a.x;
        dy = dy + fbm_2d(bu + 19.7, bv + 41.3, 2u, bseed + 1597u) * u_motion.boil_a.x;
    }

    dx = dx * mw;
    dy = dy * mw;
    if (abs(dx) <= 1e-7 && abs(dy) <= 1e-7) {
        return textureLoad(tex_a, gp, 0);
    }
    return sample_premul_bilinear(tex_a, work_sz, vec2<f32>(f32(gp.x) - dx, f32(gp.y) - dy), vec4<f32>(0.0));
}

// ---- Pass 3c: Anim FX Cel Shading & Anime Rim Light ----------------------------------------

@fragment
fn fs_anim_cel(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let base = textureLoad(tex_a, gp, 0);
    let a = clamp(base.a, 0.0, 1.0);
    if (a <= 1e-6) {
        return base;
    }
    let base_rgb = clamp(base.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    var rgb = base_rgb;
    let luma = 0.2126 * base_rgb.r + 0.7152 * base_rgb.g + 0.0722 * base_rgb.b;
    let ink_keep = smoothstep_unit((luma - 0.06) / 0.16);
    let ink_mod = 1.0 - u_cel.shadow_p.w * (1.0 - ink_keep);
    let sz = vec2<i32>(i32(u_cel.dims_flags.x), i32(u_cel.dims_flags.y));
    let flags = u_cel.dims_flags.z;

    if ((flags & 1u) != 0u) {
        let sc = vec2<f32>(f32(gp.x), f32(gp.y)) + u_cel.dirs.zw * u_cel.shadow_p.x;
        let sh_alpha = sample_r_bilinear_clamped(tex_b, sz, sc);
        let sh_occ = clamp(1.0 - sh_alpha, 0.0, 1.0);
        let sh_edge = clamp(0.04 + u_cel.shadow_p.y * 0.44, 0.04, 0.48);
        let sh_mask = smoothstep_unit((sh_occ - (0.5 - sh_edge)) / (2.0 * sh_edge)) * u_cel.shadow_p.z * ink_mod;
        let shadow_rgb = select(u_cel.shadow_color.rgb, base_rgb * u_cel.shadow_color.rgb, (flags & 2u) != 0u);
        rgb = rgb + (shadow_rgb - rgb) * sh_mask;
    }

    if ((flags & 4u) != 0u) {
        let rc = vec2<f32>(f32(gp.x), f32(gp.y)) + u_cel.dirs.xy * u_cel.rim_p.x;
        let rim_alpha = sample_r_bilinear_clamped(tex_c, sz, rc);
        let rim_occ = clamp(1.0 - rim_alpha, 0.0, 1.0);
        let rim_edge = clamp(0.04 + u_cel.rim_p.y * 0.44, 0.04, 0.48);
        let rim_mask = smoothstep_unit((rim_occ - (0.5 - rim_edge)) / (2.0 * rim_edge)) * u_cel.rim_p.z * ink_mod;
        if ((flags & 8u) != 0u) {
            rgb = clamp(rgb + u_cel.rim_color.rgb * rim_mask, vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            rgb = rgb + (u_cel.rim_color.rgb - rgb) * clamp(rim_mask, 0.0, 1.0);
        }
    }

    return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), a);
}

// ---- Pass 3d: Anim FX Water Reflection -----------------------------------------------------

@fragment
fn fs_anim_water(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let base = textureLoad(tex_a, gp, 0);
    let doc_x = u_water.work_origin_size.x + f32(gp.x);
    let doc_y = u_water.work_origin_size.y + f32(gp.y);
    let horizon_px = u_water.geom.z;
    if (doc_y < horizon_px) {
        return base;
    }
    let depth = clamp((doc_y - horizon_px) / max(u_water.geom.w, 1.0), 0.0, 1.0);
    let persp = u_water.wave.z;
    let freq = u_water.wave.y;
    let theta = u_water.wave.w;
    let persp_k = 1.0 + persp * depth;
    let wave_p1 = TAU * (depth * freq * (1.0 + 0.5 * persp * (1.0 - depth))) - theta;
    let wave_p2 = TAU * (depth * freq * 1.9 + 0.13) - 2.0 * theta;
    let depth_amp = u_water.wave.x * (0.2 + 0.8 * depth);
    let fade = clamp(1.0 - depth * u_water.style.w, 0.0, 1.0);
    let persp_scale_x = depth_amp * (0.6 + 0.4 * min(persp_k, 3.0));

    let nx = (doc_x - u_water.geom.x) / max(u_water.geom.y, 1.0);
    let rip_x = (sin(wave_p1) * 0.72 + sin(wave_p2 + TAU * nx * 3.0) * 0.28) * persp_scale_x;
    let rip_y = (cos(wave_p1 + 1.1) * 0.65 + cos(wave_p2 - TAU * nx * 2.0) * 0.35) * depth_amp * 0.35;

    let mirror_x = doc_x + rip_x;
    let mirror_y = min(2.0 * horizon_px - doc_y + rip_y, horizon_px - 0.5);
    let work_sz = vec2<i32>(i32(u_water.work_origin_size.z), i32(u_water.work_origin_size.w));
    let refl = sample_premul_bilinear(
        tex_a,
        work_sz,
        vec2<f32>(mirror_x - u_water.work_origin_size.x, mirror_y - u_water.work_origin_size.y),
        vec4<f32>(0.0),
    );
    if (refl.a <= 1e-6) {
        return base;
    }
    let ra = clamp(refl.a * u_water.style.z * fade, 0.0, 1.0);
    if (ra <= 1e-6) {
        return base;
    }
    let tint_op = u_water.style.y;
    let inv_tint = 1.0 - tint_op;
    let shim_wave = max(sin(wave_p1 + TAU * nx * 5.0) * cos(wave_p2 - TAU * nx * 3.0), 0.0);
    let spec = shim_wave * shim_wave * u_water.style.x * (1.0 - 0.5 * depth);
    let over_rgb = clamp(refl.rgb * inv_tint + u_water.tint_rgb.rgb * tint_op + vec3<f32>(spec), vec3<f32>(0.0), vec3<f32>(1.0));
    return composite_over_straight(base, vec4<f32>(over_rgb, ra));
}

// ---- Pass 3e: Anim FX Volumetric Light Rays ------------------------------------------------

@fragment
fn fs_anim_emit(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let p = textureLoad(tex_a, gp, 0);
    let threshold = u_rays.params.x;
    if (threshold >= 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let a = clamp(p.a, 0.0, 1.0);
    let rgb = clamp(p.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let luma = (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b) * a;
    var emit = clamp((luma - threshold) * u_rays.color_rgb.w, 0.0, 1.0);
    if (u_rays.counts.z != 0u) {
        let occ_a = clamp(textureLoad(tex_b, gp, 0).a, 0.0, 1.0);
        let block = select(occ_a, 1.0 - occ_a, u_rays.counts.w != 0u);
        emit = emit * clamp(1.0 - block * u_rays.occluder.x, 0.0, 1.0);
    }
    return vec4<f32>(emit, 0.0, 0.0, 1.0);
}

@fragment
fn fs_anim_rays(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let base = textureLoad(tex_a, gp, 0);
    let work_sz = vec2<i32>(i32(u_rays.work_origin_size.z), i32(u_rays.work_origin_size.w));
    let doc_x = u_rays.work_origin_size.x + f32(gp.x);
    let doc_y = u_rays.work_origin_size.y + f32(gp.y);
    let vx = u_rays.source_len.x - doc_x;
    let vy = u_rays.source_len.y - doc_y;
    let dist = length(vec2<f32>(vx, vy));
    let samples = clamp(u_rays.counts.x, 1u, 128u);
    var step = vec2<f32>(0.0);
    if (dist > 1e-4) {
        let march_dist = min(dist, u_rays.source_len.z);
        let frac = march_dist / (dist * f32(samples));
        step = vec2<f32>(vx * frac, vy * frac);
    }
    var acc = 0.0;
    var w_sum = 0.0;
    var weight = 1.0;
    let decay = u_rays.params.y;
    let start = vec2<f32>(f32(gp.x), f32(gp.y));
    for (var i = 0u; i < samples; i = i + 1u) {
        let t = f32(i) + 0.5;
        let e = sample_r_bilinear_oob(tex_b, work_sz, start + step * t, 0.0);
        acc = acc + e * weight;
        w_sum = w_sum + weight;
        weight = weight * decay;
    }
    let ray_raw = select(0.0, acc / w_sum, w_sum > 1e-6);
    if (ray_raw <= 1e-6) {
        return base;
    }
    let angle = atan2(doc_y - u_rays.source_len.y, doc_x - u_rays.source_len.x);
    let theta = u_rays.params.w;
    let shim = 0.5 + 0.5 * (sin(angle * 7.0 + theta) * 0.65 + cos(angle * 13.0 - 2.0 * theta) * 0.35);
    let shim_mod = 1.0 - u_rays.params.z * (1.0 - shim);
    let strength = clamp(ray_raw * u_rays.source_len.w * shim_mod, 0.0, 4.0);
    let ra = clamp(strength, 0.0, 1.0);
    if (ra <= 1e-6) {
        return base;
    }
    if (u_rays.counts.y != 0u) {
        let ba = clamp(base.a, 0.0, 1.0);
        let out_a = clamp(ba + ra * (1.0 - ba), 0.0, 1.0);
        if (out_a <= 1e-6) {
            return vec4<f32>(0.0);
        }
        let rgb = clamp((clamp(base.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * ba + strength * u_rays.color_rgb.rgb) / out_a, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(rgb, out_a);
    }
    return composite_over_straight(base, vec4<f32>(u_rays.color_rgb.rgb, ra));
}

// ---- Pass 4: Photoshop Blend Modes & Layer/Group Compose -----------------------------------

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

// Single-return switch for DX12 FXC X3507 safety (mirrors compose.wgsl).
fn blend_channel(mode: u32, cb: f32, cs: f32, hdr: bool) -> f32 {
    let hi = select(1.0, F32_MAX, hdr);
    var r = cs;
    switch mode {
        case 3u: { r = min(cb, cs); }                               // Darken
        case 4u: { r = cb * cs; }                                   // Multiply
        case 5u: { r = color_burn(cb, cs); }                        // ColorBurn
        case 6u: { r = max(cb + cs - 1.0, 0.0); }                   // LinearBurn
        case 8u: { r = max(cb, cs); }                               // Lighten
        case 9u: { r = cb + cs - cb * cs; }                         // Screen
        case 10u: { r = color_dodge(cb, cs); }                      // ColorDodge
        case 11u: { r = min(cb + cs, hi); }                         // LinearDodge
        case 13u: { r = hard_light(cs, cb); }                       // Overlay
        case 14u: { r = soft_light_ps(cb, cs); }                    // SoftLight
        case 15u: { r = hard_light(cb, cs); }                       // HardLight
        case 16u: { r = vivid_light_ps(cb, cs); }                   // VividLight
        case 17u: { r = clamp(cb + 2.0 * cs - 1.0, 0.0, 1.0); }     // LinearLight
        case 18u: {                                                 // PinLight
            if (cs <= 0.5) { r = min(cb, 2.0 * cs); } else { r = max(cb, 2.0 * cs - 1.0); }
        }
        case 19u: {                                                 // HardMix
            r = select(0.0, 1.0, vivid_light_generic(cb, cs) >= 0.5 - 1e-6);
        }
        case 20u: { r = abs(cb - cs); }                             // Difference
        case 21u: { r = cb + cs - 2.0 * cb * cs; }                  // Exclusion
        case 22u: { r = max(cb - cs, 0.0); }                        // Subtract
        case 23u: {                                                 // Divide
            if (cs <= 0.0) { r = select(1.0, 0.0, cb <= 0.0); } else { r = min(cb / cs, hi); }
        }
        case 28u: {                                                 // Reflect
            if (cs >= 1.0) { r = 1.0; } else { r = min(cb * cb / (1.0 - cs), 1.0); }
        }
        case 29u: {                                                 // Glow
            if (cb >= 1.0) { r = 1.0; } else { r = min(cs * cs / (1.0 - cb), 1.0); }
        }
        case 30u: { r = 1.0 - abs(1.0 - cb - cs); }                 // Negation
        case 31u: {                                                 // XOR
            let b = u32(floor(clamp(cb, 0.0, 1.0) * 255.0 + 0.5));
            let s = u32(floor(clamp(cs, 0.0, 1.0) * 255.0 + 0.5));
            r = f32(b ^ s) / 255.0;
        }
        case 32u: {                                                 // PaintNetColorBurn
            if (cs <= 0.0) { r = 0.0; } else { r = max(1.0 - (1.0 - cb) / cs, 0.0); }
        }
        case 33u: {                                                 // PaintNetColorDodge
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
        case 24u: { out = set_lum(set_sat(cs, sat(cb)), lum(cb), top); } // Hue
        case 25u: { out = set_lum(set_sat(cb, sat(cs)), lum(cb), top); } // Saturation
        case 26u: { out = set_lum(cs, lum(cb), top); }                   // Color
        case 27u: { out = set_lum(cb, lum(cs), top); }                   // Luminosity
        case 7u: { out = select(cb, cs, lum(cs) < lum(cb)); }            // DarkerColor
        case 12u: { out = select(cb, cs, lum(cs) > lum(cb)); }           // LighterColor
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

fn composite_fill(mode: u32, b: vec4<f32>, s: vec4<f32>, opacity: f32, fill: f32, hdr: bool) -> vec4<f32> {
    let f = clamp(fill, 0.0, 1.0);
    let special = f < 1.0 && fill_is_special(mode);
    let ab = b.a;
    var over = s.a * opacity;
    var alone = over * f;
    if (!special) {
        over = alone;
    }
    if (over <= 0.0) {
        return b;
    }
    let ao = ab + (1.0 - ab) * alone;
    if (ao <= 0.0) {
        return vec4<f32>(0.0);
    }
    if (mode == M_NORMAL && !special) {
        let rgb = ((1.0 - over) * ab * b.rgb + over * s.rgb) / ao;
        return vec4<f32>(rgb, ao);
    }
    var neutral = 0.0;
    if (mode == 5u || mode == 6u) { neutral = 1.0; }
    if (mode == 16u || mode == 17u) { neutral = 0.5; }
    var cs = s.rgb;
    if (special) {
        cs = vec3<f32>(neutral) + (s.rgb - vec3<f32>(neutral)) * f;
    }
    var bl = blend_rgb(mode, b.rgb, cs, hdr);
    if (special && mode == 19u) {
        bl = clamp((b.rgb - f * (vec3<f32>(1.0) - s.rgb)) / (1.0 - f), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let wb = ab * (1.0 - over) / ao;
    let wbs = ab * over / ao;
    let ws = (1.0 - ab) * alone / ao;
    return vec4<f32>(wb * b.rgb + wbs * bl + ws * s.rgb, ao);
}

fn eval_pixel_mask(doc_pt: vec2<f32>, src_pt: vec2<f32>, flags: u32) -> f32 {
    if ((flags & CF_HAS_MASK) == 0u) {
        return 1.0;
    }
    var v = u_compose.params.w;
    if ((flags & CF_MASK_TEX) != 0u) {
        let m_sz = vec2<i32>(i32(u_compose.mask_origin_size.z), i32(u_compose.mask_origin_size.w));
        let linked = (flags & CF_MASK_LINKED) != 0u;
        let has_aff = (flags & CF_HAS_AFFINE) != 0u;
        if (linked && has_aff) {
            let coord = src_pt - u_compose.mask_origin_size.xy - vec2<f32>(0.5);
            v = sample_r_bilinear_oob(tex_c, m_sz, coord, u_compose.params.w);
        } else {
            let sample_pt = select(doc_pt, src_pt, linked);
            let mp = vec2<i32>(floor(sample_pt)) - vec2<i32>(i32(u_compose.mask_origin_size.x), i32(u_compose.mask_origin_size.y));
            if (inside_i32(mp, m_sz)) {
                v = textureLoad(tex_c, mp, 0).r;
            }
        }
    }
    return 1.0 - u_compose.params.z * (1.0 - clamp(v, 0.0, 1.0));
}

@fragment
fn fs_compose(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let lp = vec2<i32>(floor(pos.xy));
    let flags = u_compose.mode_flags.y;
    let doc_i = lp + vec2<i32>(i32(u_compose.dst_origin_size.x), i32(u_compose.dst_origin_size.y));
    let doc_pt = vec2<f32>(f32(doc_i.x) + 0.5, f32(doc_i.y) + 0.5);

    var src_pt = doc_pt;
    if ((flags & CF_HAS_AFFINE) != 0u) {
        src_pt = vec2<f32>(
            u_compose.inv_row0.x * doc_pt.x + u_compose.inv_row0.y * doc_pt.y + u_compose.inv_row0.z,
            u_compose.inv_row1.x * doc_pt.x + u_compose.inv_row1.y * doc_pt.y + u_compose.inv_row1.z,
        );
    }

    // PassThrough group mix: mix finished children (tex_b) onto saved backdrop (tex_a) by opacity * mask.
    if ((flags & CF_PASSTHROUGH_MIX) != 0u) {
        let a = textureLoad(tex_a, lp, 0);
        let b = textureLoad(tex_b, lp, 0);
        let k = clamp(u_compose.params.x * eval_pixel_mask(doc_pt, src_pt, flags), 0.0, 1.0);
        let wa = a.a * (1.0 - k);
        let wb = b.a * k;
        let alpha = wa + wb;
        if (alpha <= 0.0) {
            return vec4<f32>(0.0);
        }
        return vec4<f32>((a.rgb * wa + b.rgb * wb) / alpha, alpha);
    }

    // Sample layer source.
    var s = u_compose.solid_color;
    if ((flags & CF_SOLID) == 0u) {
        if ((flags & CF_HAS_SRC) != 0u) {
            let s_sz = vec2<i32>(i32(u_compose.src_origin_size.z), i32(u_compose.src_origin_size.w));
            if ((flags & CF_HAS_AFFINE) != 0u) {
                let coord = src_pt - u_compose.src_origin_size.xy - vec2<f32>(0.5);
                s = sample_premul_bilinear(tex_b, s_sz, coord, u_compose.solid_color);
            } else {
                let sp = doc_i - vec2<i32>(i32(u_compose.src_origin_size.x), i32(u_compose.src_origin_size.y));
                if (inside_i32(sp, s_sz)) {
                    s = textureLoad(tex_b, sp, 0);
                }
            }
        }
    }

    let m = eval_pixel_mask(doc_pt, src_pt, flags);
    s.a = clamp(s.a * m, 0.0, 1.0);

    // Blit-only mode (initializes Anim FX working buffer in rest-pose space with linked mask applied).
    if ((flags & CF_BLIT_MASKED) != 0u) {
        s.a = clamp(s.a * clamp(u_compose.params.y, 0.0, 1.0), 0.0, 1.0);
        return s;
    }

    let b = textureLoad(tex_a, lp, 0);
    let mode = u_compose.mode_flags.x;
    let hdr = (flags & CF_HDR) != 0u;

    // Clipped sibling: blend as if base were opaque, then preserve base's alpha.
    if ((flags & CF_ATOP) != 0u) {
        if (b.a <= 0.0) {
            return b;
        }
        let r = composite_fill(mode, vec4<f32>(b.rgb, 1.0), s, u_compose.params.x, u_compose.params.y, hdr);
        return vec4<f32>(r.rgb, b.a);
    }

    return composite_fill(mode, b, s, u_compose.params.x, u_compose.params.y, hdr);
}

// ---- Pass 5: Native GPU Layer Styles (JFA + DropShadow/OuterGlow/InnerGlow/Stroke/ColorOverlay) ----

fn style_hash_noise(x: i32, y: i32) -> f32 {
    var h = (bitcast<u32>(x) * 0x8da6b343u) ^ (bitcast<u32>(y) * 0xd8163841u) ^ 0x9e3779b9u;
    h = h ^ (h >> 15u);
    h = h * 0x2c1b3c6du;
    h = h ^ (h >> 12u);
    return f32(h & 0xffffu) / 65536.0;
}

fn apply_style_noise(v: f32, amount: f32, doc_p: vec2<i32>) -> f32 {
    if (amount <= 0.0 || v <= 0.0) {
        return v;
    }
    let n = style_hash_noise(doc_p.x, doc_p.y);
    return clamp(v * (1.0 + (n - 0.5) * 2.0 * amount), 0.0, 1.0);
}

fn sample_a_bilinear_oob(t: texture_2d<f32>, sz: vec2<i32>, coord: vec2<f32>, def_val: f32) -> f32 {
    if (sz.x <= 0 || sz.y <= 0) {
        return def_val;
    }
    let f = floor(coord);
    let ix = i32(f.x);
    let iy = i32(f.y);
    let fx = coord.x - f.x;
    let fy = coord.y - f.y;
    let v00 = select(def_val, textureLoad(t, vec2<i32>(ix, iy), 0).a, inside_i32(vec2<i32>(ix, iy), sz));
    let v10 = select(def_val, textureLoad(t, vec2<i32>(ix + 1, iy), 0).a, inside_i32(vec2<i32>(ix + 1, iy), sz));
    let v01 = select(def_val, textureLoad(t, vec2<i32>(ix, iy + 1), 0).a, inside_i32(vec2<i32>(ix, iy + 1), sz));
    let v11 = select(def_val, textureLoad(t, vec2<i32>(ix + 1, iy + 1), 0).a, inside_i32(vec2<i32>(ix + 1, iy + 1), sz));
    let top = mix(v00, v10, fx);
    let bot = mix(v01, v11, fx);
    return clamp(mix(top, bot, fy), 0.0, 1.0);
}

fn jfa_distance(t: texture_2d<f32>, gp: vec2<i32>) -> f32 {
    let c = textureLoad(t, gp, 0);
    if (c.b <= 0.5) {
        return 1000.0;
    }
    let dx = round(c.r * 255.0) - 128.0;
    let dy = round(c.g * 255.0) - 128.0;
    return length(vec2<f32>(dx, dy)) + c.a;
}

fn outside_stroke_cov(gp: vec2<i32>, width_px: f32) -> f32 {
    let lay_a = clamp(textureLoad(tex_b, gp, 0).a, 0.0, 1.0);
    let jfa = textureLoad(tex_c, gp, 0);
    let jdx = round(jfa.r * 255.0) - 128.0;
    let jdy = round(jfa.g * 255.0) - 128.0;
    let is_seed = jfa.b > 0.5 && jdx == 0.0 && jdy == 0.0;
    let d = select(jfa_distance(tex_c, gp), 0.0, is_seed);
    let band = clamp(width_px + 0.5 - d, 0.0, 1.0);
    var k = band;
    if (is_seed) {
        let outside = clamp(jfa.a, 0.0, 1.0);
        if (outside <= 1e-6) {
            k = 0.0;
        } else {
            let rest = 1.0 - lay_a;
            let oshare = select(min(outside / rest, 1.0), 1.0, rest <= 1e-6);
            k = band * oshare;
        }
    }
    return k;
}

@fragment
fn fs_style_jfa_seed(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let px = textureLoad(tex_a, gp, 0);
    let a = clamp(select(px.a, px.r, (u_style.flags.z & SF_SEED_FROM_R) != 0u), 0.0, 1.0);
    let zero_enc = 128.0 / 255.0;
    var out = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (u_style.flags.w == 0u) {
        if (a > 0.5 / 255.0) {
            out = vec4<f32>(zero_enc, zero_enc, 1.0, clamp(1.0 - a, 0.0, 1.0));
        }
    } else if (a <= 0.5 / 255.0) {
        out = vec4<f32>(zero_enc, zero_enc, 1.0, clamp(a, 0.0, 1.0));
    }
    return out;
}

@fragment
fn fs_style_jfa_step(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let sz = vec2<i32>(i32(u_style.rect_info.z), i32(u_style.rect_info.w));
    let step = max(i32(u_style.params_b.y), 1);
    var best_dist = 1e9;
    var best_dx = 0.0;
    var best_dy = 0.0;
    var best_sub = 1.0;
    var found = false;
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let off = vec2<i32>(ox * step, oy * step);
            let np = gp + off;
            if (inside_i32(np, sz)) {
                let c = textureLoad(tex_a, np, 0);
                if (c.b > 0.5) {
                    let cdx = round(c.r * 255.0) - 128.0 + f32(off.x);
                    let cdy = round(c.g * 255.0) - 128.0 + f32(off.y);
                    if (abs(cdx) <= 127.0 && abs(cdy) <= 127.0) {
                        let dist = length(vec2<f32>(cdx, cdy)) + c.a;
                        if (dist < best_dist) {
                            best_dist = dist;
                            best_dx = cdx;
                            best_dy = cdy;
                            best_sub = c.a;
                            found = true;
                        }
                    }
                }
            }
        }
    }
    if (found) {
        return vec4<f32>((best_dx + 128.0) / 255.0, (best_dy + 128.0) / 255.0, 1.0, best_sub);
    }
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_style_extract_alpha(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let sz = vec2<i32>(i32(u_style.rect_info.z), i32(u_style.rect_info.w));
    var v = 0.0;
    switch u_style.flags.y {
        case 0u: {
            // Shifted alpha from RGBA source (DropShadow / unshifted extract), OOB = 0.0.
            let coord = vec2<f32>(f32(gp.x) - u_style.dst_offset.z, f32(gp.y) - u_style.dst_offset.w);
            v = sample_a_bilinear_oob(tex_a, sz, coord, 0.0);
        }
        case 1u: {
            // Inverted alpha (InnerGlow), OOB = 1.0.
            let a = select(0.0, clamp(textureLoad(tex_a, gp, 0).a, 0.0, 1.0), inside_i32(gp, sz));
            v = 1.0 - a;
        }
        case 2u: {
            // Smooth JFA dilation (matches effects/blur.rs::dilate).
            let px = textureLoad(tex_a, gp, 0);
            let a = clamp(select(px.a, px.r, (u_style.flags.z & SF_SEED_FROM_R) != 0u), 0.0, 1.0);
            let r = max(u_style.params_b.x, 0.0);
            if (a > 0.5 / 255.0) {
                v = min(a + r, 1.0);
            } else {
                let d = jfa_distance(tex_b, gp);
                v = max(a, clamp(r + 0.5 - d, 0.0, 1.0));
            }
        }
        case 3u: {
            // Stacked outside-stroke share: tex_a = accumulated cover, tex_b = lay, tex_c = outside JFA.
            let cov_prev = clamp(textureLoad(tex_a, gp, 0).r, 0.0, 1.0);
            let k = outside_stroke_cov(gp, u_style.params_b.x);
            v = clamp(k * clamp(u_style.color_a.a, 0.0, 1.0) * (1.0 - cov_prev), 0.0, 1.0);
        }
        case 4u: {
            // Accumulate outside-stroke coverage: tex_a = cover, tex_b = share.
            v = clamp(textureLoad(tex_a, gp, 0).r + textureLoad(tex_b, gp, 0).r, 0.0, 1.0);
        }
        default: {
            v = clamp(textureLoad(tex_a, gp, 0).a, 0.0, 1.0);
        }
    }
    return vec4<f32>(clamp(v, 0.0, 1.0), 0.0, 0.0, 1.0);
}

@fragment
fn fs_style_apply(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let doc_p = gp + vec2<i32>(i32(u_style.rect_info.x), i32(u_style.rect_info.y));
    let mode = u_style.flags.x;
    let op = u_style.flags.y;
    let bf = u_style.flags.z;
    let hdr = (bf & SF_HDR) != 0u;
    var out = textureLoad(tex_a, gp, 0);
    switch op {
        case 0u: {
            // DropShadow / OuterGlow onto work (tex_a = work, tex_b = layer_tex, tex_c = map).
            let shape_a = clamp(textureLoad(tex_b, gp, 0).a, 0.0, 1.0);
            var m = clamp(textureLoad(tex_c, gp, 0).r * u_style.params_a.y, 0.0, 1.0);
            m = apply_style_noise(m, u_style.params_a.z, doc_p);
            m = m * (1.0 - shape_a * clamp(u_style.params_a.w, 0.0, 1.0));
            out = composite_fill(mode, out, vec4<f32>(u_style.color_a.rgb, m), u_style.color_a.a, 1.0, hdr);
        }
        case 1u: {
            // ColorOverlay onto lay (tex_a = lay, tex_b = layer_tex).
            let shape_a = clamp(textureLoad(tex_b, gp, 0).a, 0.0, 1.0);
            if (shape_a > 0.5 / 255.0) {
                out = composite_fill(mode, out, vec4<f32>(u_style.color_a.rgb, 1.0), u_style.color_a.a, 1.0, hdr);
            }
        }
        case 2u: {
            // InnerGlow onto lay (tex_a = lay, tex_b = layer_tex, tex_c = blurred inverted map).
            let shape_a = clamp(textureLoad(tex_b, gp, 0).a, 0.0, 1.0);
            if (shape_a > 0.5 / 255.0) {
                var v = clamp(textureLoad(tex_c, gp, 0).r * u_style.params_a.y, 0.0, 1.0);
                if ((bf & SF_CENTER_INVERT) != 0u) {
                    v = 1.0 - v;
                }
                v = apply_style_noise(v, u_style.params_a.z, doc_p);
                out = composite_fill(mode, out, vec4<f32>(u_style.color_a.rgb, v), u_style.color_a.a, 1.0, hdr);
            }
        }
        case 3u: {
            // Stroke inside onto lay (tex_a = lay, tex_b = layer_tex, tex_c = inside JFA).
            let shape_a = clamp(textureLoad(tex_b, gp, 0).a, 0.0, 1.0);
            let d = jfa_distance(tex_c, gp);
            let cov = select(0.0, clamp(u_style.params_b.x + 0.5 - d, 0.0, 1.0), shape_a > 0.5 / 255.0);
            if (cov > 0.0) {
                if (mode == M_NORMAL) {
                    let sa = clamp(cov * u_style.color_a.a, 0.0, 1.0);
                    if (sa > 0.0) {
                        let kept = out.a * (1.0 - cov);
                        let alpha = kept + sa;
                        if (alpha > 0.0) {
                            out = vec4<f32>((out.rgb * kept + u_style.color_a.rgb * sa) / alpha, min(alpha, 1.0));
                        }
                    }
                } else {
                    out = composite_fill(mode, out, vec4<f32>(u_style.color_a.rgb, cov), u_style.color_a.a, 1.0, hdr);
                }
            }
        }
        case 4u: {
            // Single outside stroke onto work (tex_a = work, tex_b = lay after shape_a, tex_c = outside JFA).
            let k = outside_stroke_cov(gp, u_style.params_b.x);
            if (k > 0.0) {
                out = composite_fill(mode, out, vec4<f32>(u_style.color_a.rgb, k), u_style.color_a.a, 1.0, hdr);
            }
        }
        case 5u: {
            // Layer interior prep / fill+shape scaling / final lay -> work composite.
            let sub_op = u_style.flags.w;
            if (sub_op == 0u) {
                let content = textureLoad(tex_b, gp, 0);
                let shape_a = clamp(content.a, 0.0, 1.0);
                let content_fill = select(clamp(u_style.params_a.x, 0.0, 1.0), 1.0, (bf & SF_BLEND_INTERIOR) != 0u);
                var lay = vec4<f32>(content.rgb, select(0.0, content_fill, shape_a > 0.5 / 255.0));
                if ((bf & SF_PREMERGE) != 0u) {
                    lay = composite_fill(mode, out, lay, 1.0, 1.0, hdr);
                }
                out = lay;
            } else if (sub_op == 1u) {
                var lay = out;
                if ((bf & SF_BLEND_INTERIOR) != 0u) {
                    lay.a = lay.a * max(u_style.params_a.x, 0.0);
                }
                if ((bf & SF_MUL_SHAPE_ALPHA) != 0u) {
                    lay.a = lay.a * clamp(textureLoad(tex_b, gp, 0).a, 0.0, 1.0);
                }
                out = lay;
            } else {
                var lay = textureLoad(tex_b, gp, 0);
                if ((bf & SF_BLEND_INTERIOR) != 0u) {
                    lay.a = lay.a * max(u_style.params_a.x, 0.0);
                }
                if ((bf & SF_MUL_SHAPE_ALPHA) != 0u) {
                    lay.a = lay.a * clamp(textureLoad(tex_c, gp, 0).a, 0.0, 1.0);
                }
                if (lay.a > 0.0) {
                    out = composite_fill(mode, out, lay, 1.0, 1.0, hdr);
                }
            }
        }
        case 6u: {
            // Write-back mix_premul(before, work, eff_opacity) over fx_rect.
            let b = textureLoad(tex_b, gp, 0);
            let k = clamp(u_style.color_a.a, 0.0, 1.0);
            let alpha = out.a + (b.a - out.a) * k;
            if (alpha <= 0.0) {
                out = vec4<f32>(0.0);
            } else {
                out = vec4<f32>((out.rgb * out.a + (b.rgb * b.a - out.rgb * out.a) * k) / alpha, alpha);
            }
        }
        case 7u: {
            // Stacked outside-stroke premultiplied accumulation: tex_a = acc, tex_b = base_work, tex_c = share.
            let share = clamp(textureLoad(tex_c, gp, 0).r, 0.0, 1.0);
            if (share > 0.0) {
                let base = textureLoad(tex_b, gp, 0);
                let blended = composite_fill(mode, base, vec4<f32>(u_style.color_a.rgb, 1.0), 1.0, 1.0, hdr);
                out = out + vec4<f32>(blended.rgb * blended.a, blended.a) * share;
            }
        }
        case 8u: {
            // Finalize stacked outside strokes: tex_a = base_work, tex_b = acc_pm, tex_c = cover.
            let cov = clamp(textureLoad(tex_c, gp, 0).r, 0.0, 1.0);
            if (cov > 0.0) {
                let acc_pm = textureLoad(tex_b, gp, 0);
                let k = 1.0 - cov;
                let alpha = out.a * k + acc_pm.a;
                if (alpha > 0.0) {
                    out = vec4<f32>((out.rgb * out.a * k + acc_pm.rgb) / alpha, min(alpha, 1.0));
                } else {
                    out = vec4<f32>(0.0);
                }
            }
        }
        default: {}
    }
    return out;
}

// ---- Pass 6: Track Matte Mix (Alpha / AlphaInverted / Luma / LumaInverted) ----------------

@fragment
fn fs_track_matte_mix(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let gp = vec2<i32>(floor(pos.xy));
    let a = textureLoad(tex_a, gp, 0);
    let b = textureLoad(tex_b, gp, 0);
    let m = textureLoad(tex_c, gp, 0);
    let ma = clamp(m.a, 0.0, 1.0);
    let luma_a = clamp(0.2126 * m.r + 0.7152 * m.g + 0.0722 * m.b, 0.0, 1.0) * ma;
    var k = ma;
    switch u_style.flags.y {
        case 0u: { k = ma; }
        case 1u: { k = 1.0 - ma; }
        case 2u: { k = luma_a; }
        default: { k = 1.0 - luma_a; }
    }
    k = clamp(k, 0.0, 1.0);
    let wa = a.a * (1.0 - k);
    let wb = b.a * k;
    let alpha = wa + wb;
    if (alpha <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>((a.rgb * wa + b.rgb * wb) / alpha, alpha);
}
