//! Deterministic analytical 2.5D particle & atmosphere evaluator and CPU rasterizer.
//!
//! Evaluates up to `MAX_PARTICLE_COUNT` particles analytically from `(frame, fps, seed)` with
//! zero stateful simulation so forward/backward scrubbing and arbitrary frame jumps are bit-exact
//! identical. Particles project with the same 2.5D perspective, parallax, analytical DoF bokeh,
//! atmospheric haze tint, and near-clip fade/culling as Multiplane layers, and sort back-to-front
//! by stage `z` for strict Z-interleaving between depth planes.

use photocraft_doc::{
    CameraDepthPose, CameraFxChannelId, CameraHaze, CameraParticles, CameraPose, CameraTrack, LayerDepthProjection, ParticleKind,
    ParticleLayerSlot,
};
use photocraft_geom::Size;

use crate::Buffer;

/// Global upper bound on total evaluated particles across all `L1..=L4` layers on one frame.
pub const MAX_TOTAL_EVALUATED_PARTICLES: usize = 24_000;

/// One screen-space projected particle ready for Z-interleaved rasterization.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedParticle {
    /// Stage Z depth coordinate used for strict back-to-front Z-interleaving.
    pub z: f32,
    sx: f32,
    sy: f32,
    vx: f32,
    vy: f32,
    radius_px: f32,
    dof_blur_px: f32,
    rot_rad: f32,
    aspect_y: f32,
    rgb: [f32; 3],
    alpha: f32,
    kind: ParticleKind,
    additive: bool,
}

impl ProjectedParticle {
    /// Screen-space X center coordinate in pixels.
    #[inline]
    pub const fn sx(&self) -> f32 {
        self.sx
    }

    /// Screen-space Y center coordinate in pixels.
    #[inline]
    pub const fn sy(&self) -> f32 {
        self.sy
    }

    /// Screen-space X velocity in pixels per second.
    #[inline]
    pub const fn vx(&self) -> f32 {
        self.vx
    }

    /// Screen-space Y velocity in pixels per second.
    #[inline]
    pub const fn vy(&self) -> f32 {
        self.vy
    }

    /// Projected screen-space particle radius in pixels.
    #[inline]
    pub const fn radius_px(&self) -> f32 {
        self.radius_px
    }

    /// Analytical Depth-of-Field blur radius in screen pixels.
    #[inline]
    pub const fn dof_blur_px(&self) -> f32 {
        self.dof_blur_px
    }

    /// Rotation angle in radians.
    #[inline]
    pub const fn rot_rad(&self) -> f32 {
        self.rot_rad
    }

    /// Y-axis aspect ratio for tumbling particles (e.g. Sakura petals).
    #[inline]
    pub const fn aspect_y(&self) -> f32 {
        self.aspect_y
    }

    /// Straight RGB color (already haze-tinted when Multiplane is active).
    #[inline]
    pub const fn rgb(&self) -> [f32; 3] {
        self.rgb
    }

    /// Effective opacity including near-clip fade and twinkle.
    #[inline]
    pub const fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Particle visual shape preset.
    #[inline]
    pub const fn kind(&self) -> ParticleKind {
        self.kind
    }

    /// Whether this particle composites additively instead of straight alpha-over.
    #[inline]
    pub const fn additive(&self) -> bool {
        self.additive
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn particle_unit_f32(seed: u64, particle_idx: u32, stream: u64) -> f32 {
    let h = splitmix64(seed ^ stream.wrapping_mul(0x517c_c1b7_2722_0a95));
    let h = splitmix64(h ^ u64::from(particle_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    ((h >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

#[inline]
fn snow_half_stretch(eff_r: f32, speed_mag: f32) -> f32 {
    let stretch_t = ((speed_mag - 140.0) / 420.0).clamp(0.0, 1.0);
    (stretch_t * (speed_mag * 0.016 + eff_r * 1.4)).clamp(0.0, 140.0)
}

#[inline]
fn wind_mist_axes(radius_px: f32, dof_blur_px: f32, speed_mag: f32) -> (f32, f32, f32, f32) {
    let base_r = radius_px.max(0.8);
    let eff_r = base_r + dof_blur_px * 0.85;
    let rx_axis = (eff_r * 4.5 + speed_mag * 0.045).clamp(eff_r * 2.5, 420.0);
    let ry_axis = (eff_r * 0.95).clamp(1.2, 160.0);
    (base_r, eff_r, rx_axis, ry_axis)
}

#[inline]
fn eval_wind_gust(seed: u64, t_sec: f64, z_offset: f32, wind_px_s: f32, speed_px_s: f32, gust_strength: f32) -> (f32, f32, f32, f32) {
    if gust_strength <= 1e-4 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let p0 = f64::from(particle_unit_f32(seed, 0, 99)) * std::f64::consts::TAU;
    let t = t_sec - f64::from(z_offset) * 0.0004;
    let p1 = p0;
    let p2 = p0 * 1.7 + 1.1;
    let p3 = p0 * 0.6 + 2.4;
    let (w1, w2, w3) = (0.55_f64, 1.23_f64, 0.27_f64);

    // Non-negative multi-frequency gust velocity envelope [0.0..=1.10] and its exact time integral.
    let env_v = 0.55 + 0.25 * (w1 * t + p1).sin() + 0.18 * (w2 * t + p2).sin() + 0.12 * (w3 * t + p3).sin();
    let env_d = 0.55 * t
        - (0.25 / w1) * ((w1 * t + p1).cos() - p1.cos())
        - (0.18 / w2) * ((w2 * t + p2).cos() - p2.cos())
        - (0.12 / w3) * ((w3 * t + p3).cos() - p3.cos());

    let tilt_v = 0.25 * (w1 * t + p1).sin() + 0.18 * (w2 * t + p2).sin();
    let tilt_d = -(0.25 / w1) * ((w1 * t + p1).cos() - p1.cos()) - (0.18 / w2) * ((w2 * t + p2).cos() - p2.cos());

    let wind_sign = if wind_px_s < 0.0 { -1.0 } else { 1.0 };
    let speed_sign = if speed_px_s < 0.0 { -1.0 } else { 1.0 };
    let amp_x = f64::from(gust_strength) * f64::from(wind_px_s.abs().max(220.0)) * wind_sign * 0.95;
    let amp_y = f64::from(gust_strength) * f64::from(speed_px_s.abs().max(60.0)) * speed_sign * 0.18;
    ((amp_x * env_d) as f32, (amp_y * tilt_d) as f32, (amp_x * env_v) as f32, (amp_y * tilt_v) as f32)
}

#[inline]
fn eval_swirl_flow(
    p: &photocraft_doc::CameraParticles,
    pos: [f32; 2],
    z: f32,
    t_sec: f64,
    doc_max: f32,
) -> (f32, f32, f32, f32) {
    if p.swirl_strength <= 1e-4 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let [bx, by] = pos;
    let s_off = f64::from(particle_unit_f32(p.seed, 0, 107)) * std::f64::consts::TAU;
    let k = 1.0 / f64::from((doc_max * 0.28).max(80.0));
    let px1 = f64::from(bx) * k + t_sec * 0.45 + f64::from(z) * 0.0018 + s_off;
    let py1 = f64::from(by) * k - t_sec * 0.31 + f64::from(z) * 0.0013 + s_off * 1.3;
    let px2 = f64::from(bx) * (k * 2.1) - t_sec * 0.85 + f64::from(z) * 0.0031 + s_off * 2.1;
    let py2 = f64::from(by) * (k * 2.1) + t_sec * 0.67 - f64::from(z) * 0.0024 + s_off * 0.7;

    let (sx1, cx1) = px1.sin_cos();
    let (sy1, cy1) = py1.sin_cos();
    let (sx2, cx2) = px2.sin_cos();
    let (sy2, cy2) = py2.sin_cos();

    let curl_x = cx1 * cy1 - 0.45 * sx2 * sy2;
    let curl_y = sx1 * sy1 - 0.45 * cx2 * cy2;
    let d_curl_x = (-sx1 * cy1 * 0.45 + cx1 * sy1 * 0.31) - 0.45 * (-cx2 * sy2 * 0.85 + sx2 * cy2 * 0.67);
    let d_curl_y = (cx1 * sy1 * 0.45 - sx1 * cy1 * 0.31) - 0.45 * (sx2 * cy2 * 0.85 - cx2 * sy2 * 0.67);

    let amp_px = f64::from(p.swirl_strength * (doc_max * 0.085 + p.turbulence_px * 0.45).clamp(18.0, 320.0));
    let dx = (amp_px * curl_x) as f32;
    let dy = (amp_px * curl_y) as f32;
    let vx = (amp_px * d_curl_x + f64::from(p.swirl_strength) * 260.0 * curl_x) as f32;
    let vy = (amp_px * d_curl_y + f64::from(p.swirl_strength) * 260.0 * curl_y) as f32;
    (dx, dy, vx, vy)
}

#[inline]
fn eval_rain_sheet_mod(
    p: &photocraft_doc::CameraParticles,
    pos: [f32; 2],
    z: f32,
    z_norm: f32,
    t_sec: f64,
    doc_max: f32,
) -> f32 {
    let [wx, wy] = pos;
    let off = f64::from(particle_unit_f32(p.seed, 0, 113)) * std::f64::consts::TAU;
    let k_sheet = 1.0 / f64::from((doc_max * 0.22).max(64.0));
    let s_rate = 1.8 + f64::from(p.gust_strength) * 1.4;
    let wave = ((f64::from(wx) * k_sheet - t_sec * s_rate + f64::from(z) * 0.004 + off).sin()
        * (f64::from(wy) * (k_sheet * 0.55) + f64::from(z) * 0.0025 - t_sec * 0.9 + off * 0.7).cos()) as f32
        * 0.5
        + 0.5;
    let sheet_mod = 0.42 + 0.58 * smoothstep01(wave);
    let depth_opacity = 1.0 - 0.38 * z_norm;
    (sheet_mod * depth_opacity).clamp(0.18, 1.0)
}

#[inline]
fn particle_cull_bound(kind: ParticleKind, radius_px: f32, dof_blur_px: f32, vx: f32, vy: f32) -> f32 {
    match kind {
        ParticleKind::Rain => {
            let speed_mag = vx.hypot(vy);
            let streak_len = (radius_px * 6.5 + speed_mag * 0.024).clamp(6.0, 450.0);
            let half_w = (radius_px * 0.22 + dof_blur_px * 0.42).clamp(0.42, 24.0);
            let aa = (1.0 + dof_blur_px * 0.45).max(1.0);
            streak_len * 0.5 + half_w + aa * 0.5 + 1.5
        }
        ParticleKind::Snow => {
            let eff_r = radius_px.max(0.4) + dof_blur_px * 0.75;
            let half_stretch = snow_half_stretch(eff_r, vx.hypot(vy));
            eff_r + half_stretch + 1.5
        }
        ParticleKind::Dust => (radius_px + dof_blur_px * 0.75) * 1.45 + 1.5,
        ParticleKind::Sakura => radius_px * 1.25 + dof_blur_px * 0.75 + 1.5,
        ParticleKind::Embers => (radius_px + dof_blur_px * 0.65) * 2.1 + 1.5,
        ParticleKind::WindMist => {
            let (_, _, rx_axis, ry_axis) = wind_mist_axes(radius_px, dof_blur_px, vx.hypot(vy));
            rx_axis.max(ry_axis) * 1.55 + 2.0
        }
    }
}

fn integrate_velocity_displacement(
    track: &CameraTrack,
    ch: CameraFxChannelId,
    frame: usize,
    safe_fps: f64,
    fallback_v: f32,
) -> f32 {
    let Some(scalar_track) = track.fx_track(ch) else {
        return fallback_v * ((frame as f64) / safe_fps) as f32;
    };
    let last_key_frame = scalar_track.keys.last().map_or(0usize, |k| k.frame as usize);
    let step_limit = frame.min(last_key_frame).min(100_000);
    let (_, lo, hi) = ch.bounds();
    let mut disp = 0.0_f64;
    if step_limit > 0 {
        let mut prev_v = f64::from(scalar_track.eval_at_f64(0.0, fallback_v, lo, hi));
        for k in 0..step_limit {
            let next_v = f64::from(scalar_track.eval_at_f64((k + 1) as f64, fallback_v, lo, hi));
            disp += 0.5 * (prev_v + next_v) / safe_fps;
            prev_v = next_v;
        }
    }
    if frame > step_limit {
        let tail_v = f64::from(scalar_track.eval_at_f64(step_limit as f64, fallback_v, lo, hi));
        disp += tail_v * ((frame - step_limit) as f64 / safe_fps);
    }
    disp as f32
}

struct ParticleLayerEvalCtx<'a> {
    track: &'a CameraTrack,
    p: CameraParticles,
    haze: CameraHaze,
    base_pose: CameraPose,
    depth_pose: CameraDepthPose,
    frame: usize,
    safe_fps: f64,
    t_sec: f64,
    doc_w: f32,
    doc_h: f32,
    out_w: f32,
    out_h: f32,
    res_scale: f32,
    doc_cx: f64,
    doc_cy: f64,
    out_cx: f64,
    out_cy: f64,
    base_iso: f64,
    sin_r: f64,
    cos_r: f64,
    ref_d: f32,
    multiplane_active: bool,
    disp_x: f32,
    disp_y: f32,
    max_emit: usize,
}

fn eval_single_particle_layer(ctx: &ParticleLayerEvalCtx<'_>, out: &mut Vec<ProjectedParticle>) {
    let p = &ctx.p;
    let emit_count = usize::from(p.count).min(ctx.max_emit);
    if emit_count == 0 {
        return;
    }
    let margin = 0.45 * ctx.doc_w.max(ctx.doc_h);
    let span_x = (ctx.doc_w + 2.0 * margin).max(1.0);
    let span_y = (ctx.doc_h + 2.0 * margin).max(1.0);
    let z_span = p.z_max - p.z_min;
    let turb_freq: f64 = match p.kind {
        ParticleKind::Rain => 0.4,
        ParticleKind::Snow => 1.1,
        ParticleKind::Dust => 0.7,
        ParticleKind::Sakura => 1.6,
        ParticleKind::Embers => 2.2,
        ParticleKind::WindMist => 0.85,
    };
    let doc_max = ctx.doc_w.max(ctx.doc_h);
    let _ = ctx.frame;

    for i in 0..emit_count as u32 {
        let u_x = particle_unit_f32(p.seed, i, 1);
        let u_y = particle_unit_f32(p.seed, i, 2);
        let u_z = particle_unit_f32(p.seed, i, 3);
        let u_size = particle_unit_f32(p.seed, i, 4);
        let u_speed = particle_unit_f32(p.seed, i, 5);
        let u_phase = particle_unit_f32(p.seed, i, 6);
        let u_col = particle_unit_f32(p.seed, i, 7);
        let u_spin = particle_unit_f32(p.seed, i, 8);
        let u_alpha = particle_unit_f32(p.seed, i, 9);

        let z = p.z_min + z_span * u_z;
        let proj = if ctx.multiplane_active {
            let pr = ctx.track.multiplane.project_layer_with_haze(ctx.doc_w, z, false, ctx.depth_pose, ctx.haze);
            if !pr.visible || pr.near_alpha <= 1e-5 {
                continue;
            }
            pr
        } else {
            let opt_d = (ctx.ref_d + z).max(ctx.ref_d * 0.2);
            let scale = (ctx.ref_d / opt_d).clamp(0.25, 3.0);
            LayerDepthProjection {
                optical_distance: opt_d,
                scale,
                parallax_factor: scale,
                near_alpha: 1.0,
                blur_radius_px: 0.0,
                haze_factor: 0.0,
                visible: true,
            }
        };

        let eff_zoom_raw = (ctx.base_pose.zoom * proj.scale).clamp(1e-4, 200.0);
        let eff_zoom = if eff_zoom_raw.is_finite() {
            f64::from(eff_zoom_raw.clamp(photocraft_doc::camera::MIN_CAMERA_ZOOM, photocraft_doc::camera::MAX_CAMERA_ZOOM))
        } else {
            1.0
        };
        let pan_ratio = proj.parallax_factor / proj.scale.max(1e-4);
        let pan_x_raw = ctx.base_pose.x * pan_ratio;
        let pan_y_raw = ctx.base_pose.y * pan_ratio;
        let pan_x = if pan_x_raw.is_finite() {
            f64::from(pan_x_raw.clamp(-photocraft_doc::camera::MAX_CAMERA_OFFSET, photocraft_doc::camera::MAX_CAMERA_OFFSET))
        } else {
            0.0
        };
        let pan_y = if pan_y_raw.is_finite() {
            f64::from(pan_y_raw.clamp(-photocraft_doc::camera::MAX_CAMERA_OFFSET, photocraft_doc::camera::MAX_CAMERA_OFFSET))
        } else {
            0.0
        };
        let scale_vp = eff_zoom * ctx.base_iso;
        if !scale_vp.is_finite() || scale_vp <= 0.0 {
            continue;
        }

        let z_norm = if z_span > 1e-4 { ((z - p.z_min) / z_span).clamp(0.0, 1.0) } else { 0.5 };
        let depth_speed = if p.kind == ParticleKind::Rain { 1.28 - 0.56 * z_norm } else { 1.0 };
        let speed_mul = (0.75 + 0.50 * u_speed) * depth_speed;
        let phase = f64::from(u_phase) * std::f64::consts::TAU;
        let angle_x = ctx.t_sec * turb_freq + phase;
        let angle_y = ctx.t_sec * (turb_freq * 0.83) + phase * 1.37;
        let sway_x = angle_x.sin() as f32 * p.turbulence_px;
        let sway_y = angle_y.cos() as f32 * (p.turbulence_px * 0.35);

        let (gust_dx, gust_dy, gust_vx, gust_vy) =
            eval_wind_gust(p.seed, ctx.t_sec, z - p.z_min, p.wind_px_s, p.speed_px_s, p.gust_strength);
        let base_raw_x = u_x * span_x + ctx.disp_x * speed_mul + gust_dx * speed_mul + sway_x;
        let base_raw_y = u_y * span_y + ctx.disp_y * speed_mul + gust_dy * speed_mul + sway_y;
        let bx = base_raw_x.rem_euclid(span_x) - margin;
        let by = base_raw_y.rem_euclid(span_y) - margin;

        let (swirl_dx, swirl_dy, swirl_vx, swirl_vy) = eval_swirl_flow(p, [bx, by], z, ctx.t_sec, doc_max);
        let wx = (bx + swirl_dx + margin).rem_euclid(span_x) - margin;
        let wy = (by + swirl_dy + margin).rem_euclid(span_y) - margin;

        let dx = f64::from(wx) - (ctx.doc_cx + pan_x);
        let dy = f64::from(wy) - (ctx.doc_cy + pan_y);
        let sx = (ctx.out_cx + (dx * ctx.cos_r + dy * ctx.sin_r) * scale_vp) as f32;
        let sy = (ctx.out_cy + (-dx * ctx.sin_r + dy * ctx.cos_r) * scale_vp) as f32;
        if !sx.is_finite() || !sy.is_finite() {
            continue;
        }

        let vx_doc = f64::from(
            (p.wind_px_s + gust_vx) * speed_mul + (angle_x.cos() * turb_freq) as f32 * p.turbulence_px + swirl_vx,
        );
        let vy_doc = f64::from(
            (p.speed_px_s + gust_vy) * speed_mul
                - (angle_y.sin() * turb_freq * 0.83) as f32 * (p.turbulence_px * 0.35)
                + swirl_vy,
        );
        let vx = ((vx_doc * ctx.cos_r + vy_doc * ctx.sin_r) * scale_vp) as f32;
        let vy = ((-vx_doc * ctx.sin_r + vy_doc * ctx.cos_r) * scale_vp) as f32;
        if !vx.is_finite() || !vy.is_finite() {
            continue;
        }

        let mut rgb = [
            clamp01(p.color_rgb[0] + (p.secondary_color_rgb[0] - p.color_rgb[0]) * u_col),
            clamp01(p.color_rgb[1] + (p.secondary_color_rgb[1] - p.color_rgb[1]) * u_col),
            clamp01(p.color_rgb[2] + (p.secondary_color_rgb[2] - p.color_rgb[2]) * u_col),
        ];
        if ctx.multiplane_active && proj.haze_factor > 1e-6 {
            let hf = clamp01(proj.haze_factor);
            let inv_hf = 1.0 - hf;
            let hr = ctx.haze.color_rgb;
            rgb[0] = clamp01(rgb[0] * inv_hf + clamp01(hr[0]) * hf);
            rgb[1] = clamp01(rgb[1] * inv_hf + clamp01(hr[1]) * hf);
            rgb[2] = clamp01(rgb[2] * inv_hf + clamp01(hr[2]) * hf);
        }

        let kind_mod = match p.kind {
            ParticleKind::Dust | ParticleKind::Embers => clamp01(0.65 + 0.35 * (ctx.t_sec * 3.0 + phase).sin() as f32),
            ParticleKind::Rain => eval_rain_sheet_mod(p, [wx, wy], z, z_norm, ctx.t_sec, doc_max),
            ParticleKind::WindMist => clamp01(0.35 + 0.65 * smoothstep01(0.5 + 0.5 * (ctx.t_sec * 0.9 + phase).sin() as f32)),
            ParticleKind::Snow | ParticleKind::Sakura => 1.0,
        };
        let var_alpha = 0.75 + 0.25 * u_alpha;
        let alpha = clamp01(p.opacity * proj.near_alpha * kind_mod * var_alpha);
        if alpha <= 1e-4 {
            continue;
        }

        let radius_px = (p.size_px * (0.65 + 0.70 * u_size) * 0.5 * proj.scale * ctx.base_pose.zoom * ctx.res_scale).clamp(0.4, 256.0);
        let far_rain_mist = if p.kind == ParticleKind::Rain { z_norm * 0.85 * ctx.res_scale } else { 0.0 };
        let dof_blur_px = (proj.blur_radius_px * ctx.res_scale + far_rain_mist).clamp(0.0, 120.0);
        let bound = particle_cull_bound(p.kind, radius_px, dof_blur_px, vx, vy);
        if sx + bound < 0.0 || sx - bound > ctx.out_w || sy + bound < 0.0 || sy - bound > ctx.out_h {
            continue;
        }

        let spin_rate = (u_spin - 0.5) * 4.5;
        let rot_rad = (phase as f32) + (ctx.t_sec as f32) * spin_rate - ctx.base_pose.rotation.to_radians();
        let tumble = ((ctx.t_sec * (1.8 + f64::from(u_spin) * 1.6) + phase * 1.13).sin() as f32) * 0.5 + 0.5;
        let aspect_y = (0.28 + (0.85 - 0.28) * tumble).clamp(0.28, 0.85);
        let _ = ctx.safe_fps;

        out.push(ProjectedParticle {
            z,
            sx,
            sy,
            vx,
            vy,
            radius_px,
            dof_blur_px,
            rot_rad,
            aspect_y,
            rgb,
            alpha,
            kind: p.kind,
            additive: p.additive,
        });
    }
}

/// Evaluates all active camera particle layers (`L1..=L4`) analytically at `(frame, fps)` and
/// returns them sorted back-to-front by descending stage `z` (matching `multiplane.rs`).
pub fn evaluate_particles_for_camera(
    doc_size: Size,
    out_size: Size,
    track: &CameraTrack,
    shutter: &[(CameraPose, CameraDepthPose)],
    frame: usize,
    fps: f32,
    multiplane_active: bool,
) -> Vec<ProjectedParticle> {
    if !track.enabled || !track.has_active_particles_at(frame) || out_size.is_empty() || doc_size.is_empty() {
        return Vec::new();
    }

    let safe_fps = if fps.is_finite() && fps > 0.0 { f64::from(fps) } else { 24.0 };
    let t_sec = (frame as f64) / safe_fps;
    let haze = track.eval_haze_at(frame);
    let (base_pose, depth_pose) = shutter
        .get(shutter.len() / 2)
        .copied()
        .unwrap_or((CameraPose::default(), CameraDepthPose::default()));

    let doc_w = doc_size.width.max(1) as f32;
    let doc_h = doc_size.height.max(1) as f32;
    let out_w = out_size.width as f32;
    let out_h = out_size.height as f32;
    let res_scale = (out_w / doc_w).min(out_h / doc_h).clamp(0.05, 4.0);

    let dw_f64 = f64::from(doc_size.width.max(1));
    let dh_f64 = f64::from(doc_size.height.max(1));
    let ow_f64 = f64::from(out_size.width.max(1));
    let oh_f64 = f64::from(out_size.height.max(1));
    let base_iso = 1.0 / (dw_f64 / ow_f64).min(dh_f64 / oh_f64);
    let rot_deg = if base_pose.rotation.is_finite() {
        base_pose
            .rotation
            .clamp(-photocraft_doc::camera::MAX_CAMERA_ROTATION, photocraft_doc::camera::MAX_CAMERA_ROTATION)
    } else {
        0.0
    };
    let (sin_r, cos_r) = f64::from(rot_deg).to_radians().sin_cos();
    let ref_d = track.multiplane.reference_distance(doc_w);

    let mut out = Vec::new();
    for layer_idx in 0..track.particle_layer_count() {
        let remaining = MAX_TOTAL_EVALUATED_PARTICLES.saturating_sub(out.len());
        if remaining == 0 {
            break;
        }
        let (Some(slot), Some(p)) = (ParticleLayerSlot::from_index(layer_idx), track.eval_particle_layer_at(layer_idx, frame)) else {
            continue;
        };
        if !p.is_active() {
            continue;
        }
        let disp_x = integrate_velocity_displacement(track, CameraFxChannelId::ParticleWind(slot), frame, safe_fps, p.wind_px_s);
        let disp_y = integrate_velocity_displacement(track, CameraFxChannelId::ParticleSpeed(slot), frame, safe_fps, p.speed_px_s);
        let ctx = ParticleLayerEvalCtx {
            track,
            p,
            haze,
            base_pose,
            depth_pose,
            frame,
            safe_fps,
            t_sec,
            doc_w,
            doc_h,
            out_w,
            out_h,
            res_scale,
            doc_cx: dw_f64 * 0.5,
            doc_cy: dh_f64 * 0.5,
            out_cx: ow_f64 * 0.5,
            out_cy: oh_f64 * 0.5,
            base_iso,
            sin_r,
            cos_r,
            ref_d,
            multiplane_active,
            disp_x,
            disp_y,
            max_emit: remaining,
        };
        eval_single_particle_layer(&ctx, &mut out);
    }

    out.sort_by(|a, b| b.z.total_cmp(&a.z));
    out
}

#[inline]
fn blend_particle_pixel(dst: &mut [f32; 4], rgb: [f32; 3], cov: f32, additive: bool) {
    let sa = clamp01(cov);
    if sa <= 1e-6 {
        return;
    }
    let da = clamp01(dst[3]);
    let dr = clamp01(dst[0]);
    let dg = clamp01(dst[1]);
    let db = clamp01(dst[2]);
    let sr = clamp01(rgb[0]);
    let sg = clamp01(rgb[1]);
    let sb = clamp01(rgb[2]);

    if additive {
        let add_r = sr * sa;
        let add_g = sg * sa;
        let add_b = sb * sa;
        if da >= 1.0 - 1e-6 {
            dst[0] = (dr + add_r).clamp(0.0, 1.0);
            dst[1] = (dg + add_g).clamp(0.0, 1.0);
            dst[2] = (db + add_b).clamp(0.0, 1.0);
            dst[3] = 1.0;
        } else {
            let cov_luma = (0.2126 * add_r + 0.7152 * add_g + 0.0722 * add_b).max(sa * 0.5).clamp(0.0, 1.0);
            let out_a = (da + cov_luma * (1.0 - da)).clamp(0.0, 1.0);
            if out_a <= 1e-6 {
                *dst = [0.0; 4];
            } else {
                let inv_a = 1.0 / out_a;
                dst[0] = ((dr * da + add_r) * inv_a).clamp(0.0, 1.0);
                dst[1] = ((dg * da + add_g) * inv_a).clamp(0.0, 1.0);
                dst[2] = ((db * da + add_b) * inv_a).clamp(0.0, 1.0);
                dst[3] = out_a;
            }
        }
    } else {
        let inv_sa = 1.0 - sa;
        let out_a = (sa + da * inv_sa).clamp(0.0, 1.0);
        if out_a <= 1e-6 {
            *dst = [0.0; 4];
        } else {
            let inv_out = 1.0 / out_a;
            dst[0] = ((sr * sa + dr * da * inv_sa) * inv_out).clamp(0.0, 1.0);
            dst[1] = ((sg * sa + dg * da * inv_sa) * inv_out).clamp(0.0, 1.0);
            dst[2] = ((sb * sa + db * da * inv_sa) * inv_out).clamp(0.0, 1.0);
            dst[3] = out_a;
        }
    }
}

#[inline]
fn clamped_bbox(min_x: f32, max_x: f32, min_y: f32, max_y: f32, w: i32, y_clip: (usize, usize)) -> Option<(usize, usize, usize, usize)> {
    let x0 = (min_x.floor() as i32).clamp(0, w);
    let x1 = (max_x.ceil() as i32).clamp(0, w);
    let y0 = (min_y.floor() as i32).clamp(y_clip.0 as i32, y_clip.1 as i32);
    let y1 = (max_y.ceil() as i32).clamp(y_clip.0 as i32, y_clip.1 as i32);
    if x0 >= x1 || y0 >= y1 {
        None
    } else {
        Some((x0 as usize, x1 as usize, y0 as usize, y1 as usize))
    }
}

fn rasterize_rain(px: &mut [[f32; 4]], w: usize, y_clip: (usize, usize), p: &ProjectedParticle) {
    let speed_mag = p.vx.hypot(p.vy);
    let (dir_x, dir_y) = if speed_mag > 1e-3 { (p.vx / speed_mag, p.vy / speed_mag) } else { (0.0, 1.0) };
    let length = (p.radius_px * 6.5 + speed_mag * 0.024).clamp(6.0, 450.0);
    let half_len = length * 0.5;
    let base_w = (p.radius_px * 0.22).max(0.42);
    let half_w = (p.radius_px * 0.22 + p.dof_blur_px * 0.42).clamp(0.42, 24.0);
    let dof_atten = (base_w / half_w).powf(0.85).clamp(0.20, 1.0);
    let aa = (1.0 + p.dof_blur_px * 0.45).max(1.0);
    let pad = half_w + aa * 0.5 + 1.0;

    let ex = (dir_x * half_len).abs();
    let ey = (dir_y * half_len).abs();
    let Some((x0, x1, y0, y1)) = clamped_bbox(p.sx - ex - pad, p.sx + ex + pad, p.sy - ey - pad, p.sy + ey + pad, w as i32, y_clip) else {
        return;
    };

    let inv_len = 1.0 / length.max(1e-4);
    let alpha_scale = p.alpha * dof_atten;
    for y in y0..y1 {
        let ry = (y as f32 + 0.5) - p.sy;
        let row_off = (y - y_clip.0) * w;
        for x in x0..x1 {
            let rx = (x as f32 + 0.5) - p.sx;
            let along = rx * dir_x + ry * dir_y;
            if along.abs() >= half_len {
                continue;
            }
            let u_taper = ((along + half_len) * inv_len).clamp(0.0, 1.0);
            let local_half_w = half_w * (0.45 + 0.55 * u_taper);
            let perp = (rx * (-dir_y) + ry * dir_x).abs();
            if perp >= local_half_w + aa * 0.5 {
                continue;
            }
            let edge_cov = smoothstep01((local_half_w + aa * 0.5 - perp) / aa);
            let tip_weight = 0.35 + 0.65 * u_taper;
            let taper = (std::f32::consts::PI * u_taper).sin().max(0.0).powf(0.85) * tip_weight;
            let cov = edge_cov * taper * alpha_scale;
            if cov <= 1e-6 {
                continue;
            }
            if let Some(dst) = px.get_mut(row_off + x) {
                blend_particle_pixel(dst, p.rgb, cov, p.additive);
            }
        }
    }
}

fn rasterize_snow(px: &mut [[f32; 4]], w: usize, y_clip: (usize, usize), p: &ProjectedParticle) {
    let base_r = p.radius_px.max(0.4);
    let eff_r = base_r + p.dof_blur_px * 0.75;
    let speed_mag = p.vx.hypot(p.vy);
    let half_stretch = snow_half_stretch(eff_r, speed_mag);
    let (dir_x, dir_y) = if speed_mag > 1e-3 { (p.vx / speed_mag, p.vy / speed_mag) } else { (1.0, 0.0) };
    let dof_atten = (base_r / eff_r).powf(1.35).clamp(0.18, 1.0);
    let stretch_atten = (eff_r / (eff_r + half_stretch * 0.45)).clamp(0.32, 1.0);

    let pad = eff_r + 1.0;
    let ex = (dir_x * half_stretch).abs();
    let ey = (dir_y * half_stretch).abs();
    let Some((x0, x1, y0, y1)) = clamped_bbox(p.sx - ex - pad, p.sx + ex + pad, p.sy - ey - pad, p.sy + ey + pad, w as i32, y_clip) else {
        return;
    };

    let inv_r = 1.0 / eff_r.max(0.5);
    let soft_edge = (0.35 + (p.dof_blur_px * inv_r) * 0.55).clamp(0.25, 0.95);
    let inv_soft = 1.0 / soft_edge;
    let alpha_scale = p.alpha * dof_atten * stretch_atten;
    let stretched = half_stretch > 0.01;
    let inv_stretch_len = if stretched { 0.5 / half_stretch } else { 0.0 };

    for y in y0..y1 {
        let ry = (y as f32 + 0.5) - p.sy;
        let row_off = (y - y_clip.0) * w;
        for x in x0..x1 {
            let rx = (x as f32 + 0.5) - p.sx;
            let (d, long_fade) = if stretched {
                let along = rx * dir_x + ry * dir_y;
                let perp = rx * (-dir_y) + ry * dir_x;
                let clamped_along = along.clamp(-half_stretch, half_stretch);
                let dist = (along - clamped_along).hypot(perp);
                let u_s = ((clamped_along + half_stretch) * inv_stretch_len).clamp(0.0, 1.0);
                (dist, 0.55 + 0.45 * (std::f32::consts::PI * u_s).sin().max(0.0))
            } else {
                (rx.hypot(ry), 1.0)
            };
            if d >= pad {
                continue;
            }
            let t = (d * inv_r).clamp(0.0, 1.0);
            let shape = smoothstep01((1.0 - t) * inv_soft);
            let aa = (eff_r + 0.5 - d).clamp(0.0, 1.0);
            let cov = shape.min(aa) * long_fade * alpha_scale;
            if let Some(dst) = px.get_mut(row_off + x) {
                blend_particle_pixel(dst, p.rgb, cov, p.additive);
            }
        }
    }
}

fn rasterize_dust(px: &mut [[f32; 4]], w: usize, y_clip: (usize, usize), p: &ProjectedParticle) {
    let base_r = p.radius_px.max(0.4);
    let eff_r = base_r + p.dof_blur_px * 0.75;
    let atten = (base_r / eff_r).powf(1.2).clamp(0.20, 1.0);
    let outer = eff_r * 1.45 + 1.0;
    let Some((x0, x1, y0, y1)) = clamped_bbox(p.sx - outer, p.sx + outer, p.sy - outer, p.sy + outer, w as i32, y_clip) else {
        return;
    };

    let outer2 = outer * outer;
    let inv_r2 = 1.0 / (eff_r * eff_r).max(0.25);
    let alpha_scale = p.alpha * atten;

    for y in y0..y1 {
        let ry = (y as f32 + 0.5) - p.sy;
        let ry2 = ry * ry;
        let row_off = (y - y_clip.0) * w;
        for x in x0..x1 {
            let rx = (x as f32 + 0.5) - p.sx;
            let d2 = rx * rx + ry2;
            if d2 >= outer2 {
                continue;
            }
            let gauss = (-2.8 * d2 * inv_r2).exp();
            let fade = (outer - d2.sqrt()).clamp(0.0, 1.0);
            let cov = gauss * fade * alpha_scale;
            if let Some(dst) = px.get_mut(row_off + x) {
                blend_particle_pixel(dst, p.rgb, cov, p.additive);
            }
        }
    }
}

fn rasterize_sakura(px: &mut [[f32; 4]], w: usize, y_clip: (usize, usize), p: &ProjectedParticle) {
    let aspect = p.aspect_y.clamp(0.28, 0.85);
    let rx_axis = (p.radius_px * 1.15 + p.dof_blur_px * 0.55).max(0.5);
    let ry_axis = (p.radius_px * aspect + p.dof_blur_px * 0.55).max(0.4);
    let base_area = (p.radius_px * 1.15) * (p.radius_px * aspect);
    let eff_area = (rx_axis * ry_axis).max(0.1);
    let atten = (base_area / eff_area).powf(0.7).clamp(0.20, 1.0);

    let outer = rx_axis.max(ry_axis) + 1.5;
    let Some((x0, x1, y0, y1)) = clamped_bbox(p.sx - outer, p.sx + outer, p.sy - outer, p.sy + outer, w as i32, y_clip) else {
        return;
    };

    let (sin_r, cos_r) = p.rot_rad.sin_cos();
    let inv_rx = 1.0 / rx_axis;
    let inv_ry = 1.0 / ry_axis;
    let aa_norm = ((1.0 + p.dof_blur_px * 0.65) / rx_axis.min(ry_axis).max(0.5)).clamp(0.08, 0.95);
    let inv_aa = 1.0 / aa_norm;
    let alpha_scale = p.alpha * atten;

    for y in y0..y1 {
        let ry = (y as f32 + 0.5) - p.sy;
        let row_off = (y - y_clip.0) * w;
        for x in x0..x1 {
            let rx = (x as f32 + 0.5) - p.sx;
            let lx = rx * cos_r + ry * sin_r;
            let ly = -rx * sin_r + ry * cos_r;
            let en = (lx * inv_rx).hypot(ly * inv_ry);
            let edge = 1.0 + aa_norm * 0.35;
            if en >= edge {
                continue;
            }
            let shape = smoothstep01((edge - en) * inv_aa);
            let cov = shape * alpha_scale;
            if let Some(dst) = px.get_mut(row_off + x) {
                blend_particle_pixel(dst, p.rgb, cov, p.additive);
            }
        }
    }
}

fn rasterize_embers(px: &mut [[f32; 4]], w: usize, y_clip: (usize, usize), p: &ProjectedParticle) {
    let base_r = p.radius_px.max(0.5);
    let eff_r = base_r + p.dof_blur_px * 0.65;
    let halo_r = eff_r * 2.0;
    let atten = (base_r / eff_r).powf(1.15).clamp(0.22, 1.0);
    let outer = halo_r + 1.0;
    let Some((x0, x1, y0, y1)) = clamped_bbox(p.sx - outer, p.sx + outer, p.sy - outer, p.sy + outer, w as i32, y_clip) else {
        return;
    };

    let outer2 = outer * outer;
    let core_r = (eff_r * 0.55).max(0.35);
    let inv_core2 = 1.0 / (core_r * core_r);
    let inv_halo2 = 1.0 / (halo_r * halo_r).max(0.25);
    let alpha_scale = p.alpha * atten;

    for y in y0..y1 {
        let ry = (y as f32 + 0.5) - p.sy;
        let ry2 = ry * ry;
        let row_off = (y - y_clip.0) * w;
        for x in x0..x1 {
            let rx = (x as f32 + 0.5) - p.sx;
            let d2 = rx * rx + ry2;
            if d2 >= outer2 {
                continue;
            }
            let core = (-2.4 * d2 * inv_core2).exp();
            let halo = (-3.2 * d2 * inv_halo2).exp() * 0.55;
            let fade = (outer - d2.sqrt()).clamp(0.0, 1.0);
            let cov = (core + halo).min(1.0) * fade * alpha_scale;
            let heat = (core * 0.55).clamp(0.0, 0.65);
            let px_rgb = [
                p.rgb[0] + (1.0 - p.rgb[0]) * heat,
                p.rgb[1] + (1.0 - p.rgb[1]) * heat,
                p.rgb[2] + (1.0 - p.rgb[2]) * heat,
            ];
            if let Some(dst) = px.get_mut(row_off + x) {
                blend_particle_pixel(dst, px_rgb, cov, p.additive);
            }
        }
    }
}

fn rasterize_wind_mist(px: &mut [[f32; 4]], w: usize, y_clip: (usize, usize), p: &ProjectedParticle) {
    let speed_mag = p.vx.hypot(p.vy);
    let (dir_x, dir_y) = if speed_mag > 1e-3 { (p.vx / speed_mag, p.vy / speed_mag) } else { (1.0, 0.0) };
    let (base_r, eff_r, rx_axis, ry_axis) = wind_mist_axes(p.radius_px, p.dof_blur_px, speed_mag);
    let atten = (base_r / eff_r).powf(0.85).clamp(0.18, 1.0);

    let outer_x = (dir_x * rx_axis * 1.55).abs() + (dir_y * ry_axis * 1.55).abs() + 2.0;
    let outer_y = (dir_y * rx_axis * 1.55).abs() + (dir_x * ry_axis * 1.55).abs() + 2.0;
    let Some((x0, x1, y0, y1)) = clamped_bbox(p.sx - outer_x, p.sx + outer_x, p.sy - outer_y, p.sy + outer_y, w as i32, y_clip) else {
        return;
    };

    let inv_rx = 1.0 / rx_axis.max(0.5);
    let inv_ry = 1.0 / ry_axis.max(0.5);
    let alpha_scale = p.alpha * atten * 0.55;
    const MAX_Q: f32 = 1.55;
    const MAX_Q2: f32 = MAX_Q * MAX_Q;

    for y in y0..y1 {
        let ry = (y as f32 + 0.5) - p.sy;
        let row_off = (y - y_clip.0) * w;
        for x in x0..x1 {
            let rx = (x as f32 + 0.5) - p.sx;
            let along = rx * dir_x + ry * dir_y;
            let perp = rx * (-dir_y) + ry * dir_x;
            let nx = along * inv_rx;
            let ny = perp * inv_ry;
            let q2 = nx * nx + ny * ny;
            if q2 >= MAX_Q2 {
                continue;
            }
            let gauss = (-2.6 * q2).exp();
            let fade = smoothstep01((MAX_Q - q2.sqrt()) / 0.55);
            let cov = gauss * fade * alpha_scale;
            if cov <= 1e-6 {
                continue;
            }
            if let Some(dst) = px.get_mut(row_off + x) {
                blend_particle_pixel(dst, p.rgb, cov, p.additive);
            }
        }
    }
}

fn rasterize_particles_band(px: &mut [[f32; 4]], w: usize, y_clip: (usize, usize), particles: &[ProjectedParticle]) {
    for p in particles {
        match p.kind {
            ParticleKind::Rain => rasterize_rain(px, w, y_clip, p),
            ParticleKind::Snow => rasterize_snow(px, w, y_clip, p),
            ParticleKind::Dust => rasterize_dust(px, w, y_clip, p),
            ParticleKind::Sakura => rasterize_sakura(px, w, y_clip, p),
            ParticleKind::Embers => rasterize_embers(px, w, y_clip, p),
            ParticleKind::WindMist => rasterize_wind_mist(px, w, y_clip, p),
        }
    }
}

/// Rasterizes projected particles directly onto a straight-alpha RGBA float [`Buffer`].
pub fn rasterize_particles(dst: &mut Buffer, particles: &[ProjectedParticle]) {
    let w = dst.rect.width() as usize;
    let h = dst.rect.height() as usize;
    if w == 0 || h == 0 || particles.is_empty() {
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    if h >= 64 && particles.len() >= 16 {
        use rayon::prelude::*;
        const BAND_ROWS: usize = 64;
        dst.px.par_chunks_mut(BAND_ROWS * w).enumerate().for_each(|(band_idx, band_px)| {
            let band_y0 = band_idx * BAND_ROWS;
            let band_y1 = (band_y0 + band_px.len() / w).min(h);
            rasterize_particles_band(band_px, w, (band_y0, band_y1), particles);
        });
        return;
    }
    rasterize_particles_band(&mut dst.px, w, (0, h), particles);
}

#[cfg(test)]
mod tests {
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{CameraMultiplane, CameraParticles, CameraTrack, Document, Layer, LayerContent, ParticleKind};
    use photocraft_geom::{Rect, Size};
    use photocraft_raster::Surface;

    use super::*;
    use crate::camera::{CameraResampleQuality, render_camera_frame};
    use crate::multiplane::render_multiplane_frame_with_quality;

    #[test]
    fn particles_are_deterministic_move_across_frames_and_interleave_in_multiplane_z() {
        let size = Size::new(64, 64);
        let mut doc = Document::new("particle-z-test", size, ColorMode::Rgb, SampleType::U8);

        // Opaque solid blue full-frame wall at Z = 0.0.
        let mut wall_surf = Surface::new(PixelFormat::RGBA8);
        wall_surf.fill_rect(Rect::from_xywh(0, 0, 64, 64), &[0.1, 0.2, 0.8, 1.0]);
        let mut wall = Layer::new("Wall", LayerContent::Raster(wall_surf));
        wall.z_depth = 0.0;
        doc.layers.push(wall);

        // 1. Disabled particles are a bit-exact no-op.
        let mut cam_off = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            particles: CameraParticles { enabled: false, count: 400, ..CameraParticles::default() },
            ..CameraTrack::default()
        };
        let eval_off = evaluate_particles_for_camera(
            size,
            size,
            &cam_off,
            &[(CameraPose::default(), CameraDepthPose::default())],
            0,
            24.0,
            true,
        );
        assert!(eval_off.is_empty(), "disabled particles must evaluate to empty");
        let base_mp = render_multiplane_frame_with_quality(&doc, &cam_off, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        cam_off.particles.count = 0;
        let zero_mp = render_multiplane_frame_with_quality(&doc, &cam_off, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        assert_eq!(base_mp.px, zero_mp.px, "disabled particles must be a bit-exact no-op");

        // 2. Forward vs backward frame evaluation is bit-exact identical and frame 0 != frame 10.
        let cam_front = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            particles: CameraParticles {
                enabled: true,
                kind: ParticleKind::Snow,
                count: 450,
                size_px: 10.0,
                opacity: 1.0,
                speed_px_s: 220.0,
                wind_px_s: 80.0,
                turbulence_px: 18.0,
                z_min: -200.0,
                z_max: -100.0,
                color_rgb: [1.0, 0.0, 0.0],
                secondary_color_rgb: [1.0, 0.0, 0.0],
                additive: false,
                seed: 7,
                ..CameraParticles::default()
            },
            ..CameraTrack::default()
        };
        let mut forward: Vec<Buffer> = Vec::new();
        for f in 0..=10 {
            forward.push(render_multiplane_frame_with_quality(&doc, &cam_front, f, 24.0, 64, 64, CameraResampleQuality::Bilinear));
        }
        let mut backward: Vec<Buffer> = Vec::new();
        for f in (0..=10).rev() {
            backward.push(render_multiplane_frame_with_quality(&doc, &cam_front, f, 24.0, 64, 64, CameraResampleQuality::Bilinear));
        }
        backward.reverse();
        for (idx, (a, b)) in forward.iter().zip(backward.iter()).enumerate() {
            assert_eq!(a.px, b.px, "frame {idx} forward vs backward scrubbing must be bit-exact");
        }
        assert_ne!(forward[0].px, forward[10].px, "particles must visibly move between frame 0 and frame 10");

        // 3. True Z-interleaving: behind wall (Z 200..300) is occluded; in front (Z -200..-100) is visible.
        let mut cam_behind = cam_front.clone();
        cam_behind.particles.z_min = 200.0;
        cam_behind.particles.z_max = 300.0;
        let behind_buf = render_multiplane_frame_with_quality(&doc, &cam_behind, 3, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let front_buf = render_multiplane_frame_with_quality(&doc, &cam_front, 3, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let behind_red_pixels = behind_buf.px.iter().filter(|px| px[0] > 0.25).count();
        let front_red_pixels = front_buf.px.iter().filter(|px| px[0] > 0.5).count();
        assert_eq!(behind_red_pixels, 0, "particles behind opaque Z=0 wall must be completely occluded");
        assert!(front_red_pixels > 20, "particles in front of Z=0 wall must render visibly, got {front_red_pixels}");

        // 4. All 6 ParticleKinds render finite non-NaN pixels cleanly (both alpha-over and additive).
        for (kind, additive) in [
            (ParticleKind::Rain, false),
            (ParticleKind::Snow, false),
            (ParticleKind::Dust, true),
            (ParticleKind::Sakura, false),
            (ParticleKind::Embers, true),
            (ParticleKind::WindMist, false),
        ] {
            let cam_k = CameraTrack {
                particles: CameraParticles {
                    enabled: true,
                    kind,
                    count: 350,
                    size_px: 8.0,
                    opacity: 0.95,
                    speed_px_s: 300.0,
                    wind_px_s: -90.0,
                    turbulence_px: 20.0,
                    z_min: -150.0,
                    z_max: 250.0,
                    color_rgb: [1.0, 0.8, 0.5],
                    secondary_color_rgb: [0.6, 0.85, 1.0],
                    additive,
                    seed: 19,
                    ..CameraParticles::default()
                },
                ..CameraTrack::default()
            };
            let proj = evaluate_particles_for_camera(
                size,
                size,
                &cam_k,
                &[(CameraPose::default(), CameraDepthPose::default())],
                4,
                24.0,
                false,
            );
            let mut buf = Buffer::transparent(Rect::from_size(size));
            rasterize_particles(&mut buf, &proj);
            let mut visible_px = 0usize;
            for px in &buf.px {
                for &ch in px {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch), "kind {kind:?} produced non-finite/out-of-range pixel {px:?}");
                }
                if px[3] > 0.05 {
                    visible_px += 1;
                }
            }
            assert!(visible_px > 10, "kind {kind:?} must render visible pixels, got {visible_px}");
        }

        // 5. Pinned HUD (ignore_camera = true) renders strictly on top of 2D camera particles.
        let mut hud_doc = Document::new("particle-hud-test", size, ColorMode::Rgb, SampleType::U8);
        let mut hud_surf = Surface::new(PixelFormat::RGBA8);
        hud_surf.fill_rect(Rect::from_xywh(0, 0, 32, 64), &[0.0, 1.0, 0.0, 1.0]);
        let mut hud_layer = Layer::new("HUD", LayerContent::Raster(hud_surf));
        hud_layer.ignore_camera = true;
        hud_doc.layers.push(hud_layer);

        let cam_2d = CameraTrack {
            particles: CameraParticles {
                enabled: true,
                kind: ParticleKind::Snow,
                count: 600,
                size_px: 12.0,
                opacity: 1.0,
                color_rgb: [1.0, 0.0, 0.0],
                secondary_color_rgb: [1.0, 0.0, 0.0],
                additive: false,
                seed: 31,
                ..CameraParticles::default()
            },
            ..CameraTrack::default()
        };
        let out_2d = render_camera_frame(&hud_doc, &cam_2d, 2, 24.0, 64, 64);
        for y in 4..60 {
            for x in 4..28 {
                let px = out_2d.get(x, y);
                assert!(
                    px[1] > 0.95 && px[0] < 0.02 && px[3] > 0.99,
                    "pinned HUD pixel at ({x},{y}) must stay unobstructed above 2D particles, got {px:?}"
                );
            }
        }
        let mut right_red = 0usize;
        for y in 0..64 {
            for x in 34..64 {
                let px = out_2d.get(x, y);
                if px[0] > 0.5 && px[3] > 0.5 {
                    right_red += 1;
                }
            }
        }
        assert!(right_red > 20, "2D camera particles must render visibly outside HUD region, got {right_red}");
    }

    #[test]
    fn parallel_strip_rasterizer_matches_sequential_bit_exact() {
        let size = Size::new(192, 192);
        let kinds = [
            (ParticleKind::Rain, false),
            (ParticleKind::Snow, false),
            (ParticleKind::Dust, true),
            (ParticleKind::Sakura, false),
            (ParticleKind::Embers, true),
            (ParticleKind::WindMist, false),
            (ParticleKind::Snow, true),
            (ParticleKind::Embers, false),
        ];
        let mut all_particles = Vec::new();
        for (idx, &(kind, additive)) in kinds.iter().enumerate() {
            let cam = CameraTrack {
                multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
                particles: CameraParticles {
                    enabled: true,
                    kind,
                    count: 60,
                    size_px: 14.0,
                    opacity: 0.85,
                    speed_px_s: 260.0,
                    wind_px_s: -110.0,
                    turbulence_px: 24.0,
                    gust_strength: 0.45,
                    swirl_strength: 0.35,
                    z_min: -180.0,
                    z_max: 240.0,
                    color_rgb: [0.95, 0.45, 0.25],
                    secondary_color_rgb: [0.25, 0.75, 1.0],
                    additive,
                    seed: 100 + idx as u64,
                },
                ..CameraTrack::default()
            };
            let pose = CameraPose { x: 12.0, y: -8.0, zoom: 1.15, rotation: 18.0 };
            let eval = evaluate_particles_for_camera(
                size,
                size,
                &cam,
                &[(pose, CameraDepthPose::default())],
                5,
                24.0,
                true,
            );
            all_particles.extend(eval);
        }
        all_particles.sort_by(|a, b| b.z.total_cmp(&a.z));
        assert!(all_particles.len() >= 200, "expected >= 200 particles across all 5 kinds, got {}", all_particles.len());

        let mut par_buf = Buffer::filled(Rect::from_size(size), [0.15, 0.2, 0.3, 0.75]);
        let mut seq_buf = par_buf.clone();
        rasterize_particles(&mut par_buf, &all_particles);
        rasterize_particles_band(&mut seq_buf.px, size.width as usize, (0, size.height as usize), &all_particles);

        assert_eq!(par_buf.px, seq_buf.px, "parallel 64-row strip rasterizer must match sequential bit-for-bit");
        let changed = par_buf.px.iter().filter(|p| (p[0] - 0.15).abs() > 1e-3 || (p[3] - 0.75).abs() > 1e-3).count();
        assert!(changed > 500, "expected substantial visible particle coverage across strips, got {changed}");
    }

    fn assert_buffer_finite_unit(buf: &Buffer, label: &str) {
        for px in &buf.px {
            for &ch in px {
                assert!(ch.is_finite() && (0.0..=1.0).contains(&ch), "{label} produced invalid pixel {px:?}");
            }
        }
    }

    fn assert_blizzard_determinism(size: Size, shutter: &[(CameraPose, CameraDepthPose)]) {
        let blizzard_cam = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            particles: CameraParticles {
                enabled: true,
                kind: ParticleKind::Snow,
                count: 3_200,
                size_px: 7.0,
                opacity: 0.9,
                speed_px_s: 360.0,
                wind_px_s: -950.0,
                turbulence_px: 85.0,
                gust_strength: 0.8,
                swirl_strength: 0.7,
                z_min: -450.0,
                z_max: 850.0,
                color_rgb: [0.96, 0.98, 1.0],
                secondary_color_rgb: [0.80, 0.90, 1.0],
                additive: false,
                seed: 77,
            },
            ..CameraTrack::default()
        };
        let render_at = |f: usize| {
            let proj = evaluate_particles_for_camera(size, size, &blizzard_cam, shutter, f, 24.0, true);
            let mut buf = Buffer::transparent(Rect::from_size(size));
            rasterize_particles(&mut buf, &proj);
            assert_buffer_finite_unit(&buf, "blizzard");
            buf
        };
        let forward: Vec<Buffer> = [0usize, 3, 7, 12].into_iter().map(render_at).collect();
        let mut backward: Vec<Buffer> = [12usize, 7, 3, 0].into_iter().map(render_at).collect();
        backward.reverse();
        for (i, (a, b)) in forward.iter().zip(backward.iter()).enumerate() {
            assert_eq!(a.px, b.px, "blizzard frame index {i} must be bit-exact forward vs backward");
        }
        assert_ne!(forward[0].px, forward[3].px, "blizzard must animate visibly across frames");
        let blizzard_vis = forward[1].px.iter().filter(|px| px[3] > 0.05).count();
        assert!(blizzard_vis > 100, "blizzard must render substantial visible snow, got {blizzard_vis}");
    }

    fn assert_wind_mist_and_tapered_rain(size: Size, shutter: &[(CameraPose, CameraDepthPose)]) {
        let mist_cam = CameraTrack {
            particles: CameraParticles {
                enabled: true,
                kind: ParticleKind::WindMist,
                count: 400,
                size_px: 18.0,
                opacity: 0.75,
                speed_px_s: 40.0,
                wind_px_s: -650.0,
                turbulence_px: 40.0,
                gust_strength: 0.6,
                swirl_strength: 0.5,
                z_min: -300.0,
                z_max: 500.0,
                color_rgb: [0.92, 0.96, 1.0],
                secondary_color_rgb: [0.78, 0.86, 0.95],
                additive: false,
                seed: 88,
            },
            ..CameraTrack::default()
        };
        let mist_a = evaluate_particles_for_camera(size, size, &mist_cam, shutter, 5, 24.0, false);
        let mist_b = evaluate_particles_for_camera(size, size, &mist_cam, shutter, 5, 24.0, false);
        let mut mist_buf_a = Buffer::transparent(Rect::from_size(size));
        let mut mist_buf_b = Buffer::transparent(Rect::from_size(size));
        rasterize_particles(&mut mist_buf_a, &mist_a);
        rasterize_particles(&mut mist_buf_b, &mist_b);
        assert_eq!(mist_buf_a.px, mist_buf_b.px, "WindMist must render bit-exact deterministically");
        assert_buffer_finite_unit(&mist_buf_a, "WindMist");
        let mist_vis = mist_buf_a.px.iter().filter(|px| px[3] > 0.02).count();
        assert!(mist_vis > 50, "WindMist must render visible wisps, got {mist_vis}");

        let rain_p = ProjectedParticle {
            z: 0.0,
            sx: 64.0,
            sy: 64.0,
            vx: 0.0,
            vy: 4_000.0,
            radius_px: 4.0,
            dof_blur_px: 0.0,
            rot_rad: 0.0,
            aspect_y: 1.0,
            rgb: [0.85, 0.92, 1.0],
            alpha: 1.0,
            kind: ParticleKind::Rain,
            additive: false,
        };
        let mut rain_buf = Buffer::transparent(Rect::from_size(size));
        rasterize_particles(&mut rain_buf, &[rain_p]);
        let mid_alpha = rain_buf.get(64, 70)[3];
        let near_tail_alpha = rain_buf.get(64, 5)[3];
        assert!(mid_alpha > 0.4, "rain streak body must be clearly visible, got {mid_alpha}");
        assert!(near_tail_alpha < mid_alpha * 0.35, "rain tail must taper smoothly toward tip: tail={near_tail_alpha}, mid={mid_alpha}");
        assert_eq!((rain_buf.get(64, 2)[3], rain_buf.get(64, 126)[3]), (0.0, 0.0), "rain must fade to 0.0 at both streak tips");
    }

    #[test]
    fn particles_blizzard_gusts_swirl_and_wind_mist_render_deterministically() {
        let size = Size::new(128, 128);
        let shutter = [(CameraPose::default(), CameraDepthPose::default())];
        assert_blizzard_determinism(size, &shutter);
        assert_wind_mist_and_tapered_rain(size, &shutter);
    }

    #[test]
    fn multi_layer_z_interleaving_and_keyframed_wind_integral_never_reverses() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{CameraMultiplane, Document, Layer, LayerContent, ScalarKey};
        use photocraft_raster::Surface;

        let size = Size::new(128, 128);
        let mut doc = Document::new("multi-pt", size, ColorMode::Rgb, SampleType::U8);
        let mut wall_s = Surface::new(PixelFormat::RGBA8);
        wall_s.fill_rect(Rect::from_xywh(0, 0, 128, 128), &[0.0, 0.0, 0.0, 1.0]);
        let mut wall = Layer::new("Wall", LayerContent::Raster(wall_s));
        wall.z_depth = 0.0;
        doc.layers.push(wall);

        let mut cam = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            particles: CameraParticles {
                enabled: true,
                kind: ParticleKind::Snow,
                count: 600,
                size_px: 8.0,
                opacity: 1.0,
                speed_px_s: 0.0,
                wind_px_s: 0.0,
                turbulence_px: 0.0,
                z_min: 200.0,
                z_max: 400.0,
                color_rgb: [1.0, 0.0, 0.0],
                secondary_color_rgb: [1.0, 0.0, 0.0],
                additive: false,
                seed: 1,
                ..CameraParticles::default()
            },
            extra_particle_layers: vec![
                CameraParticles {
                    enabled: true,
                    kind: ParticleKind::Snow,
                    count: 600,
                    size_px: 8.0,
                    opacity: 1.0,
                    speed_px_s: 0.0,
                    wind_px_s: 0.0,
                    turbulence_px: 0.0,
                    z_min: -300.0,
                    z_max: -100.0,
                    color_rgb: [0.0, 1.0, 0.0],
                    secondary_color_rgb: [0.0, 1.0, 0.0],
                    additive: false,
                    seed: 2,
                    ..CameraParticles::default()
                },
                CameraParticles {
                    enabled: true,
                    kind: ParticleKind::Snow,
                    count: 400,
                    size_px: 10.0,
                    opacity: 0.9,
                    speed_px_s: 0.0,
                    wind_px_s: 0.0,
                    turbulence_px: 0.0,
                    z_min: -450.0,
                    z_max: -320.0,
                    color_rgb: [0.0, 0.0, 1.0],
                    secondary_color_rgb: [0.0, 0.0, 1.0],
                    additive: true,
                    seed: 3,
                    ..CameraParticles::default()
                },
            ],
            ..CameraTrack::default()
        };
        let rendered = crate::multiplane::render_multiplane_frame_with_quality(
            &doc,
            &cam,
            0,
            24.0,
            size.width,
            size.height,
            crate::camera::CameraResampleQuality::Bilinear,
        );
        let red_vis = rendered.px.iter().filter(|px| px[0] > 0.2).count();
        let green_vis = rendered.px.iter().filter(|px| px[1] > 0.2).count();
        let blue_vis = rendered.px.iter().filter(|px| px[2] > 0.2).count();
        assert_eq!(red_vis, 0, "BG red layer behind opaque Z=0 wall must be occluded");
        assert!(green_vis > 20 && blue_vis > 20, "FG green & blue layers must render in front of Z=0 wall: g={green_vis} b={blue_vis}");

        // Decelerating keyframed wind (-1200 -> -200) must advance monotonically in -X (never reverse).
        cam.particles.z_min = 0.0;
        cam.particles.z_max = 0.0;
        cam.particles.count = 1;
        cam.extra_particle_layers.clear();
        cam.multiplane.enabled = false;
        cam.set_fx_key(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1), ScalarKey { frame: 0, value: -1_200.0, ..ScalarKey::default() });
        cam.set_fx_key(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1), ScalarKey { frame: 20, value: -200.0, ..ScalarKey::default() });

        let shutter = [(CameraPose::default(), CameraDepthPose::default())];
        let mut prev_x: Option<f32> = None;
        for f in 0..=10 {
            let pts = evaluate_particles_for_camera(Size::new(2000, 2000), Size::new(2000, 2000), &cam, &shutter, f, 24.0, false);
            assert_eq!(pts.len(), 1);
            if let Some(px) = prev_x {
                assert!(pts[0].sx() < px, "frame {f}: particle must move left under decelerating negative wind ({} < {px})", pts[0].sx());
            }
            prev_x = Some(pts[0].sx());
        }
        // Forward/backward scrub parity.
        let fwd = evaluate_particles_for_camera(Size::new(2000, 2000), Size::new(2000, 2000), &cam, &shutter, 6, 24.0, false);
        let _ = evaluate_particles_for_camera(Size::new(2000, 2000), Size::new(2000, 2000), &cam, &shutter, 18, 24.0, false);
        let bwd = evaluate_particles_for_camera(Size::new(2000, 2000), Size::new(2000, 2000), &cam, &shutter, 6, 24.0, false);
        assert_eq!(fwd[0].sx().to_bits(), bwd[0].sx().to_bits());
        assert_eq!(fwd[0].sy().to_bits(), bwd[0].sy().to_bits());
    }
}
