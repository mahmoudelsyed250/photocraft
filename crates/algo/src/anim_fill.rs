//! Animation coloring & gap-inspection algorithms: gap-closing flood fill with area scaling
//! (prevents anti-aliasing halos), lasso enclose-and-fill for enclosed pockets, dominant swatch
//! extraction, and Black-Light unfilled gap detection.

use std::collections::{HashMap, VecDeque};

use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba, to_rgba};

use crate::square_dilate::dilate_square;

/// Maximum gap-closing dilation radius in pixels.
pub const MAX_GAP_RADIUS: u32 = 15;
/// Maximum area-scaling dilation radius in pixels under lineart strokes.
pub const MAX_AREA_SCALE: u32 = 3;
/// Maximum pixel count per fill region to bound memory cleanly.
pub const MAX_FILL_PIXELS: u64 = 16_777_216;
const MAX_SWATCH_SAMPLES: usize = 262_144;
const MAX_BRIDGES: usize = 4096;
const MAX_THIN_ITERS: usize = 32;

/// A candidate bridge segment closing an open lineart endpoint gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GapBridge {
    pub a: [i32; 2],
    pub b: [i32; 2],
}

/// Configuration for gap-closing + under-lineart area-scaled fill.
#[derive(Clone, Copy, Debug)]
pub struct SmartFillOptions {
    pub gap_radius: u32,
    pub area_scale: u32,
    pub line_alpha_threshold: f32,
    pub tolerance: f32,
}

impl Default for SmartFillOptions {
    fn default() -> Self {
        Self {
            gap_radius: 3,
            area_scale: 1,
            line_alpha_threshold: 0.15,
            tolerance: 0.12,
        }
    }
}

/// Output mask of a smart fill operation over `area`.
#[derive(Clone, Debug)]
pub struct SmartFillResult {
    pub area: Rect,
    pub mask: Vec<bool>,
    pub pixel_count: usize,
    pub touched_border: bool,
}

impl SmartFillResult {
    fn empty(area: Rect) -> Self {
        Self { area, mask: Vec::new(), pixel_count: 0, touched_border: false }
    }
}

fn check_area(area: Rect) -> Option<(usize, usize)> {
    if area.is_empty() {
        return None;
    }
    let w = area.width() as usize;
    let h = area.height() as usize;
    let total = u64::from(area.width()).saturating_mul(u64::from(area.height()));
    if total == 0 || total > MAX_FILL_PIXELS {
        return None;
    }
    Some((w, h))
}

fn rgba_pixels(surface: &Surface, area: Rect) -> Vec<[f32; 4]> {
    let raw = surface.read_region(area);
    let ch = surface.channels().max(1);
    let fmt = surface.format();
    let count = area.width() as usize * area.height() as usize;
    let mut out = Vec::with_capacity(count);
    for px in raw.chunks_exact(ch) {
        out.push(to_rgba(&fmt, px));
    }
    out
}

fn line_barrier(line: &Surface, area: Rect, alpha_thresh: f32) -> Vec<bool> {
    let thresh = alpha_thresh.clamp(0.01, 0.99);
    rgba_pixels(line, area).into_iter().map(|c| c[3] >= thresh).collect()
}

pub fn combined_line_barrier(surfaces: &[&Surface], area: Rect, alpha_thresh: f32) -> Vec<bool> {
    let Some((w, h)) = check_area(area) else {
        return Vec::new();
    };
    let mut out = vec![false; w * h];
    for &surf in surfaces {
        let layer_mask = line_barrier(surf, area, alpha_thresh);
        for (dst, src) in out.iter_mut().zip(layer_mask) {
            *dst |= src;
        }
    }
    out
}

pub fn same_color_barrier(target: &Surface, area: Rect, seed_idx: usize, tolerance: f32) -> Vec<bool> {
    let pixels = rgba_pixels(target, area);
    let seed = pixels.get(seed_idx).copied().unwrap_or([0.0; 4]);
    let tol = tolerance.clamp(0.0, 1.0);
    pixels
        .into_iter()
        .map(|p| {
            (p[0] - seed[0]).abs() > tol
                || (p[1] - seed[1]).abs() > tol
                || (p[2] - seed[2]).abs() > tol
                || (p[3] - seed[3]).abs() > tol
        })
        .collect()
}

fn flood_from_seeds(w: usize, h: usize, barrier: &[bool], seeds: &[usize]) -> (Vec<bool>, bool) {
    let n = w * h;
    let mut filled = vec![false; n];
    let mut q = VecDeque::new();
    let mut touched_border = false;

    for &s in seeds {
        if s < n && !barrier[s] && !filled[s] {
            filled[s] = true;
            q.push_back(s);
        }
    }
    while let Some(idx) = q.pop_front() {
        let x = idx % w;
        let y = idx / w;
        if x == 0 || x + 1 == w || y == 0 || y + 1 == h {
            touched_border = true;
        }
        let neighbors = [
            (x > 0).then(|| idx - 1),
            (x + 1 < w).then(|| idx + 1),
            (y > 0).then(|| idx - w),
            (y + 1 < h).then(|| idx + w),
        ];
        for nb in neighbors.into_iter().flatten() {
            if !barrier[nb] && !filled[nb] {
                filled[nb] = true;
                q.push_back(nb);
            }
        }
    }
    (filled, touched_border)
}

fn barrier_bbox(w: usize, h: usize, barrier: &[bool]) -> Option<(usize, usize, usize, usize)> {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if barrier[row + x] {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                any = true;
            }
        }
    }
    any.then_some((x0, y0, x1, y1))
}

fn zhang_suen_neighbors(buf: &[bool], bw: usize, x: usize, y: usize) -> [u8; 8] {
    let i = y * bw + x;
    [
        u8::from(buf[i - bw]),
        u8::from(buf[i - bw + 1]),
        u8::from(buf[i + 1]),
        u8::from(buf[i + bw + 1]),
        u8::from(buf[i + bw]),
        u8::from(buf[i + bw - 1]),
        u8::from(buf[i - 1]),
        u8::from(buf[i - bw - 1]),
    ]
}

fn zhang_suen_transitions(n: &[u8; 8]) -> u8 {
    let mut t = 0u8;
    for k in 0..8 {
        if n[k] == 0 && n[(k + 1) & 7] == 1 {
            t += 1;
        }
    }
    t
}

fn thin_sub_iter(bw: usize, bh: usize, buf: &mut [bool], odd_step: bool) -> bool {
    let mut to_clear = Vec::new();
    for y in 1..bh.saturating_sub(1) {
        for x in 1..bw.saturating_sub(1) {
            if !buf[y * bw + x] {
                continue;
            }
            let n = zhang_suen_neighbors(buf, bw, x, y);
            let sum: u8 = n.iter().sum();
            if !(2..=6).contains(&sum) || zhang_suen_transitions(&n) != 1 {
                continue;
            }
            let (c1, c2) = if odd_step {
                (n[0] * n[2] * n[4] == 0, n[2] * n[4] * n[6] == 0)
            } else {
                (n[0] * n[2] * n[6] == 0, n[0] * n[4] * n[6] == 0)
            };
            if c1 && c2 {
                to_clear.push(y * bw + x);
            }
        }
    }
    let changed = !to_clear.is_empty();
    for idx in to_clear {
        buf[idx] = false;
    }
    changed
}

fn thin_zhang_suen(bw: usize, bh: usize, buf: &mut [bool]) {
    for _ in 0..MAX_THIN_ITERS {
        let a = thin_sub_iter(bw, bh, buf, true);
        let b = thin_sub_iter(bw, bh, buf, false);
        if !a && !b {
            break;
        }
    }
}

fn is_skeleton_endpoint(buf: &[bool], bw: usize, x: usize, y: usize) -> bool {
    let n = zhang_suen_neighbors(buf, bw, x, y);
    let count: u8 = n.iter().sum();
    if count == 1 {
        return true;
    }
    count == 2 && zhang_suen_transitions(&n) == 1
}

#[derive(Clone, Copy)]
struct SkelEndpoint {
    pos: [i32; 2],
    out_dir: [f32; 2],
}

fn endpoint_outward_dir(buf: &[bool], bw: usize, bh: usize, sx: usize, sy: usize) -> [f32; 2] {
    let mut cx = sx;
    let mut cy = sy;
    let mut prev = (sx, sy);
    for _ in 0..4 {
        let mut next = None;
        for dy in [-1isize, 0, 1] {
            for dx in [-1isize, 0, 1] {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = cx.wrapping_add_signed(dx);
                let ny = cy.wrapping_add_signed(dy);
                if nx < bw && ny < bh && (nx, ny) != prev && buf[ny * bw + nx] {
                    next = Some((nx, ny));
                    break;
                }
            }
            if next.is_some() {
                break;
            }
        }
        let Some((nx, ny)) = next else { break };
        prev = (cx, cy);
        cx = nx;
        cy = ny;
    }
    let vx = (sx as f32) - (cx as f32);
    let vy = (sy as f32) - (cy as f32);
    let len = vx.hypot(vy);
    if len > 0.01 { [vx / len, vy / len] } else { [0.0, 0.0] }
}

fn collect_endpoints(buf: &[bool], bw: usize, bh: usize, ox: i32, oy: i32) -> Vec<SkelEndpoint> {
    let mut out = Vec::new();
    for y in 1..bh.saturating_sub(1) {
        for x in 1..bw.saturating_sub(1) {
            if buf[y * bw + x] && is_skeleton_endpoint(buf, bw, x, y) {
                out.push(SkelEndpoint {
                    pos: [ox + x as i32 - 1, oy + y as i32 - 1],
                    out_dir: endpoint_outward_dir(buf, bw, bh, x, y),
                });
            }
        }
    }
    out
}

fn bresenham_points(a: [i32; 2], b: [i32; 2]) -> Vec<[i32; 2]> {
    let mut pts = Vec::new();
    let (mut x, mut y) = (a[0], a[1]);
    let dx = (b[0] - a[0]).abs();
    let dy = -(b[1] - a[1]).abs();
    let sx = if a[0] < b[0] { 1 } else { -1 };
    let sy = if a[1] < b[1] { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        pts.push([x, y]);
        if x == b[0] && y == b[1] {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
    pts
}

fn bridge_crosses_clean_gap(w: usize, h: usize, area: Rect, barrier: &[bool], a: [i32; 2], b: [i32; 2]) -> bool {
    let pts = bresenham_points(a, b);
    let is_wall = |p: [i32; 2]| -> bool {
        if !area.contains(p[0], p[1]) {
            return true;
        }
        let lx = (p[0] - area.x0) as usize;
        let ly = (p[1] - area.y0) as usize;
        lx < w && ly < h && barrier[ly * w + lx]
    };
    let Some(first_open) = pts.iter().position(|&p| !is_wall(p)) else {
        return false;
    };
    let Some(last_open) = pts.iter().rposition(|&p| !is_wall(p)) else {
        return false;
    };
    pts[first_open..=last_open].iter().all(|&p| !is_wall(p))
}

fn candidate_bridge_score(a: SkelEndpoint, b: SkelEndpoint, max_dist: f32) -> Option<f32> {
    let dx = (b.pos[0] - a.pos[0]) as f32;
    let dy = (b.pos[1] - a.pos[1]) as f32;
    let dist = dx.hypot(dy);
    if dist < 1.5 || dist > max_dist {
        return None;
    }
    let ux = dx / dist;
    let uy = dy / dist;
    let dot_a = if a.out_dir == [0.0, 0.0] { 0.5 } else { ux * a.out_dir[0] + uy * a.out_dir[1] };
    let dot_b = if b.out_dir == [0.0, 0.0] { 0.5 } else { -ux * b.out_dir[0] - uy * b.out_dir[1] };
    if dot_a < -0.25 || dot_b < -0.25 {
        return None;
    }
    Some(dist - 0.5 * (dot_a + dot_b))
}

fn pair_and_select_bridges(
    w: usize,
    h: usize,
    area: Rect,
    orig_barrier: &[bool],
    endpoints: &[SkelEndpoint],
    gap_r: u32,
) -> Vec<GapBridge> {
    let max_dist = (gap_r * 2 + if gap_r >= 2 { 2 } else { 1 }) as f32;
    let mut candidates: Vec<(f32, usize, usize)> = Vec::new();
    for i in 0..endpoints.len() {
        for j in (i + 1)..endpoints.len() {
            if let Some(score) = candidate_bridge_score(endpoints[i], endpoints[j], max_dist)
                && bridge_crosses_clean_gap(w, h, area, orig_barrier, endpoints[i].pos, endpoints[j].pos)
            {
                candidates.push((score, i, j));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut used = vec![false; endpoints.len()];
    let mut bridges = Vec::new();
    for (_, i, j) in candidates {
        if !used[i] && !used[j] {
            used[i] = true;
            used[j] = true;
            bridges.push(GapBridge { a: endpoints[i].pos, b: endpoints[j].pos });
            if bridges.len() >= MAX_BRIDGES {
                break;
            }
        }
    }
    bridges
}

fn detect_endpoint_bridges_from_barrier(w: usize, h: usize, area: Rect, orig_barrier: &[bool], gap_radius: u32) -> Vec<GapBridge> {
    let gap_r = gap_radius.min(MAX_GAP_RADIUS);
    if gap_r == 0 || orig_barrier.len() != w * h {
        return Vec::new();
    }
    let Some((x0, y0, x1, y1)) = barrier_bbox(w, h, orig_barrier) else {
        return Vec::new();
    };
    let bw = (x1 - x0 + 1) + 2;
    let bh = (y1 - y0 + 1) + 2;
    let mut skel = vec![false; bw * bh];
    for y in y0..=y1 {
        let src_row = y * w;
        let dst_row = (y - y0 + 1) * bw + 1;
        skel[dst_row..dst_row + (x1 - x0 + 1)].copy_from_slice(&orig_barrier[src_row + x0..=src_row + x1]);
    }
    thin_zhang_suen(bw, bh, &mut skel);
    let endpoints = collect_endpoints(&skel, bw, bh, area.x0 + x0 as i32, area.y0 + y0 as i32);
    if endpoints.len() < 2 {
        return Vec::new();
    }
    pair_and_select_bridges(w, h, area, orig_barrier, &endpoints, gap_r)
}

/// Detects open contour endpoint bridges across `line_surfaces` inside `area` for `opts.gap_radius`.
pub fn detect_endpoint_bridges(line_surfaces: &[&Surface], area: Rect, opts: SmartFillOptions) -> Vec<GapBridge> {
    let Some((w, h)) = check_area(area) else {
        return Vec::new();
    };
    if line_surfaces.is_empty() || opts.gap_radius == 0 {
        return Vec::new();
    }
    let barrier = combined_line_barrier(line_surfaces, area, opts.line_alpha_threshold);
    detect_endpoint_bridges_from_barrier(w, h, area, &barrier, opts.gap_radius)
}

fn rasterize_bridge_supercover(w: usize, h: usize, area: Rect, barrier: &mut [bool], bridge: GapBridge) {
    let mut prev: Option<[i32; 2]> = None;
    let mut mark = |p: [i32; 2]| {
        if area.contains(p[0], p[1]) {
            let lx = (p[0] - area.x0) as usize;
            let ly = (p[1] - area.y0) as usize;
            if lx < w && ly < h {
                barrier[ly * w + lx] = true;
            }
        }
    };
    for p in bresenham_points(bridge.a, bridge.b) {
        if let Some(q) = prev
            && p[0] != q[0]
            && p[1] != q[1]
        {
            mark([p[0], q[1]]);
        }
        mark(p);
        prev = Some(p);
    }
}

fn morphological_close_1px(w: usize, h: usize, barrier: &[bool]) -> Vec<bool> {
    let dilated = dilate_square(w, h, barrier, 1);
    let mut out = barrier.to_vec();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if out[idx] || !dilated[idx] {
                continue;
            }
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut all_set = true;
            for ny in y0..=y1 {
                let row = ny * w;
                if dilated[row + x0..=row + x1].iter().any(|&v| !v) {
                    all_set = false;
                    break;
                }
            }
            if all_set {
                out[idx] = true;
            }
        }
    }
    out
}

fn build_bridged_barrier(w: usize, h: usize, area: Rect, orig_barrier: &[bool], gap_radius: u32) -> Vec<bool> {
    let gap_r = gap_radius.min(MAX_GAP_RADIUS);
    if gap_r == 0 {
        return orig_barrier.to_vec();
    }
    let bridges = detect_endpoint_bridges_from_barrier(w, h, area, orig_barrier, gap_r);
    let mut bridged = orig_barrier.to_vec();
    for b in bridges {
        rasterize_bridge_supercover(w, h, area, &mut bridged, b);
    }
    if gap_r >= 2 {
        morphological_close_1px(w, h, &bridged)
    } else {
        bridged
    }
}

fn finalize_area_scale(w: usize, h: usize, mut filled: Vec<bool>, area_scale: usize) -> (Vec<bool>, usize) {
    if area_scale > 0 {
        filled = dilate_square(w, h, &filled, area_scale);
    }
    let count = filled.iter().filter(|&&v| v).count();
    (filled, count)
}

/// Computes a flood-fill mask from `(seed_x, seed_y)` over a precomputed `orig_barrier`,
/// applying Endpoint Bridging + balanced 1px closing and area scaling under anti-aliased strokes.
pub fn smart_bucket_mask_with_barrier(
    orig_barrier: &[bool],
    area: Rect,
    seed_x: i32,
    seed_y: i32,
    opts: SmartFillOptions,
) -> SmartFillResult {
    let Some((w, h)) = check_area(area) else {
        return SmartFillResult::empty(area);
    };
    if !area.contains(seed_x, seed_y) || orig_barrier.len() != w * h {
        return SmartFillResult::empty(area);
    }
    let sx = (seed_x - area.x0) as usize;
    let sy = (seed_y - area.y0) as usize;
    let seed_idx = sy * w + sx;
    if orig_barrier[seed_idx] {
        return SmartFillResult::empty(area);
    }
    let gap_r = opts.gap_radius.min(MAX_GAP_RADIUS);
    let area_scale = opts.area_scale.min(MAX_AREA_SCALE) as usize;

    let mut active_barrier = build_bridged_barrier(w, h, area, orig_barrier, gap_r);
    if active_barrier[seed_idx] {
        active_barrier = orig_barrier.to_vec();
    }

    let (raw_filled, touched_border) = flood_from_seeds(w, h, &active_barrier, &[seed_idx]);
    let (mask, pixel_count) = finalize_area_scale(w, h, raw_filled, area_scale);
    SmartFillResult { area, mask, pixel_count, touched_border }
}

/// Computes a flood-fill mask from `(seed_x, seed_y)` respecting `line_surface` (or `target_surface`
/// when no line layer exists), closing narrow lineart gaps via Endpoint Bridging and expanding under anti-aliased edges.
pub fn smart_bucket_mask(
    line_surface: Option<&Surface>,
    target_surface: &Surface,
    area: Rect,
    seed_x: i32,
    seed_y: i32,
    opts: SmartFillOptions,
) -> SmartFillResult {
    let Some((w, _h)) = check_area(area) else {
        return SmartFillResult::empty(area);
    };
    if !area.contains(seed_x, seed_y) {
        return SmartFillResult::empty(area);
    }
    let sx = (seed_x - area.x0) as usize;
    let sy = (seed_y - area.y0) as usize;
    let seed_idx = sy * w + sx;
    let orig_barrier = match line_surface {
        Some(line) => line_barrier(line, area, opts.line_alpha_threshold),
        None => same_color_barrier(target_surface, area, seed_idx, opts.tolerance),
    };
    smart_bucket_mask_with_barrier(&orig_barrier, area, seed_x, seed_y, opts)
}

/// Rasterizes a freehand lasso polygon over `area` with no lineart restriction.
pub fn polygon_mask(area: Rect, lasso_pts: &[[f64; 2]]) -> SmartFillResult {
    let Some((w, h)) = check_area(area) else {
        return SmartFillResult::empty(area);
    };
    let mask = rasterize_polygon(w, h, area, lasso_pts);
    let pixel_count = mask.iter().filter(|&&v| v).count();
    SmartFillResult { area, mask, pixel_count, touched_border: false }
}

fn rasterize_polygon(w: usize, h: usize, area: Rect, pts: &[[f64; 2]]) -> Vec<bool> {
    let mut inside = vec![false; w * h];
    if pts.len() < 3 {
        return inside;
    }
    for row in 0..h {
        let py = f64::from(area.y0) + row as f64 + 0.5;
        let mut xs = Vec::new();
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            if !a[0].is_finite() || !a[1].is_finite() || !b[0].is_finite() || !b[1].is_finite() {
                continue;
            }
            if (a[1] <= py && b[1] > py) || (b[1] <= py && a[1] > py) {
                let t = (py - a[1]) / (b[1] - a[1]);
                xs.push(a[0] + t * (b[0] - a[0]));
            }
        }
        xs.sort_by(|x, y| x.total_cmp(y));
        for &[x0f, x1f] in xs.as_chunks::<2>().0 {
            let x0 = (x0f - f64::from(area.x0)).ceil().max(0.0) as usize;
            let x1 = (x1f - f64::from(area.x0)).floor().min((w.saturating_sub(1)) as f64) as usize;
            if x0 <= x1 {
                for col in x0..=x1 {
                    if let Some(slot) = inside.get_mut(row * w + col) {
                        *slot = true;
                    }
                }
            }
        }
    }
    inside
}

/// Fills every closed interior region enclosed inside a freehand lasso loop against `line_surfaces`.
pub fn enclose_and_fill_mask_from_surfaces(
    line_surfaces: &[&Surface],
    area: Rect,
    lasso_pts: &[[f64; 2]],
    opts: SmartFillOptions,
    fill_tiny_gaps: bool,
) -> SmartFillResult {
    let Some((w, h)) = check_area(area) else {
        return SmartFillResult::empty(area);
    };
    let inside = rasterize_polygon(w, h, area, lasso_pts);
    let orig_barrier = combined_line_barrier(line_surfaces, area, opts.line_alpha_threshold);
    let gap_r = opts.gap_radius.min(MAX_GAP_RADIUS);
    let area_scale = opts.area_scale.min(MAX_AREA_SCALE) as usize;
    let barrier = build_bridged_barrier(w, h, area, &orig_barrier, gap_r);

    let n = w * h;
    let mut ext_seeds = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !barrier[idx] && (!inside[idx] || x == 0 || x + 1 == w || y == 0 || y + 1 == h) {
                ext_seeds.push(idx);
            }
        }
    }
    let (exterior, _) = flood_from_seeds(w, h, &barrier, &ext_seeds);
    let mut raw_filled = vec![false; n];
    for i in 0..n {
        if inside[i] && !barrier[i] && !exterior[i] {
            raw_filled[i] = true;
        }
    }
    if fill_tiny_gaps {
        let filled_tiny = fill_small_interior_pockets(w, h, &orig_barrier, &inside, &raw_filled);
        for (dst, add) in raw_filled.iter_mut().zip(filled_tiny) {
            *dst |= add;
        }
    }
    let (mask, pixel_count) = finalize_area_scale(w, h, raw_filled, area_scale);
    SmartFillResult { area, mask, pixel_count, touched_border: false }
}

/// Fills every closed interior region enclosed inside a freehand lasso loop against `line_surface`.
pub fn enclose_and_fill_mask(
    line_surface: &Surface,
    area: Rect,
    lasso_pts: &[[f64; 2]],
    opts: SmartFillOptions,
    fill_tiny_gaps: bool,
) -> SmartFillResult {
    enclose_and_fill_mask_from_surfaces(&[line_surface], area, lasso_pts, opts, fill_tiny_gaps)
}

fn fill_small_interior_pockets(w: usize, h: usize, barrier: &[bool], inside: &[bool], already: &[bool]) -> Vec<bool> {
    let n = w * h;
    let mut visited = vec![false; n];
    let mut extra = vec![false; n];
    let mut queue = VecDeque::new();
    for start in 0..n {
        if visited[start] || !inside[start] || barrier[start] || already[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut comp = Vec::new();
        let mut touches_edge = false;
        while let Some(idx) = queue.pop_front() {
            comp.push(idx);
            let (x, y) = (idx % w, idx / w);
            if x == 0 || x + 1 == w || y == 0 || y + 1 == h {
                touches_edge = true;
            }
            for nb in [
                (x > 0).then(|| idx - 1),
                (x + 1 < w).then(|| idx + 1),
                (y > 0).then(|| idx - w),
                (y + 1 < h).then(|| idx + w),
            ]
            .into_iter()
            .flatten()
            {
                if inside[nb] && !barrier[nb] && !visited[nb] {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
        }
        if !touches_edge && comp.len() <= 64 {
            for idx in comp {
                extra[idx] = true;
            }
        }
    }
    extra
}

/// Writes `rgba` into every `true` pixel of `mask` inside `area` on `target`, returning written count.
pub fn write_mask_to_surface(target: &mut Surface, area: Rect, mask: &[bool], rgba: [f32; 4]) -> usize {
    let Some((w, _h)) = check_area(area) else {
        return 0;
    };
    let encoded = from_rgba(&target.format(), rgba);
    let mut written = 0usize;
    for (idx, &set) in mask.iter().enumerate() {
        if set {
            let x = area.x0 + (idx % w) as i32;
            let y = area.y0 + (idx / w) as i32;
            target.write_pixel(x, y, &encoded);
            written += 1;
        }
    }
    written
}

/// Extracts up to `max_swatches` dominant opaque non-black colors from `surface` for quick re-use.
pub fn extract_dominant_swatches(surface: &Surface, area: Rect, max_swatches: usize) -> Vec<[u8; 3]> {
    let Some((w, h)) = check_area(area) else {
        return Vec::new();
    };
    let cap = max_swatches.clamp(1, 16);
    let total = w * h;
    let stride = (total / MAX_SWATCH_SAMPLES).max(1);
    let pixels = rgba_pixels(surface, area);
    let mut counts: HashMap<u32, (usize, u64, u64, u64)> = HashMap::new();

    for px in pixels.into_iter().step_by(stride) {
        if px[3] < 0.7 {
            continue;
        }
        // Ignore dark lineart ink so extracted character swatches reflect actual fills.
        if px[0] < 0.08 && px[1] < 0.08 && px[2] < 0.08 {
            continue;
        }
        let r = (px[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (px[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (px[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        let key = ((u32::from(r >> 3)) << 10) | ((u32::from(g >> 3)) << 5) | u32::from(b >> 3);
        let entry = counts.entry(key).or_insert((0, 0, 0, 0));
        entry.0 += 1;
        entry.1 += u64::from(r);
        entry.2 += u64::from(g);
        entry.3 += u64::from(b);
    }

    let mut ranked: Vec<(usize, [u8; 3])> = counts
        .into_values()
        .map(|(n, sr, sg, sb)| (n, [(sr / n as u64) as u8, (sg / n as u64) as u8, (sb / n as u64) as u8]))
        .collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.0));

    let mut out: Vec<[u8; 3]> = Vec::with_capacity(cap);
    for (_, rgb) in ranked {
        let too_close = out.iter().any(|e| {
            let dr = i32::from(e[0]) - i32::from(rgb[0]);
            let dg = i32::from(e[1]) - i32::from(rgb[1]);
            let db = i32::from(e[2]) - i32::from(rgb[2]);
            dr * dr + dg * dg + db * db < 26 * 26
        });
        if !too_close {
            out.push(rgb);
            if out.len() >= cap {
                break;
            }
        }
    }
    out
}

/// Computes Rec.709 luminance for normalized linear/sRGB `[r, g, b, a]` pixels.
#[inline]
pub fn pixel_luma(rgba: [f32; 4]) -> f32 {
    0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
}

/// Returns `true` when a pixel represents unfilled paper (transparent or opaque bright white).
#[inline]
pub fn is_paper_pixel(rgba: [f32; 4], alpha_thresh: f32, paper_luma_thresh: f32) -> bool {
    rgba[3] < alpha_thresh || (paper_luma_thresh < 1.0 && pixel_luma(rgba) > paper_luma_thresh)
}

fn border_is_opaque_paper(pixels: &[[f32; 4]], w: usize, h: usize, alpha_thresh: f32, paper_luma_thresh: f32) -> bool {
    if w == 0 || h == 0 || paper_luma_thresh >= 1.0 {
        return false;
    }
    let mut sampled = 0usize;
    let mut paper_like = 0usize;
    let step_x = (w / 32).max(1);
    let step_y = (h / 32).max(1);
    for x in (0..w).step_by(step_x) {
        for y in [0, h - 1] {
            let p = pixels[y * w + x];
            sampled += 1;
            if p[3] >= alpha_thresh && pixel_luma(p) > paper_luma_thresh {
                paper_like += 1;
            }
        }
    }
    for y in (0..h).step_by(step_y) {
        for x in [0, w - 1] {
            let p = pixels[y * w + x];
            sampled += 1;
            if p[3] >= alpha_thresh && pixel_luma(p) > paper_luma_thresh {
                paper_like += 1;
            }
        }
    }
    sampled > 0 && paper_like * 2 >= sampled
}

fn filter_small_gap_components(w: usize, h: usize, raw: Vec<bool>, min_component_px: usize) -> Vec<bool> {
    if min_component_px <= 1 {
        return raw;
    }
    let n = w * h;
    let mut visited = vec![false; n];
    let mut out = vec![false; n];
    let mut q = VecDeque::new();
    let mut comp = Vec::new();
    for start in 0..n {
        if !raw[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        q.push_back(start);
        comp.clear();
        while let Some(idx) = q.pop_front() {
            comp.push(idx);
            let x = idx % w;
            let y = idx / w;
            let nbs = [
                (x > 0).then(|| idx - 1),
                (x + 1 < w).then(|| idx + 1),
                (y > 0).then(|| idx - w),
                (y + 1 < h).then(|| idx + w),
            ];
            for nb in nbs.into_iter().flatten() {
                if raw[nb] && !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        if comp.len() >= min_component_px {
            for &idx in &comp {
                out[idx] = true;
            }
        }
    }
    out
}

/// Detects enclosed unfilled gaps on a precomputed `solid` occupancy grid (`true` = inked/filled).
pub fn detect_unfilled_gaps_grid(w: usize, h: usize, solid: &[bool], min_component_px: usize) -> Vec<bool> {
    let n = w.saturating_mul(h);
    if n == 0 || solid.len() != n {
        return Vec::new();
    }
    let mut edge_seeds = Vec::new();
    for x in 0..w {
        if !solid[x] {
            edge_seeds.push(x);
        }
        let bot = (h - 1) * w + x;
        if !solid[bot] {
            edge_seeds.push(bot);
        }
    }
    for y in 0..h {
        let left = y * w;
        if !solid[left] {
            edge_seeds.push(left);
        }
        let right = left + (w - 1);
        if !solid[right] {
            edge_seeds.push(right);
        }
    }
    let (exterior, _) = flood_from_seeds(w, h, solid, &edge_seeds);
    let raw: Vec<bool> = (0..n).map(|i| !solid[i] && !exterior[i]).collect();
    filter_small_gap_components(w, h, raw, min_component_px)
}

/// Detects enclosed unfilled gaps inside `line_surface` using alpha + paper luminance thresholds.
pub fn detect_unfilled_gaps_with_threshold(
    color_surface: Option<&Surface>,
    line_surface: &Surface,
    area: Rect,
    alpha_thresh: f32,
    paper_luma_thresh: f32,
    min_component_px: usize,
) -> Vec<bool> {
    let Some((w, h)) = check_area(area) else {
        return Vec::new();
    };
    let line_px = rgba_pixels(line_surface, area);
    let mut solid: Vec<bool> = line_px
        .into_iter()
        .map(|c| !is_paper_pixel(c, alpha_thresh, paper_luma_thresh))
        .collect();
    if let Some(color) = color_surface {
        let color_px = rgba_pixels(color, area);
        let white_is_paper = border_is_opaque_paper(&color_px, w, h, alpha_thresh, paper_luma_thresh);
        for (slot, c) in solid.iter_mut().zip(color_px) {
            let filled = if white_is_paper {
                !is_paper_pixel(c, alpha_thresh, paper_luma_thresh)
            } else {
                c[3] >= alpha_thresh
            };
            if filled {
                *slot = true;
            }
        }
    }
    detect_unfilled_gaps_grid(w, h, &solid, min_component_px)
}

/// Detects enclosed unfilled transparent pockets inside `line_surface` for Black-Light inspection.
pub fn detect_unfilled_gaps(color_surface: Option<&Surface>, line_surface: &Surface, area: Rect) -> Vec<bool> {
    detect_unfilled_gaps_with_threshold(color_surface, line_surface, area, 0.15, 1.0, 1)
}

/// Compact geometric & pixel signature of a filled cel region for consecutive-frame matching.
#[derive(Clone, Debug, PartialEq)]
pub struct RegionSignature {
    pub area: usize,
    /// Inclusive bounding box `[x0, y0, x1, y1]` in document coordinates.
    pub bbox: [i32; 4],
    pub centroid: [f32; 2],
    pub mask_rect: Rect,
    pub compact_mask: Vec<bool>,
}

/// Outcome of matching a previous frame's `RegionSignature` in the next frame's lineart barrier.
#[derive(Clone, Debug)]
pub struct RegionMatchResult {
    pub seed: Option<[i32; 2]>,
    pub signature: Option<RegionSignature>,
    pub full_mask: Vec<bool>,
    pub score: f32,
    pub touched_border: bool,
    pub matched: bool,
}

/// Extracts a compact `RegionSignature` from a canvas-sized boolean `mask` over `area`.
pub fn extract_region_signature(area: Rect, mask: &[bool]) -> Option<RegionSignature> {
    let (w, h) = check_area(area)?;
    if mask.len() != w * h {
        return None;
    }
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    let mut area_px = 0usize;
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if mask[row + x] {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
                area_px += 1;
                sx += (area.x0 + x as i32) as f64;
                sy += (area.y0 + y as i32) as f64;
            }
        }
    }
    if area_px == 0 {
        return None;
    }
    let mw = x1 - x0 + 1;
    let mh = y1 - y0 + 1;
    let mut compact_mask = Vec::with_capacity(mw * mh);
    for y in y0..=y1 {
        let row = y * w;
        compact_mask.extend_from_slice(&mask[row + x0..=row + x1]);
    }
    let mask_rect = Rect::new(area.x0 + x0 as i32, area.y0 + y0 as i32, area.x0 + x1 as i32 + 1, area.y0 + y1 as i32 + 1);
    Some(RegionSignature {
        area: area_px,
        bbox: [mask_rect.x0, mask_rect.y0, mask_rect.x1 - 1, mask_rect.y1 - 1],
        centroid: [(sx / area_px as f64) as f32, (sy / area_px as f64) as f32],
        mask_rect,
        compact_mask,
    })
}

/// Computes exact pixel IoU between `prev` and a candidate full-canvas mask over `area`.
pub fn mask_iou_with_signature(prev: &RegionSignature, area: Rect, cand_mask: &[bool], cand_bbox: [i32; 4], cand_area: usize) -> f32 {
    if prev.area == 0 || cand_area == 0 {
        return 0.0;
    }
    let ix0 = prev.bbox[0].max(cand_bbox[0]);
    let iy0 = prev.bbox[1].max(cand_bbox[1]);
    let ix1 = prev.bbox[2].min(cand_bbox[2]);
    let iy1 = prev.bbox[3].min(cand_bbox[3]);
    if ix0 > ix1 || iy0 > iy1 {
        return 0.0;
    }
    let w = area.width() as usize;
    let pw = prev.mask_rect.width() as usize;
    let mut inter = 0usize;
    for y in iy0..=iy1 {
        let py = (y - prev.mask_rect.y0) as usize;
        let cy = (y - area.y0) as usize;
        for x in ix0..=ix1 {
            let px = (x - prev.mask_rect.x0) as usize;
            let cx = (x - area.x0) as usize;
            if prev.compact_mask[py * pw + px] && cand_mask[cy * w + cx] {
                inter += 1;
            }
        }
    }
    let union = prev.area + cand_area - inter;
    if union == 0 { 0.0 } else { inter as f32 / union as f32 }
}

/// Writes `sig`'s compact mask pixels into `target`.
pub fn write_signature_to_surface(target: &mut Surface, sig: &RegionSignature, rgba: [f32; 4]) -> usize {
    write_mask_to_surface(target, sig.mask_rect, &sig.compact_mask, rgba)
}

fn rect_iou(a: [i32; 4], b: [i32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    if ix0 > ix1 || iy0 > iy1 {
        return 0.0;
    }
    let inter = f64::from(ix1 - ix0 + 1) * f64::from(iy1 - iy0 + 1);
    let area_a = f64::from(a[2] - a[0] + 1) * f64::from(a[3] - a[1] + 1);
    let area_b = f64::from(b[2] - b[0] + 1) * f64::from(b[3] - b[1] + 1);
    let union = area_a + area_b - inter;
    if union <= 0.0 { 0.0 } else { (inter / union) as f32 }
}

fn sig_iou_with_indices(prev: &RegionSignature, w: usize, area: Rect, indices: &[usize], cand_area: usize) -> f32 {
    if prev.area == 0 || cand_area == 0 {
        return 0.0;
    }
    let pw = prev.mask_rect.width() as usize;
    let mut inter = 0usize;
    for &idx in indices {
        let gx = area.x0 + (idx % w) as i32;
        let gy = area.y0 + (idx / w) as i32;
        if prev.mask_rect.contains(gx, gy) {
            let px = (gx - prev.mask_rect.x0) as usize;
            let py = (gy - prev.mask_rect.y0) as usize;
            if prev.compact_mask[py * pw + px] {
                inter += 1;
            }
        }
    }
    let union = prev.area + cand_area - inter;
    if union == 0 { 0.0 } else { inter as f32 / union as f32 }
}

struct CandRegion {
    indices: Vec<usize>,
    bbox: [i32; 4],
    seed: [i32; 2],
    score: f32,
}

fn score_candidate_region(
    prev: &RegionSignature,
    cand_area: usize,
    cand_bbox: [i32; 4],
    cand_centroid: [f32; 2],
    iou: f32,
    max_dist: f32,
) -> Option<f32> {
    let min_a = prev.area.min(cand_area) as f32;
    let max_a = prev.area.max(cand_area) as f32;
    let area_ratio = if max_a > 0.0 { min_a / max_a } else { 0.0 };
    if prev.area >= 32 && area_ratio < 0.12 {
        return None;
    }
    let bbox_iou = rect_iou(prev.bbox, cand_bbox);
    let dist = (cand_centroid[0] - prev.centroid[0]).hypot(cand_centroid[1] - prev.centroid[1]);
    let dist_score = (1.0 - dist / max_dist.max(1.0)).clamp(0.0, 1.0);
    let pw = (prev.bbox[2] - prev.bbox[0] + 1).max(1) as f32;
    let ph = (prev.bbox[3] - prev.bbox[1] + 1).max(1) as f32;
    let cw = (cand_bbox[2] - cand_bbox[0] + 1).max(1) as f32;
    let ch = (cand_bbox[3] - cand_bbox[1] + 1).max(1) as f32;
    let p_asp = pw / ph;
    let c_asp = cw / ch;
    let aspect_sim = p_asp.min(c_asp) / p_asp.max(c_asp);

    let score = if iou > 0.0 {
        0.45 * iou + 0.25 * area_ratio + 0.15 * bbox_iou + 0.15 * dist_score
    } else {
        (0.45 * area_ratio + 0.35 * dist_score + 0.20 * aspect_sim) * 0.80
    };
    (score >= 0.30).then_some(score)
}

fn flood_component_at(w: usize, h: usize, area: Rect, barrier: &[bool], visited: &mut [bool], start: usize, q: &mut VecDeque<usize>) -> (Vec<usize>, bool, [i32; 4], [f32; 2]) {
    let mut comp = Vec::new();
    let mut touched_border = false;
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    let (mut sx, mut sy) = (0.0f64, 0.0f64);
    visited[start] = true;
    q.push_back(start);
    while let Some(idx) = q.pop_front() {
        comp.push(idx);
        let lx = idx % w;
        let ly = idx / w;
        if lx == 0 || lx + 1 == w || ly == 0 || ly + 1 == h {
            touched_border = true;
        }
        let gx = area.x0 + lx as i32;
        let gy = area.y0 + ly as i32;
        x0 = x0.min(gx);
        y0 = y0.min(gy);
        x1 = x1.max(gx);
        y1 = y1.max(gy);
        sx += f64::from(gx);
        sy += f64::from(gy);
        let nbs = [
            (lx > 0).then(|| idx - 1),
            (lx + 1 < w).then(|| idx + 1),
            (ly > 0).then(|| idx - w),
            (ly + 1 < h).then(|| idx + w),
        ];
        for nb in nbs.into_iter().flatten() {
            if !barrier[nb] && !visited[nb] {
                visited[nb] = true;
                q.push_back(nb);
            }
        }
    }
    let n = comp.len().max(1) as f64;
    (comp, touched_border, [x0, y0, x1, y1], [(sx / n) as f32, (sy / n) as f32])
}

fn pick_interior_seed(w: usize, area: Rect, indices: &[usize], centroid: [f32; 2]) -> [i32; 2] {
    let mut best = [area.x0, area.y0];
    let mut best_d2 = f32::MAX;
    for &idx in indices {
        let gx = area.x0 + (idx % w) as i32;
        let gy = area.y0 + (idx / w) as i32;
        let dx = gx as f32 - centroid[0];
        let dy = gy as f32 - centroid[1];
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best = [gx, gy];
        }
    }
    best
}

fn build_compact_signature(area: Rect, indices: &[usize], bbox: [i32; 4], area_scale: usize) -> Option<RegionSignature> {
    let pad = area_scale as i32;
    let rx0 = (bbox[0] - pad).max(area.x0);
    let ry0 = (bbox[1] - pad).max(area.y0);
    let rx1 = (bbox[2] + 1 + pad).min(area.x1);
    let ry1 = (bbox[3] + 1 + pad).min(area.y1);
    let sub = Rect::new(rx0, ry0, rx1, ry1);
    let (sw, sh) = check_area(sub)?;
    let w = area.width() as usize;
    let mut mask = vec![false; sw * sh];
    for &idx in indices {
        let gx = area.x0 + (idx % w) as i32;
        let gy = area.y0 + (idx / w) as i32;
        if sub.contains(gx, gy) {
            let sx = (gx - sub.x0) as usize;
            let sy = (gy - sub.y0) as usize;
            mask[sy * sw + sx] = true;
        }
    }
    let (scaled, _) = finalize_area_scale(sw, sh, mask, area_scale);
    extract_region_signature(sub, &scaled)
}

fn search_roi(area: Rect, prev: &RegionSignature, predicted_seed: [i32; 2]) -> (usize, usize, usize, usize) {
    let prev_w = (prev.bbox[2] - prev.bbox[0] + 1).max(1);
    let prev_h = (prev.bbox[3] - prev.bbox[1] + 1).max(1);
    let margin = (prev_w.max(prev_h) * 3 / 4).clamp(24, 180);
    let gx0 = (prev.bbox[0] - margin).min(predicted_seed[0] - 24).max(area.x0);
    let gy0 = (prev.bbox[1] - margin).min(predicted_seed[1] - 24).max(area.y0);
    let gx1 = (prev.bbox[2] + margin).max(predicted_seed[0] + 24).min(area.x1 - 1);
    let gy1 = (prev.bbox[3] + margin).max(predicted_seed[1] + 24).min(area.y1 - 1);
    (
        (gx0 - area.x0) as usize,
        (gy0 - area.y0) as usize,
        (gx1 - area.x0) as usize,
        (gy1 - area.y0) as usize,
    )
}

/// Matches the region most consistent with `prev` (Area + BBox + IoU) inside a precomputed barrier.
pub fn match_region_in_barrier(
    orig_barrier: &[bool],
    area: Rect,
    prev: &RegionSignature,
    predicted_seed: [i32; 2],
    opts: SmartFillOptions,
) -> RegionMatchResult {
    let empty = RegionMatchResult { seed: None, signature: None, full_mask: Vec::new(), score: 0.0, touched_border: false, matched: false };
    let Some((w, h)) = check_area(area) else {
        return empty;
    };
    if orig_barrier.len() != w * h || prev.area == 0 {
        return empty;
    }
    let gap_r = opts.gap_radius.min(MAX_GAP_RADIUS);
    let area_scale = opts.area_scale.min(MAX_AREA_SCALE) as usize;
    let barrier = build_bridged_barrier(w, h, area, orig_barrier, gap_r);
    let (rx0, ry0, rx1, ry1) = search_roi(area, prev, predicted_seed);
    let max_dist = ((rx1 - rx0 + 1) as f32).hypot((ry1 - ry0 + 1) as f32).max(32.0);
    let min_noise = if prev.area < 16 { 1 } else { 4 };

    let mut visited = vec![false; w * h];
    let mut q = VecDeque::new();
    let mut best: Option<CandRegion> = None;
    let mut seed_leaked = false;

    let mut try_start = |start: usize, is_pred: bool| {
        if barrier[start] || visited[start] {
            return;
        }
        let (comp, touched_border, bbox, centroid) = flood_component_at(w, h, area, &barrier, &mut visited, start, &mut q);
        if touched_border {
            if is_pred {
                seed_leaked = true;
            }
            return;
        }
        if comp.len() < min_noise {
            return;
        }
        let iou = sig_iou_with_indices(prev, w, area, &comp, comp.len());
        let Some(score) = score_candidate_region(prev, comp.len(), bbox, centroid, iou, max_dist) else {
            return;
        };
        if best.as_ref().is_none_or(|b| score > b.score) {
            let seed = pick_interior_seed(w, area, &comp, centroid);
            best = Some(CandRegion { indices: comp, bbox, seed, score });
        }
    };

    if area.contains(predicted_seed[0], predicted_seed[1]) {
        let sx = (predicted_seed[0] - area.x0) as usize;
        let sy = (predicted_seed[1] - area.y0) as usize;
        try_start(sy * w + sx, true);
    }
    for y in ry0..=ry1 {
        let row = y * w;
        for x in rx0..=rx1 {
            try_start(row + x, false);
        }
    }

    let Some(win) = best else {
        return RegionMatchResult { touched_border: seed_leaked, ..empty };
    };
    let sig = build_compact_signature(area, &win.indices, win.bbox, area_scale);
    RegionMatchResult {
        seed: Some(win.seed),
        signature: sig,
        full_mask: Vec::new(),
        score: win.score,
        touched_border: false,
        matched: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::PixelFormat;

    fn draw_box_with_gap(w: i32, h: i32, gap_y: Option<i32>) -> Surface {
        let mut s = Surface::new(PixelFormat::RGBA8);
        let black = [0.0f32, 0.0, 0.0, 1.0];
        for x in 4..=12 {
            s.write_pixel(x, 4, &black);
            s.write_pixel(x, 12, &black);
        }
        for y in 4..=12 {
            s.write_pixel(4, y, &black);
            if Some(y) != gap_y {
                s.write_pixel(12, y, &black);
            }
        }
        let _ = (w, h);
        s
    }

    #[test]
    fn smart_bucket_closes_gaps_and_expands_under_lineart() {
        let area = Rect::new(0, 0, 16, 16);
        let line = draw_box_with_gap(16, 16, Some(8));
        let target = Surface::new(PixelFormat::RGBA8);

        let res = smart_bucket_mask(
            Some(&line),
            &target,
            area,
            8,
            8,
            SmartFillOptions { gap_radius: 2, area_scale: 1, ..Default::default() },
        );
        assert!(!res.touched_border, "2px gap should stay sealed inside box");
        assert!(res.pixel_count > 49 && res.pixel_count <= 81, "area scale expands 1px under border");
    }

    #[test]
    fn enclose_and_fill_detects_pockets_and_black_light_finds_unfilled() {
        let area = Rect::new(0, 0, 16, 16);
        let line = draw_box_with_gap(16, 16, None);
        let gaps = detect_unfilled_gaps(None, &line, area);
        assert!(gaps[8 * 16 + 8], "interior of closed lineart must register as unfilled pocket");
        assert!(!gaps[0], "exterior background is not a gap");

        let lasso = [[2.0, 2.0], [14.0, 2.0], [14.0, 14.0], [2.0, 14.0]];
        let enclosed = enclose_and_fill_mask(&line, area, &lasso, SmartFillOptions::default(), true);
        assert!(!enclosed.touched_border);
        assert!(enclosed.mask[8 * 16 + 8]);
    }

    #[test]
    fn extract_dominant_swatches_skips_black_lineart() {
        let area = Rect::new(0, 0, 16, 16);
        let mut s = Surface::new(PixelFormat::RGBA8);
        for y in 0..8 {
            for x in 0..8 {
                s.write_pixel(x, y, &[0.0, 0.0, 0.0, 1.0]);
            }
        }
        for y in 8..16 {
            for x in 8..16 {
                s.write_pixel(x, y, &[1.0, 0.2, 0.1, 1.0]);
            }
        }
        let swatches = extract_dominant_swatches(&s, area, 4);
        assert_eq!(swatches.len(), 1);
        assert!(swatches[0][0] > 230 && swatches[0][1] < 80);
    }

    #[test]
    fn endpoint_bridging_closes_wide_gap_without_choking_small_eye() {
        let area = Rect::new(0, 0, 32, 32);
        let mut line = Surface::new(PixelFormat::RGBA8);
        let black = [0.0f32, 0.0, 0.0, 1.0];
        // Outer contour with a 5px open gap on the right wall (y = 14..=18).
        for x in 4..=28 {
            line.write_pixel(x, 4, &black);
            line.write_pixel(x, 28, &black);
        }
        for y in 4..=28 {
            line.write_pixel(4, y, &black);
            if !(14..=18).contains(&y) {
                line.write_pixel(28, y, &black);
            }
        }
        // Small 4x4 interior eye detail at x=12..=17, y=12..=17 (interior 13..=16).
        for x in 12..=17 {
            line.write_pixel(x, 12, &black);
            line.write_pixel(x, 17, &black);
        }
        for y in 12..=17 {
            line.write_pixel(12, y, &black);
            line.write_pixel(17, y, &black);
        }

        let target = Surface::new(PixelFormat::RGBA8);
        let opts = SmartFillOptions { gap_radius: 4, area_scale: 0, ..Default::default() };

        let bridges = detect_endpoint_bridges(&[&line], area, opts);
        assert!(!bridges.is_empty(), "open gap endpoints must produce a bridge");

        let outer = smart_bucket_mask(Some(&line), &target, area, 8, 8, opts);
        assert!(!outer.touched_border, "endpoint bridge must seal 5px outer contour gap");
        assert!(!outer.mask[14 * 32 + 14], "closed eye interior stays separate from outer fill");

        let eye = smart_bucket_mask(Some(&line), &target, area, 14, 14, SmartFillOptions { gap_radius: 8, area_scale: 0, ..Default::default() });
        assert_eq!(eye.pixel_count, 16, "4x4 small eye detail must remain unchoked even at gap_radius=8");
    }

    #[test]
    fn polygon_mask_fills_freehand_interior_without_lineart() {
        let area = Rect::new(0, 0, 16, 16);
        let lasso = [[3.0, 3.0], [11.0, 3.0], [11.0, 11.0], [3.0, 11.0]];
        let res = polygon_mask(area, &lasso);
        assert_eq!(res.pixel_count, 64);
        assert!(!res.touched_border);
    }

    #[test]
    fn region_matching_tracks_shifted_box_when_linear_seed_misses() {
        let area = Rect::new(0, 0, 48, 48);
        let mut s0 = Surface::new(PixelFormat::RGBA8);
        let mut s1 = Surface::new(PixelFormat::RGBA8);
        let black = [0.0f32, 0.0, 0.0, 1.0];
        for x in 6..=14 {
            s0.write_pixel(x, 6, &black);
            s0.write_pixel(x, 14, &black);
        }
        for y in 6..=14 {
            s0.write_pixel(6, y, &black);
            s0.write_pixel(14, y, &black);
        }
        for x in 16..=24 {
            s1.write_pixel(x, 16, &black);
            s1.write_pixel(x, 24, &black);
        }
        for y in 16..=24 {
            s1.write_pixel(16, y, &black);
            s1.write_pixel(24, y, &black);
        }
        let target = Surface::new(PixelFormat::RGBA8);
        let opts = SmartFillOptions { gap_radius: 1, area_scale: 0, ..Default::default() };
        let m0 = smart_bucket_mask(Some(&s0), &target, area, 10, 10, opts);
        let sig0 = extract_region_signature(area, &m0.mask).unwrap();
        let barrier1 = combined_line_barrier(&[&s1], area, opts.line_alpha_threshold);
        let matched = match_region_in_barrier(&barrier1, area, &sig0, [10, 10], opts);
        assert!(matched.matched);
        let sig1 = matched.signature.unwrap();
        assert_eq!(sig1.area, sig0.area);
        assert!(sig1.centroid[0] > 18.0 && sig1.centroid[1] > 18.0);
    }

    #[test]
    fn black_light_threshold_treats_opaque_white_as_paper_and_filters_speckles() {
        let area = Rect::new(0, 0, 16, 16);
        let mut line = Surface::new(PixelFormat::RGBA8);
        let white = [1.0f32, 1.0, 1.0, 1.0];
        let black = [0.0f32, 0.0, 0.0, 1.0];
        for y in 0..16 {
            for x in 0..16 {
                line.write_pixel(x, y, &white);
            }
        }
        for x in 4..=12 {
            line.write_pixel(x, 4, &black);
            line.write_pixel(x, 12, &black);
        }
        for y in 4..=12 {
            line.write_pixel(4, y, &black);
            line.write_pixel(12, y, &black);
        }
        // 1px isolated hollow speckle outside should be suppressed when min_component_px=2
        line.write_pixel(1, 1, &black);
        line.write_pixel(2, 0, &black);
        line.write_pixel(2, 2, &black);
        line.write_pixel(3, 1, &black);

        let gaps = detect_unfilled_gaps_with_threshold(None, &line, area, 0.15, 0.90, 2);
        assert!(gaps[8 * 16 + 8], "enclosed white interior must register as unfilled gap");
        assert!(!gaps[0], "outer white paper must not register as gap");
        assert!(!gaps[16 + 2], "1px speckle must be suppressed");
    }
}
