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

fn same_color_barrier(target: &Surface, area: Rect, seed_idx: usize, tolerance: f32) -> Vec<bool> {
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

fn finalize_gap_and_scale(
    w: usize,
    h: usize,
    orig_barrier: &[bool],
    mut filled: Vec<bool>,
    gap_r: usize,
    area_scale: usize,
) -> (Vec<bool>, usize) {
    if gap_r > 0 && filled.len() == orig_barrier.len() {
        let relaxed = dilate_square(w, h, &filled, gap_r);
        for (dst, (&r, &b)) in filled.iter_mut().zip(relaxed.iter().zip(orig_barrier.iter())) {
            if r && !b {
                *dst = true;
            }
        }
    }
    if area_scale > 0 {
        filled = dilate_square(w, h, &filled, area_scale);
    }
    let count = filled.iter().filter(|&&v| v).count();
    (filled, count)
}

/// Computes a flood-fill mask from `(seed_x, seed_y)` respecting `line_surface` (or `target_surface`
/// when no line layer exists), closing narrow lineart gaps and expanding under anti-aliased edges.
pub fn smart_bucket_mask(
    line_surface: Option<&Surface>,
    target_surface: &Surface,
    area: Rect,
    seed_x: i32,
    seed_y: i32,
    opts: SmartFillOptions,
) -> SmartFillResult {
    let Some((w, h)) = check_area(area) else {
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
    if orig_barrier.get(seed_idx).copied().unwrap_or(true) {
        return SmartFillResult::empty(area);
    }
    let gap_r = opts.gap_radius.min(MAX_GAP_RADIUS) as usize;
    let area_scale = opts.area_scale.min(MAX_AREA_SCALE) as usize;

    let mut active_barrier = if gap_r > 0 { dilate_square(w, h, &orig_barrier, gap_r) } else { orig_barrier.clone() };
    let mut used_gap = gap_r;
    if active_barrier.get(seed_idx).copied().unwrap_or(true) {
        active_barrier = orig_barrier.clone();
        used_gap = 0;
    }

    let (raw_filled, touched_border) = flood_from_seeds(w, h, &active_barrier, &[seed_idx]);
    let (mask, pixel_count) = finalize_gap_and_scale(w, h, &orig_barrier, raw_filled, used_gap, area_scale);
    SmartFillResult { area, mask, pixel_count, touched_border }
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

/// Fills every closed interior region enclosed inside a freehand lasso loop against `line_surface`.
pub fn enclose_and_fill_mask(
    line_surface: &Surface,
    area: Rect,
    lasso_pts: &[[f64; 2]],
    opts: SmartFillOptions,
    fill_tiny_gaps: bool,
) -> SmartFillResult {
    let Some((w, h)) = check_area(area) else {
        return SmartFillResult::empty(area);
    };
    let inside = rasterize_polygon(w, h, area, lasso_pts);
    let orig_barrier = line_barrier(line_surface, area, opts.line_alpha_threshold);
    let gap_r = opts.gap_radius.min(MAX_GAP_RADIUS) as usize;
    let area_scale = opts.area_scale.min(MAX_AREA_SCALE) as usize;
    let barrier = if gap_r > 0 { dilate_square(w, h, &orig_barrier, gap_r) } else { orig_barrier.clone() };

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
    let (mask, pixel_count) = finalize_gap_and_scale(w, h, &orig_barrier, raw_filled, gap_r, area_scale);
    SmartFillResult { area, mask, pixel_count, touched_border: false }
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

/// Detects enclosed unfilled transparent pockets inside `line_surface` for Black-Light inspection.
pub fn detect_unfilled_gaps(color_surface: Option<&Surface>, line_surface: &Surface, area: Rect) -> Vec<bool> {
    let Some((w, h)) = check_area(area) else {
        return Vec::new();
    };
    let line_px = rgba_pixels(line_surface, area);
    let mut solid: Vec<bool> = line_px.into_iter().map(|c| c[3] >= 0.15).collect();
    if let Some(color) = color_surface {
        for (slot, c) in solid.iter_mut().zip(rgba_pixels(color, area)) {
            if c[3] >= 0.15 {
                *slot = true;
            }
        }
    }
    let n = w * h;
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
    let (exterior, _) = flood_from_seeds(w, h, &solid, &edge_seeds);
    (0..n).map(|i| !solid[i] && !exterior[i]).collect()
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
}
