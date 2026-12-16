//! Paint helpers: Paint Bucket and Gradient tool.

use photocraft_algo::paint::{FillMode, GradientShape, bucket_fill_inks, bucket_fill_region_inks, paint_gradient};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, blend_from_str};
use crate::presets::gradients;
use crate::{EngineError, Result, Session};

fn f(p: &Value, k: &str, d: f32) -> f32 {
    p.get(k).and_then(Value::as_f64).map_or(d, |v| v as f32)
}
fn b(p: &Value, k: &str, d: bool) -> bool {
    p.get(k).and_then(Value::as_bool).unwrap_or(d)
}
fn color(v: Option<&Value>, d: [f32; 4]) -> [f32; 4] {
    match v {
        Some(Value::Array(a)) if a.len() >= 3 => {
            let c: Vec<f32> = a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
            [c[0], c[1], c[2], c.get(3).copied().unwrap_or(1.0)]
        }
        Some(Value::String(h)) => {
            let h = h.trim_start_matches('#');
            let c = |i: usize| h.get(i..i + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).map(|v| f32::from(v) / 255.0);
            match (c(0), c(2), c(4)) {
                (Some(r), Some(g), Some(b)) => [r, g, b, c(6).unwrap_or(1.0)],
                _ => d,
            }
        }
        _ => d,
    }
}
fn point(p: &Value, k: &str) -> Option<(f32, f32)> {
    let a = p.get(k)?.as_array()?;
    Some((a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32))
}

/// `opacity` (1..100 %) as a coverage in 0.01..=1, clamped like the Magic Eraser's: a value
/// above 1 would overshoot the blend (#4167).
fn opacity(p: &Value, cmd: &str) -> Result<f32> {
    Ok(crate::eraser_cmds::number(p, cmd, "opacity", 100.0, 1.0..=100.0)? as f32 / 100.0)
}

/// The Paint Bucket's `mode`: a blend mode (not Pass Through, a group's) or `clear`.
fn fill_mode(p: &Value) -> Result<FillMode> {
    let bad = |msg: String| EngineError::BadParams { cmd: "paint.bucket".into(), msg };
    match p.get("mode") {
        None | Some(Value::Null) => Ok(FillMode::Blend(photocraft_color::BlendMode::Normal)),
        Some(Value::String(m)) if m.eq_ignore_ascii_case("clear") => Ok(FillMode::Clear),
        Some(Value::String(m)) => blend_from_str(m)
            .filter(|m| *m != photocraft_color::BlendMode::PassThrough)
            .map(FillMode::Blend)
            .ok_or_else(|| bad(format!("unknown blend mode `{m}`"))),
        Some(v) => Err(bad(format!("`mode` must be a blend mode name or `clear`, not {v}"))),
    }
}

/// The reference's alert for a Paint Bucket click in a Bitmap document (#12536).
pub const BITMAP_REFUSAL: &str = "Could not use the paint bucket because it does not work with Bitmap images (convert image to Grayscale mode to edit).";

/// Maximum pixel area for rest-pose flood-fill on a transformed layer.
const MAX_MOTION_BUCKET_PIXELS: u64 = 16_777_216;

fn rect_within_bucket_cap(r: photocraft_geom::Rect) -> bool {
    u64::from(r.width()).saturating_mul(u64::from(r.height())) <= MAX_MOTION_BUCKET_PIXELS
}

fn bucket_paint_area(doc: &photocraft_doc::Document, layer: Option<photocraft_doc::LayerId>, p: &Value) -> photocraft_geom::Rect {
    let existing_tile_bounds =
        crate::channel_cmds::read_target_surface(doc, layer, p).map_or(photocraft_geom::Rect::EMPTY, photocraft_raster::Surface::tile_bounds);
    let area = crate::brush_cmds::paintable_area_for_layer(doc, layer, doc.bounds(), existing_tile_bounds);
    if rect_within_bucket_cap(area) { area } else { doc.bounds() }
}

fn bilinear_region_at(reg: &photocraft_algo::selection::Region, fx: f64, fy: f64) -> f32 {
    if !fx.is_finite() || !fy.is_finite() {
        return 0.0;
    }
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = (fx - x0) as f32;
    let ty = (fy - y0) as f32;
    let ix0 = x0.clamp(f64::from(i32::MIN + 1), f64::from(i32::MAX - 1)) as i32;
    let iy0 = y0.clamp(f64::from(i32::MIN + 1), f64::from(i32::MAX - 1)) as i32;
    let ix1 = ix0.saturating_add(1);
    let iy1 = iy0.saturating_add(1);
    let v00 = reg.at(ix0, iy0);
    let v10 = reg.at(ix1, iy0);
    let v01 = reg.at(ix0, iy1);
    let v11 = reg.at(ix1, iy1);
    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    (top + (bot - top) * ty).clamp(0.0, 1.0)
}

fn warp_region_to_layer_space(
    reg: &photocraft_algo::selection::Region,
    world: &photocraft_geom::Affine,
    inv: &photocraft_geom::Affine,
    paintable_area: photocraft_geom::Rect,
) -> Option<photocraft_algo::selection::Region> {
    let mut dst_bbox = photocraft_compose::transform_rect_bounds(reg.bbox, inv).inflate(1);
    if !rect_within_bucket_cap(dst_bbox) {
        dst_bbox = dst_bbox.intersect(&paintable_area);
        if !rect_within_bucket_cap(dst_bbox) {
            return None;
        }
    }
    if dst_bbox.is_empty() {
        return None;
    }
    let w = dst_bbox.width() as usize;
    let h = dst_bbox.height() as usize;
    let len = w.checked_mul(h)?;
    let mut mask = vec![0u8; len];
    for (row_idx, ry) in (dst_bbox.y0..dst_bbox.y1).enumerate() {
        let py = f64::from(ry) + 0.5;
        let row_start = row_idx * w;
        for (col_idx, rx) in (dst_bbox.x0..dst_bbox.x1).enumerate() {
            let wp = world.apply(photocraft_geom::Point::new(f64::from(rx) + 0.5, py));
            let cov = bilinear_region_at(reg, wp.x - 0.5, wp.y - 0.5);
            mask[row_start + col_idx] = (cov * 255.0).round() as u8;
        }
    }
    Some(photocraft_algo::selection::Region { bbox: dst_bbox, mask })
}

fn bucket_fills_nothing(
    doc: &photocraft_doc::Document,
    x: i32,
    y: i32,
    all: bool,
    paint_area: photocraft_geom::Rect,
    xform: Option<(photocraft_geom::Affine, photocraft_geom::Affine)>,
) -> bool {
    if all {
        return !doc.bounds().contains(x, y) || doc.selection.as_ref().is_some_and(|m| m.sample_channel(x, y, 0) <= 0.0);
    }
    if !paint_area.contains(x, y) {
        return true;
    }
    let Some(sel) = doc.selection.as_ref() else { return false };
    if let Some((world, _)) = xform {
        let wp = world.apply(photocraft_geom::Point::new(f64::from(x) + 0.5, f64::from(y) + 0.5));
        !wp.x.is_finite() || !wp.y.is_finite() || sel.sample_channel(wp.x.floor() as i32, wp.y.floor() as i32, 0) <= 0.0
    } else {
        sel.sample_channel(x, y, 0) <= 0.0
    }
}

fn bucket(s: &mut Session, p: &Value) -> Result<Value> {
    let fg = s.tools.foreground;
    let c = color(p.get("color"), fg);
    let (x, y) = (f(p, "x", 0.0).floor() as i32, f(p, "y", 0.0).floor() as i32);
    let (tol, contiguous, aa) = (f(p, "tolerance", 32.0), b(p, "contiguous", true), b(p, "antiAlias", true));
    let opacity = opacity(p, "paint.bucket")?;
    let mode = fill_mode(p)?;
    let target = crate::channel_cmds::target_of(p);
    let all = b(p, "sampleAllLayers", false) && target == crate::channel_cmds::Target::Pixels;
    // Before the region, the target and the document copy: a Bitmap click changes nothing.
    if s.active().is_some_and(|d| d.doc.mode == photocraft_color::ColorMode::Bitmap) {
        return Err(EngineError::Other(BITMAP_REFUSAL.into()));
    }
    // Other visible layers can define the region, but the fill still writes only to the target.
    let region = if all {
        let (area, img) = crate::selection_cmds::sample_rgba8(s, true)?;
        let region = photocraft_algo::selection::wand_region(&img, area, (x, y), tol, contiguous, aa);
        drop(img);
        region
    } else {
        None
    };
    // Fill source: foreground colour (default) or a pattern (the Paint Bucket "Fill" dropdown).
    let source = p.get("contents").or_else(|| p.get("source")).and_then(Value::as_str).unwrap_or("foreground");
    let pattern = if source == "pattern" {
        let pat = crate::pattern_cmds::resolve_param(s, "paint.bucket", p)?;
        let tile = photocraft_compose::pattern::Tile::new(&pat)
            .ok_or_else(|| EngineError::BadParams { cmd: "paint.bucket".into(), msg: "the pattern is empty or too large to paint".into() })?;
        let (scale, angle, _, phase) = crate::pattern_cmds::placement("paint.bucket", p)?;
        Some((tile, scale, angle, phase))
    } else {
        None
    };
    // A foreground picked as CMYK fills a CMYK document with the picked inks (#4196).
    let inks = s.tools.picked_cmyk([c[0], c[1], c[2]]).filter(|_| c[3] >= 1.0 && pattern.is_none());
    let layer = if p.get("layer").is_some() { Some(crate::commands::layer_param(s, p)?) } else { s.active().and_then(|st| st.active_layer) };
    let is_layer_target =
        matches!(target, crate::channel_cmds::Target::Pixels | crate::channel_cmds::Target::Mask | crate::channel_cmds::Target::FilterMask);
    let (xform, paint_area, fills_nothing) = match s.active() {
        Some(d) => {
            let xform = is_layer_target.then(|| crate::brush_cmds::layer_non_identity_xform(&d.doc, layer)).flatten();
            let paint_area = if xform.is_some() { bucket_paint_area(&d.doc, layer, p) } else { d.doc.bounds() };
            let nothing = bucket_fills_nothing(&d.doc, x, y, all, paint_area, xform);
            (xform, paint_area, nothing)
        }
        None => (None, photocraft_geom::Rect::EMPTY, false),
    };
    // A click off the canvas, or on a pixel the selection leaves out, fills nothing and adds no
    // history state (#12535). A partly selected pixel still fills, clipped to the selection.
    if fills_nothing {
        // The target's refusals (a locked layer, a missing mask) stay errors: it is resolved on a copy.
        let mut probe = (*s.active().ok_or(EngineError::NoDocument)?.doc).clone();
        crate::channel_cmds::target_surface(&mut probe, layer, p)?;
        return Ok(json!({ "filled": false }));
    }
    let region = match (all, region, xform) {
        (true, Some(reg), Some((world, inv))) => warp_region_to_layer_space(&reg, &world, &inv, paint_area),
        (_, reg, _) => reg,
    };
    let filled = s.edit("Paint Bucket", |doc, _| {
        let area = if !all && xform.is_some() { paint_area } else { doc.bounds() };
        let sel_clip = region.as_ref().map_or(area, |r| r.bbox);
        let sel = if is_layer_target {
            crate::brush_cmds::selection_in_layer_space(doc, layer, doc.selection.as_ref(), sel_clip)
        } else {
            doc.selection.clone()
        };
        let (surf, lock) = crate::channel_cmds::target_surface(doc, layer, p)?;
        let ok = if all && region.is_none() {
            false
        } else if let Some((tile, scale, angle, phase)) = &pattern {
            // Render the pattern over the target area once, then sample it at each filled pixel.
            let pattern_area = region.as_ref().map_or(area, |r| r.bbox);
            let place = photocraft_compose::pattern::Placement::new(photocraft_geom::Rect::EMPTY, false, *phase, *scale, *angle);
            let rendered = photocraft_compose::pattern::render(tile, &place, pattern_area);
            let w = pattern_area.width() as usize;
            let src = |px: i32, py: i32| {
                if let (Some(lx), Some(ly)) = (px.checked_sub(pattern_area.x0), py.checked_sub(pattern_area.y0))
                    && let (Ok(ux), Ok(uy)) = (usize::try_from(lx), usize::try_from(ly))
                    && ux < w
                {
                    rendered.get(uy.saturating_mul(w).saturating_add(ux)).copied().unwrap_or([0.0; 4])
                } else {
                    [0.0; 4]
                }
            };
            if let Some(region) = &region {
                bucket_fill_region_inks(surf, region, opacity, sel.as_ref(), lock, src, None, mode);
                true
            } else {
                bucket_fill_inks(surf, area, (x, y), tol, contiguous, aa, opacity, sel.as_ref(), lock, src, None, mode)
            }
        } else if let Some(region) = &region {
            bucket_fill_region_inks(surf, region, opacity, sel.as_ref(), lock, |_, _| c, inks, mode);
            true
        } else {
            bucket_fill_inks(surf, area, (x, y), tol, contiguous, aa, opacity, sel.as_ref(), lock, |_, _| c, inks, mode)
        };
        surf.prune();
        Ok(ok)
    })?;
    Ok(json!({ "filled": filled }))
}

fn gradient(s: &mut Session, p: &Value) -> Result<Value> {
    let from = point(p, "from").ok_or_else(|| EngineError::BadParams { cmd: "paint.gradient".into(), msg: "missing from".into() })?;
    let to = point(p, "to").ok_or_else(|| EngineError::BadParams { cmd: "paint.gradient".into(), msg: "missing to".into() })?;
    let shape = match p.get("style").and_then(Value::as_str).unwrap_or("linear") {
        "radial" => GradientShape::Radial,
        "angle" => GradientShape::Angle,
        "reflected" => GradientShape::Reflected,
        "diamond" => GradientShape::Diamond,
        _ => GradientShape::Linear,
    };
    let (fg, bg) = (s.tools.foreground, s.tools.background);
    // A preset (`gradient`), explicit `stops`, or the current gradient (Gradients panel); the
    // legacy `colors` list spaces its colours evenly. Explicit `transparency` applies to all.
    let stops: Vec<(f32, [f32; 4])> = match gradients::tool_stops(s, p)? {
        Some(st) => st,
        None => {
            let colors: Vec<[f32; 4]> =
                p.get("colors").and_then(Value::as_array).map(|a| a.iter().map(|v| color(Some(v), fg)).collect()).unwrap_or_else(|| vec![fg, bg]);
            let n = colors.len();
            let cs = colors.into_iter().enumerate().map(|(i, c)| (if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 }, c)).collect();
            gradients::apply_opacity(cs, &gradients::transparency_param(p, "paint.gradient")?.unwrap_or_default())
        }
    };
    // Photoshop's interpolation (`method`, with `smoothness` 0..=100, default 100) baked into dense
    // stops, as for Gradient Overlay: Photoshop 27.11's Classic black → white is 0.037 at t = 1/16
    // where straight stops give 0.0625.
    let stops = match p.get("method").and_then(Value::as_str).and_then(photocraft_io::GradientMethod::from_name) {
        Some(m) if stops.len() >= 2 => {
            let smoothness = (f(p, "smoothness", 100.0) / 100.0).clamp(0.0, 1.0);
            // Smooth at 100 % Smoothness bakes the colour and opacity stops apart: the colours by
            // the method, the opacity by Smooth's measured transparency curve (#12010). Merged
            // stops would take the nearest stop's alpha. The other methods and Smoothness values
            // were not measured in the Gradient tool and keep the merged stops.
            let split = if m == photocraft_io::GradientMethod::Smooth && smoothness >= 1.0 { split_stops(s, p, fg)? } else { None };
            match split {
                Some(split) => smooth_split_stops(split),
                None => {
                    let colors = stops.iter().map(|(t, c)| (*t, photocraft_color::Color::rgba(c[0], c[1], c[2], c[3]))).collect();
                    let mids = vec![0.5; stops.len() - 1];
                    photocraft_io::bake_gradient(colors, &mids, smoothness, m)
                        .into_iter()
                        .map(|(t, c)| {
                            let rgb = c.to_rgb();
                            (t, [rgb[0], rgb[1], rgb[2], c.alpha])
                        })
                        .collect()
                }
            }
        }
        _ => stops,
    };
    let reverse = b(p, "reverse", false);
    let opacity = opacity(p, "paint.gradient")?;
    let blend = p.get("mode").and_then(Value::as_str).and_then(blend_from_str).unwrap_or(photocraft_color::BlendMode::Normal);
    let dither = b(p, "dither", true); // Photoshop dithers gradients by default (reduces banding).
    let layer = if p.get("layer").is_some() { Some(crate::commands::layer_param(s, p)?) } else { s.active().and_then(|st| st.active_layer) };
    let frame_targets = crate::video_cmds::parse_frame_targets("paint.gradient", p)?;
    let target = crate::channel_cmds::target_of(p);
    let is_pixels_target = matches!(target, crate::channel_cmds::Target::Pixels);
    let is_layer_target = matches!(
        target,
        crate::channel_cmds::Target::Pixels | crate::channel_cmds::Target::Mask | crate::channel_cmds::Target::FilterMask
    );
    s.edit("Gradient", |doc, _| {
        if let Some(targets) = frame_targets.as_deref().filter(|t| !t.is_empty() && is_pixels_target) {
            let sel = doc.selection.clone();
            let area = sel.as_ref().map(|m| m.content_bounds()).filter(|r| !r.is_empty()).unwrap_or_else(|| doc.bounds()).intersect(&doc.bounds());
            for (lid, _) in targets {
                let l = doc.layer(*lid).ok_or(EngineError::NoLayer(*lid))?;
                let locks = doc.effective_locks(*lid);
                if locks.all || locks.pixels {
                    return Err(EngineError::Other(format!("layer \"{}\" is locked", l.name)));
                }
            }
            crate::video_cmds::store(doc);
            let fmt = doc.pixel_format();
            let mut any_video = false;
            for (lid, frames) in targets {
                let lock = doc.effective_locks(*lid).transparency;
                let Some(l) = doc.layer_mut(*lid) else { continue };
                if let Some(v) = l.video.as_mut() {
                    any_video = true;
                    let cels = crate::video_cmds::unlink_selected_cels(v, frames, true, fmt);
                    for cid in cels {
                        if let Some(cel) = v.cel_mut(cid) {
                            paint_gradient(&mut cel.surface, area, from, to, shape, &stops, reverse, opacity, blend, dither, sel.as_ref(), lock);
                        }
                    }
                    v.touch();
                } else {
                    let (surf, lock_single) = crate::channel_cmds::target_surface(doc, Some(*lid), p)?;
                    paint_gradient(surf, area, from, to, shape, &stops, reverse, opacity, blend, dither, sel.as_ref(), lock_single);
                }
            }
            if any_video {
                crate::video_cmds::sync(doc);
            }
        } else {
            let (sel, area) = if is_layer_target && crate::brush_cmds::layer_non_identity_xform(doc, layer).is_some() {
                let paintable = bucket_paint_area(doc, layer, p);
                let sel = crate::brush_cmds::selection_in_layer_space(doc, layer, doc.selection.as_ref(), paintable);
                let area = sel.as_ref().map(|m| m.content_bounds()).filter(|r| !r.is_empty()).unwrap_or(paintable).intersect(&paintable);
                (sel, area)
            } else {
                let sel = doc.selection.clone();
                let area = sel.as_ref().map(|m| m.content_bounds()).filter(|r| !r.is_empty()).unwrap_or_else(|| doc.bounds()).intersect(&doc.bounds());
                (sel, area)
            };
            let (surf, lock) = crate::channel_cmds::target_surface(doc, layer, p)?;
            paint_gradient(surf, area, from, to, shape, &stops, reverse, opacity, blend, dither, sel.as_ref(), lock);
        }
        Ok(())
    })?;
    Ok(Value::Null)
}

/// Smooth's colour and opacity stops baked apart, then joined. Both bakes sample the same
/// positions, so the alpha is multiplied in at each one: [`gradients::apply_opacity`] would cut
/// every interval into four (385 stops instead of 97), and `paint_gradient` scans the stops for
/// every pixel. Positions that differ still go through `apply_opacity`.
pub(crate) fn smooth_split_stops((cs, os): gradients::FillStops) -> gradients::Stops {
    let mids = vec![0.5; cs.len().saturating_sub(1)];
    let colours: gradients::Stops = photocraft_io::bake_gradient(cs, &mids, 1.0, photocraft_io::GradientMethod::Smooth)
        .into_iter()
        .map(|(t, c)| {
            let rgb = c.to_rgb();
            (t, [rgb[0], rgb[1], rgb[2], 1.0])
        })
        .collect();
    let omids = vec![0.5; os.len().saturating_sub(1)];
    let opacity = photocraft_io::bake_gradient_smooth_opacity(os, &omids);
    if colours.len() != opacity.len() || colours.iter().zip(&opacity).any(|(c, o)| (c.0 - o.0).abs() > 1e-6) {
        return gradients::apply_opacity(colours, &opacity);
    }
    colours
        .into_iter()
        .zip(opacity)
        .map(|((t, mut c), (_, a))| {
            c[3] = if a.is_finite() { a.clamp(0.0, 1.0) } else { 1.0 };
            (t, c)
        })
        .collect()
}

/// The Gradient tool's colour stops (opaque) and opacity stops kept apart, for Smooth's own
/// transparency curve. `None` when the opacity is constant, or when legacy `colors` carry their
/// own alpha (that case keeps the merged stops). A single colour stop spans the whole gradient.
fn split_stops(s: &Session, p: &Value, fg: [f32; 4]) -> Result<Option<gradients::FillStops>> {
    let (mut cs, os) = match gradients::tool_fill_stops(s, p)? {
        Some(split) => split,
        None => {
            // The legacy `colors` list, evenly spaced.
            let colors: Vec<[f32; 4]> = p.get("colors").and_then(Value::as_array).map(|a| a.iter().map(|v| color(Some(v), fg)).collect()).unwrap_or_default();
            if colors.iter().any(|c| c[3] < 1.0) {
                return Ok(None);
            }
            let n = colors.len();
            let cs = colors
                .iter()
                .enumerate()
                .map(|(i, c)| (if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 }, photocraft_color::Color::rgb(c[0], c[1], c[2])))
                .collect();
            (cs, gradients::transparency_param(p, "paint.gradient")?.unwrap_or_default())
        }
    };
    if os.iter().all(|o| (o.1 - 1.0).abs() < 1e-6) {
        return Ok(None);
    }
    if let [(_, c)] = cs.as_slice() {
        cs = vec![(0.0, *c), (1.0, *c)];
    }
    Ok(if cs.is_empty() { None } else { Some((cs, os)) })
}

/// Paint helper command specs.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "paint.bucket",
            label: "Paint Bucket",
            menu: &[],
            shortcut: None,
            params: r##"{"x":px,"y":px,"tolerance":0..255=32,"contiguous":bool=true,"antiAlias":bool=true,"sampleAllLayers":bool=false,"contents":"foreground|pattern"="foreground","color":"#rrggbb"=foreground,"pattern":id|name (contents=pattern),"scale":%=100,"angle":deg,"opacity":1..100=100,"mode":"normal|multiply|…|clear (erases the filled area)"="normal","target":"pixels"|"mask"|"filterMask"|"quickMask"|{"channel":i}=Channels panel target}"##,
            enabled: crate::commands::has_paintable,
            run: bucket,
            journal: true,
        },
        CommandSpec {
            id: "paint.gradient",
            label: "Gradient",
            menu: &[],
            shortcut: None,
            params: r##"{"from":[x,y],"to":[x,y],"style":"linear|radial|angle|reflected|diamond"="linear","colors":["#rrggbb",…]? (evenly spaced),"gradient":preset name?,"stops":[[t,"#rrggbb"|"foreground"|"background"],…]?,"transparency":[[t,0..100],…]? (default: the current gradient, see gradient.presets.select),"method":"classic|perceptual|linear|smooth"? (Photoshop's interpolation; omitted: straight stops),"smoothness":0..100=100,"reverse":bool=false,"dither":bool=true,"opacity":1..100=100,"mode":"normal|multiply|…"="normal","frameTargets":[{"layer":id,"frames":[i,…]}]?,"target":"pixels"|"mask"|"filterMask"|"quickMask"|{"channel":i}=Channels panel target}"##,
            enabled: crate::commands::has_paintable,
            run: gradient,
            journal: true,
        },
    ]
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod bucket_no_op_history_tests;

#[cfg(test)]
mod bucket_bitmap_tests;

#[cfg(test)]
mod motion_bucket_tests {
    use serde_json::json;

    use crate::Session;

    #[test]
    fn bucket_on_transformed_layer_fills_offcanvas_rest_pose_and_sample_all_layers() {
        // Part 1: !sampleAllLayers fills a translated layer at negative rest-pose coords without clipping at x=0,
        // and respects canvas-space selection.
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 64, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let lid = s.active().unwrap().active_layer.unwrap();
        s.execute("animation.motion.setKey", json!({"layer": lid.0, "frame": 0, "channel": "posX", "value": 40.0, "interp": "hold"}))
            .unwrap();
        // Canvas-space selection [12..36, 16..48] maps to rest-pose [-28..-4, 16..48].
        s.execute("select.rect", json!({"x": 12, "y": 16, "width": 24, "height": 32})).unwrap();

        let res = s
            .execute(
                "paint.bucket",
                json!({"x": -20, "y": 32, "color": "#ff0000", "sampleAllLayers": false}),
            )
            .unwrap();
        assert_eq!(res["filled"], true, "bucket at negative rest-pose (-20, 32) inside canvas selection must fill");

        let doc = &s.active().unwrap().doc;
        let rest_in = doc.layer(lid).unwrap().surface().unwrap().rgba(-20, 32);
        let rest_out = doc.layer(lid).unwrap().surface().unwrap().rgba(10, 32);
        assert!(rest_in[0] > 0.9 && rest_in[3] > 0.9, "rest-pose (-20, 32) must be filled without clipping at x=0, got {rest_in:?}");
        assert!(rest_out[3] < 0.05, "rest-pose (10, 32) outside canvas selection must remain empty, got {rest_out:?}");

        let comp = photocraft_compose::render_at_frame(doc, doc.bounds(), 0);
        assert!(comp.get(20, 32)[0] > 0.9 && comp.get(20, 32)[3] > 0.9, "translated fill must appear at canvas (20, 32)");
        assert!(comp.get(50, 32)[3] < 0.05, "canvas (50, 32) outside selection must stay transparent");

        // Part 2: sampleAllLayers: true on a translated layer lands inside a visible canvas wall boundary.
        let mut s2 = Session::new();
        s2.execute("file.new", json!({"width": 64, "height": 64, "background": "transparent"})).unwrap();
        s2.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let wall_layer = s2.active().unwrap().active_layer.unwrap();
        // Draw a closed blue box wall on the static bottom layer at canvas [10..34, 10..34] (2px border).
        s2.execute("select.rect", json!({"x": 10, "y": 10, "width": 24, "height": 24})).unwrap();
        s2.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
        s2.execute("select.rect", json!({"x": 14, "y": 14, "width": 16, "height": 16})).unwrap();
        s2.execute("edit.clear", json!({})).unwrap();
        s2.execute("select.deselect", json!({})).unwrap();

        s2.execute("layer.new.staticLayer", json!({"name": "FillTarget"})).unwrap();
        let target_layer = s2.active().unwrap().active_layer.unwrap();
        assert_ne!(target_layer, wall_layer);
        s2.execute("animation.motion.setKey", json!({"layer": target_layer.0, "frame": 0, "channel": "posX", "value": 30.0, "interp": "hold"}))
            .unwrap();

        let res2 = s2
            .execute(
                "paint.bucket",
                json!({"x": 22, "y": 22, "color": "#00ff00", "sampleAllLayers": true, "tolerance": 10}),
            )
            .unwrap();
        assert_eq!(res2["filled"], true, "sampleAllLayers bucket inside visible canvas wall must fill");

        let doc2 = &s2.active().unwrap().doc;
        let comp2 = photocraft_compose::render_at_frame(doc2, doc2.bounds(), 0);
        let inside_wall = comp2.get(22, 22);
        let outside_wall = comp2.get(4, 4);
        assert!(inside_wall[1] > 0.9 && inside_wall[3] > 0.9, "green fill must land inside canvas wall at (22, 22), got {inside_wall:?}");
        assert!(outside_wall[3] < 0.05, "outside canvas wall at (4, 4) must remain transparent, got {outside_wall:?}");
        // Verify rest-pose pixel was written at x = 22 - 30 = -8.
        let rest_written = doc2.layer(target_layer).unwrap().surface().unwrap().rgba(-8, 22);
        assert!(rest_written[1] > 0.9 && rest_written[3] > 0.9, "rest-pose (-8, 22) must hold warped fill, got {rest_written:?}");
    }
}
