//! Downsampled proxy documents: every pixel surface scaled down by an integer factor `k`, so a
//! composite of the proxy approximates the document's composite at 1/k resolution for ~1/k² of
//! the work. Used for interactive previews and for thumbnails of large documents (navigator,
//! channel thumbnails, histograms, file previews), where a full-resolution composite of a 200 MP
//! document would cost seconds and gigabytes.

use photocraft_doc::{AnimChannelId, Document, Effect, Effects, Layer, LayerAnimFx, LayerContent, LayerMotion, LayerPuppet, Size, SmartObject};
use photocraft_geom::{Affine, Rect};
use photocraft_raster::Surface;

/// Nearest-neighbour downsample of a surface by integer factor `k` (document coordinates / k).
pub fn downsample(s: &Surface, k: u32) -> Surface {
    let mut out = Surface::with_default(s.format(), &s.default_pixel());
    let b = s.content_bounds();
    if b.is_empty() || k <= 1 {
        return if k <= 1 { s.clone() } else { out };
    }
    // Surfaces span at most ±2^30 px; larger factors reduce everything to one pixel anyway.
    let k = k.min(1 << 20) as i32;
    let bpp = s.format().bytes_per_pixel();
    let (x0, x1) = (b.x0.div_euclid(k), b.x1.div_euclid(k) + i32::from(b.x1.rem_euclid(k) != 0));
    let (y0, y1) = (b.y0.div_euclid(k), b.y1.div_euclid(k) + i32::from(b.y1.rem_euclid(k) != 0));
    let w = x1.saturating_sub(x0).max(0) as usize;
    // Rows are read in parallel, a chunk at a time, so the scratch stays small.
    const CHUNK_ROWS: i32 = 64;
    let mut chunk = Vec::new();
    let mut y = y0;
    while y < y1 {
        let end = y.saturating_add(CHUNK_ROWS).min(y1);
        chunk.clear();
        chunk.resize(w * (end - y) as usize * bpp, 0u8);
        let fill = |(row, oy): (&mut [u8], i32)| {
            let src = s.to_interleaved(Rect::new(x0.saturating_mul(k), oy.saturating_mul(k), x1.saturating_mul(k), oy.saturating_mul(k).saturating_add(1)));
            for (i, px) in row.chunks_exact_mut(bpp).enumerate() {
                // Saturated edges (a surface at the i32 limits) can make `src` shorter than expected.
                if let Some(from) = (i * k as usize * bpp).checked_add(bpp).and_then(|end| src.get(i * k as usize * bpp..end)) {
                    px.copy_from_slice(from);
                }
            }
        };
        let rows = (w * bpp).max(1);
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            chunk.par_chunks_mut(rows).zip(y..end).for_each(fill);
        }
        #[cfg(target_arch = "wasm32")]
        chunk.chunks_mut(rows).zip(y..end).for_each(fill);
        out.write_interleaved(Rect::new(x0, y, x1, end), &chunk);
        y = end;
    }
    out
}

fn shrink_layer(l: &mut Layer, k: u32) {
    if let Some(f) = &mut l.frame {
        f.transform = Affine::scale(1.0 / f64::from(k)).mul(&f.transform);
        if let Some(s) = &mut f.stroke {
            s.width /= k as f32;
        }
        if let Some(mask) = &mut l.vector_mask {
            mask.path = f.outline();
        }
    }
    if let Some(m) = &mut l.mask {
        m.surface = downsample(&m.surface, k);
    }
    if let Some(fc) = &mut l.fill_cache {
        fc.surface = downsample(&fc.surface, k);
    }
    match &mut l.content {
        LayerContent::Raster(s) => *s = downsample(s, k),
        LayerContent::Group(g) => {
            if let Some(ab) = &mut g.artboard {
                let divisor = i64::from(k);
                // Pixel x samples source x*k: both half-open edges round up, including negatives.
                let edge = |v: i32| {
                    let v = i64::from(v);
                    (v.div_euclid(divisor) + i64::from(v.rem_euclid(divisor) != 0)) as i32
                };
                ab.rect = Rect::new(edge(ab.rect.x0), edge(ab.rect.y0), edge(ab.rect.x1), edge(ab.rect.y1));
            }
            for c in &mut g.children {
                shrink_layer(c, k);
            }
        }
        LayerContent::Text(t) => t.cache = t.cache.as_ref().map(|s| downsample(s, k)),
        LayerContent::Shape(sh) => sh.cache = sh.cache.as_ref().map(|s| downsample(s, k)),
        LayerContent::Smart(so) => shrink_smart(so, k),
        LayerContent::Adjustment(_) | LayerContent::Fill(_) => {}
    }
}

/// Scales a smart object with its proxy: the cache and filter mask like any surface, and the
/// placement too. A preview that adds a smart filter re-renders the source through the placement;
/// left in full-size document coordinates, that render came out `k` times too large on the proxy
/// canvas, so the Curves preview on a smart object zoomed in (#5766).
fn shrink_smart(so: &mut SmartObject, k: u32) {
    so.cache = so.cache.as_ref().map(|s| downsample(s, k));
    if let Some(m) = &mut so.filter_mask {
        m.surface = downsample(&m.surface, k);
    }
    let s = 1.0 / f64::from(k);
    so.transform = Affine::scale(s).mul(&so.transform);
    // Row-major source → document map: scaling the document side scales its first two rows.
    if let Some(h) = &mut so.perspective {
        for v in h.iter_mut().take(6) {
            *v *= s;
        }
    }
}

/// A copy of `doc` scaled down by `k` (same layer ids, so adjustments can be swapped in). The
/// selection scales with it, so a filter previewed on the proxy stays inside the (feathered)
/// selection exactly as the full-size result does.
pub fn proxy_document(doc: &Document, k: u32) -> Document {
    let mut p = doc.clone();
    if k <= 1 {
        return p;
    }
    p.size = Size::new(doc.size.width.div_ceil(k), doc.size.height.div_ceil(k));
    for l in &mut p.layers {
        shrink_layer(l, k);
    }
    // Spot channels are printed under Multichannel composites.
    for c in &mut p.channels {
        c.surface = downsample(&c.surface, k);
    }
    p.selection = p.selection.as_ref().map(|s| downsample(s, k));
    if let Some(mask) = &mut p.quick_mask {
        mask.surface = downsample(&mask.surface, k);
    }
    p
}

/// Whether a proxy composite is a faithful reduction of `doc`: layer effects (whose sizes are in
/// document pixels) and nonempty vector masks (paths in document coordinates) would not scale
/// with it. Empty vector masks have constant coverage, including inversion and density.
/// Nonempty paths can still anchor fill layouts even when their mask density is zero.
pub fn proxy_faithful(doc: &Document) -> bool {
    // Hidden layers (and what they hold) are not composited, so they don't count.
    crate::visible_layers(&doc.layers)
        .iter()
        .all(|l| !crate::effects::has_effects(l) && !l.has_active_anim_fx() && l.vector_mask.as_ref().is_none_or(|v| !v.enabled || v.path.is_empty()))
}

/// Whether `doc` can be previewed on a downsampled interactive proxy during live Anim FX,
/// Layer Motion, or Puppet Warp slider/gizmo drags (free of layer effects and nonempty vector masks).
pub fn interactive_proxy_eligible(doc: &Document) -> bool {
    crate::visible_layers(&doc.layers)
        .iter()
        .all(|l| !crate::effects::has_effects(l) && l.vector_mask.as_ref().is_none_or(|v| !v.enabled || v.path.is_empty()))
}

/// Scales every pixel-unit parameter and motion pin mask in `fx` by `1 / k` for a `k`-downsampled
/// interactive proxy document, leaving angles, frequencies, opacities, and normalized coordinates untouched.
pub fn scale_anim_fx_for_proxy(fx: &mut LayerAnimFx, k: u32) {
    if k <= 1 {
        return;
    }
    let inv = 1.0 / k as f32;
    fx.wave.amplitude_px *= inv;
    fx.wave.wavelength_px *= inv;
    fx.turbulence.strength_px *= inv;
    fx.turbulence.scale_px *= inv;
    fx.line_boil.amplitude_px *= inv;
    fx.line_boil.scale_px *= inv;
    fx.drift.speed_x_px_s *= inv;
    fx.drift.speed_y_px_s *= inv;
    fx.cel_shading.shadow_width_px *= inv;
    fx.cel_shading.rim_width_px *= inv;
    fx.water.wave_amplitude_px *= inv;
    if let Some(m) = &mut fx.motion_mask {
        m.surface = downsample(&m.surface, k);
        m.feather_px *= inv;
    }
    fx.sanitize();
}

#[inline]
fn is_pixel_motion_channel(ch: AnimChannelId) -> bool {
    // Adjustment scalar channels (Adj*) are scale-invariant and stay untouched on downsampled proxies.
    matches!(
        ch,
        AnimChannelId::PosX
            | AnimChannelId::PosY
            | AnimChannelId::FxWaveAmplitude
            | AnimChannelId::FxWaveWavelength
            | AnimChannelId::FxTurbStrength
            | AnimChannelId::FxTurbScale
            | AnimChannelId::FxWaterAmplitude
            | AnimChannelId::FxCelShadowWidth
            | AnimChannelId::FxCelRimWidth
            | AnimChannelId::FxLineBoilAmplitude
            | AnimChannelId::FxLineBoilScale
            | AnimChannelId::FxDriftSpeedX
            | AnimChannelId::FxDriftSpeedY
    )
}

/// Scales pixel-unit pivot and keyframe tracks in `m` by `1 / k` for a `k`-downsampled interactive
/// proxy document, preserving angles, frequencies, scales, opacities, and normalized channels.
pub fn scale_layer_motion_for_proxy(m: &mut LayerMotion, k: u32) {
    if k <= 1 {
        return;
    }
    let inv = 1.0 / k as f32;
    if let Some(pivot) = &mut m.pivot {
        pivot[0] *= inv;
        pivot[1] *= inv;
    }
    for (ch, track) in &mut m.tracks {
        if is_pixel_motion_channel(*ch) {
            for key in &mut track.keys {
                key.value *= inv;
            }
        }
    }
    for handle in m.spatial_handles.values_mut() {
        handle.in_tan[0] *= inv;
        handle.in_tan[1] *= inv;
        handle.out_tan[0] *= inv;
        handle.out_tan[1] *= inv;
        handle.sanitize();
    }
}

/// Scales mesh expansion and every pin's rest position and displacement tracks in `p` by `1 / k`
/// for a `k`-downsampled interactive proxy document.
pub fn scale_layer_puppet_for_proxy(p: &mut LayerPuppet, k: u32) {
    if k <= 1 {
        return;
    }
    let inv = 1.0 / k as f32;
    p.expansion *= inv;
    for pin in &mut p.pins {
        pin.src[0] *= inv;
        pin.src[1] *= inv;
        pin.influence_radius *= inv;
        for key in &mut pin.dx.keys {
            key.value *= inv;
        }
        for key in &mut pin.dy.keys {
            key.value *= inv;
        }
    }
    p.sanitize();
}

fn scale_interactive_layer(l: &mut Layer, k: u32) {
    if let Some(m) = &mut l.mask {
        m.feather /= k as f32;
    }
    if let Some(fx) = l.anim_fx.as_deref_mut() {
        scale_anim_fx_for_proxy(fx, k);
    }
    if let Some(m) = l.anim_motion.as_deref_mut() {
        scale_layer_motion_for_proxy(m, k);
    }
    if let Some(pup) = l.anim_puppet.as_deref_mut() {
        scale_layer_puppet_for_proxy(pup, k);
    }
    if let LayerContent::Group(g) = &mut l.content {
        for c in &mut g.children {
            scale_interactive_layer(c, k);
        }
    }
}

/// Builds a `k`-downsampled interactive proxy of `doc` with Anim FX, Layer Motion, Puppet Warp,
/// and raster mask feather parameters scaled into proxy pixel coordinates.
pub fn interactive_proxy_document(doc: &Document, k: u32) -> Document {
    let mut p = proxy_document(doc, k);
    if k <= 1 {
        return p;
    }
    for l in &mut p.layers {
        scale_interactive_layer(l, k);
    }
    p
}

/// Scales pixel-unit Layer Style parameters in `effects` by `1 / k` for a `k`-downsampled draft
/// proxy document (clamping non-zero Stroke sizes to at least `1.0` so thin strokes stay visible).
pub fn scale_layer_effects_for_proxy(effects: &mut Effects, k: u32) {
    if k <= 1 {
        return;
    }
    let inv = 1.0 / k as f32;
    let inv64 = 1.0 / f64::from(k);
    for item in &mut effects.items {
        match item {
            Effect::DropShadow(s) | Effect::InnerShadow(s) => {
                s.distance *= inv;
                s.size *= inv;
            }
            Effect::OuterGlow(g) | Effect::InnerGlow(g) => {
                g.size *= inv;
            }
            Effect::Stroke(st) => {
                if st.size > 0.0 {
                    st.size = (st.size * inv).max(1.0);
                }
            }
            Effect::BevelEmboss(b) => {
                b.size *= inv;
                b.soften *= inv;
            }
            Effect::Satin(s) => {
                s.distance *= inv;
                s.size *= inv;
            }
            Effect::ColorOverlay { .. } | Effect::GradientOverlay { .. } | Effect::PatternOverlay { .. } => {}
        }
    }
    if let Some((rx, ry)) = &mut effects.reference {
        *rx *= inv64;
        *ry *= inv64;
    }
}

fn scale_layer_tree_effects_for_proxy(l: &mut Layer, k: u32) {
    scale_layer_effects_for_proxy(&mut l.effects, k);
    if let LayerContent::Group(g) = &mut l.content {
        for c in &mut g.children {
            scale_layer_tree_effects_for_proxy(c, k);
        }
    }
}

/// Builds a `k`-downsampled interactive proxy of `doc` with Layer Effects pixel-unit parameters
/// scaled alongside Anim FX, Layer Motion, Puppet Warp, and raster masks.
pub fn layer_style_proxy_document(doc: &Document, k: u32) -> Document {
    let mut p = interactive_proxy_document(doc, k);
    if k <= 1 {
        return p;
    }
    for l in &mut p.layers {
        scale_layer_tree_effects_for_proxy(l, k);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
    use photocraft_doc::vector::{Knot, Path, Subpath, VectorMask};
    use photocraft_doc::{Effect, Fill, GradientStyle, LayerMask};

    fn two_colors(size: Size, depth: SampleType) -> Document {
        let mut doc = Document::new("mask", size, ColorMode::Rgb, depth);
        let format = doc.pixel_format();
        for (name, color) in [("blue", [0.0, 0.0, 1.0, 1.0]), ("red", [1.0, 0.0, 0.0, 1.0])] {
            doc.layers.push(Layer::new(name, LayerContent::Raster(Surface::with_default(format, &color))));
        }
        doc
    }

    fn assert_same_pixels(actual: &crate::Buffer, expected: &crate::Buffer) {
        assert_same_pixels_within(actual, expected, 1e-6);
    }

    fn assert_same_pixels_within(actual: &crate::Buffer, expected: &crate::Buffer, tolerance: f32) {
        assert_eq!(actual.rect, expected.rect);
        assert_eq!(actual.px.len(), expected.px.len());
        for (a, b) in actual.px.iter().zip(&expected.px) {
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance), "{a:?} != {b:?}");
        }
    }

    fn u16_coverage(value: f32) -> f32 {
        // Feathered masks use the existing U16 combined-mask surface, including its default.
        (value.clamp(0.0, 1.0) * 65535.0 + 0.5).floor() / 65535.0
    }

    fn opacity_reference(doc: &Document, coverage: f32) -> Document {
        let mut reference = doc.clone();
        reference.layers[1].vector_mask = None;
        reference.layers[1].opacity *= coverage;
        reference
    }

    #[test]
    fn downsample_picks_every_kth_pixel() {
        let mut s = Surface::new(PixelFormat::RGBA8);
        s.fill_rect(Rect::new(0, 0, 8, 8), &[1.0, 0.0, 0.0, 1.0]);
        s.write_pixel(4, 4, &[0.0, 0.0, 1.0, 1.0]);
        let d = downsample(&s, 4);
        assert_eq!(d.pixel(0, 0), vec![1.0, 0.0, 0.0, 1.0]);
        assert_eq!(d.pixel(1, 1), vec![0.0, 0.0, 1.0, 1.0]);
        assert_eq!(d.pixel(2, 2)[3], 0.0);
    }

    #[test]
    fn downsample_handles_negative_coordinates() {
        let mut s = Surface::new(PixelFormat::RGBA8);
        s.fill_rect(Rect::new(-8, -8, 0, 0), &[0.0, 1.0, 0.0, 1.0]);
        let d = downsample(&s, 4);
        assert_eq!(d.pixel(-1, -1), vec![0.0, 1.0, 0.0, 1.0]);
        assert_eq!(d.pixel(0, 0)[3], 0.0);
    }

    #[test]
    fn proxy_keeps_structure_and_ids() {
        let doc = Document::with_background("d", Size::new(4000, 3000), ColorMode::Rgb, SampleType::U8, Color::WHITE);
        let p = proxy_document(&doc, 4);
        assert_eq!((p.size.width, p.size.height), (1000, 750));
        assert_eq!(p.layers[0].id, doc.layers[0].id);
        assert_eq!(p.layers[0].surface().unwrap().pixel(999, 749), vec![1.0; 4]);
        assert!(proxy_faithful(&doc));
    }

    /// #5766: a smart object re-rendered on the proxy (a smart filter preview) goes through its
    /// placement, which must shrink with the canvas, cache and filter mask.
    #[test]
    fn proxy_scales_smart_object_placement() {
        use photocraft_doc::SmartSource;
        let mut doc = Document::new("smart", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        let mut cache = Surface::new(doc.pixel_format());
        cache.fill_rect(Rect::new(16, 16, 32, 48), &[0.0, 0.0, 0.0, 1.0]);
        let source = SmartSource::Embedded { file_name: "s.png".into(), bytes: std::sync::Arc::new(Vec::new()) };
        let mut sm = SmartObject::new(source, Affine::translate(16.0, 16.0).mul(&Affine::scale(2.0)), Some(cache));
        let mut mask = LayerMask::hide_all();
        mask.surface.fill_rect(Rect::new(16, 16, 32, 32), &[1.0]);
        sm.filter_mask = Some(mask);
        sm.perspective = Some([2.0, 0.0, 16.0, 0.0, 2.0, 16.0, 0.0, 0.0, 1.0]);
        doc.layers.push(Layer::new("smart", LayerContent::Smart(sm)));
        let p = proxy_document(&doc, 4);
        let LayerContent::Smart(sm) = &p.layers[0].content else { panic!("a smart object") };
        assert_eq!(sm.transform, Affine { m: [0.5, 0.0, 0.0, 0.5, 4.0, 4.0] });
        assert_eq!(sm.perspective, Some([0.5, 0.0, 4.0, 0.0, 0.5, 4.0, 0.0, 0.0, 1.0]));
        assert_eq!(sm.cache.as_ref().unwrap().content_bounds(), Rect::new(4, 4, 8, 12));
        let mask = &sm.filter_mask.as_ref().unwrap().surface;
        assert_eq!((mask.pixel(4, 4)[0], mask.pixel(8, 8)[0]), (1.0, 0.0));
        // The document keeps its full-size placement.
        let LayerContent::Smart(orig) = &doc.layers[0].content else { panic!("a smart object") };
        assert_eq!(orig.transform.m[4], 16.0);
    }

    #[test]
    fn proxy_scales_the_selection() {
        let mut doc = Document::with_background("d", Size::new(64, 64), ColorMode::Rgb, SampleType::U8, Color::WHITE);
        let mut sel = Surface::new(PixelFormat::GRAY8);
        sel.fill_rect(Rect::new(0, 0, 32, 64), &[1.0]);
        doc.selection = Some(sel);
        let p = proxy_document(&doc, 4);
        let s = p.selection.as_ref().expect("selection kept");
        assert_eq!((s.pixel(7, 15)[0], s.pixel(8, 0)[0]), (1.0, 0.0));
        assert!(proxy_document(&Document::new("n", Size::new(8, 8), ColorMode::Rgb, SampleType::U8), 4).selection.is_none());
    }

    #[test]
    fn proxy_scales_quick_mask_at_every_depth() {
        for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
            let mut doc = Document::new("mask", Size::new(16, 12), ColorMode::Rgb, depth);
            let mut surface = Surface::new(PixelFormat::new(ColorMode::Grayscale, depth, false));
            surface.fill_rect(Rect::new(0, 0, 8, 12), &[1.0]);
            let mut mask = photocraft_doc::AlphaChannel::new("Quick Mask", surface);
            mask.opacity = 0.25;
            doc.quick_mask = Some(mask);
            for k in [1, 2, 4] {
                let proxy = proxy_document(&doc, k);
                let mask = proxy.quick_mask.as_ref().unwrap();
                assert_eq!(mask.surface.pixel((8 / k - 1) as i32, 0), vec![1.0]);
                assert_eq!(mask.surface.pixel((8 / k) as i32, 0), vec![0.0], "depth {depth:?}, factor {k}");
                assert_eq!(mask.opacity, 0.25);
                assert_eq!(mask.surface.format().sample, depth);
            }
            assert_eq!(doc.quick_mask.as_ref().unwrap().surface.pixel(7, 0), vec![1.0], "source stays intact");
        }
    }

    #[test]
    fn proxy_accepts_empty_paths_but_keeps_geometry_and_effect_guards() {
        let mut doc = two_colors(Size::new(32, 16), SampleType::F32);
        doc.layers[1].vector_mask = Some(VectorMask::new(Path::new(vec![Subpath::default()])));
        assert!(proxy_faithful(&doc));
        // A lone knot has no fillable segments, but still carries document coordinates.
        doc.layers[1].vector_mask.as_mut().unwrap().path.subpaths[0].knots.push(Knot::corner(12.0, 8.0));
        assert!(!proxy_faithful(&doc));
        doc.layers[1].vector_mask.as_mut().unwrap().enabled = false;
        assert!(proxy_faithful(&doc));
        doc.layers[1].vector_mask = Some(VectorMask::new(Path::default()));
        doc.layers[1].effects.items.push(Effect::default_drop_shadow());
        doc.layers[1].effects.enabled = true;
        assert!(!proxy_faithful(&doc));
        doc.layers[1].effects.items[0].set_enabled(false);
        assert!(proxy_faithful(&doc));
    }

    #[test]
    fn a_hidden_layer_with_effects_does_not_rule_out_the_proxy_or_the_uniform_shortcut() {
        let mut doc = two_colors(Size::new(32, 16), SampleType::U8);
        doc.layers[1].effects.items.push(Effect::default_drop_shadow());
        doc.layers[1].effects.enabled = true;
        assert!(!proxy_faithful(&doc));
        assert!(crate::uniform::UniformAreas::new(&doc).is_none());
        doc.layers[1].visible = false;
        assert!(proxy_faithful(&doc));
        assert!(crate::uniform::UniformAreas::new(&doc).is_some());
        // Inside a hidden group too.
        doc.layers[1].visible = true;
        let group = Layer::group("g", vec![doc.layers.remove(1)]);
        doc.layers.push(group);
        assert!(!proxy_faithful(&doc));
        doc.layers[1].visible = false;
        assert!(proxy_faithful(&doc));
    }

    #[test]
    fn empty_vector_masks_keep_constant_coverage_at_every_depth() {
        for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
            let mut doc = two_colors(Size::new(32, 16), depth);
            for path in [Path::default(), Path::new(vec![Subpath::default()])] {
                for inverted in [false, true] {
                    for density in [0.0, 0.25, 1.0] {
                        for feather in [0.0, 4.0] {
                            let mut mask = VectorMask::new(path.clone());
                            mask.path.inverted = inverted;
                            mask.density = density;
                            mask.feather = feather;
                            doc.layers[1].vector_mask = Some(mask);
                            assert!(proxy_faithful(&doc));
                            let coverage = if inverted { 1.0 - density } else { 1.0 };
                            let coverage = if feather > 0.0 { u16_coverage(coverage) } else { coverage };
                            let expected = [coverage, 0.0, 1.0 - coverage, 1.0];
                            let full = crate::render(&doc, doc.bounds());
                            for pixel in &full.px {
                                assert!(pixel.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6), "{depth:?} {inverted} {density} {feather}: {pixel:?}");
                            }
                            let proxy = proxy_document(&doc, 4);
                            assert_eq!(proxy.layers[1].vector_mask, doc.layers[1].vector_mask);
                            let reference = proxy_document(&opacity_reference(&doc, coverage), 4);
                            assert_same_pixels(&crate::render(&proxy, proxy.bounds()), &crate::render(&reference, reference.bounds()));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn empty_vector_mask_multiplies_a_feathered_pixel_mask_on_the_proxy() {
        let mut doc = two_colors(Size::new(32, 16), SampleType::F32);
        let mut surface = Surface::with_default(PixelFormat::new(ColorMode::Grayscale, SampleType::F32, false), &[0.25]);
        surface.fill_rect(Rect::new(0, 0, 16, 16), &[0.75]);
        doc.layers[1].mask = Some(LayerMask { surface, density: 0.5, feather: 2.0, ..LayerMask::reveal_all() });
        let mut mask = VectorMask::new(Path { inverted: true, ..Path::default() });
        mask.density = 0.75;
        mask.feather = 8.0;
        doc.layers[1].vector_mask = Some(mask);
        assert!(proxy_faithful(&doc));
        let reference = opacity_reference(&doc, 0.25);
        for k in [1, 2, 4] {
            let (actual, expected) = (proxy_document(&doc, k), proxy_document(&reference, k));
            // Q(0.25 * pixel) versus 0.25 * Q(pixel): U16 rounding differs by at most
            // 0.625 / 65535. Allow one U16 level plus a small float arithmetic allowance.
            assert_same_pixels_within(&crate::render(&actual, actual.bounds()), &crate::render(&expected, expected.bounds()), 1.0 / 65535.0 + 1e-6);
        }
    }

    #[test]
    fn empty_vector_masks_keep_the_pixel_mask_gradient_frame() {
        let mut doc = two_colors(Size::new(32, 16), SampleType::F32);
        doc.layers[1].content = LayerContent::Fill(Fill::gradient(vec![(0.0, Color::BLACK), (1.0, Color::WHITE)], 0.0, 1.0, GradientStyle::Linear, false));
        let mut pixel = LayerMask::hide_all();
        pixel.surface.fill_rect(Rect::new(8, 4, 24, 12), &[1.0]);
        doc.layers[1].mask = Some(pixel);
        for inverted in [false, true] {
            let mut mask = VectorMask::new(Path { inverted, ..Path::default() });
            mask.density = 0.5;
            mask.feather = 3.0;
            doc.layers[1].vector_mask = Some(mask);
            assert!(proxy_faithful(&doc));
            assert_eq!(crate::fill_frame(&doc.layers[1], doc.bounds()), Rect::new(8, 4, 24, 12));
            let actual = proxy_document(&doc, 4);
            assert_eq!(crate::fill_frame(&actual.layers[1], actual.bounds()), Rect::new(2, 1, 6, 3));
            let reference = proxy_document(&opacity_reference(&doc, u16_coverage(if inverted { 0.5 } else { 1.0 })), 4);
            assert_same_pixels(&crate::render(&actual, actual.bounds()), &crate::render(&reference, reference.bounds()));
        }
    }

    #[test]
    fn zero_density_geometry_still_blocks_the_proxy_and_anchors_a_gradient() {
        let mut doc = Document::new("gradient", Size::new(64, 32), ColorMode::Rgb, SampleType::F32);
        let fill = Fill::gradient(vec![(0.0, Color::BLACK), (1.0, Color::WHITE)], 0.0, 1.0, GradientStyle::Linear, false);
        let mut layer = Layer::new("gradient", LayerContent::Fill(fill));
        let path = Path::new(vec![Subpath::polygon(&[(16.0, 8.0), (48.0, 8.0), (48.0, 24.0), (16.0, 24.0)])]);
        let mut mask = VectorMask::new(path);
        mask.density = 0.0;
        layer.vector_mask = Some(mask);
        doc.layers.push(layer);
        assert!(!proxy_faithful(&doc));
        assert_eq!(crate::fill_frame(&doc.layers[0], doc.bounds()), Rect::new(16, 8, 48, 24));
        // Density zero reveals all pixels, but the unscaled path would still move the fill.
        let forced_proxy = proxy_document(&doc, 4);
        let exact = crate::render_reduced(&doc, 16, 8);
        let wrong = crate::render(&forced_proxy, forced_proxy.bounds());
        assert!(exact.px.iter().zip(&wrong.px).any(|(a, b)| (a[0] - b[0]).abs() > 0.1));
    }

    #[test]
    fn large_thumbnail_keeps_inverted_empty_mask_coverage() {
        // Default-only surfaces exercise the large-document branch without allocating 17 MP.
        let mut doc = two_colors(Size::new(4200, 4200), SampleType::F32);
        let mut mask = VectorMask::new(Path { inverted: true, ..Path::default() });
        mask.density = 0.75;
        mask.feather = 8.0;
        doc.layers[1].vector_mask = Some(mask);
        assert!(doc.size.area() > crate::PROXY_THUMBNAIL_PIXELS);
        assert!(proxy_faithful(&doc));
        let actual = crate::thumbnail_buffer(&doc, 4);
        assert_eq!(actual.rect, Rect::new(0, 0, 4, 4));
        let coverage = u16_coverage(0.25);
        assert_eq!(actual.px, vec![[coverage, 0.0, 1.0 - coverage, 1.0]; 16]);
    }

    fn assert_near(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-5, "expected {expected}, got {actual}");
    }

    fn assert_proxy_anim_fx(proxy: &Document) {
        let p_fx = proxy.layers[1].anim_fx.as_deref().expect("proxy anim_fx");
        for (actual, expected) in [
            (p_fx.wave.amplitude_px, 10.0),
            (p_fx.wave.wavelength_px, 50.0),
            (p_fx.wave.angle_deg, 45.0),
            (p_fx.wave.frequency_hz, 1.5),
            (p_fx.turbulence.strength_px, 6.0),
            (p_fx.turbulence.scale_px, 40.0),
            (p_fx.turbulence.speed_hz, 0.75),
            (p_fx.line_boil.amplitude_px, 2.0),
            (p_fx.line_boil.scale_px, 12.0),
            (p_fx.drift.speed_x_px_s, 30.0),
            (p_fx.drift.speed_y_px_s, -10.0),
            (p_fx.cel_shading.shadow_width_px, 8.0),
            (p_fx.cel_shading.rim_width_px, 3.0),
            (p_fx.cel_shading.light_angle_deg, 225.0),
            (p_fx.water.wave_amplitude_px, 5.0),
            (p_fx.water.wave_frequency, 14.0),
            (p_fx.motion_mask.as_ref().expect("motion_mask").feather_px, 4.0),
            (proxy.layers[1].mask.as_ref().expect("mask").feather, 3.0),
        ] {
            assert_near(actual, expected);
        }
    }

    fn assert_proxy_motion_and_puppet(proxy: &Document) {
        let p_motion = proxy.layers[1].anim_motion.as_deref().expect("proxy anim_motion");
        assert_eq!(p_motion.pivot, Some([20.0, 10.0]));
        assert_near(p_motion.tracks[&AnimChannelId::PosX].keys[0].value, 15.0);
        assert_near(p_motion.tracks[&AnimChannelId::FxWaveAmplitude].keys[0].value, 8.0);
        assert_near(p_motion.tracks[&AnimChannelId::Rotation].keys[0].value, 90.0);
        assert_near(p_motion.tracks[&AnimChannelId::FxWaveFrequency].keys[0].value, 2.5);

        let p_puppet = proxy.layers[1].anim_puppet.as_deref().expect("proxy anim_puppet");
        assert_near(p_puppet.expansion, 2.0);
        assert_eq!(p_puppet.pins[0].src, [25.0, 15.0]);
        assert_near(p_puppet.pins[0].dx.keys[0].value, 6.0);
        assert_near(p_puppet.pins[0].dy.keys[0].value, -4.0);
        assert_near(p_puppet.pins[0].rotate.keys[0].value, 30.0);
    }

    #[test]
    fn interactive_proxy_scales_anim_fx_motion_and_puppet_pixel_parameters() {
        use photocraft_doc::puppet::MAX_PUPPET_COORD_PX;
        use photocraft_doc::{
            AnimFxCelShading, AnimFxDrift, AnimFxLineBoil, AnimFxMask, AnimFxTurbulence, AnimFxWater, AnimFxWave, CameraInterp, ScalarKey,
        };

        let mut doc = two_colors(Size::new(200, 120), SampleType::U8);
        let mut mask = LayerMask::reveal_all();
        mask.feather = 6.0;
        doc.layers[1].mask = Some(mask);

        let mut motion_mask = AnimFxMask::full_motion();
        motion_mask.feather_px = 8.0;
        doc.layers[1].anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 20.0,
                wavelength_px: 100.0,
                frequency_hz: 1.5,
                angle_deg: 45.0,
                ..Default::default()
            },
            turbulence: AnimFxTurbulence {
                enabled: true,
                strength_px: 12.0,
                scale_px: 80.0,
                speed_hz: 0.75,
                ..Default::default()
            },
            line_boil: AnimFxLineBoil { enabled: true, amplitude_px: 4.0, scale_px: 24.0, ..Default::default() },
            drift: AnimFxDrift { enabled: true, speed_x_px_s: 60.0, speed_y_px_s: -20.0, ..Default::default() },
            cel_shading: AnimFxCelShading {
                enabled: true,
                light_angle_deg: 225.0,
                shadow_width_px: 16.0,
                rim_width_px: 6.0,
                ..Default::default()
            },
            water: AnimFxWater { enabled: true, wave_amplitude_px: 10.0, wave_frequency: 14.0, ..Default::default() },
            motion_mask: Some(motion_mask),
            ..Default::default()
        }));

        let mut motion = LayerMotion { enabled: true, pivot: Some([40.0, 20.0]), ..Default::default() };
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 30.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 0, value: 90.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::FxWaveAmplitude, ScalarKey { frame: 0, value: 16.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::FxWaveFrequency, ScalarKey { frame: 0, value: 2.5, interp: CameraInterp::Linear, breakdown: false });
        doc.layers[1].anim_motion = Some(Box::new(motion));

        let mut puppet = LayerPuppet { expansion: 4.0, ..Default::default() };
        let pin = puppet.add_pin([50.0, 30.0], Some("Pin".into())).expect("pin");
        if let Some(t) = puppet.pin_mut(pin) {
            t.dx.set_key(ScalarKey { frame: 0, value: 12.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 0, value: -8.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.rotate.set_key(ScalarKey { frame: 0, value: 30.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -36_000.0, 36_000.0);
        }
        doc.layers[1].anim_puppet = Some(Box::new(puppet));

        assert!(interactive_proxy_eligible(&doc));
        let proxy = interactive_proxy_document(&doc, 2);
        assert_eq!((proxy.size.width, proxy.size.height), (100, 60));
        assert_proxy_anim_fx(&proxy);
        assert_proxy_motion_and_puppet(&proxy);

        // Layer effects and enabled nonempty vector masks disqualify interactive_proxy_eligible.
        doc.layers[1].effects.items.push(Effect::default_drop_shadow());
        doc.layers[1].effects.enabled = true;
        assert!(!interactive_proxy_eligible(&doc));
        doc.layers[1].effects.enabled = false;
        assert!(interactive_proxy_eligible(&doc));

        let mut vm = VectorMask::new(Path::new(vec![Subpath::polygon(&[(10.0, 10.0), (50.0, 10.0), (50.0, 50.0)])]));
        doc.layers[1].vector_mask = Some(vm.clone());
        assert!(!interactive_proxy_eligible(&doc));
        vm.enabled = false;
        doc.layers[1].vector_mask = Some(vm);
        assert!(interactive_proxy_eligible(&doc));
    }

    #[test]
    fn layer_style_proxy_scales_effect_pixel_params_without_changing_proxy_faithful() {
        use photocraft_color::BlendMode;
        use photocraft_doc::{Bevel, FxCommon, FxPaint, Glow, Shadow, StrokeFx, StrokePosition};

        let mut doc = two_colors(Size::new(200, 120), SampleType::U8);
        let l = &mut doc.layers[1];
        l.effects.enabled = true;
        l.effects.reference = Some((20.0, 40.0));
        l.effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon::new(BlendMode::Multiply, 0.75),
            color: Color::BLACK,
            angle: 120.0,
            use_global_light: false,
            distance: 10.0,
            spread: 0.2,
            size: 16.0,
            contour: Default::default(),
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        l.effects.items.push(Effect::OuterGlow(Glow {
            common: FxCommon::new(BlendMode::Screen, 0.8),
            paint: FxPaint::Color(Color::WHITE),
            technique: Default::default(),
            spread: 0.1,
            size: 12.0,
            contour: Default::default(),
            anti_alias: false,
            range: 0.5,
            jitter: 0.0,
            noise: 0.0,
            source: Default::default(),
        }));
        l.effects.items.push(Effect::Stroke(StrokeFx {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            size: 8.0,
            position: StrokePosition::Outside,
            paint: FxPaint::Color(Color::rgb(1.0, 0.0, 0.0)),
            overprint: false,
        }));
        l.effects.items.push(Effect::Stroke(StrokeFx {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            size: 1.0,
            position: StrokePosition::Inside,
            paint: FxPaint::Color(Color::rgb(0.0, 1.0, 0.0)),
            overprint: false,
        }));
        l.effects.items.push(Effect::BevelEmboss(Bevel {
            enabled: true,
            style: Default::default(),
            technique: Default::default(),
            depth: 1.0,
            up: true,
            size: 14.0,
            soften: 6.0,
            angle: 120.0,
            altitude: 30.0,
            use_global_light: false,
            gloss_contour: Default::default(),
            gloss_anti_alias: false,
            highlight: FxCommon::new(BlendMode::Screen, 0.75),
            highlight_color: Color::WHITE,
            shadow: FxCommon::new(BlendMode::Multiply, 0.75),
            shadow_color: Color::BLACK,
            contour: None,
            texture: None,
        }));

        assert!(!proxy_faithful(&doc));
        assert!(!interactive_proxy_eligible(&doc));

        let proxy = layer_style_proxy_document(&doc, 2);
        assert_eq!((proxy.size.width, proxy.size.height), (100, 60));
        assert!(!proxy_faithful(&doc));
        assert!(!interactive_proxy_eligible(&doc));

        let fx = &proxy.layers[1].effects;
        assert_eq!(fx.reference, Some((10.0, 20.0)));
        match &fx.items[0] {
            Effect::DropShadow(s) => {
                assert_eq!(s.distance, 5.0);
                assert_eq!(s.size, 8.0);
            }
            other => panic!("expected DropShadow, got {other:?}"),
        }
        match &fx.items[1] {
            Effect::OuterGlow(g) => assert_eq!(g.size, 6.0),
            other => panic!("expected OuterGlow, got {other:?}"),
        }
        match &fx.items[2] {
            Effect::Stroke(st) => assert_eq!(st.size, 4.0),
            other => panic!("expected Stroke, got {other:?}"),
        }
        match &fx.items[3] {
            Effect::Stroke(st) => assert_eq!(st.size, 1.0, "non-zero stroke must clamp >= 1.0"),
            other => panic!("expected thin Stroke, got {other:?}"),
        }
        match &fx.items[4] {
            Effect::BevelEmboss(b) => {
                assert_eq!(b.size, 7.0);
                assert_eq!(b.soften, 3.0);
            }
            other => panic!("expected BevelEmboss, got {other:?}"),
        }
    }
}
