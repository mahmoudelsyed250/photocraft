//! What a document shows on one frame: [`Document::frame_at`], [`Document::props_at`] and
//! [`Document::frame_stamp`].
//!
//! A video layer's `content` is only a cache of the drawing at the playhead (kept in sync by the
//! engine). Every renderer, exporter and save path that must not depend on the playhead asks for a
//! resolved document instead: `frame_at(frame)` replaces each video layer's content with the
//! drawing the exposure shows there and applies the frame's overrides.
//!
//! Resolving is free for a still document: a document whose layers hold no `video` is returned
//! borrowed. Only a document with at least one animated layer is cloned (plan X3). A clone shares
//! every pixel tile with the original (surfaces are copy-on-write), so the cost is the layer tree,
//! not the image.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::adjust::{Adjustment, CurvePoint, GradientSource, HueRange, LevelsChannel, LutSource};
use crate::effects::{Bevel, BevelContour, BevelTexture, Contour, Effect, FxCommon, FxPaint, Glow, Gradient, GradientInterpolation, Shadow};
use crate::{BlendMode, Document, Effects, Fill, Layer, LayerContent, LayerMask, MAX_GROUP_DEPTH, Path, VectorMask, VideoData};

/// A layer's properties on one frame: its own values unless a frame override replaces them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameProps {
    pub visible: bool,
    pub opacity: f32,
    pub blend: BlendMode,
    /// Whether the layer's procedural Anim FX are switched on at this frame (`false` without any).
    pub fx_enabled: bool,
}

/// A document resolved to one frame.
#[derive(Debug)]
pub enum FrameAt<'a> {
    /// The document has nothing to resolve; render it as it is.
    Borrowed(&'a Document),
    /// A resolved copy: video layers show the frame's drawings and its overrides are applied.
    Owned(Box<Document>),
}

impl FrameAt<'_> {
    pub fn doc(&self) -> &Document {
        match self {
            FrameAt::Borrowed(d) => d,
            FrameAt::Owned(d) => d,
        }
    }

    /// The document by value, cloning it when it was borrowed.
    pub fn into_owned(self) -> Document {
        match self {
            FrameAt::Borrowed(d) => d.clone(),
            FrameAt::Owned(d) => *d,
        }
    }
}

impl Document {
    /// The document as it looks on `frame`: video layers show that frame's drawings and its
    /// overrides are applied. Borrowed when no layer holds a video stack.
    ///
    /// A frame past the end of a track holds its last drawing, as `video_cmds::sync` does, so the
    /// result agrees with what the playhead showed.
    pub fn frame_at(&self, frame: usize) -> FrameAt<'_> {
        if !any_video(&self.layers) {
            return FrameAt::Borrowed(self);
        }
        let mut doc = self.clone();
        for layer in &mut doc.layers {
            resolve_layer(layer, frame, 0);
        }
        FrameAt::Owned(Box::new(doc))
    }

    /// `frame_at` at the timeline playhead (frame 0 without a timeline).
    pub fn frame_resolved(&self) -> FrameAt<'_> {
        self.frame_at(self.timeline.as_ref().map_or(0, |t| t.current))
    }

    /// Whether any layer, at any depth, holds a video (2D animation) stack. Saves use it to skip
    /// the resolving copy for a still document.
    pub fn has_video_layers(&self) -> bool {
        any_video(&self.layers)
    }

    /// The layer's visible/opacity/blend on `frame`: its own values, with any frame override
    /// applied. A non-finite stored opacity is ignored rather than reaching the compositor.
    pub fn props_at(&self, layer: &Layer, frame: usize) -> FrameProps {
        let mut props = layer_props(layer);
        let Some(v) = &layer.video else { return props };
        let Some(at) = v.resolved_source_frame(frame) else { return props };
        let Some(o) = v.overrides.at(at) else { return props };
        if let Some(visible) = o.visible {
            props.visible = visible;
        }
        if let Some(opacity) = o.opacity.filter(|o| o.is_finite()) {
            props.opacity = opacity.clamp(0.0, 1.0);
        }
        if let Some(blend) = o.blend {
            props.blend = blend;
        }
        if let Some(fx_en) = o.fx_enabled {
            props.fx_enabled = fx_en;
        }
        props
    }

    /// A content-based hash of everything visible on `frame`, independent of playhead position
    /// and global video track epochs so held frames share the same key and editing frame N leaves
    /// cached frames M != N valid. Includes static layers, masks, effects, and active cel tiles.
    pub fn content_stamp(&self, frame: usize) -> u64 {
        let mut h = DefaultHasher::new();
        self.id.hash(&mut h);
        self.size.width.hash(&mut h);
        self.size.height.hash(&mut h);
        (self.mode as u8).hash(&mut h);
        (self.depth as u8).hash(&mut h);
        self.icc_profile.as_ref().map(|b| (Arc::as_ptr(b) as usize, b.len())).hash(&mut h);
        self.global_light.angle.to_bits().hash(&mut h);
        self.global_light.altitude.to_bits().hash(&mut h);
        self.color_table.is_some().hash(&mut h);
        self.duotone.is_some().hash(&mut h);
        let fps = self.timeline.as_ref().map_or(24.0, |t| t.fps);
        let scene_duration = self.timeline.as_ref().map_or(24, |t| t.duration.max(1));
        let timeline_step = self.timeline.as_ref().map_or(1, |t| t.step.max(1));
        if let Some(cam) = self.active_camera_at(frame).filter(|c| c.enabled) {
            1u8.hash(&mut h);
            cam.id.hash(&mut h);
            cam.aspect_preset.hash(&mut h);
            cam.hash_transform_tracks(&mut h);
            cam.eval_final_at(frame, fps).hash_into(&mut h);
            cam.motion_blur.hash_into(&mut h);
            cam.multiplane.hash_into(&mut h);
            if cam.multiplane.enabled {
                cam.multiplane.eval_depth_at(frame).hash_into(&mut h);
            }
            if cam.motion_blur.enabled && cam.motion_blur.shutter_angle > 0.0 {
                let half = 0.5 * f64::from(cam.motion_blur.shutter_angle) / 360.0;
                cam.eval_final_at_f64((frame as f64) - half, fps).hash_into(&mut h);
                cam.eval_final_at_f64((frame as f64) + half, fps).hash_into(&mut h);
            }
            cam.post_fx.hash_into(&mut h);
            cam.particles.hash_into(&mut h);
            cam.hash_fx_at(frame, &mut h);
            let eff_post_fx = cam.eval_post_fx_at(frame);
            if cam.has_active_particles_at(frame)
                || (eff_post_fx.is_active() && eff_post_fx.film_grain.enabled && eff_post_fx.film_grain.animated)
            {
                frame.hash(&mut h);
            }
        } else {
            0u8.hash(&mut h);
        }
        let mut stack: Vec<(&Layer, usize)> = self.layers.iter().map(|l| (l, 0usize)).collect();
        while let Some((l, depth)) = stack.pop() {
            self.hash_layer_into_stamp(l, frame, fps, scene_duration, timeline_step, &mut h);
            if depth < MAX_GROUP_DEPTH
                && let LayerContent::Group(g) = &l.content
            {
                for child in &g.children {
                    stack.push((child, depth + 1));
                }
            }
        }
        h.finish()
    }

    fn hash_layer_into_stamp(&self, l: &Layer, frame: usize, fps: f32, scene_duration: usize, timeline_step: u32, h: &mut impl Hasher) {
        l.id.hash(h);
        let props = self.props_at(l, frame);
        props.visible.hash(h);
        canon_f32_bits(props.opacity).hash(h);
        (props.blend as u8).hash(h);
        props.fx_enabled.hash(h);
        if let Some(fx) = l.anim_fx.as_deref() {
            true.hash(h);
            fx.hash_scalars_into(h);
            if let Some(m) = &fx.motion_mask {
                hash_surface_ptrs(&m.surface, h);
            }
            // Only running effects make the stamp depend on time, so held frames keep sharing it.
            if props.fx_enabled && fx.has_any_effect() {
                let eff_fx: std::borrow::Cow<'_, crate::LayerAnimFx> =
                    if let Some(m) = l.anim_motion.as_deref().filter(|m| m.is_active() && m.has_fx_keys()) {
                        std::borrow::Cow::Owned(m.eval_fx_at(fx, frame))
                    } else {
                        std::borrow::Cow::Borrowed(fx)
                    };
                let (phase, env) = eff_fx.timing.eval_time_and_envelope_stepped(frame, fps, scene_duration, timeline_step);
                if eff_fx.uses_continuous_phase() {
                    canon_f32_bits(phase).hash(h);
                }
                canon_f32_bits(env).hash(h);
                if eff_fx.wave.enabled && eff_fx.wave.sync_camera_wind {
                    let q_frame = eff_fx.timing.effective_step_frame(frame, timeline_step);
                    let layer_z = l
                        .anim_motion
                        .as_deref()
                        .filter(|m| m.is_active())
                        .and_then(|m| m.eval_transform_at(frame, l.z_depth).depth_z)
                        .unwrap_or(l.z_depth);
                    let wind_bits = crate::anim_fx::eval_camera_wind_at(self, layer_z, q_frame, fps).map(|w| canon_f32_bits(w.total_wind_x));
                    wind_bits.hash(h);
                }
                if eff_fx.line_boil.enabled {
                    eff_fx.line_boil.eval_step_seed(frame, timeline_step).hash(h);
                }
            }
        } else {
            false.hash(h);
        }
        if let Some(m) = l.anim_motion.as_deref().filter(|m| m.is_active()) {
            true.hash(h);
            m.hash_at(frame, l.z_depth, h);
        } else {
            false.hash(h);
        }
        if let Some(p) = l.anim_puppet.as_deref().filter(|p| p.is_active()) {
            true.hash(h);
            p.hash_at(frame, h);
        } else {
            false.hash(h);
        }
        canon_f32_bits(l.fill_opacity).hash(h);
        l.clipped.hash(h);
        l.track_matte.hash(h);
        l.matte_hidden.hash(h);
        l.ignore_camera.hash(h);
        canon_f32_bits(l.z_depth).hash(h);
        l.maintain_size.hash(h);
        l.excluded_channels.hash(h);
        l.advanced.hash(h);
        l.blend_if.hash(h);
        hash_effects(&l.effects, h);
        hash_layer_mask(&l.mask, h);
        hash_vector_mask(&l.vector_mask, h);
        if let Some(fc) = &l.fill_cache {
            true.hash(h);
            hash_surface_ptrs(&fc.surface, h);
        } else {
            false.hash(h);
        }
        if let Some(v) = &l.video {
            true.hash(h);
            hash_video_at(v, frame, h);
        } else {
            false.hash(h);
            match &l.content {
                LayerContent::Smart(sm) if sm.precomp.is_some() => {
                    if let Some(pc) = sm.precomp {
                        hash_precomp_content(sm, pc, frame, fps, h);
                    }
                }
                other => hash_layer_content(other, h),
            }
        }
    }

    /// A hash of everything the frame shows: layer identity, static content, properties, and for
    /// each video layer its change counter, length, cel and override at that frame. Two calls give
    /// the same stamp until something visible on the frame changes; damage detection compares it.
    pub fn frame_stamp(&self, frame: usize) -> u64 {
        let mut h = DefaultHasher::new();
        self.content_stamp(frame).hash(&mut h);
        frame.hash(&mut h);
        let mut stack: Vec<(&Layer, usize)> = self.layers.iter().map(|l| (l, 0usize)).collect();
        while let Some((l, depth)) = stack.pop() {
            if let Some(v) = &l.video {
                v.epoch.hash(&mut h);
                v.exposure.len().hash(&mut h);
                v.live_loop.hash(&mut h);
            }
            if let LayerContent::Smart(sm) = &l.content
                && let Some(pc) = sm.precomp
            {
                pc.mode.hash(&mut h);
                pc.start_offset.hash(&mut h);
                canon_f32_bits(pc.speed).hash(&mut h);
                pc.hold_frame.hash(&mut h);
                pc.source_frames.hash(&mut h);
                canon_f32_bits(pc.source_fps).hash(&mut h);
            }
            if depth < MAX_GROUP_DEPTH
                && let LayerContent::Group(g) = &l.content
            {
                for child in &g.children {
                    stack.push((child, depth + 1));
                }
            }
        }
        h.finish()
    }
}

fn hash_surface_ptrs(s: &crate::Surface, h: &mut impl Hasher) {
    let f = s.format();
    (f.mode as u8).hash(h);
    (f.sample as u8).hash(h);
    f.alpha.hash(h);
    s.default_bytes().hash(h);
    for (coord, tile) in s.tiles() {
        coord.tx.hash(h);
        coord.ty.hash(h);
        (std::sync::Arc::as_ptr(tile) as usize).hash(h);
    }
}

fn canon_f32_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn canon_f64_bits(v: f64) -> u64 {
    if v.is_nan() || v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() }
}

fn hash_f32_slice(vals: &[f32], h: &mut impl Hasher) {
    for &v in vals {
        canon_f32_bits(v).hash(h);
    }
}

fn hash_color(c: &photocraft_color::Color, h: &mut impl Hasher) {
    (c.mode as u8).hash(h);
    hash_f32_slice(&c.c, h);
    canon_f32_bits(c.alpha).hash(h);
}

fn hash_point(p: photocraft_geom::Point, h: &mut impl Hasher) {
    canon_f64_bits(p.x).hash(h);
    canon_f64_bits(p.y).hash(h);
}

fn hash_path(path: &Path, h: &mut impl Hasher) {
    (path.fill_rule as u8).hash(h);
    path.inverted.hash(h);
    path.subpaths.len().hash(h);
    for sp in &path.subpaths {
        sp.closed.hash(h);
        (sp.op as u8).hash(h);
        sp.knots.len().hash(h);
        for k in &sp.knots {
            hash_point(k.anchor, h);
            hash_point(k.in_ctrl, h);
            hash_point(k.out_ctrl, h);
            k.smooth.hash(h);
        }
    }
}

fn hash_layer_mask(mask: &Option<LayerMask>, h: &mut impl Hasher) {
    if let Some(m) = mask {
        true.hash(h);
        m.enabled.hash(h);
        m.linked.hash(h);
        canon_f32_bits(m.density).hash(h);
        canon_f32_bits(m.feather).hash(h);
        hash_surface_ptrs(&m.surface, h);
    } else {
        false.hash(h);
    }
}

fn hash_vector_mask(mask: &Option<VectorMask>, h: &mut impl Hasher) {
    if let Some(vm) = mask {
        true.hash(h);
        vm.enabled.hash(h);
        vm.linked.hash(h);
        canon_f32_bits(vm.density).hash(h);
        canon_f32_bits(vm.feather).hash(h);
        hash_path(&vm.path, h);
    } else {
        false.hash(h);
    }
}

fn hash_video_at(v: &VideoData, frame: usize, h: &mut impl Hasher) {
    v.show_altered.hash(h);
    let Some(at) = v.resolved_source_frame(frame) else {
        Some(crate::CelId::EMPTY).hash(h);
        Option::<u32>::None.hash(h);
        false.hash(h);
        if let Some(blank) = v.cel(crate::CelId::EMPTY) {
            hash_surface_ptrs(&blank.surface, h);
        }
        return;
    };
    let cel_id = v.cel_at(at);
    cel_id.hash(h);
    cel_id.and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index).hash(h);
    if let Some(seq) = &v.linked {
        true.hash(h);
        (Arc::as_ptr(seq) as usize).hash(h);
        seq.files.len().hash(h);
        seq.center_align.hash(h);
        canon_f64_bits(seq.scale).hash(h);
        for m in seq.transform {
            canon_f64_bits(m).hash(h);
        }
    } else {
        false.hash(h);
    }
    let shown = if v.show_altered || v.original_frames.is_none() {
        v.frame(at)
    } else {
        v.original_frames.as_ref().and_then(|f| f.get(at))
    };
    if let Some(surface) = shown {
        hash_surface_ptrs(surface, h);
    }
}

fn hash_fx_common(c: &FxCommon, h: &mut impl Hasher) {
    c.enabled.hash(h);
    (c.blend as u8).hash(h);
    canon_f32_bits(c.opacity).hash(h);
}

fn hash_curve_points(pts: &[CurvePoint], h: &mut impl Hasher) {
    pts.len().hash(h);
    for p in pts {
        canon_f32_bits(p.input).hash(h);
        canon_f32_bits(p.output).hash(h);
    }
}

fn hash_contour(c: &Contour, h: &mut impl Hasher) {
    match c {
        Contour::Linear => 0u8.hash(h),
        Contour::Custom { name, points, corners } => {
            1u8.hash(h);
            name.hash(h);
            hash_curve_points(points, h);
            corners.hash(h);
        }
    }
}

fn hash_gradient(g: &Gradient, h: &mut impl Hasher) {
    g.stops.len().hash(h);
    for (loc, col) in &g.stops {
        canon_f32_bits(*loc).hash(h);
        hash_color(col, h);
    }
    g.opacity_stops.len().hash(h);
    for (loc, op) in &g.opacity_stops {
        canon_f32_bits(*loc).hash(h);
        canon_f32_bits(*op).hash(h);
    }
    (g.style as u8).hash(h);
    canon_f32_bits(g.angle).hash(h);
    canon_f32_bits(g.scale).hash(h);
    g.reverse.hash(h);
    g.align.hash(h);
    canon_f32_bits(g.offset.0).hash(h);
    canon_f32_bits(g.offset.1).hash(h);
}

fn hash_opt_gradient_interp(interp: &Option<GradientInterpolation>, h: &mut impl Hasher) {
    if let Some(gi) = interp {
        true.hash(h);
        gi.method.hash(h);
        canon_f32_bits(gi.smoothness).hash(h);
        gi.stops.len().hash(h);
        for (loc, col) in &gi.stops {
            canon_f32_bits(*loc).hash(h);
            hash_color(col, h);
        }
    } else {
        false.hash(h);
    }
}

fn hash_fx_paint(p: &FxPaint, h: &mut impl Hasher) {
    match p {
        FxPaint::Color(c) => {
            0u8.hash(h);
            hash_color(c, h);
        }
        FxPaint::Gradient(g) => {
            1u8.hash(h);
            hash_gradient(g, h);
        }
        FxPaint::Pattern { name, id, scale } => {
            2u8.hash(h);
            name.hash(h);
            id.hash(h);
            canon_f32_bits(*scale).hash(h);
        }
    }
}

fn hash_shadow(s: &Shadow, h: &mut impl Hasher) {
    hash_fx_common(&s.common, h);
    hash_color(&s.color, h);
    canon_f32_bits(s.angle).hash(h);
    s.use_global_light.hash(h);
    canon_f32_bits(s.distance).hash(h);
    canon_f32_bits(s.spread).hash(h);
    canon_f32_bits(s.size).hash(h);
    hash_contour(&s.contour, h);
    s.anti_alias.hash(h);
    canon_f32_bits(s.noise).hash(h);
    s.knocks_out.hash(h);
}

fn hash_glow(g: &Glow, h: &mut impl Hasher) {
    hash_fx_common(&g.common, h);
    hash_fx_paint(&g.paint, h);
    (g.technique as u8).hash(h);
    canon_f32_bits(g.spread).hash(h);
    canon_f32_bits(g.size).hash(h);
    hash_contour(&g.contour, h);
    g.anti_alias.hash(h);
    canon_f32_bits(g.range).hash(h);
    canon_f32_bits(g.jitter).hash(h);
    canon_f32_bits(g.noise).hash(h);
    (g.source as u8).hash(h);
}

fn hash_bevel_contour(bc: &Option<BevelContour>, h: &mut impl Hasher) {
    if let Some(c) = bc {
        true.hash(h);
        hash_contour(&c.contour, h);
        canon_f32_bits(c.range).hash(h);
        c.anti_alias.hash(h);
    } else {
        false.hash(h);
    }
}

fn hash_bevel_texture(bt: &Option<BevelTexture>, h: &mut impl Hasher) {
    if let Some(t) = bt {
        true.hash(h);
        t.name.hash(h);
        t.id.hash(h);
        canon_f32_bits(t.scale).hash(h);
        canon_f32_bits(t.depth).hash(h);
        t.invert.hash(h);
        t.link.hash(h);
        canon_f32_bits(t.phase.0).hash(h);
        canon_f32_bits(t.phase.1).hash(h);
    } else {
        false.hash(h);
    }
}

fn hash_bevel(b: &Bevel, h: &mut impl Hasher) {
    b.enabled.hash(h);
    (b.style as u8).hash(h);
    (b.technique as u8).hash(h);
    canon_f32_bits(b.depth).hash(h);
    b.up.hash(h);
    canon_f32_bits(b.size).hash(h);
    canon_f32_bits(b.soften).hash(h);
    canon_f32_bits(b.angle).hash(h);
    canon_f32_bits(b.altitude).hash(h);
    b.use_global_light.hash(h);
    hash_contour(&b.gloss_contour, h);
    b.gloss_anti_alias.hash(h);
    hash_fx_common(&b.highlight, h);
    hash_color(&b.highlight_color, h);
    hash_fx_common(&b.shadow, h);
    hash_color(&b.shadow_color, h);
    hash_bevel_contour(&b.contour, h);
    hash_bevel_texture(&b.texture, h);
}

fn hash_effect(effect: &Effect, h: &mut impl Hasher) {
    match effect {
        Effect::DropShadow(s) => {
            0u8.hash(h);
            hash_shadow(s, h);
        }
        Effect::InnerShadow(s) => {
            1u8.hash(h);
            hash_shadow(s, h);
        }
        Effect::OuterGlow(g) => {
            2u8.hash(h);
            hash_glow(g, h);
        }
        Effect::InnerGlow(g) => {
            3u8.hash(h);
            hash_glow(g, h);
        }
        Effect::Stroke(st) => {
            4u8.hash(h);
            hash_fx_common(&st.common, h);
            canon_f32_bits(st.size).hash(h);
            (st.position as u8).hash(h);
            hash_fx_paint(&st.paint, h);
            st.overprint.hash(h);
        }
        Effect::ColorOverlay { common, color } => {
            5u8.hash(h);
            hash_fx_common(common, h);
            hash_color(color, h);
        }
        Effect::GradientOverlay { common, gradient, dither, interpolation } => {
            6u8.hash(h);
            hash_fx_common(common, h);
            hash_gradient(gradient, h);
            dither.hash(h);
            hash_opt_gradient_interp(interpolation, h);
        }
        Effect::PatternOverlay { common, name, id, scale, angle, link, phase } => {
            7u8.hash(h);
            hash_fx_common(common, h);
            name.hash(h);
            id.hash(h);
            canon_f32_bits(*scale).hash(h);
            canon_f32_bits(*angle).hash(h);
            link.hash(h);
            canon_f32_bits(phase.0).hash(h);
            canon_f32_bits(phase.1).hash(h);
        }
        Effect::Satin(sa) => {
            8u8.hash(h);
            hash_fx_common(&sa.common, h);
            hash_color(&sa.color, h);
            canon_f32_bits(sa.angle).hash(h);
            canon_f32_bits(sa.distance).hash(h);
            canon_f32_bits(sa.size).hash(h);
            hash_contour(&sa.contour, h);
            sa.anti_alias.hash(h);
            sa.invert.hash(h);
        }
        Effect::BevelEmboss(b) => {
            9u8.hash(h);
            hash_bevel(b, h);
        }
    }
}

fn hash_effects(effects: &Effects, h: &mut impl Hasher) {
    effects.enabled.hash(h);
    if let Some((rx, ry)) = effects.reference {
        true.hash(h);
        canon_f64_bits(rx).hash(h);
        canon_f64_bits(ry).hash(h);
    } else {
        false.hash(h);
    }
    effects.items.len().hash(h);
    for item in &effects.items {
        hash_effect(item, h);
    }
}

fn hash_fill(fill: &Fill, h: &mut impl Hasher) {
    match fill {
        Fill::Solid(c) => {
            0u8.hash(h);
            hash_color(c, h);
        }
        Fill::Gradient { stops, angle, scale, style, reverse, opacity_stops, midpoints, offset, dither, align } => {
            1u8.hash(h);
            stops.len().hash(h);
            for (loc, col) in stops {
                canon_f32_bits(*loc).hash(h);
                hash_color(col, h);
            }
            canon_f32_bits(*angle).hash(h);
            canon_f32_bits(*scale).hash(h);
            (*style as u8).hash(h);
            reverse.hash(h);
            opacity_stops.len().hash(h);
            for (loc, op) in opacity_stops {
                canon_f32_bits(*loc).hash(h);
                canon_f32_bits(*op).hash(h);
            }
            midpoints.len().hash(h);
            hash_f32_slice(midpoints, h);
            canon_f32_bits(offset.0).hash(h);
            canon_f32_bits(offset.1).hash(h);
            dither.hash(h);
            align.hash(h);
        }
        Fill::Pattern { name, scale, id, angle, link, phase } => {
            2u8.hash(h);
            name.hash(h);
            canon_f32_bits(*scale).hash(h);
            id.hash(h);
            canon_f32_bits(*angle).hash(h);
            link.hash(h);
            canon_f32_bits(phase.0).hash(h);
            canon_f32_bits(phase.1).hash(h);
        }
    }
}

fn hash_levels_channel(ch: &LevelsChannel, h: &mut impl Hasher) {
    canon_f32_bits(ch.in_black).hash(h);
    canon_f32_bits(ch.in_white).hash(h);
    canon_f32_bits(ch.gamma).hash(h);
    canon_f32_bits(ch.out_black).hash(h);
    canon_f32_bits(ch.out_white).hash(h);
}

fn hash_hue_range(r: &HueRange, h: &mut impl Hasher) {
    canon_f32_bits(r.hue).hash(h);
    canon_f32_bits(r.saturation).hash(h);
    canon_f32_bits(r.lightness).hash(h);
    hash_f32_slice(&r.bounds, h);
}

fn hash_f32_rgb_stops(stops: &[(f32, [f32; 3])], h: &mut impl Hasher) {
    stops.len().hash(h);
    for (loc, rgb) in stops {
        canon_f32_bits(*loc).hash(h);
        hash_f32_slice(rgb, h);
    }
}

fn hash_gradient_source(src: &Option<GradientSource>, h: &mut impl Hasher) {
    if let Some(s) = src {
        true.hash(h);
        hash_f32_rgb_stops(&s.stops, h);
        s.midpoints.len().hash(h);
        hash_f32_slice(&s.midpoints, h);
        canon_f32_bits(s.smoothness).hash(h);
        s.method.hash(h);
    } else {
        false.hash(h);
    }
}

fn hash_lut_source(src: &Option<LutSource>, h: &mut impl Hasher) {
    if let Some(s) = src {
        true.hash(h);
        (s.format as u8).hash(h);
        (Arc::as_ptr(&s.bytes) as usize).hash(h);
        s.bytes.len().hash(h);
    } else {
        false.hash(h);
    }
}

fn hash_adjustment(adj: &Adjustment, h: &mut impl Hasher) {
    match adj {
        Adjustment::BrightnessContrast { brightness, contrast, legacy } => {
            0u8.hash(h);
            canon_f32_bits(*brightness).hash(h);
            canon_f32_bits(*contrast).hash(h);
            legacy.hash(h);
        }
        Adjustment::Levels { master, per_channel, space, black } => {
            1u8.hash(h);
            hash_levels_channel(master, h);
            for ch in per_channel {
                hash_levels_channel(ch, h);
            }
            (*space as u8).hash(h);
            hash_levels_channel(black, h);
        }
        Adjustment::Curves { master, per_channel, space, black, pencil } => {
            2u8.hash(h);
            hash_curve_points(master, h);
            for ch in per_channel {
                hash_curve_points(ch, h);
            }
            (*space as u8).hash(h);
            hash_curve_points(black, h);
            pencil.hash(h);
        }
        Adjustment::Exposure { exposure, offset, gamma } => {
            3u8.hash(h);
            canon_f32_bits(*exposure).hash(h);
            canon_f32_bits(*offset).hash(h);
            canon_f32_bits(*gamma).hash(h);
        }
        Adjustment::Vibrance { vibrance, saturation } => {
            4u8.hash(h);
            canon_f32_bits(*vibrance).hash(h);
            canon_f32_bits(*saturation).hash(h);
        }
        Adjustment::HueSaturation { hue, saturation, lightness, colorize, ranges } => {
            5u8.hash(h);
            canon_f32_bits(*hue).hash(h);
            canon_f32_bits(*saturation).hash(h);
            canon_f32_bits(*lightness).hash(h);
            colorize.hash(h);
            for r in ranges {
                hash_hue_range(r, h);
            }
        }
        Adjustment::ColorBalance { shadows, midtones, highlights, preserve_luminosity } => {
            6u8.hash(h);
            hash_f32_slice(shadows, h);
            hash_f32_slice(midtones, h);
            hash_f32_slice(highlights, h);
            preserve_luminosity.hash(h);
        }
        Adjustment::BlackWhite { weights, tint } => {
            7u8.hash(h);
            hash_f32_slice(weights, h);
            if let Some(t) = tint {
                true.hash(h);
                hash_f32_slice(t, h);
            } else {
                false.hash(h);
            }
        }
        Adjustment::PhotoFilter { color, density, preserve_luminosity } => {
            8u8.hash(h);
            hash_f32_slice(color, h);
            canon_f32_bits(*density).hash(h);
            preserve_luminosity.hash(h);
        }
        Adjustment::ChannelMixer { matrix, monochrome } => {
            9u8.hash(h);
            for row in matrix {
                hash_f32_slice(row, h);
            }
            monochrome.hash(h);
        }
        Adjustment::ColorLookup { name, lut, size, tetrahedral, dither, source } => {
            10u8.hash(h);
            name.hash(h);
            lut.as_ref().map(|arc| (Arc::as_ptr(arc) as usize, arc.len())).hash(h);
            size.hash(h);
            tetrahedral.hash(h);
            dither.hash(h);
            hash_lut_source(source, h);
        }
        Adjustment::Invert => 11u8.hash(h),
        Adjustment::Posterize { levels } => {
            12u8.hash(h);
            levels.hash(h);
        }
        Adjustment::Threshold { level } => {
            13u8.hash(h);
            canon_f32_bits(*level).hash(h);
        }
        Adjustment::GradientMap { stops, reverse, dither, source } => {
            14u8.hash(h);
            hash_f32_rgb_stops(stops, h);
            reverse.hash(h);
            dither.hash(h);
            hash_gradient_source(source, h);
        }
        Adjustment::SelectiveColor { relative, adjustments } => {
            15u8.hash(h);
            relative.hash(h);
            for row in adjustments {
                hash_f32_slice(row, h);
            }
        }
        Adjustment::Unsupported { psd_key, raw } => {
            16u8.hash(h);
            psd_key.hash(h);
            (raw.as_ptr() as usize, raw.len()).hash(h);
        }
    }
}

fn hash_precomp_content(sm: &crate::SmartObject, pc: crate::PreCompTiming, frame: usize, fps: f32, h: &mut impl Hasher) {
    7u8.hash(h);
    sm.contents_id.hash(h);
    match &sm.source {
        crate::SmartSource::Embedded { bytes, .. } => {
            0u8.hash(h);
            (Arc::as_ptr(bytes) as usize).hash(h);
            bytes.len().hash(h);
        }
        crate::SmartSource::Linked { path } => {
            1u8.hash(h);
            path.hash(h);
        }
    }
    for v in sm.transform.m {
        canon_f64_bits(v).hash(h);
    }
    if let Some(p) = &sm.perspective {
        true.hash(h);
        for v in p {
            canon_f64_bits(*v).hash(h);
        }
    } else {
        false.hash(h);
    }
    sm.filters_enabled.hash(h);
    sm.smart_filters.len().hash(h);
    pc.resolve_child_frame(frame, fps).hash(h);
}

fn hash_layer_content(content: &LayerContent, h: &mut impl Hasher) {
    match content {
        LayerContent::Raster(s) => {
            0u8.hash(h);
            hash_surface_ptrs(s, h);
        }
        LayerContent::Group(g) => {
            1u8.hash(h);
            g.children.len().hash(h);
            g.artboard.is_some().hash(h);
        }
        LayerContent::Adjustment(a) => {
            2u8.hash(h);
            hash_adjustment(a, h);
        }
        LayerContent::Fill(f) => {
            3u8.hash(h);
            hash_fill(f, h);
        }
        LayerContent::Text(t) => {
            4u8.hash(h);
            t.text.hash(h);
            t.font_family.hash(h);
            canon_f32_bits(t.size_pt).hash(h);
            hash_color(&t.color, h);
            if let Some(c) = &t.cache {
                hash_surface_ptrs(c, h);
            }
        }
        LayerContent::Shape(s) => {
            5u8.hash(h);
            s.path.subpaths.len().hash(h);
            canon_f32_bits(s.density).hash(h);
            canon_f32_bits(s.feather).hash(h);
            if let Some(c) = &s.cache {
                hash_surface_ptrs(c, h);
            }
        }
        LayerContent::Smart(s) => {
            6u8.hash(h);
            s.contents_id.hash(h);
            s.filters_enabled.hash(h);
            s.smart_filters.len().hash(h);
            if let Some(c) = &s.cache {
                hash_surface_ptrs(c, h);
            }
        }
    }
}

/// Whether any layer, at any depth, holds a video stack. Iterative, so a hostile tree cannot
/// overflow the stack just by being deep (the tree is still depth-limited by
/// [`MAX_GROUP_DEPTH`] elsewhere).
fn any_video(layers: &[Layer]) -> bool {
    let mut stack: Vec<&Layer> = layers.iter().collect();
    while let Some(l) = stack.pop() {
        if l.video.is_some() {
            return true;
        }
        if let LayerContent::Group(g) = &l.content {
            stack.extend(g.children.iter());
        }
    }
    false
}

/// Resolve one layer and, for a group, its children. Bounded by [`MAX_GROUP_DEPTH`] so a tree that
/// bypassed import's limit cannot recurse without end.
fn resolve_layer(layer: &mut Layer, frame: usize, depth: usize) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    if let Some(v) = &layer.video {
        match v.resolved_source_frame(frame) {
            Some(at) => {
                let shown = if v.show_altered || v.original_frames.is_none() {
                    v.frame(at)
                } else {
                    v.original_frames.as_ref().and_then(|f| f.get(at))
                }
                .cloned();
                // Properties come from the frame, before the layer is changed.
                let props = override_props(v, at, layer_props(layer));
                if let Some(surface) = shown
                    && let LayerContent::Raster(s) = &mut layer.content
                {
                    *s = surface;
                }
                layer.visible = props.visible;
                layer.opacity = props.opacity;
                layer.blend = props.blend;
                if let Some(fx) = layer.anim_fx.as_deref_mut() {
                    fx.enabled = props.fx_enabled;
                }
            }
            None => {
                if let LayerContent::Raster(s) = &mut layer.content {
                    let fmt = s.format();
                    *s = v.cel(crate::CelId::EMPTY).map_or_else(|| crate::Surface::new(fmt), |c| c.surface.clone());
                }
            }
        }
    }
    if let LayerContent::Group(g) = &mut layer.content {
        for child in &mut g.children {
            resolve_layer(child, frame, depth + 1);
        }
    }
}

/// `props` with the override stored at `frame` applied.
fn override_props(v: &crate::VideoData, frame: usize, mut props: FrameProps) -> FrameProps {
    let Some(o) = v.overrides.at(frame) else { return props };
    if let Some(visible) = o.visible {
        props.visible = visible;
    }
    if let Some(opacity) = o.opacity.filter(|o| o.is_finite()) {
        props.opacity = opacity.clamp(0.0, 1.0);
    }
    if let Some(blend) = o.blend {
        props.blend = blend;
    }
    if let Some(fx_en) = o.fx_enabled {
        props.fx_enabled = fx_en;
    }
    props
}

/// The layer's own frame properties, before any override.
fn layer_props(layer: &Layer) -> FrameProps {
    FrameProps { visible: layer.visible, opacity: layer.opacity, blend: layer.blend, fx_enabled: layer.anim_fx.as_deref().is_some_and(|fx| fx.enabled) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cel, CelId, ColorMode, FrameOverride, PixelFormat, SampleType, Size, Surface, VideoData};

    fn layer_with(surfaces: Vec<Surface>, exposure: Vec<CelId>) -> Layer {
        let format = surfaces.first().map(Surface::format).unwrap_or(PixelFormat::RGBA8);
        let mut cels = vec![Cel::blank(format)];
        cels.extend(surfaces.into_iter().map(Cel::from_surface));
        let mut layer = Layer::raster("Animation", format);
        layer.video = Some(VideoData::from_cels(cels, exposure, 24.0));
        layer
    }

    fn doc_with(layer: Layer) -> Document {
        let mut doc = Document::new("anim", Size::new(4, 4), ColorMode::Rgb, SampleType::U8);
        doc.layers.push(layer);
        doc
    }

    fn red() -> Surface {
        let mut s = Surface::new(PixelFormat::RGBA8);
        s.write_pixel(0, 0, &[1.0, 0.0, 0.0, 1.0]);
        s
    }

    fn blue() -> Surface {
        let mut s = Surface::new(PixelFormat::RGBA8);
        s.write_pixel(1, 1, &[0.0, 0.0, 1.0, 1.0]);
        s
    }

    fn animated() -> Document {
        doc_with(layer_with(vec![red(), blue()], vec![CelId(1), CelId(2)]))
    }

    #[test]
    fn frame_at_borrows_when_it_can() {
        let plain = Document::new("still", Size::new(2, 2), ColorMode::Rgb, SampleType::U8);
        let at = plain.frame_at(3);
        assert!(matches!(at, FrameAt::Borrowed(_)));
        assert!(std::ptr::eq(at.doc(), &plain), "the still document is not copied");

        let animated = animated();
        assert!(matches!(animated.frame_at(0), FrameAt::Owned(_)));

        // A group without video does not force a copy either.
        let mut nested = Document::new("nested", Size::new(2, 2), ColorMode::Rgb, SampleType::U8);
        nested.layers.push(Layer::group("Group", vec![Layer::raster("Pixel", PixelFormat::RGBA8)]));
        assert!(matches!(nested.frame_at(1), FrameAt::Borrowed(_)));
    }

    #[test]
    fn resolves_the_frame_drawing() {
        let doc = animated();
        let at = doc.frame_at(1);
        let some = at.doc();
        assert_eq!(some.layer(doc.layers[0].id).and_then(Layer::surface).map(|s| s.pixel(1, 1)), Some(vec![0.0, 0.0, 1.0, 1.0]));

        let at = doc.frame_at(0);
        assert_eq!(at.doc().layers[0].surface().map(|s| s.pixel(0, 0)), Some(vec![1.0, 0.0, 0.0, 1.0]));
        // The original is untouched.
        assert_ne!(doc.layers[0].surface().map(|s| s.pixel(1, 1)), Some(vec![0.0, 0.0, 1.0, 1.0]));
    }

    #[test]
    fn a_frame_past_the_end_holds_the_last_drawing() {
        let doc = animated();
        let at = doc.frame_at(99);
        assert_eq!(at.doc().layers[0].surface().map(|s| s.pixel(1, 1)), Some(vec![0.0, 0.0, 1.0, 1.0]));
    }

    #[test]
    fn overrides_shade_one_frame_only() {
        let mut doc = animated();
        let v = doc.layers[0].video.as_mut().expect("video layer");
        v.overrides.set(1, FrameOverride { visible: Some(false), opacity: Some(0.5), blend: Some(BlendMode::Multiply), fx_enabled: None });

        let props = doc.props_at(&doc.layers[0], 1);
        assert!(!props.visible);
        assert_eq!(props.opacity, 0.5);
        assert_eq!(props.blend, BlendMode::Multiply);

        let other = doc.props_at(&doc.layers[0], 0);
        assert!(other.visible);
        assert_eq!(other.opacity, 1.0);
        assert_eq!(other.blend, BlendMode::Normal);

        let at = doc.frame_at(1);
        assert!(!at.doc().layers[0].visible);
        assert_eq!(at.doc().layers[0].opacity, 0.5);
        assert_eq!(at.doc().layers[0].blend, BlendMode::Multiply);

        // Back on frame 0 nothing changed.
        let at = doc.frame_at(0);
        assert!(at.doc().layers[0].visible);
        assert_eq!(at.doc().layers[0].opacity, 1.0);
    }

    #[test]
    fn a_nan_opacity_override_is_ignored() {
        let mut doc = animated();
        let v = doc.layers[0].video.as_mut().expect("video layer");
        // `set` sanitises, so write the map directly: a hand-built document may hold this.
        v.overrides.frames.insert(0, FrameOverride { visible: None, opacity: Some(f32::NAN), blend: None, fx_enabled: None });
        assert_eq!(doc.props_at(&doc.layers[0], 0).opacity, 1.0);
    }

    #[test]
    fn nested_video_layers_resolve() {
        let inner = layer_with(vec![red()], vec![CelId(1)]);
        let inner_id = inner.id;
        let mut doc = Document::new("nested", Size::new(4, 4), ColorMode::Rgb, SampleType::U8);
        doc.layers.push(Layer::group("Group", vec![inner]));
        let at = doc.frame_at(0);
        let resolved = at.doc().layer(inner_id).and_then(Layer::surface).map(|s| s.pixel(0, 0));
        assert_eq!(resolved, Some(vec![1.0, 0.0, 0.0, 1.0]));
    }

    #[test]
    fn frame_stamp_tracks_visible_changes() {
        let mut doc = animated();
        let a = doc.frame_stamp(0);
        assert_eq!(a, doc.frame_stamp(0), "same frame, same state");
        assert_ne!(a, doc.frame_stamp(1));

        let before = doc.frame_stamp(1);
        let v = doc.layers[0].video.as_mut().expect("video layer");
        v.overrides.set(1, FrameOverride { visible: Some(false), ..Default::default() });
        assert_ne!(before, doc.frame_stamp(1), "an override changes the frame's stamp");

        let before = doc.frame_stamp(0);
        doc.layers[0].visible = false;
        assert_ne!(before, doc.frame_stamp(0), "a layer property changes the stamp");

        // A track's change counter alone is enough: any cel edit bumps it.
        let before = doc.frame_stamp(2);
        doc.layers[0].video.as_mut().expect("video layer").touch();
        assert_ne!(before, doc.frame_stamp(2));
    }

    #[test]
    fn frame_resolved_follows_the_playhead() {
        let mut doc = animated();
        doc.timeline = Some(crate::Timeline::new(2, 24.0));
        doc.timeline.as_mut().expect("timeline").current = 1;
        assert_eq!(doc.frame_resolved().doc().layers[0].surface().map(|s| s.pixel(1, 1)), Some(vec![0.0, 0.0, 1.0, 1.0]));
        doc.timeline.as_mut().expect("timeline").current = 0;
        assert_eq!(doc.frame_resolved().doc().layers[0].surface().map(|s| s.pixel(0, 0)), Some(vec![1.0, 0.0, 0.0, 1.0]));
    }

    #[test]
    fn content_stamp_tracks_static_layers_and_preserves_unaffected_frames() {
        let mut doc = animated();
        let mut bg = Layer::raster("Background", PixelFormat::RGBA8);
        bg.surface_mut().expect("raster").write_pixel(0, 0, &[1.0, 1.0, 1.0, 1.0]);
        doc.layers.insert(0, bg);

        let f0_before = doc.content_stamp(0);
        let f1_before = doc.content_stamp(1);
        assert_ne!(f0_before, f1_before);

        // Hold a COW snapshot (matching Session history) before editing cel 2 in tile (0, 0).
        let _snapshot = doc.clone();
        // Editing cel 2 (frame 1) leaves frame 0's content_stamp identical.
        doc.layers[1].video.as_mut().expect("video").cels[2].surface.write_pixel(2, 2, &[0.0, 1.0, 0.0, 1.0]);
        assert_eq!(f0_before, doc.content_stamp(0));
        assert_ne!(f1_before, doc.content_stamp(1));

        // Editing static Background layer invalidates both frames.
        doc.layers[0].surface_mut().expect("raster").write_pixel(0, 0, &[0.2, 0.2, 0.2, 1.0]);
        assert_ne!(f0_before, doc.content_stamp(0));
    }

    #[test]
    fn content_stamp_reflects_active_camera_pose_changes() {
        let mut doc = animated();
        let mut tl = crate::Timeline::new(6, 24.0);
        let mut cam = crate::CameraTrack::default();
        cam.set_key(crate::CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, interp: crate::CameraInterp::Linear, ..Default::default() });
        cam.set_key(crate::CameraKey { frame: 2, x: 20.0, y: 0.0, zoom: 1.5, rotation: 0.0, interp: crate::CameraInterp::Hold, ..Default::default() });
        tl.camera = Some(cam);
        doc.timeline = Some(tl);

        assert_ne!(doc.content_stamp(0), doc.content_stamp(1));
        assert_ne!(doc.content_stamp(1), doc.content_stamp(2));
        // Frames 2..=3 share both held cel and held camera pose if layer cels also match; disable cel difference to isolate camera.
        doc.layers[0].video.as_mut().expect("video").exposure = vec![CelId(1); 6];
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3));
        assert_ne!(doc.content_stamp(0), doc.content_stamp(1));
    }

    #[test]
    fn content_stamp_tracks_effects_vector_mask_advanced_blend_if_adjustment_fill_and_linked() {
        let mut doc = animated();
        doc.layers[0].effects.items.push(Effect::default_drop_shadow());
        let s0 = doc.content_stamp(0);

        if let Effect::DropShadow(sh) = &mut doc.layers[0].effects.items[0] {
            sh.distance += 4.0;
        }
        let s_fx = doc.content_stamp(0);
        assert_ne!(s0, s_fx, "editing an effect parameter must change content_stamp");

        doc.layers[0].effects.reference = Some((12.0, 8.0));
        let s_ref = doc.content_stamp(0);
        assert_ne!(s_fx, s_ref, "editing effects.reference must change content_stamp");

        doc.layers[0].vector_mask = Some(VectorMask::new(Path::new(vec![crate::Subpath::polygon(&[(0.0, 0.0), (4.0, 0.0), (4.0, 4.0)])])));
        let s_vm = doc.content_stamp(0);
        assert_ne!(s_ref, s_vm);

        doc.layers[0].vector_mask.as_mut().expect("vm").path.subpaths[0].knots[1].anchor.x = 10.0;
        let s_vm_knot = doc.content_stamp(0);
        assert_ne!(s_vm, s_vm_knot, "editing a vector_mask knot must change content_stamp");

        doc.layers[0].vector_mask.as_mut().expect("vm").path.inverted = true;
        let s_vm_inv = doc.content_stamp(0);
        assert_ne!(s_vm_knot, s_vm_inv, "inverting vector_mask path must change content_stamp");

        doc.layers[0].advanced.blend_interior = true;
        let s_adv = doc.content_stamp(0);
        assert_ne!(s_vm_inv, s_adv, "advanced blending change must change content_stamp");

        doc.layers[0].blend_if.set(0, [crate::BlendRange { black: [10, 20], white: [240, 255] }, crate::BlendRange::FULL]);
        let s_bif = doc.content_stamp(0);
        assert_ne!(s_adv, s_bif, "blend_if change must change content_stamp");

        let mut adj = Layer::new("BC", LayerContent::Adjustment(Adjustment::BrightnessContrast { brightness: 0.0, contrast: 0.0, legacy: false }));
        doc.layers.push(adj.clone());
        let s_adj0 = doc.content_stamp(0);
        if let LayerContent::Adjustment(Adjustment::BrightnessContrast { brightness, .. }) = &mut doc.layers.last_mut().expect("adj").content {
            *brightness = 0.25;
        }
        assert_ne!(s_adj0, doc.content_stamp(0), "adjustment edit must change content_stamp");

        adj.content = LayerContent::Adjustment(Adjustment::ColorLookup {
            name: "Look".into(),
            lut: Some(Arc::new(vec![0.0; 24])),
            size: 2,
            tetrahedral: false,
            dither: false,
            source: None,
        });
        doc.layers.push(adj);
        let s_lut0 = doc.content_stamp(0);
        if let LayerContent::Adjustment(Adjustment::ColorLookup { lut, .. }) = &mut doc.layers.last_mut().expect("lut").content {
            *lut = Some(Arc::new(vec![0.0; 24]));
        }
        assert_ne!(s_lut0, doc.content_stamp(0), "swapping ColorLookup lut Arc must change content_stamp");

        let fill_layer = Layer::new("Fill", LayerContent::Fill(Fill::Solid(photocraft_color::Color::rgb(1.0, 0.0, 0.0))));
        doc.layers.push(fill_layer);
        let s_fill0 = doc.content_stamp(0);
        doc.layers.last_mut().expect("fill").content = LayerContent::Fill(Fill::Solid(photocraft_color::Color::rgb(0.0, 1.0, 0.0)));
        assert_ne!(s_fill0, doc.content_stamp(0), "fill edit must change content_stamp");

        let mut seq = crate::LinkedSequence { base_dir: "seq".into(), files: vec!["a.png".into(), "b.png".into()], ..Default::default() };
        doc.layers[0].video.as_mut().expect("video").linked = Some(Arc::new(seq.clone()));
        doc.layers[0].video.as_mut().expect("video").cels[1].linked_index = Some(0);
        let s_link0 = doc.content_stamp(0);
        seq.transform[4] = 15.0;
        doc.layers[0].video.as_mut().expect("video").linked = Some(Arc::new(seq));
        assert_ne!(s_link0, doc.content_stamp(0), "linked transform edit must change content_stamp");
        doc.layers[0].video.as_mut().expect("video").cels[1].linked_index = Some(1);
        assert_ne!(s_link0, doc.content_stamp(0), "cel linked_index edit must change content_stamp");
    }

    #[test]
    fn anim_fx_and_frame_override_fx_enabled_drive_props_and_content_stamp() {
        use crate::{AnimFxWave, LayerAnimFx};
        let wavy = || LayerAnimFx { wave: AnimFxWave { enabled: true, ..Default::default() }, ..Default::default() };

        // A static raster layer with active Anim FX changes its stamp every frame.
        let mut still = Layer::raster("Grass", PixelFormat::RGBA8);
        still.surface_mut().expect("raster").write_pixel(0, 0, &[0.0, 1.0, 0.0, 1.0]);
        let mut doc = doc_with(still);
        doc.timeline = Some(crate::Timeline::new(48, 24.0));
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3), "no Anim FX: held frames share a stamp");
        doc.layers[0].anim_fx = Some(Box::new(LayerAnimFx::default()));
        assert!(!doc.has_active_anim_fx());
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3), "Anim FX with no effect switched on stays time-invariant");
        doc.layers[0].anim_fx = Some(Box::new(wavy()));
        assert!(doc.has_active_anim_fx());
        assert_ne!(doc.content_stamp(2), doc.content_stamp(3), "active Anim FX vary the stamp on a static layer");
        // Seamless loop: frame 0 and frame 48 (one loop later) match.
        assert_eq!(doc.content_stamp(0), doc.content_stamp(48));
        let before = doc.content_stamp(2);
        doc.layers[0].anim_fx.as_mut().expect("fx").wave.amplitude_px = 30.0;
        assert_ne!(before, doc.content_stamp(2), "editing an Anim FX parameter changes the stamp");
        let before = doc.content_stamp(2);
        doc.layers[0].anim_fx.as_mut().expect("fx").enabled = false;
        assert_ne!(before, doc.content_stamp(2));
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3), "master switch off: time-invariant again");

        // A held drawing on a video layer with a per-frame fx_enabled override.
        let mut layer = layer_with(vec![red()], vec![CelId(1); 4]);
        layer.anim_fx = Some(Box::new(wavy()));
        let mut doc = doc_with(layer);
        doc.timeline = Some(crate::Timeline::new(48, 24.0));
        let v = doc.layers[0].video.as_mut().expect("video layer");
        v.overrides.set(2, FrameOverride { fx_enabled: Some(false), ..Default::default() });
        v.overrides.set(3, FrameOverride { fx_enabled: Some(false), ..Default::default() });

        assert!(doc.props_at(&doc.layers[0], 1).fx_enabled);
        assert!(!doc.props_at(&doc.layers[0], 2).fx_enabled);
        let at = doc.frame_at(2);
        assert!(!at.doc().layers[0].anim_fx.as_ref().expect("fx").enabled, "frame_at applies the override");
        let at = doc.frame_at(1);
        assert!(at.doc().layers[0].anim_fx.as_ref().expect("fx").enabled);
        assert!(doc.layers[0].anim_fx.as_ref().expect("fx").enabled, "the original is untouched");

        assert_ne!(doc.content_stamp(0), doc.content_stamp(1), "FX running on a held drawing vary the stamp");
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3), "FX disabled on these frames: held drawing, same stamp");

        // The same held track without Anim FX keeps identical stamps.
        doc.layers[0].anim_fx = None;
        assert!(!doc.props_at(&doc.layers[0], 1).fx_enabled);
        assert_eq!(doc.content_stamp(0), doc.content_stamp(1));
    }

    #[test]
    fn test_layer_depth_invalidates_frame_stamp() {
        let mut doc = animated();
        let initial_content = doc.content_stamp(0);
        let initial_frame = doc.frame_stamp(0);
        assert!(!doc.has_depth_layers());

        doc.layers[0].z_depth = -150.0;
        assert!(doc.has_depth_layers());
        let after_z_content = doc.content_stamp(0);
        let after_z_frame = doc.frame_stamp(0);
        assert_ne!(initial_content, after_z_content, "changing z_depth must invalidate content_stamp");
        assert_ne!(initial_frame, after_z_frame, "changing z_depth must invalidate frame_stamp");

        doc.layers[0].maintain_size = false;
        assert_ne!(after_z_content, doc.content_stamp(0), "changing maintain_size must invalidate content_stamp");
        assert_ne!(after_z_frame, doc.frame_stamp(0), "changing maintain_size must invalidate frame_stamp");
    }

    #[test]
    fn content_stamp_tracks_layer_motion_and_preserves_held_frames() {
        use crate::{AnimChannelId, CameraInterp, LayerMotion, ScalarKey};

        let mut still = Layer::raster("Hero", PixelFormat::RGBA8);
        still.surface_mut().expect("raster").write_pixel(0, 0, &[1.0, 0.2, 0.2, 1.0]);
        let mut doc = doc_with(still);
        doc.timeline = Some(crate::Timeline::new(12, 24.0));

        assert!(!doc.has_active_anim_motion());
        assert_eq!(doc.content_stamp(0), doc.content_stamp(1), "no motion: static frames share a stamp");

        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 2, value: 20.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 5, value: 50.0, interp: CameraInterp::Linear, breakdown: false });
        doc.layers[0].anim_motion = Some(Box::new(motion));

        assert!(doc.has_active_anim_motion());
        assert_ne!(doc.content_stamp(0), doc.content_stamp(1), "moving PosX changes content_stamp");
        assert_ne!(doc.content_stamp(1), doc.content_stamp(2));
        // Frames 2..=4 sit on a Hold segment, so they keep identical stamps.
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3), "held segment keeps equal stamps");
        assert_eq!(doc.content_stamp(3), doc.content_stamp(4), "held segment keeps equal stamps");
        assert_ne!(doc.content_stamp(4), doc.content_stamp(5), "jump at frame 5 changes stamp");

        // Editing a keyframe changes the stamp on affected frames.
        let before_f1 = doc.content_stamp(1);
        doc.layers[0].anim_motion.as_mut().expect("motion").set_key(
            AnimChannelId::PosX,
            ScalarKey { frame: 2, value: 40.0, interp: CameraInterp::Hold, breakdown: false },
        );
        assert_ne!(before_f1, doc.content_stamp(1));

        // Disabling motion restores time-invariant stamps.
        let before_disable = doc.content_stamp(1);
        doc.layers[0].anim_motion.as_mut().expect("motion").enabled = false;
        assert!(!doc.has_active_anim_motion());
        assert_ne!(before_disable, doc.content_stamp(1));
        assert_eq!(doc.content_stamp(0), doc.content_stamp(1));
        assert_eq!(doc.content_stamp(1), doc.content_stamp(5));
    }

    #[test]
    fn content_stamp_tracks_keyed_fx_timing_speed_and_has_depth_layers_tracks_keyed_z() {
        use crate::{AnimChannelId, AnimFxTiming, AnimFxWave, CameraInterp, LayerAnimFx, LayerMotion, ScalarKey};

        let mut layer = Layer::raster("Banner", PixelFormat::RGBA8);
        layer.surface_mut().expect("raster").write_pixel(0, 0, &[0.2, 0.7, 1.0, 1.0]);
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 0.0, seamless_loop: false, ..Default::default() },
            wave: AnimFxWave { enabled: true, amplitude_px: 12.0, ..Default::default() },
            ..Default::default()
        }));
        let mut doc = doc_with(layer);
        doc.timeline = Some(crate::Timeline::new(24, 24.0));

        // Base speed is 0.0 without keyed FX overrides: frames share the same stamp.
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3));

        // Key FxTimingSpeed from 0.0 at frame 0 to 2.0 held from frame 2 onward.
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::FxTimingSpeed, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::FxTimingSpeed, ScalarKey { frame: 2, value: 2.0, interp: CameraInterp::Hold, breakdown: false });
        doc.layers[0].anim_motion = Some(Box::new(motion));

        // Even across the held speed=2.0 segment (frames 2, 3, 4), the evaluated timing phase advances.
        assert_ne!(doc.content_stamp(0), doc.content_stamp(1));
        assert_ne!(doc.content_stamp(2), doc.content_stamp(3), "keyed FxTimingSpeed must invalidate content_stamp across held speed frames");
        assert_ne!(doc.content_stamp(3), doc.content_stamp(4));

        // Keying DepthZ on a neutral z_depth = 0.0 layer makes has_depth_layers() return true.
        assert_eq!(doc.layers[0].z_depth, 0.0);
        assert!(!doc.has_depth_layers());
        doc.layers[0].anim_motion.as_mut().expect("motion").set_key(
            AnimChannelId::DepthZ,
            ScalarKey { frame: 0, value: -120.0, interp: CameraInterp::Linear, breakdown: false },
        );
        assert!(doc.has_depth_layers());
        doc.layers[0].anim_motion.as_mut().expect("motion").enabled = false;
        assert!(!doc.has_depth_layers(), "disabled anim_motion must not count as a depth layer");
    }

    #[test]
    fn content_stamp_tracks_camera_post_fx_particles_and_animated_grain() {
        let mut doc = animated();
        doc.layers[0].video.as_mut().expect("video").exposure = vec![CelId(1); 6];
        let mut tl = crate::Timeline::new(6, 24.0);
        let mut cam = crate::CameraTrack::default();
        cam.set_key(crate::CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, interp: crate::CameraInterp::Hold, ..Default::default() });
        tl.camera = Some(cam);
        doc.timeline = Some(tl);

        let base_f0 = doc.content_stamp(0);
        assert_eq!(base_f0, doc.content_stamp(1), "held frames with static camera share content_stamp");

        // Enable static (non-animated) film grain: invalidates stamp, keeps held frames equal.
        {
            let c = doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam");
            c.post_fx.enabled = true;
            c.post_fx.film_grain.enabled = true;
            c.post_fx.film_grain.animated = false;
        }
        let static_grain_f0 = doc.content_stamp(0);
        assert_ne!(base_f0, static_grain_f0, "enabling camera post_fx must invalidate content_stamp");
        assert_eq!(static_grain_f0, doc.content_stamp(1), "static non-animated film grain keeps equal stamps across held frames");

        // Editing post_fx parameter invalidates content_stamp.
        doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam").post_fx.film_grain.amount = 0.4;
        let edited_grain_f0 = doc.content_stamp(0);
        assert_ne!(static_grain_f0, edited_grain_f0, "editing camera post_fx must invalidate content_stamp");
        assert_eq!(edited_grain_f0, doc.content_stamp(1));

        // Animated film grain differentiates held frames f0 != f1.
        doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam").post_fx.film_grain.animated = true;
        assert_ne!(doc.content_stamp(0), doc.content_stamp(1), "animated film grain must vary content_stamp across held frames");

        // Turning off post_fx restores equal held stamps.
        doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam").post_fx.enabled = false;
        assert_eq!(doc.content_stamp(0), doc.content_stamp(1));

        // Active camera particles invalidate stamp and differentiate held frames f0 != f1.
        let before_particles = doc.content_stamp(0);
        {
            let c = doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam");
            c.particles.enabled = true;
            c.particles.count = 120;
            c.particles.opacity = 0.8;
        }
        let particles_f0 = doc.content_stamp(0);
        let particles_f1 = doc.content_stamp(1);
        assert_ne!(before_particles, particles_f0, "enabling camera particles must invalidate content_stamp");
        assert_ne!(particles_f0, particles_f1, "active camera particles must vary content_stamp across held frames");

        doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam").particles.count = 240;
        assert_ne!(particles_f0, doc.content_stamp(0), "editing camera particles must invalidate content_stamp");
    }

    #[test]
    fn content_stamp_tracks_extra_particle_layers_and_fx_tracks() {
        use crate::motion::ScalarKey;
        use crate::{CameraFxChannelId, CameraInterp, CameraParticles, ParticleLayerSlot};

        let mut doc = animated();
        doc.layers[0].video.as_mut().expect("video").exposure = vec![CelId(1); 6];
        let mut tl = crate::Timeline::new(6, 24.0);
        let mut cam = crate::CameraTrack::default();
        cam.set_key(crate::CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, interp: CameraInterp::Hold, ..Default::default() });
        cam.particles.enabled = false;
        tl.camera = Some(cam);
        doc.timeline = Some(tl);

        let base_f0 = doc.content_stamp(0);
        assert_eq!(base_f0, doc.content_stamp(1));

        // L2 particles enabled/edited while L1 stays disabled must invalidate stamp.
        doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam").extra_particle_layers.push(
            CameraParticles { enabled: true, count: 100, opacity: 0.7, ..CameraParticles::default() },
        );
        let l2_f0 = doc.content_stamp(0);
        assert_ne!(base_f0, l2_f0, "enabling L2 particles must invalidate content_stamp");
        assert_ne!(l2_f0, doc.content_stamp(1), "active L2 particles must vary content_stamp per frame");
        doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam").extra_particle_layers[0].count = 250;
        assert_ne!(l2_f0, doc.content_stamp(0), "editing L2 particles must invalidate content_stamp");

        // Clear extra layers and test BloomIntensity, HazeDensity, and ParticleWind(L1) FX curves.
        doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam").extra_particle_layers.clear();
        let no_fx_f0 = doc.content_stamp(0);
        assert_eq!(no_fx_f0, doc.content_stamp(1));

        {
            let c = doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam");
            c.post_fx.enabled = true;
            c.post_fx.bloom.enabled = true;
            c.set_fx_key(CameraFxChannelId::BloomIntensity, ScalarKey { frame: 0, value: 1.2, interp: CameraInterp::Hold, breakdown: false });
        }
        let bloom_f0 = doc.content_stamp(0);
        assert_ne!(no_fx_f0, bloom_f0, "keying BloomIntensity must invalidate content_stamp");
        assert_eq!(bloom_f0, doc.content_stamp(1), "held static non-animated BloomIntensity keeps equal stamps");

        {
            let c = doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam");
            c.multiplane.enabled = true;
            c.multiplane.haze.enabled = true;
            c.set_fx_key(CameraFxChannelId::HazeDensity, ScalarKey { frame: 0, value: 0.4, interp: CameraInterp::Hold, breakdown: false });
        }
        let haze_f0 = doc.content_stamp(0);
        assert_ne!(bloom_f0, haze_f0, "keying HazeDensity must invalidate content_stamp");
        assert_eq!(haze_f0, doc.content_stamp(1), "held static non-animated HazeDensity keeps equal stamps");

        doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam").set_fx_key(
            CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1),
            ScalarKey { frame: 0, value: 120.0, interp: CameraInterp::Hold, breakdown: false },
        );
        let wind_f0 = doc.content_stamp(0);
        assert_ne!(haze_f0, wind_f0, "keying ParticleWind(L1) must invalidate content_stamp");

        // Keyed GrainAmount enabling animated grain must differentiate held frames f2 != f3.
        {
            let c = doc.timeline.as_mut().expect("tl").camera.as_mut().expect("cam");
            c.fx_tracks.clear();
            c.multiplane.enabled = false;
            c.post_fx = crate::CameraPostFx::default();
            c.post_fx.enabled = true;
            c.post_fx.film_grain.enabled = true;
            c.post_fx.film_grain.animated = true;
            c.post_fx.film_grain.amount = 0.0;
            c.set_fx_key(CameraFxChannelId::GrainAmount, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
            c.set_fx_key(CameraFxChannelId::GrainAmount, ScalarKey { frame: 2, value: 0.5, interp: CameraInterp::Hold, breakdown: false });
        }
        assert_ne!(doc.content_stamp(2), doc.content_stamp(3), "animated keyed GrainAmount must vary content_stamp across held frames");
    }

    #[test]
    fn content_stamp_tracks_line_boil_steps_even_with_zero_timing_speed() {
        use crate::{AnimFxLineBoil, AnimFxTiming, LayerAnimFx};

        let mut layer = Layer::raster("InkLine", PixelFormat::RGBA8);
        layer.surface_mut().expect("raster").write_pixel(0, 0, &[0.1, 0.1, 0.1, 1.0]);
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 0.0, ..Default::default() },
            line_boil: AnimFxLineBoil { enabled: true, amplitude_px: 3.0, scale_px: 20.0, hold_frames: 2, loop_steps: 3, seed: 1 },
            ..Default::default()
        }));
        let mut doc = doc_with(layer);
        doc.timeline = Some(crate::Timeline::new(24, 24.0));

        assert_eq!(doc.content_stamp(0), doc.content_stamp(1), "held frames inside a boil step share content_stamp");
        assert_ne!(doc.content_stamp(0), doc.content_stamp(2), "crossing a boil step invalidates content_stamp even when timing.speed == 0");
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3));
        assert_ne!(doc.content_stamp(2), doc.content_stamp(4));
        assert_eq!(doc.content_stamp(0), doc.content_stamp(6), "3-step boil cycle wraps to identical content_stamp at frame 6");
    }

    #[test]
    fn content_stamp_holds_equal_within_line_boil_step_even_with_nonzero_timing_speed() {
        use crate::{AnimFxLineBoil, AnimFxTiming, LayerAnimFx};

        let mut layer = Layer::raster("InkLine", PixelFormat::RGBA8);
        layer.surface_mut().expect("raster").write_pixel(0, 0, &[0.1, 0.1, 0.1, 1.0]);
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 1.0, ..Default::default() },
            line_boil: AnimFxLineBoil { enabled: true, amplitude_px: 3.0, scale_px: 20.0, hold_frames: 2, loop_steps: 3, seed: 1 },
            ..Default::default()
        }));
        let mut doc = doc_with(layer);
        doc.timeline = Some(crate::Timeline::new(24, 24.0));

        assert_eq!(
            doc.content_stamp(0),
            doc.content_stamp(1),
            "held frames inside a boil step must share content_stamp even when timing.speed > 0"
        );
        assert_ne!(
            doc.content_stamp(0),
            doc.content_stamp(2),
            "crossing a boil step must invalidate content_stamp"
        );
        assert_eq!(
            doc.content_stamp(0),
            doc.content_stamp(6),
            "3-step boil cycle wraps to identical content_stamp at frame 6 even when timing.speed > 0"
        );
    }

    #[test]
    fn content_stamp_tracks_anim_puppet_and_preserves_held_frames() {
        use crate::puppet::MAX_PUPPET_COORD_PX;
        use crate::{CameraInterp, LayerPuppet, ScalarKey};

        let mut still = Layer::raster("Limb", PixelFormat::RGBA8);
        still.surface_mut().expect("raster").write_pixel(4, 4, &[1.0, 0.4, 0.2, 1.0]);
        let mut doc = doc_with(still);
        doc.timeline = Some(crate::Timeline::new(12, 24.0));

        assert!(!doc.has_active_anim_puppet());
        assert_eq!(doc.content_stamp(0), doc.content_stamp(1), "no puppet: static frames share a stamp");

        let mut puppet = LayerPuppet::default();
        let _anchor = puppet.add_pin([4.0, 4.0], Some("Root".into())).expect("root pin");
        let tip = puppet.add_pin([20.0, 4.0], Some("Tip".into())).expect("tip pin");
        let tip_track = puppet.pin_mut(tip).expect("tip track");
        tip_track.dx.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        tip_track.dx.set_key(ScalarKey { frame: 2, value: 12.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        tip_track.dx.set_key(ScalarKey { frame: 5, value: 30.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        doc.layers[0].anim_puppet = Some(Box::new(puppet));

        assert!(doc.has_active_anim_puppet());
        assert_ne!(doc.content_stamp(0), doc.content_stamp(1), "moving puppet pin changes content_stamp");
        assert_ne!(doc.content_stamp(1), doc.content_stamp(2));
        // Frames 2..=4 sit on a Hold segment, so they keep identical stamps.
        assert_eq!(doc.content_stamp(2), doc.content_stamp(3), "held puppet segment keeps equal stamps");
        assert_eq!(doc.content_stamp(3), doc.content_stamp(4), "held puppet segment keeps equal stamps");
        assert_ne!(doc.content_stamp(4), doc.content_stamp(5), "jump at frame 5 changes stamp");

        // Editing a pin key changes the stamp on affected frames.
        let before_f1 = doc.content_stamp(1);
        doc.layers[0]
            .anim_puppet
            .as_mut()
            .expect("puppet")
            .pin_mut(tip)
            .expect("tip")
            .dx
            .set_key(ScalarKey { frame: 2, value: 24.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        assert_ne!(before_f1, doc.content_stamp(1));

        // Disabling puppet restores time-invariant stamps.
        let before_disable = doc.content_stamp(1);
        doc.layers[0].anim_puppet.as_mut().expect("puppet").enabled = false;
        assert!(!doc.has_active_anim_puppet());
        assert_ne!(before_disable, doc.content_stamp(1));
        assert_eq!(doc.content_stamp(0), doc.content_stamp(1));
        assert_eq!(doc.content_stamp(1), doc.content_stamp(5));
    }

    #[test]
    fn content_stamp_holds_equal_within_timing_step_and_tracks_camera_wind_sync() {
        use crate::{AnimFxTiming, AnimFxWave, CameraRig, CameraTrack, LayerAnimFx, Timeline};

        let mut doc = Document::new("stamp-step-wind", photocraft_geom::Size::new(64, 64), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let mut layer = Layer::raster("Grass", doc.pixel_format());
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, step_frames: 2, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 10.0,
                wavelength_px: 64.0,
                frequency_hz: 1.0,
                sync_camera_wind: true,
                camera_wind_response: 1.0,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers.push(layer);

        // step_frames = 2 shares identical content_stamp on held frames (0, 1) and steps at frame 2.
        assert_eq!(doc.content_stamp(0), doc.content_stamp(1), "held frames 0 and 1 must share content_stamp");
        assert_ne!(doc.content_stamp(1), doc.content_stamp(2), "frame 2 must step to a new content_stamp");

        // Changing camera particle wind invalidates the stamp when sync_camera_wind is enabled.
        let cam = CameraTrack {
            enabled: true,
            particles: crate::CameraParticles {
                enabled: false,
                wind_px_s: 120.0,
                gust_strength: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(cam));
        let stamp_w120 = doc.content_stamp(0);
        assert_eq!(stamp_w120, doc.content_stamp(1), "held frames with wind sync still share content_stamp");

        doc.cameras.as_mut().expect("rig").tracks[0].particles.wind_px_s = 420.0;
        let stamp_w420 = doc.content_stamp(0);
        assert_ne!(stamp_w120, stamp_w420, "camera wind change must invalidate content_stamp");

        // Disabling sync_camera_wind makes the stamp ignore camera wind changes.
        doc.layers[0].anim_fx.as_mut().expect("fx").wave.sync_camera_wind = false;
        let stamp_unsynced_a = doc.content_stamp(0);
        doc.cameras.as_mut().expect("rig").tracks[0].particles.wind_px_s = -200.0;
        let stamp_unsynced_b = doc.content_stamp(0);
        assert_eq!(stamp_unsynced_a, stamp_unsynced_b, "unsynced wave must not change stamp when camera wind changes");
    }

    #[test]
    fn live_loop_deduplicates_content_stamp_and_resolves_blank_and_overrides() {
        use crate::{VideoLoop, VideoLoopAfterEnd, VideoLoopMode};

        let mut doc = doc_with(layer_with(
            vec![red(), blue()],
            vec![CelId(1), CelId(2), CelId::EMPTY, CelId::EMPTY, CelId::EMPTY, CelId::EMPTY, CelId::EMPTY, CelId::EMPTY],
        ));
        doc.timeline = Some(crate::Timeline::new(8, 24.0));
        let v = doc.layers[0].video.as_mut().expect("video");
        v.overrides.set(0, FrameOverride { opacity: Some(0.5), ..Default::default() });
        v.live_loop = VideoLoop {
            mode: VideoLoopMode::Loop,
            from: 0,
            to: 1,
            repeats: Some(2),
            start_offset: 2,
            after_end: VideoLoopAfterEnd::Blank,
        };

        // Pre-offset frames (0, 1) and post-end Blank frames (6, 7) resolve to blank without overrides.
        assert_eq!(doc.props_at(&doc.layers[0], 0).opacity, 1.0);
        assert_eq!(doc.props_at(&doc.layers[0], 6).opacity, 1.0);
        assert_eq!(doc.frame_at(0).doc().layers[0].surface().map(|s| s.pixel(0, 0)), Some(vec![0.0, 0.0, 0.0, 0.0]));
        assert_eq!(doc.frame_at(6).doc().layers[0].surface().map(|s| s.pixel(0, 0)), Some(vec![0.0, 0.0, 0.0, 0.0]));
        assert_eq!(doc.content_stamp(0), doc.content_stamp(1));
        assert_eq!(doc.content_stamp(0), doc.content_stamp(6));

        // Cycle 0 (frames 2, 3) and Cycle 1 (frames 4, 5) map to source 0 and 1, sharing identical content_stamp + overrides.
        assert_eq!(doc.props_at(&doc.layers[0], 2).opacity, 0.5);
        assert_eq!(doc.props_at(&doc.layers[0], 4).opacity, 0.5);
        assert_eq!(doc.props_at(&doc.layers[0], 3).opacity, 1.0);
        assert_eq!(doc.frame_at(2).doc().layers[0].surface().map(|s| s.pixel(0, 0)), Some(vec![1.0, 0.0, 0.0, 1.0]));
        assert_eq!(doc.frame_at(4).doc().layers[0].surface().map(|s| s.pixel(0, 0)), Some(vec![1.0, 0.0, 0.0, 1.0]));
        assert_eq!(doc.frame_at(5).doc().layers[0].surface().map(|s| s.pixel(1, 1)), Some(vec![0.0, 0.0, 1.0, 1.0]));
        assert_eq!(doc.content_stamp(2), doc.content_stamp(4));
        assert_eq!(doc.content_stamp(3), doc.content_stamp(5));
        assert_ne!(doc.content_stamp(2), doc.content_stamp(3));

        // Changing live_loop invalidates frame_stamp immediately.
        let before_fs = doc.frame_stamp(2);
        doc.layers[0].video.as_mut().expect("video").live_loop.mode = VideoLoopMode::PingPong;
        assert_ne!(before_fs, doc.frame_stamp(2));
    }

    #[test]
    fn precomp_content_stamp_deduplicates_loops_and_tracks_timing_edits() {
        use crate::{Affine, PreCompTimeMode, PreCompTiming, SmartObject, SmartSource};

        let mut sm = SmartObject::new(
            SmartSource::Embedded { file_name: "cycle.pcraft".into(), bytes: Arc::new(vec![1, 2, 3, 4]) },
            Affine::IDENTITY,
            Some(red()),
        );
        sm.precomp = Some(PreCompTiming {
            mode: PreCompTimeMode::Loop,
            start_offset: 0,
            speed: 1.0,
            hold_frame: 0,
            source_frames: 4,
            source_fps: 24.0,
            ..PreCompTiming::default()
        });
        let mut doc = doc_with(Layer::new("PreComp", LayerContent::Smart(sm)));
        doc.timeline = Some(crate::Timeline::new(12, 24.0));
        assert!(doc.has_animated_precomps());

        // Identical resolved child frames across loop cycles produce identical content_stamp.
        let s0 = doc.content_stamp(0);
        let s1 = doc.content_stamp(1);
        let s4 = doc.content_stamp(4);
        let s5 = doc.content_stamp(5);
        assert_eq!(s0, s4, "looped child frame 0 must share content_stamp across cycles");
        assert_eq!(s1, s5, "looped child frame 1 must share content_stamp across cycles");
        assert_ne!(s0, s1, "distinct resolved child frames must produce distinct content_stamps");

        // Replacing sm.cache does not alter content_stamp (so playhead sync never busts playback cache).
        if let LayerContent::Smart(smart) = &mut doc.layers[0].content {
            smart.cache = Some(blue());
        }
        assert_eq!(doc.content_stamp(0), s0);

        // Changing PreCompTiming invalidates frame_stamp immediately even on the same frame.
        let fs_before = doc.frame_stamp(0);
        if let LayerContent::Smart(smart) = &mut doc.layers[0].content {
            smart.precomp.as_mut().expect("precomp").speed = 2.0;
        }
        assert_ne!(doc.frame_stamp(0), fs_before, "timing edit must invalidate frame_stamp");

        // Replacing embedded bytes Arc (saving a Pre-Comp tab) invalidates content_stamp.
        let before_save = doc.content_stamp(0);
        if let LayerContent::Smart(smart) = &mut doc.layers[0].content {
            smart.source = SmartSource::Embedded { file_name: "cycle.pcraft".into(), bytes: Arc::new(vec![5, 6, 7, 8]) };
        }
        assert_ne!(doc.content_stamp(0), before_save, "replacing embedded bytes must invalidate content_stamp");
    }
}
