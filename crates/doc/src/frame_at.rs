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

use crate::{BlendMode, Document, Layer, LayerContent, MAX_GROUP_DEPTH};

/// A layer's properties on one frame: its own values unless a frame override replaces them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameProps {
    pub visible: bool,
    pub opacity: f32,
    pub blend: BlendMode,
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
        let mut props = FrameProps { visible: layer.visible, opacity: layer.opacity, blend: layer.blend };
        let Some(v) = &layer.video else { return props };
        let Some(o) = v.overrides.at(frame.min(v.len().saturating_sub(1))) else { return props };
        if let Some(visible) = o.visible {
            props.visible = visible;
        }
        if let Some(opacity) = o.opacity.filter(|o| o.is_finite()) {
            props.opacity = opacity.clamp(0.0, 1.0);
        }
        if let Some(blend) = o.blend {
            props.blend = blend;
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
        if let Some(cam) = self.active_camera_at(frame).filter(|c| c.enabled) {
            1u8.hash(&mut h);
            cam.id.hash(&mut h);
            cam.aspect_preset.hash(&mut h);
            cam.eval_final_at(frame, fps).hash_into(&mut h);
            cam.motion_blur.hash_into(&mut h);
            if cam.motion_blur.enabled && cam.motion_blur.shutter_angle > 0.0 {
                let half = 0.5 * f64::from(cam.motion_blur.shutter_angle) / 360.0;
                cam.eval_final_at_f64((frame as f64) - half, fps).hash_into(&mut h);
                cam.eval_final_at_f64((frame as f64) + half, fps).hash_into(&mut h);
            }
        } else {
            0u8.hash(&mut h);
        }
        let mut stack: Vec<(&Layer, usize)> = self.layers.iter().map(|l| (l, 0usize)).collect();
        while let Some((l, depth)) = stack.pop() {
            l.id.hash(&mut h);
            let props = self.props_at(l, frame);
            props.visible.hash(&mut h);
            props.opacity.to_bits().hash(&mut h);
            (props.blend as u8).hash(&mut h);
            l.fill_opacity.to_bits().hash(&mut h);
            l.clipped.hash(&mut h);
            l.ignore_camera.hash(&mut h);
            l.excluded_channels.hash(&mut h);
            l.effects.enabled.hash(&mut h);
            l.effects.items.len().hash(&mut h);
            if let Some(m) = &l.mask {
                true.hash(&mut h);
                m.enabled.hash(&mut h);
                m.linked.hash(&mut h);
                m.density.to_bits().hash(&mut h);
                m.feather.to_bits().hash(&mut h);
                hash_surface_ptrs(&m.surface, &mut h);
            } else {
                false.hash(&mut h);
            }
            l.vector_mask.is_some().hash(&mut h);
            if let Some(fc) = &l.fill_cache {
                true.hash(&mut h);
                hash_surface_ptrs(&fc.surface, &mut h);
            }
            if let Some(v) = &l.video {
                true.hash(&mut h);
                v.show_altered.hash(&mut h);
                let at = frame.min(v.len().saturating_sub(1));
                v.cel_at(at).hash(&mut h);
                let shown = if v.show_altered || v.original_frames.is_none() {
                    v.frame(at)
                } else {
                    v.original_frames.as_ref().and_then(|f| f.get(at))
                };
                if let Some(surface) = shown {
                    hash_surface_ptrs(surface, &mut h);
                }
            } else {
                false.hash(&mut h);
                hash_layer_content(&l.content, &mut h);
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
            if let Ok(bytes) = serde_json::to_vec(a) {
                bytes.hash(h);
            }
        }
        LayerContent::Fill(f) => {
            3u8.hash(h);
            if let Ok(bytes) = serde_json::to_vec(f) {
                bytes.hash(h);
            }
        }
        LayerContent::Text(t) => {
            4u8.hash(h);
            t.text.hash(h);
            t.font_family.hash(h);
            t.size_pt.to_bits().hash(h);
            (t.color.mode as u8).hash(h);
            for ch in t.color.c {
                ch.to_bits().hash(h);
            }
            t.color.alpha.to_bits().hash(h);
            if let Some(c) = &t.cache {
                hash_surface_ptrs(c, h);
            }
        }
        LayerContent::Shape(s) => {
            5u8.hash(h);
            s.path.subpaths.len().hash(h);
            s.density.to_bits().hash(h);
            s.feather.to_bits().hash(h);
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
        let at = frame.min(v.len().saturating_sub(1));
        let shown = if v.show_altered || v.original_frames.is_none() {
            v.frame(at)
        } else {
            v.original_frames.as_ref().and_then(|f| f.get(at))
        }
        .cloned();
        // Properties come from the frame, before the layer is changed.
        let props = FrameProps { visible: layer.visible, opacity: layer.opacity, blend: layer.blend };
        let props = override_props(v, at, props);
        if let Some(surface) = shown
            && let LayerContent::Raster(s) = &mut layer.content
        {
            *s = surface;
        }
        layer.visible = props.visible;
        layer.opacity = props.opacity;
        layer.blend = props.blend;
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
    props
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
        v.overrides.set(1, FrameOverride { visible: Some(false), opacity: Some(0.5), blend: Some(BlendMode::Multiply) });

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
        v.overrides.frames.insert(0, FrameOverride { visible: None, opacity: Some(f32::NAN), blend: None });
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
}
