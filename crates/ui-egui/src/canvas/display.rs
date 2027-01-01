use super::strokes::live_stroke;
use super::{Color32, Document, LayerContent, PhotocraftApp, TextureOptions};

pub(super) fn checker(app: &mut PhotocraftApp, ctx: &egui::Context) -> egui::TextureId {
    // Preferences › Transparency & Gamut colours (the texture is rebuilt when they change).
    let [ca, cb] = app.session.prefs().transparency_and_gamut.colors();
    if app.prefs_rt.checker_key != Some([ca, cb]) {
        app.prefs_rt.checker_key = Some([ca, cb]);
        app.checker = None;
    }
    app.checker
        .get_or_insert_with(|| {
            let (a, b) = (Color32::from_rgb(ca[0], ca[1], ca[2]), Color32::from_rgb(cb[0], cb[1], cb[2]));
            let img = egui::ColorImage::new([2, 2], vec![a, b, b, a]);
            let opts = TextureOptions {
                magnification: egui::TextureFilter::Nearest,
                minification: egui::TextureFilter::Nearest,
                wrap_mode: egui::TextureWrapMode::Repeat,
                mipmap_mode: None,
            };
            ctx.load_texture("checker", img, opts)
        })
        .id()
}

fn buffer_to_image(buf: &photocraft_compose::Buffer) -> egui::ColorImage {
    // `buf.to_rgba8()` then `color_image`, fused: one parallel pass, no intermediate image.
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let mut pixels = vec![egui::Color32::TRANSPARENT; buf.px.len()];
    let convert = |out: &mut [egui::Color32], src: &[[f32; 4]]| {
        for (o, p) in out.iter_mut().zip(src) {
            *o = egui::Color32::from_rgba_unmultiplied(q(p[0]), q(p[1]), q(p[2]), q(p[3]));
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        pixels.par_chunks_mut(16 * 1024).zip(buf.px.par_chunks(16 * 1024)).for_each(|(o, s)| convert(o, s));
    }
    #[cfg(target_arch = "wasm32")]
    convert(&mut pixels, &buf.px);
    egui::ColorImage::new([buf.rect.width() as usize, buf.rect.height() as usize], pixels)
}

/// `img` as an egui image: `ColorImage::from_rgba_unmultiplied`, in parallel off wasm. egui's own
/// conversion runs on one thread and took 37 ms of a 24 MP canvas or preview update, three times
/// the quantize before it.
fn color_image(img: &photocraft_raster::Rgba8Image) -> egui::ColorImage {
    let size = [img.width as usize, img.height as usize];
    let src = img.pixels.as_chunks::<4>().0;
    let mut pixels = vec![egui::Color32::TRANSPARENT; src.len()];
    let convert = |out: &mut [egui::Color32], src: &[[u8; 4]]| {
        for (o, &[r, g, b, a]) in out.iter_mut().zip(src) {
            *o = egui::Color32::from_rgba_unmultiplied(r, g, b, a);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        pixels.par_chunks_mut(16 * 1024).zip(src.par_chunks(16 * 1024)).for_each(|(o, s)| convert(o, s));
    }
    #[cfg(target_arch = "wasm32")]
    convert(&mut pixels, src);
    egui::ColorImage::new(size, pixels)
}

/// A composite as monitor pixels: document profile → monitor profile (nothing to do in the
/// common sRGB-on-sRGB case).
pub(crate) fn display_image(display: Option<&photocraft_engine::display_color::CanvasDisplay>, buf: &photocraft_compose::Buffer) -> egui::ColorImage {
    match display {
        Some(d) if !d.is_identity() => color_image(&d.to_rgba8(buf)),
        _ => buffer_to_image(buf),
    }
}

/// The canvas display of `doc` on `display` (`None`: the main window's) and a key that changes
/// with it (folded into the canvas caches' preview keys, so a monitor or profile change
/// re-renders).
pub(crate) fn canvas_display(
    app: &PhotocraftApp,
    doc: &Document,
    display: Option<u32>,
) -> (Option<std::sync::Arc<photocraft_engine::display_color::CanvasDisplay>>, u64) {
    match app.session.color.canvas_display_for(doc, display.or(app.session.color.main_display)) {
        Ok(d) => {
            let k = d.key ^ ink_preview_key(doc);
            (Some(d), k)
        }
        Err(_) => (None, ink_preview_key(doc)),
    }
}

/// What a Multichannel document's ink preview depends on beyond its pixels: Color Settings ›
/// Spot (the dot gain the compositor adds). Folded into the display key, so changing the
/// setting redraws open Multichannel documents; other modes don't print inks.
pub(super) fn ink_preview_key(doc: &Document) -> u64 {
    if doc.mode == photocraft_color::ColorMode::Multichannel {
        u64::from(photocraft_compose::multichannel::spot_dot_gain().to_bits()).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1 << 62
    } else {
        0
    }
}

/// [`canvas_display`]'s key for the GPU canvas texture: what the texture stores, the same on
/// every display (the display LUT holds the monitor profile), with the ink preview (Multichannel
/// documents fill it from the CPU compositor, which adds the Spot dot gain).
pub(super) fn texture_key(display: Option<&photocraft_engine::display_color::CanvasDisplay>, doc: &Document) -> u64 {
    display.map_or(0, |d| d.texture_key) ^ ink_preview_key(doc)
}

/// `app.canvases` key: CPU canvas textures are per document and display (they hold monitor
/// values); the GPU canvas state uses [`GPU_OUTPUT`].
pub(crate) fn cache_key(doc: photocraft_doc::DocId, display: Option<u32>) -> (photocraft_doc::DocId, u32) {
    (doc, display.unwrap_or(0))
}

/// `app.canvases` output of the GPU canvas state (one texture per document for all displays).
pub(crate) const GPU_OUTPUT: u32 = u32::MAX;

/// Preview key returned by [`display_doc`] when per-frame `FrameOverride`s are resolved on the plain document.
pub(crate) const FRAME_RESOLVED_KEY: u64 = 1u64 << 42;

/// Preview key bit used by Layer Motion live preview and temporary Rest Pose display.
pub(super) const REST_POSE_KEY_BIT: u64 = 1u64 << 45;

/// Whether `raw_key` represents the plain committed document (with or without resolved `FrameOverride`s).
pub(crate) const fn is_plain_doc_key(raw_key: u64) -> bool {
    raw_key == 0 || raw_key == FRAME_RESOLVED_KEY
}

/// The document to render: the committed one, or a clone with the live adjustment preview applied.
pub(crate) fn display_doc(app: &mut PhotocraftApp, idx: usize) -> (std::sync::Arc<Document>, u64) {
    if let Some(shown) = crate::frame_tool::display_doc(app, idx) {
        return shown;
    }
    if let Some(shown) = crate::type_panels_ui::color_picker::display_doc(app, idx) {
        return shown;
    }
    if let Some(shown) = crate::color_picker_preview::display_doc(app, idx) {
        return shown;
    }
    if let Some(shown) = crate::solid_fill_ui::display_doc(app, idx) {
        return shown;
    }
    if let Some(shown) = crate::pattern_fill_ui::display_doc(app, idx) {
        return shown;
    }
    if let Some(shown) = crate::shape_fill_ui::display_doc(app, idx) {
        return shown;
    }
    if let Some(shown) = crate::type_path_placement::display_doc(app, idx) {
        return shown;
    }
    if let Some(shown) = crate::type_transform::display_doc(app, idx) {
        return shown;
    }
    if let Some(shown) = crate::type_font_preview::display_doc(app, idx) {
        return shown;
    }
    // A paragraph-box handle drag, rendered in the background (#7032).
    if let Some(shown) = crate::type_box_preview::display_doc(app, idx) {
        return shown;
    }
    // Vanishing Point's strokes over the document as it is now (the Layers panel may have
    // changed it since the options bar synced them this frame).
    crate::vp_ui::sync_preview(app);
    // Puppet / Perspective Warp previews hide the layer they draw on a mesh.
    if let Some(shown) = crate::distort_ui::display_doc(app, idx) {
        return shown;
    }
    // Image › Adjustments dialog: a temporary adjustment layer clipped to the target.
    if let Some(shown) = crate::adjust_preview::display_doc(app, idx) {
        return shown;
    }
    // Gradient tool (live) drag, or a stop dragged in the Properties panel.
    if let Some(shown) = crate::gradient_ui::display_doc(app, idx) {
        return shown;
    }
    // Move tool drag: the moving layers at the pointer.
    if let Some(shown) = crate::move_ui::display_doc(app, idx) {
        return shown;
    }
    // Patch Tool drag: the selection healed from where the pointer is.
    if let Some(shown) = crate::patch_preview::display_doc(app, idx) {
        return shown;
    }
    // Content-Aware Move drag or box: the result, once computed in the background. It comes
    // before the reorder preview, which is built from the session document and would drop it.
    if let Some(shown) = crate::cam_preview::display_doc(app, idx) {
        return shown;
    }
    // Live Layers-panel reorder previews the actual composite before mouse release.
    if let Some(shown) = crate::layers_panel_ui::display_reorder(app, idx) {
        return shown;
    }
    // A blend mode hovered in the Layers panel.
    if let Some(shown) = crate::blend_preview::display_doc(app, idx) {
        return shown;
    }
    crate::transform_tool::follow_edits(app);
    let active_layer = app.session.documents()[idx].active_layer;
    if let Some((stroke_doc, base_key)) = live_stroke(app, idx).map(|l| (l.doc().clone(), l.display_key())) {
        if app.ui.timeline.layer_motion_ui.rest_pose
            && app.session.active_index() == Some(idx)
            && let Some(active_id) = active_layer
            && layer_or_ancestor_has_active_motion_or_warp(&stroke_doc, active_id)
        {
            let key = base_key ^ REST_POSE_KEY_BIT;
            if let Some(shown) = memo_display(app, &stroke_doc, key, || {
                let mut doc = (*stroke_doc).clone();
                disable_motion_and_warp_for_rest_pose(&mut doc, active_id);
                Some(doc)
            }) {
                return (shown, key);
            }
        }
        return (stroke_doc, base_key);
    }
    let st = &app.session.documents()[idx];
    if let (Some(t), Some(pv)) = (&app.ui.transform, &app.transform_preview)
        && app.session.active_index() == Some(idx)
        && pv.doc.id == st.doc.id
        && st.doc.layer(photocraft_doc::LayerId(t.layer)).is_some()
    {
        return (pv.doc.clone(), crate::transform_tool::preview_key(pv.session));
    }
    // Layer Style dialog: show its effects live (Cancel just drops the preview).
    let style = app.ui.dialogs.iter().find(|d| d.kind == crate::state::DialogKind::LayerStyle);
    // The Preview checkbox off shows the document as it was when the dialog opened;
    // edits still land in the dialog state and OK applies them whatever it says.
    let preview_on = style.and_then(|d| d.fields.get("preview")).and_then(serde_json::Value::as_bool).unwrap_or(true);
    if style.is_none() || !preview_on {
        app.style_preview = None;
    }
    if let Some(d) = style.filter(|_| preview_on)
        && app.session.active_index() == Some(idx)
    {
        let fields = crate::layer_style::color_picker::preview_fields(app, d.id, &d.fields);
        if crate::layer_style::is_unchanged_from_open(&fields) {
            app.style_preview = None;
        } else {
            let key = (crate::layer_style::preview_hash(&fields) ^ st.revision.wrapping_mul(0x9e37_79b9_7f4a_7c15)) | 1 << 63;
            if app.style_preview.as_ref().map(|p| p.0) != Some(key) {
                let shown = crate::layer_style::preview_document(&st.doc, &app.session.patterns, &fields).map(std::sync::Arc::new);
                if let Err(error) = &shown {
                    log::warn!("Layer Style preview: {error}");
                }
                app.style_preview = Some((key, shown));
            }
            if let Some((_, Ok(doc))) = &app.style_preview {
                return (doc.clone(), key);
            }
        }
    }
    let revision = st.revision;
    let snapshot = st.doc.clone();
    if let Some((layer, params)) = app.live_adjust.clone()
        && let Some(l) = snapshot.layer(layer)
        && let LayerContent::Adjustment(a) = &l.content
    {
        let key = crate::adjust_preview::live_key(app, &snapshot, revision, layer, &params);
        let shown = memo_display(app, &snapshot, key, || {
            let kind = photocraft_engine::commands::adjustment_kind(a);
            let preview = photocraft_engine::adjust_params::from_params(kind, &params, Some(a), snapshot.mode).unwrap_or_else(|_| a.clone());
            let mut doc = (*snapshot).clone();
            if let Some(lm) = doc.layer_mut(layer) {
                lm.content = LayerContent::Adjustment(preview);
                if let Some(motion) = lm.anim_motion.as_deref_mut() {
                    motion.strip_adjustment_tracks();
                }
            }
            Some(doc)
        });
        if let Some(doc) = shown {
            return (doc, key);
        }
    }
    // Duotone documents display through their inks.
    if let Some(shown) = memo_display(app, &snapshot, 1 << 41, || photocraft_engine::mode_cmds::display_document(&snapshot)) {
        return (shown, 1 << 41);
    }
    if let Some(shown) = apply_timeline_live_previews(app, idx, &snapshot, revision, active_layer) {
        return shown;
    }
    // Per-frame visibility/opacity/blend overrides (2D animation FrameOverrides) resolved once per snapshot.
    if has_video_overrides(&snapshot.layers, 0)
        && let Some(shown) = memo_display(app, &snapshot, FRAME_RESOLVED_KEY, || Some(snapshot.frame_resolved().into_owned()))
    {
        return (shown, FRAME_RESOLVED_KEY);
    }
    (snapshot, 0)
}

pub(crate) fn layer_has_active_warp_fx(layer: &photocraft_doc::Layer) -> bool {
    layer.anim_fx.as_deref().is_some_and(|fx| {
        fx.enabled && (fx.wave.enabled || fx.turbulence.enabled || fx.line_boil.enabled || fx.drift.enabled)
    })
}

fn layer_or_ancestor_has_active_motion(doc: &Document, layer_id: photocraft_doc::LayerId) -> bool {
    let Some(path) = doc.path_of(layer_id) else {
        return false;
    };
    for len in 1..=path.len() {
        if let Some(prefix) = path.get(..len)
            && doc.layer_at(prefix).is_some_and(photocraft_doc::Layer::has_active_anim_motion)
        {
            return true;
        }
    }
    false
}

fn layer_or_ancestor_has_active_motion_or_warp(doc: &Document, layer_id: photocraft_doc::LayerId) -> bool {
    layer_or_ancestor_has_active_motion(doc, layer_id)
        || doc.layer(layer_id).is_some_and(layer_has_active_warp_fx)
        || doc.layer(layer_id).is_some_and(photocraft_doc::Layer::has_active_anim_puppet)
}

fn disable_motion_and_warp_for_rest_pose(doc: &mut Document, layer_id: photocraft_doc::LayerId) {
    if let Some(path) = doc.path_of(layer_id) {
        for len in 1..=path.len() {
            if let Some(prefix) = path.get(..len)
                && let Some(layer) = doc.layer_at_mut(prefix)
                && let Some(motion) = layer.anim_motion.as_deref_mut()
            {
                motion.enabled = false;
            }
        }
    }
    if let Some(layer) = doc.layer_mut(layer_id) {
        if let Some(fx) = layer.anim_fx.as_deref_mut() {
            fx.wave.enabled = false;
            fx.turbulence.enabled = false;
            fx.line_boil.enabled = false;
            fx.drift.enabled = false;
        }
        if let Some(p) = layer.anim_puppet.as_deref_mut() {
            p.enabled = false;
        }
    }
}

/// Builds the camera track used to drive synced Anim FX wind while Camera Wind / Gusts are being
/// dragged live (`particles_live_preview` / `camera_fx_live_preview`), plus its cache hash.
fn build_live_wind_camera_override(app: &PhotocraftApp, snapshot: &Document, cur_frame: usize) -> Option<(photocraft_doc::CameraTrack, u64)> {
    use std::hash::{Hash, Hasher};

    if app.ui.timeline.particles_live_preview.is_none() && app.ui.timeline.camera_fx_live_preview.is_none() {
        return None;
    }
    if !photocraft_doc::anim_fx::doc_has_camera_wind_sync(snapshot) {
        return None;
    }
    let cam = snapshot.active_camera_at(cur_frame).filter(|c| c.enabled)?;
    let pt_live = app.ui.timeline.particles_live_preview.filter(|p| p.camera_id == cam.id.0);
    let fx_live = app.ui.timeline.camera_fx_live_preview.filter(|p| p.camera_id == cam.id.0 && p.frame == cur_frame);
    if pt_live.is_none() && fx_live.is_none() {
        return None;
    }
    let mut temp = cam.clone();
    if let Some(pt) = pt_live
        && let Some(slot) = temp.particle_layer_mut(pt.layer_index)
    {
        *slot = pt.particles;
    }
    if let Some(fx) = fx_live {
        let interp = temp
            .fx_track(fx.channel)
            .and_then(|t| t.key_at(cur_frame as u32))
            .map_or(photocraft_doc::CameraInterp::Linear, |k| k.interp);
        temp.set_fx_key(
            fx.channel,
            photocraft_doc::motion::ScalarKey { frame: cur_frame as u32, value: fx.value, interp, breakdown: false },
        );
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (temp.id.0, cur_frame).hash(&mut h);
    temp.particles.hash_into(&mut h);
    temp.hash_fx_at(cur_frame, &mut h);
    Some((temp, h.finish()))
}

type LivePreviewDocInputs = (
    Option<crate::panels::anim_fx_studio::AnimFxLivePreview>,
    Option<photocraft_doc::LayerId>,
    Option<crate::panels::layer_motion_panel::LayerMotionLivePreview>,
    Option<crate::panels::layer_motion_panel::PuppetLivePreview>,
    Option<photocraft_doc::CameraTrack>,
);

fn build_live_preview_doc(snapshot: &Document, inputs: LivePreviewDocInputs) -> Document {
    let (fx_preview, rest_target, motion_preview, puppet_preview, wind_cam) = inputs;
    let mut doc = if has_video_overrides(&snapshot.layers, 0) { snapshot.frame_resolved().into_owned() } else { snapshot.clone() };
    let cur_frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    if let Some(preview) = fx_preview
        && let Some(lm) = doc.layer_mut(photocraft_doc::LayerId(preview.layer_id))
    {
        let mut fx = preview.fx;
        if let Some(v) = &lm.video
            && !v.is_empty()
            && let Some(ov_en) = v.overrides.at(cur_frame.min(v.len().saturating_sub(1))).and_then(|o| o.fx_enabled)
        {
            fx.enabled = ov_en;
        }
        lm.anim_fx = Some(Box::new(fx));
    }
    if let Some(aid) = rest_target {
        disable_motion_and_warp_for_rest_pose(&mut doc, aid);
    }
    if let Some(preview) = motion_preview
        && let Some(lm) = doc.layer_mut(photocraft_doc::LayerId(preview.layer_id))
    {
        lm.anim_motion = Some(Box::new(preview.motion));
    }
    if let Some(preview) = puppet_preview
        && let Some(lm) = doc.layer_mut(photocraft_doc::LayerId(preview.layer_id))
    {
        lm.anim_puppet = Some(Box::new(preview.puppet));
    }
    if let Some(cam) = wind_cam {
        doc.cameras = Some(photocraft_doc::CameraRig::from_single(cam));
    }
    doc
}

fn apply_timeline_live_previews(
    app: &mut PhotocraftApp,
    idx: usize,
    snapshot: &std::sync::Arc<Document>,
    revision: u64,
    active_layer: Option<photocraft_doc::LayerId>,
) -> Option<(std::sync::Arc<Document>, u64)> {
    let cur_frame = snapshot.timeline.as_ref().map_or(0, |t| t.current);
    let fx_preview = app
        .ui
        .timeline
        .anim_fx_live_preview
        .as_ref()
        .filter(|p| p.doc_id == snapshot.id.0 && snapshot.layer(photocraft_doc::LayerId(p.layer_id)).is_some())
        .cloned();
    let motion_preview = app
        .ui
        .timeline
        .layer_motion_live_preview
        .as_ref()
        .filter(|p| p.doc_id == snapshot.id.0 && p.frame == cur_frame && snapshot.layer(photocraft_doc::LayerId(p.layer_id)).is_some())
        .cloned();
    let puppet_preview = app
        .ui
        .timeline
        .puppet_live_preview
        .as_ref()
        .filter(|p| p.doc_id == snapshot.id.0 && p.frame == cur_frame && snapshot.layer(photocraft_doc::LayerId(p.layer_id)).is_some())
        .cloned();
    let rest_target = active_layer.filter(|&aid| {
        app.ui.timeline.layer_motion_ui.rest_pose
            && app.session.active_index() == Some(idx)
            && motion_preview.as_ref().is_none_or(|p| p.layer_id != aid.0)
            && fx_preview.as_ref().is_none_or(|p| p.layer_id != aid.0)
            && puppet_preview.as_ref().is_none_or(|p| p.layer_id != aid.0)
            && layer_or_ancestor_has_active_motion_or_warp(snapshot, aid)
    });
    let wind_cam = build_live_wind_camera_override(app, snapshot, cur_frame);
    if fx_preview.is_none() && motion_preview.is_none() && puppet_preview.is_none() && rest_target.is_none() && wind_cam.is_none() {
        return None;
    }

    let mut hash = 0u64;
    let mut tag = 0u64;
    if let Some((_, wind_hash)) = &wind_cam {
        hash ^= wind_hash.rotate_left(37);
        tag |= REST_POSE_KEY_BIT;
    }
    if let Some(p) = &fx_preview {
        hash ^= p.preview_hash(revision);
        tag |= 1u64 << 43;
    }
    if let Some(p) = &motion_preview {
        hash ^= p.preview_hash(revision).rotate_left(17);
        tag |= REST_POSE_KEY_BIT;
    }
    if let Some(p) = &puppet_preview {
        hash ^= p.preview_hash(revision).rotate_left(29);
        tag |= REST_POSE_KEY_BIT;
    }
    if let Some(aid) = rest_target {
        hash ^= aid.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ revision.rotate_left(7);
        tag |= REST_POSE_KEY_BIT;
    }
    let key = (hash & !(1u64 << 63)) | tag;

    let wind_track = wind_cam.map(|(cam, _)| cam);
    let inputs = (fx_preview, rest_target, motion_preview, puppet_preview, wind_track);
    let doc = memo_display(app, snapshot, key, || Some(build_live_preview_doc(snapshot, inputs)))?;
    Some((doc, key))
}

fn has_video_overrides(layers: &[photocraft_doc::Layer], depth: usize) -> bool {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return false;
    }
    layers.iter().any(|l| {
        l.video.as_ref().is_some_and(|v| !v.overrides.is_empty())
            || l.children().is_some_and(|ch| has_video_overrides(ch, depth + 1))
    })
}

/// `display_doc`'s live-adjust and Duotone documents, built once per document snapshot and key
/// rather than on each of its 3–4 calls a frame (#4527): each build clones the whole document.
fn memo_display(
    app: &mut PhotocraftApp,
    snapshot: &std::sync::Arc<Document>,
    key: u64,
    build: impl FnOnce() -> Option<Document>,
) -> Option<std::sync::Arc<Document>> {
    let id = snapshot.id;
    if let Some((doc, k, shown)) = app.display_memo.get(&id)
        && *k == key
        && doc.ptr_eq(&std::sync::Arc::downgrade(snapshot))
    {
        return Some(shown.clone());
    }
    let Some(shown) = build().map(std::sync::Arc::new) else {
        app.display_memo.remove(&id);
        return None;
    };
    // Entries of closed documents go when another is stored.
    app.display_memo.retain(|_, (doc, _, _)| doc.strong_count() > 0);
    app.display_memo.insert(id, (std::sync::Arc::downgrade(snapshot), key, shown.clone()));
    Some(shown)
}

/// Lattice size of the canvas display LUT (colour management, Proof Colors, Gamut Warning).
const DISPLAY_LUT: usize = 33;

/// Keep the GPU display LUT under `key` (the document's texture or a preview of it) in step with
/// `doc`'s colour management: document → monitor profile and View › Proof Colors / Gamut
/// Warning (the 32-bit preview is applied by the canvas shader, see [`hdr_preview`]). Returns the canvas `display` mode (0 none — the identity, e.g. sRGB on
/// an sRGB monitor —, 1 LUT, 2 LUT + gamut warning, 3 matrix/shaper).
pub(super) fn sync_display_lut(app: &mut PhotocraftApp, doc: &photocraft_doc::Document, key: u64, display: Option<u32>) -> u8 {
    let Some(gpu) = app.gpu.clone() else { return 0 };
    let output = display.unwrap_or(0);
    // Rebuild only when anything feeding the LUT changes.
    let sig = app.session.color.display_signature_for(doc, display);
    if let Some((s, mode)) = gpu.display_lut_signature(key, output)
        && s == sig
    {
        return mode;
    }
    // Keep the curve/matrix/curve stages separate: interpolating a finished display
    // transform on a 33³ lattice crushes shadows when the monitor curve is steep near zero.
    if let Ok(Some(shaper)) = app.session.color.gpu_canvas_matrix_shaper_for(doc, display) {
        gpu.set_display_matrix_shaper(key, output, &shaper);
        gpu.cache_display_lut_signature(key, output, sig, 3);
        return 3;
    }
    let gamut = app.session.color.proof(doc.id).gamut_warning;
    let mode = match app.session.color.gpu_canvas_lut_for(doc, DISPLAY_LUT, display) {
        Ok(Some(bytes)) => {
            gpu.set_display_lut(key, output, DISPLAY_LUT as u32, Some(&bytes));
            if gamut { 2 } else { 1 }
        }
        Ok(None) => {
            gpu.set_display_lut(key, output, DISPLAY_LUT as u32, None);
            0
        }
        Err(e) => {
            let template = "Color management: {error}";
            app.ui.status = crate::i18n::fmt(tl!(template), &[("error", &e.to_string())]);
            gpu.set_display_lut(key, output, DISPLAY_LUT as u32, None);
            0
        }
    };
    gpu.cache_display_lut_signature(key, output, sig, mode);
    mode
}

/// View › 32-bit Preview Options for the GPU canvas shader: (exposure, gamma) when active.
pub(super) fn hdr_preview(app: &PhotocraftApp, doc: &photocraft_doc::Document) -> Option<[f32; 2]> {
    app.session.color.hdr_preview(doc).map(|h| [h.exposure, h.gamma])
}
