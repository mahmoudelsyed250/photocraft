use super::display::{GPU_OUTPUT, cache_key, canvas_display, display_doc, display_image, is_plain_doc_key, texture_key};
use super::filter_preview::filter_channel_preview;
use super::navigator::navigator_waits_for_drag;
use super::strokes::live_stroke;
use super::view_xform::ViewXform;
use super::{CanvasCache, CpuTextures, DRect, DetailTexture, Document, InView, LayerContent, PhotocraftApp, TextureOptions, pos2};

/// Largest texture side we upload; bigger documents are uploaded downsampled, with the part in
/// view added at the screen's resolution when zoomed in (`detail_plan`).
pub const MAX_TEXTURE: u32 = 4096;

/// Preview-key bit folded in while dragging a Layer Style control so release snaps back cleanly.
const STYLE_DRAFT_KEY_BIT: u64 = 1u64 << 46;

/// The largest texture side to upload on this device: [`MAX_TEXTURE`], or less where the GPU
/// allows less (2048 on some older or low-end GPUs and WebGL contexts). Past the device's limit
/// egui asserts and the backend fails to create the texture.
pub(super) fn texture_side(ctx: &egui::Context) -> u32 {
    clamp_texture_side(ctx.input(|i| i.max_texture_side))
}

/// [`texture_side`] for a device whose largest texture side is `max_texture_side`.
pub(super) fn clamp_texture_side(max_texture_side: usize) -> u32 {
    u32::try_from(max_texture_side).unwrap_or(MAX_TEXTURE).clamp(1, MAX_TEXTURE)
}

/// How many document pixels per side one texel of the CPU canvas texture of a `size` document
/// holds when textures are at most `side` texels per side: 1 (full resolution) when it fits.
pub(super) fn texture_factor(size: [u32; 2], side: u32) -> u32 {
    size[0].max(size[1]).div_ceil(side.max(1)).max(1)
}

/// What the CPU canvas draws over its reduced texture so a large document shows its own pixels
/// at 100 % (#7568): the part of the document in view (`region`, document pixels) composited at
/// one texel per `factor` pixels, a power of two no coarser than the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DetailPlan {
    pub factor: u32,
    pub region: DRect,
}

/// The detail region snaps outward to multiples of this many texels, so a small pan reuses it.
const DETAIL_QUANTUM: i32 = 256;

/// The detail texture a CPU canvas view of a `size` document needs, at `zoom` physical pixels
/// per document pixel over `visible` (document pixels), with textures at most `side` texels per
/// side: `None` when the whole-document texture is already as fine as the screen (a document
/// that fits, or a view zoomed out far enough), or nothing of the document is in view.
///
/// A document over `side` (4096 px, or the device's smaller limit) is uploaded reduced, so at
/// 100 % it was drawn magnified and blurred. The detail costs what the window shows, not what the
/// document holds: its side is capped by `side` like any texture, coarsening by powers of two.
pub(crate) fn detail_plan(size: [u32; 2], side: u32, zoom: f32, visible: DRect) -> Option<DetailPlan> {
    if !zoom.is_finite() || zoom <= 0.0 {
        return None;
    }
    let base = texture_factor(size, side);
    let mut factor = crate::adjust_preview::proxy_factor(zoom);
    let bounds = DRect::new(0, 0, i32::try_from(size[0]).ok()?, i32::try_from(size[1]).ok()?);
    let v = visible.intersect(&bounds);
    if v.is_empty() {
        return None;
    }
    while factor < base {
        let q = DETAIL_QUANTUM.saturating_mul(i32::try_from(factor).unwrap_or(i32::MAX));
        let up = |x: i32| x.div_euclid(q).saturating_add(i32::from(x.rem_euclid(q) != 0)).saturating_mul(q);
        let region = DRect::new(v.x0.div_euclid(q).saturating_mul(q), v.y0.div_euclid(q).saturating_mul(q), up(v.x1), up(v.y1)).intersect(&bounds);
        // A reduced region's texel count can round one up (`render_reduced_damage`'s cells).
        let fits = |n: u32| n.div_ceil(factor).saturating_add(1) <= side;
        // Snapped when that fits, else just what is in view (a window near the device's limit).
        for region in [region, v] {
            if !region.is_empty() && fits(region.width()) && fits(region.height()) {
                return Some(DetailPlan { factor, region });
            }
        }
        factor = factor.saturating_mul(2);
    }
    None
}

/// The CPU canvas texture's sampling (#4810). Zoomed in, a full-resolution texture shows each
/// document pixel as a crisp square, as the GPU canvas's sharp nearest filter and Photoshop do;
/// zoomed out it is still filtered. A reduced texture (`factor` > 1) stays bilinear: its texels
/// are averages of several pixels, and squares of them would be blocks the image doesn't have.
pub(super) fn canvas_texture_options(factor: u32) -> TextureOptions {
    if factor > 1 { TextureOptions::LINEAR } else { TextureOptions { magnification: egui::TextureFilter::Nearest, ..TextureOptions::LINEAR } }
}

/// Make sure the canvas texture for document `idx` on `display` is current; returns (texture
/// id, scale).
pub fn ensure_texture(app: &mut PhotocraftApp, ctx: &egui::Context, idx: usize, display: Option<u32>) -> Option<(egui::TextureId, f32)> {
    ensure_texture_in_view(app, ctx, idx, display, None).map(|t| (t.texture, t.scale))
}

/// The document area a filter preview of `preview` size covers, for a `doc` sized document
/// previewed at proxy factor `k`: the document's bounds when it is the document's size (reduced by
/// `k`), else its own size (times `k`) centred on the document's centre, as the GPU canvas centres
/// a size-changing preview (Image › Rotation).
pub(super) fn preview_bounds(doc: photocraft_geom::Size, preview: photocraft_geom::Size, k: u32) -> DRect {
    let k = k.max(1);
    let full = DRect::from_size(doc);
    if doc.width.div_ceil(k) == preview.width && doc.height.div_ceil(k) == preview.height {
        return full;
    }
    let side = |p: u32, d: u32| {
        let covered = i64::from(p) * i64::from(k);
        let x0 = (i64::from(d) - covered).div_euclid(2);
        let clamp = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        (clamp(x0), clamp(x0 + covered))
    };
    let (x0, x1) = side(preview.width, doc.width);
    let (y0, y1) = side(preview.height, doc.height);
    DRect::new(x0, y0, x1, y1)
}

/// [`ensure_texture`], and for a canvas showing `view` of a document too large for one
/// full-resolution texture, the detail texture of the part in view ([`detail_plan`], #7568).
pub(crate) fn ensure_texture_in_view(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    idx: usize,
    display: Option<u32>,
    view: Option<InView>,
) -> Option<CpuTextures> {
    let output = display;
    let (revision, content_rev, last_damage, id, committed_doc) = {
        let st = app.session.documents().get(idx)?;
        (
            st.revision,
            st.content_revision(),
            (st.damage_from(), st.last_damage.map(|r| if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) })),
            st.doc.id,
            st.doc.clone(),
        )
    };
    let (mut doc, mut preview_key) = display_doc(app, idx);
    // A filter dialog's live preview: the GPU canvas draws it from its own texture, but this CPU
    // canvas (no usable GPU, a flipped or pixel-aspect-corrected view, a GPU fallback) showed the
    // document unfiltered. Its result is drawn here instead, as the channel views draw it.
    // A preview reduced for a zoomed-out view (a proxy, factor `k`) covers the whole document at
    // its own size. One whose dimensions change otherwise (Image › Rotation) covers its own area,
    // centred on the document's, as the GPU canvas draws it (`preview_bounds`).
    let committed = committed_doc.bounds();
    let mut bounds = committed;
    let mut reduced = false;
    if let Some((preview, key)) = filter_channel_preview(app, idx, ctx) {
        let k = app.filter_preview.as_ref().map_or(1, |p| p.key.k.max(1));
        bounds = preview_bounds(committed.size(), preview.size, k);
        (doc, preview_key, reduced) = (preview, key, k > 1);
    }
    // Detail textures and partial redraws work in the document's own pixels.
    let reduced = reduced || bounds != committed;
    let style_preview_active = !reduced && layer_style_preview_active(app, preview_key);
    let style_drag = style_preview_active && interactive_layer_style_drag_active(app, ctx, id.0);
    if style_drag {
        preview_key |= STYLE_DRAFT_KEY_BIT;
    }
    let timeline_drag = !reduced && interactive_timeline_drag_active(app, id.0);
    let interactive_drag = timeline_drag || style_drag;
    let side = texture_side(ctx);
    let interactive_cpu_proxy = cpu_interactive_proxy_target(&committed_doc, side, timeline_drag)
        .or_else(|| cpu_layer_style_proxy_target(&doc, side, style_drag));
    let view = view.filter(|_| !reduced && interactive_cpu_proxy.is_none());
    // A flipped view draws a GPU machine's canvas through here: an adjustment dialog's preview of
    // a large document (taken by the GPU path) would cost a full-size CPU composite per change.
    if crate::adjust_preview::shown_key(app) == Some(preview_key)
        && let Some(st) = app.session.documents().get(idx)
        && crate::proxy::preview_factor(&st.doc, crate::proxy::reduced_previews(app)) > 1
    {
        (doc, preview_key) = (st.doc.clone(), 0);
    }
    let (display, display_key) = canvas_display(app, &doc, output);
    let seen = app.canvases.get(&cache_key(id, output)).map(|c| (c.tex_revision, c.tex_preview_key));
    let damage = seen.and_then(|seen| damage_since(app, idx, seen, (revision, preview_key), display_key, last_damage)).filter(|_| !reduced);
    // The detail texture can lag the whole-document one (made or moved later): its own damage.
    let detail_seen = view.and_then(|v| {
        let c = app.canvases.get(&cache_key(id, output))?;
        c.detail.iter().find(|(k, _)| *k == v.key).map(|(_, d)| (d.revision, d.preview_key))
    });
    let detail_damage = match detail_seen {
        Some(s) if Some(s) == seen => damage,
        Some(s) => damage_since(app, idx, s, (revision, preview_key), display_key, last_damage),
        None => None,
    };
    let preview_key = preview_key ^ display_key;
    let playing = app.ui.timeline.playing;
    let factor = texture_factor([doc.size.width, doc.size.height], side);
    let (w, h) = ((doc.size.width / factor).max(1), (doc.size.height / factor).max(1));
    let (target_w, target_h) = match interactive_cpu_proxy {
        Some((_, pw, ph)) => (pw, ph),
        None => expected_cpu_texture_size(&doc, w, h, preview_key, display_key, playing),
    };
    let cur_frame = committed_doc.timeline.as_ref().map_or(0, |t| t.current);
    let needs_upload = {
        let existing = app.canvases.get(&cache_key(id, output));
        existing.is_none_or(|c| {
            c.tex_revision != revision
                || c.tex_preview_key != preview_key
                || c.texture.as_ref().is_none_or(|t| t.size() != [target_w as usize, target_h as usize])
        })
    };
    let interactive_proxy = if needs_upload && let Some((k, _, _)) = interactive_cpu_proxy {
        if style_drag && !timeline_drag {
            Some((k, photocraft_compose::proxy::layer_style_proxy_document(&doc, k)))
        } else {
            let (base_proxy, _) = get_or_build_interactive_proxy(&committed_doc, revision, cur_frame, k);
            Some((k, patch_interactive_proxy_doc(app, &base_proxy, id.0, cur_frame, k)))
        }
    } else {
        None
    };
    let cache_enabled = super::playback_cache::playback_cache_enabled(app);
    let allow_cache_write = super::playback_cache::doc_effective_live_playback_cache_write(app, &committed_doc);
    let allow_disk_spill = super::playback_cache::doc_effective_disk_spill(app, &committed_doc);
    let cache = app.canvases.entry(cache_key(id, output)).or_insert(CanvasCache {
        revision: 0,
        texture: None,
        scale: 1.0,
        preview_key: 0,
        on_gpu: false,
        tex_revision: 0,
        tex_preview_key: 0,
        texture_opaque: false,
        grid: None,
        detail: Vec::new(),
    });
    let size_mismatch = cache.texture.as_ref().is_none_or(|t| t.size() != [target_w as usize, target_h as usize]);
    if cache.tex_revision != revision || size_mismatch || cache.tex_preview_key != preview_key {
        let t0 = crate::gpu_canvas::now_ms();
        let current = cache.texture.as_mut().filter(|t| target_w == w && target_h == h && t.size() == [w as usize, h as usize]);
        let updated = if let (Some(d), Some(t)) = (damage.filter(|_| !interactive_drag), current) {
            // Only what the edit or stroke touched: the reduced texture's pixels over it, with the
            // values the whole reduction gives them (factor 1 is the plain composite of `d`).
            let buf = photocraft_compose::render_reduced_damage(&doc, w, h, d);
            let r = buf.rect;
            if !r.is_empty() {
                let t1 = crate::gpu_canvas::now_ms();
                let image = display_image(display.as_deref(), &buf);
                // Partial uploads can disprove opacity. Once transparent, conservatively keep
                // the checker until a full upload proves the whole texture opaque again.
                cache.texture_opaque &= image.pixels.iter().all(|p| p.is_opaque());
                t.set_partial([r.x0 as usize, r.y0 as usize], image, canvas_texture_options(factor));
                let px = (r.width() as u64 * r.height() as u64).saturating_mul(u64::from(factor).pow(2));
                app.perf.record("rect", px, t1 - t0, crate::gpu_canvas::now_ms() - t1);
            }
            true
        } else {
            upload_cpu_full_frame(
                ctx,
                &mut app.playback_cache,
                &mut app.perf,
                cache,
                CpuFullFrameReq {
                    doc: &doc,
                    committed_doc: &committed_doc,
                    content_rev,
                    display: display.as_deref(),
                    id,
                    output,
                    factor,
                    w,
                    h,
                    preview_key,
                    display_key,
                    t0,
                    playing,
                    interactive_drag,
                    interactive_proxy,
                    allow_disk_spill,
                    cache_enabled,
                    allow_cache_write,
                },
            )
        };
        if updated {
            cache.tex_revision = revision;
            cache.tex_preview_key = preview_key;
        }
    }
    let texture = cache.texture.as_ref()?.id();
    let scale = cache.scale;
    // Without a view (the Navigator's call) the views' detail textures stay as they are.
    let Some(view) = view else { return Some(CpuTextures { texture, scale, bounds, detail: None }) };
    let old = cache.detail.iter().position(|(k, _)| *k == view.key).map(|i| cache.detail.remove(i).1);
    let Some(plan) = detail_plan([doc.size.width, doc.size.height], texture_side(ctx), view.zoom, view.visible) else {
        return Some(CpuTextures { texture, scale, bounds, detail: None });
    };
    let t0 = crate::gpu_canvas::now_ms();
    let name = format!("canvas-detail-{}-{}", id.0, cache_key(id, output).1);
    let detail = update_detail(ctx, &doc, display.as_deref(), name, plan, old, detail_damage, (revision, preview_key));
    if detail.as_ref().is_some_and(|d| d.rendered) {
        app.perf.span("canvas detail", crate::gpu_canvas::now_ms() - t0);
    }
    let Some(mut detail) = detail else { return Some(CpuTextures { texture, scale, bounds, detail: None }) };
    detail.rendered = false;
    // Where its texels lie in the document: reduced texel t covers [t·W/w, (t+1)·W/w).
    let (w, h) = ((doc.size.width / plan.factor).max(1), (doc.size.height / plan.factor).max(1));
    let (sx, sy) = (doc.size.width as f32 / w as f32, doc.size.height as f32 / h as f32);
    let out = detail.out;
    let shown = (detail.texture.id(), [out.x0 as f32 * sx, out.y0 as f32 * sy, out.x1 as f32 * sx, out.y1 as f32 * sy]);
    cache.detail.push((view.key, detail));
    // Views that stopped asking (a closed window, a zoom out) give theirs up past a few.
    if cache.detail.len() > MAX_DETAIL_VIEWS {
        cache.detail.remove(0);
    }
    Some(CpuTextures { texture, scale, bounds, detail: Some(shown) })
}

/// Most CPU canvas views of one document on one display that keep a detail texture.
const MAX_DETAIL_VIEWS: usize = 4;

/// Expected CPU canvas texture dimensions, applying the linked-sequence preview divisor while
/// playing plain video frames so pausing snaps immediately back to full resolution.
fn expected_cpu_texture_size(doc: &Document, w: u32, h: u32, preview_key: u64, display_key: u64, playing: bool) -> (u32, u32) {
    if super::playback_cache::doc_uses_playback_cache(doc) && is_plain_doc_key(preview_key ^ display_key) {
        super::playback_cache::linked_playback_target_size(doc, w, h, playing)
    } else {
        (w, h)
    }
}

/// Returns the fields map of an open Layer Style dialog targeting `doc_id` with Preview enabled.
fn open_layer_style_dialog(app: &PhotocraftApp, doc_id: u64) -> Option<&serde_json::Map<String, serde_json::Value>> {
    app.ui
        .dialogs
        .iter()
        .find(|d| {
            d.kind == crate::state::DialogKind::LayerStyle
                && d.fields.get("__document").and_then(serde_json::Value::as_u64) == Some(doc_id)
                && d.fields.get("preview").and_then(serde_json::Value::as_bool).unwrap_or(true)
        })
        .map(|d| &d.fields)
}

/// Returns `true` when an open Layer Style dialog targets `doc_id` with Preview enabled and the
/// pointer is currently pressed (dragging a style slider or on-canvas shadow/gradient).
pub(super) fn interactive_layer_style_drag_active(app: &PhotocraftApp, ctx: &egui::Context, doc_id: u64) -> bool {
    open_layer_style_dialog(app, doc_id).is_some() && ctx.input(|i| i.pointer.any_down())
}

fn interactive_layer_style_drag_from_dialog(app: &PhotocraftApp, doc_id: u64) -> bool {
    open_layer_style_dialog(app, doc_id)
        .is_some_and(|f| f.get("__stylePointerDown").and_then(serde_json::Value::as_bool).unwrap_or(false))
}

fn layer_style_preview_active(app: &PhotocraftApp, raw_key: u64) -> bool {
    app.style_preview.as_ref().is_some_and(|(k, r)| *k == raw_key && r.is_ok())
}

fn layer_style_proxy_factor(doc: &Document) -> Option<u32> {
    let max_side = doc.size.width.max(doc.size.height);
    if max_side < 768 {
        return None;
    }
    Some(if max_side >= 2560 { 4 } else { 2 })
}

fn cpu_layer_style_proxy_target(doc: &Document, max_side: u32, style_drag: bool) -> Option<(u32, u32, u32)> {
    if !style_drag {
        return None;
    }
    let k = layer_style_proxy_factor(doc)?;
    let pw = doc.size.width.div_ceil(k).max(1);
    let ph = doc.size.height.div_ceil(k).max(1);
    (pw <= max_side && ph <= max_side).then_some((k, pw, ph))
}

/// Returns `true` when an interactive Anim FX, Layer Motion, or Puppet Warp slider/gizmo drag is
/// currently active for `doc_id`.
fn interactive_timeline_drag_active(app: &PhotocraftApp, doc_id: u64) -> bool {
    let tl = &app.ui.timeline;
    tl.anim_fx_live_preview.as_ref().is_some_and(|p| p.doc_id == doc_id)
        || tl.anim_fx_gizmo_drag.is_some_and(|d| {
            let id = match d {
                crate::canvas::anim_fx_overlay::AnimFxGizmoDrag::LightRaysOrigin { doc_id, .. }
                | crate::canvas::anim_fx_overlay::AnimFxGizmoDrag::WaterHorizon { doc_id, .. }
                | crate::canvas::anim_fx_overlay::AnimFxGizmoDrag::CelLightAngle { doc_id, .. } => doc_id,
            };
            id == doc_id
        })
        || tl.layer_motion_gizmo_drag.as_ref().is_some_and(|d| d.doc_id == doc_id)
        || tl.layer_motion_live_preview.as_ref().is_some_and(|p| p.doc_id == doc_id && p.dragging)
        || tl.puppet_pin_drag.as_ref().is_some_and(|d| d.doc_id == doc_id)
        || tl.puppet_live_preview.as_ref().is_some_and(|p| p.doc_id == doc_id && p.dragging)
}

fn interactive_proxy_factor(doc: &Document) -> Option<u32> {
    let max_side = doc.size.width.max(doc.size.height);
    if max_side < 768 || !photocraft_compose::proxy::interactive_proxy_eligible(doc) {
        return None;
    }
    Some(if max_side >= 2560 { 4 } else { 2 })
}

fn cpu_interactive_proxy_target(doc: &Document, max_side: u32, interactive_drag: bool) -> Option<(u32, u32, u32)> {
    if !interactive_drag {
        return None;
    }
    let k = interactive_proxy_factor(doc)?;
    let pw = doc.size.width.div_ceil(k).max(1);
    let ph = doc.size.height.div_ceil(k).max(1);
    (pw <= max_side && ph <= max_side).then_some((k, pw, ph))
}

type InteractiveUploadTag = (u64, u64, [u32; 2]);

struct InteractiveProxyMemo {
    doc_id: u64,
    revision: u64,
    cur_frame: usize,
    factor: u32,
    proxy_doc: Document,
    last_uploaded_key: Option<InteractiveUploadTag>,
}

fn interactive_proxy_cache() -> &'static std::sync::Mutex<Option<InteractiveProxyMemo>> {
    static INTERACTIVE_PROXY_CACHE: std::sync::OnceLock<std::sync::Mutex<Option<InteractiveProxyMemo>>> = std::sync::OnceLock::new();
    INTERACTIVE_PROXY_CACHE.get_or_init(|| std::sync::Mutex::new(None))
}

fn get_or_build_interactive_proxy(committed_doc: &Document, revision: u64, cur_frame: usize, k: u32) -> (Document, Option<InteractiveUploadTag>) {
    {
        let guard = interactive_proxy_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(memo) = guard.as_ref()
            && memo.doc_id == committed_doc.id.0
            && memo.revision == revision
            && memo.cur_frame == cur_frame
            && memo.factor == k
        {
            return (memo.proxy_doc.clone(), memo.last_uploaded_key);
        }
    }
    let resolved = committed_doc.frame_resolved();
    let proxy_doc = photocraft_compose::proxy::interactive_proxy_document(resolved.doc(), k);
    let mut guard = interactive_proxy_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(InteractiveProxyMemo {
        doc_id: committed_doc.id.0,
        revision,
        cur_frame,
        factor: k,
        proxy_doc: proxy_doc.clone(),
        last_uploaded_key: None,
    });
    (proxy_doc, None)
}

fn set_interactive_proxy_uploaded(doc_id: u64, revision: u64, cur_frame: usize, k: u32, tag: InteractiveUploadTag) {
    let mut guard = interactive_proxy_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(memo) = guard.as_mut()
        && memo.doc_id == doc_id
        && memo.revision == revision
        && memo.cur_frame == cur_frame
        && memo.factor == k
    {
        memo.last_uploaded_key = Some(tag);
    }
}

fn patch_interactive_proxy_doc(app: &PhotocraftApp, base_proxy: &Document, doc_id: u64, cur_frame: usize, k: u32) -> Document {
    let mut patched = base_proxy.clone();
    if let Some(preview) = app.ui.timeline.anim_fx_live_preview.as_ref().filter(|p| p.doc_id == doc_id)
        && let Some(lm) = patched.layer_mut(photocraft_doc::LayerId(preview.layer_id))
    {
        let mut fx = preview.fx.clone();
        if let Some(v) = &lm.video
            && !v.is_empty()
            && let Some(ov_en) = v.overrides.at(cur_frame.min(v.len().saturating_sub(1))).and_then(|o| o.fx_enabled)
        {
            fx.enabled = ov_en;
        }
        photocraft_compose::proxy::scale_anim_fx_for_proxy(&mut fx, k);
        lm.anim_fx = Some(Box::new(fx));
    }
    if let Some(preview) = app.ui.timeline.layer_motion_live_preview.as_ref().filter(|p| p.doc_id == doc_id && p.frame == cur_frame)
        && let Some(lm) = patched.layer_mut(photocraft_doc::LayerId(preview.layer_id))
    {
        let mut motion = preview.motion.clone();
        photocraft_compose::proxy::scale_layer_motion_for_proxy(&mut motion, k);
        lm.anim_motion = Some(Box::new(motion));
    }
    if let Some(preview) = app.ui.timeline.puppet_live_preview.as_ref().filter(|p| p.doc_id == doc_id && p.frame == cur_frame)
        && let Some(lm) = patched.layer_mut(photocraft_doc::LayerId(preview.layer_id))
    {
        let mut puppet = preview.puppet.clone();
        photocraft_compose::proxy::scale_layer_puppet_for_proxy(&mut puppet, k);
        lm.anim_puppet = Some(Box::new(puppet));
    }
    patched
}

/// Returns `(key_mix, all_linked_ready)` for playback-cache keying and gating on `LinkedSequence` layers.
fn linked_playback_cache_mix(doc: &Document) -> u64 {
    if photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        u64::from(photocraft_engine::linked_seq_cache::preview_divisor()).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    } else {
        0
    }
}

fn linked_playback_cache_state(doc: &Document, cur_frame: usize) -> (u64, bool) {
    if !photocraft_engine::video_cmds::doc_has_linked_video(doc) {
        return (0, true);
    }
    let mix = linked_playback_cache_mix(doc);
    let ready = photocraft_engine::video_cmds::all_visible_linked_layers_synced(doc, cur_frame);
    (mix, ready)
}

struct CpuFullFrameReq<'a> {
    doc: &'a Document,
    committed_doc: &'a Document,
    content_rev: u64,
    display: Option<&'a photocraft_engine::display_color::CanvasDisplay>,
    id: photocraft_doc::DocId,
    output: Option<u32>,
    factor: u32,
    w: u32,
    h: u32,
    preview_key: u64,
    display_key: u64,
    t0: f64,
    playing: bool,
    interactive_drag: bool,
    interactive_proxy: Option<(u32, Document)>,
    allow_disk_spill: bool,
    cache_enabled: bool,
    allow_cache_write: bool,
}

fn set_cpu_canvas_texture(
    ctx: &egui::Context,
    cache: &mut CanvasCache,
    id: photocraft_doc::DocId,
    output: Option<u32>,
    img: egui::ColorImage,
    factor: u32,
) {
    let opts = canvas_texture_options(factor);
    match cache.texture.as_mut() {
        Some(t) if t.size() == img.size => t.set(img, opts),
        _ => cache.texture = Some(ctx.load_texture(format!("canvas-{}-{}", id.0, cache_key(id, output).1), img, opts)),
    }
    cache.scale = 1.0 / factor as f32;
}

fn upload_cpu_full_frame(
    ctx: &egui::Context,
    playback_cache: &mut super::playback_cache::PlaybackCache,
    perf: &mut crate::gpu_canvas::Perf,
    cache: &mut CanvasCache,
    req: CpuFullFrameReq<'_>,
) -> bool {
    let cur_frame = req.doc.timeline.as_ref().map_or(0, |t| t.current);
    if let Some((k, patched)) = &req.interactive_proxy {
        let full = {
            let _draft = photocraft_compose::InteractiveDraftGuard::enter();
            photocraft_compose::render_at_frame(patched, patched.bounds(), cur_frame)
        };
        let t1 = crate::gpu_canvas::now_ms();
        let img = display_image(req.display, &full);
        cache.texture_opaque = img.pixels.iter().all(|p| p.is_opaque());
        set_cpu_canvas_texture(ctx, cache, req.id, req.output, img, *k);
        perf.record("full", patched.size.width as u64 * patched.size.height as u64, t1 - req.t0, crate::gpu_canvas::now_ms() - t1);
        return true;
    }
    if req.interactive_drag {
        let full = {
            let _draft = photocraft_compose::InteractiveDraftGuard::enter();
            photocraft_compose::render_reduced_at_frame(req.doc, req.w, req.h, cur_frame)
        };
        let t1 = crate::gpu_canvas::now_ms();
        let img = display_image(req.display, &full);
        cache.texture_opaque = img.pixels.iter().all(|p| p.is_opaque());
        set_cpu_canvas_texture(ctx, cache, req.id, req.output, img, req.factor);
        perf.record("full", req.doc.size.width as u64 * req.doc.size.height as u64, t1 - req.t0, crate::gpu_canvas::now_ms() - t1);
        return true;
    }
    let is_cacheable_doc = super::playback_cache::doc_uses_playback_cache(req.doc) && is_plain_doc_key(req.preview_key ^ req.display_key);
    let can_use_cache = req.cache_enabled && is_cacheable_doc;
    let linked_mix = if is_cacheable_doc { linked_playback_cache_mix(req.doc) } else { 0 };
    let (eff_w, eff_h) = if is_cacheable_doc {
        super::playback_cache::linked_playback_target_size(req.doc, req.w, req.h, req.playing)
    } else {
        (req.w, req.h)
    };
    let eff_factor = if eff_w < req.w {
        req.factor.saturating_mul(u32::from(photocraft_engine::linked_seq_cache::preview_divisor()))
    } else {
        req.factor
    };
    let content_key = can_use_cache.then(|| {
        (
            req.id,
            playback_cache.cached_stamp_shared(req.committed_doc, req.content_rev, cur_frame),
            req.display_key ^ linked_mix,
            eff_w,
            eff_h,
        )
    });
    if let Some(k) = content_key
        && let Some((premul, opaque)) = playback_cache.get(k)
        && let Some(img) = super::playback_cache::premul_rgba8_to_color_image(eff_w, eff_h, premul)
    {
        cache.texture_opaque = opaque;
        set_cpu_canvas_texture(ctx, cache, req.id, req.output, img, eff_factor);
        return true;
    }
    let linked_ready = if is_cacheable_doc {
        linked_playback_cache_state(req.doc, cur_frame).1
    } else {
        false
    };
    if req.playing && is_cacheable_doc && !linked_ready && cache.texture.is_some() {
        return false;
    }
    let full = photocraft_compose::render_reduced_at_frame(req.doc, eff_w, eff_h, cur_frame);
    let t1 = crate::gpu_canvas::now_ms();
    let img = display_image(req.display, &full);
    cache.texture_opaque = img.pixels.iter().all(|p| p.is_opaque());
    if req.allow_cache_write && linked_ready && let Some(k) = content_key {
        let premul = super::playback_cache::color_image_to_premul_rgba8(&img);
        playback_cache.insert_with_spill(k, premul, cache.texture_opaque, req.allow_disk_spill);
    }
    set_cpu_canvas_texture(ctx, cache, req.id, req.output, img, eff_factor);
    perf.record("full", req.doc.size.width as u64 * req.doc.size.height as u64, t1 - req.t0, crate::gpu_canvas::now_ms() - t1);
    true
}

/// The detail texture for `plan` at document state `now` (revision, preview key with the display
/// key folded in): `old` as it is when current, updated over `damage` when only that changed
/// within the same region, or rendered again. `None` when the region holds no texels.
#[allow(clippy::too_many_arguments)]
fn update_detail(
    ctx: &egui::Context,
    doc: &Document,
    display: Option<&photocraft_engine::display_color::CanvasDisplay>,
    name: String,
    plan: DetailPlan,
    old: Option<DetailTexture>,
    damage: Option<DRect>,
    now: (u64, u64),
) -> Option<DetailTexture> {
    let (w, h) = ((doc.size.width / plan.factor).max(1), (doc.size.height / plan.factor).max(1));
    let options = canvas_texture_options(plan.factor);
    let (kept, spare) = match old {
        Some(d) if d.plan == plan => (Some(d), None),
        d => (None, d.map(|d| d.texture)),
    };
    if let Some(mut d) = kept {
        if (d.revision, d.preview_key) == now {
            return Some(d);
        }
        // An edit or a stroke step in view: only the texels it touched.
        if let Some(dmg) = damage {
            let dmg = dmg.intersect(&plan.region);
            let buf = (!dmg.is_empty()).then(|| photocraft_compose::render_reduced_damage(doc, w, h, dmg));
            let fits = buf.as_ref().is_none_or(|b| d.out.contains_rect(&b.rect));
            if fits {
                if let Some(b) = buf.filter(|b| !b.rect.is_empty()) {
                    let at = [b.rect.x0.abs_diff(d.out.x0) as usize, b.rect.y0.abs_diff(d.out.y0) as usize];
                    d.texture.set_partial(at, display_image(display, &b), options);
                    d.rendered = true;
                }
                (d.revision, d.preview_key) = now;
                return Some(d);
            }
        }
        return render_detail(ctx, doc, display, name, plan, Some(d.texture), now);
    }
    render_detail(ctx, doc, display, name, plan, spare, now)
}

/// [`update_detail`]'s whole render of `plan`'s region, into `texture` when it is the same size.
fn render_detail(
    ctx: &egui::Context,
    doc: &Document,
    display: Option<&photocraft_engine::display_color::CanvasDisplay>,
    name: String,
    plan: DetailPlan,
    texture: Option<egui::TextureHandle>,
    now: (u64, u64),
) -> Option<DetailTexture> {
    let (w, h) = ((doc.size.width / plan.factor).max(1), (doc.size.height / plan.factor).max(1));
    let options = canvas_texture_options(plan.factor);
    let buf = photocraft_compose::render_reduced_damage(doc, w, h, plan.region);
    let out = buf.rect;
    if out.is_empty() {
        return None;
    }
    let img = display_image(display, &buf);
    let texture = match texture {
        Some(mut t) if t.size() == img.size => {
            t.set(img, options);
            t
        }
        _ => ctx.load_texture(name, img, options),
    };
    Some(DetailTexture { texture, plan, out, revision: now.0, preview_key: now.1, rendered: true })
}

fn layer_has_effective_anim_fx_for_damage(
    l: &photocraft_doc::Layer,
    active_layer: Option<photocraft_doc::LayerId>,
    rest_pose: bool,
) -> bool {
    if rest_pose && Some(l.id) == active_layer {
        l.anim_fx
            .as_deref()
            .is_some_and(|fx| fx.enabled && (fx.light_rays.enabled || fx.water.enabled || fx.cel_shading.enabled))
    } else {
        l.has_active_anim_fx()
    }
}

fn layer_in_active_anim_fx_chain(doc: &photocraft_doc::Document, active_layer: Option<photocraft_doc::LayerId>, rest_pose: bool) -> bool {
    if !doc.has_active_anim_fx() {
        return false;
    }
    let Some(lid) = active_layer else {
        return true;
    };
    let Some(path) = doc.path_of(lid) else {
        return true;
    };
    if (1..=path.len()).any(|depth| {
        doc.layer_at(&path[..depth])
            .is_some_and(|l| layer_has_effective_anim_fx_for_damage(l, active_layer, rest_pose))
    }) {
        return true;
    }
    let Some((&idx, parent_path)) = path.split_last() else {
        return false;
    };
    let siblings: &[photocraft_doc::Layer] = if parent_path.is_empty() {
        &doc.layers
    } else if let Some(children) = doc.layer_at(parent_path).and_then(photocraft_doc::Layer::children) {
        children
    } else {
        return false;
    };
    let mut base = idx;
    while base > 0 && siblings[base].clipped {
        base -= 1;
    }
    let has_clipped_above = siblings.get(base + 1).is_some_and(|l| l.clipped);
    if !siblings[idx].clipped && !has_clipped_above {
        return false;
    }
    if layer_has_effective_anim_fx_for_damage(&siblings[base], active_layer, rest_pose) {
        return true;
    }
    siblings
        .iter()
        .skip(base + 1)
        .take_while(|sib| sib.clipped)
        .any(|sib| sib.visible && layer_has_effective_anim_fx_for_damage(sib, active_layer, rest_pose))
}

fn project_stroke_damage_with(
    doc: &photocraft_doc::Document,
    active_layer: Option<photocraft_doc::LayerId>,
    r: DRect,
    rest_pose: bool,
) -> DRect {
    if r.is_empty() {
        return r;
    }
    if layer_in_active_anim_fx_chain(doc, active_layer, rest_pose) {
        return doc.bounds();
    }
    if !rest_pose
        && let Some(lid) = active_layer
    {
        let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
        let world = photocraft_compose::layer_world_affine(doc, lid, frame);
        let is_identity = world
            .m
            .iter()
            .zip(photocraft_geom::Affine::IDENTITY.m)
            .all(|(&a, b)| a.is_finite() && (a - b).abs() <= 1e-5);
        if !is_identity {
            return photocraft_compose::transform_rect_bounds(r, &world).inflate(4).intersect(&doc.bounds());
        }
    }
    r
}

#[cfg(test)]
fn project_stroke_damage(doc: &photocraft_doc::Document, active_layer: Option<photocraft_doc::LayerId>, r: DRect) -> DRect {
    project_stroke_damage_with(doc, active_layer, r, false)
}

fn stroke_damage_layer(st: &photocraft_engine::DocState) -> Option<photocraft_doc::LayerId> {
    use photocraft_engine::channel_cmds::ChannelTarget;
    let doc_space = matches!(st.channel_view.target, ChannelTarget::Alpha(_))
        || (matches!(st.channel_view.target, ChannelTarget::Composite) && st.doc.quick_mask.is_some());
    if doc_space { None } else { st.active_layer }
}

/// What changed since a canvas cache showed (`revision`, `preview key`) `seen`, when only a
/// rectangle did: the document's damage since revision `damage_from` (one revision, or a whole
/// command's span: [`photocraft_engine::DocState::damage_from`]), or the live stroke's dabs since
/// then. Cached keys have the colour display's key folded in (`^ display_key`); `now`'s is still raw.
pub(crate) fn damage_since(
    app: &PhotocraftApp,
    idx: usize,
    seen: (u64, u64),
    now: (u64, u64),
    display_key: u64,
    (damage_from, last_damage): (u64, Option<DRect>),
) -> Option<DRect> {
    let rest_pose = app.ui.timeline.layer_motion_ui.rest_pose;
    // A brush stroke committed with the pixels its live preview already showed: only the steps
    // this cache hadn't shown yet (usually nothing), not the stroke's whole bounding box.
    if seen.0 + 1 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(c) = app.committed_stroke.as_ref().filter(|c| c.doc == st.doc.id && c.revision == now.0)
        && let Some(r) = c.since(seen.1 ^ display_key)
    {
        let r = project_stroke_damage_with(&st.doc, stroke_damage_layer(st), r, rest_pose);
        let r = if c.relayout.is_empty() {
            r
        } else if r.is_empty() {
            c.relayout
        } else {
            r.union(&c.relayout)
        };
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    // `seen` is within the span the document's damage covers.
    let in_span = seen.0 >= damage_from && seen.0 < now.0;
    if seen.1 == now.1 ^ display_key && in_span {
        return last_damage;
    }
    // Opening, canceling or committing a Free Transform box: the moving layer and the layers
    // drawn over the box, not the whole document (a gigapixel canvas took over a second).
    if let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::transform_tool::damage(app, st.doc.id, (seen.0, seen.1 ^ display_key), now, last_damage)
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::type_transform::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
            .or_else(|| crate::type_path_placement::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1))
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    // Between an adjustment dialog's previews (and the document): the target's area.
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::adjust_preview::switch_region(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(r);
    }
    // Between a Properties-panel adjustment-layer drag's previews (and the document): the
    // layer's area. Without this every parameter value recomposited the whole document (#6839).
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::adjust_preview::live_switch_region(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(r);
    }
    // Between a Move drag's offsets: where the moving layers were and are. Revisions that changed
    // no pixels since `seen` (Auto-Select's pick at the press) count as the same document.
    if (seen.0 == now.0 || (in_span && last_damage.is_some_and(|r| r.is_empty())))
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::move_ui::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    // Between a Patch drag's previews: the areas they healed.
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::patch_preview::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    // Between Vanishing Point stamp previews (and the document): the areas the strokes painted.
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::vp_ui::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    // Between hovered blend modes (and the document): where the layer's blending shows.
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::blend_preview::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    // Between colours under a text or stop Color Picker (and the document): the target layers' bounds.
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::color_picker_preview::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    // Between hovered fonts (and the document): the text layer's old/new ink bounds.
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::type_font_preview::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    // Between a dragged paragraph box's renders (and the document): the layer's old/new ink bounds.
    if seen.0 == now.0
        && let Some(st) = app.session.documents().get(idx)
        && let Some(r) = crate::type_box_preview::damage(app, st.doc.id, now.0, seen.1 ^ display_key, now.1)
    {
        return Some(if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) });
    }
    let l = live_stroke(app, idx).filter(|l| {
        seen.0 == now.0 && (l.display_key() == now.1 || (rest_pose && (l.display_key() ^ super::display::REST_POSE_KEY_BIT) == now.1))
    })?;
    let mask = now.1 ^ l.display_key();
    let raw_seen = seen.1 ^ display_key;
    if mask != 0 && (raw_seen & mask) != mask {
        return None;
    }
    let r = l.since(raw_seen ^ mask)?;
    let target_layer = app.session.documents().get(idx).and_then(stroke_damage_layer);
    let r = project_stroke_damage_with(l.doc(), target_layer, r, rest_pose);
    Some(if r.is_empty() { r } else { r.inflate(effect_reach(&l.doc().layers)) })
}

/// Document `doc`'s canvas caches showed a preview that the edit just committed reproduces
/// (`was_preview` tells its keys): count it as the document itself, so the commit's damage rect
/// refreshes only that area instead of everything.
pub(crate) fn shown_as_document(app: &mut PhotocraftApp, doc: photocraft_doc::DocId, was_preview: impl Fn(u64) -> bool) {
    let Some(d) = app.session.documents().iter().find(|st| st.doc.id == doc).map(|st| st.doc.clone()) else { return };
    if let Some(c) = app.channel_views.get_mut(&doc.0)
        && was_preview(c.preview_key)
    {
        c.preview_key = 0;
    }
    // Every display's cache of the document: the GPU state folds in the texture key, CPU
    // textures their display's key.
    let outputs: Vec<u32> = app.canvases.keys().filter(|k| k.0 == doc).map(|k| k.1).collect();
    for out in outputs {
        let (display, key) = canvas_display(app, &d, (out != 0 && out != GPU_OUTPUT).then_some(out));
        let gpu_key = texture_key(display.as_deref(), &d);
        let Some(c) = app.canvases.get_mut(&(doc, out)) else { continue };
        if was_preview(c.preview_key ^ gpu_key) {
            c.preview_key = gpu_key;
        }
        if was_preview(c.tex_preview_key ^ key) {
            c.tex_preview_key = key;
        }
    }
}

/// How far beyond an edit's damage rect the composite can change: layer effects (shadows, glows,
/// strokes, …) on the edited layer and on the groups around it reach that far.
pub(crate) fn effect_reach(layers: &[photocraft_doc::Layer]) -> i32 {
    layers
        .iter()
        .filter(|l| l.visible)
        .map(|l| {
            let own = if photocraft_compose::effects::has_effects(l) { photocraft_compose::effects::margin(l) } else { 0 };
            let inner = match &l.content {
                LayerContent::Group(g) => effect_reach(&g.children),
                _ => 0,
            };
            own + inner
        })
        .max()
        .unwrap_or(0)
}

/// Dedicated GPU texture key for reduced-resolution linked-sequence playback proxies (bit 60).
pub(crate) fn playback_proxy_gpu_key(doc_id: u64) -> u64 {
    doc_id ^ (1u64 << 60)
}

fn try_gpu_interactive_timeline_proxy(app: &mut PhotocraftApp, idx: usize) -> Option<(u32, u64, [u32; 2])> {
    let gpu = app.gpu.clone()?;
    let (revision, committed_doc) = app.session.documents().get(idx).map(|st| (st.revision, st.doc.clone()))?;
    if !interactive_timeline_drag_active(app, committed_doc.id.0) {
        return None;
    }
    let (doc, raw_key) = display_doc(app, idx);
    if gpu.supports_anim_gpu(&doc) && gpu.is_anim_gpu_ready() {
        return None;
    }
    let k = interactive_proxy_factor(&committed_doc)?;
    let (display, _) = canvas_display(app, &doc, None);
    let display_key = texture_key(display.as_deref(), &doc);
    let cur_frame = committed_doc.timeline.as_ref().map_or(0, |t| t.current);
    let (proxy_doc, last_uploaded_key) = get_or_build_interactive_proxy(&committed_doc, revision, cur_frame, k);
    let proxy_size = [proxy_doc.size.width.max(1), proxy_doc.size.height.max(1)];
    if gpu.format_for(committed_doc.depth, proxy_size) != eframe::wgpu::TextureFormat::Rgba8Unorm
        || u64::from(proxy_size[0]).saturating_mul(u64::from(proxy_size[1])) > 9_000_000
    {
        return None;
    }
    let proxy_key = playback_proxy_gpu_key(committed_doc.id.0);
    let upload_tag = (raw_key, display_key, proxy_size);
    if last_uploaded_key == Some(upload_tag) && gpu.has(proxy_key, proxy_size) {
        return Some((k, proxy_key, proxy_size));
    }
    crate::background_redraw::cancel(app, committed_doc.id);
    let patched = patch_interactive_proxy_doc(app, &proxy_doc, committed_doc.id.0, cur_frame, k);
    let full = {
        let _draft = photocraft_compose::InteractiveDraftGuard::enter();
        photocraft_compose::render_at_frame(&patched, patched.bounds(), cur_frame)
    };
    let encoded = texture_buffer(display.as_deref(), &full);
    let premul = crate::gpu_canvas::premultiply_rgba8(&encoded.px);
    gpu.upload_full(proxy_key, proxy_size, &premul);
    clear_direct_reduced_proxy_memo();
    clear_layer_style_proxy_memo();
    set_interactive_proxy_uploaded(committed_doc.id.0, revision, cur_frame, k, upload_tag);
    Some((k, proxy_key, proxy_size))
}

type LayerStyleProxyMemoEntry = (u64, u64, u64, u32);

fn layer_style_proxy_upload_memo() -> &'static std::sync::Mutex<Option<LayerStyleProxyMemoEntry>> {
    static LAYER_STYLE_PROXY_UPLOAD_MEMO: std::sync::OnceLock<std::sync::Mutex<Option<LayerStyleProxyMemoEntry>>> =
        std::sync::OnceLock::new();
    LAYER_STYLE_PROXY_UPLOAD_MEMO.get_or_init(|| std::sync::Mutex::new(None))
}

fn clear_layer_style_proxy_memo() {
    let mut guard = layer_style_proxy_upload_memo()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = None;
}

fn try_gpu_interactive_layer_style_proxy(app: &mut PhotocraftApp, idx: usize) -> Option<(u32, u64, [u32; 2])> {
    let gpu = app.gpu.clone()?;
    let doc_id = app.session.documents().get(idx)?.doc.id.0;
    if !interactive_layer_style_drag_from_dialog(app, doc_id) {
        return None;
    }
    let (doc, raw_key) = display_doc(app, idx);
    if !layer_style_preview_active(app, raw_key) || gpu_compositor_active_for(&gpu, &doc) {
        return None;
    }
    let k = layer_style_proxy_factor(&doc)?;
    let pw = doc.size.width.div_ceil(k).max(1);
    let ph = doc.size.height.div_ceil(k).max(1);
    let proxy_size = [pw, ph];
    if gpu.format_for(doc.depth, proxy_size) != eframe::wgpu::TextureFormat::Rgba8Unorm
        || u64::from(pw).saturating_mul(u64::from(ph)) > 9_000_000
    {
        return None;
    }
    let (display, _) = canvas_display(app, &doc, None);
    let display_key = texture_key(display.as_deref(), &doc);
    let proxy_key = playback_proxy_gpu_key(doc.id.0);
    let memo_tag = (doc.id.0, raw_key, display_key, k);
    {
        let guard = layer_style_proxy_upload_memo()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *guard == Some(memo_tag) && gpu.has(proxy_key, proxy_size) {
            return Some((k, proxy_key, proxy_size));
        }
    }
    crate::background_redraw::cancel(app, doc.id);
    let cur_frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let proxy_doc = photocraft_compose::proxy::layer_style_proxy_document(&doc, k);
    let full = {
        let _draft = photocraft_compose::InteractiveDraftGuard::enter();
        photocraft_compose::render_at_frame(&proxy_doc, proxy_doc.bounds(), cur_frame)
    };
    let encoded = texture_buffer(display.as_deref(), &full);
    let premul = crate::gpu_canvas::premultiply_rgba8(&encoded.px);
    gpu.upload_full(proxy_key, proxy_size, &premul);
    clear_direct_reduced_proxy_memo();
    {
        let mut guard = layer_style_proxy_upload_memo()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(memo_tag);
    }
    Some((k, proxy_key, proxy_size))
}

type DirectReducedProxyMemoEntry = (u64, super::playback_cache::PlaybackCacheKey);

fn direct_reduced_proxy_upload_memo() -> &'static std::sync::Mutex<Option<DirectReducedProxyMemoEntry>> {
    static DIRECT_REDUCED_PROXY_UPLOAD_MEMO: std::sync::OnceLock<std::sync::Mutex<Option<DirectReducedProxyMemoEntry>>> =
        std::sync::OnceLock::new();
    DIRECT_REDUCED_PROXY_UPLOAD_MEMO.get_or_init(|| std::sync::Mutex::new(None))
}

fn direct_reduced_proxy_is_uploaded(proxy_key: u64, pb_key: super::playback_cache::PlaybackCacheKey) -> bool {
    let guard = direct_reduced_proxy_upload_memo()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard == Some((proxy_key, pb_key))
}

fn set_direct_reduced_proxy_uploaded(proxy_key: u64, pb_key: super::playback_cache::PlaybackCacheKey) {
    let mut guard = direct_reduced_proxy_upload_memo()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some((proxy_key, pb_key));
}

fn clear_direct_reduced_proxy_memo() {
    let mut guard = direct_reduced_proxy_upload_memo()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = None;
}

/// Whether the active GPU compositor can render `doc` directly without falling back to CPU.
fn gpu_compositor_active_for(gpu: &crate::gpu_canvas::GpuCanvas, doc: &Document) -> bool {
    if gpu.uses_anim_gpu(doc) {
        gpu.is_anim_gpu_ready() && gpu.supports_anim_gpu(doc)
    } else {
        gpu.is_compositor_ready_for(doc)
    }
}

#[allow(clippy::too_many_arguments)]
fn try_gpu_direct_reduced_linked_proxy(
    app: &mut PhotocraftApp,
    gpu: &crate::gpu_canvas::GpuCanvas,
    doc: &Document,
    committed_stamp: u64,
    display_key: u64,
    cur_frame: usize,
    div: u8,
    cache_enabled: bool,
    allow_live_cache_write: bool,
) -> Option<(u32, u64, [u32; 2])> {
    if !photocraft_engine::linked_seq_cache::can_use_direct_reduced_playback(doc) {
        return None;
    }
    let k = u32::from(div);
    let (pw, ph) = super::playback_cache::linked_playback_target_size(doc, doc.size.width, doc.size.height, true);
    let proxy_size = [pw, ph];
    if gpu.format_for(doc.depth, proxy_size) != eframe::wgpu::TextureFormat::Rgba8Unorm
        || u64::from(pw).saturating_mul(u64::from(ph)) > 9_000_000
    {
        return None;
    }
    let linked_mix = u64::from(div).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let pb_key = (doc.id, committed_stamp, (display_key ^ (1u64 << 63)) ^ linked_mix, pw, ph);
    let proxy_key = playback_proxy_gpu_key(doc.id.0);
    if direct_reduced_proxy_is_uploaded(proxy_key, pb_key) && gpu.has(proxy_key, proxy_size) {
        return Some((k, proxy_key, proxy_size));
    }
    if cache_enabled && let Some((premul, _)) = app.playback_cache.get(pb_key) {
        gpu.upload_full(proxy_key, proxy_size, premul);
        set_direct_reduced_proxy_uploaded(proxy_key, pb_key);
        return Some((k, proxy_key, proxy_size));
    }
    if let Some((cw, ch, premul, opaque)) = photocraft_engine::linked_seq_cache::compose_direct_reduced_playback_rgba8(doc, cur_frame, div)
        && cw == pw
        && ch == ph
    {
        gpu.upload_full(proxy_key, proxy_size, &premul);
        set_direct_reduced_proxy_uploaded(proxy_key, pb_key);
        if allow_live_cache_write {
            let allow_spill = super::playback_cache::doc_effective_disk_spill(app, doc);
            app.playback_cache.insert_with_spill(pb_key, premul, opaque, allow_spill);
        }
        return Some((k, proxy_key, proxy_size));
    }
    gpu.has(proxy_key, proxy_size).then_some((k, proxy_key, proxy_size))
}

struct AnimPlaybackProxyMemo {
    doc_id: u64,
    revision: u64,
    factor: u32,
    proxy_doc: Document,
}

fn anim_playback_proxy_cache() -> &'static std::sync::Mutex<Option<AnimPlaybackProxyMemo>> {
    static ANIM_PLAYBACK_PROXY_CACHE: std::sync::OnceLock<std::sync::Mutex<Option<AnimPlaybackProxyMemo>>> = std::sync::OnceLock::new();
    ANIM_PLAYBACK_PROXY_CACHE.get_or_init(|| std::sync::Mutex::new(None))
}

fn get_or_build_anim_playback_proxy(committed_doc: &Document, revision: u64, k: u32) -> Document {
    {
        let guard = anim_playback_proxy_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(memo) = guard.as_ref()
            && memo.doc_id == committed_doc.id.0
            && memo.revision == revision
            && memo.factor == k
        {
            return memo.proxy_doc.clone();
        }
    }
    let resolved = committed_doc.frame_resolved();
    let proxy_doc = photocraft_compose::proxy::interactive_proxy_document(resolved.doc(), k);
    let mut guard = anim_playback_proxy_cache().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = Some(AnimPlaybackProxyMemo {
        doc_id: committed_doc.id.0,
        revision,
        factor: k,
        proxy_doc: proxy_doc.clone(),
    });
    proxy_doc
}

fn try_gpu_anim_playback_proxy(
    app: &mut PhotocraftApp,
    idx: usize,
    gpu: &crate::gpu_canvas::GpuCanvas,
    doc: &Document,
    raw_key: u64,
    div: u8,
    cache_enabled: bool,
) -> Option<(u32, u64, [u32; 2])> {
    if div <= 1
        || !is_plain_doc_key(raw_key)
        || doc.has_video_layers()
        || !gpu.uses_anim_gpu(doc)
        || !gpu.is_anim_gpu_ready()
        || !gpu.supports_anim_gpu(doc)
        || !photocraft_compose::proxy::interactive_proxy_eligible(doc)
    {
        return None;
    }
    let k = u32::from(div);
    let pw = doc.size.width.div_ceil(k).max(1);
    let ph = doc.size.height.div_ceil(k).max(1);
    let proxy_size = [pw, ph];
    if (pw == doc.size.width && ph == doc.size.height)
        || gpu.format_for(doc.depth, proxy_size) != eframe::wgpu::TextureFormat::Rgba8Unorm
        || u64::from(pw).saturating_mul(u64::from(ph)) > 9_000_000
    {
        return None;
    }
    let (revision, content_rev, committed_doc) = app.session.documents().get(idx).map(|st| (st.revision, st.content_revision(), st.doc.clone()))?;
    let cur_frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let committed_stamp = app.playback_cache.cached_stamp_shared(&committed_doc, content_rev, cur_frame);
    let (display, _) = canvas_display(app, doc, None);
    let encode_srgb = display.as_deref().is_some_and(|d| d.encode_srgb);
    let display_key = texture_key(display.as_deref(), doc);
    let full_disp = display_key ^ (1u64 << 63);
    let l0_key = (doc.id.0, committed_stamp, full_disp, proxy_size);
    let pb_key = (doc.id, committed_stamp, full_disp, pw, ph);
    let proxy_key = playback_proxy_gpu_key(doc.id.0);
    if cache_enabled && gpu.try_blit_cached_canvas_frame(proxy_key, l0_key) {
        clear_direct_reduced_proxy_memo();
        return Some((k, proxy_key, proxy_size));
    }
    if cache_enabled && let Some((premul, _)) = app.playback_cache.get(pb_key) {
        gpu.upload_full(proxy_key, proxy_size, premul);
        clear_direct_reduced_proxy_memo();
        gpu.store_canvas_frame_from_doc(proxy_key, l0_key, false);
        return Some((k, proxy_key, proxy_size));
    }
    let mut proxy_doc = get_or_build_anim_playback_proxy(&committed_doc, revision, k);
    if let Some(tl) = proxy_doc.timeline.as_mut() {
        tl.current = cur_frame;
    }
    let allow_live_cache_write = super::playback_cache::doc_effective_live_playback_cache_write(app, &committed_doc);
    if gpu.composite_anim_into_key(proxy_key, &proxy_doc, encode_srgb, true).is_ok() {
        clear_direct_reduced_proxy_memo();
        if allow_live_cache_write {
            gpu.store_canvas_frame_from_doc(proxy_key, l0_key, true);
        }
        return Some((k, proxy_key, proxy_size));
    }
    None
}

/// Reduced-resolution GPU playback proxy for interactive Anim FX / Motion / Puppet drags,
/// Half (`1/2`) / Quarter (`1/4`) Anim FX playback, and linked-sequence playback, keeping the
/// primary full-resolution GPU canvas texture untouched for instant snap-back on release or pause.
pub(super) fn ensure_gpu_playback_proxy(app: &mut PhotocraftApp, idx: usize) -> Option<(u32, u64, [u32; 2])> {
    if let Some(proxy) = try_gpu_interactive_timeline_proxy(app, idx) {
        return Some(proxy);
    }
    if let Some(proxy) = try_gpu_interactive_layer_style_proxy(app, idx) {
        return Some(proxy);
    }
    if !app.ui.timeline.playing {
        return None;
    }
    let cache_enabled = super::playback_cache::playback_cache_enabled(app);
    let gpu = app.gpu.clone()?;
    let (doc, raw_key) = display_doc(app, idx);
    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    if div <= 1 {
        return None;
    }
    if let Some(proxy) = try_gpu_anim_playback_proxy(app, idx, &gpu, &doc, raw_key, div, cache_enabled) {
        return Some(proxy);
    }
    if !is_plain_doc_key(raw_key) || !doc.has_video_layers() || !photocraft_engine::video_cmds::doc_has_linked_video(&doc) {
        return None;
    }
    let (display, _) = canvas_display(app, &doc, None);
    let display_key = texture_key(display.as_deref(), &doc);
    let cur_frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let (committed_doc, content_rev) = app.session.documents().get(idx).map(|st| (st.doc.clone(), st.content_revision()))?;
    let allow_live_cache_write = super::playback_cache::doc_effective_live_playback_cache_write(app, &committed_doc);
    let committed_stamp = app.playback_cache.cached_stamp_shared(&committed_doc, content_rev, cur_frame);
    if display.as_deref().is_none_or(|d| d.is_identity())
        && let Some(proxy) = try_gpu_direct_reduced_linked_proxy(
            app,
            &gpu,
            &doc,
            committed_stamp,
            display_key,
            cur_frame,
            div,
            cache_enabled,
            allow_live_cache_write,
        )
    {
        return Some(proxy);
    }
    // For complex documents (effects, masks, non-normal blends, transforms), let the GPU
    // compositor render directly instead of executing synchronous CPU `render_reduced`.
    if gpu_compositor_active_for(&gpu, &doc) {
        return None;
    }
    let k = u32::from(div);
    let (pw, ph) = super::playback_cache::linked_playback_target_size(&doc, doc.size.width, doc.size.height, true);
    let proxy_size = [pw, ph];
    if gpu.format_for(doc.depth, proxy_size) != eframe::wgpu::TextureFormat::Rgba8Unorm
        || u64::from(pw).saturating_mul(u64::from(ph)) > 9_000_000
    {
        return None;
    }
    let (linked_mix, linked_ready) = linked_playback_cache_state(&doc, cur_frame);
    let pb_key = (doc.id, committed_stamp, (display_key ^ (1u64 << 63)) ^ linked_mix, pw, ph);
    let proxy_key = playback_proxy_gpu_key(doc.id.0);
    if cache_enabled && let Some((premul, _)) = app.playback_cache.get(pb_key) {
        gpu.upload_full(proxy_key, proxy_size, premul);
        clear_direct_reduced_proxy_memo();
        Some((k, proxy_key, proxy_size))
    } else if linked_ready {
        let full = photocraft_compose::render_reduced(&doc, pw, ph);
        let encoded = texture_buffer(display.as_deref(), &full);
        let premul = crate::gpu_canvas::premultiply_rgba8(&encoded.px);
        let opaque = encoded.px.iter().all(|p| p[3] >= 0.999);
        gpu.upload_full(proxy_key, proxy_size, &premul);
        clear_direct_reduced_proxy_memo();
        if allow_live_cache_write {
            let allow_spill = super::playback_cache::doc_effective_disk_spill(app, &doc);
            app.playback_cache.insert_with_spill(pb_key, premul, opaque, allow_spill);
        }
        Some((k, proxy_key, proxy_size))
    } else if gpu.has(proxy_key, proxy_size) {
        Some((k, proxy_key, proxy_size))
    } else {
        None
    }
}

struct GpuPlaybackCacheReq<'a> {
    gpu: &'a crate::gpu_canvas::GpuCanvas,
    id: photocraft_doc::DocId,
    doc: &'a Document,
    committed_doc: &'a Document,
    content_rev: u64,
    display: Option<&'a photocraft_engine::display_color::CanvasDisplay>,
    revision: u64,
    preview_key: u64,
    display_key: u64,
    size: [u32; 2],
    present: bool,
    partial: bool,
    gpu_compositor_active: bool,
    cache_enabled: bool,
    allow_live_cache_write: bool,
}

fn gpu_playback_cache_bypass_result(gpu_compositor_active: bool, playing: bool, linked_ready: bool, present: bool) -> Option<bool> {
    if !gpu_compositor_active {
        return None;
    }
    Some(playing && !linked_ready && present)
}

fn should_populate_gpu_playback_miss(playing: bool, req: &GpuPlaybackCacheReq<'_>, linked_ready: bool) -> bool {
    if !linked_ready {
        return false;
    }
    if playing {
        return true;
    }
    !req.partial
        && (u64::from(req.size[0]) * u64::from(req.size[1])) <= 2_500_000
        && (req.doc.has_active_anim_fx() || req.doc.has_active_anim_motion() || req.doc.has_active_anim_puppet())
}

fn mark_gpu_cache_current(app: &mut PhotocraftApp, id: photocraft_doc::DocId, revision: u64, preview_key: u64) {
    if let Some(cache) = app.canvases.get_mut(&(id, GPU_OUTPUT)) {
        cache.revision = revision;
        cache.preview_key = preview_key;
        cache.on_gpu = true;
        cache.texture = None;
    }
}

fn try_gpu_playback_cache(app: &mut PhotocraftApp, req: GpuPlaybackCacheReq<'_>) -> bool {
    let playing = app.ui.timeline.playing;
    let pixels = u64::from(req.size[0]) * u64::from(req.size[1]);
    let eligible = req.cache_enabled
        && !req.partial
        && super::playback_cache::doc_uses_playback_cache(req.doc)
        && req.gpu.format_for(req.doc.depth, req.size) == eframe::wgpu::TextureFormat::Rgba8Unorm
        && pixels <= 9_000_000;
    let cur_frame = req.doc.timeline.as_ref().map_or(0, |t| t.current);
    if eligible {
        let linked_mix = linked_playback_cache_mix(req.doc);
        let stamp = app.playback_cache.cached_stamp_shared(req.committed_doc, req.content_rev, cur_frame);
        let full_disp = (req.display_key ^ (1u64 << 63)) ^ linked_mix;
        let l0_key = (req.id.0, stamp, full_disp, req.size);
        let pb_key = (req.id, stamp, full_disp, req.size[0], req.size[1]);
        let t0 = crate::gpu_canvas::now_ms();
        if req.gpu.try_blit_cached_canvas_frame(req.id.0, l0_key) {
            crate::render_path::note(app, req.id.0, crate::render_path::Path::Gpu { full: false });
            app.perf.record("gpu-cache", pixels, 0.0, crate::gpu_canvas::now_ms() - t0);
            mark_gpu_cache_current(app, req.id, req.revision, req.preview_key);
            return true;
        }
        if let Some((premul, _)) = app.playback_cache.get(pb_key) {
            req.gpu.upload_full(req.id.0, req.size, premul);
            if req.gpu_compositor_active {
                req.gpu.store_canvas_frame_from_doc(req.id.0, l0_key, false);
            }
            crate::render_path::note(app, req.id.0, crate::render_path::Path::Gpu { full: false });
            app.perf.record("gpu-cache", pixels, 0.0, crate::gpu_canvas::now_ms() - t0);
            mark_gpu_cache_current(app, req.id, req.revision, req.preview_key);
            return true;
        }
    }
    if req.gpu_compositor_active {
        let linked_ready = if playing && req.present {
            linked_playback_cache_state(req.doc, cur_frame).1
        } else {
            true
        };
        if let Some(handled) = gpu_playback_cache_bypass_result(req.gpu_compositor_active, playing, linked_ready, req.present) {
            return handled;
        }
    }
    if !eligible {
        return false;
    }
    let (linked_mix, linked_ready) = linked_playback_cache_state(req.doc, cur_frame);
    let pb_key = (
        req.id,
        app.playback_cache.cached_stamp_shared(req.committed_doc, req.content_rev, cur_frame),
        (req.display_key ^ (1u64 << 63)) ^ linked_mix,
        req.size[0],
        req.size[1],
    );
    let t0 = crate::gpu_canvas::now_ms();
    if should_populate_gpu_playback_miss(playing, &req, linked_ready) {
        let full = photocraft_compose::render_reduced_at_frame(req.doc, req.size[0], req.size[1], cur_frame);
        let encoded = texture_buffer(req.display, &full);
        let premul = crate::gpu_canvas::premultiply_rgba8(&encoded.px);
        let opaque = encoded.px.iter().all(|p| p[3] >= 0.999);
        let allow_disk_spill = super::playback_cache::doc_effective_disk_spill(app, req.committed_doc);
        let t1 = crate::gpu_canvas::now_ms();
        req.gpu.upload_full(req.id.0, req.size, &premul);
        if req.allow_live_cache_write {
            app.playback_cache.insert_with_spill(pb_key, premul, opaque, allow_disk_spill);
        }
        app.perf.record("full", pixels, t1 - t0, crate::gpu_canvas::now_ms() - t1);
    } else if playing && req.present {
        // GPU already displays a valid texture while the current linked frame decodes async;
        // leave cache.revision/preview_key stale so ensure_gpu renders as soon as sync completes.
        return true;
    } else {
        return false;
    }
    mark_gpu_cache_current(app, req.id, req.revision, req.preview_key);
    true
}

#[allow(clippy::too_many_arguments)]
fn deferred_playback_cache_key(
    playback_cache: &super::playback_cache::PlaybackCache,
    gpu: &crate::gpu_canvas::GpuCanvas,
    doc: &Document,
    committed_doc: &Document,
    content_rev: u64,
    id: photocraft_doc::DocId,
    raw_key: u64,
    display_key: u64,
    size: [u32; 2],
    partial: bool,
    cache_enabled: bool,
) -> Option<super::playback_cache::PlaybackCacheKey> {
    if !cache_enabled
        || partial
        || !is_plain_doc_key(raw_key)
        || !super::playback_cache::doc_uses_playback_cache(doc)
        || gpu.format_for(doc.depth, size) != eframe::wgpu::TextureFormat::Rgba8Unorm
        || u64::from(size[0]).saturating_mul(u64::from(size[1])) > 9_000_000
    {
        return None;
    }
    let cur_frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let (linked_mix, linked_ready) = linked_playback_cache_state(doc, cur_frame);
    if !linked_ready {
        return None;
    }
    Some((
        id,
        playback_cache.cached_stamp_shared(committed_doc, content_rev, cur_frame),
        (display_key ^ (1u64 << 63)) ^ linked_mix,
        size[0],
        size[1],
    ))
}

fn maybe_start_anim_gpu(gpu: &crate::gpu_canvas::GpuCanvas, ctx: &egui::Context, doc: &Document) {
    if gpu.supports_anim_gpu(doc) {
        gpu.start_anim_gpu(ctx);
    }
}

/// GPU path: make sure document `idx` is current in the GPU canvas. Edits draw their damage;
/// unchanged lower-stack composites can be reused by the compositor inside that region.
/// Returns false if there is no GPU canvas.
pub(super) fn ensure_gpu(app: &mut PhotocraftApp, ctx: &egui::Context, idx: usize, visible: DRect) -> bool {
    let Some(gpu) = app.gpu.clone() else { return false };
    let Some((revision, content_rev, last_damage, id, committed_doc)) =
        app.session.documents().get(idx).map(|st| {
            (
                st.revision,
                st.content_revision(),
                (st.damage_from(), st.last_damage.map(|r| if r.is_empty() { r } else { r.inflate(effect_reach(&st.doc.layers)) })),
                st.doc.id,
                st.doc.clone(),
            )
        })
    else {
        return false;
    };
    let (doc, raw_key) = display_doc(app, idx);
    let (display, _) = canvas_display(app, &doc, None);
    // Repeated pattern tiles sample the same texture, including pixels outside the unwrapped
    // viewport. Refresh the affected document region while Pattern Preview is enabled.
    let blend_visible = if app.ui.view.pattern_preview { doc.bounds() } else { visible };
    // The texture is shared by every display: only what it stores counts, not the monitor.
    let display_key = texture_key(display.as_deref(), &doc);
    let seen = app.canvases.get(&(id, GPU_OUTPUT)).map(|c| (c.revision, c.preview_key));
    let damage_start = crate::gpu_canvas::now_ms();
    let mut damage = seen.and_then(|seen| damage_since(app, idx, seen, (revision, raw_key), display_key, last_damage));
    if let Some(region) = damage {
        damage = Some(crate::blend_preview::clip_damage(app, id, revision, raw_key, region, blend_visible));
    }
    app.perf.stage.damage_ms += crate::gpu_canvas::now_ms() - damage_start;
    // To an adjustment dialog's preview: only what the view shows now (the rest as it moves there).
    if damage.is_some()
        && let Some(r) = seen.filter(|s| s.0 == revision).and_then(|s| crate::adjust_preview::switch_region(app, id, revision, s.1 ^ display_key, raw_key))
    {
        damage = Some(crate::adjust_preview::switch_damage(app, raw_key, r, visible));
    }
    // The same for a Properties-panel drag's previews.
    if damage.is_some()
        && let Some(r) = seen.filter(|s| s.0 == revision).and_then(|s| crate::adjust_preview::live_switch_region(app, id, revision, s.1 ^ display_key, raw_key))
    {
        damage = Some(crate::adjust_preview::live_switch_damage(app, raw_key, r, visible));
    }
    let style_preview_active = layer_style_preview_active(app, raw_key);
    let style_drag = style_preview_active && interactive_layer_style_drag_active(app, ctx, id.0);
    let preview_key = raw_key ^ display_key ^ if style_drag { STYLE_DRAFT_KEY_BIT } else { 0 };
    // The Navigator may draw this texture while it holds the plain document, a Layer Style live
    // preview, or a drag preview that updates the full texture (not an adjustment preview
    // composited only where the view is).
    if is_plain_doc_key(raw_key) || navigator_waits_for_drag(app, idx) || style_preview_active {
        app.navigator_plain.insert(id);
    } else {
        app.navigator_plain.remove(&id);
        app.navigator_gpu.remove(&id);
    }
    let size = [doc.size.width, doc.size.height];
    // A full CPU redraw running in the background: show the blocks it has finished.
    crate::background_redraw::poll(app, &gpu, id);
    let cache = app.canvases.entry((id, GPU_OUTPUT)).or_insert(CanvasCache {
        revision: 0,
        texture: None,
        scale: 1.0,
        preview_key: 0,
        on_gpu: false,
        tex_revision: 0,
        tex_preview_key: 0,
        texture_opaque: false,
        grid: None,
        detail: Vec::new(),
    });
    let present = cache.on_gpu && gpu.has(id.0, size);
    let current = cache.revision == revision && cache.preview_key == preview_key;
    // GPU Memory or Memory Usage changed with nothing to redraw: the new budget, and whether the
    // layers fit it, show at once (the status bar's GPU Memory Full).
    if present && app.perf.gpu_budget_allowance != budget_allowance(app) {
        gpu_budget(app, &gpu, idx, false, visible);
    }
    // Switched to a document whose canvas is already current: size the budget for it and measure
    // whether its layers fit, so GPU Memory Full shows (or clears) at once rather than at its
    // next full refresh. Once per switch: the fit then names this document.
    if present && app.perf.gpu_layer_fit.is_none_or(|f| f.doc != id.0) {
        gpu_budget(app, &gpu, idx, false, visible);
        let fit = gpu.measure_fit(&doc).unwrap_or(crate::gpu_canvas::LayerFit { doc: id.0, needed: 0, budget: 0 });
        crate::render_path::layer_fit(app, fit);
    }
    if present && current {
        // An adjustment preview composited where the view was: catch up where it moved to.
        if let Some(r) = crate::adjust_preview::uncovered(app, id, raw_key, visible) {
            let r = gpu.refresh(id.0, &doc, Some(r), display.as_deref());
            app.perf.record_refresh(&r);
        }
        if let Some(r) = crate::adjust_preview::live_uncovered(app, id, raw_key, visible) {
            let r = gpu.refresh(id.0, &doc, Some(r), display.as_deref());
            app.perf.record_refresh(&r);
        }
        // Blend previews keep offscreen pixels untouched until the view reaches them.
        // Use the normal refresh path so CPU fallback and pending redraws stay synchronized.
        damage = crate::blend_preview::uncovered(app, id, revision, raw_key, blend_visible);
        if damage.is_none() {
            return true;
        }
    }
    // Display textures for a canvas this large would not fit the GPU: the reduced CPU canvas
    // draws it (checked before the memory budget, which walks the history, every frame).
    if !gpu.fits_canvas(&doc) {
        crate::background_redraw::cancel(app, id);
        // Drawn on the CPU canvas: no layer budget applies to it.
        if app.perf.gpu_layer_fit.is_some_and(|f| f.doc == id.0) {
            app.perf.gpu_layer_fit = None;
        }
        let (bytes, budget) = gpu.canvas_fit(&doc).unwrap_or_default();
        crate::render_path::note(app, id.0, crate::render_path::Path::Cpu(crate::render_path::CpuReason::CanvasTooLarge { bytes, budget }));
        return false;
    }
    let partial = present && damage.is_some();
    let is_anim = gpu.uses_anim_gpu(&doc);
    if is_anim && !gpu.is_anim_gpu_ready() {
        maybe_start_anim_gpu(&gpu, ctx, &doc);
    }
    let cache_enabled = super::playback_cache::playback_cache_enabled(app);
    let allow_live_cache_write = super::playback_cache::doc_effective_live_playback_cache_write(app, &committed_doc);
    let gpu_compositor_active = gpu_compositor_active_for(&gpu, &doc);
    if is_plain_doc_key(raw_key)
        && try_gpu_playback_cache(
            app,
            GpuPlaybackCacheReq {
                gpu: &gpu,
                id,
                doc: &doc,
                committed_doc: &committed_doc,
                content_rev,
                display: display.as_deref(),
                revision,
                preview_key,
                display_key,
                size,
                present,
                partial,
                gpu_compositor_active,
                cache_enabled,
                allow_live_cache_write,
            },
        )
    {
        return true;
    }
    let budget_start = crate::gpu_canvas::now_ms();
    gpu_budget(app, &gpu, idx, partial, visible);
    app.perf.stage.damage_ms += crate::gpu_canvas::now_ms() - budget_start;
    let defer = crate::background_redraw::enabled(app);
    let _draft_guard = (interactive_timeline_drag_active(app, id.0) || style_drag).then(photocraft_compose::InteractiveDraftGuard::enter);
    let r = gpu.refresh_with(id.0, &doc, if partial { damage } else { None }, display.as_deref(), defer);
    drop(_draft_guard);
    app.perf.gpu_layer_fit = gpu.layer_fit();
    if r.kind == "lost" || r.kind == crate::gpu_canvas::REFRESH_OVER_BUDGET {
        // The device is gone (`gpu_status` then drops the GPU canvas) or the canvas is over the
        // texture budget: draw this frame on the CPU path.
        crate::background_redraw::cancel(app, id);
        if let Some(reason) = r.fallback {
            crate::render_path::note(app, id.0, crate::render_path::Path::Cpu(reason));
        }
        return false;
    }
    if r.kind == crate::gpu_canvas::REFRESH_DEFERRED {
        // Composited off the UI thread, the visible part first (#4024).
        let region = if partial { damage.unwrap_or(doc.bounds()) } else { doc.bounds() };
        let pb_key = deferred_playback_cache_key(&app.playback_cache, &gpu, &doc, &committed_doc, content_rev, id, raw_key, display_key, size, partial, allow_live_cache_write);
        crate::background_redraw::start_with_playback_key(
            app,
            ctx,
            &gpu,
            doc.clone(),
            display.clone(),
            visible,
            region,
            r.fallback.clone(),
            r.gpu_attempt_ms,
            pb_key,
        );
    } else if partial {
        // The edit drew its damage; blocks of a running redraw still to come follow the edit.
        crate::background_redraw::restart(app, ctx, &gpu, doc.clone(), display.clone(), visible);
    } else {
        crate::background_redraw::cancel(app, id);
    }
    match &r.fallback {
        Some(reason) => crate::render_path::note(app, id.0, crate::render_path::Path::Cpu(reason.clone())),
        None if r.kind.starts_with("gpu") => crate::render_path::note(app, id.0, crate::render_path::Path::Gpu { full: r.kind == "gpu-full" }),
        None => {}
    }
    if r.kind != crate::gpu_canvas::REFRESH_DEFERRED {
        app.perf.record_refresh(&r);
    }
    if r.kind == "full" {
        crate::notices::slow_cpu_refresh(app, id.0, r.composite_ms + r.upload_ms, r.fallback.as_ref());
    }
    if r.kind.starts_with("gpu") {
        app.perf.gpu_uploads = r.uploads;
    }
    if allow_live_cache_write
        && r.kind == "gpu-full"
        && !partial
        && is_plain_doc_key(raw_key)
        && !interactive_timeline_drag_active(app, id.0)
        && super::playback_cache::doc_uses_playback_cache(&doc)
        && gpu.format_for(doc.depth, size) == eframe::wgpu::TextureFormat::Rgba8Unorm
        && u64::from(size[0]).saturating_mul(u64::from(size[1])) <= 9_000_000
    {
        let cur_frame = doc.timeline.as_ref().map_or(0, |t| t.current);
        let (linked_mix, linked_ready) = linked_playback_cache_state(&doc, cur_frame);
        if linked_ready {
            let stamp = app.playback_cache.cached_stamp_shared(&committed_doc, content_rev, cur_frame);
            let full_disp = (display_key ^ (1u64 << 63)) ^ linked_mix;
            let l0_key = (id.0, stamp, full_disp, size);
            let pb_key = (id, stamp, full_disp, size[0], size[1]);
            gpu.store_canvas_frame_from_doc(id.0, l0_key, !app.playback_cache.contains(pb_key));
        }
    }
    let Some(cache) = app.canvases.get_mut(&(id, GPU_OUTPUT)) else { return true };
    cache.revision = revision;
    cache.preview_key = preview_key;
    cache.on_gpu = true;
    cache.texture = None;
    true
}

/// Point the wgpu compositor at what the view shows, and size its memory budget from GPU Memory,
/// or Memory Usage, the document's pixels and History (charged where the GPU shares the system's
/// memory), physical memory and the GPU's own: on full refreshes (pixels counted once per
/// structural change, not per brush dab) and whenever either preference changes.
fn gpu_budget(app: &mut PhotocraftApp, gpu: &crate::gpu_canvas::GpuCanvas, idx: usize, partial: bool, visible: DRect) {
    gpu.set_focus(Some(visible));
    let allowance = budget_allowance(app);
    let changed = app.perf.gpu_budget_allowance != allowance;
    if (partial || app.ui.timeline.playing) && !changed && gpu.memory_budget().is_some() {
        return;
    }
    let Some(st) = app.session.documents().get(idx) else { return };
    let pixels = st.memory_bytes() as u64;
    let budget = crate::gpu_canvas::memory_budget(allowance.0, pixels, crate::gpu_canvas::physical_memory(), gpu.video_memory(), allowance.1);
    gpu.set_memory_budget(budget);
    app.perf.gpu_budget_mb = budget >> 20;
    app.perf.gpu_budget_allowance = allowance;
    if changed && let Some(fit) = gpu.measure_fit(&st.doc) {
        crate::render_path::layer_fit(app, fit);
    }
}

/// Memory Usage and GPU Memory (Preferences › Performance), in bytes.
fn budget_allowance(app: &PhotocraftApp) -> (u64, u64) {
    let performance = &app.session.prefs().performance;
    (u64::from(performance.effective_memory_usage_mb()).saturating_mul(1 << 20), u64::from(performance.gpu_memory_mb).saturating_mul(1 << 20))
}

/// The document pixels a view shows, with a margin for filtering. Uses all four canvas corners
/// so a rotated camera still covers the visible tiles.
pub(crate) fn visible_doc_rect(xf: &ViewXform) -> DRect {
    let r = xf.rect;
    let docs = [xf.to_doc(r.min), xf.to_doc(pos2(r.max.x, r.min.y)), xf.to_doc(r.max), xf.to_doc(pos2(r.min.x, r.max.y))];
    let mut x0 = docs[0][0];
    let mut y0 = docs[0][1];
    let mut x1 = x0;
    let mut y1 = y0;
    for d in docs {
        x0 = x0.min(d[0]);
        y0 = y0.min(d[1]);
        x1 = x1.max(d[0]);
        y1 = y1.max(d[1]);
    }
    let c = |v: f64| v.clamp(-1e9, 1e9) as i32;
    DRect::new(c(x0.floor()) - 2, c(y0.floor()) - 2, c(x1.ceil()) + 2, c(y1.ceil()) + 2)
}

/// Prioritize deferred redraw blocks visible at either the target or the animated display camera.
/// The displayed camera may still show old texture contents outside the target's visible area.
pub(super) fn redraw_focus(target: &ViewXform, displayed: &ViewXform) -> DRect {
    visible_doc_rect(target).union(&visible_doc_rect(displayed))
}

/// A CPU composite as the GPU canvas texture stores it (sRGB-encoded for linear documents).
pub(super) fn texture_buffer<'a>(
    display: Option<&photocraft_engine::display_color::CanvasDisplay>,
    buf: &'a photocraft_compose::Buffer,
) -> std::borrow::Cow<'a, photocraft_compose::Buffer> {
    match display {
        Some(d) => d.texture_buffer(buf),
        None => std::borrow::Cow::Borrowed(buf),
    }
}

pub(crate) fn retain_gpu_documents(app: &mut PhotocraftApp) {
    // Remove a closed adjustment owner's proxy before collecting its live GPU keys.
    crate::adjust_preview::retain_documents(app);
    if let Some(gpu) = &app.gpu {
        // Keep each document's texture plus its preview textures (filter preview, adjustment proxy);
        // retaining only document ids freed the previews every frame (blank canvas while previewing).
        let mut live: Vec<u64> = app
            .session
            .documents()
            .iter()
            .flat_map(|st| {
                [
                    st.doc.id.0,
                    st.doc.id.0 ^ (1u64 << 61),
                    st.doc.id.0 ^ (1u64 << 62),
                    playback_proxy_gpu_key(st.doc.id.0),
                    super::viewport_pages::stream_key(st.doc.id.0),
                ]
            })
            .collect();
        live.extend(crate::adjust_preview::gpu_keys(app));
        gpu.retain(&live);
    }
    crate::background_redraw::retain(app);
    let live_ids: Vec<photocraft_doc::DocId> = app.session.documents().iter().map(|st| st.doc.id).collect();
    app.playback_cache.retain_docs(|d| live_ids.contains(&d));
    // Page work for closed documents (or of a dropped GPU canvas) is cancelled.
    if app.gpu.is_none() {
        app.streams.clear();
    } else {
        let ids: Vec<_> = app.session.documents().iter().map(|st| st.doc.id).collect();
        app.streams.retain(|id, _| ids.contains(id));
    }
    // Upload markers must not outlive the resources they describe: native reopen can reuse
    // both the document ID and revision before the next frame while a preview dialog stays open.
    let documents = app.session.documents();
    if app.filter_preview.as_ref().is_some_and(|preview| !documents.iter().any(|st| st.doc.id == preview.key.doc)) {
        app.filter_preview = None;
    }
    if app.proxy_uploaded.is_some_and(|(doc, _)| !documents.iter().any(|st| st.doc.id == doc)) {
        app.proxy_uploaded = None;
        app.proxy = None;
    }
}

#[cfg(test)]
mod playback_proxy_tests {
    use super::playback_proxy_gpu_key;

    #[test]
    fn playback_proxy_gpu_key_is_distinct_from_doc_and_other_preview_keys() {
        for doc_id in [1u64, 42, 999_999] {
            let key = playback_proxy_gpu_key(doc_id);
            assert_ne!(key, doc_id);
            assert_ne!(key, doc_id ^ (1u64 << 61));
            assert_ne!(key, doc_id ^ (1u64 << 62));
            assert_ne!(key, super::super::viewport_pages::stream_key(doc_id));
        }
    }

    #[test]
    fn frame_override_doc_uses_plain_doc_key_and_matches_playback_cache_stamp() {
        use std::sync::Arc;
        use photocraft_doc::{AnimFxWave, FrameOverride, LayerAnimFx, PixelFormat, Surface, Timeline, VideoData};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 16, "height": 16 })).expect("new doc");
        {
            let st = app.session.active_mut().expect("active doc");
            let doc = Arc::make_mut(&mut st.doc);
            doc.timeline = Some(Timeline { fps: 24.0, duration: 12, current: 0, work_start: 0, work_end: 12, ..Default::default() });
            let layer = &mut doc.layers[0];
            let mut s0 = Surface::new(PixelFormat::RGBA8);
            s0.write_pixel(4, 4, &[1.0, 0.2, 0.1, 1.0]);
            let mut video = VideoData::new(vec![s0], 24.0);
            video.extend_hold_by(0, 1);
            video.overrides.set(0, FrameOverride { fx_enabled: Some(false), ..Default::default() });
            layer.video = Some(video);
            layer.anim_fx = Some(Box::new(LayerAnimFx {
                enabled: true,
                wave: AnimFxWave { enabled: true, ..Default::default() },
                ..Default::default()
            }));
        }

        let (shown, raw_key) = super::display_doc(&mut app, 0);
        assert_eq!(raw_key, super::super::display::FRAME_RESOLVED_KEY);
        assert!(super::super::display::is_plain_doc_key(raw_key));
        assert!(
            !shown.layers[0].anim_fx.as_deref().expect("resolved anim_fx").enabled,
            "frame_resolved display copy must disable anim_fx on frame 0"
        );

        let ctx = egui::Context::default();
        super::ensure_texture(&mut app, &ctx, 0, None).expect("cpu texture upload");

        let committed = &app.session.documents()[0].doc;
        assert!(
            super::super::playback_cache::is_frame_in_playback_cache(&app, committed, 0),
            "PlaybackCache entry written via ensure_texture must match committed doc content_stamp(0)"
        );
        assert!(
            !super::super::playback_cache::is_frame_in_playback_cache(&app, committed, 1),
            "unrendered frame 1 with distinct override state must not report cached"
        );
    }

    #[test]
    fn live_stroke_damage_stays_local_on_static_layer_when_other_layer_has_anim_fx() {
        use photocraft_doc::{AnimFxWave, LayerAnimFx};
        use std::sync::Arc;

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 256, "height": 256 })).expect("new doc");
        app.run("layer.new.layer", serde_json::json!({ "name": "StaticPaint" })).expect("second layer");

        let (fx_layer_id, plain_layer_id) = {
            let st = app.session.active_mut().expect("active doc");
            let doc = Arc::make_mut(&mut st.doc);
            let l0 = doc.layers[0].id;
            let l1 = doc.layers[1].id;
            doc.layers[0].anim_fx = Some(Box::new(LayerAnimFx {
                enabled: true,
                wave: AnimFxWave { enabled: true, ..Default::default() },
                ..Default::default()
            }));
            (l0, l1)
        };

        let doc = &app.session.active().expect("active doc").doc;
        let local_dab = super::DRect::new(100, 100, 120, 120);
        let dmg_plain = super::project_stroke_damage(doc, Some(plain_layer_id), local_dab);
        assert_eq!(dmg_plain, local_dab, "plain layer outside Anim FX chain must keep local dab damage");
        assert_ne!(dmg_plain, doc.bounds(), "plain layer must not trigger full-canvas redraw");

        let dmg_fx = super::project_stroke_damage(doc, Some(fx_layer_id), local_dab);
        assert_eq!(dmg_fx, doc.bounds(), "layer with active Anim FX must redraw full doc bounds");
    }

    #[test]
    fn rest_pose_disables_wave_warp_in_display_doc_and_keeps_local_stroke_damage() {
        use photocraft_doc::{AnimFxCelShading, AnimFxWave, LayerAnimFx};
        use std::sync::Arc;

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 256, "height": 256 })).expect("new doc");

        let wave_layer_id = {
            let st = app.session.active_mut().expect("active doc");
            let doc = Arc::make_mut(&mut st.doc);
            let l0 = &mut doc.layers[0];
            assert!(l0.anim_motion.is_none());
            l0.anim_fx = Some(Box::new(LayerAnimFx {
                enabled: true,
                wave: AnimFxWave { enabled: true, ..Default::default() },
                cel_shading: AnimFxCelShading { enabled: false, ..Default::default() },
                ..Default::default()
            }));
            l0.id
        };

        // Rest Pose OFF: display_doc keeps wave.enabled = true and stroke damage is full doc bounds.
        app.ui.timeline.layer_motion_ui.rest_pose = false;
        let (normal_doc, _) = super::display_doc(&mut app, 0);
        assert!(
            normal_doc.layer(wave_layer_id).expect("layer").anim_fx.as_deref().expect("fx").wave.enabled,
            "Rest Pose OFF must preserve wave.enabled"
        );
        let local_dab = super::DRect::new(90, 90, 110, 110);
        let committed = &app.session.active().expect("doc").doc;
        assert_eq!(
            super::project_stroke_damage_with(committed, Some(wave_layer_id), local_dab, false),
            committed.bounds(),
            "Rest Pose OFF on Wave layer must recomposite full doc bounds"
        );

        // Rest Pose ON: display_doc disables wave.enabled (even without LayerMotion) and damage stays local.
        app.ui.timeline.layer_motion_ui.rest_pose = true;
        let (rest_doc, rest_key) = super::display_doc(&mut app, 0);
        assert_ne!(rest_key, 0, "Rest Pose on Wave-only layer must produce a non-zero preview key");
        assert!(
            !rest_doc.layer(wave_layer_id).expect("layer").anim_fx.as_deref().expect("fx").wave.enabled,
            "Rest Pose ON must disable wave.enabled in display_doc"
        );
        let committed = &app.session.active().expect("doc").doc;
        let dmg_rest = super::project_stroke_damage_with(committed, Some(wave_layer_id), local_dab, true);
        assert_eq!(dmg_rest, local_dab, "Rest Pose ON on Wave-only layer must keep local dab damage");
        assert_ne!(dmg_rest, committed.bounds(), "Rest Pose ON must not force full-canvas recomposite");
    }

    #[test]
    fn gpu_playback_cache_bypass_skips_cpu_cache_when_gpu_compositor_active_and_holds_unready_linked() {
        assert_eq!(super::gpu_playback_cache_bypass_result(true, true, true, true), Some(false));
        assert_eq!(super::gpu_playback_cache_bypass_result(true, false, false, true), Some(false));
        assert_eq!(super::gpu_playback_cache_bypass_result(true, true, false, true), Some(true));
        assert_eq!(super::gpu_playback_cache_bypass_result(true, true, false, false), Some(false));
        assert_eq!(super::gpu_playback_cache_bypass_result(false, true, true, true), None);
        assert_eq!(super::gpu_playback_cache_bypass_result(false, false, true, true), None);
    }

    #[test]
    fn playback_cache_hit_does_not_wait_for_linked_sync() {
        use std::sync::Arc;
        use photocraft_doc::{ColorMode, Document, Layer, LinkedSequence, PixelFormat, SampleType, Size, Surface, Timeline, VideoData};

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut doc = Document::new("linked-deadlock", Size::new(16, 16), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 36_504, current: 0, work_start: 0, work_end: 36_504, ..Default::default() });
        let mut layer = Layer::raster("LinkedSeq", PixelFormat::RGBA8);
        let mut video = VideoData::new(vec![Surface::new(PixelFormat::RGBA8), Surface::new(PixelFormat::RGBA8)], 24.0);
        if let Some(cid0) = video.cel_at(0)
            && let Some(c0) = video.cel_mut(cid0)
        {
            c0.linked_index = Some(0);
        }
        if let Some(cid1) = video.cel_at(1)
            && let Some(c1) = video.cel_mut(cid1)
        {
            c1.linked_index = Some(1);
        }
        video.linked = Some(Arc::new(LinkedSequence {
            files: ["nonexistent_0001.png".to_string(), "nonexistent_0002.png".to_string()].into_iter().collect(),
            ..Default::default()
        }));
        layer.video = Some(video);
        doc.layers.push(layer);

        let (linked_mix, linked_ready_0) = super::linked_playback_cache_state(&doc, 0);
        assert!(!linked_ready_0, "unloaded linked frame must report linked_ready == false");
        let (eff_w, eff_h) = super::super::playback_cache::linked_playback_target_size(&doc, 16, 16, true);
        let (display, display_key) = super::canvas_display(&app, &doc, None);
        let key_f0 = (doc.id, doc.content_stamp(0), display_key ^ linked_mix, eff_w, eff_h);
        app.playback_cache.insert_with_spill(key_f0, [0u8, 255, 0, 255].repeat((eff_w * eff_h) as usize), true, false);

        let ctx = egui::Context::default();
        let mut cache = super::CanvasCache {
            revision: 0,
            texture: None,
            scale: 1.0,
            preview_key: 0,
            on_gpu: false,
            tex_revision: 0,
            tex_preview_key: 0,
            texture_opaque: false,
            grid: None,
            detail: Vec::new(),
        };
        let hit = super::upload_cpu_full_frame(
            &ctx,
            &mut app.playback_cache,
            &mut app.perf,
            &mut cache,
            super::CpuFullFrameReq {
                doc: &doc,
                committed_doc: &doc,
                content_rev: 0,
                display: display.as_deref(),
                id: doc.id,
                output: None,
                factor: 1,
                w: 16,
                h: 16,
                preview_key: display_key,
                display_key,
                t0: 0.0,
                playing: true,
                interactive_drag: false,
                interactive_proxy: None,
                allow_disk_spill: false,
                cache_enabled: true,
                allow_cache_write: false,
            },
        );
        assert!(hit, "cached linked frame must display immediately even when linked_ready == false");
        assert!(cache.texture.is_some());

        // Advance to uncached frame 1: miss with linked_ready == false must hold existing texture.
        let mut doc_f1 = doc.clone();
        doc_f1.timeline.as_mut().expect("timeline").current = 1;
        let miss = super::upload_cpu_full_frame(
            &ctx,
            &mut app.playback_cache,
            &mut app.perf,
            &mut cache,
            super::CpuFullFrameReq {
                doc: &doc_f1,
                committed_doc: &doc_f1,
                content_rev: 0,
                display: display.as_deref(),
                id: doc_f1.id,
                output: None,
                factor: 1,
                w: 16,
                h: 16,
                preview_key: display_key,
                display_key,
                t0: 0.0,
                playing: true,
                interactive_drag: false,
                interactive_proxy: None,
                allow_disk_spill: false,
                cache_enabled: true,
                allow_cache_write: false,
            },
        );
        assert!(!miss, "uncached linked frame with linked_ready == false must hold previous texture");
        assert_eq!(super::gpu_playback_cache_bypass_result(true, true, false, true), Some(true));
    }

    #[test]
    fn pure_linked_sequence_auto_mode_reads_existing_cache_without_writing_new_live_entries() {
        use std::sync::Arc;
        use photocraft_doc::{ColorMode, Document, Layer, LayerContent, LinkedSequence, PixelFormat, SampleType, Size, Surface, Timeline, VideoData};
        use crate::panels::timeline_ui::PlaybackCacheMode;

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;

        let mut doc = Document::new("linked-auto-read-only", Size::new(16, 16), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 4, current: 0, work_start: 0, work_end: 4, ..Default::default() });
        let seq = Arc::new(LinkedSequence {
            base_dir: format!("__test_auto_readonly_{}", std::process::id()),
            files: ["f0.png".to_string(), "f1.png".to_string()].into_iter().collect(),
            ..Default::default()
        });
        let mut layer = Layer::raster("LinkedSeq", PixelFormat::RGBA8);
        let mut video = VideoData::new(vec![Surface::new(PixelFormat::RGBA8), Surface::new(PixelFormat::RGBA8)], 24.0);
        if let Some(cid0) = video.cel_at(0)
            && let Some(c0) = video.cel_mut(cid0)
        {
            c0.linked_index = Some(0);
        }
        if let Some(cid1) = video.cel_at(1)
            && let Some(c1) = video.cel_mut(cid1)
        {
            c1.linked_index = Some(1);
        }
        video.linked = Some(Arc::clone(&seq));
        layer.video = Some(video);
        doc.layers.push(layer);

        assert!(super::super::playback_cache::playback_cache_enabled(&app));
        let allow_write = super::super::playback_cache::doc_effective_live_playback_cache_write(&app, &doc);
        assert!(!allow_write, "pure linked sequence in Auto mode must skip live playback cache writes");

        let linked_mix = super::linked_playback_cache_mix(&doc);
        let (display, display_key) = super::canvas_display(&app, &doc, None);
        let key_f0 = (doc.id, doc.content_stamp(0), display_key ^ linked_mix, 16, 16);
        app.playback_cache.insert_with_spill(key_f0, [10u8, 200, 30, 255].repeat(16 * 16), true, false);
        assert_eq!(app.playback_cache.len(), 1);

        let ctx = egui::Context::default();
        let mut cache = super::CanvasCache {
            revision: 0,
            texture: None,
            scale: 1.0,
            preview_key: 0,
            on_gpu: false,
            tex_revision: 0,
            tex_preview_key: 0,
            texture_opaque: false,
            grid: None,
            detail: Vec::new(),
        };

        // Cached frame 0 hits even when allow_cache_write is false.
        let hit = super::upload_cpu_full_frame(
            &ctx,
            &mut app.playback_cache,
            &mut app.perf,
            &mut cache,
            super::CpuFullFrameReq {
                doc: &doc,
                committed_doc: &doc,
                content_rev: 0,
                display: display.as_deref(),
                id: doc.id,
                output: None,
                factor: 1,
                w: 16,
                h: 16,
                preview_key: display_key,
                display_key,
                t0: 0.0,
                playing: false,
                interactive_drag: false,
                interactive_proxy: None,
                allow_disk_spill: false,
                cache_enabled: true,
                allow_cache_write: allow_write,
            },
        );
        assert!(hit);
        assert!(cache.texture.is_some());
        assert_eq!(app.playback_cache.len(), 1);

        // Make frame 1 ready in linked_seq_cache so upload_cpu_full_frame renders it cleanly.
        let mut doc_f1 = doc.clone();
        doc_f1.timeline.as_mut().expect("timeline").current = 1;
        let div = photocraft_engine::linked_seq_cache::preview_divisor();
        let mut s1 = Surface::new(PixelFormat::RGBA8);
        s1.write_pixel(0, 0, &[0.8, 0.2, 0.1, 1.0]);
        let lk1 = photocraft_engine::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 1, doc_f1.size, PixelFormat::RGBA8, div);
        photocraft_engine::linked_seq_cache::insert_cached(lk1, s1.clone());
        doc_f1.layers[1].content = LayerContent::Raster(s1);
        assert!(super::linked_playback_cache_state(&doc_f1, 1).1, "frame 1 linked surface must be ready");

        let rendered = super::upload_cpu_full_frame(
            &ctx,
            &mut app.playback_cache,
            &mut app.perf,
            &mut cache,
            super::CpuFullFrameReq {
                doc: &doc_f1,
                committed_doc: &doc_f1,
                content_rev: 0,
                display: display.as_deref(),
                id: doc_f1.id,
                output: None,
                factor: 1,
                w: 16,
                h: 16,
                preview_key: display_key,
                display_key,
                t0: 0.0,
                playing: false,
                interactive_drag: false,
                interactive_proxy: None,
                allow_disk_spill: false,
                cache_enabled: true,
                allow_cache_write: false,
            },
        );
        assert!(rendered);
        assert_eq!(
            app.playback_cache.len(),
            1,
            "rendering uncached frame with allow_cache_write = false must not insert into PlaybackCache"
        );
    }

    #[test]
    fn direct_reduced_proxy_memo_tracks_and_clears_uploaded_key() {
        let proxy_key = playback_proxy_gpu_key(7);
        let pb_key_a = (photocraft_doc::DocId(7), 111, 222, 640, 360);
        let pb_key_b = (photocraft_doc::DocId(7), 112, 222, 640, 360);

        super::clear_direct_reduced_proxy_memo();
        assert!(!super::direct_reduced_proxy_is_uploaded(proxy_key, pb_key_a));

        super::set_direct_reduced_proxy_uploaded(proxy_key, pb_key_a);
        assert!(super::direct_reduced_proxy_is_uploaded(proxy_key, pb_key_a));
        assert!(!super::direct_reduced_proxy_is_uploaded(proxy_key, pb_key_b));
        assert!(!super::direct_reduced_proxy_is_uploaded(proxy_key ^ 1, pb_key_a));

        super::clear_direct_reduced_proxy_memo();
        assert!(!super::direct_reduced_proxy_is_uploaded(proxy_key, pb_key_a));
    }

    #[test]
    fn layer_style_drag_sets_draft_key_bit_and_clears_on_release() {
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", serde_json::json!({ "width": 32, "height": 32 })).expect("new doc");
        let doc_id = app.session.active().expect("active doc").doc.id.0;

        let ctx = egui::Context::default();
        let press = |pressed: bool| {
            let mut raw = egui::RawInput::default();
            raw.events.push(egui::Event::PointerButton {
                pos: egui::pos2(12.0, 12.0),
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            });
            let _ = ctx.run_ui(raw, |_| {});
        };

        // No dialog open: false even when pointer is down.
        press(true);
        assert!(ctx.input(|i| i.pointer.any_down()));
        assert!(!super::interactive_layer_style_drag_active(&app, &ctx, doc_id));

        // Open Layer Style dialog with preview enabled (default true): true while pointer down.
        let _ = crate::layer_style::open(&mut app, None).expect("open layer style");
        assert!(super::interactive_layer_style_drag_active(&app, &ctx, doc_id));
        assert!(!super::interactive_layer_style_drag_active(&app, &ctx, doc_id.wrapping_add(1)));

        let base_key = 0x1234u64;
        let drag_key = base_key ^ if super::interactive_layer_style_drag_active(&app, &ctx, doc_id) { super::STYLE_DRAFT_KEY_BIT } else { 0 };
        assert_ne!(drag_key & super::STYLE_DRAFT_KEY_BIT, 0);

        // Preview disabled: false even while pointer stays down.
        app.ui.dialogs[0].fields.insert("preview".into(), serde_json::json!(false));
        assert!(!super::interactive_layer_style_drag_active(&app, &ctx, doc_id));

        // Re-enable preview, then release pointer: flips back to false and clears draft bit.
        app.ui.dialogs[0].fields.insert("preview".into(), serde_json::json!(true));
        assert!(super::interactive_layer_style_drag_active(&app, &ctx, doc_id));
        press(false);
        assert!(!ctx.input(|i| i.pointer.any_down()));
        assert!(!super::interactive_layer_style_drag_active(&app, &ctx, doc_id));
        let release_key = base_key ^ if super::interactive_layer_style_drag_active(&app, &ctx, doc_id) { super::STYLE_DRAFT_KEY_BIT } else { 0 };
        assert_eq!(release_key & super::STYLE_DRAFT_KEY_BIT, 0);
    }
}
