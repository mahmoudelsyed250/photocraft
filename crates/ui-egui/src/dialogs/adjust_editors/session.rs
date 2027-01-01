use std::borrow::Cow;

use photocraft_doc::motion::{AnimChannelId, LayerMotion};
use serde_json::Map;

use super::basic::{apply_auto, reset_color_balance};
use super::gradient_map::{gradient_presets, is_gray, swatches};
use super::{
    AdjustKeyAction, AdjustKeyCx, Adjustment, EditorCx, HistSource, LayerId, PhotocraftApp, RichText, Tokens, Value, adjust_params, editor_with_keys, json,
    needs_histogram, space_of, tone,
};

/// Root of an adjustment layer's Properties editor view state in egui memory.
pub fn layer_mem(id: LayerId) -> egui::Id {
    egui::Id::unique(("adjust-layer", id.0))
}

/// Kinds whose Properties edits follow Photoshop's history and Reset (measured for Color Balance,
/// Photoshop 25.4): consecutive edits of the layer make one history step, and Reset first returns
/// to the settings the layer had when the panel started showing it.
fn photoshop_session(kind: &str) -> bool {
    kind == "colorBalance"
}

/// The `coalesce` key of a layer's Properties edits (one history step while they follow each
/// other, like Photoshop's "Modify … Layer").
pub fn properties_coalesce(id: LayerId) -> String {
    format!("properties-adjustment:{}", id.0)
}

/// A layer's Properties session: document, last pass drawn, the settings the panel found, and
/// whether the panel edited them since (or since the last Reset).
type Session = (u64, u64, Value, bool);

fn session_key(id: LayerId) -> egui::Id {
    layer_mem(id).with("session")
}

/// Remember the settings `id` (in document `doc`) had when the panel started showing it: kept
/// while it is drawn pass after pass, taken anew after a pass without it (another layer,
/// document or panel state shown).
fn track_session(ctx: &egui::Context, doc: u64, id: LayerId, committed: &Value) {
    let pass = ctx.cumulative_pass_nr();
    let kept: Option<Session> = ctx.data(|d| d.get_temp(session_key(id)));
    let (start, edited) = match kept {
        Some((d, last, v, e)) if d == doc && last.saturating_add(1) >= pass => (v, e),
        _ => (committed.clone(), false),
    };
    ctx.data_mut(|d| d.insert_temp(session_key(id), (doc, pass, start, edited)));
}

fn set_edited(ctx: &egui::Context, id: LayerId, edited: bool) {
    let kept: Option<Session> = ctx.data(|d| d.get_temp(session_key(id)));
    if let Some((doc, pass, start, _)) = kept {
        ctx.data_mut(|d| d.insert_temp(session_key(id), (doc, pass, start, edited)));
    }
}

/// The settings layer `id` of document `doc` had when the Properties panel started showing it,
/// if the panel has edited them since (or since the last Reset).
pub fn session_start(ctx: &egui::Context, doc: u64, id: LayerId) -> Option<Value> {
    let kept: Option<Session> = ctx.data(|d| d.get_temp(session_key(id)));
    kept.filter(|k| k.0 == doc && k.3).map(|k| k.2)
}

/// The Properties panel's Reset for an adjustment layer whose kind follows Photoshop's session
/// ([`photoshop_session`]): the `layer.setAdjustment` params, or None for other kinds. Edited in
/// the panel since it started showing the layer (or since the last Reset): back to the settings it
/// found (Tone choice kept); otherwise the defaults (Color Balance: [`reset_color_balance`]).
/// Either way part of the layer's edit step.
pub fn properties_reset(ctx: &egui::Context, doc: u64, id: LayerId, adj: &Adjustment) -> Option<Value> {
    let kind = photocraft_engine::commands::adjustment_kind(adj);
    if !photoshop_session(kind) {
        return None;
    }
    let mut v = match session_start(ctx, doc, id) {
        Some(start) => start,
        None => {
            let mut v = adjust_params::to_params(adj);
            reset_color_balance(ctx, layer_mem(id), &mut v);
            v
        }
    };
    set_edited(ctx, id, false);
    v["layer"] = json!(id.0);
    v["coalesce"] = json!(properties_coalesce(id));
    Some(v)
}

fn read_channel_param(v: &Value, ch: AnimChannelId) -> Option<f32> {
    let val = match ch {
        AnimChannelId::AdjExposure => v.get("exposure")?,
        AnimChannelId::AdjExposureOffset => v.get("offset")?,
        AnimChannelId::AdjExposureGamma => v.get("gamma")?,
        AnimChannelId::AdjHue => v.get("hue")?,
        AnimChannelId::AdjSaturation | AnimChannelId::AdjVibranceSat => v.get("saturation")?,
        AnimChannelId::AdjLightness => v.get("lightness")?,
        AnimChannelId::AdjBrightness => v.get("brightness")?,
        AnimChannelId::AdjContrast => v.get("contrast")?,
        AnimChannelId::AdjCbShadowsR => v.get("shadows")?.as_array()?.first()?,
        AnimChannelId::AdjCbShadowsG => v.get("shadows")?.as_array()?.get(1)?,
        AnimChannelId::AdjCbShadowsB => v.get("shadows")?.as_array()?.get(2)?,
        AnimChannelId::AdjCbMidtonesR => v.get("midtones")?.as_array()?.first()?,
        AnimChannelId::AdjCbMidtonesG => v.get("midtones")?.as_array()?.get(1)?,
        AnimChannelId::AdjCbMidtonesB => v.get("midtones")?.as_array()?.get(2)?,
        AnimChannelId::AdjCbHighlightsR => v.get("highlights")?.as_array()?.first()?,
        AnimChannelId::AdjCbHighlightsG => v.get("highlights")?.as_array()?.get(1)?,
        AnimChannelId::AdjCbHighlightsB => v.get("highlights")?.as_array()?.get(2)?,
        AnimChannelId::AdjVibrance => v.get("vibrance")?,
        AnimChannelId::AdjPhotoFilterDensity => v.get("density")?,
        AnimChannelId::AdjThresholdLevel => v.get("level")?,
        AnimChannelId::AdjPosterizeLevels => v.get("levels")?,
        _ => return None,
    };
    val.as_f64().filter(|x| x.is_finite()).map(|x| x as f32)
}

fn copy_channel_param(dst: &mut Value, src: &Value, ch: AnimChannelId) {
    let copy_top = |dst: &mut Value, src: &Value, key: &str| {
        if let Some(val) = src.get(key) {
            dst[key] = val.clone();
        }
    };
    let copy_triple = |dst: &mut Value, src: &Value, key: &str, idx: usize| {
        if let Some(sv) = src.get(key).and_then(Value::as_array).and_then(|a| a.get(idx)).cloned()
            && let Some(da) = dst.get_mut(key).and_then(Value::as_array_mut)
            && let Some(slot) = da.get_mut(idx)
        {
            *slot = sv;
        }
    };
    match ch {
        AnimChannelId::AdjExposure => copy_top(dst, src, "exposure"),
        AnimChannelId::AdjExposureOffset => copy_top(dst, src, "offset"),
        AnimChannelId::AdjExposureGamma => copy_top(dst, src, "gamma"),
        AnimChannelId::AdjHue => copy_top(dst, src, "hue"),
        AnimChannelId::AdjSaturation | AnimChannelId::AdjVibranceSat => copy_top(dst, src, "saturation"),
        AnimChannelId::AdjLightness => copy_top(dst, src, "lightness"),
        AnimChannelId::AdjBrightness => copy_top(dst, src, "brightness"),
        AnimChannelId::AdjContrast => copy_top(dst, src, "contrast"),
        AnimChannelId::AdjCbShadowsR => copy_triple(dst, src, "shadows", 0),
        AnimChannelId::AdjCbShadowsG => copy_triple(dst, src, "shadows", 1),
        AnimChannelId::AdjCbShadowsB => copy_triple(dst, src, "shadows", 2),
        AnimChannelId::AdjCbMidtonesR => copy_triple(dst, src, "midtones", 0),
        AnimChannelId::AdjCbMidtonesG => copy_triple(dst, src, "midtones", 1),
        AnimChannelId::AdjCbMidtonesB => copy_triple(dst, src, "midtones", 2),
        AnimChannelId::AdjCbHighlightsR => copy_triple(dst, src, "highlights", 0),
        AnimChannelId::AdjCbHighlightsG => copy_triple(dst, src, "highlights", 1),
        AnimChannelId::AdjCbHighlightsB => copy_triple(dst, src, "highlights", 2),
        AnimChannelId::AdjVibrance => copy_top(dst, src, "vibrance"),
        AnimChannelId::AdjPhotoFilterDensity => copy_top(dst, src, "density"),
        AnimChannelId::AdjThresholdLevel => copy_top(dst, src, "level"),
        AnimChannelId::AdjPosterizeLevels => copy_top(dst, src, "levels"),
        _ => {}
    }
}

fn run_adjust_key_action(app: &mut PhotocraftApp, id: LayerId, action: AdjustKeyAction) {
    app.live_adjust = None;
    let res = match action {
        AdjustKeyAction::SeekFrame(frame) => app.run("timeline.setFrame", json!({ "frame": frame })),
        AdjustKeyAction::SetKey { channel, frame, value_bits } => {
            let value = f32::from_bits(value_bits);
            app.run("animation.motion.setKey", json!({ "layer": id.0, "frame": frame, "channel": channel.id(), "value": value }))
        }
        AdjustKeyAction::DeleteKey { channel, frame } => {
            app.run("animation.motion.deleteKey", json!({ "layer": id.0, "frame": frame, "channel": channel.id() }))
        }
    };
    if let Err(err) = res {
        app.ui.status = err;
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_layer_editor(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    id: LayerId,
    adj: &Adjustment,
    motion: Option<&LayerMotion>,
    cur_frame: usize,
    session: bool,
    base_committed: &Value,
    committed: &Value,
    values: Value,
) {
    let rev = app.session.active().map(|s| s.revision);
    let mut keyed_updates = Map::new();
    let mut unkeyed_values = values.clone();
    if let Some(m) = motion.filter(|m| m.enabled) {
        for &ch in AnimChannelId::adjustment_channels_for(adj) {
            if m.track(ch).is_some_and(|t| !t.is_empty()) {
                if let (Some(old_v), Some(new_v)) = (read_channel_param(committed, ch), read_channel_param(&values, ch))
                    && (new_v - old_v).abs() > 1e-6
                {
                    keyed_updates.insert(ch.id().to_string(), json!(new_v));
                }
                copy_channel_param(&mut unkeyed_values, base_committed, ch);
            }
        }
    }
    if !keyed_updates.is_empty() {
        // Smart Auto-Key commits via `animation.motion.setKey` without `properties_coalesce` so
        // each frame has its own independent Undo step.
        if let Err(err) = app.run(
            "animation.motion.setKey",
            json!({ "layer": id.0, "frame": cur_frame as u32, "channels": Value::Object(keyed_updates) }),
        ) {
            app.ui.status = err;
        }
    }
    if unkeyed_values != *base_committed {
        let mut p = unkeyed_values;
        p["layer"] = json!(id.0);
        if session {
            p["coalesce"] = json!(properties_coalesce(id));
            set_edited(ctx, id, true);
        }
        if let Err(err) = app.run("layer.setAdjustment", p) {
            app.ui.status = err;
        }
    }
    tone::keep_after_commit(app, id, rev);
}

/// The Properties-panel editor of an adjustment layer: previews live (`app.live_adjust`) while a
/// control moves and commits one `layer.setAdjustment` (or `animation.motion.setKey` for keyed
/// channels) per gesture.
pub fn layer_editor(app: &mut PhotocraftApp, ui: &mut egui::Ui, id: LayerId, adj: &Adjustment) {
    let t = Tokens::get(ui.ctx());
    let kind = photocraft_engine::commands::adjustment_kind(adj);
    match adj {
        Adjustment::ColorLookup { .. } => return crate::adjust_ui::color_lookup_editor(app, ui, id, adj),
        Adjustment::Invert => {
            ui.label(RichText::new(tl!("Invert has no settings.")).color(t.text_faint));
            return;
        }
        Adjustment::Unsupported { psd_key, .. } => {
            let template = "This adjustment ({key}) is kept as imported and can't be edited yet.";
            ui.label(RichText::new(crate::i18n::fmt(tl!(template), &[("key", psd_key)])).color(t.text_faint));
            return;
        }
        _ => {}
    }
    let (has_timeline, cur_frame, motion) = app.session.active().map_or((false, 0, None), |st| {
        let tl = st.doc.timeline.as_ref();
        let m = st.doc.layer(id).and_then(|l| l.anim_motion.as_deref()).cloned();
        (tl.is_some(), tl.map_or(0, |t| t.current), m)
    });
    let base_committed = adjust_params::to_params(adj);
    let effective_adj: Cow<'_, Adjustment> = match motion.as_ref().filter(|m| m.enabled && m.has_adjustment_keys()) {
        Some(m) => m.eval_adjustment_at(adj, cur_frame),
        None => Cow::Borrowed(adj),
    };
    let committed = adjust_params::to_params(&effective_adj);
    let session = photoshop_session(kind);
    if session && let Some(doc) = app.session.active().map(|s| s.doc.id.0) {
        track_session(ui.ctx(), doc, id, &committed);
    }
    let mut values = match &app.live_adjust {
        Some((l, v)) if *l == id => v.clone(),
        _ => committed.clone(),
    };
    let gray = app.session.active().is_some_and(|s| is_gray(s.doc.mode));
    let hist = needs_histogram(kind).then(|| tone::histograms(app, HistSource::BelowLayer(id), space_of(&values)));
    let cx = EditorCx {
        mem: layer_mem(id),
        hist,
        gray,
        swatches: swatches(app),
        gradients: gradient_presets(app, kind),
        dialog: false,
        dynamic_color_sliders: app.session.prefs().interface.dynamic_color_sliders,
        isolated_curve: None,
    };
    if matches!(kind, "levels" | "curves") {
        crate::layer_picker::controls(app, ui, id);
    }
    let anim_keys = has_timeline.then_some(AdjustKeyCx { frame: cur_frame as u32, motion: motion.as_ref() });
    let mut e = editor_with_keys(ui, kind, &mut values, &cx, anim_keys.as_ref());
    if e.import_gradients {
        crate::preset_files_ui::import_gradients_dialog(app);
    }
    if e.auto {
        apply_auto(app, &mut values, Some(id), None, &mut e);
    }
    if let Some(action) = e.key_action {
        run_adjust_key_action(app, id, action);
        return;
    }
    if e.changed {
        app.live_adjust = Some((id, values.clone()));
    }
    if e.commit {
        if values != committed {
            commit_layer_editor(app, ui.ctx(), id, adj, motion.as_ref(), cur_frame, session, &base_committed, &committed, values);
        }
        app.live_adjust = None;
    }
}
