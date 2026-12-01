//! Compact Stage 3B Timeline toolbar tools (`I.1` + `I.6`):
//! - `AI Motion Blueprint` floating builder (`animation.blueprint.build`, 100% offline JSON + rig interpolation)
//! - `Pose Bank, Lip-Sync & Impact Frame` dropdown (`Bank | Lip-Sync | Impact`)

use egui::{CornerRadius, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_engine::animation_blueprint_cmds::{BLUEPRINT_FORMAT_GUIDE, SAMPLE_WALK_BLUEPRINT};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::theme::Tokens;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Anim3bTab {
    #[default]
    Bank,
    LipSync,
    Impact,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BankItemUi {
    pub id: String,
    pub name: String,
    pub category: String,
    pub width: u32,
    pub height: u32,
}

fn default_cat() -> String {
    "mouth".into()
}

fn default_hold() -> u8 {
    2
}

fn default_shake() -> f32 {
    12.0
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Anim3bUiState {
    #[serde(default)]
    pub blueprint_open: bool,
    #[serde(default)]
    pub blueprint_json: String,
    #[serde(default, skip)]
    pub blueprint_copied_until: f64,
    #[serde(default)]
    pub bank_tab: Anim3bTab,
    #[serde(default)]
    pub save_name: String,
    #[serde(default = "default_cat")]
    pub save_category: String,
    #[serde(default)]
    pub rhubarb_json: String,
    #[serde(default = "default_hold")]
    pub impact_hold: u8,
    #[serde(default = "default_shake")]
    pub impact_shake: f32,
    #[serde(default)]
    pub impact_invert: bool,
    #[serde(default, skip)]
    pub cached_items: Vec<BankItemUi>,
    #[serde(default, skip)]
    pub items_loaded: bool,
}

impl Default for Anim3bUiState {
    fn default() -> Self {
        Self {
            blueprint_open: false,
            blueprint_json: String::new(),
            blueprint_copied_until: 0.0,
            bank_tab: Anim3bTab::Bank,
            save_name: String::new(),
            save_category: default_cat(),
            rhubarb_json: String::new(),
            impact_hold: default_hold(),
            impact_shake: default_shake(),
            impact_invert: false,
            cached_items: Vec::new(),
            items_loaded: false,
        }
    }
}

#[derive(Default)]
pub(crate) struct Anim3bCollect {
    pub stop: bool,
    pub actions: Vec<(&'static str, Value)>,
    pub toggle_blueprint: bool,
    pub set_tab: Option<Anim3bTab>,
    pub set_save_name: Option<String>,
    pub set_save_cat: Option<String>,
    pub set_rhubarb_json: Option<String>,
    pub set_impact_hold: Option<u8>,
    pub set_impact_shake: Option<f32>,
    pub set_impact_invert: Option<bool>,
    pub refresh_bank: bool,
}

pub(crate) fn blueprint_toolbar_button(ui: &mut egui::Ui, t: &Tokens, open: bool, out: &mut Anim3bCollect) {
    let tip = tl!("Motion Blueprint (Stickman / Timing Guide): Paste structured JSON to generate animated guide rigs, markers & camera keys");
    let (rect, resp) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::click());
    let (fill, stroke, tint) = if open {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    crate::icons::paint(ui, rect, "sparkles", 13.5, tint);
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Motion Blueprint")));
    if resp.clicked() {
        out.toggle_blueprint = true;
    }
}

fn bank_tab_ui(ui: &mut egui::Ui, t: &Tokens, st: &Anim3bUiState, out: &mut Anim3bCollect) {
    let mut name = st.save_name.clone();
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Name:")).color(t.text_dim));
        if ui.add(egui::TextEdit::singleline(&mut name).desired_width(110.0)).changed() {
            out.set_save_name = Some(name.clone());
        }
        let can_save = !name.trim().is_empty();
        if ui.add_enabled(can_save, egui::Button::new(tl!("Save"))).clicked() {
            out.actions.push(("animation.bank.saveSwatch", json!({ "name": name.trim(), "category": st.save_category })));
            out.refresh_bank = true;
        }
        if ui.small_button(tl!("Refresh")).clicked() {
            out.refresh_bank = true;
        }
    });
    ui.horizontal(|ui| {
        for cat in ["mouth", "hand", "prop"] {
            if ui.selectable_label(st.save_category == cat, cat).clicked() {
                out.set_save_cat = Some(cat.into());
            }
        }
    });
    ui.separator();
    if st.cached_items.is_empty() {
        ui.weak(tl!("No saved swatches yet. Click Refresh or Save current drawing."));
        return;
    }
    egui::ScrollArea::vertical().id_salt(egui::Id::unique("pc-bank-list-scroll")).max_height(140.0).show(ui, |ui| {
        for item in &st.cached_items {
            ui.horizontal(|ui| {
                if ui.button(format!("[{}] {}", item.category, item.name)).clicked() {
                    out.stop = true;
                    out.actions.push(("animation.bank.applySwatch", json!({ "id": item.id })));
                }
                if crate::icons::button(ui, "trash", 16.0, false, tl!("Delete swatch")).clicked() {
                    out.actions.push(("animation.bank.delete", json!({ "id": item.id })));
                    out.refresh_bank = true;
                }
            });
        }
    });
}

fn lipsync_tab_ui(ui: &mut egui::Ui, st: &Anim3bUiState, has_audio: bool, out: &mut Anim3bCollect) {
    let auto_btn = ui.add_enabled(has_audio, egui::Button::new(tl!("Offline Auto Lip-Sync (from Audio)")));
    if !has_audio {
        auto_btn.clone().on_disabled_hover_text(tl!("Import a WAV audio track first"));
    }
    if auto_btn.clicked() {
        out.stop = true;
        out.actions.push(("animation.bank.autoLipSync", json!({})));
        ui.close();
    }
    ui.separator();
    ui.weak(tl!("Paste Rhubarb Lip Sync JSON (mouthCues):"));
    let mut r_json = st.rhubarb_json.clone();
    egui::ScrollArea::vertical().id_salt(egui::Id::unique("pc-rhubarb-scroll")).max_height(78.0).show(ui, |ui| {
        if ui.add(egui::TextEdit::multiline(&mut r_json).desired_rows(3).desired_width(240.0)).changed() {
            out.set_rhubarb_json = Some(r_json.clone());
        }
    });
    if ui.add_enabled(!r_json.trim().is_empty(), egui::Button::new(tl!("Apply Rhubarb JSON"))).clicked() {
        out.stop = true;
        out.actions.push(("animation.bank.importRhubarb", json!({ "json": r_json })));
        ui.close();
    }
}

fn impact_tab_ui(ui: &mut egui::Ui, st: &Anim3bUiState, out: &mut Anim3bCollect) {
    let mut hold = st.impact_hold;
    if ui.add(egui::Slider::new(&mut hold, 1..=4).text(tl!("Hold frames"))).changed() {
        out.set_impact_hold = Some(hold);
    }
    let mut shake = st.impact_shake;
    if ui.add(egui::Slider::new(&mut shake, 0.0..=40.0).text(tl!("Camera shake (px)"))).changed() {
        out.set_impact_shake = Some(shake);
    }
    ui.horizontal(|ui| {
        if ui.selectable_label(!st.impact_invert, tl!("Flash Burst")).clicked() {
            out.set_impact_invert = Some(false);
        }
        if ui.selectable_label(st.impact_invert, tl!("High-Contrast Invert")).clicked() {
            out.set_impact_invert = Some(true);
        }
    });
    ui.add_space(4.0);
    if ui.button(tl!("Insert Impact Frame")).clicked() {
        out.stop = true;
        out.actions.push((
            "animation.preset.impactFrame",
            json!({
                "holdFrames": st.impact_hold,
                "style": if st.impact_invert { "invert" } else { "flash" },
                "shakePx": st.impact_shake,
                "shakeFrames": if st.impact_shake > 0.0 { 4 } else { 0 }
            }),
        ));
        ui.close();
    }
}

pub(crate) fn bank_and_impact_toolbar_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    has_audio: bool,
    state: &Anim3bUiState,
    out: &mut Anim3bCollect,
) {
    let tip = tl!("Pose Bank, Rhubarb & Auto Lip-Sync, and Impact Frame Preset");
    let (rect, resp) = ui.allocate_exact_size(vec2(34.0, 22.0), Sense::click());
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
    let (fill, stroke, tint) = if open {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    let icon_rect = Rect::from_min_max(rect.min + vec2(3.0, 0.0), pos2(rect.left() + 19.0, rect.bottom()));
    let arrow_rect = Rect::from_min_max(pos2(rect.right() - 13.0, rect.top()), rect.max - vec2(2.0, 0.0));
    crate::icons::paint(ui, icon_rect, "swatch-book", 13.0, tint);
    crate::icons::paint(ui, arrow_rect, "chevron-down", 10.0, tint);
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Pose Bank and Lip-Sync")));

    if resp.clicked() && !state.items_loaded {
        out.refresh_bank = true;
    }

    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(268.0);
        ui.horizontal(|ui| {
            for (tab, label) in [(Anim3bTab::Bank, "Bank"), (Anim3bTab::LipSync, "Lip-Sync"), (Anim3bTab::Impact, "Impact")] {
                if ui.selectable_label(state.bank_tab == tab, label).clicked() {
                    out.set_tab = Some(tab);
                }
            }
        });
        ui.separator();
        match state.bank_tab {
            Anim3bTab::Bank => bank_tab_ui(ui, t, state, out),
            Anim3bTab::LipSync => lipsync_tab_ui(ui, state, has_audio, out),
            Anim3bTab::Impact => impact_tab_ui(ui, state, out),
        }
    });
}

pub(crate) fn apply_anim_3b_collect(app: &mut PhotocraftApp, c: Anim3bCollect) {
    let st = &mut app.ui.timeline.anim_3b;
    if c.toggle_blueprint {
        st.blueprint_open = !st.blueprint_open;
    }
    if let Some(tab) = c.set_tab {
        st.bank_tab = tab;
    }
    if let Some(n) = c.set_save_name {
        st.save_name = n;
    }
    if let Some(cat) = c.set_save_cat {
        st.save_category = cat;
    }
    if let Some(rj) = c.set_rhubarb_json {
        st.rhubarb_json = rj;
    }
    if let Some(h) = c.set_impact_hold {
        st.impact_hold = h.clamp(1, 4);
    }
    if let Some(sh) = c.set_impact_shake {
        st.impact_shake = sh.clamp(0.0, 40.0);
    }
    if let Some(inv) = c.set_impact_invert {
        st.impact_invert = inv;
    }
    for (cmd, params) in c.actions {
        if let Err(e) = app.run(cmd, params) {
            app.ui.status = e.to_string();
        }
    }
    if c.refresh_bank
        && let Ok(val) = app.run("animation.bank.list", json!({}))
        && let Some(arr) = val.get("items").and_then(Value::as_array)
    {
        app.ui.timeline.anim_3b.cached_items = arr
            .iter()
            .filter_map(|v| {
                Some(BankItemUi {
                    id: v.get("id")?.as_str()?.to_string(),
                    name: v.get("name")?.as_str()?.to_string(),
                    category: v.get("category")?.as_str()?.to_string(),
                    width: v.get("width")?.as_u64()? as u32,
                    height: v.get("height")?.as_u64()? as u32,
                })
            })
            .collect();
        app.ui.timeline.anim_3b.items_loaded = true;
    }
}

/// Floating window for pasting AI JSON and generating the procedural mannequin rig + arcs + camera keys.
pub(crate) fn blueprint_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.ui.timeline.anim_3b.blueprint_open {
        return;
    }
    let t = Tokens::get(ctx);
    let mut open = app.ui.timeline.anim_3b.blueprint_open;
    let mut json_buf = app.ui.timeline.anim_3b.blueprint_json.clone();
    let mut build_now = false;
    let mut close_clicked = false;
    let now = ctx.input(|i| i.time);
    let copied_badge = app.ui.timeline.anim_3b.blueprint_copied_until > now;

    egui::Window::new(tl!("Motion Blueprint (Stickman / Timing Guide)"))
        .id(egui::Id::unique("pc-ai-blueprint-window"))
        .open(&mut open)
        .default_width(360.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let copy_label = if copied_badge { tl!("Copied Guide!") } else { tl!("Copy Format Guide") };
                if crate::widgets::secondary_button(ui, copy_label, 0.0).clicked() {
                    ctx.copy_text(BLUEPRINT_FORMAT_GUIDE.to_string());
                    app.ui.timeline.anim_3b.blueprint_copied_until = now + 2.0;
                }
                if crate::widgets::secondary_button(ui, tl!("Load Sample"), 0.0).clicked() {
                    json_buf = SAMPLE_WALK_BLUEPRINT.to_string();
                }
                if crate::widgets::secondary_button(ui, tl!("Clear"), 0.0).clicked() {
                    json_buf.clear();
                }
            });
            ui.add_space(4.0);
            ui.label(RichText::new(tl!("Paste JSON (rigKeyPoses, frames, motionArcs, markers, cameraKeys):")).color(t.text_dim));
            egui::ScrollArea::vertical().id_salt(egui::Id::unique("pc-blueprint-json-scroll")).max_height(210.0).show(ui, |ui| {
                ui.add(egui::TextEdit::multiline(&mut json_buf).code_editor().desired_rows(11).desired_width(f32::INFINITY));
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui
                    .add_enabled_ui(!json_buf.trim().is_empty(), |ui| crate::widgets::primary_button(ui, tl!("Build Blueprint"), 130.0))
                    .inner
                    .clicked()
                    && !json_buf.trim().is_empty()
                {
                    build_now = true;
                }
                if crate::widgets::secondary_button(ui, tl!("Close"), 70.0).clicked() {
                    close_clicked = true;
                }
            });
        });

    if close_clicked {
        open = false;
    }
    app.ui.timeline.anim_3b.blueprint_open = open;
    app.ui.timeline.anim_3b.blueprint_json = json_buf.clone();
    if build_now {
        match app.run("animation.blueprint.build", json!({ "json": json_buf })) {
            Ok(_) => app.ui.timeline.anim_3b.blueprint_open = false,
            Err(e) => app.ui.status = e.to_string(),
        }
    }
}
