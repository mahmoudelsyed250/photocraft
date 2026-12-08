//! Compact Stage 3B Timeline toolbar tools (`I.1` + `I.6`):
//! - `AI Motion Blueprint` floating builder (`animation.blueprint.build`, 100% offline JSON + rig interpolation)
//! - `Pose Bank, Lip-Sync & Impact Frame` dropdown (`Bank | Lip-Sync | Impact`)

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc;

use egui::{Color32, ColorImage, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, TextureWrapMode, pos2, vec2};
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ImpactPresetUi {
    #[default]
    SpeedlinesRadial,
    PartialSubjectInvert,
    Halftone,
    ScreenFlash,
}

impl ImpactPresetUi {
    const ALL: [Self; 4] = [Self::SpeedlinesRadial, Self::PartialSubjectInvert, Self::Halftone, Self::ScreenFlash];

    fn label(self) -> &'static str {
        match self {
            Self::SpeedlinesRadial => "Speedlines Radial",
            Self::PartialSubjectInvert => "Partial Subject Invert",
            Self::Halftone => "Halftone",
            Self::ScreenFlash => "Screen Flash",
        }
    }

    fn cmd_str(self) -> &'static str {
        match self {
            Self::SpeedlinesRadial => "speedlines",
            Self::PartialSubjectInvert => "partial_invert",
            Self::Halftone => "halftone",
            Self::ScreenFlash => "screen_flash",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct BankItemUi {
    pub id: String,
    pub name: String,
    pub category: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct PoseBankDrag {
    pub id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
}

const MAX_THUMB_CACHE_ENTRIES: usize = 256;

#[cfg(not(target_arch = "wasm32"))]
struct DecodedThumb {
    id: String,
    gen_id: u64,
    image: Option<ColorImage>,
}

struct PoseBankThumbLoader {
    cache: HashMap<String, Option<TextureHandle>>,
    order: VecDeque<String>,
    in_flight: HashSet<String>,
    generation: u64,
    #[cfg(not(target_arch = "wasm32"))]
    req_tx: mpsc::Sender<(String, u64)>,
    #[cfg(not(target_arch = "wasm32"))]
    res_rx: mpsc::Receiver<DecodedThumb>,
}

impl PoseBankThumbLoader {
    fn new(ctx: &egui::Context) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (req_tx, req_rx) = mpsc::channel::<(String, u64)>();
            let (res_tx, res_rx) = mpsc::channel::<DecodedThumb>();
            let repaint_ctx = ctx.clone();
            let _ = std::thread::Builder::new().name("pc-pose-bank-thumbs".into()).spawn(move || {
                while let Ok((id, gen_id)) = req_rx.recv() {
                    let image = photocraft_engine::animation_bank_cmds::load_swatch_thumbnail_rgba8(&id, 128)
                        .ok()
                        .filter(|(w, h, rgba)| *w > 0 && *h > 0 && rgba.len() == (*w as usize).saturating_mul(*h as usize).saturating_mul(4))
                        .map(|(w, h, rgba)| ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba));
                    if res_tx.send(DecodedThumb { id, gen_id, image }).is_err() {
                        break;
                    }
                    repaint_ctx.request_repaint();
                }
            });
            Self {
                cache: HashMap::new(),
                order: VecDeque::new(),
                in_flight: HashSet::new(),
                generation: 0,
                req_tx,
                res_rx,
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = ctx;
            Self {
                cache: HashMap::new(),
                order: VecDeque::new(),
                in_flight: HashSet::new(),
                generation: 0,
            }
        }
    }

    fn insert_cache(&mut self, id: String, tex: Option<TextureHandle>) {
        self.order.retain(|existing| existing != &id);
        self.order.push_back(id.clone());
        self.cache.insert(id, tex);
        while self.cache.len() > MAX_THUMB_CACHE_ENTRIES {
            let Some(oldest) = self.order.pop_front() else { break };
            self.cache.remove(&oldest);
        }
    }
}

fn thumb_loader(ctx: &egui::Context) -> Arc<Mutex<PoseBankThumbLoader>> {
    let id = egui::Id::unique("pc-pose-bank-thumb-loader");
    if let Some(existing) = ctx.data(|d| d.get_temp::<Arc<Mutex<PoseBankThumbLoader>>>(id)) {
        return existing;
    }
    let created = Arc::new(Mutex::new(PoseBankThumbLoader::new(ctx)));
    ctx.data_mut(|d| d.insert_temp(id, Arc::clone(&created)));
    created
}

fn clear_thumb_cache(ctx: &egui::Context) {
    let loader = thumb_loader(ctx);
    let mut guard = loader.lock().unwrap_or_else(PoisonError::into_inner);
    guard.generation = guard.generation.wrapping_add(1);
    guard.cache.clear();
    guard.order.clear();
    guard.in_flight.clear();
}

fn invalidate_thumb(ctx: &egui::Context, id: &str) {
    let loader = thumb_loader(ctx);
    let mut guard = loader.lock().unwrap_or_else(PoisonError::into_inner);
    guard.cache.remove(id);
    guard.order.retain(|existing| existing != id);
    guard.in_flight.remove(id);
}

fn lookup_cached_thumb(ctx: &egui::Context, id: &str) -> Option<TextureHandle> {
    let loader = thumb_loader(ctx);
    let guard = loader.lock().unwrap_or_else(PoisonError::into_inner);
    guard.cache.get(id).cloned().flatten()
}

fn drain_ready_thumbs(ctx: &egui::Context) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let loader = thumb_loader(ctx);
        let (cur_gen, ready): (u64, Vec<DecodedThumb>) = {
            let guard = loader.lock().unwrap_or_else(PoisonError::into_inner);
            let mut items = Vec::new();
            while let Ok(item) = guard.res_rx.try_recv() {
                if item.gen_id == guard.generation {
                    items.push(item);
                }
            }
            (guard.generation, items)
        };
        if ready.is_empty() {
            return;
        }
        let uploaded: Vec<(String, Option<TextureHandle>)> = ready
            .into_iter()
            .map(|item| {
                let tex = item
                    .image
                    .map(|img| ctx.load_texture(format!("pc-bank-thumb-{}", item.id), img, TextureOptions::LINEAR));
                (item.id, tex)
            })
            .collect();
        let mut guard = loader.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.generation != cur_gen {
            return;
        }
        for (id, tex) in uploaded {
            guard.in_flight.remove(&id);
            guard.insert_cache(id, tex);
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = ctx;
}

fn request_or_get_thumb(ctx: &egui::Context, id: &str) -> Option<TextureHandle> {
    let loader = thumb_loader(ctx);
    let mut guard = loader.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(entry) = guard.cache.get(id) {
        return entry.clone();
    }
    #[cfg(not(target_arch = "wasm32"))]
    if guard.in_flight.insert(id.to_string()) {
        let gen_id = guard.generation;
        let _ = guard.req_tx.send((id.to_string(), gen_id));
    }
    #[cfg(target_arch = "wasm32")]
    guard.insert_cache(id.to_string(), None);
    None
}

fn default_cat() -> String {
    "mouth".into()
}

fn default_hold() -> u8 {
    1
}

fn default_shake() -> f32 {
    14.0
}

fn default_thumb_size() -> f32 {
    64.0
}

fn default_intensity() -> f32 {
    0.85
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
    pub save_tags: String,
    #[serde(default)]
    pub search_query: String,
    #[serde(default)]
    pub active_tag_filter: Option<String>,
    #[serde(default = "default_thumb_size")]
    pub thumb_size: f32,
    #[serde(default)]
    pub rhubarb_json: String,
    #[serde(default = "default_hold")]
    pub impact_hold: u8,
    #[serde(default = "default_shake")]
    pub impact_shake: f32,
    #[serde(default)]
    pub impact_preset: ImpactPresetUi,
    #[serde(default = "default_intensity")]
    pub impact_intensity: f32,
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
            save_tags: String::new(),
            search_query: String::new(),
            active_tag_filter: None,
            thumb_size: default_thumb_size(),
            rhubarb_json: String::new(),
            impact_hold: default_hold(),
            impact_shake: default_shake(),
            impact_preset: ImpactPresetUi::default(),
            impact_intensity: default_intensity(),
            cached_items: Vec::new(),
            items_loaded: false,
        }
    }
}

#[derive(Default)]
pub(crate) struct Anim3bCollect {
    pub stop: bool,
    pub actions: Vec<(&'static str, Value)>,
    pub set_tab: Option<Anim3bTab>,
    pub set_save_name: Option<String>,
    pub set_save_cat: Option<String>,
    pub set_save_tags: Option<String>,
    pub set_search_query: Option<String>,
    pub set_tag_filter: Option<Option<String>>,
    pub set_thumb_size: Option<f32>,
    pub set_rhubarb_json: Option<String>,
    pub set_impact_hold: Option<u8>,
    pub set_impact_shake: Option<f32>,
    pub set_impact_preset: Option<ImpactPresetUi>,
    pub set_impact_intensity: Option<f32>,
    pub refresh_bank: bool,
    pub clear_thumb_cache: bool,
    pub invalidate_thumbs: Vec<String>,
}

fn checker_texture(ctx: &egui::Context, c0: Color32, c1: Color32) -> TextureHandle {
    let id = egui::Id::unique("pc-pose-bank-checker-tex");
    if let Some((k0, k1, tex)) = ctx.data(|d| d.get_temp::<(Color32, Color32, TextureHandle)>(id))
        && k0 == c0
        && k1 == c1
    {
        return tex;
    }
    let mut pixels = vec![c0; 16 * 16];
    for y in 0..16usize {
        for x in 0..16usize {
            if !((x / 8) + (y / 8)).is_multiple_of(2)
                && let Some(px) = pixels.get_mut(y * 16 + x)
            {
                *px = c1;
            }
        }
    }
    let img = ColorImage::new([16, 16], pixels);
    let opts = TextureOptions {
        wrap_mode: TextureWrapMode::Repeat,
        ..TextureOptions::NEAREST
    };
    let tex = ctx.load_texture("pc-pose-bank-checker", img, opts);
    ctx.data_mut(|d| d.insert_temp(id, (c0, c1, tex.clone())));
    tex
}

fn paint_checkerboard(ui: &egui::Ui, rect: Rect, t: &Tokens) {
    let tex = checker_texture(ui.ctx(), t.field, t.hover);
    let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(rect.width() / 16.0, rect.height() / 16.0));
    ui.painter().image(tex.id(), rect, uv, Color32::WHITE);
}

fn aspect_fit_rect(bounds: Rect, tex_size: egui::Vec2) -> Rect {
    let w = tex_size.x.max(1.0);
    let h = tex_size.y.max(1.0);
    let scale = (bounds.width() / w).min(bounds.height() / h);
    Rect::from_center_size(bounds.center(), vec2(w * scale, h * scale))
}

fn bank_thumb_tile(ui: &mut egui::Ui, t: &Tokens, item: &BankItemUi, tile_w: f32, thumb: Option<TextureHandle>, out: &mut Anim3bCollect) {
    let total_size = vec2(tile_w, tile_w + 18.0);
    let (tile_rect, resp) = ui.allocate_exact_size(total_size, Sense::click_and_drag());
    let hovered = resp.hovered();
    let fill = if hovered { t.hover } else { t.card };
    let border = if hovered { Stroke::new(1.0, t.accent) } else { Stroke::new(1.0, t.field_border) };
    ui.painter().rect_filled(tile_rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(tile_rect, CornerRadius::from(t.radius_sm), border, StrokeKind::Inside);

    let thumb_rect = Rect::from_min_size(tile_rect.min + vec2(3.0, 3.0), vec2(tile_w - 6.0, tile_w - 6.0));
    paint_checkerboard(ui, thumb_rect, t);
    if let Some(tex) = &thumb {
        let draw_rect = aspect_fit_rect(thumb_rect.shrink(2.0), tex.size_vec2());
        ui.painter().image(tex.id(), draw_rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
    } else {
        ui.painter().text(thumb_rect.center(), egui::Align2::CENTER_CENTER, "...", egui::FontId::proportional(11.0), t.text_dim);
    }

    let label_rect = Rect::from_min_max(pos2(tile_rect.left() + 3.0, tile_rect.top() + tile_w - 1.0), tile_rect.max - vec2(3.0, 2.0));
    let clipped = ui.painter().with_clip_rect(label_rect);
    clipped.text(label_rect.center(), egui::Align2::CENTER_CENTER, &item.name, egui::FontId::proportional(10.5), t.text);

    let del_rect = Rect::from_min_size(pos2(tile_rect.right() - 16.0, tile_rect.top() + 2.0), vec2(14.0, 14.0));
    let del_resp = ui.interact(del_rect, ui.make_persistent_id(("pc-bank-del", &item.id)), Sense::click());
    if hovered || del_resp.hovered() {
        let del_bg = if del_resp.hovered() { t.accent_soft } else { t.card };
        ui.painter().rect_filled(del_rect, CornerRadius::from(3.0), del_bg);
        crate::icons::paint(ui, del_rect, "trash", 10.5, t.icon);
    }
    let del_label = format!("Delete swatch {}", item.name);
    del_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, del_label.clone()));

    let mut tip = format!("{} [{}] ({}x{})", item.name, item.category, item.width, item.height);
    if !item.tags.is_empty() {
        tip.push_str(&format!("\nTags: {}", item.tags.join(", ")));
    }
    tip.push_str("\nClick to insert on active frame, or drag onto canvas / timeline");
    let resp = resp.on_hover_text(tip);
    let insert_label = format!("Insert swatch {}", item.name);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, insert_label.clone()));

    if resp.drag_started() {
        resp.dnd_set_drag_payload(PoseBankDrag {
            id: item.id.clone(),
            name: item.name.clone(),
            width: item.width,
            height: item.height,
        });
    }
    if del_resp.clicked() {
        out.actions.push(("animation.bank.delete", json!({ "id": item.id })));
        out.refresh_bank = true;
        out.invalidate_thumbs.push(item.id.clone());
    } else if resp.clicked() && !del_resp.hovered() {
        out.stop = true;
        out.actions.push(("animation.bank.applySwatch", json!({ "id": item.id })));
    }
}

fn parse_tags_input(raw: &str) -> Vec<String> {
    raw.split([',', '،', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn matches_bank_filter(item: &BankItemUi, query: &str, tag_filter: Option<&str>) -> bool {
    if let Some(tf) = tag_filter.map(str::trim).filter(|s| !s.is_empty()) {
        let tf_low = tf.to_lowercase();
        let cat_ok = item.category.to_lowercase() == tf_low;
        let tag_ok = item.tags.iter().any(|t| t.to_lowercase() == tf_low);
        if !cat_ok && !tag_ok {
            return false;
        }
    }
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return true;
    }
    let name_low = item.name.to_lowercase();
    let cat_low = item.category.to_lowercase();
    let tags_low: Vec<String> = item.tags.iter().map(|t| t.to_lowercase()).collect();
    q.split_whitespace().all(|tok| name_low.contains(tok) || cat_low.contains(tok) || tags_low.iter().any(|t| t.contains(tok)))
}

fn bank_save_section(ui: &mut egui::Ui, t: &Tokens, st: &Anim3bUiState, out: &mut Anim3bCollect) {
    let mut name = st.save_name.clone();
    let mut cat = st.save_category.clone();
    let mut tags = st.save_tags.clone();

    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Name")).color(t.text_dim));
        if ui.add(egui::TextEdit::singleline(&mut name).desired_width(110.0).hint_text(tl!("Swatch name"))).changed() {
            out.set_save_name = Some(name.clone());
        }
        let can_save = !name.trim().is_empty();
        if ui.add_enabled(can_save, egui::Button::new(tl!("Save Current"))).clicked() {
            out.stop = true;
            out.actions.push((
                "animation.bank.saveSwatch",
                json!({
                    "name": name.trim(),
                    "category": if cat.trim().is_empty() { "mouth" } else { cat.trim() },
                    "tags": parse_tags_input(&tags),
                }),
            ));
            out.refresh_bank = true;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(tl!("Cat")).color(t.text_dim));
        craft_ui::ComboBox::from_id_salt(ui.scope_id().with("bank-save-cat"))
            .selected_text(cat.as_str())
            .width(74.0)
            .show_ui(ui, |ui| {
                for preset in ["mouth", "eye", "hand", "pose", "prop", "fx"] {
                    if ui.selectable_label(cat == preset, preset).clicked() {
                        cat = preset.to_string();
                        out.set_save_cat = Some(cat.clone());
                    }
                }
            });
        ui.label(RichText::new(tl!("Tags")).color(t.text_dim));
        if ui.add(egui::TextEdit::singleline(&mut tags).desired_width(110.0).hint_text(tl!("tag1, tag2"))).changed() {
            out.set_save_tags = Some(tags);
        }
    });
}

fn bank_filter_bar(ui: &mut egui::Ui, t: &Tokens, st: &Anim3bUiState, out: &mut Anim3bCollect) {
    let mut q = st.search_query.clone();
    let mut sz = st.thumb_size;
    ui.horizontal_wrapped(|ui| {
        if ui.add(egui::TextEdit::singleline(&mut q).desired_width(120.0).hint_text(tl!("Search swatches..."))).changed() {
            out.set_search_query = Some(q);
        }
        ui.add(egui::Slider::new(&mut sz, 44.0..=112.0).show_value(false));
        if (sz - st.thumb_size).abs() > 0.5 {
            out.set_thumb_size = Some(sz);
        }
        if ui.button(tl!("Refresh")).clicked() {
            out.refresh_bank = true;
            out.clear_thumb_cache = true;
        }
    });

    let mut tags: BTreeSet<&str> = BTreeSet::new();
    for item in &st.cached_items {
        if !item.category.is_empty() {
            tags.insert(item.category.as_str());
        }
        for tg in &item.tags {
            if !tg.is_empty() {
                tags.insert(tg.as_str());
            }
        }
    }
    if !tags.is_empty() {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(tl!("Filter:")).color(t.text_dim));
            if ui.selectable_label(st.active_tag_filter.is_none(), tl!("All")).clicked() {
                out.set_tag_filter = Some(None);
            }
            for tg in tags {
                let selected = st.active_tag_filter.as_deref() == Some(tg);
                if ui.selectable_label(selected, tg).clicked() {
                    out.set_tag_filter = Some(if selected { None } else { Some(tg.to_string()) });
                }
            }
        });
    }
}

fn bank_grid_section(ui: &mut egui::Ui, t: &Tokens, st: &Anim3bUiState, out: &mut Anim3bCollect) {
    drain_ready_thumbs(ui.ctx());
    if st.cached_items.is_empty() {
        ui.weak(tl!("No saved swatches yet. Click Refresh or Save current drawing."));
        return;
    }
    let filtered: Vec<&BankItemUi> = st
        .cached_items
        .iter()
        .filter(|item| matches_bank_filter(item, &st.search_query, st.active_tag_filter.as_deref()))
        .collect();
    if filtered.is_empty() {
        ui.weak(tl!("No matching swatches for the current filter."));
        return;
    }
    let tile_w = st.thumb_size.clamp(44.0, 112.0);
    let spacing = 6.0;
    let cols = (((ui.available_width() + spacing) / (tile_w + spacing)).floor() as usize).max(1);
    let row_h = tile_w + 18.0 + spacing;
    let total_rows = filtered.len().div_ceil(cols);

    egui::ScrollArea::vertical()
        .id_salt(egui::Id::unique("pc-bank-grid-scroll"))
        .auto_shrink([false, false])
        .show_rows(ui, row_h, total_rows, |ui, row_range| {
            ui.spacing_mut().item_spacing = vec2(spacing, spacing);
            for row_idx in row_range {
                let start = row_idx.saturating_mul(cols);
                let end = (start + cols).min(filtered.len());
                let Some(row_items) = filtered.get(start..end) else { continue };
                ui.horizontal(|ui| {
                    for item in row_items {
                        let thumb = request_or_get_thumb(ui.ctx(), &item.id);
                        bank_thumb_tile(ui, t, item, tile_w, thumb, out);
                    }
                });
            }
        });
}

fn bank_tab_ui(ui: &mut egui::Ui, t: &Tokens, st: &Anim3bUiState, out: &mut Anim3bCollect) {
    bank_save_section(ui, t, st, out);
    ui.separator();
    bank_filter_bar(ui, t, st, out);
    ui.separator();
    bank_grid_section(ui, t, st, out);
}

fn lipsync_tab_ui(ui: &mut egui::Ui, st: &Anim3bUiState, has_audio: bool, out: &mut Anim3bCollect) {
    let auto_btn = ui.add_enabled(has_audio, egui::Button::new(tl!("Offline Auto Lip-Sync (from Audio)")));
    if !has_audio {
        auto_btn.clone().on_disabled_hover_text(tl!("Import a WAV audio track first"));
    }
    if auto_btn.clicked() {
        out.stop = true;
        out.actions.push(("animation.bank.autoLipSync", json!({})));
    }
    ui.separator();
    ui.weak(tl!("Paste Rhubarb Lip Sync JSON (mouthCues):"));
    let mut r_json = st.rhubarb_json.clone();
    egui::ScrollArea::vertical().id_salt(egui::Id::unique("pc-rhubarb-scroll")).max_height(140.0).show(ui, |ui| {
        if ui.add(egui::TextEdit::multiline(&mut r_json).desired_rows(5).desired_width(f32::INFINITY)).changed() {
            out.set_rhubarb_json = Some(r_json.clone());
        }
    });
    if ui.add_enabled(!r_json.trim().is_empty(), egui::Button::new(tl!("Apply Rhubarb JSON"))).clicked() {
        out.stop = true;
        out.actions.push(("animation.bank.importRhubarb", json!({ "json": r_json })));
    }
}

fn impact_tab_ui(ui: &mut egui::Ui, st: &Anim3bUiState, out: &mut Anim3bCollect) {
    ui.weak(tl!("Impact Preset:"));
    for pair in ImpactPresetUi::ALL.as_chunks::<2>().0 {
        ui.horizontal_wrapped(|ui| {
            for &preset in pair {
                if ui.selectable_label(st.impact_preset == preset, tl!(preset.label())).clicked() {
                    out.set_impact_preset = Some(preset);
                }
            }
        });
    }
    ui.add_space(2.0);
    let mut intensity = st.impact_intensity;
    if ui.add(egui::Slider::new(&mut intensity, 0.1..=1.0).text(tl!("Intensity"))).changed() {
        out.set_impact_intensity = Some(intensity);
    }
    let mut hold = st.impact_hold;
    if ui.add(egui::Slider::new(&mut hold, 1..=4).text(tl!("Hold frames"))).changed() {
        out.set_impact_hold = Some(hold);
    }
    let mut shake = st.impact_shake;
    if ui.add(egui::Slider::new(&mut shake, 0.0..=40.0).text(tl!("Camera shake (px)"))).changed() {
        out.set_impact_shake = Some(shake);
    }
    ui.add_space(4.0);
    if ui.button(tl!("Insert Impact Frame")).clicked() {
        out.stop = true;
        out.actions.push((
            "animation.preset.impactFrame",
            json!({
                "preset": st.impact_preset.cmd_str(),
                "intensity": st.impact_intensity,
                "holdFrames": st.impact_hold,
                "shakePx": st.impact_shake,
            }),
        ));
    }
}

pub(crate) fn pose_bank_panel_ui(
    ui: &mut egui::Ui,
    t: &Tokens,
    has_audio: bool,
    state: &Anim3bUiState,
    out: &mut Anim3bCollect,
) {
    if !state.items_loaded {
        out.refresh_bank = true;
    }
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
        Anim3bTab::LipSync => {
            egui::ScrollArea::vertical()
                .id_salt(egui::Id::unique("pc-bank-lipsync-scroll"))
                .auto_shrink([false, false])
                .show(ui, |ui| lipsync_tab_ui(ui, state, has_audio, out));
        }
        Anim3bTab::Impact => {
            egui::ScrollArea::vertical()
                .id_salt(egui::Id::unique("pc-bank-impact-scroll"))
                .auto_shrink([false, false])
                .show(ui, |ui| impact_tab_ui(ui, state, out));
        }
    }
}

pub(crate) fn apply_anim_3b_collect(app: &mut PhotocraftApp, ctx: &egui::Context, c: Anim3bCollect) {
    let st = &mut app.ui.timeline.anim_3b;
    if let Some(tab) = c.set_tab {
        st.bank_tab = tab;
    }
    if let Some(n) = c.set_save_name {
        st.save_name = n;
    }
    if let Some(cat) = c.set_save_cat {
        st.save_category = cat;
    }
    if let Some(tags) = c.set_save_tags {
        st.save_tags = tags;
    }
    if let Some(q) = c.set_search_query {
        st.search_query = q;
    }
    if let Some(tf) = c.set_tag_filter {
        st.active_tag_filter = tf;
    }
    if let Some(sz) = c.set_thumb_size {
        st.thumb_size = sz.clamp(44.0, 112.0);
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
    if let Some(preset) = c.set_impact_preset {
        st.impact_preset = preset;
    }
    if let Some(intensity) = c.set_impact_intensity {
        st.impact_intensity = intensity.clamp(0.1, 1.0);
    }
    for (cmd, params) in c.actions {
        match app.run(cmd, params) {
            Ok(val) => {
                if cmd == "animation.bank.saveSwatch"
                    && let Some(id) = val.get("id").and_then(Value::as_str)
                {
                    invalidate_thumb(ctx, id);
                }
            }
            Err(e) => app.ui.status = e.to_string(),
        }
    }
    for id in &c.invalidate_thumbs {
        invalidate_thumb(ctx, id);
    }
    if c.clear_thumb_cache {
        clear_thumb_cache(ctx);
    }
    if c.refresh_bank
        && let Ok(val) = app.run("animation.bank.list", json!({}))
        && let Some(arr) = val.get("items").and_then(Value::as_array)
    {
        app.ui.timeline.anim_3b.cached_items = arr
            .iter()
            .filter_map(|v| {
                let tags = v
                    .get("tags")
                    .and_then(Value::as_array)
                    .map(|t_arr| t_arr.iter().filter_map(|t| t.as_str().map(str::to_string)).collect())
                    .unwrap_or_default();
                Some(BankItemUi {
                    id: v.get("id")?.as_str()?.to_string(),
                    name: v.get("name")?.as_str()?.to_string(),
                    category: v.get("category")?.as_str()?.to_string(),
                    tags,
                    width: v.get("width")?.as_u64()? as u32,
                    height: v.get("height")?.as_u64()? as u32,
                })
            })
            .collect();
        app.ui.timeline.anim_3b.items_loaded = true;
    }
}

fn pointer_canvas_drop_pos(ctx: &egui::Context, rect: Rect) -> Option<Pos2> {
    if !ctx.input(|i| i.pointer.primary_released()) {
        return None;
    }
    ctx.input(|i| i.pointer.interact_pos()).filter(|p| rect.contains(*p))
}

pub(crate) fn handle_canvas_pose_bank_drop(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    rect: Rect,
    xf: crate::canvas::ViewXform,
) -> bool {
    if !egui::DragAndDrop::has_payload_of_type::<PoseBankDrag>(ctx) {
        return false;
    }
    let released_here = response
        .dnd_release_payload::<PoseBankDrag>()
        .and_then(|drag| ctx.pointer_interact_pos().or_else(|| response.hover_pos()).map(|p| (drag, p)))
        .or_else(|| {
            let p = pointer_canvas_drop_pos(ctx, rect)?;
            egui::DragAndDrop::take_payload::<PoseBankDrag>(ctx).map(|drag| (drag, p))
        });

    if let Some((drag, pos)) = released_here {
        let d = xf.to_doc(pos);
        let x = (d[0] - drag.width as f64 * 0.5).round() as i32;
        let y = (d[1] - drag.height as f64 * 0.5).round() as i32;
        app.ui.timeline.playing = false;
        if let Err(e) = app.run("animation.bank.applySwatch", json!({ "id": drag.id, "x": x, "y": y })) {
            app.ui.status = e.to_string();
        }
    }
    true
}

pub(crate) fn paint_canvas_pose_bank_drop_preview(ctx: &egui::Context, painter: &egui::Painter, xf: crate::canvas::ViewXform) {
    let Some(drag) = egui::DragAndDrop::payload::<PoseBankDrag>(ctx) else {
        return;
    };
    let Some(pos) = ctx.pointer_interact_pos().filter(|p| xf.rect.contains(*p)) else {
        return;
    };
    let d = xf.to_doc(pos);
    let x0 = (d[0] - drag.width as f64 * 0.5) as f32;
    let y0 = (d[1] - drag.height as f64 * 0.5) as f32;
    let x1 = x0 + drag.width.max(1) as f32;
    let y1 = y0 + drag.height.max(1) as f32;
    let p0 = xf.to_screen(x0, y0);
    let p1 = xf.to_screen(x1, y1);
    let screen_rect = Rect::from_two_pos(p0, p1);
    let t = Tokens::get(ctx);
    if let Some(tex) = lookup_cached_thumb(ctx, &drag.id) {
        painter.image(tex.id(), screen_rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::from_white_alpha(200));
    }
    painter.rect_stroke(screen_rect, CornerRadius::from(2.0), Stroke::new(1.5, t.accent), StrokeKind::Outside);
}

pub(crate) fn paint_pose_bank_drag_ghost(ctx: &egui::Context) {
    let Some(drag) = egui::DragAndDrop::payload::<PoseBankDrag>(ctx) else {
        return;
    };
    let Some(pos) = ctx.pointer_interact_pos() else {
        return;
    };
    ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
    let t = Tokens::get(ctx);
    let thumb = lookup_cached_thumb(ctx, &drag.id);
    let area = egui::Area::new(egui::Id::unique("pc-pose-bank-ghost"))
        .order(egui::Order::Tooltip)
        .fixed_pos(pos + vec2(14.0, 14.0))
        .constrain(false)
        .interactable(false)
        .fade_in(false);
    area.show(ctx, |ui| {
        egui::Frame::popup(ui.style()).fill(t.card).stroke(Stroke::new(1.0, t.accent)).show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some(tex) = &thumb {
                    let (r, _) = ui.allocate_exact_size(vec2(28.0, 28.0), Sense::hover());
                    let draw_r = aspect_fit_rect(r, tex.size_vec2());
                    ui.painter().image(tex.id(), draw_r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                }
                ui.label(RichText::new(&drag.name).color(t.text).small());
            });
        });
    });
}

/// Dockable panel body for pasting AI JSON and generating the procedural mannequin rig + arcs + camera keys.
pub(crate) fn blueprint_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let ctx = ui.ctx().clone();
    let t = Tokens::get(&ctx);
    let mut json_buf = app.ui.timeline.anim_3b.blueprint_json.clone();
    let mut build_now = false;
    let mut close_clicked = false;
    let now = ctx.input(|i| i.time);
    let copied_badge = app.ui.timeline.anim_3b.blueprint_copied_until > now;

    ui.horizontal_wrapped(|ui| {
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
    let editor_h = (ui.available_height() - 42.0).max(160.0);
    egui::ScrollArea::vertical().id_salt(egui::Id::unique("pc-blueprint-json-scroll")).max_height(editor_h).show(ui, |ui| {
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

    app.ui.timeline.anim_3b.blueprint_json = json_buf.clone();
    if build_now {
        match app.run("animation.blueprint.build", json!({ "json": json_buf })) {
            Ok(_) => crate::panels::timeline_ui::queue_panel_cmd(&ctx, "window.panel.animBlueprint", false),
            Err(e) => app.ui.status = e.to_string(),
        }
    } else if close_clicked {
        crate::panels::timeline_ui::queue_panel_cmd(&ctx, "window.panel.animBlueprint", false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_arabic_search_and_tag_filter_match_pose_bank_items() {
        let item = BankItemUi {
            id: "eye_u001".into(),
            name: "عين - غضب".into(),
            category: "eye".into(),
            tags: vec!["غضب".into(), "شخصية".into()],
            width: 32,
            height: 24,
        };
        assert!(matches_bank_filter(&item, "عين غضب", None));
        assert!(matches_bank_filter(&item, "شخصية", Some("eye")));
        assert!(!matches_bank_filter(&item, "فم", None));
        assert!(!matches_bank_filter(&item, "", Some("mouth")));

        let parsed = parse_tags_input("فم, غضب، A; happy");
        assert_eq!(parsed, vec!["فم", "غضب", "A", "happy"]);
    }
}
