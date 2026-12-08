//! Shared pinnable floating toolbar popup (`Order::Tooltip`, Pin + Close,
//! click-outside & Esc auto-close when unpinned).

use egui::{Order, Pos2, Rect, RichText, Stroke, pos2, vec2};

use crate::theme::Tokens;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PinnablePopupState {
    pub open: bool,
    pub pinned: bool,
    pub opened_pass: u64,
    pub opened_frame: u64,
    pub anchor_rect: Option<Rect>,
}

impl PinnablePopupState {
    pub fn toggle(&mut self, ctx: &egui::Context) {
        self.open = !self.open;
        if self.open {
            self.opened_pass = ctx.cumulative_pass_nr();
            self.opened_frame = ctx.cumulative_frame_nr();
        }
    }

    pub fn close_if_unpinned(&mut self) {
        if !self.pinned {
            self.open = false;
        }
    }
}

pub(crate) struct PinnablePopupConfig<'a> {
    pub id_salt: &'a str,
    pub title: &'a str,
    pub pin_label: &'a str,
    pub close_label: &'a str,
    pub fallback_anchor: Pos2,
    pub default_width: f32,
    pub suppress_outside_close: bool,
}

fn popup_frame(t: &Tokens) -> egui::Frame {
    egui::Frame::NONE
        .fill(t.card)
        .stroke(Stroke::new(1.0, t.card_border))
        .corner_radius(egui::CornerRadius::same(t.radius_lg as u8))
        .shadow(egui::Shadow { offset: [0, 10], blur: 28, spread: 0, color: t.shadow })
        .inner_margin(egui::Margin::same(10))
}

fn smart_popup_pos(ctx: &egui::Context, cfg: &PinnablePopupConfig<'_>, state: &PinnablePopupState, est_size: egui::Vec2) -> Pos2 {
    let screen = ctx.content_rect();
    let max_x = (screen.right() - est_size.x - 8.0).max(screen.left() + 8.0);
    let max_y = (screen.bottom() - est_size.y - 8.0).max(screen.top() + 8.0);
    let Some(btn) = state.anchor_rect else {
        return pos2(
            cfg.fallback_anchor.x.clamp(screen.left() + 8.0, max_x),
            cfg.fallback_anchor.y.clamp(screen.top() + 8.0, max_y),
        );
    };
    let x = btn.left().clamp(screen.left() + 8.0, max_x);
    let above_y = btn.top() - est_size.y - 6.0;
    let below_y = btn.bottom() + 6.0;
    let y = if above_y >= screen.top() + 8.0 {
        above_y
    } else if below_y + est_size.y <= screen.bottom() - 8.0 {
        below_y
    } else {
        above_y.clamp(screen.top() + 8.0, max_y)
    };
    pos2(x, y)
}

pub(crate) fn show_pinnable_toolbar_popup(
    ctx: &egui::Context,
    t: &Tokens,
    cfg: &PinnablePopupConfig<'_>,
    state: &mut PinnablePopupState,
    header_extra: impl FnOnce(&mut egui::Ui),
    body: impl FnOnce(&mut egui::Ui),
) -> bool {
    if !state.open {
        return false;
    }
    let area_id = egui::Id::unique(cfg.id_salt);
    let size_id = area_id.with("last-size");
    let est_size = ctx.data(|d| d.get_temp::<egui::Vec2>(size_id)).unwrap_or(vec2(cfg.default_width, 240.0));
    let pos = smart_popup_pos(ctx, cfg, state, est_size);

    let mut close_clicked = false;
    let mut area = egui::Area::new(area_id).order(Order::Tooltip).constrain(true);
    area = if state.pinned {
        area.default_pos(pos).movable(true)
    } else {
        area.fixed_pos(pos).movable(false)
    };

    let resp = area
        .show(ctx, |ui| {
            popup_frame(t).show(ui, |ui| {
                ui.set_min_width(cfg.default_width);
                ui.horizontal(|ui| {
                    ui.label(RichText::new(cfg.title).strong().color(t.text));
                    ui.add_space(4.0);
                    header_extra(ui);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if crate::icons::button(ui, "x", 20.0, false, cfg.close_label).clicked() {
                            close_clicked = true;
                        }
                        if crate::icons::button(ui, "pin", 20.0, state.pinned, cfg.pin_label).clicked() {
                            state.pinned = !state.pinned;
                        }
                    });
                });
                ui.separator();
                body(ui);
            });
        })
        .response;

    ctx.data_mut(|d| d.insert_temp(size_id, resp.rect.size()));

    let clicked_outside = state.open
        && !state.pinned
        && !cfg.suppress_outside_close
        && !close_clicked
        && ctx.cumulative_frame_nr() > state.opened_frame
        && ctx.cumulative_pass_nr() > state.opened_pass
        && !ctx.any_popup_open()
        && !egui::Popup::is_any_open(ctx)
        && ctx.input(|i| i.pointer.primary_pressed())
        && ctx.input(|i| i.pointer.interact_pos()).is_some_and(|p| {
            let in_win = resp.rect.contains(p);
            let in_btn = state.anchor_rect.is_some_and(|r| r.contains(p));
            !in_win && !in_btn
        });

    if close_clicked || clicked_outside {
        state.open = false;
        return true;
    }
    false
}
