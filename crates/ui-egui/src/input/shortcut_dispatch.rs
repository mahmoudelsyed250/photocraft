//! Keyboard shortcut table and dispatch (#127): every shortcut the menus display fires.
//!
//! The menus show Photoshop's default shortcuts from [`crate::menu_catalog::CATALOG`], while
//! commands also declare their own (`CommandSpec::shortcut`, [`crate::menus::UI_COMMANDS`]).
//! The binding table merges all three, with Edit › Keyboard Shortcuts overrides on top, so a
//! shortcut printed next to a live menu item always reaches that item. A shortcut whose command
//! is disabled in the current state reports why on the status bar instead of doing nothing
//! silently, as the greyed menu item shows.

use egui::{Key, KeyboardShortcut};
use serde_json::json;

use crate::PhotocraftApp;
use crate::shortcuts::{key_matches, parse};

/// What a dispatched shortcut did (kept for tests and `ui.inspect`-style debugging).
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Ran,
    Disabled(String),
    Failed(String),
}

fn log_id() -> egui::Id {
    egui::Id::unique("pc-shortcut-log")
}

fn dry_run_id() -> egui::Id {
    egui::Id::unique("pc-shortcut-dry-run")
}

/// Tests: resolve and check shortcuts without running them (File › Exit, Open, browser links…).
pub fn set_dry_run(ctx: &egui::Context, on: bool) {
    ctx.data_mut(|d| d.insert_temp(dry_run_id(), on));
}

/// The shortcuts dispatched since the last call (command id and outcome), oldest first.
pub fn take_log(ctx: &egui::Context) -> Vec<(String, Outcome)> {
    ctx.data_mut(|d| d.remove_temp::<Vec<(String, Outcome)>>(log_id())).unwrap_or_default()
}

/// Every key binding, most modifiers first (so ⇧⌘Z wins over ⌘Z), each key owned by one command:
/// command and shell shortcuts, then the menu catalogue's for live items without their own,
/// then Edit › Keyboard Shortcuts assignments to any other menu item, then the commands'
/// alternate keys (#3665: F3 is Copy as well as ⌘C, see
/// [`photocraft_engine::prefs::ALTERNATE_SHORTCUTS`]), which a main key of another command wins. D and X
/// (`tools.defaultColors` / `tools.swapColors`) and the fill keys are commands like any other, so
/// their overrides apply. Held temporary tools (Space…) are not here: see [`crate::hold_keys`].
pub fn bindings(app: &PhotocraftApp) -> Vec<(String, KeyboardShortcut)> {
    let prefs = app.session.prefs();
    let action_ids: Vec<String> = app.session.actions.list.iter().map(|a| crate::actions::shortcut_id(&a.name)).collect();
    let actions = action_ids.iter().map(|id| (id.as_str(), prefs.shortcut(id, None).map(str::to_string)));
    // The Keyboard Shortcuts dialog lists Photoshop's Window › <panel> item (`window.panel.*`)
    // in place of the shell command it runs (`window.toggle.*`, see `menus::panel_alias`), so an
    // edit to that row reassigns or removes the shell command's default too (#1272).
    let aliased = |id: &str, sc: Option<&str>| {
        !prefs.shortcuts.contains_key(id)
            && prefs.shortcuts.keys().any(|k| {
                crate::menus::panel_alias(k) == Some(id) && crate::menu_catalog::CATALOG.iter().any(|c| c.3 == k.as_str() && c.2.is_some() && c.2 == sc)
            })
    };
    let ui = crate::menus::UI_COMMANDS.iter().map(|(id, _, _, sc)| (*id, if aliased(id, *sc) { None } else { prefs.shortcut(id, *sc).map(str::to_string) }));
    let engine = photocraft_engine::command_specs().iter().map(|c| (c.id, prefs.shortcut(c.id, c.shortcut).map(str::to_string)));
    let own: std::collections::HashSet<&str> = crate::menus::UI_COMMANDS
        .iter()
        .map(|c| c.0)
        .chain(photocraft_engine::command_specs().iter().filter(|c| c.shortcut.is_some() || prefs.shortcuts.contains_key(c.id)).map(|c| c.id))
        .collect();
    let catalog = crate::menu_catalog::CATALOG
        .iter()
        .filter(|(_, _, sc, id)| sc.is_some() && !own.contains(id) && crate::menus::is_live(id))
        .map(|&(_, _, sc, id)| (id, prefs.shortcut(id, sc).map(str::to_string)));
    let overrides = prefs
        .shortcuts
        .iter()
        .filter(|(id, sc)| {
            !sc.is_empty()
                && !id.starts_with(crate::actions::SHORTCUT_PREFIX)
                && photocraft_engine::commands::find(id).is_none()
                && !crate::menus::UI_COMMANDS.iter().any(|c| c.0 == id.as_str())
                && !crate::hold_keys::is_temporary(id)
        })
        .map(|(id, sc)| (id.as_str(), Some(sc.clone())));
    // A key the user assigned in Edit › Keyboard Shortcuts belongs to that command, ahead of any
    // default that still names it (#1272): OK clears the old owner's row, but that row can be
    // another id for the same item, or a default the dialog doesn't list.
    let mut candidates: Vec<(&str, Option<String>, bool)> = actions
        .chain(ui)
        .chain(engine)
        .chain(catalog)
        .chain(overrides)
        .map(|(id, sc)| {
            let user = sc.is_some() && prefs.shortcuts.get(id) == sc.as_ref();
            (id, sc, user)
        })
        .collect();
    // Each command's alternates after every main key, the user's ahead of the defaults.
    let alternate_ids: std::collections::BTreeSet<&str> =
        photocraft_engine::prefs::ALTERNATE_SHORTCUTS.iter().map(|(id, _)| *id).chain(prefs.alternate_shortcuts.keys().map(String::as_str)).collect();
    for id in alternate_ids {
        let main = prefs.shortcut(id, crate::shortcuts::default_shortcut(id).as_deref()).map(str::to_string);
        let user = prefs.alternate_shortcuts.contains_key(id);
        candidates.extend(prefs.alternates(id, main.as_deref()).into_iter().map(|k| (id, Some(k), user)));
    }
    candidates.sort_by_key(|(_, _, user)| !user);
    let mut all: Vec<(String, KeyboardShortcut)> = Vec::new();
    for (id, sc, _) in candidates {
        let Some(sc) = sc.as_deref().and_then(parse) else { continue };
        if !all.iter().any(|(_, b)| *b == sc) {
            all.push((id.to_string(), sc));
        }
    }
    all.sort_by_key(|(_, sc)| std::cmp::Reverse(sc.modifiers.shift as u8 + sc.modifiers.alt as u8 + sc.modifiers.command as u8));
    all
}

/// Where keyboard focus is: nowhere (the canvas), on a widget (a slider, the Curves graph, a
/// button reached with Tab), or in a text field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    None,
    Widget,
    /// A focused widget that edits with ⌫ / Delete itself (a Curves graph deletes its selected
    /// point), see [`claim_delete_keys`].
    DeletingWidget,
    Text,
}

/// Where [`claim_delete_keys`] keeps the id of the widget that owns ⌫ / Delete while focused.
fn delete_owner_id() -> egui::Id {
    egui::Id::unique("shortcut_dispatch::delete_owner")
}

/// Called by a widget that has keyboard focus and uses ⌫ / Delete itself (the Curves graph):
/// while it keeps focus those keys reach it instead of Edit › Clear or Delete Layer. Every other
/// focused widget (a Layers row, a slider) leaves them to the shortcuts, as in Photoshop (#1534).
pub fn claim_delete_keys(ctx: &egui::Context, id: egui::Id) {
    ctx.data_mut(|d| d.insert_temp(delete_owner_id(), id));
}

impl Focus {
    pub fn of(ctx: &egui::Context) -> Focus {
        // A layer rename, timeline/audio rename, and zoom field keep their keys even in the frame
        // egui drops their focus (Esc, Tab).
        if ctx.text_edit_focused()
            || crate::layer_row_ui::rename_active(ctx)
            || crate::panels::timeline_audio::audio_rename_active(ctx)
            || crate::panels::timeline_stack::stack_rename_active(ctx)
            || crate::panels::timeline_camera_graph::camera_rename_active(ctx)
            || crate::zoom_field::editing(ctx)
        {
            Focus::Text
        } else if ctx.egui_wants_keyboard_input() {
            let owner = ctx.data(|d| d.get_temp::<egui::Id>(delete_owner_id()));
            if owner.is_some() && ctx.memory(|m| m.focused()) == owner { Focus::DeletingWidget } else { Focus::Widget }
        } else {
            Focus::None
        }
    }

    /// May `sc` fire with this focus? A focused widget keeps its navigation keys (arrows, ↩,
    /// Space, Esc…, plus ⌫ / Delete when it claimed them); a text field keeps everything but ⌘ shortcuts (minus its own editing
    /// ones: select all, clipboard, undo) and the function keys. Ctrl+Tab and Ctrl+Shift+Tab switch
    /// documents whatever has focus, as in Photoshop: no widget or text field edits with them (#2340).
    pub fn allows(self, sc: &KeyboardShortcut) -> bool {
        let k = sc.logical_key;
        if k == Key::Tab && sc.modifiers.ctrl {
            return true;
        }
        let function = matches!(
            k,
            Key::F1
                | Key::F2
                | Key::F3
                | Key::F4
                | Key::F5
                | Key::F6
                | Key::F7
                | Key::F8
                | Key::F9
                | Key::F10
                | Key::F11
                | Key::F12
                | Key::F13
                | Key::F14
                | Key::F15
        );
        let navigation = matches!(
            k,
            Key::ArrowLeft
                | Key::ArrowRight
                | Key::ArrowUp
                | Key::ArrowDown
                | Key::Enter
                | Key::Space
                | Key::Tab
                | Key::Escape
                | Key::Home
                | Key::End
                | Key::PageUp
                | Key::PageDown
        );
        match self {
            Focus::None => true,
            Focus::Widget => sc.modifiers.command || !navigation,
            Focus::DeletingWidget => sc.modifiers.command || !(navigation || matches!(k, Key::Backspace | Key::Delete)),
            Focus::Text => {
                let text_edit = !sc.modifiers.alt && matches!(k, Key::A | Key::C | Key::X | Key::V | Key::Z | Key::Y)
                    || navigation
                    || matches!(k, Key::Backspace | Key::Delete);
                function || (sc.modifiers.command && !text_edit)
            }
        }
    }
}

/// What decides which keys [`crate::shortcuts::handle`] gives the shortcuts: an open menu, a
/// dialog, the unsaved-changes prompt, a warp or the Filter Gallery, inline type.
fn key_owner(app: &PhotocraftApp, ctx: &egui::Context) -> (bool, usize, bool, bool, bool, bool, bool) {
    let distort = app.distort.active() || app.distort.gallery.is_some();
    (
        crate::menu_nav::is_open(ctx),
        app.ui.dialogs.len(),
        app.discard.is_some(),
        distort,
        app.ui.text_edit.is_some(),
        app.save_options_open(),
        app.smart_svg.modal_open(),
    )
}

/// Keys whose shortcuts follow the key's position, as in Photoshop: ⇧⌘. is ⇧⌘> on a US layout,
/// but types `:` on Nordic and German ones, so its character would never match. Only ⌘ shortcuts
/// follow the position: a plain `,` or `;` binding (brush hardness on AZERTY, where `;` sits on the
/// US comma key) must match the character typed.
const POSITIONAL: [Key; 2] = [Key::Period, Key::Comma];

/// Dispatch this frame's shortcut presses in the order they arrived (⌘Z then ⌘S undoes, then
/// saves the undone state; #440), consuming each. A press matching several bindings goes to the
/// first in table order (⇧⌘Z before ⌘Z). Stops after a shortcut that hands the keyboard to
/// someone else (opens a dialog, a prompt, a menu or inline type), leaving the later presses to
/// it. While typing (inline type), clipboard and select-all shortcuts belong to the text.
/// Returns true when a shortcut was dispatched.
fn consume_timeline_arrow_key(ctx: &egui::Context, target_key: Key) {
    ctx.input_mut(|i| {
        if let Some(idx) = i.events.iter().position(|ev| {
            matches!(ev, egui::Event::Key { key, pressed: true, modifiers, .. } if *key == target_key && !modifiers.any())
        }) {
            i.events.remove(idx);
        }
    });
}

fn try_dispatch_timeline_pre_keys(app: &mut PhotocraftApp, ctx: &egui::Context) -> bool {
    let ctrl_shift_a = ctx.input_mut(|i| {
        let hit = i.events.iter().any(|ev| {
            matches!(
                ev,
                egui::Event::Key { key: Key::A, pressed: true, modifiers, .. }
                    if (modifiers.command || modifiers.ctrl) && modifiers.shift && !modifiers.alt
            )
        });
        if hit {
            i.events.retain(|ev| {
                !matches!(
                    ev,
                    egui::Event::Key { key: Key::A, pressed: true, modifiers, .. }
                        if (modifiers.command || modifiers.ctrl) && modifiers.shift && !modifiers.alt
                )
            });
        }
        hit
    });
    if ctrl_shift_a && dispatch_timeline_select_all(app, ctx, true) {
        return true;
    }
    let dir = ctx.input(|i| {
        i.events.iter().find_map(|ev| match ev {
            egui::Event::Key { key: Key::ArrowUp, pressed: true, modifiers, .. } if !modifiers.any() => {
                Some((Key::ArrowUp, -1_isize))
            }
            egui::Event::Key { key: Key::ArrowDown, pressed: true, modifiers, .. } if !modifiers.any() => {
                Some((Key::ArrowDown, 1_isize))
            }
            _ => None,
        })
    });
    if let Some((key, step)) = dir {
        let next_id = app.session.active().and_then(|st| {
            let list: Vec<u64> = st
                .doc
                .walk()
                .into_iter()
                .rev()
                .filter_map(|(_, _, l)| {
                    let is_precomp = matches!(&l.content, photocraft_doc::LayerContent::Smart(sm) if sm.precomp.is_some());
                    let is_keyed = crate::panels::timeline_ui::layer_is_keyframed_non_video(l);
                    (l.visible && (l.video.is_some() || is_keyed || is_precomp)).then_some(l.id.0)
                })
                .collect();
            if list.is_empty() {
                return None;
            }
            let cur_idx = st.active_layer.and_then(|al| list.iter().position(|&id| id == al.0)).unwrap_or(0);
            let target = (cur_idx as isize + step).clamp(0, (list.len() - 1) as isize) as usize;
            list.get(target).copied()
        });
        if let Some(lid) = next_id {
            consume_timeline_arrow_key(ctx, key);
            let _ = crate::menus::invoke(app, ctx, "layer.select", json!({ "layer": lid }));
            return true;
        }
    }
    false
}

pub fn dispatch_pressed(app: &mut PhotocraftApp, ctx: &egui::Context, focus: Focus, editing: bool) -> bool {
    // Building the table walks the registry: only do it when a key went down.
    if !ctx.input(|i| i.events.iter().any(|e| matches!(e, egui::Event::Key { pressed: true, .. }))) {
        return false;
    }
    if !editing && focus != Focus::Text && timeline_has_focus(app, ctx) && try_dispatch_timeline_pre_keys(app, ctx) {
        return true;
    }
    const TEXT_OWNED: [&str; 6] = ["edit.copy", "edit.cut", "edit.paste", "edit.copyMerged", "select.all", "edit.pasteSpecial.pasteInPlace"];
    let raw_table: Vec<(String, KeyboardShortcut)> =
        bindings(app).into_iter().filter(|(id, sc)| focus.allows(sc) && !(editing && TEXT_OWNED.contains(&id.as_str()))).collect();
    let table = raw_table;
    let command = |e: &egui::Event| match e {
        egui::Event::Key { key, physical_key, pressed: true, modifiers, .. } => {
            let by_position = physical_key
                .filter(|p| POSITIONAL.contains(p))
                .and_then(|p| table.iter().find(|(_, sc)| sc.modifiers.command && sc.logical_key == p && key_matches(sc, p, *modifiers)));
            let bound =
                by_position.or_else(|| table.iter().find(|(_, sc)| key_matches(sc, *key, *modifiers))).map(|(id, _)| (id.clone(), *key == Key::Tab, false, modifiers.shift));
            // Photoshop: ⌥ added to an adjustment's own key opens it at its last settings (⌥⌘L,
            // ⌥⌘M, #8900), unless that key is bound to something else.
            bound.or_else(|| {
                let plain = egui::Modifiers { alt: false, ..*modifiers };
                let last = modifiers.alt.then(|| table.iter().find(|(id, sc)| crate::adjust_dialog::has_dialog(id) && key_matches(sc, *key, plain))).flatten();
                last.map(|(id, _)| (id.clone(), false, true, modifiers.shift))
            })
        }
        _ => None,
    };
    let mut ran = false;
    loop {
        let next = ctx.input_mut(|i| {
            let (at, hit) = i.events.iter().enumerate().find_map(|(at, e)| Some((at, command(e)?)))?;
            i.events.remove(at);
            Some(hit)
        });
        let Some((id, tab, last, shift)) = next else { break };
        if tab {
            // egui already read this Tab as "focus the next widget" (Photoshop's Tab hides the
            // panels instead, #1313): the shortcut took it, so cancel that move.
            ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
        }
        let id = route_anim_nav_command(app, id);
        if try_dispatch_timeline_shortcut(app, ctx, &id, shift) {
            ran = true;
            continue;
        }
        let id = clip_key_command(app, delete_key_command(app, id));
        let owner = key_owner(app, ctx);
        dispatch_as(app, ctx, &id, last);
        ran = true;
        if key_owner(app, ctx) != owner {
            break;
        }
    }
    ran
}

pub(crate) fn pointer_over_camera_studio(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    crate::panel_docking::is_visible(app, "window.panel.cameraStudio")
        && app
            .ui
            .timeline
            .fresh_camera_studio_rect(ctx.cumulative_frame_nr())
            .is_some_and(|r| ctx.input(|i| i.pointer.hover_pos().is_some_and(|p| r.contains(p))))
}

pub(crate) fn pointer_over_camera_graph(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    pointer_over_camera_studio(app, ctx)
        || (app.ui.timeline.open
            && app.ui.timeline.filter_tab == crate::timeline_ui::TimelineFilterTab::CameraGraph
            && app
                .ui
                .timeline
                .last_rect
                .is_some_and(|r| ctx.input(|i| i.pointer.hover_pos().is_some_and(|p| r.contains(p)))))
}

pub(crate) fn camera_graph_is_visible(app: &PhotocraftApp) -> bool {
    crate::panel_docking::is_visible(app, "window.panel.cameraStudio")
        || (app.ui.timeline.open
            && app.ui.timeline.filter_tab == crate::timeline_ui::TimelineFilterTab::CameraGraph)
}

pub(crate) fn camera_graph_has_focus(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    app.session.active().is_some_and(|st| st.doc.timeline.is_some())
        && camera_graph_is_visible(app)
        && (pointer_over_camera_graph(app, ctx) || app.ui.timeline.camera_graph.has_focus)
}

fn pointer_over_audio_studio(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    crate::panel_docking::is_visible(app, "window.panel.audioStudio")
        && app
            .ui
            .timeline
            .fresh_audio_studio_rect(ctx.cumulative_frame_nr())
            .is_some_and(|r| ctx.input(|i| i.pointer.hover_pos().is_some_and(|p| r.contains(p))))
}

/// True when the pointer is currently hovering the open Timeline, Camera & Graph, or Audio Studio panel.
pub(crate) fn pointer_over_timeline(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    let over_main = app.ui.timeline.open
        && app
            .ui
            .timeline
            .last_rect
            .is_some_and(|r| ctx.input(|i| i.pointer.hover_pos().is_some_and(|p| r.contains(p))));
    over_main || pointer_over_camera_studio(app, ctx) || pointer_over_audio_studio(app, ctx)
}

/// True when Timeline shortcuts (clipboard/delete/play) should take precedence over Canvas.
pub(crate) fn timeline_has_focus(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    let any_panel_vis = app.ui.timeline.open
        || crate::panel_docking::is_visible(app, "window.panel.audioStudio")
        || crate::panel_docking::is_visible(app, "window.panel.cameraStudio");
    app.session.active().is_some_and(|st| st.doc.timeline.is_some())
        && (pointer_over_timeline(app, ctx)
            || (any_panel_vis && app.ui.timeline.focused)
            || (camera_graph_is_visible(app) && app.ui.timeline.camera_graph.has_focus))
}

/// True when Timeline owns plain `Space` for Play/Pause instead of Canvas Hand/Pan.
pub(crate) fn timeline_owns_space(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    Focus::of(ctx) != Focus::Text
        && app.ui.text_edit.is_none()
        && app.drag.is_none()
        && !crate::menu_nav::is_open(ctx)
        && app.ui.dialogs.is_empty()
        && app.discard.is_none()
        && !app.smart_svg.modal_open()
        && !app.save_options_open()
        && timeline_has_focus(app, ctx)
}

/// PR #17: Contextually routes `,` / `.` / `Shift+,` / `Shift+.` to frame/cel navigation when
/// an animation layer is active on a timeline document, keeping Brush Presets intact elsewhere.
pub(crate) fn route_anim_nav_command(app: &PhotocraftApp, id: String) -> String {
    let on_anim = app.session.active().is_some_and(|st| {
        st.doc.timeline.is_some()
            && st.active_layer.and_then(|lid| st.doc.layer(lid)).is_some_and(|l| l.video.is_some())
    });
    if !on_anim {
        return id;
    }
    match id.as_str() {
        "tools.previousBrush" => "timeline.previousFrame".into(),
        "tools.nextBrush" => "timeline.nextFrame".into(),
        "tools.firstBrush" => "animation.previousDrawing".into(),
        "tools.lastBrush" => "animation.nextDrawing".into(),
        _ => id,
    }
}

fn record_shortcut_outcome(ctx: &egui::Context, id: &str, outcome: Outcome) {
    ctx.data_mut(|d| {
        let log = d.get_temp_mut_or_default::<Vec<(String, Outcome)>>(log_id());
        if log.len() >= 64 {
            log.remove(0);
        }
        log.push((id.to_string(), outcome));
    });
}

fn run_timeline_cmd(app: &mut PhotocraftApp, ctx: &egui::Context, cmd: &str, params: serde_json::Value, mutating: bool) {
    if mutating {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
    }
    let outcome = match crate::menus::invoke(app, ctx, cmd, params) {
        Ok(reply) => {
            crate::timeline_ui::select_audio_clips_from_reply(app, cmd, &reply);
            let (doc_cloned, active_layer) = match app.session.active() {
                Some(st) => (Some(st.doc.clone()), st.active_layer),
                None => (None, None),
            };
            app.ui.timeline.sanitize_and_sync_selection(doc_cloned.as_deref(), active_layer);
            Outcome::Ran
        }
        Err(e) => {
            app.ui.status = e.clone();
            app.ui.status_error = true;
            Outcome::Failed(e)
        }
    };
    record_shortcut_outcome(ctx, cmd, outcome);
}

fn playhead_seconds(app: &PhotocraftApp) -> f64 {
    let Some(st) = app.session.active() else { return 0.0 };
    let Some(tl) = st.doc.timeline.as_ref() else { return 0.0 };
    tl.current as f64 / f64::from(tl.fps.max(1e-3))
}

fn dispatch_audio_timeline_shortcut(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str, shift: bool) -> bool {
    let clip_ids: Vec<u64> = app.ui.timeline.selection.selected_audio_clips().into_iter().map(|c| c.0).collect();
    let at_sec = playhead_seconds(app);
    match id {
        "edit.copy" => {
            if !clip_ids.is_empty() {
                run_timeline_cmd(app, ctx, "animation.audio.copy", json!({ "clipIds": clip_ids }), false);
            }
            true
        }
        "edit.cut" => {
            if !clip_ids.is_empty() {
                run_timeline_cmd(app, ctx, "animation.audio.cut", json!({ "clipIds": clip_ids }), true);
            }
            true
        }
        "edit.paste" | "edit.pasteSpecial.pasteInPlace" => {
            let target_track = ctx
                .input(|i| i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()))
                .and_then(|pos| app.ui.timeline.audio_track_at(pos));
            let mut params = json!({ "atSec": at_sec });
            if let Some(tid) = target_track {
                params["targetTrackId"] = json!(tid.0);
            }
            run_timeline_cmd(app, ctx, "animation.audio.paste", params, true);
            true
        }
        "edit.clear" => {
            if let Some((tid, cid, pt_idx)) = app.ui.timeline.selected_audio_vol_point
                && let Some(pts_json) = app.session.active().and_then(|st| {
                    let audio = st.doc.audio.as_ref()?;
                    let tr = audio.track_by_id(tid)?;
                    if tr.locked {
                        return None;
                    }
                    let clip = tr.clips.iter().find(|c| c.id == cid)?;
                    if pt_idx >= clip.volume_points.len() {
                        return None;
                    }
                    let mut pts = clip.volume_points.clone();
                    pts.remove(pt_idx);
                    Some(
                        pts.into_iter()
                            .map(|pt| json!({ "timeSec": pt.time_sec, "gain": pt.gain }))
                            .collect::<Vec<_>>(),
                    )
                })
            {
                app.ui.timeline.selected_audio_vol_point = None;
                run_timeline_cmd(
                    app,
                    ctx,
                    "animation.audio.setProps",
                    json!({ "trackId": tid.0, "clipId": cid.0, "volumePoints": pts_json }),
                    true,
                );
                return true;
            }
            if !clip_ids.is_empty() {
                run_timeline_cmd(app, ctx, "animation.audio.deleteClips", json!({ "clipIds": clip_ids, "ripple": shift }), true);
            }
            true
        }
        _ => false,
    }
}

/// Resolves unlocked audio clip IDs and playhead seconds eligible for `S` (Split at Playhead).
pub(crate) fn resolve_audio_split_targets(app: &PhotocraftApp, ctx: &egui::Context) -> Option<(Vec<u64>, f64)> {
    let st = app.session.active()?;
    let tl = st.doc.timeline.as_ref()?;
    let audio = st.doc.audio.as_ref().filter(|a| !a.is_empty())?;
    let at_sec = f64::from(tl.current as u32) / f64::from(tl.fps.max(1e-3));
    let can_split = |c: &photocraft_doc::AudioClip| at_sec > c.timeline_start_sec + 0.005 && at_sec < c.timeline_end_sec() - 0.005;

    let sel_ids = app.ui.timeline.selection.selected_audio_clips();
    if !sel_ids.is_empty() {
        let mut from_sel = Vec::new();
        for tr in &audio.tracks {
            if tr.locked {
                continue;
            }
            for c in &tr.clips {
                if sel_ids.contains(&c.id) && can_split(c) {
                    from_sel.push(c.id.0);
                }
            }
        }
        if !from_sel.is_empty() {
            return Some((from_sel, at_sec));
        }
    }

    if let Some(tid) = ctx.input(|i| i.pointer.hover_pos()).and_then(|p| app.ui.timeline.audio_track_at(p))
        && let Some(tr) = audio.track_by_id(tid)
        && !tr.locked
    {
        let on_hovered: Vec<u64> = tr.clips.iter().filter(|c| can_split(c)).map(|c| c.id.0).collect();
        if !on_hovered.is_empty() {
            return Some((on_hovered, at_sec));
        }
    }

    let in_audio_ctx = app.ui.timeline.filter_tab == crate::timeline_ui::TimelineFilterTab::Audio
        || app.ui.timeline.audio_slip_open
        || pointer_over_audio_studio(app, ctx)
        || matches!(app.ui.timeline.selection, crate::timeline_ui::TimelineSelection::Audio { .. });
    if in_audio_ctx {
        for tr in &audio.tracks {
            if tr.locked {
                continue;
            }
            if let Some(c) = tr.clips.iter().find(|c| can_split(c)) {
                return Some((vec![c.id.0], at_sec));
            }
        }
    }
    None
}

/// Audio Split (`S` key when an audio clip is selected or under the playhead in audio context).
pub(crate) fn dispatch_audio_split_hook(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let (clip_ids, at_sec) = if let Some((ids, sec)) = resolve_audio_split_targets(app, ctx) {
        (ids, sec)
    } else {
        let ids: Vec<u64> = app.ui.timeline.selection.selected_audio_clips().into_iter().map(|c| c.0).collect();
        if ids.is_empty() {
            return;
        }
        (ids, playhead_seconds(app))
    };
    run_timeline_cmd(app, ctx, "animation.audio.split", json!({ "clipIds": clip_ids, "atSec": at_sec }), true);
}

fn active_camera_edits_depth(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    if !app.ui.timeline.camera_graph.active_channel.is_depth() {
        return false;
    }
    let in_graph = camera_graph_has_focus(app, ctx)
        || app.ui.timeline.filter_tab == crate::timeline_ui::TimelineFilterTab::CameraGraph;
    if !in_graph {
        return false;
    }
    app.session.active().is_some_and(|st| {
        crate::canvas::camera_overlay::active_camera_for_edit(&st.doc)
            .or_else(|| st.doc.timeline.as_ref().and_then(|t| t.camera.as_ref()))
            .is_some_and(|c| c.multiplane.enabled)
    })
}

fn dispatch_camera_timeline_shortcut(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str, frames: &[usize]) -> bool {
    let (cur, cam_id) = app
        .session
        .active()
        .map_or((0, None), |st| {
            let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current);
            let cid = crate::canvas::camera_overlay::active_camera_for_edit(&st.doc)
                .or_else(|| st.doc.timeline.as_ref().and_then(|t| t.camera.as_ref()))
                .map(|c| c.id.0);
            (cur, cid)
        });
    let mut base_params = serde_json::Map::new();
    if let Some(cid) = cam_id {
        base_params.insert("cameraId".into(), json!(cid));
    }
    match id {
        "edit.clear" => {
            if camera_graph_has_focus(app, ctx) {
                let g = &mut app.ui.timeline.camera_graph;
                if g.target_mode == crate::panels::timeline_layer_graph::GraphTargetMode::Layer {
                    if let Some(lid) = g.layer_graph.active_layer
                        && !g.layer_graph.selected_keys.is_empty()
                    {
                        use crate::panels::timeline_layer_graph::{LayerGraphChannel, PuppetGraphPinCh};
                        let mut motion_by_ch: std::collections::BTreeMap<photocraft_doc::motion::AnimChannelId, Vec<u32>> =
                            std::collections::BTreeMap::new();
                        let mut puppet_by_ch: std::collections::BTreeMap<(photocraft_doc::puppet::PuppetPinId, PuppetGraphPinCh), Vec<u32>> =
                            std::collections::BTreeMap::new();
                        for &(ch, f) in &g.layer_graph.selected_keys {
                            match ch {
                                LayerGraphChannel::Motion(mch) => motion_by_ch.entry(mch).or_default().push(f),
                                LayerGraphChannel::Puppet { pin_id, ch: pch } => puppet_by_ch.entry((pin_id, pch)).or_default().push(f),
                            }
                        }
                        g.layer_graph.selected_keys.clear();
                        g.layer_graph.key_anchor = None;
                        if !motion_by_ch.is_empty() {
                            let items: Vec<serde_json::Value> = motion_by_ch
                                .into_iter()
                                .map(|(ch, fs)| json!({ "channel": ch.id(), "frames": fs }))
                                .collect();
                            run_timeline_cmd(app, ctx, "animation.motion.batchDeleteKeys", json!({ "layer": lid.0, "items": items }), true);
                        }
                        if !puppet_by_ch.is_empty() {
                            let items: Vec<serde_json::Value> = puppet_by_ch
                                .into_iter()
                                .map(|((pin_id, pch), fs)| json!({ "pinId": pin_id.0, "channel": pch.id(), "frames": fs }))
                                .collect();
                            run_timeline_cmd(
                                app,
                                ctx,
                                "animation.puppet.deleteKey",
                                json!({ "layer": lid.0, "items": items }),
                                true,
                            );
                        }
                    }
                    return true;
                }
                if g.fx_graph.active_channel.is_some() {
                    if let Some(cid) = cam_id
                        && !g.fx_graph.selected_keys.is_empty()
                    {
                        let mut by_ch: std::collections::BTreeMap<photocraft_doc::CameraFxChannelId, Vec<u32>> =
                            std::collections::BTreeMap::new();
                        for &(ch, f) in &g.fx_graph.selected_keys {
                            by_ch.entry(ch).or_default().push(f);
                        }
                        let items: Vec<serde_json::Value> = by_ch
                            .into_iter()
                            .map(|(ch, fs)| json!({ "channel": ch.id(), "frames": fs }))
                            .collect();
                        g.fx_graph.selected_keys.clear();
                        g.fx_graph.key_anchor = None;
                        run_timeline_cmd(
                            app,
                            ctx,
                            "animation.camera.fx.batchDeleteKeys",
                            json!({ "cameraId": cid, "items": items }),
                            true,
                        );
                    }
                    return true;
                }
                if let Some(cid) = cam_id
                    && !g.selected_cam_keys.is_empty()
                {
                    let mut by_ch: std::collections::BTreeMap<photocraft_doc::CameraTransformChannelId, Vec<u32>> =
                        std::collections::BTreeMap::new();
                    for &(ch, f) in &g.selected_cam_keys {
                        by_ch.entry(ch).or_default().push(f);
                    }
                    let items: Vec<serde_json::Value> = by_ch
                        .into_iter()
                        .map(|(ch, fs)| json!({ "channel": ch.id(), "frames": fs }))
                        .collect();
                    g.selected_cam_keys.clear();
                    app.ui.timeline.selection.clear();
                    run_timeline_cmd(
                        app,
                        ctx,
                        "animation.camera.deleteChannelKeys",
                        json!({ "cameraId": cid, "items": items }),
                        true,
                    );
                    return true;
                }
            }
            if !frames.is_empty() {
                let mut p = base_params;
                p.insert("frames".into(), json!(frames));
                let cmd = if active_camera_edits_depth(app, ctx) {
                    "animation.camera.deleteDepthKeys"
                } else {
                    "animation.camera.deleteKeys"
                };
                run_timeline_cmd(app, ctx, cmd, serde_json::Value::Object(p), true);
                app.ui.timeline.selection.clear();
            }
            true
        }
        "edit.copy" => {
            if !frames.is_empty() {
                let mut p = base_params;
                p.insert("frames".into(), json!(frames));
                run_timeline_cmd(app, ctx, "animation.camera.copyKeys", serde_json::Value::Object(p), false);
                app.ui.status = tl!("Copied camera keyframes.").into();
                app.ui.status_error = false;
            }
            true
        }
        "edit.cut" => {
            if !frames.is_empty() {
                let mut p = base_params;
                p.insert("frames".into(), json!(frames));
                run_timeline_cmd(app, ctx, "animation.camera.cutKeys", serde_json::Value::Object(p), true);
                app.ui.timeline.selection.clear();
            }
            true
        }
        "edit.paste" | "edit.pasteSpecial.pasteInPlace" => {
            if app.session.camera_clipboard.as_ref().is_some_and(|c| !c.is_empty()) {
                let mut p = base_params;
                p.insert("atFrame".into(), json!(cur));
                run_timeline_cmd(app, ctx, "animation.camera.pasteKeys", serde_json::Value::Object(p), true);
            }
            true
        }
        _ => false,
    }
}

/// Contextual Shift+Delete / Shift+Backspace on focused Timeline: Ripple Deletes selected audio clips,
/// deletes selected camera keys in Camera & Graph context, or deletes drawing frame slots.
pub(crate) fn dispatch_timeline_delete_slots(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let audio_ids: Vec<u64> = app.ui.timeline.selection.selected_audio_clips().into_iter().map(|c| c.0).collect();
    if !audio_ids.is_empty() {
        run_timeline_cmd(app, ctx, "animation.audio.deleteClips", json!({ "clipIds": audio_ids, "ripple": true }), true);
        return;
    }
    if camera_graph_has_focus(app, ctx) || matches!(app.ui.timeline.selection, crate::timeline_ui::TimelineSelection::Camera(_)) {
        let frames: Vec<usize> = app.ui.timeline.selection.camera_frames().map(|s| s.iter().copied().collect()).unwrap_or_default();
        let _ = dispatch_camera_timeline_shortcut(app, ctx, "edit.clear", &frames);
        return;
    }
    let Some(st) = app.session.active() else { return };
    let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current);
    let active_layer = st.active_layer;
    let targets = crate::timeline_ui::selection_targets_value(&app.ui.timeline.selection, active_layer, cur);
    let linked = app.ui.timeline.link_tracks;
    run_timeline_cmd(app, ctx, "animation.frame.delete", json!({ "targets": targets, "linked": linked }), true);
}

/// Inserts a keyframe at the playhead for the active channel in the focused Graph Editor
/// across Layer Motion, Camera FX, and Camera Transform/Depth modes.
pub(crate) fn dispatch_camera_graph_insert_key(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some((cur, cam_id)) = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.as_ref()?;
        let cur = tl.current.min(tl.duration.max(1) - 1) as u32;
        let cid = crate::canvas::camera_overlay::active_camera_for_edit(&st.doc)
            .or(tl.camera.as_ref())
            .map(|c| c.id.0);
        Some((cur, cid))
    }) else {
        return;
    };
    let (target_mode, default_tangent, active_channel, fx_channel, layer_active, layer_channel) = {
        let g = &app.ui.timeline.camera_graph;
        (
            g.target_mode,
            g.default_tangent,
            g.active_channel,
            g.fx_graph.active_channel,
            g.layer_graph.active_layer,
            g.layer_graph.active_channel,
        )
    };
    if target_mode == crate::panels::timeline_layer_graph::GraphTargetMode::Layer {
        if let (Some(lid), Some(ch)) = (layer_active, layer_channel) {
            match ch {
                crate::panels::timeline_layer_graph::LayerGraphChannel::Motion(mch) => {
                    run_timeline_cmd(
                        app,
                        ctx,
                        "animation.motion.insertKey",
                        json!({
                            "layer": lid.0,
                            "channel": mch.id(),
                            "frame": cur,
                            "defaultInterp": crate::panels::timeline_layer_graph::motion_interp_json_val(default_tangent),
                        }),
                        true,
                    );
                }
                crate::panels::timeline_layer_graph::LayerGraphChannel::Puppet { pin_id, ch: pch } => {
                    let (def, lo, hi) = pch.bounds();
                    let val = app
                        .session
                        .active()
                        .and_then(|st| st.doc.layer(lid))
                        .and_then(|l| l.anim_puppet.as_deref())
                        .and_then(|p| p.pin(pin_id))
                        .map_or(def, |pin| pch.track(pin).eval_at(cur as usize, def, lo, hi));
                    run_timeline_cmd(
                        app,
                        ctx,
                        "animation.puppet.setKey",
                        json!({
                            "layer": lid.0,
                            "pinId": pin_id.0,
                            "frame": cur,
                            pch.id(): val,
                            "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(default_tangent),
                        }),
                        true,
                    );
                }
            }
        }
        return;
    }
    let Some(cid) = cam_id else { return };
    if let Some(fx_ch) = fx_channel {
        run_timeline_cmd(
            app,
            ctx,
            "animation.camera.fx.insertKey",
            json!({
                "cameraId": cid,
                "channel": fx_ch.id(),
                "frame": cur,
                "defaultInterp": crate::panels::timeline_camera::camera_interp_json(default_tangent),
            }),
            true,
        );
    } else {
        run_timeline_cmd(
            app,
            ctx,
            "animation.camera.insertChannelKey",
            json!({
                "cameraId": cid,
                "channel": active_channel.channel_id_str(),
                "frame": cur,
                "defaultInterp": crate::panels::timeline_camera::camera_interp_json(default_tangent),
            }),
            true,
        );
    }
}

pub(crate) fn dispatch_timeline_select_all(app: &mut PhotocraftApp, ctx: &egui::Context, all_tracks: bool) -> bool {
    use crate::timeline_ui::{TimelineFilterTab, TimelineSelection};
    let Some(st) = app.session.active() else { return false };
    let Some(tl) = st.doc.timeline.as_ref() else { return false };
    let over_aud_studio = pointer_over_audio_studio(app, ctx);
    let hover_aud_track = ctx.input(|i| i.pointer.hover_pos()).and_then(|pos| app.ui.timeline.audio_track_at(pos));

    if camera_graph_has_focus(app, ctx) {
        let doc_clone = st.doc.clone();
        let cam_opt = crate::canvas::camera_overlay::active_camera_for_edit(&doc_clone)
            .or_else(|| doc_clone.timeline.as_ref().and_then(|t| t.camera.as_ref()));
        crate::panels::timeline_camera_graph::select_all_visible_graph_keys(
            Some(&doc_clone),
            cam_opt,
            &mut app.ui.timeline.camera_graph,
            &mut app.ui.timeline.selection,
        );
        return true;
    }
    if matches!(app.ui.timeline.selection, TimelineSelection::Camera(_)) {
        if let Some(cam) = crate::canvas::camera_overlay::active_camera_for_edit(&st.doc).or(tl.camera.as_ref()) {
            let tframes = cam.all_transform_key_frames();
            if !tframes.is_empty() {
                app.ui.timeline.selection = TimelineSelection::Camera(tframes.into_iter().map(|f| f as usize).collect());
            }
        }
        return true;
    }
    if over_aud_studio
        || hover_aud_track.is_some()
        || app.ui.timeline.filter_tab == TimelineFilterTab::Audio
        || matches!(app.ui.timeline.selection, TimelineSelection::Audio { .. })
    {
        if let Some(audio) = st.doc.audio.as_ref() {
            let clips: Vec<_> = if all_tracks {
                audio.tracks.iter().filter(|t| t.visible).flat_map(|t| t.clips.iter().map(|c| c.id)).collect()
            } else {
                let target_tid = hover_aud_track.or_else(|| {
                    let sel = app.ui.timeline.selection.selected_audio_clips();
                    sel.first().and_then(|cid| audio.tracks.iter().find(|t| t.clips.iter().any(|c| c.id == *cid)).map(|t| t.id))
                }).or_else(|| audio.tracks.iter().find(|t| t.visible && !t.clips.is_empty()).map(|t| t.id));
                target_tid
                    .and_then(|tid| audio.tracks.iter().find(|t| t.id == tid && t.visible))
                    .map(|t| t.clips.iter().map(|c| c.id).collect())
                    .unwrap_or_default()
            };
            if !clips.is_empty() {
                app.ui.timeline.selection.set_audio_clips(clips, 0, tl.duration.saturating_sub(1));
            }
        }
        return true;
    }
    let max_f = tl.duration.saturating_sub(1);
    let layers: Vec<_> = if all_tracks {
        st.doc
            .walk()
            .into_iter()
            .filter_map(|(_, _, l)| {
                (l.visible && (l.video.is_some() || crate::panels::timeline_ui::layer_is_keyframed_non_video(l))).then_some(l.id)
            })
            .collect()
    } else {
        let preferred = match &app.ui.timeline.selection {
            TimelineSelection::Drawing(map) if map.len() == 1 => map.keys().next().copied(),
            _ => None,
        };
        preferred.or(st.active_layer).into_iter().collect()
    };
    if !layers.is_empty() {
        app.ui.timeline.selection.set_drawing_range(&layers, 0, max_f);
    }
    true
}

/// PR #13: Routes Ctrl+C / Ctrl+X / Ctrl+V / Ctrl+Shift+V / Delete contextually from TimelineSelection.
fn try_dispatch_timeline_shortcut(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str, shift: bool) -> bool {
    if !matches!(id, "edit.copy" | "edit.cut" | "edit.paste" | "edit.pasteSpecial.pasteInPlace" | "edit.clear" | "select.all") {
        return false;
    }
    if !timeline_has_focus(app, ctx) {
        return false;
    }
    use crate::timeline_ui::{TimelineFilterTab, TimelineSelection};
    let in_cam_graph = camera_graph_has_focus(app, ctx);
    let over_aud_studio = pointer_over_audio_studio(app, ctx);
    let over_aud_track = ctx
        .input(|i| i.pointer.hover_pos())
        .and_then(|pos| app.ui.timeline.audio_track_at(pos))
        .is_some();

    if id == "select.all" {
        return dispatch_timeline_select_all(app, ctx, false);
    }
    if in_cam_graph && !matches!(app.ui.timeline.selection, TimelineSelection::Audio { .. }) {
        let frames: Vec<usize> = app
            .ui
            .timeline
            .selection
            .camera_frames()
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        return dispatch_camera_timeline_shortcut(app, ctx, id, &frames);
    }
    if id == "edit.clear" && !in_cam_graph && app.ui.timeline.selected_audio_vol_point.is_some() {
        return dispatch_audio_timeline_shortcut(app, ctx, id, shift);
    }
    match app.ui.timeline.selection.clone() {
        TimelineSelection::Audio { .. } => dispatch_audio_timeline_shortcut(app, ctx, id, shift),
        TimelineSelection::Camera(frames) => {
            let list: Vec<usize> = frames.into_iter().collect();
            dispatch_camera_timeline_shortcut(app, ctx, id, &list)
        }
        TimelineSelection::None
            if (over_aud_studio
                || over_aud_track
                || app.ui.timeline.filter_tab == TimelineFilterTab::Audio
                || (app.ui.timeline.audio_slip_open && app.session.frame_clipboard.is_none()))
                && matches!(id, "edit.paste" | "edit.pasteSpecial.pasteInPlace")
                && app.session.audio_clipboard.as_ref().is_some_and(|c| !c.entries.is_empty()) =>
        {
            dispatch_audio_timeline_shortcut(app, ctx, id, shift)
        }
        TimelineSelection::None
            if (in_cam_graph || app.ui.timeline.filter_tab == TimelineFilterTab::CameraGraph)
                && matches!(id, "edit.paste" | "edit.pasteSpecial.pasteInPlace")
                && app.session.camera_clipboard.as_ref().is_some_and(|c| !c.is_empty()) =>
        {
            dispatch_camera_timeline_shortcut(app, ctx, id, &[])
        }
        TimelineSelection::Drawing(_) | TimelineSelection::None => {
            let Some(st) = app.session.active() else { return false };
            let active_is_anim = st.active_layer.and_then(|lid| st.doc.layer(lid)).is_some_and(|l| l.video.is_some());
            if matches!(app.ui.timeline.selection, TimelineSelection::None) && !active_is_anim {
                return false;
            }
            let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current);
            let active_layer = st.active_layer;
            let targets = crate::timeline_ui::selection_targets_value(&app.ui.timeline.selection, active_layer, cur);
            match id {
                "edit.copy" => run_timeline_cmd(app, ctx, "animation.cel.copy", json!({ "targets": targets }), false),
                "edit.cut" => run_timeline_cmd(app, ctx, "animation.cel.cut", json!({ "targets": targets }), true),
                "edit.paste" => run_timeline_cmd(app, ctx, "animation.cel.paste", json!({ "at": cur, "mode": "insert" }), true),
                "edit.pasteSpecial.pasteInPlace" => {
                    run_timeline_cmd(app, ctx, "animation.cel.paste", json!({ "at": cur, "mode": "replace" }), true);
                }
                "edit.clear" => {
                    if shift {
                        let linked = app.ui.timeline.link_tracks;
                        run_timeline_cmd(app, ctx, "animation.frame.delete", json!({ "targets": targets, "linked": linked }), true);
                    } else {
                        run_timeline_cmd(app, ctx, "animation.deleteCel", json!({ "targets": targets }), true);
                    }
                }
                _ => return false,
            }
            true
        }
    }
}

/// Clear's key (Delete / Backspace) with nothing selected deletes the selected layers, of any
/// kind, as in Photoshop (#1077): Edit › Clear only clears pixel layers, so on an adjustment, fill,
/// type or shape layer the key did nothing. A selection, a single channel or Quick Mask keeps Clear.
/// With the active layer's mask targeted the key edits the mask, never the layer's pixels: a
/// selection is filled with the background colour in the mask (Photoshop's Delete on a mask), and
/// with no selection the mask itself is deleted, as Layer › Layer Mask › Delete, unless several
/// layers are selected: then they are deleted.
pub(crate) fn delete_key_command(app: &PhotocraftApp, id: String) -> String {
    if id != "edit.clear" {
        return id;
    }
    let Some(st) = app.session.active() else { return id };
    // A targeted filter mask (FILE-215-3) takes a selection's Delete as a layer mask does: the
    // selection fills with the background colour there. With no selection Photoshop deletes the
    // layer, as below.
    if app.filter_mask_targeted() && st.doc.selection.is_some() {
        return "edit.fillBackground".into();
    }
    let composite = st.channel_view.target == photocraft_engine::channel_cmds::ChannelTarget::Composite && st.doc.quick_mask.is_none();
    let has_mask = st.active_layer.and_then(|l| st.doc.layer(l)).is_some_and(|l| l.mask.is_some());
    let colors_off = st.channel_view.visible_colors(photocraft_engine::channel_cmds::color_count(&st.doc)) == 0;
    let alpha_on = (0..st.doc.channels.len()).any(|i| st.channel_view.alpha_shown(i));
    let solo_mask = colors_off && has_mask && !alpha_on && st.doc.quick_mask.is_none();
    let layer_mask = st.channel_view.target == photocraft_engine::channel_cmds::ChannelTarget::LayerMask;
    let mask = (app.ui.mask_target || solo_mask || layer_mask) && has_mask;
    // Several selected layers outrank the active one's targeted mask (#4025): a new adjustment
    // layer targets its mask, so the first press used to delete only that mask.
    let several = st.selected_layers().len() > 1;
    if mask && (composite || layer_mask) && !(several && composite && st.doc.selection.is_none()) {
        let cmd = if st.doc.selection.is_some() { "edit.fillBackground" } else { "layer.layerMask.delete" };
        return cmd.into();
    }
    if st.doc.selection.is_some() || !composite {
        return id;
    }
    "layer.delete".into()
}

/// Create Clipping Mask's key (⌥⌘G) releases when there is nothing left to clip, as in Photoshop,
/// whose Layer menu has one item that reads Create or Release Clipping Mask with the same
/// shortcut: pressing it again takes the clip off. That is when the layers Create Clipping Mask
/// would clip are all clipped already: the selected layer, or with several selected, every one
/// above the lowest.
pub(crate) fn clip_key_releases(app: &PhotocraftApp) -> bool {
    let Some(st) = app.session.active() else { return false };
    let selected = st.selected_layers();
    let clips = match selected.as_slice() {
        [] => return false,
        [one] => std::slice::from_ref(one),
        [_lowest, above @ ..] => above,
    };
    clips.iter().all(|id| st.doc.layer(*id).is_some_and(|l| l.clipped))
}

fn clip_key_command(app: &PhotocraftApp, id: String) -> String {
    if id == "layer.createClippingMask" && clip_key_releases(app) { "layer.releaseClippingMask".into() } else { id }
}

/// Why `id` can't run now (the engine's reason when it has one).
pub fn disabled_reason(app: &PhotocraftApp, id: &str) -> String {
    photocraft_engine::commands::find(id).and_then(|_| app.session.disabled_reason_with(id, &app.with_mask_target(id, serde_json::Value::Null))).unwrap_or_else(
        || match id {
            "tools.decreaseBrushHardness" | "tools.increaseBrushHardness" => "the current tool has no brush tip".into(),
            _ if app.session.active().is_none() => "no document open".into(),
            _ => "not available in the current state".into(),
        },
    )
}

fn label(id: &str) -> String {
    crate::menu_catalog::CATALOG
        .iter()
        .find(|c| c.3 == id)
        .map(|c| c.1)
        .or_else(|| crate::menus::UI_COMMANDS.iter().find(|c| c.0 == id).map(|c| c.1))
        .or_else(|| photocraft_engine::commands::find(id).map(|c| c.label))
        .or_else(|| crate::tool_shortcuts::tool(id).map(|tool| tool.label()))
        .unwrap_or(id)
        .trim_end_matches('…')
        .to_string()
}

/// Run a shortcut's command like its menu item (dialogs included), or say why it can't run.
pub fn dispatch(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str) {
    dispatch_as(app, ctx, id, false);
}

/// [`dispatch`]; with `last`, an adjustment dialog opens at its last confirmed settings.
fn dispatch_as(app: &mut PhotocraftApp, ctx: &egui::Context, id: &str, last: bool) {
    let action = id.strip_prefix(crate::actions::SHORTCUT_PREFIX);
    let command_id = if action.is_some() { "actions.play" } else { id };
    let outcome = if !crate::menus::is_enabled(app, command_id) {
        let why = disabled_reason(app, command_id);
        let template = "{label} is not available: {reason}";
        app.ui.status = crate::i18n::fmt(tl!(template), &[("label", crate::i18n::tr_id(crate::i18n::current(), id, &label(id))), ("reason", tl!(&why))]);
        app.ui.status_error = true;
        Outcome::Disabled(why)
    } else if ctx.data(|d| d.get_temp::<bool>(dry_run_id())).unwrap_or(false) {
        Outcome::Ran
    } else {
        let r = if let Some(name) = action {
            // Use the normal command path: synthetic input and every nested action
            // step must still pass the automation authorizer.
            crate::menus::invoke(app, ctx, "actions.play", json!({"action": name})).and_then(|v| {
                crate::actions::report_play(app, &v);
                if v.get("failed").is_some_and(|f| f.is_object()) { Err(app.ui.status.clone()) } else { Ok(v) }
            })
        } else if crate::adjust_dialog::has_dialog(id) {
            if last {
                crate::adjust_dialog::open_last(app, id);
            } else {
                crate::adjust_dialog::open(app, id);
            }
            Ok(serde_json::Value::Null)
        } else {
            crate::menus::invoke(app, ctx, id, json!({}))
        };
        match r {
            Ok(val) => {
                if matches!(
                    id,
                    "timeline.previousFrame"
                        | "timeline.nextFrame"
                        | "animation.previousDrawing"
                        | "animation.nextDrawing"
                        | "animation.audio.prevMarker"
                        | "animation.audio.nextMarker"
                        | "animation.camera.prevKey"
                        | "animation.camera.nextKey"
                ) {
                    app.ui.timeline.playing = false;
                    app.audio_player.stop();
                    if app.ui.timeline.audio_scrub_enabled
                        && let Some(st) = app.session.active()
                        && let (Some(audio), Some(t)) = (st.doc.audio.as_ref(), st.doc.timeline.as_ref())
                    {
                        let _ = app.audio_player.play_scrub_frame(
                            audio,
                            t,
                            t.current,
                            crate::panels::timeline_audio::ScrubOptions {
                                exact_frame: app.ui.timeline.audio_scrub_exact_frame,
                                window_ms: app.ui.timeline.audio_scrub_window_ms,
                                volume: app.ui.timeline.audio_scrub_volume,
                                is_drag: false,
                                mute_backward_drag: app.ui.timeline.audio_scrub_mute_backward,
                            },
                        );
                    }
                } else if id == "animation.audio.addMarker" {
                    app.ui.timeline.playing = false;
                    app.audio_player.stop();
                    if let Some(mid) = val.get("markerId").and_then(serde_json::Value::as_u64)
                        && let Some(st) = app.session.active()
                        && let Some(marker) = st.doc.audio.as_ref().and_then(|a| a.markers.iter().find(|m| m.id.0 == mid))
                    {
                        app.ui.timeline.marker_editor = Some(crate::panels::timeline_audio::MarkerEditorState::from_marker(marker));
                    }
                }
                Outcome::Ran
            }
            Err(e) => {
                app.ui.status = e.clone();
                app.ui.status_error = true;
                Outcome::Failed(e)
            }
        }
    };
    ctx.data_mut(|d| {
        let log = d.get_temp_mut_or_default::<Vec<(String, Outcome)>>(log_id());
        if log.len() >= 64 {
            log.remove(0);
        }
        log.push((id.to_string(), outcome));
    });
}

#[cfg(test)]
mod tests;
