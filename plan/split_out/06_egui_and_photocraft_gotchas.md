# 06 — PhotoCraft & egui 0.37 Gotchas Checklist (`plan/split_out/06_egui_and_photocraft_gotchas.md`)

> Companion reference to `04_rules_guardrails_tests_clippy.md` and `05_rules_engine_invariants.md`. Audit against these verified traps **before** writing any UI, Audio, or Timeline code.

## 1\. egui 0.37 Input, Scroll & Widget Traps

1. **`ScrollAreaOutput::state.offset` is private:** ALWAYS call the method `sa.state.clamped_offset()` (with parentheses).  
2. **`Ctrl + Wheel` (Zoom):** `egui` intercepts `Ctrl + Wheel`, converts it into `i.zoom_delta()` (`!= 1.0`), and **zeroes out `smooth_scroll_delta`**. Never read `smooth_scroll_delta.y` when checking `Ctrl + Wheel`.  
3. **`Shift + Wheel` (Horizontal Scroll):** `egui` automatically swaps vertical wheel motion into **`smooth_scroll_delta.x`** (not `.y`). Read `wheel.x` when `Shift` is held.  
4. **Scroll API:** Always use `smooth_scroll_delta` (never `raw_scroll_delta`).  
5. **IDs, Widgets & Icons:**  
   - Always use `egui::Id::unique(...)` (never `Id::new(...)`).  
   - Always use `craft_ui::ComboBox` (never `egui::ComboBox`).  
   - Give every button in the same window a unique `WidgetInfo::labeled(...)` name.  
   - Zero non-ASCII / Unicode symbols in UI strings; use ASCII via `tl!(...)` \+ verified SVG icon names from `crates/ui-egui/src/icon_data.rs` (e.g., `"square"` for Stop, NOT `"stop"`).

## 2\. Clippy, Architecture & `xtask` Guardrails

1. **`clippy::cognitive_complexity = "deny"` (cap 30, target `< 20`):** Keep every UI/logic function short (20–50 lines) and extract helpers early.  
2. **`cargo xtask panel-commands`:** NEVER call `app.run(...)` or mutate document/session inside `.clicked()`, `.changed()`, or `.dragged()` closures. Collect intents into a `*Collect` struct and dispatch `app.run(...)` **after** UI closures finish. Keep UI helpers returning `()`.  
3. **`cargo xtask layers`:** Respect crate boundaries; never import higher-level crates into lower ones.  
4. **Forbidden in production code:** `unwrap()`, `expect()`, `panic!()`, `unreachable!()`, `todo!()`, `unimplemented!()`, `unsafe`.  
5. **Clippy idioms:** Use `.is_multiple_of(n)` instead of `% n == 0`; use `(a..b).contains(&x)` instead of `x >= a && x < b`.  
6. **Theme tokens:** Pull all UI colors/borders/radii from `theme::Tokens` (`Tokens::get(ctx)`), never hardcoded RGB (except user/track colors).  
7. **Red line:** Avoid touching `crates/doc` unless explicitly required.
8. **Rust 1.99 & docking pitfalls:** Use let-chains (`if cond && let Some(x) = opt`) to avoid `clippy::collapsible_if`, audit unused variables/params and distinguish `StripActions` vs `TimelineFrameCollect` before running `clippy`, and always pass `.with_id(next_unique_id)` with `Floating::single(...)`.
9. **Rust 1.99 Clippy idioms & `jobs::run` closures:** Use `.clamp(lo, hi)` (not `.max(lo).min(hi)`), `map.contains_key(&k)` (not `.get(&k).is_some()`), group >7 params or complex return tuples into structs (`type_complexity` / `too_many_arguments`), and clone non-`Copy` structs before moving into both `work` and `apply` closures of `jobs::run`.

## 3\. Audio, Timeline & Multi-Panel Traps

1. **`AudioAssetId` collision on reopened docs:** Static ID counters reset on app restart; always ensure uniqueness against existing `audio.assets` (`ensure_unique_asset_id`).  
2. **WASAPI real-time audio thread:** Never block on a mutex or fill silence on `TryLockError::WouldBlock` in the audio callback. Keep `AudioStreamState` owned exclusively by the audio thread and drain `Mutex<Vec<AudioCmd>>` via `try_lock`.  
3. **Separate panel track rects:** Never share a single `audio_track_rects` Vec between Timeline and Audio Studio (they overwrite each other when both are open). Store `audio_studio_track_rects` separately and search both in `audio_track_at(pos)`.  
4. **Long-timeline zoom (seconds to hours):** Never hard-clamp DAW/Audio Studio zoom at `4.0 px/frame` or loop `for f in first..=last` for every grid line/ruler cell when zoomed out. Use **logarithmic zoom** \+ **Adaptive Timecode LOD** (individual frames when zoomed in, seconds/minutes/hours when zoomed out).  
5. **Multi-track Playhead ergonomics:** Keep the vertical Playhead draggable across all tracks and support empty-lane click/drag scrubbing across all audio views (`SingleRow`, `All/Stack`, `Audio Studio`).  
6. **Shortcuts in secondary panels (`Audio Studio` / `Camera Studio`):** Verify `panel_docking::checked`, `pointer_over_*`, and `shortcuts.rs` before assuming keyboard shortcuts reach docked/floating panels.

## 4\. Local Execution Rules (Consistent with `AGENTS.md`)

- Inspect real `.rs` files in `d:\photocraft-main` (checking `plan/split_out/REPO_TREE.txt` or `plan/code_index/<crate>.txt` first if present).  
- Run **ONLY** the Fast Sanity Gate (`cargo clippy -p <ONLY_MODIFIED_CRATES> --lib --tests -- -D warnings`, `cargo xtask layers`, `cargo xtask panel-commands`) with the `D:\Rust\cargo` / `D:\Rust\rustup` env vars.  
- **NEVER** run `git`, `cargo build`, or `cargo build --release` (the user builds `PhotoCraft.exe` and runs Git manually).