# PhotoCraft Engineering Reference — Routing Index (`plan/split_out`)

## Loading Rules
- Read ONLY the files whose `Read when` condition matches the active task.
- Do NOT preload unrelated stage specs, code maps, or `Archive` files.
- Manual verification checklists and gate logs are stored separately in `plan/pending/00_INDEX.md` — open ONLY when verifying or fixing a manual test failure.

| Tier | File | ~Tokens | Read when |
| :--- | :--- | ---: | :--- |
| Rules | `01_rules_toolchain_workspace.md` | ~1347 | Every coding session: Rust toolchain env vars (`D:\Rust`), workspace boundaries, and project header. |
| Rules | `02_rules_delivery_protocol.md` | ~1602 | Before coding or delivering a batch/fix: sequential delivery protocol and fast-gate obligations. |
| Rules | `03_rules_rust_architecture.md` | ~2639 | Before modifying any Rust crate: strict Rust-only rules, `cargo xtask layers`, and crate boundaries. |
| Rules | `04_rules_guardrails_tests_clippy.md` | ~2411 | Before editing UI/tools/tests: `egui_kittest`, `clippy -D warnings`, and protected Photoshop/vector tests. |
| Rules | `05_rules_engine_invariants.md` | ~579 | Before touching `crates/engine` or timeline/session execution: 5 critical invariants (never break). |
| Rules | `06_bottlenecks_and_fixes.md` | ~2698 | When touching rendering (CPU/GPU onion skin), performance, or known engine/UI bottlenecks. |
| Status | `07_status_current_checkpoint.md` | ~1210 | Start of session to check current project checkpoint and remaining manual verification scope. |
| Code Map | `08_codemap_video_frame_structs.md` | ~1784 | When reading or editing `crates/doc/src/video.rs` or `crates/doc/src/frame_at.rs` data structs. |
| Code Map | `09_codemap_limits_mirror_helpers.md` | ~1207 | When using numeric limits, `Mirror` (`store`/`sync`), or existing engine import/color/clipboard helpers. |
| Code Map | `10_codemap_engine_commands.md` | ~483 | Before adding, invoking, or auditing engine commands (`animation.*`, etc. — never rename). |
| Stage 1A | `11_stage_1a_1_timeline_scrubbing_t1.md` | ~3370 | Only for Stage 1A / `T.1`: flexible timeline, unified auto-expanding frame strip, scrubbing, jump, step. |
| Stage 1A | `12_stage_1a_2_timing_cels_hold_d1_d2.md` | ~3705 | Only for Stage 1A / `D.1`–`D.2`: `New Cel`, `Reduce`, `Step`, `H/R/Eraser/Trash`, `Key/Breakdown/InBetween`, `Hold` drag. |
| Stage 1A | `13_stage_1a_3_clipboard_ranges_import_e1_e4.md` | ~2599 | Only for Stage 1A / `E.1`–`E.4`: frame clipboard, multi-select, context menu, `Range Move/Reverse/Cycle`, image sequence import. |
| Stage 1B | `14_stage_1b_onion_skin_shift_trace.md` | ~2112 | Only for Stage 1B / `G.1`–`G.2`: `Light Table (Onion Skin)` opacity bars and `Shift & Trace` (`Out-of-Pegs`). |
| Stage 1C | `15_stage_1c_multilayer_stack_link_tracks.md` | ~2897 | Only for Stage 1C / `T.2`–`T.4`: hybrid single-row + on-demand multi-track stack view, frame popover, `Link Tracks`. |
| Stage 2A | `16_stage_2a_playback_cache_playblast_audio.md` | ~1166 | Only for Stage 2A / `H.1`–`H.3`: playback cache, `file.export.playblast`, audio track & audio scrubbing. |
| Stage 2B | `17_stage_2b_layer_folders_2d_camera.md` | ~384 | Only for Stage 2B / `F.1`–`F.2`: timeline layer folders and 2D camera track. |
| Stage 3A | `18_stage_3a_cleanup_coloring_motion_guides.md` | ~1324 | Only for Stage 3A / `I.2`–`I.5`: one-click clean-up mode, coloring suite, motion/silhouette/gap guides, `Hold-to-Flip`. |
| Stage 3B | `19_stage_3b_ai_blueprint_lipsync_impact.md` | ~625 | Only for Stage 3B / `I.1`, `I.6`: offline AI motion blueprint, lip/limb expression bank, `Rhubarb` auto lip-sync, impact frames. |
| Testing | `20_testing_fast_gate_live_control.md` | ~1465 | When running `Fast Sanity Gate`, `Final Gate`, or live `--control` verification on `photocraft.exe`. |
| Archive | `21_archive_completed_work.md` | ~1761 | Cold Archive — DO NOT preload. Open ONLY for historical reference or regressions in closed Goals/Cycles B–C. |
