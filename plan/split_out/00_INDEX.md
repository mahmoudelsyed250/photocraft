# PhotoCraft — Lean Engineering Index (`plan/split_out`)

## Core Operating Principle

- **Code is the single source of truth.** Always inspect the real `.rs` files named in the prompt directly — never assume legacy Stage specs or old behavior.  
- **Read-only diagnosis / Q\&A:** Do NOT open any rule files below unless you are about to edit code or run checks.  
- **Before editing code:** Open ONLY the specific rule files below whose `Read when` condition applies to your planned edit.  
- When searching for files or symbols, check `plan/split_out/REPO_TREE.txt` or `plan/code_index/<crate>.txt` first if present.

## Active Rule Files (7 files)

- `01_rules_toolchain_workspace.md` — Read when running Cargo/PowerShell commands: `D:\Rust\cargo` & `D:\Rust\rustup` env vars, workspace boundaries, and bans on `git` / `cargo build`.  
- `02_rules_delivery_protocol.md` — Read before implementing edits: plan-first delivery protocol, Fast Sanity Gate rules, and 4-minute hard stop.  
- `03_rules_rust_architecture.md` — Read ONLY when adding modules/crates or changing crate dependencies (`cargo xtask layers`).  
- `04_rules_guardrails_tests_clippy.md` — Read before editing UI/tools/tests: `clippy -D warnings`, `egui 0.37`, `craft_ui::ComboBox`, protected tests.  
- `05_rules_engine_invariants.md` — Read ONLY when modifying `crates/engine` or timeline/history logic (5 core invariants).  
- `06_egui_and_photocraft_gotchas.md` — Read before editing UI/Audio/Timeline: verified `egui 0.37` (`zoom_delta`, `smooth_scroll_delta.x`, `clamped_offset()`), `xtask`, and WASAPI/Audio Studio traps.  
- `20_testing_fast_gate_live_control.md` — Read ONLY when running `Fast Sanity Gate`, `Final Gate`, or live `--control` checks.