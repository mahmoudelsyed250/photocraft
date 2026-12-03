# PhotoCraft — Lean Engineering Index (`plan/split_out`)

## Core Operating Principle
- **Code is the single source of truth.** Always inspect the real `.rs` files named in the prompt directly — never assume legacy Stage specs or old behavior.
- **Read-only diagnosis / Q&A:** Do NOT open any rule files below unless you are about to edit code or run checks.
- **Before editing code:** Open ONLY the specific rule files below whose `Read when` condition applies to your planned edit.
- When searching for files or symbols, check `plan/split_out/REPO_TREE.txt` or `plan/code_index/<crate>.txt` first if present.

## Active Rule Files (6 files only)
- `01_rules_toolchain_workspace.md` — Read when running Cargo/PowerShell commands: `D:\Rust\cargo` & `D:\Rust\rustup` env vars and workspace boundaries.
- `02_rules_delivery_protocol.md` — Read before implementing edits: plan-first delivery protocol and Fast Sanity Gate rules.
- `03_rules_rust_architecture.md` — Read ONLY when adding modules/crates or changing crate dependencies (`cargo xtask layers`).
- `04_rules_guardrails_tests_clippy.md` — Read before editing UI/tools/tests: `clippy -D warnings`, `egui 0.37`, `craft_ui::ComboBox`, protected tests.
- `05_rules_engine_invariants.md` — Read ONLY when modifying `crates/engine` or timeline/history logic (5 core invariants).
- `20_testing_fast_gate_live_control.md` — Read ONLY when running `Fast Sanity Gate`, `Final Gate`, or live `--control` checks.