# PhotoCraft — Session Entry & Hard Guardrails

## 1\. Context Loading (Minimal Token Budget)

1. Start every session by reading `plan/split_out/00_INDEX.md` **ONLY**.  
2. **Do NOT preload any other file** until you decide what work is needed:  
   - **Read-only diagnosis / debugging questions:** Go straight to the real `.rs` files referenced in the user's prompt. Do NOT open extra rule files.  
   - **When implementing code edits:** Open ONLY the matching files from `plan/split_out/00_INDEX.md` (`01`, `02`, `04`; plus `06` when editing UI/Audio/Timeline; plus `05` ONLY if touching `crates/engine`; plus `03` ONLY if adding modules/crates or changing dependencies).  
3. Treat the current codebase as the single source of truth — never assume legacy behavior or old stage checklists.  
4. When locating files or symbols, check `plan/split_out/REPO_TREE.txt` or `plan/code_index/<crate>.txt` first (if present) instead of scanning full `.rs` files.

## 2\. Hard Ban on Slow Tests & Strict Command Budget

- `Cargo.toml` sets `[profile.test]` to `optimized`; running `cargo test` links thousands of tests and takes 5–30+ minutes per run.  
- **Finish ALL code edits first** before running any check (never alternate edit \-\> check \-\> edit).  
- **NEVER** run `cargo test`, `panic_hunt`, `parity`, or `cargo xtask wasm` during normal edits unless the user **explicitly** requests the Full Final Gate.  
- **AVOID touching `crates/doc`** unless explicitly required (recompiles 8+ downstream crates).  
- After finishing all edits, run **ONLY** this Fast Sanity Gate (\~60–120s, zero `.exe` linking) on **modified crates only**:

```
$env:CARGO_HOME="D:\Rust\cargo"; $env:RUSTUP_HOME="D:\Rust\rustup"; $env:PATH="D:\Rust\cargo\bin;$env:PATH"
cargo clippy -p <ONLY_MODIFIED_CRATES> --lib --tests -- -D warnings
cargo xtask layers
cargo xtask panel-commands
```

- **HARD STOP (Command & Time Budget):** Maximum 4 `cargo clippy` runs per task, maximum 5 files read to investigate a failure, and a 6-minute ceiling. If a failure is indirect, still fails after run \#4, or exceeds 6 minutes, **STOP IMMEDIATELY**, show the verbatim error to the user, and wait. Never run shell polling loops.  
- **Targeted Re-Run Rule (when `cargo test` is explicitly requested):** Re-run ONLY the exact failing test by name (`cargo test -p <crate> --lib <exact_test_name>`).

## 3\. Environment & Workspace Non-Negotiables

- Work strictly inside `d:\photocraft-main`.  
- **NEVER** use `D:\Rust\.cargo` or `D:\Rust\.rustup` (wrong toolchain; invalidates cache).  
- **NEVER** delete or clean `target/` and **NEVER** run `cargo build` / `cargo build --release` (the user builds `PhotoCraft.exe` manually).  
- **NEVER** run any `git` command (`git` is managed manually by the user).  
- **NEVER** invoke `python`, `python3`, `py`, or `rg` (unavailable on this machine); use PowerShell built-ins (`Select-String`, `TcpClient`, `ConvertTo-Json`).

## 4\. Recording New Pitfalls & Delivery Discipline

- **NEVER** create new `.md` files or checklists. If an edit reveals a new non-obvious trap, append a concise 2–3 line technical rule only to `04_rules_guardrails_tests_clippy.md`, `06_egui_and_photocraft_gotchas.md` (compiler/clippy/UI/audio traps), or `05_rules_engine_invariants.md` (engine invariants).  
- **NEVER** mark any feature or fix as "completed" until the user manually verifies it on `PhotoCraft.exe`.  
- Respond to the user in Arabic unless asked otherwise.