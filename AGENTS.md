# PhotoCraft — Session Entry & Hard Guardrails

## 1. Context Loading (Strict Token Budget)
1. Start every session by reading `plan/split_out/00_INDEX.md` first.
2. Follow its `Read when` column strictly and open ONLY the files needed for the current task:
   - Before editing any code: read `plan/split_out/01_rules_toolchain_workspace.md`, `plan/split_out/02_rules_delivery_protocol.md`, and `plan/split_out/04_rules_guardrails_tests_clippy.md`.
   - If modifying `crates/engine` or timeline/history logic: also read `plan/split_out/05_rules_engine_invariants.md`.
   - If adding modules/crates or changing crate dependencies: also read `plan/split_out/03_rules_rust_architecture.md`.
   - Open ONLY the single stage or code-map file that directly matches the current task.
3. For manual test verification or debugging a failed manual test, consult `plan/pending/00_INDEX.md` and open ONLY the matching stage checklist.
4. When locating files or symbols outside the documented animation specs, check `plan/split_out/REPO_TREE.txt` or `plan/code_index/<crate>.txt` first instead of scanning full `.rs` files.

## 2. Hard Ban on Slow Tests & Strict Command Budget
- `Cargo.toml` sets `[profile.test]` to `optimized`; running `cargo test` links thousands of tests and takes 5–30+ minutes per run.
- **Finish ALL code edits first** before running any check (never alternate edit → check → edit).
- **NEVER** run `cargo test`, `panic_hunt`, `parity`, or `cargo xtask wasm` during normal edits or feature work unless the user **explicitly** requests the Full Final Gate.
- **AVOID touching `crates/doc`** unless the task explicitly requires it (recompiles 8+ downstream crates).
- After finishing all edits, run **ONLY** this Fast Sanity Gate (~60–120s, zero `.exe` linking) on **modified crates only**:

    $env:CARGO_HOME="D:\Rust\cargo"; $env:RUSTUP_HOME="D:\Rust\rustup"; $env:PATH="D:\Rust\cargo\bin;$env:PATH"
    cargo clippy -p <ONLY_MODIFIED_CRATES> --lib --tests -- -D warnings
    cargo xtask layers
    cargo xtask panel-commands

- **HARD STOP (Command & Time Budget):** Maximum **2 `cargo clippy` runs** per task (1 initial check + 1 after a direct fix), maximum **3 files read** to investigate a failure, and a **4-minute** ceiling. If a failure is indirect, still fails after run #2, or exceeds 4 minutes, **STOP IMMEDIATELY**, show the verbatim error to the user, and wait. Never run shell polling loops.
- **Targeted Re-Run Rule (when `cargo test` is explicitly requested):** If a test fails, re-run **ONLY** the exact failing test by name (`cargo test -p <crate> --lib <exact_test_name>`) while fixing it. Once it passes, do **NOT** re-run already-passing suites if the fix was isolated; only if shared production code changed, re-run the single affected module once.

## 3. Environment & Workspace Non-Negotiables
- Work strictly inside `d:\photocraft-main`.
- **NEVER** use `D:\Rust\.cargo` or `D:\Rust\.rustup` (wrong toolchain; invalidates cache).
- **NEVER** delete or clean `target/` (~9.5 GB prebuilt cache) and **NEVER** run `cargo build --release` (the user builds `PhotoCraft.exe` manually).
- **NEVER** run any `git` command (`git` is managed manually by the user).
- **NEVER** invoke `python`, `python3`, `py`, or `rg` (unavailable / Microsoft Store stub on this machine); use PowerShell built-ins (`Select-String`, `TcpClient`, `ConvertTo-Json`).

## 4. Recording New Pitfalls & Delivery Discipline
- **NEVER create a new `.md` file for pitfalls.** If a check or edit reveals a new non-obvious trap, append a concise **2–3 line technical rule** (no conversational prose) directly to the matching file in `plan/split_out/`:
  - Compiler, `clippy`, `egui`, or test traps → `04_rules_guardrails_tests_clippy.md`
  - Engine invariants → `05_rules_engine_invariants.md`
  - Performance or architectural bottlenecks → `06_bottlenecks_and_fixes.md`
- **NEVER** mark any feature or fix as "completed" until the user manually verifies it on `PhotoCraft.exe`.
- Respond to the user in Arabic unless asked otherwise.