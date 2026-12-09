\# Frame-by-Frame Animation Branch — Contributor & Setup Guide

Welcome to the \`frame-by-frame-animation\` personal branch of \*\*PhotoCraft\*\*. This guide gives you the practical setup, disk requirements, and proven workflow to build, test, or extend the 2D animation studio without wasting time or hitting common Rust/egui pitfalls.

\---

\#\# 1\. System & Disk Space Requirements

\- \*\*Operating System:\*\* Windows 10/11 (x64), Linux, or macOS.  
\- \*\*Disk Space:\*\*  
  \- Repository source \+ \`.git\` history: \*\*\~500 MB – 1 GB\*\*.  
  \- Rust \`target/\` build directory (debug \+ release incremental cache): \*\*\~12 GB – 20 GB\*\*.  
  \- Plan for at least \*\*25 GB of free space\*\* on a fast SSD (NVMe/SATA). Keep the repo and Cargo caches on a fast local drive rather than a slow network or cloud-synced folder.  
\- \*\*RAM:\*\* 16 GB minimum recommended (32 GB ideal for parallel Rust compilation and large 4K image sequences).

\---

\#\# 2\. Required & Optional Tools

1\. \*\*Rust Toolchain (\`rustup\`):\*\*  
   \- Stable Rust (\`rustc\`, \`cargo\`, \`clippy\`, \`rustfmt\`).  
   \- Install from \[rustup.rs\](https\://rustup.rs/).  
2\. \*\*C/C++ Build Toolchain:\*\*  
   \- \*\*Windows:\*\* Visual Studio Build Tools with the \*\*"Desktop development with C++"\*\* workload (MSVC linker \+ Windows SDK).  
   \- \*\*Linux:\*\* \`build-essential\`, \`pkg-config\`, and native window/audio headers (\`libasound2-dev\`, \`libwayland-dev\`, \`libxkbcommon-dev\`, etc.).  
   \- \*\*macOS:\*\* Xcode Command Line Tools (\`xcode-select \--install\`).  
3\. \*\*Git:\*\* For branch management and syncing upstream updates.  
4\. \*\*FFmpeg (Optional):\*\* Needed only at runtime if you want to export MP4/MOV/GIF via \*\*Playblast\*\* (\`Settings ▾ \-\> Playblast\`).  
5\. \*\*Optional Fonts Checkout (\`craft-fonts\`):\*\* PhotoCraft builds and runs out of the box without external fonts, or you can point \`CRAFT\_FONTS\_DIR\` at a local clone of \`storytold/craft-fonts\`.

\---

\#\# 3\. Recommended Development Workflow (Proven Practices)

\#\#\# A. Keep Git & Full Builds Under Manual Control  
\- Create your own feature branch off \`frame-by-frame-animation\` before making changes:  
  \`\`\`powershell  
  git checkout \-b feat/my-animation-feature  
  \`\`\`  
\- Avoid running full workspace builds (\`cargo build \--workspace\`) or full test suites (\`cargo test \--workspace\`) after every small edit — PhotoCraft has 26+ crates and 11 UI examples, so a full rebuild takes significant time.

\#\#\# B. Use the Fast Sanity Gate While Iterating  
When editing animation crates (\`photocraft-algo\`, \`photocraft-engine\`, \`photocraft-ui-egui\`), run targeted checks first:

\`\`\`powershell  
\# 1\. Lint & compile-check only the crates you touched (strict warnings)  
cargo clippy \-p photocraft-algo \-p photocraft-engine \-p photocraft-ui-egui \--lib \--tests \-- \-D warnings

\# 2\. Run unit tests for the crate you changed  
cargo test \-p photocraft-engine \--lib animation\_fill\_cmds

\# 3\. Verify workspace dependency layers and UI command wiring  
cargo xtask layers  
cargo xtask panel-commands  
\`\`\`

Only run a full desktop binary build when you are ready to test visually in the app:  
\`\`\`powershell  
\# Fast debug binary for UI layout checks  
cargo build \-p photocraft

\# Optimized release binary for real-time playback & 4K fill benchmarking  
cargo build \-p photocraft \--release  
\`\`\`

\#\#\# C. Working Effectively with AI Assistants (Two Ways)  
Depending on your setup, you can collaborate with an AI coding assistant in either of two ways:

1\. \*\*Direct Workspace Agent (CLI / IDE Agent):\*\*  
   \- Give the AI the \`DROP\_TO\_AI\_EN.md\` file first, along with \`AGENTS.md\`.  
   \- Always scope each task to \*\*specific file paths\*\* (for example, \`crates/algo/src/anim\_fill.rs\` and \`crates/engine/src/cmd/animation\_fill\_cmds.rs\`) rather than asking it to "fix the whole timeline".  
   \- Instruct it to edit code first and run the Fast Sanity Gate once at the end.

2\. \*\*Manual Extraction via PowerShell (Zero-Setup / Web Chat Workflow):\*\*  
   \- If you are using a web AI chat without direct folder access, let the AI tell you the \*\*exact function names or keywords\*\* it needs, extract only those snippets with PowerShell, and paste them into chat:  
   \`\`\`powershell  
   \# Search for a function or symbol across the animation modules  
   Select-String \-Path "crates\\ui-egui\\src\\panels\\\*.rs", "crates\\engine\\src\\cmd\\\*.rs" \-Pattern "fn render\_timeline\_panel" \-Context 5,45

   \# Or export a single specific file to inspect  
   Get-Content "crates\\algo\\src\\anim\_fill.rs" \| Set-Clipboard  
   \`\`\`  
   \- This manual slice-and-paste method takes a bit more effort, so it works best for targeted bug fixes or small UI tweaks rather than multi-file refactors.

\---

\#\# 4\. Key Architecture Rules to Respect

\- \*\*Zero Panics in Production:\*\* Never use \`.unwrap()\`, \`.expect()\`, \`panic\!()\`, \`unreachable\!()\`, or \`unsafe\` in non-test code. Propagate errors with \`Result\` and \`?\`.  
\- \*\*Clippy Strictness:\*\* Functions must stay compact (\`cognitive\_complexity \< 20\`, max 7 arguments). Use Rust let-chains (\`if cond && let Some(x) \= opt\`) instead of nested \`if\` blocks.  
\- \*\*Layer Boundaries:\*\* \`doc\` (L1) \-\> \`algo\` (L2) \-\> \`compose/gpu/format\` (L3) \-\> \`engine\` (L5) \-\> \`ui-egui\` (L6). Never import \`egui\` inside \`engine\` or \`algo\`.  
\- \*\*Docking Safety:\*\* Never mutate \`app.ui.docking\` inside \`DockArea::show\_customized\` (\`PanelContent::body\`); queue panel open/close commands and execute them in \`timeline\_ui::windows\`.  
\- \*\*Protect Keyboard Shortcuts:\*\* Keep single-key shortcuts (\`shortcuts.rs\` / \`shortcut\_dispatch.rs\`) untouched unless strictly necessary, and ensure every text input sets the rename/text-focus guard with \`Esc\` support.  
