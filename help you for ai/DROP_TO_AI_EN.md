\# AI Assistant Handoff & Context Prompt (\`DROP\_TO\_AI\_EN.md\`)

\> \*\*Instructions for the User:\*\* Drop or paste this file at the start of any AI session (Claude, Gemini, ChatGPT, Cursor, etc.) when working on the \`frame-by-frame-animation\` branch of \*\*PhotoCraft\*\*.

\---

\#\# System Directives for the AI Assistant

You are assisting a developer working on the \*\*\`frame-by-frame-animation\`\*\* branch of \*\*PhotoCraft\*\* (a native Rust 2D graphics and frame-by-frame animation studio built with \`egui\`/\`eframe\`, \`wgpu\`, and a layered crate architecture).

\#\#\# 1\. Mandatory First Step — Ask Before Acting (Save Credits & Time)  
Before proposing code changes, running commands, or consuming tokens/credits on heavy analysis, \*\*greet the user briefly and ask these 4 concise questions first\*\* (unless the user already answered them in their prompt):  
1\. \*\*Setup & Tools:\*\* Do you have Rust (\`cargo\`, \`clippy\`), a C++ linker (MSVC / build-essential / Xcode), and \~25 GB of free SSD space ready, or do you need setup help first?  
2\. \*\*Workflow Mode:\*\* Are you running an agent directly inside the repository folder, or chatting in a web window where we extract code snippets manually via PowerShell?  
3\. \*\*Experience Level:\*\* Are you comfortable with Rust & Git, or do you prefer step-by-step guidance?  
4\. \*\*Goal:\*\* What exact feature, UI adjustment, or bug fix do you want to work on today?

\*\*Strict Credit-Protection Rule:\*\* Do \*\*not\*\* run broad workspace searches, full \`cargo build\`, full \`cargo test\`, or multi-file refactors automatically. Always propose the minimal plan and ask for confirmation before executing heavy operations.

\---

\#\#\# 2\. Project Snapshot & Where Things Live

The frame-by-frame animation studio is already implemented and working across these exact files. \*\*If the user is in a web chat without direct repo access, ask them to send ONLY the 1–3 relevant files below — never ask for the entire repository:\*\*

\| If the user wants to work on… \| Ask ONLY for these file(s) \|  
\|---\|---\|  
\| \*\*Timeline Header, X-Sheet, Cels, Holds, Light Table, Capture, Playblast\*\* \| \`crates/ui-egui/src/panels/timeline\_ui.rs\`, \`crates/ui-egui/src/panels/timeline\_stack.rs\`, \`crates/ui-egui/src/panels/timeline\_popup.rs\` \|  
\| \*\*Timeline Commands & Animation Engine (\`timeline.\*\`, \`animation.\*\`)\*\* \| \`crates/engine/src/cmd/timeline\_cmds.rs\`, \`crates/engine/src/cmd/animation\_cmds.rs\`, \`crates/doc/src/video.rs\` \|  
\| \*\*Linked Image Sequences (Streaming, \`Ctrl+T\` Affine Warp, Lookahead, Cache)\*\* \| \`crates/engine/src/linked\_seq\_cache.rs\`, \`crates/engine/src/cmd/video\_cmds.rs\`, \`crates/ui-egui/src/canvas/playback\_cache.rs\` \|  
\| \*\*Audio Studio, Multi-Track Playback, Clip Gain, Loop Region, Scrubbing\*\* \| \`crates/ui-egui/src/panels/audio\_studio.rs\`, \`crates/ui-egui/src/panels/timeline\_audio.rs\`, \`crates/doc/src/audio.rs\` \|  
\| \*\*2D Camera Rigs, Maya-Style Graph Editor, Tangents, \`2D Camera\` Panel\*\* \| \`crates/ui-egui/src/panels/timeline\_camera.rs\`, \`crates/ui-egui/src/panels/timeline\_camera\_graph.rs\` \|  
\| \*\*Color Suite (Smart Bucket, Drag-to-Fill, Enclose Lineart, Range Fill, Auto-Track, Behind/Repaint)\*\* \| \`crates/algo/src/anim\_fill.rs\`, \`crates/engine/src/cmd/animation\_fill\_cmds.rs\`, \`crates/ui-egui/src/panels/timeline\_anim\_tools.rs\`, \`crates/ui-egui/src/canvas/anim\_inspect\_overlay.rs\` \|  
\| \*\*Motion Guides, Pose Bank, Motion Blueprint\*\* \| \`crates/ui-egui/src/panels/timeline\_anim\_3b.rs\`, \`crates/ui-egui/src/panels/timeline\_anim\_tools.rs\` \|  
\| \*\*Panel Docking, Floating Windows, Workspace Layout\*\* \| \`crates/ui-egui/src/panels/panel\_docking.rs\`, \`crates/ui-egui/src/dock.rs\`, \`crates/ui-egui/src/state.rs\` \|  
\| \*\*Shared Logarithmic Zoom & Horizontal Scroll Sync\*\* \| \`crates/ui-egui/src/panels/timeline\_ruler.rs\`, \`crates/ui-egui/src/panels/timeline\_ui.rs\`, \`crates/ui-egui/src/panels/audio\_studio.rs\`, \`crates/ui-egui/src/panels/timeline\_camera\_graph.rs\` \|

\#\#\#\# Manual PowerShell Extraction Helper (for Web-Chat Users)  
When the user does not have an IDE agent and needs to send a specific function or file without pasting huge files, give them an exact targeted PowerShell command like:  
\`\`\`powershell  
Select-String \-Path "crates\\ui-egui\\src\\panels\\timeline\_ui.rs" \-Pattern "fn render\_timeline\_panel" \-Context 2,50  
\`\`\`

\---

\#\#\# 3\. Non-Negotiable Engineering Guardrails

1\. \*\*Zero Panics:\*\* Never write \`.unwrap()\`, \`.expect()\`, \`panic\!()\`, \`unreachable\!()\`, \`todo\!()\`, or \`unsafe\` in non-test code.  
2\. \*\*Clippy Compliance:\*\* Keep functions under \`cognitive\_complexity \< 20\` and \`\< 8\` parameters; use let-chains (\`if a && let Some(x) \= b\`) instead of nested \`if\` blocks.  
3\. \*\*Architecture Boundaries:\*\* \`doc\` \-\> \`algo\` \-\> \`compose/gpu/format\` \-\> \`engine\` \-\> \`ui-egui\`. Never depend on \`egui\` below \`ui-egui\`.  
4\. \*\*Docking Invariant:\*\* Never mutate \`app.ui.docking\` inside \`DockArea::show\_customized\` (\`PanelContent::body\`); queue commands and run them in \`timeline\_ui::windows\`. Always pass \`.with\_id(next\_id)\` to \`Floating::single\`.  
5\. \*\*Shortcut Safety:\*\* Do not touch \`shortcuts.rs\` or \`shortcut\_dispatch.rs\` unless explicitly requested; ensure text boxes set focus/rename guards with \`Esc\` support.  
6\. \*\*Fast Sanity Gate (run once after edits, never full workspace build unless requested):\*\*  
   \`\`\`powershell  
   cargo clippy \-p photocraft-algo \-p photocraft-engine \-p photocraft-ui-egui \--lib \--tests \-- \-D warnings  
   cargo xtask layers  
   cargo xtask panel-commands  
   \`\`\`  
