<p align="center">
  <img src="assets/app-icon/hicolor/256x256/apps/ai.storyteller.photocraft.png" width="96" height="96" alt="PhotoCraft icon">
</p>

<h1 align="center">PhotoCraft — Frame-by-Frame 2D Animation</h1>

<p align="center">
  <b>A native Rust 2D frame-by-frame animation studio built on top of PhotoCraft.</b><br>
  Timeline · Linked Sequences · Audio Studio · 2D Camera &amp; Graph · Cel Color Suite
</p>

<p align="center">
  <code>100% Rust</code> ·
  <code>Branch: frame-by-frame-animation</code> ·
  <code>Base: PhotoCraft v0.23.1</code> ·
  <code>License: MIT / Apache-2.0</code>
</p>

> **Note:** This is an **unofficial personal fork & branch** (`frame-by-frame-animation`) extending **[PhotoCraft v0.23.1](https://github.com/storytold/photocraft/releases/tag/v0.23.1)** with a complete 2D frame-by-frame animation workflow while keeping PhotoCraft's painting, layers, and PSD engine intact. Looking for the official app and latest upstream releases? Visit **[storytold/photocraft](https://github.com/storytold/photocraft)**.
>
> **بالعربية:** هذا فرع شخصي غير رسمي (`frame-by-frame-animation`) مبني فوق إصدار **PhotoCraft v0.23.1** لإضافة استوديو أنيميشن فريم باي فريم متكامل داخل البرنامج الأصلي.

---

## ✨ What's Built in This Branch

| Studio Module | Highlights |
|---|---|
| **🎬 X-Sheet & Timeline** | 4-row dockable/floating timeline (`SingleRow` & `Stack` views), cel holds/tags (`Key` / `Breakdown` / `In-Between`), Light Table / Onion Skin with Shift & Trace, frame capture, and FFmpeg Playblast. |
| **🎞️ Linked Image Sequences** | Streaming folder import (`Full`, `1/2`, `1/4`), instant non-destructive `Ctrl+T` / Move affine transforms, capped-pool async decoding, flat `RGBA8` affine warp, and low-CPU looped playback. |
| **🔊 Multi-Track Audio Studio** | Multi-track WASAPI playback & scrubbing, per-clip gain envelopes, `Shift+Drag` ruler & clip loop regions, continuous shared playhead, and responsive clipped toolbar. |
| **🎥 2D Camera & Graph Editor** | Hierarchical 2D camera rigs, Maya-style Bezier/Linear/Stepped curve editor with unified/broken tangents, plus dockable/floating `2D Camera` & `Camera Settings` panels. |
| **🎨 Color Suite & Clean-Up** | Fast ROI-cropped & parallel `Enclose Lineart`, `Smart Bucket` (`Drag-to-Fill`, `Alt` unpaint), `Freehand`/`Polygonal`/`Shape` fill & erase, `Normal`/`Behind`/`Repaint` modes, `Range Fill` (`Multi-Waypoints`, `Auto-Track`, `Spiral Snap`), plus `Black Light` & `Silhouette` inspection. |
| **🧩 Pose Bank, Static ↔ Animation Parity & Sync** | Virtualized `Pose Bank` with thumbnail cache, seamless `Static ↔ Animation` layer parity (all PhotoCraft brushes, gradients, selections, and transforms work directly on animation frames), and **shared logarithmic zoom & scroll sync** across Timeline, Audio Studio, and Camera Graph. |

---

## 🚀 Quick Start & Guides

```sh
git clone -b frame-by-frame-animation [https://github.com/mahmoudelsyed250/photocraft.git](https://github.com/mahmoudelsyed250/photocraft.git)
cd photocraft
cargo run --release -p photocraft
```

Want to build, tweak, or continue development? Everything is organized for you:

* **Contributor & Setup Guide:** [`ANIMATION_GUIDE_EN.md`](help%20you%20for%20ai/ANIMATION_GUIDE_EN.md) · [`ANIMATION_GUIDE_AR.md`](help%20you%20for%20ai/ANIMATION_GUIDE_AR.md) *(عربي)*
* **Drop-in AI Assistant Prompt:** [`DROP_TO_AI_EN.md`](help%20you%20for%20ai/DROP_TO_AI_EN.md) · [`DROP_TO_AI_AR.md`](help%20you%20for%20ai/DROP_TO_AI_AR.md) *(ارميه لأي نموذج ذكاء اصطناعي وهيفهم المشروع فوراً بدون هدر كريديت)*
* **Architecture & Branch Status:** [`AGENTS.md`](AGENTS.md) · [`ROADMAP.md`](ROADMAP.md)

---

## 📜 License & Credits

* PhotoCraft is dual-licensed under **[MIT](LICENSE-MIT)** or **[Apache-2.0](LICENSE-APACHE)**, at your option. Copyright (c) 2026 ArtCraft Team and the PhotoCraft contributors. See [NOTICE](NOTICE) and [ATTRIBUTION.md](ATTRIBUTION.md).
* Official ArtCraft trademarks and brand logos (`docs/brand/`) have been removed from this unofficial fork in accordance with upstream trademark guidelines.
