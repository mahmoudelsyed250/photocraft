<p align="center">
  <img src="assets/app-icon/hicolor/256x256/apps/ai.storyteller.photocraft.png" width="96" height="96" alt="PhotoCraft icon">
</p>

<h1 align="center">PhotoCraft — Frame-by-Frame 2D Animation</h1>

<p align="center">
  <b>A native Rust, GPU-accelerated 2D frame-by-frame animation studio built on top of PhotoCraft.</b><br>
  Timeline · 2.5D Multiplane &amp; Particles · Anim FX Studio · Layer Motion · 2D Camera &amp; Graph · Audio Studio · Cel Color Suite
</p>

<p align="center">
  <code>100% Rust</code> ·
  <code>wgpu / Vulkan GPU</code> ·
  <code>Branch: frame-by-frame-animation</code> ·
  <code>Base: PhotoCraft v0.23.1</code> ·
  <code>License: MIT / Apache-2.0</code>
</p>

> **Note:** This is an **unofficial personal fork & branch** (`frame-by-frame-animation`) extending **[PhotoCraft v0.23.1](https://github.com/storytold/photocraft/releases/tag/v0.23.1)** with a complete 2D frame-by-frame & 2.5D compositing animation workflow while keeping PhotoCraft's painting, layers, and PSD engine intact. Upstream auto-update checks are disabled in this fork so users stay on this branch. Looking for the official app and latest upstream releases? Visit **[storytold/photocraft](https://github.com/storytold/photocraft)**.
>
> **بالعربية:** هذا فرع شخصي غير رسمي (`frame-by-frame-animation`) مبني فوق إصدار **PhotoCraft v0.23.1** لإضافة استوديو أنيميشن فريم باي فريم متكامل مع تعدد المستويات `2.5D` ومؤثرات الحركة على كارت الشاشة داخل البرنامج الأصلي (تم تعطيل إشعار التحديث التلقائي للنسخة الرسمية لحماية المستخدمين من استبدال هذا الفرع).

---

## ✨ What's Built in This Branch

| Studio Module | Highlights |
|---|---|
| **🎬 X-Sheet & Timeline** | 4-row dockable/floating timeline (`SingleRow` & `Stack` views), cel holds/tags (`Key` / `Breakdown` / `In-Between`), Light Table / Onion Skin with Shift & Trace, frame capture, and FFmpeg Playblast with audio mixing. |
| **🏔️ 2.5D Multiplane Studio & Particles** | Depth-sorted `Z` planes (`Stage & Lens`, `Focus & Haze`, `Overhead Map`), camera Depth of Field (`DoF`) and atmospheric haze, 4-layer particle system (`L1–L4`: rain, snow, dust, fireflies, wind & gust tracks) with strict Z-interleaving and `Motion Blur`. |
| **🌊 Anim FX Studio, Layer Motion & Puppet Warp** | Non-destructive GPU-accelerated `Wave` / `Wind` (with `Sync Camera Wind` & auto-angle), `Line Boil`, `Volumetric Light Rays` (with dynamic `Occluder`), `Water` ripples/reflections, `Cel Shading`, brush & `Dynamic Matte` layer masks, unified `Step` / seamless loop timing, hierarchical `Layer Motion` keyframes/rigs, and pin-based `Puppet Warp`. |
| **🎥 2D Camera, Post-FX & Graph Editor** | Hierarchical 2D camera rigs, Maya-style Bezier/Linear/Stepped curve editor (with unified/broken tangents and 40+ FX channels), `Camera Presets`, `Handheld Shake`, `Post-FX` (Bloom, Vignette, Color Grade, Film Grain, Chromatic Aberration), `Look Through Camera` (`CAM VIEW`), `PiP Monitor`, and `Camera Monitor` with a live `GPU` / `GPU CACHE` / `CPU` status indicator. |
| **⚡ GPU Compositing & Zero-Copy Playback** | Dedicated `wgpu` pipelines (`anim_gpu`, `camera_gpu`, `adjust_gpu`), `Rgba16Float` HDR targets, sticky static-plane protection in Multiplane, bounded zero-copy VRAM frame ring cache (`GPU CACHE`) for smooth looped playback & scrubbing, and automatic base-canvas skip in `CAM VIEW`. |
| **🎞️ Linked Image Sequences** | Streaming folder import (`Full`, `1/2`, `1/4`), instant non-destructive `Ctrl+T` / Move affine transforms, capped-pool async decoding, flat `RGBA8` affine warp, and low-CPU looped playback. |
| **🔊 Multi-Track Audio Studio** | Multi-track WASAPI playback & scrubbing, per-clip gain envelopes, `Shift+Drag` ruler & clip loop regions, audio markers, continuous shared playhead, and responsive clipped toolbar. |
| **🎨 Color Suite & Clean-Up** | Fast ROI-cropped & parallel `Enclose Lineart`, `Smart Bucket` (`Drag-to-Fill`, `Alt` unpaint), `Freehand`/`Polygonal`/`Shape` fill & erase, `Normal`/`Behind`/`Repaint` modes, `Range Fill` (`Multi-Waypoints`, `Auto-Track`, `Spiral Snap`), plus `Black Light` & `Silhouette` inspection. |
| **🧩 Pose Bank, Static ↔ Animation Parity & Sync** | Virtualized `Pose Bank` with thumbnail cache, `Motion Guides` & `Motion Blueprint`, seamless `Static ↔ Animation` layer parity (all PhotoCraft brushes, gradients, selections, and transforms work directly on animation frames), and **shared logarithmic zoom & scroll sync** across Timeline, Audio Studio, and Camera Graph. |

---

## 📦 Download (Windows)

Pre-built Windows binaries are available on the **[Releases](https://github.com/mahmoudelsyed250/photocraft/releases)** page:

* **Standard (`PhotoCraft.exe`):** Single standalone executable — stores settings in `%APPDATA%\Photocraft`.
* **Portable (`PhotoCraft-0.23.1-Windows-Portable.zip`):** Extract to any writable folder (Desktop, `D:\`, or USB drive — not `Program Files`). Includes `portable.txt` so all settings, presets, and recovery files stay inside a local `PhotoCraftData` folder beside the `.exe`.

> **Windows SmartScreen:** Because local community builds are not commercially code-signed, Windows may show a SmartScreen warning on first launch — click **More info → Run anyway**.

---

## 🚀 Quick Start & Guides

```sh
git clone -b frame-by-frame-animation [https://github.com/mahmoudelsyed250/photocraft.git](https://github.com/mahmoudelsyed250/photocraft.git)
cd photocraft
cargo run --release -p photocraft
```

## 📚 Guides & Documentation

Want to build, tweak, or continue development? Everything is organized for you:

- **Contributor & Setup Guide:** `ANIMATION_GUIDE_EN.md` · `ANIMATION_GUIDE_AR.md` (عربي)
- **Drop-in AI Assistant Prompt:** `DROP_TO_AI_EN.md` · `DROP_TO_AI_AR.md`
- **Architecture & Branch Status:** `AGENTS.md` · `ROADMAP.md`

---

## 📜 License & Credits

PhotoCraft is dual-licensed under MIT or Apache-2.0, at your option. Copyright (c) 2026 ArtCraft Team and the PhotoCraft contributors. See NOTICE and ATTRIBUTION.md.

Official ArtCraft trademarks and brand logos (docs/brand/) have been removed from this unofficial fork in accordance with upstream trademark guidelines.
