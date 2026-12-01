#### ب) الثوابت والحدود الرقمية الصارمة في الكود
- `photocraft_doc::video::MAX_FRAMES: usize = 100_000` (`crates/doc/src/video.rs:593` — السقف الفعلي لعدد فريمات الطبقة والمشهد).
- `photocraft_doc::video::MAX_INSERTED_FRAMES: usize = 10_000` (`video.rs:595`).
- `MAX_HOLD: usize = 10_000` (`video.rs:597`, خاص داخل `video.rs`؛ ويقابله `animation_cmds::MAX_BY: u64 = 10_000` في `animation_cmds.rs:21`).
- `photocraft_doc::video::MAX_STEP: u32 = 24` (`video.rs:697`).
- `timeline_cmds::MAX_DURATION: usize = 1_000_000` (`timeline_cmds.rs:15`) و`MAX_FPS: f32 = 1000.0` (`timeline_cmds.rs:17`).

#### ج) نمط المرآة (`Mirror` + `store`/`sync` في `crates/engine/src/cmd/video_cmds.rs`)
- **`layer.content` (المرآة):** سطح الطبقة المعروض (`LayerContent::Raster(Surface)`) يمثّل نسخة حية للـ `Cel` عند الفريم الحالي (`Timeline.current`).
- **`video_cmds::store(&mut doc)` (`video_cmds.rs:86`) / `set_frame_surface(v, frame, surface)` (`video_cmds.rs:120`):** ينسخ `layer.content` إلى `Cel` الفريم الحالي. إذا كان الفريم يشير إلى `CelId::EMPTY` وكانت البكسلات غير فاضية (`!surface.content_bounds().is_empty()`)، يقوم بعمل **Fork** (ينشئ `Cel` جديداً بـ `push_cel`) حتى لا تتلوث بقية الفريمات الفاضية. يتخطى الطبقات التي `show_altered == false` مع `original_frames`.
- **`video_cmds::sync(&mut doc)` (`video_cmds.rs:50`):** العكس؛ يملأ `layer.content` من `v.frame(min(current, len - 1))`.
- **`video_cmds::snapshot_for_write(doc)` (`video_cmds.rs:95`):** ينسخ المستند ويطبّق `store` على النسخة فقط (يُستدعى عند الحفظ والحفظ التلقائي والتصدير).
- **`video_cmds::resize_layers(doc, frames, format)` (`video_cmds.rs:143`):** يضبط طول مصفوفة `exposure` في كل طبقات الفيديو عند تغيير `duration` في `timeline.setScene`.
- **`video_cmds::grow_duration(t: &mut Timeline, frames: usize)` (`video_cmds.rs:183`):** يمدد `t.duration` إلى `max(t.duration, frames)` ويحرك `t.work_end` معه إذا كان `work_end >= old_duration`.

#### د) الدوال المساعدة الجاهزة في المحرك للاستيراد وتحويل الألوان والحافظة (لا تعيد كتابتها من الصفر!)
1. **تحويل الألوان وعمق البت بين المستندات (`crates/engine/src/cmd/edit_cmds.rs` و`layer_copy_cmds.rs`):**
   - لتحويل `Surface` إلى عمق بت/صيغة مستند آخر له نفس النموذج اللوني: `surf.convert(target_pixel_format)` (كما في `edit_cmds.rs:532`).
   - لتحويل بكسلات بين مستندين يختلفان في `ColorMode` أو `icc_profile` عبر `craft-cms`: ضع الطبقة في مستند مؤقت `scratch_doc(&src_doc)` (`edit_cmds.rs:67`) واستدعِ `crate::color_cmds::convert_document(&mut copies, &crate::color_cmds::document_profile(dest_doc), s.color.settings.intent(), s.color.settings.bpc)?` ثم حوّل `SampleType` عبر `surf.convert(surf.format().with_sample(dest.depth))` (نفس نمط `crate::layer_copy_cmds::adapt_copies` في `crates/engine/src/cmd/layer_copy_cmds.rs:112-120`!).
   - لحساب إزاحة التوسيط عند اختلاف أبعاد المستندين: راجع `crate::edit_cmds::paste_offset` (`edit_cmds.rs:613`) و`shifted(&surface, dx, dy)`.
2. **قراءة وتحويل ملفات الصور إلى `Surface` بصيغة المستند (`crates/engine/src/cmd/file_cmds.rs` و`video_cmds.rs`):**
   - لقراءة ملف صورة من القرص بحدود أمان الذاكرة: `crate::allocation::read_file_within(path, max_bytes)` (`video_cmds.rs:513`).
   - لاستيراد بايتات أي صورة (`PNG, JPEG, WebP, TIFF, BMP, GIF, TGA, EXR, PSD, PCRAFT`) وتحويلها فوراً إلى `Document` ثم دمجها في `Surface` بصيغة المستند الهدف (`PixelFormat` مع ألفا `PixelFormat::new(f.mode, f.sample, true)`):
     ```rust
     let opts = crate::jobs::import_options(s.prefs());
     let mut imported = crate::file_cmds::import_with_options(&name, &bytes, &opts)?;
     if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("tga")) {
         photocraft_io::tga_alpha_channel_to_transparency(&mut imported);
     }
     let surface = crate::file_cmds::flattened_checked(&imported, target_fmt, cmd_id)?;
     ```
     *(هذا المسار الجاهز في `video_cmds.rs:573-579` و`file_cmds.rs:183` يتولى كل فك الترميز وتحويلات `craft-cms` وفحص سقف `photocraft_compose::MAX_RENDER_PIXELS`!).*
