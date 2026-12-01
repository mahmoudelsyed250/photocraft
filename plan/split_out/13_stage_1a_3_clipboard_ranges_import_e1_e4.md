##### 3. مهمة `E.1` – `E.4` — الحافظة، التحديد المتعدد، كليك يمين على الفريمات، `Range Move / Reverse / Cycle`، واستيراد الصور المتتابعة (`Import Image Sequence` & Drag-and-Drop):
- **أ) التحديد المتعدد البديهي على شريط الفريمات (`TimelineUi::selected_frames: BTreeSet<usize>` و`selection_anchor: Option<usize>`):**
  - `Click` عادي على خلية = يحدد هذا الفريم وينقل الـ Playhead إليه.
  - `Shift + Click` (أو `Shift + Drag`) = يحدد نطاق الفريمات المتصل من `anchor` إلى الفريم الحالي (`min..=max`) بإطار تمييز واضح من `theme::Tokens`.
  - `Ctrl + Click` = يضيف أو يزيل الفريم من التحديد المتعدد.
  - **عدم سرقة `Ctrl+C / Ctrl+X / Ctrl+V` من الكانفس:** تظل اختصارات `Ctrl+C / Ctrl+X / Ctrl+V` العامة ملكاً للكانفس والطبقات (`edit.copy` / `edit.paste` في Photoshop parity)؛ وتُنفَّذ عمليات نسخ/قص/لصق الفريمات عبر **قائمة كليك يمين على خلايا الشريط** أو أزرار التايملاين (أو عندما يكون مؤشر الماوس داخل لوحة التايملاين وهناك خلايا محددة فقط).
- **ب) قائمة كليك يمين المباشرة على خلايا الشريط (`Right-Click Context Menu on Strip Cells`):**
  - عند الضغط بزر الماوس الأيمن (`resp.secondary_clicked()` أو `Popup::context_menu`) على أي خلية أو نطاق محدد في `exposure_strip`، تفتح قائمة فورية في مكان الماوس تحتوي على:
    - `Copy Frames` / `Cut Frames` / `Paste Frames (Insert)` / `Paste Frames (Replace)`
    - `Set Kind` ▸ `Key` | `Breakdown` | `In-Between`
    - `Reverse Selected Frames` (`animation.range.reverse` — يتفعل فقط إذا كان التحديد نطاقاً متصلاً `max - min + 1 == selected_frames.len() >= 2`)
    - `Cycle / Repeat Range (×2, ×3, ×4)` (`animation.range.cycle` — يتفعل فقط إذا كان التحديد متصلاً)
    - `Insert Blank Frame After` / `Insert Blank Frame Before` (`animation.frame.insert`)
    - `Clear Cel Drawing` (`animation.deleteCel`) / `Delete Frame Slot(s)` (`animation.frame.delete`)
- **ج) حافظة الفريمات (`Session.frame_clipboard` في `crates/engine/src/lib.rs` و`crates/engine/src/cmd/animation_clipboard_cmds.rs`):**
  - أضف في `Session` (`crates/engine/src/lib.rs:250`): `pub frame_clipboard: Option<animation_clipboard_cmds::FrameClipboard>` حيث يحفظ كل عنصر منسوخ نسخة عميقة من الـ `Cel` (`Surface`, `CelKind`, `LabelColor`) مع تتابع الـ `Hold` النسبي ومعرف ومواصفات المستند المصدر (`DocId`, `Size`, `ColorMode`, `SampleType`, `icc_profile`).
  - الأوامر:
    1. `animation.cel.copy { "frames"?: Vec<usize>, "from"?: usize, "to"?: usize }`: ينسخ الفريمات المحددة (أو الفريم الحالي) إلى `s.frame_clipboard` (يستدعي `video_cmds::store` أولاً لضمان نسخ آخر رسم).
    2. `animation.cel.cut { "frames"?: Vec<usize>, "from"?: usize, "to"?: usize }`: ينسخ ثم يفرغ الخلايا (`delete_cel_at` + `compact`) في خطوة `s.edit` واحدة.
    3. `animation.cel.paste { "at"?: usize, "mode"?: "insert" | "replace" }` (الافتراضي `"insert"`):
       - ينشئ دائماً `CelId`s جديدة عبر `v.push_cel` (نسخ بكسلات الـ `Surface` فعلياً دون مشاركة أي `CelId` قديم).
       - **`E.3` (النسخ واللصق بين مستندين مختلفين):** إذا اختلف المستند الهدف عن المصدر في `ColorMode` أو `icc_profile` أو `SampleType`، حوّل الـ `Surface` عبر الدوال الجاهزة (`color_cmds::convert_document` / `Surface::convert` المذكورة في القسم `1.2.د.1`)؛ وإذا اختلفت أبعاد المستندين، طبّق إزاحة التوسيط (`paste_offset` / `shifted`) مع إرجاع `"converted": true` / `"recentered": true` في نتيجة الأمر لعرض إشعار واضح في `app.ui.status`.
- **د) تحريك النطاقات، إدراج/حذف الفريمات، وعكس/تكرار الحركة (`E.2` في `animation_clipboard_cmds.rs`):**
  1. `animation.range.move { "from": usize, "to": usize, "target": usize }`:
     - ينقل شريحة الـ `exposure[from..=to]` إلى الموضع `target` في خطوة `s.edit` واحدة (يُستدعى مرة واحدة عند `drag_stopped()`).
     - **دلالة الفهرس `target`:** يمثل `target` فهرس الخانة المستهدفة **قبل** إزالة الشريحة `from..=to`؛ فإذا كان `(from..=to + 1).contains(&target)` فهو `no-op`، وإذا كان `target > to` يصبح موضع الإدراج الفعلي بعد سحب الشريحة هو `target - (to - from + 1)` حتى تنزل الفريمات تحت موضع الماوس بدقة!
  2. `animation.frame.insert { "at"?: usize, "count"?: usize = 1, "before"?: bool = false }`: يستدعي الدالة الجاهزة `v.insert_frames_at(at, count, format)` (`video.rs:417`) مع مراعاة سقف `MAX_FRAMES = 100_000` و`grow_duration` (ومزامنة طول أي طبقة فيديو أخرى أقصر بـ `CelId::EMPTY`).
  3. `animation.frame.delete { "at"?: usize, "count"?: usize = 1, "frames"?: Vec<usize> }`:
     - عند تمرير قائمة `frames: Vec<usize>`، قم **بترتيب الفهارس تنازلياً (`sort_unstable` ثم `dedup` ثم `rev`)** قبل الحذف عبر `v.remove_frames_at(idx, 1)` حتى لا تنزاح فهارس الفريمات المتبقية أثناء الحذف!
     - اضمن بقاء فريم واحد على الأقل (`v.len() >= 1`)، ثم حدّث `Timeline.duration` ليساوي أقصى طول بين طبقات الفيديو في المستند (`max_video_len.max(1)`) مع `t.clamp()`؛ وإذا أصبحت الطبقة النشطة أقصر من `Timeline.duration` (لوجود طبقة فيديو أخرى أطول)، مدّد نهاية `exposure` للطبقة النشطة بـ `CelId::EMPTY` إلى `Timeline.duration` حتى لا تتجمد آخر رسمة فيها عند نهاية المشهد!
  4. `animation.range.reverse { "from": usize, "to": usize }`: يستدعي الدالة الجاهزة `v.reverse(from, to)` (`video.rs:463`).
  5. `animation.range.cycle { "from": usize, "to": usize, "count": usize }`: يستدعي الدالة الجاهزة `v.cycle(from, to, count, format)` (`video.rs:445`) مع فحص سقف `MAX_FRAMES`.
- **هـ) استيراد الصور المتتابعة والسحب والإفلات الآمن (`E.4` — `crates/engine/src/cmd/animation_sequence_cmds.rs` و`crates/ui-egui/src/file_open.rs`):**
  - **الترتيب الرقمي الطبيعي (`Natural Sort`):** اكتب دالة مقارنة `natural_cmp(a: &str, b: &str) -> std::cmp::Ordering` تقارن المقاطع الرقمية كأعداد صحيحة بحيث يأتي `shot_2.png` قبل `shot_10.png` دائماً.
  - **فحص سقف الفريمات المسبق (`Fast Pre-Check`):** قبل قراءة أو فك ضغط أي صورة من القرص، تحقّق أولاً من أن `!paths.is_empty()` وأن إجمالي الفريمات المطلوب (`paths.len().checked_mul(step)`) لا يتجاوز `photocraft_doc::video::MAX_FRAMES` (`100_000`)، وإلا أعد `Err` فوراً.
  - **الأمران في `crates/engine/src/cmd/animation_sequence_cmds.rs`:**
    1. `animation.layer.importSequence { "paths": Vec<String>, "stepMode"?: "ones" | "timelineStep" = "ones", "autoExtendTimeline"?: bool = true, "name"?: String }`:
       - يرتب المسارات بـ `natural_cmp`، ويقرأ كل صورة عبر `allocation::read_file_within` + `file_cmds::import_with_options` + `file_cmds::flattened_checked` (القسم `1.2.د.2`، الذي يتكفل بتحويل الألوان عبر `craft-cms` وفحص سقف الذاكرة `MAX_FOOTAGE_BYTES`).
       - ينشئ طبقة أنيميشن حرة قابلة للرسم والتعديل الكامل (`VideoSource::Blank`, `original_frames: None`) داخل خطوة `s.edit` واحدة (وإذا لم يكن بالمستند `Timeline` ينشئه تلقائياً)، ويوزع الصور إما `1:1` (`"ones"`) أو ممدودة بمقدار `Timeline.step` (`"timelineStep"` عبر `extend_hold_by`)، ويمدد `Timeline.duration` عند `autoExtendTimeline == true` بحد أقصى `MAX_FRAMES = 100_000`.
    2. `animation.cel.importSequence { "paths": Vec<String>, "mode"?: "insert" | "replace" = "insert", "stepMode"?: "ones" | "timelineStep" = "ones", "at"?: usize }`:
       - يدرج أو يستبدل الصور المتتابعة في طبقة الأنيميشن النشطة بدءاً من `at` (أو `Timeline.current`).
  - **في الواجهة (`timeline_ui.rs` و`file_open.rs`):**
    - أضف زر أيقونة مضغوطة (`"folder-open"` + `"chevron-down"`) في شريط التايملاين بجانب زر `Capture` يفتح قائمة لاستيراد سلسلة صور في طبقة جديدة أو في الطبقة الحالية.
    - **توجيه السحب والإفلات الآمن (`Drag-and-Drop` في `crates/ui-egui/src/file_open.rs:379` — حماية ملفات `.pcraft` و`.psd`):** احفظ آخر مستطيل مرسوم للوحة التايملاين في `app.ui.timeline.last_rect: Option<egui::Rect>`؛ وفي `PhotocraftApp::open_dropped` (`file_open.rs:379`)، لا توجّه الملفات المسحوبة فوق `self.ui.timeline.last_rect` إلى `animation.layer.importSequence` إلا إذا كان `self.ui.timeline.open` وكان هناك مستند مفتوح **وكانت جميع الملفات المسحوبة صوراً مسطحة فقط (`png, jpg, jpeg, webp, bmp, tga, tif, tiff, gif`)** — أما ملفات المشاريع (`.pcraft`, `.psd`, `.psb`) أو ملفات الـ presets فيجب أن تمر عبر مسار الفتح العادي `open_dropped_file` حتى لا يُبتلع مشروع سُحب فوق التايملاين بالخطأ!

---
