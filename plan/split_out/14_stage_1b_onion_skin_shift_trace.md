#### الدفعة `1B` — `Light Table (Onion Skin 10..1 | 0 | 1..10)` المتكامل و`Shift & Trace` *(صفر تعديل على `.pcraft`)*

##### 1. مهمة `G.1` — نظام `Light Table (Onion Skin)` بأعمدة الشفافية الرأسية التفاعلية (`crates/ui-egui/src/canvas/onion_skin.rs` و`canvas.rs:534` و`timeline_ui.rs`):
- **حالة الواجهة في `TimelineUi` (`crates/ui-egui/src/panels/timeline_ui.rs` / `state.rs`):**
  - أضف struct `OnionSkinSettings` قابل للـ Serialize/Deserialize داخل `TimelineUi` لنظام `Light Table`:
    - `pub enabled: bool` (افتراضي `false`)
    - `pub popup_open: bool` (افتراضي `false` — يتحكم في فتح/إغلاق نافذة الـ `Light Table` المنبثقة)
    - `pub before_on: [bool; 10]` (افتراضي: أول فريمين `true` والباقي `false`)
    - `pub before_opacity: [f32; 10]` (شفافية مستقلة `0.0..=1.0` لكل خطوة من `1..=10` قبل الفريم الحالي، بافتراضي متدرج هادئ `[0.45, 0.28, 0.18, ...]`)
    - `pub after_on: [bool; 10]` (افتراضي: أول فريم `true` والباقي `false`)
    - `pub after_opacity: [f32; 10]` (شفافية مستقلة `0.0..=1.0` لكل خطوة من `1..=10` بعد الفريم الحالي، بافتراضي متدرج `[0.40, 0.25, 0.15, ...]`)
    - `pub color_before: [u8; 3]` (افتراضي أخضر أو أحمر دافئ واضح وقابل للتغيير، مثلاً `[46, 204, 113]` أو `[235, 65, 55]`)
    - `pub color_after: [u8; 3]` (افتراضي بنفسجي أو أزرق بارد واضح وقابل للتغيير، مثلاً `[184, 69, 245]` أو `[55, 145, 245]`)
    - `pub mode: OnionStepMode` (`Instances` = الرسومات الفعلية بتخطي تكرار الـ Hold [الافتراضي]، أو `Frames` = الفريمات الزمنية، أو `KeysOnly` = رسومات `CelKind::Key` فقط)
    - `pub muted_layers: BTreeSet<u64>` (لتفعيل/تعطيل `Onion Skin` على مستوى كل طبقة أنيميشن).
- **مسار التصيير الموحد عالي الأداء (`60fps` على `CPU` و`GPU` معاً في `crates/ui-egui/src/canvas.rs:534`):**
  - أنشئ `crates/ui-egui/src/canvas/onion_skin.rs` واستدعِ `crate::canvas::onion_skin::paint(app, ctx, painter, &xf, doc, shown_area)` في `crates/ui-egui/src/canvas.rs` بعد السطر 532 مباشرةً.
  - لكل طبقة فيديو مرئية غير مكتومة في `muted_layers`:
    1. استخرج حتى `10` خطوات سابقة (`i = 0..10` حيث `before_on[i] && before_opacity[i] > 0.01`) وحتى `10` خطوات لاحقة (`i = 0..10` حيث `after_on[i] && after_opacity[i] > 0.01`) حول `timeline.current` حسب `mode` (`Instances` يتخطى فريمات الـ `Hold` المكررة لنفس الـ `CelId`؛ و`KeysOnly` يختار الخلايا التي `cel.kind == CelKind::Key`).
    2. لكل خلية غير فارغة (`!cel.is_blank()`)، خذ `bounds = cel.surface.content_bounds().intersect(&doc.bounds())` (إذا كانت فارغة تخطَّها فوراً).
    3. **مفتاح الكاش $O(1)$ المرتبط بالـ `Cel` نفسه وسعة `128` وتلوين الألفا الصحيح:**
       - احسب بصمة الـ `Cel` نفسه `cel_tile_ptr_hash: u64` عبر عمل Hash سريع $O(1)$ لمؤشرات الـ COW tiles (`Arc::as_ptr(tile) as usize`) في `cel.surface.tiles()` — **لا تستخدم `video.epoch` العام للطبقة في مفتاح كاش الـ Onion Skin** حتى لا يؤدي الرسم بالفرشاة على الفريم الحالي إلى إبطال كاش الفريمات الـ 20 المجاورة!
       - ابنِ أو استرجع من كاش LRU بسعة **`128` إدخالاً** `egui::TextureHandle` مقصوصة على `bounds` فقط بالمفتاح **`(layer.id, cel_id, cel_tile_ptr_hash, tint_rgb)`**.
       - عند بناء صورة الـ Texture (`egui::ColorImage`)، **استبدل قنوات اللون `RGB` بلون التظليل (`color_before` أو `color_after`) مع الحفاظ على قناة الشفافية `Alpha` الأصلية لكل بكسل في الـ `Cel`**، ثم ارسمها فوق الكانفس عبر `paint_mapped_image_at` بشفافية العمود المقابل `before_opacity[i]` أو `after_opacity[i]`!
- **واجهة `Light Table` التفاعلية وهندسة السحب بالعرض (`Swipe`) في `egui` (`timeline_ui.rs`):**
  - زر أيقونة مضغوط واحد (`"layers"` أو `"eye"` + `"chevron-down"`) يضيء بلون `t.accent` عندما يكون `onion.enabled == true`، وعند النقر يبدّل `onion.popup_open`.
  - **تجنب إغلاق النافذة عند اختيار لون (`egui::Window` / `Area` بدل `Popup::menu`):** ارسم نافذة الـ `Light Table` كـ `egui::Window` صغيرة ثابتة (`collapsible(false).resizable(false)`) مفتوحة بـ `onion.popup_open` (مع زر إغلاق `"x"` واضح)، واعرض خيارات `Mode` كـ **3 أزرار تبديل متجاورة (`Instances | Frames | Keys`)** وأزرار سريعة لاختيار لون `Before` و`After`، حتى لا تُغلق النافذة بالخطأ أثناء التفاعل!
  - **مصفوفة الأعمدة الرأسية التفاعلية (`10 9 8 7 6 5 4 3 2 1 | 0 | 1 2 3 4 5 6 7 8 9 10`) وحل السحب بالعرض (`Swipe`):**
    - فوق كل عمود زر رقم (`1..10`) يفعّل أو يغلق ذلك الفريم بضغطة واحدة.
    - **فخ `egui` في السحب بالعرض عبر 20 عموداً:** في `egui`، إذا خُصص لكل عمود `allocate_response` منفصل، فإن الضغط على عمود 5 والسحب نحو عمود 4 و3 يحبس الماوس داخل عمود 5 فقط!
    - **الحل الهندسي الإلزامي:** خصّص **مستطيل تفاعل واحد مشترك (`ui.allocate_exact_size(eq_total_size, egui::Sense::click_and_drag())`)** لمنطقة أشرطة الأعمدة الـ 20 كلها معاً! وعندما يكون `eq_resp.clicked() || eq_resp.dragged()`، اقرأ `pointer_pos = ui.input(|i| i.pointer.interact_pos())`، واحسب منه فهرس العمود أفقياً من `(pointer_pos.x - eq_rect.left()) / col_width` ونسبة الشفافية رأسياً من `1.0 - ((pointer_pos.y - eq_rect.top()) / eq_rect.height()).clamp(0.0, 1.0)` (مع استيفاء الأعمدة البينية إذا تحرك الماوس بسرعة بين إطارين). بذلك يعمل السحب بالعرض (`Swipe / Curve Drawing`) بنعومة 100%!
    - العمود الأوسط `0` يمثل الفريم الحالي وتحته زر `X Reset` لإعادة ضبط إزاحة `Shift & Trace` وزر `Auto Falloff` لضبط تلاشي تدريجي تلقائي.

##### 2. مهمة `G.2` — ميزة `Shift & Trace` (`Out-of-Pegs` بدون اعتراض قلم الرسم):
- داخل نفس `OnionSkinSettings` (وداخل نفس قائمة `Onion Skin ▾` المنبثقة لمنع ازدحام الشريط):
  - **فصل وضع تحريك الخيال عن وضع الرسم بالقلم:** أضف حقلين منفصلين:
    1. `pub shift_trace_enabled: bool`: يطبّق الإزاحة (`offset: [f32; 2]`) والدوران (`rotation_deg: f32`) المحفوظين على خيال الـ `Onion Skin` أثناء الرسم العادي **دون اعتراض أحداث الماوس/القلم على الكانفس** (بحيث يرسم الفنان فوق الخيال المزاح بحرية تامة!).
    2. `pub shift_trace_editing: bool` (أو السلايدرات المباشرة `Shift X / Shift Y / Angle` داخل القائمة + زر `"Move Ghost on Canvas"`): لا يلتقط سحب الماوس على الكانفس لتحريك/تدوير الخيال إلا بينما يكون وضع `shift_trace_editing` نشطاً، وبمجرد إغلاقه يعود القلم للرسم فوراً مع بقاء الخيال في موضعه الجديد!
  - يُطبَّق تحويل Affine (`translation + rotation`) مباشرةً على رؤوس الـ `Mesh` الأربعة للـ Overlay Texture في `onion_skin.rs` بسرعة `60fps` دون لمس بكسلات أي `Cel` في المستند، مع زر **`Reset Shift & Trace`** يعيد (`offset = [0.0, 0.0], rotation_deg = 0.0`).

---
