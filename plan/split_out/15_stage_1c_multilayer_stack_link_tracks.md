#### الدفعة `1C` — التايملاين متعدد الطبقات المرن (`Hybrid Single-Row + On-Demand Stack View`)، منظار الفريم، وربط التوقيت `Link Tracks` *(الأولوية الفورية قبل المرحلة الكبرى 2 — صفر تعديل على `.pcraft` و`crates/doc`)*

##### 1. مهمة `T.2` — شارة التكدّس الثابتة في الوضع المضغوط (`Single Row`) ومنظار الفريم (`Frame Cross-Section Popover`):
- **مؤشر ثابت الحجم بدون إفساد شكل الفريم (حتى مع `20+` طبقة):**
  - في وضع `SingleRow` الافتراضي، يُحسب لكل عمود مرئي فقط في النطاق (`draw_start..=draw_end`) عدد طبقات الأنيميشن التي تملك خلية غير فارغة `!cid.is_empty()` عند ذلك الفريم عبر `drawn_layers_at_frame(doc, frame)`.
  - إذا كان العدد `>= 2` (أي توجد طبقات أخرى مرسومة في نفس الفريم غير طبقة أو مع الطبقة الحالية): يُرسم أسفل الخلية (داخل `body_rect` بدون أي زيادة في ارتفاع الشريط) **بار رفيع `2.0 px`** بلون مميز من `theme::Tokens` (`t.accent_text` / `t.accent_border`) مع **كبسولة رقمية مضغوطة ثابتة العرض (`3L`, `20L`)** في الزاوية العلوية/السفلية للخلية (لا تتضخم ولا ترسم نقاطاً متراكبة أبداً مهما كان عدد الطبقات!)، مع Tooltip عند Hover يسرد أول `5` أسماء طبقات (+ `+N more`).
- **منظار الفريم السريع (`Frame Cross-Section Popover`):**
  - النقر على الكبسولة الرقمية (`3L`/`20L`) أو `Alt+Click` على خلية فريم في وضع `SingleRow` يفتح نافذة منبثقة خفيفة (`TimelineUi::popover_frame: Option<usize>` كـ `egui::Window` صغير بـ `Id::unique("timeline-cross-section")`, `title_bar(false)` بإغلاق تلقائي عند الاختيار أو زر `"x"` وبسقف ارتفاع داخلي `ScrollArea::vertical().max_height(210.0)` للتحمل السلس مع 20+ طبقة).
  - يعرض المنظار **الطبقات المرسومة في ذلك الفريم فقط**: مؤشر الطبقة النشطة + زر العين (`layer.setProps` لإظهار/إخفاء الطبقة) + اسم الطبقة + شارة تصنيف الخلية (`K/B/I`).
  - النقر على أي صف داخل المنظار يرسل فوراً `timeline.setFrame` + `layer.select` (إن اختلفا) لتتحول الرسمة للطبقة المطلوبة في ضغطة واحدة.

##### 2. مهمة `T.3` — وضع التكدّس متعدد الصفوف وقت اللزوم (`On-Demand Multi-Track Stack View`) وفلتر `At Current Frame`:
- **حالة الواجهة في `TimelineUi` (`crates/ui-egui/src/panels/timeline_ui.rs`):**
  - أضف:
    ```rust
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub enum TimelineViewMode {
        #[default]
        SingleRow,
        StackAll,
        StackAtFrame,
    }
    ```
  - وحقول داخل `TimelineUi`:
    - `#[serde(default)] pub view_mode: TimelineViewMode` (`SingleRow` افتراضياً لحماية جميع اختبارات `timeline_ui` القديمة والحفاظ على الهدوء البصري).
    - `#[serde(default)] pub stack_names_collapsed: bool` (زر أيقونة صغير في زاوية رأس الجدول لطي/إظهار عمود أسماء الطبقات بين `128.0 px` و`28.0 px` لمنح كامل العرض للفريمات عند الرغبة).
    - `#[serde(default)] pub stack_include_static: bool` (خيار اختياري داخل قائمة العرض لإظهار الطبقات الـ `STATIC` كخط زمني مرجعي داخل الـ Stack عند الحاجة، وافتراضيه `false` للتركيز على طبقات الأنيميشن).
    - `#[serde(default)] pub link_tracks: bool` (`false` افتراضياً).
    - `#[serde(default, skip)] pub popover_frame: Option<usize>` و`#[serde(default, skip)] pub stack_scroll: egui::Vec2`.
- **توسيع مرونة الدوكينج المرن (`docked_panel` و`floating` في `timeline_ui.rs`):**
  - رفع أقصى ارتفاع مسموح عند الضم السفلي `docked_panel` من `360.0` إلى `480.0` (وعند الطفو `min_size` مرن مع `.resizable(!locked)`)، مع الحفاظ على إمكانية تصغير اللوحة إلى ارتفاع ضيق (`130..160 px`) والتمرير الرأسي داخل صفوف الـ 20+ طبقة بكل حرية.
- **التبديل المضغوط المتناغم بصرياً مع ثيم PhotoCraft:**
  - في شريط أدوات التايملاين، زر أيقونة مضغوط واضح (`"panels-top-left"` + `"chevron-down"` المسجلتان فعلياً في `icon_data.rs`) يفتح اختيار الوضع: `Single Row` | `Stack: All Tracks` | `Stack: At Current Frame` + خيار `Include Static Layers`. *(ممنوع استخدام رموز Unicode غير مضمّنة؛ وكل الألوان من `theme::Tokens` تماماً مثل بلوكات `1A`).*
- **تخطيط وضع التكدّس (`StackAll` و`StackAtFrame`) مع التثبيت الثنائي والـ `2D Virtualization`:**
  1. **التصفية الديناميكية:**
     - `StackAll`: يعرض جميع طبقات الأنيميشن في المستند (بنفس ترتيب المكدس الأعلى للأسفل كما في لوحة Layers، عبر `doc.walk().into_iter().rev()`, مع دعم `stack_include_static`).
     - `StackAtFrame`: يعرض **حصراً** الطبقات التي تحتوي على خلية مرسومة (`!cid.is_empty()`) عند `tl.current` (مع إبقاء الطبقة النشطة الحالية ظاهرة أيضاً حتى لو كان إطارها فارغاً لكي يتمكن الفنان من الرسم عليها فوراً). عند تحريك المؤشر من فريم `5` لفريم `10` تتغير الصفوف المعروضة تلقائياً في اللحظة نفسها!
  2. **شريط أرقام الفريمات العلوي المثبّت الواحد (`Sticky Top Beat Ruler = 16.0 px`):**
     - يُرسم **صفاً واحداً فقط في أعلى منطقة التكدّس** (لا يتكرر فوق كل طبقة أبداً)، ويدعم النقر والسحب (`Interactive Scrubbing`) متزامناً مع إزاحة `scroll.x` وبنفس `cell_pitch` (`10..=48 px`).
  3. **عمود الطبقات الجانبي المثبّت (`Sticky Left Track Header`: `128.0 px` أو `28.0 px` عند الطي):**
     - لكل صف مرئي (`ROW_H = 26.0` — متراص وأنيق حتى تظهر أكبر عدد ممكن من الطبقات في المساحة الصغيرة):
       - شريط نشط يساري `3.0 px` بلون `t.accent` للطبقة النشطة فقط.
       - أيقونة العين `"eye"` / `"eye-off"` (`14 px`) للتشغيل/الإخفاء السريع عبر `("layer.setProps", json!({ "layer": id, "visible": !vis }))`.
       - نقطة تفعيل/كتم `Onion Skin` المرتبطة مباشرةً بـ `onion.muted_layers` (عندما يكون `Light Table` مفعلاً أو دائماً).
       - اسم الطبقة مختصراً (`clip_rect`) في الحالة غير المطوية، والنقر على الرأس يحدد الطبقة فوراً (`layer.select`).
  4. **شبكة الخلايا ثنائية الأبعاد (`2D Virtualized Cells`):**
     - في كل صف ظاهر رأسياً فقط (`first_row..=last_row`) وللبلوكات المرئية أفقياً فقط (`draw_start..=draw_end`):
       - طبقات الفيديو ترسم بنفس منطق البلوكات المتصلة من `1A` (`paint_drawn_block` / `paint_empty_slot` بدون تكرار سطر الأرقام العلوي داخل الخلايا!) مع تلوين `Key / Breakdown / InBetween` ومقبض المط الذاتي للطبقة النشطة والخط الرأسي الكامل للـ Playhead عبر كل الصفوف!
       - النقر على أي خلية في أي صف `(layer_id, frame)` ينفذ `timeline.setFrame` + `layer.select` في نفس الدورة (`apply_collected` عبر قائمة أوامر `actions: Vec<(&'static str, Value)>`) فتنتقل فوراً للطبقة والفريم بضغطة واحدة.
     - قواعد عجلة الماوس (`Zero-Conflict Wheel`): فوق منطقة الصفوف: عجلة عادية = تمرير رأسي عبر الـ 20+ طبقة، `Shift + Wheel` (أو فوق شريط الأرقام العلوي) = تمرير أفقي للفريمات، و`Ctrl + Wheel` = زوم الخانات `cell_pitch`.

##### 3. مهمة `T.4` — ربط التوقيت عبر الطبقات (`Link Tracks` في `crates/engine` — خطوة `Undo` واحدة):
- أضف معاملاً اختيارياً **`"linked"?: bool`** (افتراضيه **`false`** صراحةً لحماية جميع اختبارات `animation_cmds.rs` و`animation_clipboard_cmds.rs` القائمة بنسبة 100%) في الأوامر:
  - `animation.hold`
  - `animation.reduceHold`
  - `animation.cel.stretch`
  - `animation.frame.insert`
  - `animation.frame.delete`
- عند استدعاء أي من هذه الأوامر مع `"linked": true`:
  - تطبّق التعديل التوقيتي (تمديد الـ Hold / تقليص الـ Hold / المط / إدراج فريم / حذف فريم) عبر **جميع طبقات الأنيميشن غير المقفلة (`let locks = doc.effective_locks(layer.id); !locks.all && !locks.position`)** عند نفس الموضع الزمني ضمن خطوة `s.edit` واحدة (ضغطة `Ctrl+Z` واحدة تعيد كل الـ 20 طبقة متزامنة)، مع التحقق من سقف `MAX_FRAMES = 100_000` ومزامنة `Timeline.duration` عبر `sync_other_video_lengths` وإرجاع `Err` فوراً عند أي معامل عدائي (`panic_hunt`).
- في واجهة التايملاين (`timeline_ui.rs`): زر أيقونة مضغوط (`"link"` من `icon_data.rs`) بجانب أزرار التوقيت يضيء بلون `t.accent` عند تفعيل `TimelineUi::link_tracks` ويمرر `"linked": app.ui.timeline.link_tracks` عند الضغط على `H` أو `R` أو سحب مقبض المط أو كليك يمين Insert/Delete Frame!

##### 4. بوابة التحقق السريع والاختبارات المطلوبة للدفعة `1C`:
- **اختبارات المحرك (`crates/engine/src/cmd/animation_cmds.rs` و`animation_clipboard_cmds.rs`):** التحقق من تعديل جميع طبقات الفيديو في خطوة `Undo` واحدة عند `"linked": true` وبقاء السلوك الفردي عند `"linked": false`/غيابه، ورفض المدخلات العدائية.
- **اختبارات الواجهة (`crates/ui-egui/src/panels/timeline_ui.rs`):** التحقق من حساب `drawn_layers_at_frame` (مع `20` طبقة)، وفتح منظار الفريم السريع، وتصفية الصفوف في `StackAll` و`StackAtFrame`، وطي عمود الأسماء، والانتقال المزدوج `(layer, frame)` بضغطة واحدة.
- **الفحص السريع الإلزامي للدفعة `1C`:** `cargo clippy -p photocraft-engine -p photocraft-ui-egui --lib --tests -- -D warnings` + `cargo xtask layers` + `cargo xtask panel-commands`، ثم تسليم `plan/pending/03_stage_1c_multilayer_stack_link_tracks_checklist.md`.

---
