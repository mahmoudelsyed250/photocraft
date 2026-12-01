## 4. المواصفات الهندسية الكاملة للمراحل الثلاث الكبرى (بالترتيب والدوال والأسطر)

### المرحلة الكبرى 1 — قلب الرسم والتحريك وتجربة الأنيميتور *(صفر تعديل على `.pcraft` — الدفعة `1A` ثم `1B` ثم `1C` قبل المرحلة الكبرى 2)*

---

#### الدفعة `1A` — التايملاين المرن التفاعلي (`T.1`) + التوقيت وتصنيف الخلايا (`D`) + الحافظة والسلاسل (`E`)

##### 1. مهمة `T.1` — التايملاين المرن، شريط الفريمات الموحد ذاتي التمدد (بدون صف مسطرة منفصل)، الـ Scrubbing التفاعلي، والقفز المباشر للفريم والـ Step:
- **أ) التموضع المرن والتكبير/التصغير (`Docked Bottom / Resizable Floating` في `crates/ui-egui/src/panels/timeline_ui.rs` و`app/frame.rs`):**
  - استبدل استدعاء `analysis_ui::panel_window(..., 660.0)` المقيد (`.resizable(false)`) بنمطين مرنين محفوظين في `TimelineUi` (`pub docked_bottom: bool`, `pub float_size: [f32; 2]`, `pub docked_height: f32`):
    1. **وضع التثبيت السفلي (`docked_bottom == true` — فخ ترتيب الرسم في `egui`):**
       - في مكتبة `egui`، أي `TopBottomPanel::bottom` **يجب أن يُرسم قبل `CentralPanel` / `panels::dock_area`** حتى يقتطع مساحته من أسفل الكانفس ولا يركب فوقه!
       - لذلك افصل دالة **`timeline_ui::docked_panel(self, ui)`** واستدعها داخل `crates/ui-egui/src/app/frame.rs` (قبل السطر 334 وقبل `panels::dock_area` في السطر 342 عندما يكون `!home && self.ui.timeline.open && self.ui.timeline.docked_bottom`) لترسم `egui::TopBottomPanel::bottom("timeline_dock_bottom").resizable(true).min_height(125.0).default_height(160.0)`، بينما تبقى **`timeline_ui::windows(self, &ctx)`** في السطر 362 مسؤولة عن الوضع العائم (`!self.ui.timeline.docked_bottom`) وعن نافذة `Scene Settings`!
    2. **وضع النافذة العائمة المرنة (`docked_bottom == false` — الافتراضي عند الفتح لأول مرة لحماية أي اختبار يتوقع نافذة، أو قابلة للتبديل بزر أيقونة `"pin"` / `"maximize-2"` / `"chevron-down"` الموجودة فعلياً في `icon_data.rs` في ترويسة التايملاين بجانب زر `"x"`):** تُرسم كـ `egui::Window::new(tl!("Timeline")).id(egui::Id::new("photo-panel-timeline")).resizable(true).collapsible(false).title_bar(false).default_size([720.0, 170.0]).min_size([460.0, 140.0])`.
  - **قاعدة عدم تحرك النافذة أثناء السحب على الفريمات:** في الوضع العائم، لا يُسمح بسحب موقع النافذة إلا من شريط الترويسة العلوي (`header_rect` عبر `ui.interact(..., Sense::drag())`)، بينما منطقة شريط الفريمات تستهلك السحب (`Sense::click_and_drag()`) فلا تتحرك البانل أبداً عند سحب الماوس فوق الفريمات!
  - **الحفاظ على توافق اختبارات `panel_docking`:** أبقِ `app.ui.timeline.open` و`"timelineOpen"` في `dock.rs` وسلوك `"Motion"` في `menus/invoke.rs:943` دون تغيير.
  - **التصميم الموحد المضغوط للشريط (`Unified Single-Row Frame Strip` بدون صف مسطرة منفصل):**
    - لمنع ازدحام التايملاين بصفوف إضافية، **لا تنشئ صف مسطرة علوي منفصل فوق الفريمات**؛ بدلاً من ذلك، يكون كل فريم (أو بلوك ممتد `Instance Block`، وكذلك كل خانة فريم فارغة `CelId::EMPTY`) متكاملاً ذاتياً (`CELL_H = 38.0`):
      - **الشريط العلوي داخل الفريم نفسه (`Top Sub-Header = 14.0 px`):** يُرسم في كلٍّ من الفريمات المرسومة والفريمات الفارغة (`CelId::EMPTY`) ليعرض أرقام الدقات الزمنية (`1 | 2 | 3 | 4`) متصلة داخل رأس الفريم مباشرةً مع تظليل رقم الفريم الحالي (`tl.current`) ونطاق العمل (`work_start..work_end`) بحيث لا ينقطع الـ `Scrubbing` أبداً عند المرور فوق فريمات فارغة. *(وفي المرحلة `2B` عند إضافة صفوف متعددة لـ `Layer Folders`، يظهر شريط الأرقام `14.0 px` في الصف العلوي فقط منعاً لتكراره فوق كل طبقة).*
      - **جسم الفريم (`Bottom Body = 24.0 px`):** يعرض اسم/رقم الرسمة (`#1`, `#2`) ولون نوعها (`Key / Breakdown / InBetween`)، وموجة الصوت المدمجة في خلفيته عند تفعيل الصوت لاحقاً في `2A`، ومقبض التمديد الذاتي المرسوم هندسياً في طرفه الأيمن.
- **ب) التمرير الأفقي الافتراضي (`Virtualized ScrollArea::horizontal`)، البلوكات الطويلة، تتبع المؤشر (`Auto-Scroll`)، وزوم الخانات (`Ctrl + Wheel` + Slider بدون تعارض):**
  - أضف في `TimelineUi`: `pub cell_pitch: f32` (الافتراضي `18.0`، النطاق `10.0..=48.0`) و`pub last_scrolled_frame: Option<usize>`.
  - تخلَّ عن السقف الثابت `STRIP_MAX_CELLS = 120` في `strip_window`؛ غلّف شريط الفريمات داخل `egui::ScrollArea::horizontal().id_salt("timeline-strip-scroll").auto_shrink([false, false])`.
  - **قاعدة الـ Virtualization مع البلوكات الممتدة الطويلة:** عند حساب نطاق الفريمات المرئية داخل `clip_rect` (`first_visible..=last_visible`)، إذا كان `first_visible` يقع في منتصف بلوك `Hold` ممتد (مثلاً بلوك يبدأ عند فريم 5 وينتهي عند 300 بينما `first_visible = 150`)، **ارجع ببداية رسم ذلك البلوك إلى أوله الحقيقي (`head_frame`) وامتد لنهايته (`tail_frame`)** (أو قص رسم مستطيله على `clip_rect` مع إبقاء عنوانه `#1` ومقبض طرفه الأيمن في مكانهما الصحيحين).
  - **تتبع الـ Playhead تلقائياً (`Auto-Scroll to Playhead`):** عندما يتغير `tl.current` عن `last_scrolled_frame` (أثناء التشغيل `Play`، أو التقليب بالكيبورد، أو كتابة رقم الفريم المباشر) ولم يكن المستخدم يسحب شريط التمرير بيده، استدعِ `ui.scroll_to_rect(playhead_cell_rect, None)` وحدّث `last_scrolled_frame = Some(tl.current)` ليبقى المؤشر مرئياً دائماً على الشاشة.
  - **قاعدة الزوم والتمرير بدون تعارض (`Zero-Conflict Wheel / Zoom`):** فقط عندما يكون مؤشر الماوس داخل مستطيل شريط الفريمات (`ui.rect_contains_pointer(strip_rect)`):
    1. **`Ctrl + عجلة الماوس` (`modifiers.command || modifiers.ctrl`):** يستهلك حدث التمرير ويكبّر/يصغّر `cell_pitch` بنعومة ضمن `10.0..=48.0` دون التأثير على زوم الكانفس.
    2. **عجلة الماوس العادية (بدون `Ctrl`):** تمرر شريط الفريمات أفقياً يميناً ويساراً.
    3. كما يتوفر **سلايدر مرن (`Timeline Zoom / Cell Width`)** داخل قائمة إعدادات التايملاين المضغوطة (`[⚙ ▾]` بأيقونة `"sliders-horizontal"`) للتحكم اليدوي بالماوس.
- **ج) مصفوفة فض الاشتباك الصارمة لمناطق الفريم الواحد (`Zero-Conflict Hit-Zones inside the Single Frame Block`):**
  - لمنع أي تعارض بين `Scrubbing` و`Self-Stretch` و`Shift+Drag` و`Range Move`، يُقسَّم مستطيل كل بلوك فريم (`height = 38.0`) هندسياً إلى 3 مناطق تفاعل معزولة تماماً:
    1. **المنطقة 1 — الشريط العلوي لأرقام الدقات داخل الفريم (`Top 14.0 px Header Band`):**
       - النقر أو السحب بالزر الأيسر هنا يعمل **دائماً وحصرياً كـ تقليب تفاعلي حي (`Interactive Scrubbing`)** عبر كل الفريمات (المرسومة والفارغة) دون أن يحرك الفريمات أو يمطها أبداً!
    2. **المنطقة 2 — مقبض التمديد الذاتي في الطرف الأيمن السفلي لجسم الفريم (`Bottom-Right Self-Stretch Grip`، بعرض `6.0 px` وارتفاع `24.0 px` عندما يكون `cell_pitch >= 14.0` والفريم غير فارغ):**
       - **تنبيه مهم (`egui_kittest`):** ارسم شكل مثلث المقبض في الزاوية السفلية اليمنى **هندسياً عبر `ui.painter().add(egui::Shape::convex_polygon(...))` بألوان `theme::Tokens`** — **ممنوع** رسمه كحرف نصي Unicode `"◢"` حتى لا ينهار `egui_kittest` بـ `No glyph`!
       - عند وقوف الماوس عليه يتغير المؤشر إلى `egui::CursorIcon::ResizeHorizontal`؛ وسحبه لليمين أو اليسار يمط أو يقصّر **الفريم نفسه ذاتياً كمساحة وقت متصلة** (انظر آلية `Smart Self-Stretch` في `D.2.هـ`).
    3. **المنطقة 3 — وسط جسم الفريم (`Body Center Area`):**
       - `Click` عادي = يحدد الفريم وينقل الـ Playhead إلى الدقة الفرعية المقابلة.
       - `Shift + Click` أو `Shift + Drag` = يحدد نطاق الفريمات (`anchor..=hovered_frame`).
       - `Ctrl + Click` = يضيف/يزيل الفريم من التحديد المتعدد.
       - `Drag` على خلية ضمن تجميعة متصلة محددة مسبقاً (`selected_frames.len() > 1 && is_contiguous(&selected_frames) && selected_frames.contains(&at)` بدون `Shift/Ctrl`) = ينقل النطاق (`Range Move`) مع معاينة بصرية، ويرسل `animation.range.move` مرة واحدة فقط عند `drag_stopped()` (خطوة `Undo` واحدة).
       - `Drag` عادي على خلية غير محددة في تجميعة = يعمل كـ `Interactive Scrubbing` سلس.
       - `Right-Click` = يفتح قائمة الفريم السياقية المباشرة.
  - **تقييد معدل الـ `Scrubbing` (منع تجمّد الكانفس):** يحسب الفريم المستهدف `target` من أحدث موضع للماوس في الإطار الحالي، ولا يرسل `("timeline.setFrame", json!({ "frame": target }))` إلا **مرة واحدة كحد أقصى في إطار الـ egui الواحد وفقط إذا كان `target != tl.current`**.
- **د) حقل كتابة رقم الفريم المباشر (`Frame [ 15 ] / 21`) وحقل كتابة رقم الـ Step المباشر (`[-] Step [ 2 ] [+]`):**
  - **في شريط النقل العلوي (`timeline_ui.rs:400`):** بدلاً من النص الميت `Frame 1 / 21`، اعرض `tl!("Frame")` ثم حقل `egui::TextEdit::singleline` مضغوط (`desired_width(38.0)`) يعرض `(tl.current + 1).to_string()` (مخزن في `TimelineUi::frame_input: String` أثناء عدم التركيز)، يليه `/ {tl.duration}`. عندما يكتب المستخدم رقماً (مثلاً `15`) ويضغط `Enter` أو يفقد الحقل التركيز (`lost_focus`)، يتم تحويله بأمان (`n.clamp(1, tl.duration) - 1`) وإرسال `("timeline.setFrame", json!({ "frame": target }))` فوراً! (وطالما الحقل في حالة تركيز `text_edit_focused()`، فإن `Focus::of(ctx)` في `shortcut_dispatch.rs` يعطل اختصارات الكيبورد تلقائياً لمنع أي تعارض).
  - **في شريط الـ Step (`timeline_ui.rs:302`):** بجانب زري `-` (`"Shorter drawing step"`) و`+` (`"Longer drawing step"`)، اجعل رقم الـ `Step` نفسه حقل `egui::TextEdit::singleline` مضغوطاً (`desired_width(26.0)`) مخزناً في `TimelineUi::step_input: String`؛ عند كتابة أي رقم من `1` إلى `24` (`MAX_STEP`) والضغط على `Enter` أو `lost_focus`، يرسل `("animation.setStep", json!({ "step": n }))` فوراً دون الحاجة لتكرار النقر على `+`.
- **هـ) تشغيل منطقة العمل (`Loop Work Area` عبر `work_start..work_end` الموجودة في `Timeline`):**
  - في حلقة التشغيل (`timeline_ui.rs:593`)، بدلاً من `(t.current + 1) % t.duration.max(1)`، احترم نطاق العمل:
    ```rust
    let start = t.work_start.min(t.duration.saturating_sub(1));
    let end = t.work_end.clamp(start + 1, t.duration);
    let next = if t.current + 1 >= end || t.current < start { start } else { t.current + 1 };
    ```
  - وفي قائمة إعدادات التايملاين المضغوطة `[⚙ ▾]`، أتح ضبط `Work Area Start / End` (أو `"Set Work Area to Selection"` / `"Reset Work Area to Full Scene"`) التي تستدعي الأمر الموجود أصلاً `timeline.setProps { "workStart": .., "workEnd": .. }` (`crates/engine/src/cmd/timeline_cmds.rs:107`).

---
