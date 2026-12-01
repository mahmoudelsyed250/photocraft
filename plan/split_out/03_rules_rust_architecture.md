### 0.3 القواعد المعمارية الصارمة للكود
1. **Rust فقط (بدون JS/TS/Tauri/WebView):** التطبيق مبني بـ `egui`/`eframe` على `wgpu`. اسم المنتج في النصوص الظاهرة للمستخدم يُكتب دائماً `PhotoCraft` (PascalCase)، وفي الكود والمسارات `photocraft-*` (lowercase).
2. **تسلسل الطبقات الصارم (`cargo xtask layers`):**
   ```text
   crates/
     geom, color, raster            L0 foundation (geometry, pixel formats + blend math, COW tiles)
     psd, codecs                    L0 standalone format crates (no workspace deps)
     tablet                         L0 pen tablet input (the ONLY crate with isolated unsafe in macos.rs/windows.rs)
     doc                            L1 document model (layers, masks, adjustments, effects, video/timeline: pure data)
     ops, paint, algo, text, vector L2 history, brush engine, imaging algorithms, type engine, paths/shapes
     compose, gpu, format           L3 CPU compositor (oracle), wgpu compositor, .pcraft native format
     io, plugins                    L4 document <-> PSD / flat formats; sandboxed Wasm plug-ins
     engine                         L5 Session + command registry (every user action is a command)
     ui-egui, automation            L6 thin egui shell (calls engine commands by id only); MCP server
   apps/
     photocraft                     desktop app (eframe/wgpu)
     photocraft-cli                 headless CLI
   ```
   - **ممنوع** اعتماد أي crate تحت `ui-egui` (من L0 إلى L5) على `egui` أو `eframe` أو `winit` أو `rfd`.
3. **منع الانهيار ومعالجة المدخلات العدائية (`Zero Panics` & `panic_hunt`):**
   - **ممنوع** استخدام `unwrap()`, `expect()`, `panic!`, `unreachable!`, `todo!`, `unimplemented!` في الكود الإنتاجي (مسموح في `#[cfg(test)]` فقط). الكود الإنتاجي محمي بـ `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]`.
   - **ممنوع `unsafe`** في كل المشروع (باستثناء `crates/tablet`).
   - **المدخلات عدائية (`panic_hunt`):** اختبارات `crates/engine/tests/panic_hunt.rs` تغذي كل أمر مسجل في `command_specs()` بقيم فارغة `{}`، سالبة (`-9`, `-1e5`)، ضخمة (`1e9`, `999999`)، مصفوفات فارغة `[]`، وأنواع خاطئة، مع مهلة زمنية `DEADLINE = 4s` لكل أمر.
   - اقرأ الحقول بـ `.get(...)` بدلاً من الفهرسة `[i]`/`[a..b]`، استعمل `checked_*` / `saturating_*` للأطوال والإزاحات، تحقّق من القسمة على صفر ومن `.is_finite()`، وطبّق السقوف الفعلية (`MAX_FRAMES = 100_000`, `MAX_INSERTED_FRAMES = 10_000`, `MAX_HOLD = 10_000`, `MAX_STEP = 24`, `MAX_FPS = 1000.0`). أي خطأ أو مدخل غير صالح يجب أن يعيد `Err(...)` فوراً مع الحفاظ على المستند سليماً.
   - **الأقفال (`Locks`):** عالج `PoisonError` عبر `.unwrap_or_else(PoisonError::into_inner)`.
   - **ملحوظة مهمّة عن `panic_hunt`:** في `Session::execute` (`crates/engine/src/session/execute.rs:105`)، المحرك يستدعي `(spec.enabled)(self)` قبل `(spec.run)(self, params)`. في `panic_hunt::fresh()`، المستند المبدئي لا يحتوي على `Timeline` ولا طبقة فيديو (`video.is_none()`)، لذلك أي أمر يشترط `has_video` أو `has_timeline` في `enabled` سيرفض المدخلات بأمان عند البوابة، ولكن **يجب أيضاً** أن يتحقق `run` نفسه من كل المعاملات ويعيد `Err` دون `panic` أو `hang` حتى عند استدعائه على مستند به Timeline.
4. **الأوامر هي بوابة كل سلوك (فحص `cargo xtask panel-commands`):**
   - كل سلوك جديد للمستخدم يُعرَّف كأمر في المحرك (`crates/engine/src/cmd/*_cmds.rs`) ويُسجَّل في **`crates/engine/src/cmd.rs`** (حيث يُعلن الموديول في أول `cmd.rs` ويُضاف `v.extend(crate::<module>::specs());` عند السطر ~1459). *(تنبيه: لا يوجد ملف على القرص باسم `crates/engine/src/commands.rs`؛ الملف الفعلي هو `crates/engine/src/cmd.rs` ويُعاد تصديره في `lib.rs` كـ `pub use cmd as commands;`).*
   - **قاعدة `cargo xtask panel-commands` (`xtask/src/panel_commands.rs`):** الفاحص النصي يمسح كل ملف غير اختباري داخل `crates/ui-egui/src`. داخل أي `if ... .clicked()` / `.changed()` / `.dragged()` / `.double_clicked()` / `.secondary_clicked()` (أو متغير محلي ممسوك من استدعاء مماثل):
     - **ممنوع** استدعاء `active_mut()`, أو `Arc::make_mut` على `doc`, أو `session.undo/redo/select_layer/add_document/close(...)`, أو الكتابة في `app.session.tools.*`.
     - **الالتزام:** كل فعل يغيّر المستند أو الطبقات أو التاريخ يمر حصراً عبر معرف أمر في المحرك (`app.run(id, params)`، أو `actions.push((id, params))` في صفوف الطبقات، أو `act = Some((id, params))` / قائمة أوامر في لوحة التايملاين).
5. **سياسة التصميم المضغوط والبديهي للتايملاين (قرار المالك الملزم لكل المراحل):**
   - **ممنوع** تكديس أزرار نصية عريضة دائمة تسرق مساحة شريط التايملاين.
   - كل ميزة قائمة أو قادمة على التايملاين (مثل قائمة `Capture Visible` في دورة C، وكذلك `Onion Skin & Shift-Trace`, `Cel Kind`, `Import Image Sequence`, `Timeline View Settings`) تُعرض في الشريط كـ **أيقونة واضحة مضغوطة (أو أيقونة + `▾`)**:
     - عند **Hover**: يظهر Tooltip توضيحي يشرح وظيفتها ومتى تُستخدم.
     - عند **Click**: تفتح قائمة `egui::Popup::menu` (مع `PopupCloseBehavior::CloseOnClickOutside`) تحتوي على السلايدرات المرنة (Sliders) والخيارات ومربعات الاختيار الخاصة بها.
   - أما العمليات على الفريم أو النطاق المحدد (`Copy / Cut / Paste / Reverse / Cycle / Set Kind / Insert / Delete Frame`) فتكون متاحة مباشرةً عبر **كليك يمين (`Right-Click Context Menu`) على خلايا الفريمات في الشريط** بالإضافة للاختصارات، حتى لا يضطر الفنان للصعود بالماوس لأعلى اللوحة.
6. **ألوان الواجهة وأحجامها عبر `theme::Tokens` والأيقونات عبر `icon_data.rs`:**
   - كل ألوان الواجهة، خلفيات وصبغات الشارات (`ANIM`/`STATIC` وتصنيفات `Key`/`Breakdown`/`InBetween` وتحديد الفريمات)، الحدود، وأنصاف الأقطار تأتي دائماً من `theme::Tokens` (`Tokens::get(ctx)`) — **ممنوع** كتابة ألوان RGB أو زوايا كأرقام ثابتة متجاهلة الثيم.
   - **فخ أسماء الأيقونات (`crates/ui-egui/src/icon_data.rs`):** الدالتان `crate::icons::button` و`crate::icons::paint` لا تقبلان إلا أسماء الأيقونات الـ 185 المسجلة فعلياً في `crates/ui-egui/src/icon_data.rs` (أو إضافة SVG جديد داخل `icon_data.rs` عند الضرورة). من الأيقونات الموجودة فعلياً والجاهزة للاستخدام:
     `"play"`, `"pause"`, `"square"`, `"chevron-left"`, `"chevron-right"`, `"chevron-down"`, `"chevron-up"`, `"plus"`, `"minus"`, `"copy"`, `"trash"`, `"eraser"`, `"unlink"`, `"link"`, `"stamp"`, `"layers"`, `"eye"`, `"eye-off"`, `"diamond"`, `"circle"`, `"circle-dot"`, `"circle-dashed"`, `"scissors"`, `"folder"`, `"folder-open"`, `"folder-plus"`, `"move"`, `"arrow-left-right"`, `"sparkles"`, `"wand"`, `"wand-sparkles"`, `"sliders-horizontal"`, `"zoom-in"`, `"zoom-out"`, `"ruler"`, `"x"`, `"ellipsis"`, `"maximize-2"`, `"pin"`, `"panel-left"`, `"panel-right"`, `"panels-top-left"`.
     *(ممنوع استدعاء اسم أيقونة غير موجود في `icon_data.rs` مثل `"onion"` أو `"key"` أو `"film"` أو `"dock"` أو `"maximize"` دون تعريفه في `icon_data.rs` أولاً).*
7. **تعدد صيغ الألوان وعمق البت:** البكسلات قد تكون `8-bit`, `16-bit`, أو `32f`، ونماذج الألوان قد تكون `RGB`, `Grayscale`, `CMYK`, `Lab`. لا تفترض `u8` أو `sRGB` في أي مسار عام؛ استخدم دوال التحويل الجاهزة في المحرك (`Surface::convert(target_format)` و`crate::color_cmds::convert_document` التي تمر عبر `craft-cms`).
8. **توافق الحفظ (`.pcraft` / `photocraft-format`):**
   - يفشل `crates/format` في الترجمة عمداً إذا أضيف حقل إلى `photocraft_doc`. أي تعديل على هياكل `crates/doc` (مؤجل للمرحلة الكبرى 2 فقط: `H` و`F`) يتطلب موافقة صريحة من المالك أولاً، ثم تحديث `crates/format/src/manifest.rs` و`crates/format/src/convert.rs` مع `#[serde(default)]`.
   - **قاعدة التوافق العكسي (`frames` في `VideoDataM`):** عند أي تعديل مستقبلي لصيغة `.pcraft` في المرحلة الكبرى 2، يجب أن تستمر `crates/format/src/convert.rs::video_m` (السطر 116) في كتابة الحقل القديم `frames` (`VideoDataM::frames`) بجانب `cels` و`exposure` مع تساوي الطول (`m.frames.len() == video.exposure.len()`, المفحوص عند `convert.rs:401`) كي تفتح الإصدارات الأقدم الملفات المحفوظة دون تلف.
9. **الحفاظ على Parity و`menu_catalog.rs`:**
   - أبقِ أوامر `animation.*` الجديدة خارج `crates/ui-egui/src/menu_catalog.rs`.
   - لا تخفّض قيمة `FLOOR` في `crates/ui-egui/src/parity.rs`، ولا تحذف أو تعيد تسمية أي أمر قائم في المحرك.
10. **قيود إضافية:** التوقيت يمر عبر `chrono`؛ ممنوع إضافة مكتبات خارجية جديدة دون التحقق من رخصتها (`MIT`, `Apache-2.0`, `BSD-*`, `ISC`).
