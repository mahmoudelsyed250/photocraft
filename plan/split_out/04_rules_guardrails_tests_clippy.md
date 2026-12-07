# 0.4 ضوابط الحماية العملية المكتشفة (`egui_kittest`, `clippy -D warnings`, وحماية اختبارات Photoshop)

1. **حماية شريط الأشكال والـ Pen واختباراتها القائمة (`crates/ui-egui/src/tools/vector_ui/`):**  
     
   - الشريط الحقيقي قائم في `crates/ui-egui/src/tools/vector_ui/options.rs::options_bar`: أدوات الأشكال (`is_shape_tool`: `Rectangle`, `EllipseShape`, `Triangle`, `Polygon`, `Star`, `Line`, `CustomShape`) تملك قائمة **`Mode`** معرفها `"shape-mode"`، وأدوات الـ Pen (`Pen`, `FreeformPen`, `CurvaturePen`) تملك قائمة **`Mode`** معرفها `"pen-mode"`.  
   - **اختبارات Photoshop التي يجب ألا تنكسر أبداً:**  
     - `crates/ui-egui/src/tools/vector_ui/pen_mode_menu_tests.rs` (\#12906): في المستندات العادية (بدون طبقة أنيميشن نشطة)، قائمة `Mode` لأداة `Tool::Pen` يجب أن تظل `[("Shape", enabled), ("Path", enabled), ("Pixels", disabled)]`، والافتراضي `vector_mode == "path"`، و`tool.reset` يعيده إلى `"path"`.  
     - `crates/ui-egui/src/tools/vector_ui/ellipse_path_menus_tests.rs` (\#13235): في المستندات العادية، الرسم بأداة شكل في وضع `Shape` يجب أن ينشئ طبقة `Shape`.  
   - **قاعدة العزل النطاقي (`Scoped Mode`):** متغيرا `ToolOptions::vector_mode` و`ToolOptions::shape_mode` مشتركان بين كل الطبقات؛ لذا يظل التفعيل التلقائي لوضع البكسلات نطاقياً (`TimelineUi::{anim_shape_mode, anim_vector_mode}` عبر `effective_shape_mode` / `effective_vector_mode` في `options.rs:297-308`) مشروطاً بكون `on_animation_layer(&app.session)` (`active_layer.video.is_some()`).  
   - الدوال المساعدة القديمة المستوردة في اختبارات Photoshop فقط (مثل `vector_ui::pen::shape_path_op` عند `pen.rs:767`) يجب أن تبقى موسومة بـ `#[cfg(test)]`، كما يُراعى أن أداة الخط `Tool::Line` بعرض `1 px` عبر `align_line_edges` تُسقط الإحداثي `y = 30.0` على صف البكسل `y = 29` (`(y - 0.5).floor()`).

   

2. **حماية بانل الـ Layers القائمة واختباراتها (`layer_row.rs`, `layer_row_ui.rs`, `layer_menu_ui.rs`):**  
     
   - **اختبارات القائمة المحمية:** `crates/ui-egui/src/panels/fx_drag_tests.rs` و`crates/ui-egui/src/panels/unsupported_marker_tests.rs`.  
   - لا تظهر شارة `ANIM`/`STATIC` (`Indicator::AnimBadge` في `layer_row_ui.rs:42`) ولا عنصر القائمة في `layer_menu_ui.rs:176` إلا عندما يكون `doc.timeline.is_some()`، مع حجز عرضها في `reserved_width_in(l, has_timeline)` (`layer_row_ui.rs:100`) ودفعها في `items` وضبط `clicked = true` عند النقر عليها (بنفس نمط `Indicator::FxTriangle` في `layer_row_ui.rs:266`).

   

3. **الاختصارات وحماية حقول النصوص (`crates/ui-egui/src/input/shortcut_dispatch.rs`):**  
     
   - قبل ربط أي اختصار لـ `animation.*` أو `timeline.*`، افحص جدول `shortcut_dispatch::bindings(app)` (`shortcut_dispatch.rs:49`) واختبارات `*_shortcut_tests.rs` للتأكد من خلوّ المفتاح وعدم سرقة اختصار أداة أو قائمة قائمة.  
   - يجب تمرير اختصارات التايملاين عبر `shortcut_dispatch` واحترام `Focus::of(ctx)` (`shortcut_dispatch.rs:142-159`: `ctx.text_edit_focused() || crate::layer_row_ui::rename_active(ctx) || crate::zoom_field::editing(ctx)` و`ctx.egui_wants_keyboard_input()`) — **ممنوع** التقاط مفاتيح التنقل مباشرةً عبر `ctx.input` الخام داخل `timeline_ui.rs` حتى لا يقلّب التايملاين أثناء كتابة رقم الفريم أو الـ `Step` أو أسماء الطبقات أو أرقام `Scene Settings`.  
   - للبانلات الثانوية (`Audio Studio` و`Camera Studio`): تحقق فعلياً من `panel_docking::checked`, `pointer_over_*`, و`shortcuts.rs` قبل افتراض وصول اختصارات لوحة المفاتيح لها.

   

4. **خطوط `egui_kittest` وتجنب رموز Unicode غير المضمّنة:**  
     
   - يعطّل PhotoCraft الخط الافتراضي `egui/default_fonts` ويحمل الخطوط المضغوطة عبر `PhotocraftApp::setup_context` (`crates/ui-egui/src/app/prefs.rs:53`).  
   - كل اختبار `Harness` يفتح واجهة في `ui-egui` يجب أن يستدعي `PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0])` مع حراسة تخطي الرسم قبل تحميل عائلة الخط `"medium"` (انظر `timeline_ui.rs:613`)، وإلا ينهار بـ: `No glyph for ... Installed fonts: []`.  
   - في أي زر أو نص واجهة جديد، **تجنّب تماماً** نصوص CJK ورموز Unicode غير المضمّنة في الخط الأساسي (مثل المثلثات والإيموجي والشرطة الطويلة)؛ استعمل دائماً نصوص ASCII/Latin قياسية عبر `tl!(...)` وأيقونات SVG الموثقة في `icon_data.rs` عبر `crate::icons::paint` / `crate::icons::button`.

   

5. **وضوح أسماء الوصول (`WidgetInfo` و`labelled_by`) وعدم تصفير حالة الواجهة:**  
     
   - لا تعطِ زرّين في نفس النافذة نفس اسم الوصول النصي في `WidgetInfo::labeled`؛ واربط كل `TextEdit` بعنوانه أو بمعرّف وصول فريد (`.labelled_by(...)` أو `WidgetInfo`) ليتمكن `egui_kittest` من استهدافه بدقة.  
   - أي حقل نصي يكتبه المستخدم يُحفظ نصه المؤقت في `TimelineUi` طول فترة تركيز الحقل (`has_focus`) ولا يُعاد تصفيره كل إطار.

   

6. **تحذير `clippy::doc_lazy_continuation` والبحث قبل الحذف:**  
     
   - في تعليقات التوثيق `///` ذات عدة أسطر، لا تجعل أي سطر ملتف يبدأ برقم متبوع بنقطة (`1.`) أو بشرطة (`-` ) إلا إذا أردت قائمة Markdown صريحة، وإلا يرفضه `clippy -- -D warnings`.  
   - قبل حذف أو تغيير توقيع أي دالة `pub` / `pub(crate)` بسبب `dead_code`، ابحث عنها نصياً بـ `Select-String` في كامل الـ crate بما فيها `*_tests.rs`؛ وإذا كانت مستعملة في الاختبارات فقط ضع عليها `#[cfg(test)]`.

   

7. **ترتيب الفحص الذهبي لتفادي إعادة ربط `photocraft-ui-egui` (\~2.5–3 دقائق):**  
     
   - أنهِ جميع تعديلات `ui-egui` أولاً ثم شغّل `cargo clippy -p photocraft-ui-egui --lib --tests -- -D warnings` (ومعه `cargo xtask layers` و`cargo xtask panel-commands` عند إضافة موديولات أو بانلات)، واترك `cargo test` للبوابة النهائية فقط.

   

8. **قائمة النجاح من المرة الأولى (`clippy`, `egui 0.37`, `Rust 1.99`, `panel-commands`, و`CelId::EMPTY`):**  
     
   - **التعقيد المعرفي (`clippy.toml`):** السقف الصلب `cognitive-complexity-threshold = 30`؛ قسّم أي دالة واجهة مركّبة منذ البداية إلى دوال مساعدة صغيرة تُرجع `()` وبحيث يبقى كل تعقيد `< 20` (كما أن إرجاع `()` يجنّب إيجابيات `xtask panel-commands` الكاذبة).  
   - **قواعد Rust `1.99.1` و`egui 0.37`:**  
     - استخدم `.is_multiple_of(n)` دائماً بدل `% n == 0`، و`.as_chunks::<4>().0` بدل `.chunks_exact(4)`، و`(a..b).contains(&x)` بدل `x >= a && x < b`.  
     - استعمل `egui::Id::unique(...)` (لا تستخدم `egui::Id::new` المهجورة)، و`egui::Panel::bottom(...)` قبل `CentralPanel` (بدل `TopBottomPanel`).  
     - في `ScrollArea`: الحقل `state.offset` خاص (`private`)؛ استدعِ دائماً الدالة `scroll_out.state.clamped_offset()` بأقواس.  
     - في السكرول والزوم بالماوس: استخدم `smooth_scroll_delta` (لا يوجد `raw_scroll_delta`)، لكن انتبه أن `egui 0.37` عند الضغط على `Ctrl + Wheel` يحوّل الحركة إلى `i.zoom_delta()` (`!= 1.0`) ويصفّر `smooth_scroll_delta`، وعند `Shift + Wheel` يحوّل الحركة الرأسية تلقائياً إلى `smooth_scroll_delta.x`.  
   - **تصدير الموديولات والأنواع وفخ `damage.rs`:** أي موديول أوامر جديد في `crates/engine/src/cmd/*_cmds.rs` يجب إعلانه وتسجيله في `cmd.rs` وإعادة تصديره بـ `pub use cmd::...` في `crates/engine/src/lib.rs`؛ وعند إضافة حقل إلى `Document` تذكّر `crates/engine/src/cmd/layer_multi_cmds/damage.rs` (`doc_pixels_equal` و`selection_only_change`)؛ نوع `Document.icc_profile` هو `Option<Arc<Vec<u8>>>`؛ ودالتا `photocraft_geom::Rect::width()` / `height()` تُرجعان `u32` (وليس `i32`)، كما أن `resp.widget_info(|| ...)` تستقبل `Fn` فأنشئ النصوص داخل الـ closure مباشرةً أو مرّر `.clone()`.  
   - **سلامة `CelId::EMPTY` وحتمية `TextInput`:** تحمل الخلية الفارغة `CelId::EMPTY` قيمة افتراضية `CelKind::Key`؛ لذا اشترط `!cid.is_empty()` في أي تنقّل بالنوع أو تقليص `Reduce`، واعرض حقول `Frame`/`Step` كـ `Label` أثناء فتح `Scene Settings` كي يبقى `query_all_by_role(Role::TextInput)` حتمياً.  
   - **قيد `craft_ui::ComboBox`:** يحظر `clippy::disallowed-types` استخدام `egui::ComboBox` (بسبب `egui#5225`)؛ استعمل `craft_ui::ComboBox::from_id_salt(egui::Id::unique(...))` بدلاً منه.  
   - راجع أيضاً `plan/split_out/06_egui_and_photocraft_gotchas.md` قبل أي تعديل في الواجهة أو الصوت أو التايملاين.