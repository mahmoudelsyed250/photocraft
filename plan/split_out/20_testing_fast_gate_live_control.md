# 5\. البوابة الإلزامية السريعة للاختبارات ووصفة الفحص الحي عبر `--control`

## 5.1 خطة التشغيل: الفحص السريع مقابل البوابة النهائية الشاملة

1. **الفحص السريع الإلزامي عقب إنهاء التعديلات (`Fast Sanity Gate` — \~60–120 ثانية فقط، بسقف أقصى 6 دقائق و4 محاولات `clippy` كحد أقصى (وحد أقصى 5 ملفات قراءة للتحقيق في أي فشل) بدون أي حلقات بحثية):**  
     
   - بعد إنهاء جميع التعديلات، شغّل هذه الأوامر الثلاثة المباشرة فقط على الـ crates المعدّلة وحدها (لأن `cargo clippy --lib --tests` يفحص الإنتاج والاختبارات بدون ربط `.exe` الاختبارات الثقيل تحت `[profile.test]` Optimized):

```
$env:CARGO_HOME="D:\Rust\cargo"; $env:RUSTUP_HOME="D:\Rust\rustup"; $env:PATH="D:\Rust\cargo\bin;$env:PATH"
cargo clippy -p <ONLY_MODIFIED_CRATES> --lib --tests -- -D warnings
cargo xtask layers
cargo xtask panel-commands
```

   - فور نجاحها، اعرض ملخصاً مختصراً للملفات والدوال المعدّلة وخطوات التحقق اليدوي وتوقف بانتظار التجربة اليدوية من المالك على `PhotoCraft.exe`. إذا استغرق الفحص/الإصلاح أكثر من **6 دقائق** أو فشل بعد المحاولة الرابعة، **توقف فوراً** وأبلغ المالك بالخطأ الحرفي.

   

2. **البوابة النهائية الشاملة (`Full Final Gate` — لا تُشغَّل إلا بعد انتهاء التجربة اليدوية الكاملة على `PhotoCraft.exe` ورضا المالك تماماً وعندما يطلبها المالك صراحةً):**

```
$env:CARGO_HOME="D:\Rust\cargo"; $env:RUSTUP_HOME="D:\Rust\rustup"; $env:PATH="D:\Rust\cargo\bin;$env:PATH"
cargo test -p photocraft-engine --lib
cargo test -p photocraft-ui-egui --lib timeline_ui
cargo test -p photocraft-ui-egui --lib panel_docking
cargo test -p photocraft-ui-egui --lib vector_ui
cargo test -p photocraft-ui-egui --lib fx_drag_tests
cargo test -p photocraft-ui-egui --lib unsupported_marker_tests
cargo test -p photocraft-ui-egui --lib layer_shortcut_tests
cargo test -p photocraft-ui-egui --lib tool_shortcut_tests
cargo clippy -p photocraft-engine -p photocraft-ui-egui --all-targets -- -D warnings
cargo xtask layers
cargo xtask panel-commands
cargo xtask parity
cargo test -p photocraft-engine --test panic_hunt -- --ignored
```

   *(ملحوظة عند فحص `layer_row_ui`: شغّل الاختبار المحدد بالاسم مثل `cargo test -p photocraft-ui-egui --lib anim_static_badge` لأن 5 اختبارات مسبقة في `layer_row_ui` تحتوي نصوص CJK وتنهار محلياً عند غياب `CRAFT_FONTS_DIR` فقط).*

## 5.2 وصفة الفحص الحي السريع عبر `--control` (`D:\photocraft-main\target\debug\photocraft.exe`)

لتجربة البرنامج فعلياً أو التقاط لقطات شاشة حية (`ui.screenshot`) خلال \~5 ثوانٍ دون إعادة ترجمة Release أو قراءة `docs/control-protocol.md`:

1. **التشغيل المعزول في PowerShell:**  
   - مرّر `--control 17878 --control-token-file "<tmp>\control.token" --automation-write-root "<tmp>"` واضبط `PHOTOCRAFT_CONFIG_DIR=<tmp>\config` (تُنشأ التوكن تلقائياً، وتتصل بـ `127.0.0.1:17878` بـ `System.Net.Sockets.TcpClient` و`UTF8Encoding($false)` بدون BOM).  
2. **طرق RPC والأسماء الدقيقة (One JSON line per request):**  
   - المصادقة: `{"id":1,"method":"auth","params":{"token":"..."}}`  
   - أوامر المحرك: `{"id":2,"method":"engine.execute","params":{"command":"...","params":{...}}}` (مثل `file.new` بـ `"background":"transparent"`, `timeline.create`, `layer.new.layer`, `layer.new.staticLayer`, `layer.select`, `layer.hideLayers`, `layer.showLayers`, `edit.fill` بـ `"color":"#rrggbb"`, `edit.undo`).  
   - فتح التايملاين: `{"id":3,"method":"ui.menu.invoke","params":{"id":"window.panel.timeline"}}`  
   - الأدوات والمدخلات ولقطات الشاشة:  
     - `ui.set {"tool":"rectangle"}` (تُقبل الحروف الصغيرة) و`ui.inspect` (يُرجع `toolOptions.shape_mode` و`toolOptions.vector_mode`).  
     - `ui.pointer {"events":[{"kind":"down|move|up","x":..,"y":..}]}` (بإحداثيات المستند).  
     - `ui.key {"key":"PageDown","alt":true,"shift":false}` (أسماء `egui::Key::from_name` مثل `"PageUp"` / `"PageDown"`).  
     - `ui.screenshot {"path":"shot.png","focus":false}` ثم `app.quit {}` وإغلاق العملية في `finally`.  
3. **تنبيهات أشكال الردود المخادعة:**  
   - `document.pixel {"x":..,"y":..}` يُرجع مصفوفة مباشرة `[r, g, b, a]` (وليس `{rgba: [...]}`).  
   - `layer.list {"flat":true}` يُرجع `{"layers":[...],"activeLayer":id}` (اقرأ `.layers`).  
   - `timeline.info {}` يُرجع `{"timeline":{"fps":..,"duration":..,"current":..}}`.  
   - `VideoData::prev_drawing` / `animation.previousDrawing` تتوقف عند **أي** حد تغيير خلية بما فيها الخلايا الفارغة `CelId::EMPTY` (وليست مجرد القفز للرسمة غير الفارغة فقط).