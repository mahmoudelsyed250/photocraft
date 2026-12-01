# PhotoCraft — القيود التشغيلية وبيئة العمل (`plan/split_out/01_rules_toolchain_workspace.md`)

**آخر تحديث:** 2026-11-25  
**مسار المشروع الوحيد المعتمد:** `d:\photocraft-main`

> **بروتوكول إلزامي لكل جلسة جديدة (متوافق مع `AGENTS.md`):**
> 1. **التحميل الانتقائي للمرجع (`plan/split_out/00_INDEX.md`):** ابدأ دائماً بقراءة `AGENTS.md` ثم `plan/split_out/00_INDEX.md` وافتح فقط الملفات المطابقة للمهمة الحالية دون تحميل ملفات مراحل غير مرتبطة؛ وعند فحص أو إصلاح اختبار يدوي راجع `plan/pending/00_INDEX.md` وافتح قائمة المرحلة المطابقة فقط.
> 2. **تسجيل الفخاخ الجديدة بدون ملفات إضافية:** إذا كشف أي فحص عن فخ أو قيد هندسي جديد غير بديهي أثناء التعديل، أضف قاعدة موجزة (**2–3 أسطر تقنية فقط**) داخل الملف المطابق في `plan/split_out/` (`04_rules_guardrails_tests_clippy.md` أو `05_rules_engine_invariants.md` أو `06_bottlenecks_and_fixes.md`) دون إنشاء ملف `.md` جديد.

---

## 0. القيود التشغيلية، بروتوكول التسليم، القواعد المعمارية، وضوابط الحماية (`Guardrails`)

### 0.1 القيود التشغيلية الملزمة (`Toolchain & Workspace Hygiene`)
1. **نطاق العمل:** اعمل حصراً داخل `d:\photocraft-main`. ممنوع إنشاء نسخ احتياطية للمجلد أو نقل ملفات أو إنشاء ملفات تجارب مؤقتة خارج ما يحدده البروتوكول.
2. **بيئة Rust الوحيدة المعتمدة محلياً (إلزامية قبل كل أمر `cargo`):**
   ```powershell
   $env:CARGO_HOME="D:\Rust\cargo"; $env:RUSTUP_HOME="D:\Rust\rustup"; $env:PATH="D:\Rust\cargo\bin;$env:PATH"
   ```
   - النسخة المتطابقة مع كاش `target/` هي `cargo 1.99.1` / `rustc 1.99.1 (58cf8f9c3 2026-10-13)`.
   - **ممنوع** استخدام `D:\Rust\.cargo` أو `D:\Rust\.rustup` (يحتوي نسخة مختلفة ويعيد ترجمة المكتبات بالكامل).
3. **ممنوع Git نهائياً:** لا تشغّل أي أمر Git (`git init`, `git status`, `git diff`, `git commit`, ...). مالك المشروع يتولى إدارة Git بنفسه (وأمر `git` غير مضاف على `PATH` أصلاً).
4. **ممنوع بناء النسخة التنفيذية (`PhotoCraft.exe`):** لا تشغّل `cargo build --release` ولا تبني `dist\PhotoCraft.exe`. مالك المشروع يبني البرنامج ويجربه يدوياً بنفسه. تنتهي مهمتك البرمجية عند اجتياز الاختبارات والفحوصات السريعة.
5. **الحفاظ على مجلد `target/`:** مجلد `target/` مبني مسبقاً (`target\debug` بحجم ~5.48 GB، `target\release` بحجم ~3.26 GB، `target\wasm` بحجم ~801 MB — إجمالي `~9.5 GB` جاهزة ومشتركة) ويوفر أكثر من 20 دقيقة ترجمة. لا تحذفه ولا تنظفه أبداً.
6. **تجاهل `cargo xtask wasm`:** بناء WebAssembly معطّل حالياً في 19 crate وخارج أولويات التطوير الحالية. لا تشغّله ولا تحاول إصلاحه.
7. **ممنوع الحلقات المتكررة (No Polling Loops):** لا تكرر قراءة ملفات مخرجات Shell في حلقة متتالية.
8. **قابلية نقل سكربتات البناء (`build.rs`):**
   - تقرأ `crates/text/build.rs` و`crates/ui-egui/build.rs` و`xtask/src/main.rs` المسار من `std::env::var_os("CARGO_MANIFEST_DIR")` وقت التشغيل (وليس `env!` وقت الترجمة). التزم بهذا النمط عند إضافة أي `build.rs` حتى لا يتكسر كاش `target/` عند نقل المجلد.
9. **أدوات الطرفية المتاحة على هذا الجهاز (Windows PowerShell):**
   - أداتا `rg` (`ripgrep`) و`python` **غير متاحتين للاستخدام**؛ انتبه أن `Get-Command python` قد يُظهر `C:\Users\Meto\AppData\Local\Microsoft\WindowsApps\python.exe` ولكنه **اختصار وهمي لمتجر مايكروسوفت (Microsoft Store stub)** يفشل عند تشغيله، فلا تستدعِ `python` أو `python3` أو `py` أبداً.
   - استخدم دائماً أوامر PowerShell المدمجة مباشرة (`Select-String` للبحث النصي، و`System.Net.Sockets.TcpClient` + `ConvertTo-Json`/`ConvertFrom-Json` لاختبارات الـ TCP مع `New-Object System.Text.UTF8Encoding($false)` بدون BOM).
   - تذكّر أن أرقام أسطر `read_file` تسبق النص بصيغة `LINENUM: ` (مع مسافة واحدة بعد النقطتين) فلا تحسب هذه المسافة ضمن المسافات البادئة عند استخدام `edit_file`.
