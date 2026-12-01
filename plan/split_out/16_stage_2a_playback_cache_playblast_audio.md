### المرحلة الكبرى 2 — الأداء والتصدير والصوت والكاميرا (`H` ثم `F` — تتضمن تعديل `.pcraft` بموافقة المالك)

> **تنبيه معماري:** قبل البدء بالمرحلة الكبرى 2، يلزم أخذ موافقة صريحة من المالك على تعديل `crates/doc` و`crates/format` لإضافة `Document.audio` و`CameraTrack` (مع `#[serde(default)]` والحفاظ الصارم على كتابة `VideoDataM::frames` بطول `video.exposure.len()` في `crates/format/src/convert.rs:120, 401`).

#### الدفعة `2A` (`H`) — كاش التشغيل (`Playback Cache`)، `Playblast`، والصوت مع `Audio Scrubbing`
1. **مهمة `H.1` — كاش التشغيل (`Playback Cache`):**
   - بناء كاش إطارات في الذاكرة بحد أقصى `1 GiB` ومفتاح `frame_stamp` (`crates/doc/src/frame_at.rs:103`) بعد توسيع `frame_stamp` ليشمل `surface_fingerprint` للطبقات الثابتة والأقنعة والتأثيرات (واستيفاء مصفوفة الكاميرا عند `2B`) لضمان سلاسة التشغيل اللحظي دون عرض فريمات قديمة عند تعديل الخلفية، مع تحسين `step_damage` في `crates/engine/src/cmd/layer_multi_cmds/damage.rs:546`.
2. **مهمة `H.2` — التصدير السريع (`file.export.playblast`):**
   - أمر `file.export.playblast {from, to, path, format, scale}` بالاعتماد على `frame_at` وكاش التشغيل (ومع دمج تحويل `2D Camera` فور إضافة `F.2` في `2B`).
3. **مهمة `H.3` — مسار الصوت التفاعلي المرن ("وقت اللزوم فقط") والتنظيف السمعي (`On-Demand Interactive Audio & Audio Scrubbing`):**
   - إنشاء `photocraft_doc::audio` وإضافة `Document.audio` (`#[serde(default)]` في `photocraft-format`، مع حفظ بيانات الصوت `WAV/PCM` كـ **Binary Blob داخل أرشيف `.pcraft`** وليس كنص داخل `manifest.json`) مع الاستفادة من `decode_wav` الجاهز في `crates/io/src/wav.rs:92`.
   - تشغيل الصوت على سطح المكتب متزامناً مع `Timeline.fps` و`Timeline.audio_offset`، وتحديث حلقة التشغيل (`timeline_ui.rs:587`) للاعتماد على ساعة التشغيل الفعلية / `AudioClock` مع تخطي الفريمات المتأخرة (`Frame Dropping`) لمنع انزلاق التوقيت (`Frame Drift`).
   - **قاعدة عرض موجة الصوت المرنة بدون ازدحام ("وقت اللزوم فقط" — `Zero-Clutter On-Demand Audio Display`):**
     - عندما لا يحتوي المستند على ملف صوت (`doc.audio.is_none()`): **لا يُعرض أي صف أو تراك صوت في التايملاين نهائياً (صفر مساحة مهدرة)**، ويكتفى بزر أيقونة صوت مضغوط لاستيراد/إدارة الصوت.
     - وعند وجود صوت، يختار الفنان من قائمة أيقونة الصوت المضغوطة بين وضعَي عرض تفاعليين:
       1. **الوضع المدمج داخل الفريمات نفسها (`In-Frame Waveform Overlay` — الافتراضي، صفر مساحة رأسية إضافية):** تُرسم أعمدة ذروة موجة الصوت (`Waveform Peaks`) بشفافية هادئة مباشرةً في خلفية خلايا الفريمات الموحدة نفسها (`exposure_strip`)، فيرى الفنان نبضة الصوت داخل الفريم دون زيادة ارتفاع التايملاين ببكسل واحد!
       2. **شريط الصوت التفاعلي القابل للطي والسحب (`Collapsible Interactive Audio Slip Ribbon` — يُفتح وقت اللزوم فقط لضبط التزامن):** شريط رفيع يظهر أسفل شريط الفريمات فقط عندما يفتحه المستخدم، ويتيح **سحب موجة الصوت بالماوس يميناً ويساراً (`Slip Audio Offset`)** لضبط `Timeline.audio_offset` (مع إرسال الأمر عند `drag_stopped()`)، ثم يُطوى فور الانتهاء!
   - **دعم `Audio Scrubbing` بدون طقطقة (`Click-Free Fade Envelope`):** تشغيل الشريحة الصوتية المقابلة للفريم الحالي لحظياً أثناء سحب مؤشر التايملاين (`Interactive Scrubbing`) مع تطبيق تلاشي ناعم (`3..5 ms` Fade-In / Fade-Out Ramp) على طرفَي الشريحة الصوتية لمنع أي طقطقة في السماعة أثناء التقليب اليدوي.
