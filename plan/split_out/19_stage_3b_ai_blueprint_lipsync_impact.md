#### الدفعة `3B` — الذكاء الإخراجي وبنك الشفايف والمؤثرات (`I.1` + `I.6`)
1. **مهمة `I.1` — بانل `AI Motion Blueprint` (محلي 100% — `Key-Pose Rig Auto-Interpolation`):**
   - **الآلية:** أداة محلية 100% بدون أي إنترنت أو API. ينسخ الفنان دليل البرومبت/الـ JSON عبر زر `Copy Format Guide`، ويلصق كود `JSON` من أي نموذج AI ثم يضغط `Build Blueprint` في `crates/engine/src/cmd/animation_blueprint_cmds.rs`.
   - **التنفيذ الذكي (`Schema مضغوطة + استيفاء تلقائي`):** يدعم الـ JSON **وقفات أساسية لهيكل عظمي مبسّط (`Mannequin Key Poses`: مفاصل وعظام ورأس)** مع **استيفاء تلقائي للفريمات البينية (`Auto-InBetween Rig Interpolation` بمنحنيات `Linear / EaseInOut`)** لمنع اهتزاز النسب، بالإضافة للأشكال البسيطة (`line`, `circle`, `poly`, `smear_wedge` بسقف `MAX_SHAPES_PER_FRAME = 512`) + `Motion Arcs` + `Timing/Holds/Steps` + `Timeline.markers` + **`Camera Keys`** (مربوطة مباشرة بـ `CameraTrack` من `2B`)، مع تحقق صارم ضد المدخلات العدائية (`panic_hunt`).
2. **مهمة `I.6` — بنك تعابير الشفايف والأطراف (`Pose & Lip-Sync Bank`) + `Rhubarb` + `Offline Auto Lip-Sync` + `Impact Frame`:**
   - **بنك متعدد المشاريع (`PHOTOCRAFT_CONFIG_DIR/anim_bank/`):** حفظ واستدعاء قوالب `Surface` جاهزة (مخارج الحروف والأيدي كـ `PNG + JSON` بدون أي تعديل على `.pcraft`) مع تحويل صيغ الألوان وتطبيقها عبر `animation.bank.applySwatch`.
   - **استيراد `Rhubarb Lip Sync JSON` + `Offline Auto Lip-Sync`:** استيراد ملفات `Rhubarb` (`mouthCues`) مباشرة لتوزيع أشكال الفم على التايملاين في ثانية، مع ميزة **تحليل الصوت المحلي التلقائي** من `Document.audio` (`RMS` + `Zero-Crossing Rate`) لتوليد تزامن شفايف أولي قابل للتعديل اليدوي.
   - **`Impact Frame Preset` (`animation.preset.impactFrame`):** أمر `s.edit` واحد عند `Timeline.current` يضيف تجميد `Hold` (`1..=4` فريمات) مع فريم وميض عالي التباين (`Impact Cel`) واهتزاز كاميرا متضائل على `CameraTrack`.

---
