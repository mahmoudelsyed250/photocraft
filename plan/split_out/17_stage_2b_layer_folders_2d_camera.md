#### الدفعة `2B` (`F`) — تنظيم التايملاين (`Layer Folders`) والكاميرا ثنائية الأبعاد (`2D Camera`)
1. **مهمة `F.1` — دعم المجلدات/الجروبات في التايملاين (`Timeline Layer Folders`):**
   - عرض مجموعات الطبقات (`Layer Groups / Folders`) كصفوف قابلة للطي والتوسيع (`Collapse / Expand`) داخل التايملاين المرن، بحيث يمكن طي أجزاء الشخصية المتعددة (رأس، جسم، ذراع) في صف واحد يعرض ملخص الفريمات النشطة بداخله.
2. **مهمة `F.2` — الكاميرا ثنائية الأبعاد (`2D Camera Track`):**
   - **طبقة البيانات (`L1 - crates/doc` و `L3 - crates/format`):** إضافة `CameraTrack` داخل `Document.timeline` يحوي مفاتيح حركة `CameraKey` (`frame`, `x`, `y`, `zoom`, `rotation`, `interp: Hold | Linear | EaseInOut`) مع `#[serde(default)]`.
   - **طبقة الحسابات (`L2 - crates/ops`):** دالة نقية `camera_at(frame)` تحسب مصفوفة التحويل لأي فريم، مع ربطها في `frame_stamp` وفي `file.export.playblast`.
   - **طبقة التصيير والواجهة (`L3 - compose/gpu` و `L5/L6`):** تراك مخصص للكاميرا في التايملاين، وإطار معاينة الكادر (`Viewfinder / Safe Frame`) على الكانفس، وزر مضغوط **Camera View** لمعاينة حركة الكاميرا الحية.

---
