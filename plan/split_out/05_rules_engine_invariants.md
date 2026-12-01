## 2. الثوابت الهندسية الحرجة، أعناق الزجاجة المكتشفة، وحلولها المعتمدة

### 2.1 خمسة ثوابت هندسية حرجة في المحرك (ممنوع كسرها)
1. **بقاء `store` في مسار التنقل (لا تحذفه):**
   - الدالتان `crates/engine/src/cmd/timeline_cmds.rs::with_timeline` (السطر 32) و`crates/engine/src/cmd/animation_cmds.rs::edit_navigation` (السطر 214) **لا تمران عبر `Session::edit_with`**. يجب بقاء استدعاء `crate::video_cmds::store(&mut doc)` في بدايتهما قبل تغيير `current` وقبل `sync`؛ حذفه يمسح الرسمة عند الانتقال لفريم آخر.
2. **ترتيب `store` في `Session::edit_with` (`crates/engine/src/session/execute.rs:295`):**
   - `restrict_to_color` تعدّل سطح الطبقة (`layer.content` / المرآة) فقط. يجب أن يبقى `if doc.has_video_layers() { crate::video_cmds::store(&mut doc); }` **بعد** `restrict_to_color` و**قبل** `st.doc = Arc::new(doc)`.
3. **نظام الـ `Damage` وعدّاد `whole_redraws` (`layer_multi_cmds/damage.rs` & `jobs.rs`):**
   - احسب `st.last_damage` دائماً عبر `crate::layer_multi_cmds::step_damage(&before, &st.doc)`. لا تفرض `last_damage = None` على مستندات غير الفيديو، لأن `note_command_damage` (`jobs.rs`) يزيد عدّاد `whole_redraws` وتفشل اختبارات `crates/engine/src/cmd/layer_multi_cmds/tile_damage_tests.rs` التي تشترط `whole_redraws == 0`.
4. **ترتيب `carry_timeline` في `crates/engine/src/session/history.rs`:**
   - تنقل `current` و`step` فقط عند التراجع/الإعادة العاديين (ولا تستبدل أبداً `duration`, `fps`, `work_start`, `work_end`, `markers`, `audio_offset` حتى يعمل `Undo`/`Redo` على `timeline.setScene`). يجب أن تتم **قبل** حساب `step_damage` وقبل `sync`، وأن تظل معطّلة في `delete_state` والتراجع غير الخطي (`non-linear history rollback`).
5. **تحديث `revision`:**
   - كاش الكانفس (`crates/ui-egui/src/canvas/textures.rs::damage_since`) يعتمد على `st.revision`. لا تغيّر محتوى المستند دون رفع `revision`.
