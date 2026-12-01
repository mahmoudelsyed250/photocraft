#### هـ) الكتالوج الكامل للأوامر الموجودة حالياً في المحرك (ممنوع تغيير أسمائها أو حذفها)
1. **أوامر الأنيميشن (`crates/engine/src/cmd/animation_cmds.rs` — 10 أوامر):**
   `animation.insertCel`, `animation.duplicateCel`, `animation.deleteCel`, `animation.hold`, `animation.reduceHold`, `animation.unlinkCel`, `animation.nextDrawing`, `animation.previousDrawing`, `animation.setStep`, `animation.exposureInfo`.
2. **أوامر دورة C (`crates/engine/src/cmd/animation_bake_cmds.rs` — 4 أوامر):**
   `animation.cel.bake`, `animation.layer.fromVisible`, `animation.layer.toggleKind`, `animation.shape.rasterize` (مع دالة `pub fn drawn_cel_ids(v: &VideoData) -> BTreeSet<CelId>` عند السطر 130).
3. **أوامر التايملاين (`crates/engine/src/cmd/timeline_cmds.rs` — 8 أوامر):**
   `timeline.create`, `timeline.delete`, `timeline.info`, `timeline.nextFrame`, `timeline.previousFrame`, `timeline.setFrame`, `timeline.setProps`, `timeline.setScene`.
4. **أوامر طبقات الفيديو (`crates/engine/src/cmd/video_cmds.rs` — 15 أمراً):**
   `layer.videoLayers.newBlankVideoLayer`, `layer.videoLayers.newVideoLayerFromFile`, `layer.videoLayers.insertBlankFrame`, `layer.videoLayers.duplicateFrame`, `layer.videoLayers.deleteFrame`, `layer.videoLayers.interpretFootage`, `layer.videoLayers.replaceFootage`, `layer.videoLayers.rasterize`, `layer.videoLayers.reloadFrame`, `layer.videoLayers.restoreFrame`, `layer.videoLayers.restoreAllFrames`, `layer.videoLayers.showAlteredVideo`, `layer.rasterize.video`, `file.import.videoFramesToLayers`, `file.export.renderVideo`.
5. **أوامر إنشاء الطبقات والدمج (`crates/engine/src/new_layer.rs` و`crates/engine/src/cmd/stamp_cmds.rs`):**
   `layer.new.layer`, `layer.new.staticLayer`, `layer.stampDown`, `layer.stampVisible`.

---
