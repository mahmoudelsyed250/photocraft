### 1.2 المعمارية الداخلية، هياكل البيانات، والدوال الجاهزة في الكود (بالملف والسطر والتوقيع الدقيق)

#### أ) هياكل البيانات والدوال الجاهزة في `crates/doc/src/video.rs` و`crates/doc/src/frame_at.rs`
*(جميع الأنواع التالية مُعاد تصديرها في جذر `photocraft_doc` عبر `crates/doc/src/lib.rs:55`: `Cel, CelId, CelKind, FrameOverride, FrameOverrides, Marker, MarkerKind, Timeline, VideoData, VideoSource, VideoStats`).*

1. **`CelId(pub u32)` (`video.rs:37`):**
   - `CelId::EMPTY = CelId(0)` (الرسمة الفارغة المشتركة دائماً عند `cels[0]`).
   - `pub const fn is_empty(self) -> bool` (`self.0 == 0`).
2. **`CelKind` (`video.rs:52` — محفوظة بالفعل في `.pcraft` عبر `CelM.kind` في `crates/format/src/manifest.rs:187`):**
   ```rust
   #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
   #[serde(rename_all = "camelCase")]
   pub enum CelKind {
       #[default]
       Key,
       Breakdown,
       InBetween,
   }
   ```
3. **`Cel` (`video.rs:61`):**
   ```rust
   pub struct Cel {
       pub surface: Surface,
       pub label: LabelColor, // تنبيه مهم: نوعه LabelColor (لون تصنيف) وليس String!
       pub kind: CelKind,
   }
   ```
   - الدوال: `Cel::from_surface(surface: Surface) -> Self` (تضع `label: LabelColor::None, kind: CelKind::Key`)، `Cel::blank(format: PixelFormat) -> Self`، `pub fn is_blank(&self) -> bool` (`self.surface.content_bounds().is_empty()`).
   - *(تنبيه للمرحلة 3: الملاحظات النصية على الفريمات تُخزَّن في `Timeline.markers: Vec<Marker>` حيث `Marker { pub frame: u32, pub label: String, pub color: LabelColor, pub kind: MarkerKind }` عند `video.rs:702`، لأن `Cel.label` هو `LabelColor`).*
4. **`VideoData` (`video.rs:179` — حقل `Layer.video: Option<VideoData>`):**
   - الحقول: `pub cels: Vec<Cel>`, `pub exposure: Vec<CelId>`, `pub original_frames: Option<Vec<Surface>>`, `pub source: VideoSource`, `pub fps: f32`, `pub show_altered: bool`, `pub overrides: FrameOverrides`, `pub epoch: u64` (عداد داخلي مستثنى من `PartialEq`).
   - **الدوال الجاهزة في `VideoData` (استعملها مباشرةً بدل إعادة كتابتها):**
     - `len(&self) -> usize`, `is_empty(&self) -> bool` (`video.rs:240-244`)
     - `cel(&self, id: CelId) -> Option<&Cel>`, `cel_mut(&mut self, id: CelId) -> Option<&mut Cel>` (`video.rs:248-252`)
     - `cel_at(&self, frame: usize) -> Option<CelId>` (`video.rs:257`)
     - `frame(&self, frame: usize) -> Option<&Surface>`, `frame_mut(&mut self, frame: usize) -> Option<&mut Surface>` (`video.rs:262-269`)
     - `drawings(&self) -> impl Iterator<Item = (usize, CelId, &Cel)> + '_` (`video.rs:275` — يُرجع بداية كل رسمة غير مكررة مع الفريم والـ `CelId` والـ `Cel`)
     - `push_cel(&mut self, cel: Cel) -> CelId` (`video.rs:290`)
     - `insert_blank_at(&mut self, frame: usize, format: PixelFormat) -> Option<CelId>` (`video.rs:298` — يدرج في `exposure` عند `frame`)
     - `duplicate_cel_at(&mut self, frame: usize) -> Option<CelId>` (`video.rs:309` — ينسخ الـ Cel ويستبدل `exposure[frame]` بالنسخة)
     - `delete_cel_at(&mut self, frame: usize) -> bool` (`video.rs:317` — يصفّر `exposure[frame] = Self::EMPTY` مع بقاء خانة الفريم)
     - `unlink_at(&mut self, frame: usize) -> Option<CelId>` (`video.rs:325` — يفصل الفريم إلى `CelId` جديد مستقل)
     - `extend_hold(&mut self, frame: usize) -> Option<CelId>`, `extend_hold_by(&mut self, frame: usize, n: usize) -> Option<CelId>` (`video.rs:334-345` — يكرر `exposure[frame]` في `frame + 1`)
     - `reduce_hold(&mut self, frame: usize) -> bool`, `reduce_hold_by(&mut self, frame: usize, n: usize) -> bool` (`video.rs:357-369` — **تنبيه فخ في الكود الحالي:** `reduce_hold` الحالية تشترط `frame > 0 && self.exposure[frame] == self.exposure[frame - 1]`، أي أنها تفشل إذا وقف المستخدم على أول فريم في الـ Hold `head`! انظر إصلاحها في مهمة `D.2`).
     - `next_drawing(&self, frame: usize) -> Option<usize>`, `prev_drawing(&self, frame: usize) -> Option<usize>` (`video.rs:381-392` — تتوقف عند أي تغيير في `CelId` بما فيه `CelId::EMPTY`)
     - **`next_of_kind(&self, frame: usize, kind: CelKind) -> Option<usize>`** و**`prev_of_kind(&self, frame: usize, kind: CelKind) -> Option<usize>`** (`video.rs:404-414` — جاهزتان ومختبرتان للقفز إلى الـ `Key` أو الـ `Breakdown` التالي/السابق!)
     - **`insert_frames_at(&mut self, frame: usize, n: usize, format: PixelFormat)`** (`video.rs:417` — تدرج `n` فريمات فارغة عند `frame` بحد `MAX_INSERTED_FRAMES`)
     - **`remove_frames_at(&mut self, frame: usize, n: usize)`** (`video.rs:432` — تحذف `n` خانات فريم من `exposure` وتستدعي `compact()` لتحرير الذاكرة فوراً!)
     - **`cycle(&mut self, from: usize, to: usize, count: usize, format: PixelFormat) -> bool`** (`video.rs:445` — جاهزة لتكرار الرسمة/النطاق!)
     - **`reverse(&mut self, from: usize, to: usize) -> bool`** (`video.rs:463` — جاهزة لعكس ترتيب الفريمات في النطاق `from..=to`!)
     - **`slip(&mut self, frames: i64)`** (`video.rs:473` — جاهزة لإزاحة شريط التعريض دائرياً `rotate_right`!)
     - `compact(&mut self)` (`video.rs:490` — تحذف كل `Cel` لم يعد مشاراً إليه في `exposure` وتعيد ترقيم الـ `CelId`s في ممر واحد)
     - `resize(&mut self, frames: usize, format: PixelFormat)` (`video.rs:523`), `touch(&mut self)` (`video.rs:544`), `validate(&self) -> Result<(), String>` (`video.rs:550`), `stats(&self) -> VideoStats` (`video.rs:571`).
5. **`Timeline` (`video.rs:617` — حقل `Document.timeline: Option<Timeline>`):**
   - الحقول: `pub fps: f32`, `pub duration: usize`, `pub current: usize` (0-based), `pub work_start: usize` (شامل `inclusive`), `pub work_end: usize` (حصري `exclusive`), `pub step: u32` (`1..=24`), `pub markers: Vec<Marker>`, `pub audio_offset: i32`.
   - الدوال: `Timeline::new(duration, fps)`, `clamp(&mut self)` (تضبط `0..duration` و`work_start < work_end <= duration` و`step in 1..=24`), `step(&mut self, delta: i64)`, `step_by(&mut self, dir: i32)`, `time(&self) -> f32`, `audio_start(&self) -> f64`.
6. **دوال الاستعلام في `crates/doc/src/frame_at.rs`:**
   - `doc.frame_at(frame: usize) -> FrameAt<'_>` (`frame_at.rs:59`)
   - `doc.frame_resolved() -> FrameAt<'_>` (`frame_at.rs:71`)
   - `doc.has_video_layers() -> bool` (`frame_at.rs:77`)
   - `doc.props_at(layer: &Layer, frame: usize) -> FrameProps` (`frame_at.rs:83`)
   - `doc.frame_stamp(frame: usize) -> u64` (`frame_at.rs:103`).
