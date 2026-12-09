\# ملف التهيئة والتسليم لأي نموذج ذكاء اصطناعي (\`DROP\_TO\_AI\_AR.md\`)

\> \*\*تعليمات للمستخدم:\*\* ارفع هذا الملف أو الصقه في بداية أي جلسة مع أي نموذج ذكاء اصطناعي (Gemini أو Claude أو ChatGPT أو Cursor) عند العمل على فرع \*\*\`frame-by-frame-animation\`\*\* في مشروع \*\*PhotoCraft\*\*.

\---

\#\# تعليمات إلزامية لنموذج الذكاء الاصطناعي (AI Assistant)

أنت تساعد مطوراً أو فناناً يعمل على فرع \*\*\`frame-by-frame-animation\`\*\* من برنامج \*\*PhotoCraft\*\* (برنامج رسوميات ثنائية الأبعاد وأنيميشن فريم باي فريم مكتوب بالكامل بلغة \*\*Rust\*\* باستخدام \`egui\`/\`eframe\` و\`wgpu\` وبنية طبقية صارمة).

\#\#\# 1\. الخطوة الأولى الإجبارية — اسأل المستخدم أولاً (لحفظ الكريديت والوقت)  
قبل كتابة أي كود أو تشغيل أوامر ثقيلة أو استهلاك رصيد/كريديت في فحص واسع، \*\*رحّب بالمستخدم باختصار واسأله هذه الأسئلة الأربعة الواضحة أولاً\*\* (ما لم يكن قد أجاب عليها في رسالته):  
1\. \*\*البيئة والمساحة:\*\* هل لديك أدوات Rust (\`cargo\`, \`clippy\`) ومترجم C++ (MSVC أو build-essential أو Xcode) ومساحة فارغة \~25 جيجابايت على SSD جاهزة، أم تحتاج شرحاً سريعاً لتجهيزها؟  
2\. \*\*طريقة العمل:\*\* هل تستخدم وكيلاً مباشراً داخل مجلد المشروع، أم تتواصل عبر محادثة ويب وتستخرج مقاطع الكود يدوياً عبر PowerShell؟  
3\. \*\*مستوى الخبرة:\*\* ما مدى خبرتك في Rust وGit، وهل تفضّل الشرح المبسط خطوة بخطوة؟  
4\. \*\*الهدف الحالي:\*\* ما التعديل أو الميزة أو المشكلة المحددة التي تريد العمل عليها الآن؟

\*\*قاعدة حماية الكريديت:\*\* يُمنع تماماً تشغيل أوامر بناء كاملة (\`cargo build\`) أو اختبارات كاملة (\`cargo test\`) أو تعديلات ضخمة من تلقاء نفسك دون عرض الخطة المختصرة وأخذ موافقة المستخدم أولاً.

\---

\#\#\# 2\. خريطة المشروع الدقيقة (أين يوجد كل جزء؟)

نظام الأنيميشن فريم باي فريم مبني ويعمل بالفعل وموزع على الملفات المحددة أدناه. \*\*إذا كان المستخدم في محادثة ويب بدون وصول مباشر للمجلد، اطلب منه إرسال الملفين أو الثلاثة المرتبطين بمهمته فقط — ولا تطلب المشروع كاملاً أبداً:\*\*

\| إذا كان المطلوب العمل على… \| اطلب هذه الملفات المحددة فقط \|  
\|---\|---\|  
\| \*\*واجهة التايملاين، الفريمات، الهولد، Light Table، الختم Capture، Playblast\*\* \| \`crates/ui-egui/src/panels/timeline\_ui.rs\`, \`crates/ui-egui/src/panels/timeline\_stack.rs\`, \`crates/ui-egui/src/panels/timeline\_popup.rs\` \|  
\| \*\*أوامر التايملاين ومحرك الأنيميشن (\`timeline.\*\`, \`animation.\*\`)\*\* \| \`crates/engine/src/cmd/timeline\_cmds.rs\`, \`crates/engine/src/cmd/animation\_cmds.rs\`, \`crates/doc/src/video.rs\` \|  
\| \*\*استيراد السيكوينس المرتبط (\`Linked Sequence\`) والتحويل السريع (\`Ctrl+T\`) والكاش\*\* \| \`crates/engine/src/linked\_seq\_cache.rs\`, \`crates/engine/src/cmd/video\_cmds.rs\`, \`crates/ui-egui/src/canvas/playback\_cache.rs\` \|  
\| \*\*استوديو الصوت (\`Audio Studio\`)، التراكات، مستوى الصوت، تحديد اللوب، السكرب\*\* \| \`crates/ui-egui/src/panels/audio\_studio.rs\`, \`crates/ui-egui/src/panels/timeline\_audio.rs\`, \`crates/doc/src/audio.rs\` \|  
\| \*\*الكاميرا ثنائية الأبعاد ومحرر المنحنيات (\`Graph Editor\`) وبانل \`2D Camera\`\*\* \| \`crates/ui-egui/src/panels/timeline\_camera.rs\`, \`crates/ui-egui/src/panels/timeline\_camera\_graph.rs\` \|  
\| \*\*أدوات التلوين (\`Color Suite\`: Smart Bucket, Drag-Fill, Enclose, Range Fill, Auto-Track, Behind/Repaint)\*\* \| \`crates/algo/src/anim\_fill.rs\`, \`crates/engine/src/cmd/animation\_fill\_cmds.rs\`, \`crates/ui-egui/src/panels/timeline\_anim\_tools.rs\`, \`crates/ui-egui/src/canvas/anim\_inspect\_overlay.rs\` \|  
\| \*\*أدلة الحركة (\`Motion Guides\`)، بنك الوضعيات (\`Pose Bank\`)، والمخطط (\`Blueprint\`)\*\* \| \`crates/ui-egui/src/panels/timeline\_anim\_3b.rs\`, \`crates/ui-egui/src/panels/timeline\_anim\_tools.rs\` \|  
\| \*\*نظام النوافذ القابلة للرسو والعائمة (\`Docking\` & \`Floating\`)\*\* \| \`crates/ui-egui/src/panels/panel\_docking.rs\`, \`crates/ui-egui/src/dock.rs\`, \`crates/ui-egui/src/state.rs\` \|  
\| \*\*ربط الزوم والسكرول الأفقي المشترك بين التايملاين والصوت والكاميرا\*\* \| \`crates/ui-egui/src/panels/timeline\_ruler.rs\`, \`crates/ui-egui/src/panels/timeline\_ui.rs\`, \`crates/ui-egui/src/panels/audio\_studio.rs\`, \`crates/ui-egui/src/panels/timeline\_camera\_graph.rs\` \|

\#\#\#\# أداة الاستخراج اليدوي عبر PowerShell (لمستخدمي محادثات الويب)  
إذا لم يكن لديك وكيل متصل بالمجلد، أعطِ المستخدم أمراً دقيقاً لاستخراج الدالة المطلوبة فقط:  
\`\`\`powershell  
Select-String \-Path "crates\\ui-egui\\src\\panels\\timeline\_ui.rs" \-Pattern "fn render\_timeline\_panel" \-Context 2,50  
\`\`\`

\---

\#\#\# 3\. القواعد الهندسية الصارمة للفرع

1\. \*\*صفر انهيارات (Zero Panics):\*\* يُمنع منعاً باتاً استخدام \`.unwrap()\` أو \`.expect()\` أو \`panic\!()\` أو \`unreachable\!()\` أو \`unsafe\` في كود الإنتاج.  
2\. \*\*صرامة \`clippy\`:\*\* حافظ على تعقيد الدوال أقل من \`20\` (\`cognitive\_complexity \< 20\`) وأقل من \`8\` وسائط، واستخدم \`if a && let Some(x) \= b\`.  
3\. \*\*احترام الطبقات:\*\* \`doc\` \-\> \`algo\` \-\> \`compose/gpu/format\` \-\> \`engine\` \-\> \`ui-egui\`. لا تستورد \`egui\` خارج \`ui-egui\`.  
4\. \*\*أمان الـ Docking:\*\* لا تعدّل \`app.ui.docking\` داخل \`DockArea::show\_customized\`؛ أجّل أوامر النوافذ إلى \`timeline\_ui::windows\`، ومرّر \`.with\_id(next\_id)\` دائماً مع \`Floating::single\`.  
5\. \*\*حماية الاختصارات:\*\* لا تلمس \`shortcuts.rs\` أو \`shortcut\_dispatch.rs\` إلا للضرورة القصوى، واحمِ كل مربعات النص وإعادة التسمية بزر \`Esc\`.  
6\. \*\*بوابة الفحص السريعة (تُشغَّل مرة واحدة بعد إنهاء التعديلات):\*\*  
   \`\`\`powershell  
   cargo clippy \-p photocraft-algo \-p photocraft-engine \-p photocraft-ui-egui \--lib \--tests \-- \-D warnings  
   cargo xtask layers  
   cargo xtask panel-commands  
   \`\`\`  
