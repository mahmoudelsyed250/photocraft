//! Saving must write what the document shows: paint made on a video layer's displayed frame lives
//! in the layer until it is stored into the drawing (plan X2/R9).

use super::*;
use std::sync::{Arc, Mutex};

#[test]
fn saving_stores_paint_on_the_displayed_frame_only_on_the_written_copy() {
    let seen: Arc<Mutex<Option<Vec<f32>>>> = Arc::default();
    let captured = Arc::clone(&seen);
    let services = Services {
        export: Some(Box::new(move |doc: &Document, _path: &str, _settings: &ExportSettings| {
            // What the file would hold: the frame's resolved drawing, not the layer's cached
            // content alone.
            let at = doc.frame_at(0);
            let pixel = at
                .doc()
                .layers
                .iter()
                .rev()
                .find(|l| l.video.is_some())
                .and_then(|l| l.surface())
                .map(|s| s.pixel(0, 0));
            *captured.lock().unwrap() = pixel;
            Ok((vec![1], Vec::new()))
        })),
        write: Some(Box::new(|_: &str, _: &[u8]| Ok(()))),
        ..Default::default()
    };
    let mut app = PhotocraftApp::new(Session::new(), services);
    app.background_jobs = false;
    app.run("file.new", json!({"width": 8, "height": 8})).unwrap();
    app.run("timeline.create", json!({"duration": 4})).unwrap();
    app.run("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
    let layer = app.session.active().unwrap().active_layer.unwrap();
    // Paint the displayed frame, as a brush stroke would: the pixels are in the layer's content
    // and reach the drawing only when something stores them.
    app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();

    let revision = app.session.active().unwrap().revision;
    let cel = app.session.active().unwrap().doc.layer(layer).unwrap().video.as_ref().unwrap().cel_at(0);
    assert_eq!(cel, Some(photocraft_doc::VideoData::EMPTY), "the paint is not in the drawing yet");

    app.write_document("save-test.pcraft".into(), &ExportSettings::default(), true).unwrap();

    assert_eq!(seen.lock().unwrap().clone(), Some(vec![1.0, 0.0, 0.0, 1.0]), "the written copy holds the paint");
    let st = app.session.active().unwrap();
    assert_eq!(st.revision, revision, "saving does not change the live document");
    assert_eq!(
        st.doc.layer(layer).unwrap().video.as_ref().unwrap().cel_at(0),
        cel,
        "saving leaves the live track untouched"
    );

    // One undo takes back the fill: the save added no history step of its own.
    assert!(app.session.undo());
    let after = app
        .session
        .active()
        .unwrap()
        .doc
        .layer(layer)
        .and_then(|l| l.surface())
        .map(|s| s.pixel(0, 0));
    assert_ne!(after, Some(vec![1.0, 0.0, 0.0, 1.0]), "one undo removes the paint");
}
