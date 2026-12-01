//! A video layer's drawings keep up with the pixels drawn on the frame they show (2D animation,
//! task 1.2 of the master plan).
//!
//! The layer's displayed surface is the mirror of the drawing at the playhead. Paint lands on the
//! mirror, and the drawing was only written back when the playhead moved or the file was saved:
//! the frame strip stayed blank until then, and every reader of the drawings saw the frame before
//! the stroke. `Session::edit_with` now stores the mirror into the drawing, so an edit lands in
//! its drawing at once.

use photocraft_doc::{Document, LayerContent, LayerId, VideoData};
use photocraft_geom::Rect;
use serde_json::json;

use crate::{EngineError, Session};

/// A document with a timeline and one video layer, `size` pixels square.
fn animation_session(size: u32) -> Session {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": size, "height": size})).unwrap();
    s.execute("timeline.create", json!({"duration": 12, "fps": 24.0})).unwrap();
    s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
    s
}

fn layer_id(s: &Session) -> LayerId {
    s.active().unwrap().active_layer.unwrap()
}

fn video(s: &Session) -> &VideoData {
    s.active().unwrap().doc.layer(layer_id(s)).unwrap().video.as_ref().unwrap()
}

/// Paint a rectangle on the frame the playhead shows, as a brush stroke does: the edit lands on
/// the layer's displayed surface (the mirror of the frame at the playhead).
fn paint(s: &mut Session, r: Rect, colour: [f32; 4]) {
    s.edit("Brush", move |doc, active| {
        let id = active.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let LayerContent::Raster(surface) = &mut layer.content else {
            return Err(EngineError::Other("the active layer has no pixels".into()));
        };
        // The pixel the format takes: as many channels as it has.
        let mut px = vec![0.0f32; surface.channels()];
        for (i, v) in px.iter_mut().enumerate() {
            *v = colour[i.min(colour.len() - 1)];
        }
        surface.fill_rect(r, &px);
        Ok(())
    })
    .unwrap();
}

/// What every drawing holds: the pixels it covers and the tiles it uses.
fn drawings(s: &Session) -> Vec<(u32, u32, usize)> {
    video(s)
        .cels
        .iter()
        .map(|c| (c.surface.content_bounds().width(), c.surface.content_bounds().height(), c.surface.tile_count()))
        .collect()
}

/// The drawing the playhead shows, and how much of it holds pixels.
fn drawing_at_playhead(s: &Session) -> (u32, u32, usize) {
    let v = video(s);
    let frame = s.active().unwrap().doc.timeline.as_ref().map_or(0, |t| t.current);
    let cel = v.frame(frame).expect("the playhead shows a drawing");
    (cel.content_bounds().width(), cel.content_bounds().height(), cel.tile_count())
}

/// A stroke lands in the drawing it was made on, without moving the playhead.
#[test]
fn a_stroke_lands_in_its_drawing_at_once() {
    let mut s = animation_session(64);
    paint(&mut s, Rect::new(4, 4, 12, 12), [1.0, 0.0, 0.0, 1.0]);
    let (w, h, tiles) = drawing_at_playhead(&s);
    assert_eq!((w, h), (8, 8), "the drawing at the playhead holds the stroke");
    assert_eq!(tiles, 1, "the stroke is in the drawing, not only on the canvas");
}

/// The playhead moves and the drawings stay what they were: a stroke is in its drawing already, so
/// moving to another frame changes no drawing.
#[test]
fn moving_the_playhead_changes_no_drawing() {
    let mut s = animation_session(64);
    paint(&mut s, Rect::new(4, 4, 12, 12), [1.0, 0.0, 0.0, 1.0]);
    let before = drawings(&s);
    s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
    assert_eq!(drawings(&s), before, "moving the playhead stores no new pixels");
    s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
    assert_eq!(drawings(&s), before, "and coming back changes nothing either");
}

/// The undo takes the stroke back out of the drawing, and the redo puts it in again.
#[test]
fn undo_and_redo_take_the_stroke_out_of_the_drawing_and_back() {
    let mut s = animation_session(64);
    let blank = drawings(&s);
    paint(&mut s, Rect::new(4, 4, 12, 12), [1.0, 0.0, 0.0, 1.0]);
    let painted = drawings(&s);
    assert_ne!(painted, blank, "the stroke is in the drawing");

    assert!(s.undo(), "the stroke is undoable");
    assert_eq!(drawings(&s), blank, "undo takes the stroke out of the drawing");
    assert!(s.redo(), "the stroke is redoable");
    assert_eq!(drawings(&s), painted, "redo puts the stroke back");
}

/// A document without video layers is untouched by the store: the stroke lands where it always did
/// and the canvas is told what changed.
#[test]
fn a_document_without_video_layers_is_unchanged() {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 64, "height": 64, "background": "transparent"})).unwrap();
    paint(&mut s, Rect::new(4, 4, 12, 12), [1.0, 0.0, 0.0, 1.0]);
    let st = s.active().unwrap();
    assert!(st.last_damage.is_some_and(|d| !d.is_empty()), "the canvas is told what the stroke touched");
    let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
    let LayerContent::Raster(surface) = &layer.content else { panic!("a raster layer") };
    assert_eq!(surface.content_bounds().width(), 8, "the stroke is on the layer");
}

/// Saving writes the drawing the playhead shows, and leaves the live document alone (a save is
/// not a history step). A guard: the save path stores the mirror itself, so this holds with or
/// without the store in `edit_with`.
#[test]
fn saving_writes_the_drawing_being_painted() {
    let mut s = animation_session(64);
    paint(&mut s, Rect::new(4, 4, 12, 12), [1.0, 0.0, 0.0, 1.0]);
    let doc = s.active().unwrap().doc.clone();
    let snapshot: Document = crate::snapshot_for_write(&doc);
    let layer = snapshot.layer(layer_id(&s)).unwrap();
    let v = layer.video.as_ref().unwrap();
    let cel = v.frame(0).expect("the playhead shows a drawing");
    assert_eq!(cel.content_bounds().width(), 8, "the saved file holds the stroke");
}
