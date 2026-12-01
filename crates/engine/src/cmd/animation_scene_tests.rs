//! The scene the artist works in (2D animation, tasks 1.3, 2.1 and 2.2 of the master plan).
//!
//! - The playhead belongs to the session: undoing a stroke does not move it (1.3).
//! - A new layer in an animation document is an animation layer whose first drawing holds what
//!   the frame shows, and `layer.new.staticLayer` asks for a plain one (2.1).
//! - The scene's length and frame rate are free: `timeline.setScene` changes the timeline and
//!   every video layer's frame count (2.2).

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

fn playhead(s: &Session) -> usize {
    s.active().unwrap().doc.timeline.as_ref().map_or(0, |t| t.current)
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

/// The id a command's result names.
fn id(v: &serde_json::Value) -> LayerId {
    LayerId(v["layer"].as_u64().unwrap())
}

/// Undoing a stroke keeps the playhead where the artist left it: the playhead is the session's,
/// not a history state's.
#[test]
fn undoing_a_stroke_keeps_the_playhead_where_it_is() {
    let mut s = animation_session(64);
    paint(&mut s, Rect::new(4, 4, 12, 12), [1.0, 0.0, 0.0, 1.0]);
    s.execute("timeline.setFrame", json!({"frame": 3})).unwrap();
    assert_eq!(playhead(&s), 3);

    assert!(s.undo(), "the stroke is undoable");
    assert_eq!(playhead(&s), 3, "the playhead stays where the user left it");
    // The stroke is gone from the frame it was made on.
    let cel = video(&s).frame(0).expect("frame 0 shows a drawing");
    assert!(cel.content_bounds().is_empty(), "the stroke is undone");

    // And the redo brings it back, still on the same frame.
    assert!(s.redo(), "the stroke is redoable");
    assert_eq!(playhead(&s), 3, "the playhead stays where the user left it");
    let cel = video(&s).frame(0).expect("frame 0 shows a drawing");
    assert!(!cel.content_bounds().is_empty(), "the stroke is back");
}

/// A new layer in an animation document is an animation layer: it draws a frame of its own, and
/// every frame starts blank and transparent (`alpha == 0`) in both `layer.content` and `Cel`.
#[test]
fn a_new_layer_in_an_animation_document_is_an_animation_layer() {
    let mut s = animation_session(64);
    paint(&mut s, Rect::new(4, 4, 12, 12), [1.0, 0.0, 0.0, 1.0]);
    let new = id(&s.execute("layer.new.layer", json!({})).unwrap());
    let st = s.active().unwrap();
    let layer = st.doc.layer(new).unwrap();
    let v = layer.video.as_ref().expect("a new layer in an animation document is an animation layer");
    assert_eq!(v.len(), 12, "one drawing per frame of the scene");
    let cel = v.frame(0).expect("frame 0 shows a drawing");
    assert!(cel.content_bounds().is_empty(), "the new drawing starts blank and transparent");
    assert_eq!(cel.pixel(0, 0).last().copied(), Some(0.0), "the first cel is transparent (alpha == 0)");
    let content = layer.surface().expect("the layer has a raster surface mirror");
    assert!(content.content_bounds().is_empty(), "the displayed surface mirror starts blank");
    assert_eq!(content.pixel(0, 0).last().copied(), Some(0.0), "the displayed surface mirror is transparent (alpha == 0)");
    // The other frames are blank and ready to draw on.
    let other = v.frame(1).expect("frame 1 shows a drawing");
    assert!(other.content_bounds().is_empty(), "the other frames start blank");
}

/// A document without a timeline still gets a plain layer, as it always did.
#[test]
fn a_document_without_a_timeline_gets_a_plain_layer() {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
    let new = id(&s.execute("layer.new.layer", json!({})).unwrap());
    let layer = s.active().unwrap().doc.layer(new).unwrap();
    assert!(layer.video.is_none(), "no timeline, no animation layer");
}

/// The plain layer, asked for by name, even in an animation document.
#[test]
fn the_static_layer_command_makes_a_plain_layer() {
    let mut s = animation_session(64);
    let new = id(&s.execute("layer.new.staticLayer", json!({})).unwrap());
    let layer = s.active().unwrap().doc.layer(new).unwrap();
    assert!(layer.video.is_none(), "the static layer draws no frame");
}

/// The scene's length and frame rate are free, and the layers that draw in it follow.
#[test]
fn the_scene_length_and_frame_rate_are_free() {
    let mut s = animation_session(64);
    s.execute("timeline.setScene", json!({"frames": 48, "fps": 12.0})).unwrap();
    let st = s.active().unwrap();
    let t = st.doc.timeline.as_ref().unwrap();
    assert_eq!(t.duration, 48);
    assert_eq!(t.fps, 12.0);
    let v = st.doc.layer(layer_id(&s)).unwrap().video.as_ref().unwrap();
    assert_eq!(v.len(), 48, "the layers follow the scene's length");
}

/// A shorter scene drops the frames past its end, and the playhead stays inside it.
#[test]
fn a_shorter_scene_drops_the_frames_past_its_end() {
    let mut s = animation_session(64);
    s.execute("timeline.setFrame", json!({"frame": 9})).unwrap();
    s.execute("timeline.setScene", json!({"frames": 4})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.doc.timeline.as_ref().unwrap().duration, 4);
    assert!(playhead(&s) < 4, "the playhead is inside the scene");
    let v = st.doc.layer(layer_id(&s)).unwrap().video.as_ref().unwrap();
    assert_eq!(v.len(), 4, "the layers follow the scene's length");
}

/// Bad values are errors, never panics, and change nothing.
#[test]
fn the_scene_settings_reject_bad_values() {
    let mut s = animation_session(64);
    let before: Document = s.active().unwrap().doc.as_ref().clone();
    for p in [
        json!({"frames": 0}),
        json!({"frames": "many"}),
        json!({"frames": -3}),
        json!({"frames": photocraft_doc::video::MAX_FRAMES + 1}),
        json!({"frames": 1_000_001}),
        json!({"fps": 0.0}),
        json!({"fps": -24.0}),
        json!({"fps": "fast"}),
        json!({}),
    ] {
        let e = s.execute("timeline.setScene", p.clone()).expect_err(&format!("{p} must be rejected"));
        assert!(matches!(e, EngineError::BadParams { .. }), "{p}: {e}");
        assert_eq!(&s.active().unwrap().doc.as_ref().clone(), &before, "{p}: nothing changes");
    }
    // Valid values succeed and update timeline + every video layer.
    s.execute("timeline.setScene", json!({"frames": 24, "fps": 12.0})).unwrap();
    let st = s.active().unwrap();
    let t = st.doc.timeline.as_ref().unwrap();
    assert_eq!(t.duration, 24);
    assert_eq!(t.fps, 12.0);
    assert_eq!(video(&s).len(), 24);
}

/// Undoing/redoing `timeline.setScene` restores `duration`, `fps`, and video layer length while
/// preserving the session playhead position.
#[test]
fn undoing_scene_settings_restores_duration_fps_and_layer_length() {
    let mut s = animation_session(64);
    s.execute("timeline.setScene", json!({"frames": 4, "fps": 12.0})).unwrap();
    assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().duration, 4);
    assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().fps, 12.0);
    assert_eq!(video(&s).len(), 4);

    s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
    assert_eq!(playhead(&s), 2);

    assert!(s.undo(), "timeline.setScene is undoable");
    {
        let st = s.active().unwrap();
        let t = st.doc.timeline.as_ref().unwrap();
        assert_eq!(t.duration, 12);
        assert_eq!(t.fps, 24.0);
        assert_eq!(playhead(&s), 2, "playhead stays where the user left it");
        assert_eq!(video(&s).len(), 12);
    }

    assert!(s.redo(), "timeline.setScene is redoable");
    {
        let st = s.active().unwrap();
        let t = st.doc.timeline.as_ref().unwrap();
        assert_eq!(t.duration, 4);
        assert_eq!(t.fps, 12.0);
        assert_eq!(playhead(&s), 2, "playhead stays where the user left it");
        assert_eq!(video(&s).len(), 4);
    }
}
