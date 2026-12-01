//! The redraw area after the playhead moves (2D animation, task 1.1 of the master plan).
//!
//! Moving the playhead replaces the pixels the canvas shows, but the navigation paths
//! (`timeline_cmds::with_timeline` and `animation_cmds::edit_navigation`) do not go through
//! `Session::edit`, so they never said what changed: the canvas kept the redraw area of the
//! last brush stroke and repainted only that, leaving the rest of the frame stale.

use photocraft_doc::{Document, LayerContent};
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

/// The redraw area the canvas was given must cover every tile the navigation changed: a redraw
/// area that is too narrow leaves the rest of the frame stale.
fn assert_redraw_covers_the_change(s: &Session, before: &Document, after: &Document, what: &str) {
    let damage = s.active().unwrap().last_damage;
    let Some(d) = damage else {
        // A whole-document redraw covers everything.
        return;
    };
    let misses = crate::layer_multi_cmds::hint_misses(before, after, d);
    assert_eq!(misses, 0, "{what}: the redraw area {d:?} misses {misses} changed tile(s)");
}

/// Two drawings in two different tiles, so a redraw area that covers only the last stroke misses
/// the other one's tile. Frame 0 holds the first drawing, frame 1 the second.
fn two_drawings_in_two_tiles(s: &mut Session) {
    paint(s, Rect::new(8, 8, 24, 24), [1.0, 0.0, 0.0, 1.0]);
    s.hint_damage(Rect::new(8, 8, 24, 24));
    s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
    paint(s, Rect::new(300, 300, 316, 316), [0.0, 0.0, 1.0, 1.0]);
    s.hint_damage(Rect::new(300, 300, 316, 316));
}

/// Moving the playhead shows another frame: the canvas must repaint it, not only the rectangle
/// the last brush stroke touched.
#[test]
fn moving_the_playhead_redraws_the_frame_it_shows() {
    let mut s = animation_session(512);
    two_drawings_in_two_tiles(&mut s);

    let before = s.active().unwrap().doc.clone();
    s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
    let after = s.active().unwrap().doc.clone();
    assert_redraw_covers_the_change(&s, &before, &after, "timeline.setFrame");
    assert!(
        s.active().unwrap().last_damage.is_none(),
        "a video document repaints the whole canvas when the playhead moves"
    );
}

/// The same, one frame at a time.
#[test]
fn stepping_the_playhead_redraws_the_frame_it_shows() {
    for cmd in ["timeline.nextFrame", "timeline.previousFrame"] {
        let mut s = animation_session(512);
        two_drawings_in_two_tiles(&mut s);
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        paint(&mut s, Rect::new(300, 300, 316, 316), [0.0, 0.0, 1.0, 1.0]);
        s.hint_damage(Rect::new(300, 300, 316, 316));

        let before = s.active().unwrap().doc.clone();
        s.execute(cmd, json!({})).unwrap();
        let after = s.active().unwrap().doc.clone();
        assert_redraw_covers_the_change(&s, &before, &after, cmd);
    }
}

/// Moving to another drawing (the animation panel's next/previous drawing buttons) shows another
/// frame too.
#[test]
fn moving_to_another_drawing_redraws_the_frame_it_shows() {
    let mut s = animation_session(512);
    // Two drawings: the copy of frame 0 that frame 1 shows.
    s.execute("animation.duplicateCel", json!({"frame": 0})).unwrap();
    paint(&mut s, Rect::new(8, 8, 24, 24), [1.0, 0.0, 0.0, 1.0]);
    s.hint_damage(Rect::new(8, 8, 24, 24));
    s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
    paint(&mut s, Rect::new(300, 300, 316, 316), [0.0, 0.0, 1.0, 1.0]);
    s.hint_damage(Rect::new(300, 300, 316, 316));

    let before = s.active().unwrap().doc.clone();
    let r = s.execute("animation.previousDrawing", json!({})).unwrap();
    assert_eq!(r["moved"], true, "there is a drawing before frame 1");
    let after = s.active().unwrap().doc.clone();
    assert_redraw_covers_the_change(&s, &before, &after, "animation.previousDrawing");
}

/// A document without video layers changes no pixels when the playhead moves: there is nothing to
/// repaint, and the canvas must not be told to repaint the whole document.
#[test]
fn moving_the_playhead_of_a_plain_document_redraws_nothing() {
    let mut s = Session::new();
    s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
    s.execute("timeline.create", json!({"duration": 12, "fps": 24.0})).unwrap();
    s.execute("timeline.setFrame", json!({"frame": 5})).unwrap();
    let st = s.active().unwrap();
    assert_eq!(st.last_damage, Some(Rect::EMPTY), "no pixel changed, so nothing is repainted");
    assert_eq!(s.whole_redraws, 0, "a playhead move is not a whole-document redraw");
}
