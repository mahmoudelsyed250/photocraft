//! Window › Timeline: create and drive the document timeline (playhead over N frames at a frame
//! rate). Navigation doesn't add history steps. Video layers (Layer › Video Layers, added later)
//! read `current` to show their frame. Headless and scriptable so agents can render frame ranges.

use std::sync::Arc;

use photocraft_doc::{Document, FrameOverrides, Layer, Timeline};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

/// Longest timeline, in frames: every frame becomes a surface in a new video layer and a file in
/// Render Video, so `duration` is capped well before it can exhaust memory or overflow (#1009).
pub(crate) const MAX_DURATION: usize = 1_000_000;
/// Highest frame rate; larger values only come from mistakes and become `inf` as `f32` (#1009).
const MAX_FPS: f32 = 1000.0;

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

fn has_timeline(s: &Session) -> std::result::Result<(), String> {
    match s.active() {
        Some(d) if d.doc.timeline.is_some() => Ok(()),
        Some(_) => Err("no timeline (create one first)".into()),
        None => Err("no document".into()),
    }
}

/// Mutate the document timeline without a history step (navigation / metadata).
fn with_timeline(s: &mut Session, f: impl FnOnce(&mut Option<Timeline>)) -> Result<Value> {
    with_timeline_inner(s, false, f)
}

fn with_timeline_inner(s: &mut Session, nav_only: bool, f: impl FnOnce(&mut Option<Timeline>)) -> Result<Value> {
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    let generation = photocraft_raster::spill::read_error_generation();
    let mut doc = (*st.doc).clone();
    crate::video_cmds::store(&mut doc);
    f(&mut doc.timeline);
    if let Some(t) = &mut doc.timeline {
        t.clamp();
    }
    crate::video_cmds::sync(&mut doc);
    // Storing and syncing video frames bypasses edit_with: apply the same scratch guard.
    photocraft_raster::spill::check_since(generation).and_then(|()| doc.scratch_health()).map_err(EngineError::Other)?;
    let before = st.doc.clone();
    st.doc = Arc::new(doc);
    if nav_only {
        st.bump_non_edit_revision();
    } else {
        st.revision += 1;
    }
    // The canvas shows another frame now, so say what it must repaint: without this the canvas
    // keeps the last command's damage and repaints only that, leaving the frame stale. A video
    // layer's frame can change any pixel, so the whole canvas; a document without one changes
    // nothing.
    st.last_damage = crate::layer_multi_cmds::step_damage(&before, &st.doc);
    info(s)
}

fn bad(cmd: &str, msg: String) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg }
}

/// The optional `duration` param, rejected unless it's a whole number in `1..=MAX_DURATION`.
/// Before #1009 any `u64` was kept and stepping panicked on it.
fn duration_param(cmd: &str, p: &Value) -> Result<Option<usize>> {
    let Some(v) = p.get("duration").filter(|v| !v.is_null()) else { return Ok(None) };
    v.as_u64()
        .and_then(|d| usize::try_from(d).ok())
        .filter(|d| (1..=MAX_DURATION).contains(d))
        .map(Some)
        .ok_or_else(|| bad(cmd, format!("`duration` must be a whole number of frames from 1 to {MAX_DURATION}, got {v}")))
}

/// The optional `fps` param, rejected unless it's a finite number in `(0, MAX_FPS]` (#1009).
pub(crate) fn fps_param(cmd: &str, p: &Value) -> Result<Option<f32>> {
    let Some(v) = p.get("fps").filter(|v| !v.is_null()) else { return Ok(None) };
    v.as_f64()
        .filter(|f| f.is_finite() && *f > 0.0 && *f <= f64::from(MAX_FPS))
        .map(|f| Some(f as f32))
        .ok_or_else(|| bad(cmd, format!("`fps` must be a number above 0 and at most {MAX_FPS}, got {v}")))
}

fn create(s: &mut Session, p: &Value) -> Result<Value> {
    let duration = duration_param("timeline.create", p)?.unwrap_or(30);
    let fps = fps_param("timeline.create", p)?.unwrap_or(30.0);
    with_timeline(s, |t| *t = Some(Timeline::new(duration, fps)))
}

fn delete(s: &mut Session) -> Result<Value> {
    with_timeline(s, |t| *t = None)
}

#[derive(Clone, Copy)]
enum PlayheadMove {
    Set(usize),
    Step(i64),
}

impl PlayheadMove {
    fn target_frame(self, t: &Timeline) -> usize {
        let max_frame = t.duration.max(1) - 1;
        match self {
            Self::Set(frame) => frame.min(max_frame),
            Self::Step(delta) => {
                let n = usize::try_from(delta.unsigned_abs()).unwrap_or(usize::MAX);
                let moved = if delta < 0 { t.current.saturating_sub(n) } else { t.current.saturating_add(n) };
                moved.min(max_frame)
            }
        }
    }

    fn apply(self, t: &mut Timeline) {
        match self {
            Self::Set(frame) => t.current = frame,
            Self::Step(delta) => t.step(delta),
        }
    }
}

/// Move the playhead without cloning `Document` (or its `VideoData` vectors) when `st.doc` is
/// uniquely owned and the target frame changes; falls back to [`with_timeline`] otherwise.
fn navigate_playhead(s: &mut Session, mv: PlayheadMove) -> Result<Value> {
    let take_fast_path = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        st.doc.timeline.as_ref().is_some_and(|t| mv.target_frame(t) != t.current && Arc::strong_count(&st.doc) == 1)
    };
    if !take_fast_path {
        return with_timeline_inner(s, true, |t| {
            if let Some(t) = t {
                mv.apply(t);
            }
        });
    }
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    st.doc.scratch_health().map_err(EngineError::Other)?;
    let has_frame_dependent = st.doc.has_video_layers()
        || st.doc.has_active_anim_fx()
        || st.doc.has_active_anim_motion()
        || st.doc.has_active_anim_puppet()
        || st.doc.has_animated_precomps();
    let generation = photocraft_raster::spill::read_error_generation();
    let Some(mut doc) = crate::video_cmds::take_unique_doc(&mut st.doc) else {
        return with_timeline_inner(s, true, |t| {
            if let Some(t) = t {
                mv.apply(t);
            }
        });
    };
    crate::video_cmds::store(&mut doc);
    if let Some(t) = &mut doc.timeline {
        mv.apply(t);
        t.clamp();
    }
    crate::video_cmds::sync(&mut doc);
    let health = photocraft_raster::spill::check_since(generation).and_then(|()| doc.scratch_health());
    st.doc = Arc::new(doc);
    health.map_err(EngineError::Other)?;
    st.bump_non_edit_revision();
    st.last_damage = if has_frame_dependent { None } else { Some(photocraft_geom::Rect::EMPTY) };
    info(s)
}

fn set_frame(s: &mut Session, p: &Value) -> Result<Value> {
    let f =
        p.get("frame").and_then(Value::as_u64).ok_or_else(|| EngineError::BadParams { cmd: "timeline.setFrame".into(), msg: "need `frame`".into() })? as usize;
    navigate_playhead(s, PlayheadMove::Set(f))
}

fn step(s: &mut Session, delta: i64) -> Result<Value> {
    navigate_playhead(s, PlayheadMove::Step(delta))
}

fn set_props(s: &mut Session, p: &Value) -> Result<Value> {
    let fps = fps_param("timeline.setProps", p)?;
    let duration = duration_param("timeline.setProps", p)?;
    with_timeline(s, |t| {
        if let Some(t) = t {
            if let Some(fps) = fps {
                t.fps = fps;
            }
            if let Some(d) = duration {
                // A work area that reached the old end follows the new one, as in
                // `video_cmds::grow_duration` (#4170); a shrink is left to `Timeline::clamp`.
                if t.work_end >= t.duration {
                    t.work_end = d;
                }
                t.duration = d;
            }
            if let Some(ws) = p.get("workStart").and_then(Value::as_u64) {
                t.work_start = ws as usize;
            }
            if let Some(we) = p.get("workEnd").and_then(Value::as_u64) {
                t.work_end = we as usize;
            }
        }
    })
}

fn retime_video_layers(doc: &mut Document, old_fps: f32, new_fps: f32, target_frames: usize, format: photocraft_color::PixelFormat) {
    fn walk(layers: &mut [Layer], ratio: f64, target_frames: usize, format: photocraft_color::PixelFormat) {
        for l in layers.iter_mut() {
            if let Some(v) = &mut l.video {
                let old_len = v.exposure.len();
                if old_len == 0 {
                    v.resize(target_frames, format);
                } else {
                    let mut new_exp = Vec::with_capacity(target_frames);
                    let mut new_ov = FrameOverrides::default();
                    for f_new in 0..target_frames {
                        let f_old = (((f_new as f64) * ratio).floor() as usize).min(old_len - 1);
                        new_exp.push(v.exposure[f_old]);
                        if let Some(ov) = v.overrides.at(f_old) {
                            new_ov.set(f_new, ov.clone());
                        }
                    }
                    v.exposure = new_exp;
                    v.overrides = new_ov;
                    v.compact();
                }
            }
            if let Some(ch) = l.children_mut() {
                walk(ch, ratio, target_frames, format);
            }
        }
    }
    let ratio = f64::from(old_fps.max(1e-3)) / f64::from(new_fps.max(1e-3));
    walk(&mut doc.layers, ratio, target_frames, format);
}

fn remap_audio_markers_for_fps(doc: &mut Document, old_fps: f32, new_fps: f32, length: usize) {
    let Some(audio) = doc.audio.as_mut() else { return };
    if audio.markers.is_empty() {
        return;
    }
    let ratio = f64::from(new_fps.max(1e-3)) / f64::from(old_fps.max(1e-3));
    let max_frame = length.saturating_sub(1) as f64;
    for m in &mut audio.markers {
        m.frame = (((m.frame as f64) * ratio).round().clamp(0.0, max_frame)) as usize;
    }
    audio.markers.sort_by(|a, b| a.frame.cmp(&b.frame).then_with(|| a.id.0.cmp(&b.id.0)));
}

/// `timeline.setScene`: the scene's length and frame rate. Unlike `timeline.setProps`, which
/// changes the timeline alone, this one changes the scene: every video layer's frame count
/// follows the new length, so a scene of 48 frames really has 48 frames to draw on (and a shorter
/// one drops the frames past its end). It is a history step: the frames it drops are the artist's
/// work, and undo brings them back.
fn set_scene(s: &mut Session, p: &Value) -> Result<Value> {
    let max_frames = photocraft_doc::video::MAX_FRAMES;
    // The scene's length in frames, as a whole number every video layer can hold.
    let frames = match p.get("frames").filter(|v| !v.is_null()) {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|d| usize::try_from(d).ok())
                .filter(|d| (1..=max_frames).contains(d))
                .ok_or_else(|| bad("timeline.setScene", format!("`frames` must be a whole number of frames from 1 to {max_frames}, got {v}")))?,
        ),
    };
    let fps = fps_param("timeline.setScene", p)?;
    let retime_drawings = match p.get("retimeDrawings") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(v) => return Err(bad("timeline.setScene", format!("`retimeDrawings` must be true or false, got {v}"))),
    };
    if frames.is_none() && fps.is_none() {
        return Err(EngineError::BadParams { cmd: "timeline.setScene".into(), msg: "need `frames` or `fps`".into() });
    }
    s.edit("Scene Settings", |doc, _active| {
        let (old_fps, old_duration) = {
            let Some(t) = doc.timeline.as_ref() else {
                return Err(EngineError::BadParams { cmd: "timeline.setScene".into(), msg: "no timeline (create one first)".into() });
            };
            (t.fps.max(1e-3), t.duration.max(1))
        };
        let new_fps = fps.unwrap_or(old_fps);
        let fps_changed = (new_fps - old_fps).abs() > 1e-4;
        let target_frames = if let Some(d) = frames {
            d
        } else if retime_drawings && fps_changed {
            ((old_duration as f64) * (f64::from(new_fps) / f64::from(old_fps)))
                .round()
                .clamp(1.0, max_frames as f64) as usize
        } else {
            old_duration
        };

        if retime_drawings && fps_changed {
            crate::video_cmds::store(doc);
        }
        if let Some(t) = doc.timeline.as_mut() {
            t.fps = new_fps;
            if retime_drawings && fps_changed {
                let scale = f64::from(new_fps) / f64::from(old_fps);
                t.current = (((t.current as f64) * scale).round().clamp(0.0, target_frames.saturating_sub(1) as f64)) as usize;
                t.work_start = (((t.work_start as f64) * scale).round().clamp(0.0, target_frames.saturating_sub(1) as f64)) as usize;
                if t.work_end >= old_duration {
                    t.work_end = target_frames;
                } else {
                    t.work_end = (((t.work_end as f64) * scale).round().clamp(1.0, target_frames as f64)) as usize;
                }
            } else if t.work_end >= t.duration {
                // A work area that reached the old end follows the new one, as in `set_props`.
                t.work_end = target_frames;
            }
            t.duration = target_frames;
        }
        let length = doc.timeline.as_ref().map_or(1, |t| t.duration);
        let format = doc.pixel_format();
        if retime_drawings && fps_changed {
            retime_video_layers(doc, old_fps, new_fps, length, format);
        }
        crate::video_cmds::resize_layers(doc, length, format);
        if fps_changed {
            remap_audio_markers_for_fps(doc, old_fps, new_fps, length);
        }
        if let Some(t) = doc.timeline.as_mut() {
            t.clamp();
        }
        crate::video_cmds::sync(doc);
        Ok(())
    })?;
    info(s)
}

fn info(s: &mut Session) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    Ok(match &st.doc.timeline {
        Some(t) => {
            json!({"timeline": {"fps": t.fps, "duration": t.duration, "current": t.current, "workStart": t.work_start, "workEnd": t.work_end, "time": t.time()}})
        }
        None => json!({"timeline": null}),
    })
}

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: false, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!("timeline.create", "Create Video Timeline", r#"{duration?:30, fps?:30} → {timeline}"#, has_doc, |s, p| create(s, p)),
        spec!("timeline.delete", "Delete Timeline", "{} → {timeline:null}", has_timeline, |s, _| delete(s)),
        spec!("timeline.setFrame", "Go to Frame", r#"{frame} → {timeline}"#, has_timeline, |s, p| set_frame(s, p)),
        CommandSpec {
            id: "timeline.nextFrame",
            label: "Next Frame",
            menu: &[],
            shortcut: Some("Alt+PageDown"),
            params: "{} → {timeline}",
            enabled: has_timeline,
            journal: false,
            run: |s, _| step(s, 1),
        },
        CommandSpec {
            id: "timeline.previousFrame",
            label: "Previous Frame",
            menu: &[],
            shortcut: Some("Alt+PageUp"),
            params: "{} → {timeline}",
            enabled: has_timeline,
            journal: false,
            run: |s, _| step(s, -1),
        },
        spec!("timeline.setProps", "Timeline Settings", r#"{fps?, duration?, workStart?, workEnd?} → {timeline}"#, has_timeline, |s, p| set_props(s, p)),
        spec!("timeline.setScene", "Scene Settings", r#"{frames?, fps?, retimeDrawings?:false} → {timeline}"#, has_timeline, |s, p| set_scene(s, p)),
        spec!("timeline.info", "Timeline Info", "{} → {timeline}", has_doc, |s, _| info(s)),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_navigate_delete() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        assert_eq!(s.execute("timeline.info", json!({})).unwrap()["timeline"], Value::Null);
        let r = s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        assert_eq!(r["timeline"]["duration"], 24);
        assert_eq!(r["timeline"]["current"], 0);
        // Navigate.
        s.execute("timeline.setFrame", json!({"frame": 10})).unwrap();
        s.execute("timeline.nextFrame", json!({})).unwrap();
        assert_eq!(s.execute("timeline.info", json!({})).unwrap()["timeline"]["current"], 11);
        s.execute("timeline.previousFrame", json!({})).unwrap();
        assert_eq!(s.execute("timeline.info", json!({})).unwrap()["timeline"]["current"], 10);
        // Clamp beyond the end.
        let r = s.execute("timeline.setFrame", json!({"frame": 999})).unwrap();
        assert_eq!(r["timeline"]["current"], 23);
        // Props.
        s.execute("timeline.setProps", json!({"fps": 30.0})).unwrap();
        assert_eq!(s.execute("timeline.info", json!({})).unwrap()["timeline"]["fps"], 30.0);
        // Delete.
        s.execute("timeline.delete", json!({})).unwrap();
        assert_eq!(s.execute("timeline.info", json!({})).unwrap()["timeline"], Value::Null);
    }

    /// The document's timeline, revision and history depth, to show a rejected command changed nothing.
    fn snapshot(s: &Session) -> (Option<Timeline>, u64, usize) {
        let st = s.active().unwrap();
        (st.doc.timeline.clone(), st.revision, st.history.past_len())
    }

    fn current(s: &mut Session) -> Value {
        s.execute("timeline.info", json!({})).unwrap()["timeline"]["current"].clone()
    }

    /// #1009: `timeline.create` kept any `duration` (even `u64::MAX`) and `fps`, and stepping then
    /// panicked in `i64::clamp`. Bad values are now rejected before anything changes.
    #[test]
    fn create_rejects_out_of_range_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 5})).unwrap();
        let before = snapshot(&s);
        let too_long = MAX_DURATION as u64 + 1;
        for p in [
            json!({"duration": 0}),
            json!({"duration": u64::MAX}),
            json!({"duration": i64::MAX as u64 + 1}),
            json!({"duration": too_long}),
            json!({"duration": -1}),
            json!({"duration": 2.5}),
            json!({"duration": "24"}),
            json!({"fps": 0.0}),
            json!({"fps": -24.0}),
            json!({"fps": MAX_FPS as f64 + 1.0}),
            json!({"fps": 1e300}),
            json!({"fps": "fast"}),
        ] {
            let e = s.execute("timeline.create", p.clone()).expect_err(&format!("{p} must be rejected"));
            assert!(matches!(e, EngineError::BadParams { .. }), "{p}: {e}");
            assert_eq!(snapshot(&s), before, "{p}: nothing changes");
        }
        // The issue's repro: stepping still works on the surviving timeline.
        s.execute("timeline.nextFrame", json!({})).unwrap();
        assert_eq!(current(&mut s), 6);
        s.execute("timeline.previousFrame", json!({})).unwrap();
        assert_eq!(current(&mut s), 5);
        // Control: the largest accepted values still create a timeline that steps at both ends.
        let r = s.execute("timeline.create", json!({"duration": MAX_DURATION, "fps": MAX_FPS as f64})).unwrap();
        assert_eq!(r["timeline"]["duration"], MAX_DURATION);
        s.execute("timeline.previousFrame", json!({})).unwrap();
        assert_eq!(current(&mut s), 0);
        s.execute("timeline.setFrame", json!({"frame": MAX_DURATION})).unwrap();
        s.execute("timeline.nextFrame", json!({})).unwrap();
        assert_eq!(current(&mut s), MAX_DURATION - 1);
        // Control: `null` means "use the default", as before.
        let r = s.execute("timeline.create", json!({"duration": null, "fps": null})).unwrap();
        assert_eq!((r["timeline"]["duration"].as_u64(), r["timeline"]["fps"].as_f64()), (Some(30), Some(30.0)));
    }

    /// #1009: `timeline.setProps` could store the same out-of-range `duration` and `fps`.
    #[test]
    fn set_props_rejects_out_of_range_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        let before = snapshot(&s);
        for p in [json!({"duration": 0}), json!({"duration": u64::MAX}), json!({"fps": 0.0}), json!({"fps": -1.0}), json!({"fps": 30.0, "duration": 0})] {
            let e = s.execute("timeline.setProps", p.clone()).expect_err(&format!("{p} must be rejected"));
            assert!(matches!(e, EngineError::BadParams { .. }), "{p}: {e}");
            assert_eq!(snapshot(&s), before, "{p}: nothing changes");
        }
        s.execute("timeline.nextFrame", json!({})).unwrap();
        assert_eq!(current(&mut s), 1);
    }

    /// A longer `duration` moves a work area that reached the old end to the new end, like
    /// `video_cmds::grow_duration` (#4170); a narrowed one and an explicit `workEnd` stay put.
    #[test]
    fn set_props_longer_duration_moves_full_work_area() {
        let work = |r: &Value| (r["timeline"]["workStart"].as_u64(), r["timeline"]["workEnd"].as_u64());
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        s.execute("timeline.create", json!({"duration": 30})).unwrap();
        let r = s.execute("timeline.setProps", json!({"duration": 60})).unwrap();
        assert_eq!(work(&r), (Some(0), Some(60)), "the full work area follows the new end");
        let r = s.execute("timeline.setProps", json!({"duration": 90, "workEnd": 45})).unwrap();
        assert_eq!(work(&r), (Some(0), Some(45)), "an explicit workEnd wins");
        s.execute("timeline.setProps", json!({"workStart": 2, "workEnd": 10})).unwrap();
        let r = s.execute("timeline.setProps", json!({"duration": 120})).unwrap();
        assert_eq!(work(&r), (Some(2), Some(10)), "a narrowed work area stays put");
    }

    /// #1009: a timeline stored with `duration` 0 or `u64::MAX` (an old or hand-edited file) steps
    /// without panicking and lands on a valid frame.
    #[test]
    fn step_is_safe_on_any_stored_timeline() {
        for duration in [0, 1, usize::MAX] {
            for current in [0, usize::MAX] {
                for (cmd, delta) in [("timeline.nextFrame", 1i64), ("timeline.previousFrame", -1)] {
                    let mut s = Session::new();
                    s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
                    let st = s.active_mut().unwrap();
                    let mut doc = (*st.doc).clone();
                    doc.timeline = Some(Timeline {
                        fps: f32::NAN,
                        duration,
                        current,
                        work_start: usize::MAX,
                        work_end: 0,
                        ..Default::default()
                    });
                    st.doc = Arc::new(doc);
                    let r = s.execute(cmd, json!({})).unwrap_or_else(|e| panic!("{cmd} d={duration} c={current}: {e}"));
                    let t = &r["timeline"];
                    let d = t["duration"].as_u64().unwrap();
                    let c = t["current"].as_u64().unwrap();
                    assert!(d >= 1 && c < d, "{cmd} d={duration} c={current}: {t}");
                    if duration == usize::MAX && current == 0 {
                        assert_eq!(c, if delta > 0 { 1 } else { 0 });
                    }
                }
            }
        }
    }

    #[test]
    fn navigation_without_timeline_errors() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        assert!(s.execute("timeline.setFrame", json!({"frame": 1})).is_err());
    }

    #[test]
    fn set_scene_fps_keeps_audio_seconds_remaps_markers_and_retimes_only_when_requested() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        s.execute("layer.new.layer", json!({"name": "Anim"})).unwrap();
        let lid = s.active().unwrap().active_layer.unwrap();

        // Draw distinct cels at frame 0 (red) and frame 8 (blue).
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 8, "height": 8})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 8})).unwrap();
        s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        // Attach audio clip at 0.5s and marker at frame 12 (0.5s @ 24fps).
        let audio = photocraft_doc::AudioTimeline::from_f32_samples("vox.wav", &vec![0.25f32; 8000], 8000, 1).unwrap();
        {
            let st = s.active_mut().unwrap();
            let mut doc = (*st.doc).clone();
            let mut a = audio;
            a.tracks[0].clips[0].timeline_start_sec = 0.5;
            doc.audio = Some(a);
            st.doc = Arc::new(doc);
        }
        s.execute("animation.audio.addMarker", json!({"frame": 12, "label": "كلمة"})).unwrap();

        // 1) Default FPS change (24 -> 12, retimeDrawings omitted / false):
        // drawings stay at frame 0 & 8, audio clip stays at 0.5s, marker remaps 12 -> 6!
        s.execute("timeline.setScene", json!({"fps": 12.0})).unwrap();
        let st = s.active().unwrap();
        assert_eq!(st.doc.timeline.as_ref().unwrap().duration, 24);
        assert_eq!(st.doc.audio.as_ref().unwrap().primary_clip().unwrap().timeline_start_sec, 0.5);
        assert_eq!(st.doc.audio.as_ref().unwrap().markers[0].frame, 6);
        let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
        assert!(!v.cel_at(8).unwrap().is_empty());
        assert!(v.cel_at(4).unwrap().is_empty());

        // Undo back to 24fps @ 24 frames, marker back at 12.
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().markers[0].frame, 12);

        // 2) Explicit retimeDrawings: true (24 -> 12): duration becomes 12, frame 8 drawing moves to frame 4!
        s.execute("timeline.setScene", json!({"fps": 12.0, "retimeDrawings": true})).unwrap();
        let st = s.active().unwrap();
        assert_eq!(st.doc.timeline.as_ref().unwrap().duration, 12);
        assert_eq!(st.doc.audio.as_ref().unwrap().primary_clip().unwrap().timeline_start_sec, 0.5);
        assert_eq!(st.doc.audio.as_ref().unwrap().markers[0].frame, 6);
        let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
        assert!(!v.cel_at(4).unwrap().is_empty(), "frame 8 @ 24fps maps to frame 4 @ 12fps");

        // Undo restores original 24 frames, marker 12, and drawing at frame 8 in 1 step.
        assert!(s.undo());
        let st = s.active().unwrap();
        assert_eq!(st.doc.timeline.as_ref().unwrap().duration, 24);
        assert_eq!(st.doc.audio.as_ref().unwrap().markers[0].frame, 12);
        let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
        assert!(!v.cel_at(8).unwrap().is_empty());
        assert!(v.cel_at(4).unwrap().is_empty());
    }

    #[test]
    fn playhead_navigation_avoids_video_clone_and_preserves_damage_and_weak_invalidation() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 12, "fps": 24.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let lid = s.active().unwrap().active_layer.unwrap();

        // Detach from history snapshot so Arc::strong_count == 1.
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        let (cels_ptr, exposure_ptr, weak) = {
            let st = s.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1);
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            (v.cels.as_ptr(), v.exposure.as_ptr(), Arc::downgrade(&st.doc))
        };

        // Verify pointer stability after EVERY individual step (not only after two steps, where
        // an allocator could otherwise reuse freed memory across alternating clones).
        s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        {
            let st = s.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1);
            assert_eq!(st.doc.timeline.as_ref().unwrap().current, 2);
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            assert_eq!(v.cels.as_ptr(), cels_ptr);
            assert_eq!(v.exposure.as_ptr(), exposure_ptr);
            assert_eq!(weak.strong_count(), 0);
            assert!(st.last_damage.is_none());
        }

        s.execute("timeline.nextFrame", json!({})).unwrap();
        {
            let st = s.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1);
            assert_eq!(st.doc.timeline.as_ref().unwrap().current, 3);
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            assert_eq!(v.cels.as_ptr(), cels_ptr);
            assert_eq!(v.exposure.as_ptr(), exposure_ptr);
            assert!(st.last_damage.is_none());
        }

        s.execute("timeline.previousFrame", json!({})).unwrap();
        {
            let st = s.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1);
            assert_eq!(st.doc.timeline.as_ref().unwrap().current, 2);
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            assert_eq!(v.cels.as_ptr(), cels_ptr);
            assert_eq!(v.exposure.as_ptr(), exposure_ptr);
            assert!(st.last_damage.is_none());
        }

        // Static document (timeline, no video/anim layers) stepping 1 -> 2 reports empty damage.
        let mut static_s = Session::new();
        static_s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        static_s.execute("timeline.create", json!({"duration": 12, "fps": 24.0})).unwrap();
        static_s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        let static_weak = {
            let st = static_s.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1);
            Arc::downgrade(&st.doc)
        };
        static_s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        let st = static_s.active().unwrap();
        assert_eq!(st.doc.timeline.as_ref().unwrap().current, 2);
        assert_eq!(static_weak.strong_count(), 0);
        assert_eq!(st.last_damage, Some(photocraft_geom::Rect::EMPTY));
    }
}
