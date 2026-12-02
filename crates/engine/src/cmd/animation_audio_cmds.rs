//! 2D animation audio commands: import multi-format audio into the document, inspect properties,
//! adjust timing/volume/pan/mute/solo, or remove tracks (`animation.audio.*`).

use std::sync::Arc;

use photocraft_doc::{AudioAsset, AudioAssetId, AudioClipId, AudioTimeline, AudioTrackId, Timeline};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_AUDIO_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_AUDIO_OFFSET: i32 = 100_000;
const MAX_AUDIO_SECONDS: f64 = 36_000.0;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

fn has_audio(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or("no document")?;
    if st.doc.audio.as_ref().is_some_and(|a| !a.is_empty()) {
        Ok(())
    } else {
        Err("document has no audio track".into())
    }
}

fn has_timeline(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or("no document")?;
    if st.doc.timeline.is_some() { Ok(()) } else { Err("no timeline (create one first)".into()) }
}

fn opt_offset(cmd: &str, p: &Value) -> Result<Option<i32>> {
    let Some(v) = p.get("offset").filter(|v| !v.is_null()) else { return Ok(None) };
    let n = v
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|n| (-MAX_AUDIO_OFFSET..=MAX_AUDIO_OFFSET).contains(n))
        .ok_or_else(|| bad(cmd, format!("`offset` must be an integer in -{MAX_AUDIO_OFFSET}..={MAX_AUDIO_OFFSET}, got {v}")))?;
    Ok(Some(n))
}

fn opt_f64_range(cmd: &str, p: &Value, key: &str, min: f64, max: f64) -> Result<Option<f64>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    let val = v
        .as_f64()
        .filter(|f| f.is_finite() && (min..=max).contains(f))
        .ok_or_else(|| bad(cmd, format!("`{key}` must be a finite number in {min}..={max}, got {v}")))?;
    Ok(Some(val))
}

fn opt_f32_range(cmd: &str, p: &Value, key: &str, min: f64, max: f64) -> Result<Option<f32>> {
    Ok(opt_f64_range(cmd, p, key, min, max)?.map(|f| f as f32))
}

fn opt_u64(cmd: &str, p: &Value, key: &str) -> Result<Option<u64>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    let val = v.as_u64().ok_or_else(|| bad(cmd, format!("`{key}` must be a non-negative integer, got {v}")))?;
    Ok(Some(val))
}

fn opt_bool(cmd: &str, p: &Value, key: &str) -> Result<Option<bool>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(bad(cmd, format!("`{key}` must be true or false, got {v}"))),
    }
}

fn import_audio(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.import";
    let path_str = p
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad(CMD, "need a non-empty `path`"))?
        .to_string();
    let offset = opt_offset(CMD, p)?;
    let start_sec_param = opt_f64_range(CMD, p, "startSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?;
    let add_track = opt_bool(CMD, p, "addTrack")?.unwrap_or(false);

    let resolved = crate::doc_path::resolve(&path_str).map_err(|why| crate::doc_path::refusal("the audio file", &path_str, why))?;
    let bytes = crate::allocation::read_file_within(&resolved, MAX_AUDIO_FILE_BYTES)
        .map_err(|e| EngineError::Other(format!("could not read `{}`: {e}", resolved.display())))?;

    let path_obj = std::path::Path::new(&path_str);
    let hint_ext = path_obj.extension().and_then(|e| e.to_str());
    let decoded = photocraft_io::wav::decode_audio(&bytes, hint_ext)
        .map_err(|e| EngineError::Other(format!("could not decode audio `{path_str}`: {e}")))?;

    let display_name = path_obj.file_name().and_then(|n| n.to_str()).unwrap_or("audio.wav").to_string();
    let asset = Arc::new(
        AudioAsset::from_pcm_i16(AudioAssetId::fresh(), display_name, decoded.sample_rate, decoded.channels, Arc::new(decoded.samples))
            .map_err(EngineError::Other)?,
    );

    s.edit("Import Audio", |doc, _| {
        let dur_sec = asset.duration_seconds();
        let fps = doc.timeline.as_ref().map_or(12.0f32, |t| t.fps.max(1e-3));
        let start_sec = start_sec_param.unwrap_or_else(|| offset.map_or(0.0, |off| f64::from(off) / f64::from(fps)));

        if let Some(t) = &mut doc.timeline {
            if let Some(off) = offset {
                t.audio_offset = off;
            }
        } else {
            let needed = ((dur_sec * f64::from(fps)).ceil() as usize).clamp(12, photocraft_doc::video::MAX_FRAMES);
            let mut tl = Timeline::new(needed, fps);
            if let Some(off) = offset {
                tl.audio_offset = off;
            }
            doc.timeline = Some(tl);
        }

        if add_track && let Some(audio) = doc.audio.as_mut() {
            let _ = audio.add_asset_as_track(asset, start_sec);
        } else {
            doc.audio = Some(AudioTimeline::from_single_asset(asset, start_sec));
        }
        Ok(())
    })?;
    info(s)
}

fn remove_audio(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.remove";
    let track_id = opt_u64(CMD, p, "trackId")?.map(AudioTrackId);
    let has_it = s.active().is_some_and(|st| st.doc.audio.as_ref().is_some_and(|a| !a.is_empty()));
    if !has_it {
        return Err(bad(CMD, "document has no audio track"));
    }
    if let Some(tid) = track_id {
        let exists = s.active().is_some_and(|st| st.doc.audio.as_ref().is_some_and(|a| a.track_by_id(tid).is_some()));
        if !exists {
            return Err(bad(CMD, format!("audio track {} not found", tid.0)));
        }
    }
    s.edit("Remove Audio", |doc, _| {
        if let Some(tid) = track_id {
            if let Some(audio) = doc.audio.as_mut() {
                audio.tracks.retain(|t| t.id != tid);
                audio.prune_unused_assets();
                if audio.is_empty() {
                    doc.audio = None;
                }
            }
        } else {
            doc.audio = None;
        }
        Ok(())
    })?;
    info(s)
}

struct AudioPropUpdates {
    track_id: Option<AudioTrackId>,
    clip_id: Option<AudioClipId>,
    offset: Option<i32>,
    start_sec: Option<f64>,
    source_offset_sec: Option<f64>,
    duration_sec: Option<f64>,
    volume: Option<f32>,
    pan: Option<f32>,
    muted: Option<bool>,
    solo: Option<bool>,
    locked: Option<bool>,
    visible: Option<bool>,
    waveform_visible: Option<bool>,
    gain: Option<f32>,
    fade_in_sec: Option<f64>,
    fade_out_sec: Option<f64>,
    playback_rate: Option<f32>,
}

impl AudioPropUpdates {
    fn parse(cmd: &str, p: &Value) -> Result<Self> {
        let muted = match opt_bool(cmd, p, "muted")? {
            Some(v) => Some(v),
            None => opt_bool(cmd, p, "mute")?,
        };
        let u = Self {
            track_id: opt_u64(cmd, p, "trackId")?.map(AudioTrackId),
            clip_id: opt_u64(cmd, p, "clipId")?.map(AudioClipId),
            offset: opt_offset(cmd, p)?,
            start_sec: opt_f64_range(cmd, p, "startSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?,
            source_offset_sec: opt_f64_range(cmd, p, "sourceOffsetSec", 0.0, MAX_AUDIO_SECONDS)?,
            duration_sec: opt_f64_range(cmd, p, "durationSec", 0.001, MAX_AUDIO_SECONDS)?,
            volume: opt_f32_range(cmd, p, "volume", 0.0, 2.0)?,
            pan: opt_f32_range(cmd, p, "pan", -1.0, 1.0)?,
            muted,
            solo: opt_bool(cmd, p, "solo")?,
            locked: opt_bool(cmd, p, "locked")?,
            visible: opt_bool(cmd, p, "visible")?,
            waveform_visible: opt_bool(cmd, p, "waveformVisible")?,
            gain: opt_f32_range(cmd, p, "gain", 0.0, 2.0)?,
            fade_in_sec: opt_f64_range(cmd, p, "fadeInSec", 0.0, MAX_AUDIO_SECONDS)?,
            fade_out_sec: opt_f64_range(cmd, p, "fadeOutSec", 0.0, MAX_AUDIO_SECONDS)?,
            playback_rate: opt_f32_range(cmd, p, "playbackRate", 0.25, 4.0)?,
        };
        if u.is_empty() {
            return Err(bad(cmd, "need at least one audio property to update"));
        }
        Ok(u)
    }

    fn is_empty(&self) -> bool {
        self.offset.is_none()
            && self.start_sec.is_none()
            && self.source_offset_sec.is_none()
            && self.duration_sec.is_none()
            && self.volume.is_none()
            && self.pan.is_none()
            && self.muted.is_none()
            && self.solo.is_none()
            && self.locked.is_none()
            && self.visible.is_none()
            && self.waveform_visible.is_none()
            && self.gain.is_none()
            && self.fade_in_sec.is_none()
            && self.fade_out_sec.is_none()
            && self.playback_rate.is_none()
    }

    fn needs_audio(&self) -> bool {
        self.track_id.is_some()
            || self.clip_id.is_some()
            || self.start_sec.is_some()
            || self.source_offset_sec.is_some()
            || self.duration_sec.is_some()
            || self.volume.is_some()
            || self.pan.is_some()
            || self.muted.is_some()
            || self.solo.is_some()
            || self.locked.is_some()
            || self.visible.is_some()
            || self.waveform_visible.is_some()
            || self.gain.is_some()
            || self.fade_in_sec.is_some()
            || self.fade_out_sec.is_some()
            || self.playback_rate.is_some()
    }
}

fn apply_track_updates(track: &mut photocraft_doc::AudioTrack, u: &AudioPropUpdates) {
    if let Some(v) = u.volume {
        track.volume = v;
    }
    if let Some(p) = u.pan {
        track.pan = p;
    }
    if let Some(m) = u.muted {
        track.mute = m;
    }
    if let Some(so) = u.solo {
        track.solo = so;
    }
    if let Some(lk) = u.locked {
        track.locked = lk;
    }
    if let Some(vis) = u.visible {
        track.visible = vis;
    }
    if let Some(wf) = u.waveform_visible {
        track.waveform_visible = wf;
    }
}

fn apply_clip_updates(
    clip: &mut photocraft_doc::AudioClip,
    assets: &std::collections::BTreeMap<AudioAssetId, Arc<AudioAsset>>,
    fps: f32,
    u: &AudioPropUpdates,
) {
    if let Some(s) = u.start_sec {
        clip.timeline_start_sec = s;
    } else if let Some(off) = u.offset {
        clip.timeline_start_sec = f64::from(off) / f64::from(fps);
    }
    if let Some(so) = u.source_offset_sec {
        clip.source_offset_sec = so;
    }
    if let Some(d) = u.duration_sec {
        clip.duration_sec = d;
    }
    if let Some(g) = u.gain {
        clip.gain = g;
    }
    if let Some(fi) = u.fade_in_sec {
        clip.fade_in_sec = fi;
    }
    if let Some(fo) = u.fade_out_sec {
        clip.fade_out_sec = fo;
    }
    if let Some(pr) = u.playback_rate {
        clip.playback_rate = pr;
    }
    let asset_dur = assets.get(&clip.asset_id).map_or(0.0, |a| a.duration_seconds());
    clip.sanitize(asset_dur);
}

fn apply_audio_updates(doc: &mut photocraft_doc::Document, cmd: &str, u: &AudioPropUpdates) -> Result<()> {
    let fps = doc.timeline.as_ref().map_or(12.0f32, |t| t.fps.max(1e-3));
    if let Some(off) = u.offset {
        let Some(tl) = doc.timeline.as_mut() else {
            return Err(bad(cmd, "no timeline"));
        };
        tl.audio_offset = off;
    }
    if !u.needs_audio() && u.offset.is_some() && doc.audio.is_none() {
        return Ok(());
    }
    let Some(audio) = doc.audio.as_mut() else {
        return Err(bad(cmd, "document has no audio track"));
    };
    let track_idx = match u.track_id {
        Some(tid) => audio.tracks.iter().position(|t| t.id == tid).ok_or_else(|| bad(cmd, "audio track not found"))?,
        None => {
            if audio.tracks.is_empty() {
                return Err(bad(cmd, "document has no audio track"));
            }
            0
        }
    };
    let assets = &audio.assets;
    let track = audio.tracks.get_mut(track_idx).ok_or_else(|| bad(cmd, "audio track not found"))?;
    apply_track_updates(track, u);
    let clip_opt = match u.clip_id {
        Some(cid) => track.clips.iter_mut().find(|c| c.id == cid),
        None => track.clips.first_mut(),
    };
    if let Some(clip) = clip_opt {
        apply_clip_updates(clip, assets, fps, u);
    }
    Ok(())
}

fn set_props(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.setProps";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(CMD, "expected a JSON object"));
    }
    let updates = AudioPropUpdates::parse(CMD, p)?;
    if updates.needs_audio() && s.active().is_none_or(|st| st.doc.audio.as_ref().is_none_or(AudioTimeline::is_empty)) {
        return Err(bad(CMD, "document has no audio track"));
    }
    s.edit("Audio Properties", |doc, _| apply_audio_updates(doc, CMD, &updates))?;
    info(s)
}

fn info(s: &Session) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let offset = st.doc.timeline.as_ref().map_or(0, |t| t.audio_offset);
    Ok(match &st.doc.audio {
        Some(a) if !a.is_empty() => {
            let primary = a.primary_track();
            let primary_clip = a.primary_clip();
            let primary_asset = a.primary_asset();
            let tracks_json: Vec<Value> = a
                .tracks
                .iter()
                .map(|tr| {
                    let clips_json: Vec<Value> = tr
                        .clips
                        .iter()
                        .map(|c| {
                            json!({
                                "id": c.id.0,
                                "assetId": c.asset_id.0,
                                "startSec": c.timeline_start_sec,
                                "sourceOffsetSec": c.source_offset_sec,
                                "durationSec": c.duration_sec,
                                "gain": c.gain,
                                "fadeInSec": c.fade_in_sec,
                                "fadeOutSec": c.fade_out_sec,
                                "playbackRate": c.playback_rate,
                            })
                        })
                        .collect();
                    json!({
                        "id": tr.id.0,
                        "name": tr.name,
                        "mute": tr.mute,
                        "solo": tr.solo,
                        "volume": tr.volume,
                        "pan": tr.pan,
                        "locked": tr.locked,
                        "visible": tr.visible,
                        "waveformVisible": tr.waveform_visible,
                        "clips": clips_json,
                    })
                })
                .collect();
            json!({
                "audio": {
                    "name": primary.map_or("", |t| t.name.as_str()),
                    "sampleRate": primary_asset.map_or(48_000, |asst| asst.sample_rate),
                    "channels": primary_asset.map_or(1, |asst| asst.channels),
                    "durationSeconds": primary_asset.map_or(0.0, |asst| asst.duration_seconds()),
                    "totalDurationSeconds": a.total_duration_seconds(),
                    "startSec": primary_clip.map_or(0.0, |c| c.timeline_start_sec),
                    "volume": primary.map_or(1.0, |t| t.volume),
                    "muted": primary.is_some_and(|t| t.mute),
                    "offset": offset,
                    "trackCount": a.tracks.len(),
                    "tracks": tracks_json,
                    "markers": a.markers.len(),
                }
            })
        }
        _ => json!({ "audio": null }),
    })
}

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: true, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!("animation.audio.import", "Import Audio…", r#"{path, startSec?:0.0, offset?:0, addTrack?:false} → {audio}"#, has_doc, |s, p| {
            import_audio(s, p)
        }),
        spec!("animation.audio.remove", "Remove Audio", r#"{trackId?:u64} → {audio}"#, has_audio, |s, p| remove_audio(s, p)),
        spec!(
            "animation.audio.setProps",
            "Set Audio Properties",
            r#"{trackId?:u64, clipId?:u64, startSec?:f64, offset?:i32, sourceOffsetSec?:f64, durationSec?:f64, volume?:0..2, pan?:-1..1, muted?:bool, solo?:bool, locked?:bool, visible?:bool, waveformVisible?:bool, gain?:0..2, fadeInSec?:f64, fadeOutSec?:f64, playbackRate?:0.25..4} → {audio}"#,
            has_timeline,
            |s, p| set_props(s, p)
        ),
        CommandSpec {
            id: "animation.audio.info",
            label: "Audio Info",
            menu: &[],
            shortcut: None,
            params: "{} → {audio}",
            enabled: has_doc,
            journal: false,
            run: |s, _| info(s),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_wav(samples: &[i16], rate: u32) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn import_set_props_undo_redo_and_remove_audio() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("voice.wav");
        std::fs::write(&wav_path, test_wav(&[0, 12000, -12000, 6000], 8000)).expect("write wav");

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        s.execute("timeline.create", json!({"duration": 10, "fps": 12.0})).unwrap();

        let r = s.execute("animation.audio.import", json!({"path": wav_path.to_string_lossy(), "offset": 3})).unwrap();
        assert_eq!(r["audio"]["name"], "voice.wav");
        assert_eq!(r["audio"]["offset"], 3);
        assert!(s.active().unwrap().doc.audio.is_some());

        let r = s.execute("animation.audio.setProps", json!({"offset": -2, "volume": 0.5, "muted": true})).unwrap();
        assert_eq!(r["audio"]["offset"], -2);
        assert_eq!(r["audio"]["volume"], 0.5);
        assert_eq!(r["audio"]["muted"], true);

        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().audio_offset, 3);
        assert!(!s.active().unwrap().doc.audio.as_ref().unwrap().primary_track().unwrap().mute);

        s.execute("animation.audio.remove", json!({})).unwrap();
        assert!(s.active().unwrap().doc.audio.is_none());
    }

    #[test]
    fn multi_track_seconds_positioning_survives_fps_change() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("voice48k.wav");
        let pcm = vec![10_000i16; 48_000];
        std::fs::write(&wav_path, test_wav(&pcm, 48_000)).expect("write wav");

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        s.execute("animation.audio.import", json!({"path": wav_path.to_string_lossy(), "startSec": 0.5})).unwrap();
        let r = s.execute("animation.audio.import", json!({"path": wav_path.to_string_lossy(), "startSec": 1.25, "addTrack": true})).unwrap();
        assert_eq!(r["audio"]["trackCount"], 2);
        assert_eq!(r["audio"]["sampleRate"], 48_000);

        s.execute("timeline.setScene", json!({"frames": 24, "fps": 4.0})).unwrap();
        let clip_start = s.active().unwrap().doc.audio.as_ref().unwrap().primary_clip().unwrap().timeline_start_sec;
        assert!((clip_start - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rejects_hostile_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        assert!(s.execute("animation.audio.import", json!({})).is_err());
        assert!(s.execute("animation.audio.import", json!({"path": ""})).is_err());
        assert!(s.execute("animation.audio.setProps", json!({})).is_err());
        assert!(s.execute("animation.audio.setProps", json!({"offset": 9_999_999})).is_err());
        assert!(s.execute("animation.audio.setProps", json!({"volume": -1.0})).is_err());
        assert!(s.execute("animation.audio.setProps", json!({"startSec": 1e9})).is_err());
    }
}
