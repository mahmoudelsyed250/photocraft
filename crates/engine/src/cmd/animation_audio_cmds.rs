//! 2D animation audio commands: import WAV audio into the document, inspect properties,
//! adjust offset/volume/mute, or remove the audio track (`animation.audio.*`).

use photocraft_doc::{AudioTrack, Timeline};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_WAV_BYTES: u64 = 128 * 1024 * 1024;
const MAX_AUDIO_OFFSET: i32 = 100_000;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

fn has_audio(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or("no document")?;
    if st.doc.audio.is_some() { Ok(()) } else { Err("document has no audio track".into()) }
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

fn opt_volume(cmd: &str, p: &Value) -> Result<Option<f32>> {
    let Some(v) = p.get("volume").filter(|v| !v.is_null()) else { return Ok(None) };
    let vol = v
        .as_f64()
        .filter(|f| f.is_finite() && (0.0..=2.0).contains(f))
        .map(|f| f as f32)
        .ok_or_else(|| bad(cmd, format!("`volume` must be a number in 0.0..=2.0, got {v}")))?;
    Ok(Some(vol))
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

    let resolved = crate::doc_path::resolve(&path_str).map_err(|why| crate::doc_path::refusal("the audio file", &path_str, why))?;
    let bytes = crate::allocation::read_file_within(&resolved, MAX_WAV_BYTES)
        .map_err(|e| EngineError::Other(format!("could not read `{}`: {e}", resolved.display())))?;
    let decoded = photocraft_io::wav::decode_wav(&bytes).map_err(|e| EngineError::Other(format!("could not decode WAV `{path_str}`: {e}")))?;

    let display_name = std::path::Path::new(&path_str)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("audio.wav")
        .to_string();
    let track = AudioTrack::from_f32_samples(display_name, &decoded.samples, decoded.sample_rate, decoded.channels)
        .map_err(EngineError::Other)?;

    s.edit("Import Audio", |doc, _| {
        let dur_sec = track.duration_seconds();
        if let Some(t) = &mut doc.timeline {
            if let Some(off) = offset {
                t.audio_offset = off;
            }
        } else {
            let fps = 12.0f32;
            let needed = ((dur_sec * f64::from(fps)).ceil() as usize).clamp(12, photocraft_doc::video::MAX_FRAMES);
            let mut tl = Timeline::new(needed, fps);
            if let Some(off) = offset {
                tl.audio_offset = off;
            }
            doc.timeline = Some(tl);
        }
        doc.audio = Some(track);
        Ok(())
    })?;
    info(s)
}

fn remove_audio(s: &mut Session) -> Result<Value> {
    const CMD: &str = "animation.audio.remove";
    let has_it = s.active().is_some_and(|st| st.doc.audio.is_some());
    if !has_it {
        return Err(bad(CMD, "document has no audio track"));
    }
    s.edit("Remove Audio", |doc, _| {
        doc.audio = None;
        Ok(())
    })?;
    info(s)
}

fn set_props(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.setProps";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(CMD, "expected a JSON object"));
    }
    let offset = opt_offset(CMD, p)?;
    let volume = opt_volume(CMD, p)?;
    let muted = opt_bool(CMD, p, "muted")?;
    if offset.is_none() && volume.is_none() && muted.is_none() {
        return Err(bad(CMD, "need at least one of `offset`, `volume`, or `muted`"));
    }
    if (volume.is_some() || muted.is_some()) && s.active().is_none_or(|st| st.doc.audio.is_none()) {
        return Err(bad(CMD, "document has no audio track"));
    }
    s.edit("Audio Properties", |doc, _| {
        if let Some(off) = offset {
            let Some(tl) = doc.timeline.as_mut() else {
                return Err(bad(CMD, "no timeline"));
            };
            tl.audio_offset = off;
        }
        if volume.is_some() || muted.is_some() {
            let Some(audio) = doc.audio.as_mut() else {
                return Err(bad(CMD, "document has no audio track"));
            };
            if let Some(vol) = volume {
                audio.volume = vol;
            }
            if let Some(m) = muted {
                audio.muted = m;
            }
        }
        Ok(())
    })?;
    info(s)
}

fn info(s: &Session) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let offset = st.doc.timeline.as_ref().map_or(0, |t| t.audio_offset);
    Ok(match &st.doc.audio {
        Some(a) => json!({
            "audio": {
                "name": a.name,
                "sampleRate": a.sample_rate,
                "channels": a.channels,
                "durationSeconds": a.duration_seconds(),
                "volume": a.volume,
                "muted": a.muted,
                "offset": offset,
            }
        }),
        None => json!({ "audio": null }),
    })
}

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: true, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!("animation.audio.import", "Import Audio…", r#"{path, offset?:0} → {audio}"#, has_doc, |s, p| import_audio(s, p)),
        spec!("animation.audio.remove", "Remove Audio", r#"{} → {audio:null}"#, has_audio, |s, _| remove_audio(s)),
        spec!("animation.audio.setProps", "Set Audio Properties", r#"{offset?:i32, volume?:0..2, muted?:bool} → {audio}"#, has_timeline, |s, p| {
            set_props(s, p)
        }),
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
        assert!(!s.active().unwrap().doc.audio.as_ref().unwrap().muted);

        s.execute("animation.audio.remove", json!({})).unwrap();
        assert!(s.active().unwrap().doc.audio.is_none());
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
    }
}
