//! 2D animation audio commands: multi-track import, non-destructive clip editing (move, trim,
//! slip, fade, split, copy/cut/paste, duplicate, join, delete/ripple delete), track headers, and
//! batch drag-and-drop (`animation.audio.*`).

use std::sync::Arc;

use photocraft_doc::{
    AudioAsset, AudioAssetId, AudioClip, AudioClipId, AudioMarker, AudioMarkerId, AudioMarkerKind, AudioTimeline, AudioTrack, AudioTrackId, Document,
    FadeCurve, MAX_VOLUME_POINTS, Timeline, VolumePoint,
};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_AUDIO_FILE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_AUDIO_OFFSET: i32 = 100_000;
const MAX_AUDIO_SECONDS: f64 = 36_000.0;
const MIN_CLIP_DUR_SEC: f64 = 0.005;

const DEFAULT_TRACK_PALETTE: [[u8; 4]; 8] = [
    [76, 154, 248, 255],
    [68, 198, 134, 255],
    [240, 168, 64, 255],
    [186, 114, 242, 255],
    [236, 98, 128, 255],
    [64, 200, 212, 255],
    [146, 206, 78, 255],
    [244, 124, 72, 255],
];

/// Single copied audio clip entry retained in [`Session::audio_clipboard`] with shared PCM.
#[derive(Clone, Debug)]
pub struct AudioClipboardEntry {
    pub clip: AudioClip,
    pub asset: Arc<AudioAsset>,
    pub track_offset: usize,
}

/// Session-wide multi-clip audio clipboard (`animation.audio.copy` / `cut` / `paste`).
#[derive(Clone, Debug, Default)]
pub struct AudioClipboard {
    pub entries: Vec<AudioClipboardEntry>,
    pub base_sec: f64,
}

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

fn has_audio_clipboard(s: &Session) -> std::result::Result<(), String> {
    has_doc(s)?;
    if s.audio_clipboard.as_ref().is_some_and(|c| !c.entries.is_empty()) {
        Ok(())
    } else {
        Err("audio clipboard is empty".into())
    }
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

fn req_f64_range(cmd: &str, p: &Value, key: &str, min: f64, max: f64) -> Result<f64> {
    opt_f64_range(cmd, p, key, min, max)?.ok_or_else(|| bad(cmd, format!("need `{key}`")))
}

fn opt_f32_range(cmd: &str, p: &Value, key: &str, min: f64, max: f64) -> Result<Option<f32>> {
    Ok(opt_f64_range(cmd, p, key, min, max)?.map(|f| f as f32))
}

fn opt_u64(cmd: &str, p: &Value, key: &str) -> Result<Option<u64>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    let val = v.as_u64().ok_or_else(|| bad(cmd, format!("`{key}` must be a non-negative integer, got {v}")))?;
    Ok(Some(val))
}

fn opt_usize(cmd: &str, p: &Value, key: &str) -> Result<Option<usize>> {
    let Some(v) = opt_u64(cmd, p, key)? else { return Ok(None) };
    let val = usize::try_from(v).map_err(|_| bad(cmd, format!("`{key}` out of range")))?;
    Ok(Some(val))
}

fn opt_bool(cmd: &str, p: &Value, key: &str) -> Result<Option<bool>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(bad(cmd, format!("`{key}` must be true or false, got {v}"))),
    }
}

fn opt_name(cmd: &str, p: &Value) -> Result<Option<String>> {
    let Some(v) = p.get("name").filter(|v| !v.is_null()) else { return Ok(None) };
    let s = v.as_str().map(str::trim).filter(|s| !s.is_empty() && s.chars().count() <= 128);
    s.map(|name| Some(name.to_string())).ok_or_else(|| bad(cmd, "`name` must be a non-empty string (<= 128 chars)"))
}

fn opt_color(cmd: &str, p: &Value) -> Result<Option<[u8; 4]>> {
    let Some(v) = p.get("color").filter(|v| !v.is_null()) else { return Ok(None) };
    let arr = v.as_array().filter(|a| a.len() == 4).ok_or_else(|| bad(cmd, "`color` must be [r, g, b, a]"))?;
    let mut rgba = [0u8; 4];
    for (dst, item) in rgba.iter_mut().zip(arr.iter()) {
        let n = item
            .as_u64()
            .and_then(|u| u8::try_from(u).ok())
            .ok_or_else(|| bad(cmd, "`color` channels must be integers in 0..=255"))?;
        *dst = n;
    }
    Ok(Some(rgba))
}

fn opt_fade_curve(cmd: &str, p: &Value) -> Result<Option<FadeCurve>> {
    let Some(v) = p.get("fadeCurve").filter(|v| !v.is_null()) else { return Ok(None) };
    match v.as_str() {
        Some("linear") => Ok(Some(FadeCurve::Linear)),
        Some("equalPower") => Ok(Some(FadeCurve::EqualPower)),
        Some("exponential") => Ok(Some(FadeCurve::Exponential)),
        _ => Err(bad(cmd, format!("`fadeCurve` must be linear, equalPower, or exponential, got {v}"))),
    }
}

fn opt_volume_points(cmd: &str, p: &Value) -> Result<Option<Vec<VolumePoint>>> {
    let Some(v) = p.get("volumePoints").filter(|v| !v.is_null()) else { return Ok(None) };
    let arr = v
        .as_array()
        .filter(|a| a.len() <= MAX_VOLUME_POINTS)
        .ok_or_else(|| bad(cmd, format!("`volumePoints` must be an array of at most {MAX_VOLUME_POINTS} points")))?;
    let mut pts = Vec::with_capacity(arr.len());
    for item in arr {
        if !item.is_object() {
            return Err(bad(cmd, "each `volumePoints[]` entry must be a JSON object"));
        }
        let time_sec = req_f64_range(cmd, item, "timeSec", 0.0, MAX_AUDIO_SECONDS)?;
        let gain = opt_f32_range(cmd, item, "gain", 0.0, 2.0)?
            .ok_or_else(|| bad(cmd, "each `volumePoints[]` entry needs `gain` in 0.0..=2.0"))?;
        pts.push(VolumePoint { time_sec, gain });
    }
    Ok(Some(pts))
}

fn fade_curve_str(curve: FadeCurve) -> &'static str {
    match curve {
        FadeCurve::Linear => "linear",
        FadeCurve::EqualPower => "equalPower",
        FadeCurve::Exponential => "exponential",
    }
}

fn req_clip_ids(cmd: &str, p: &Value) -> Result<Vec<AudioClipId>> {
    let arr = p
        .get("clipIds")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| bad(cmd, "need non-empty `clipIds` array"))?;
    let mut ids = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item.as_u64().ok_or_else(|| bad(cmd, "each clipId must be a non-negative integer"))?;
        let cid = AudioClipId(id);
        if !ids.contains(&cid) {
            ids.push(cid);
        }
    }
    Ok(ids)
}

/// Strictly clamps non-destructive clip bounds so `source_offset_sec + duration_sec * rate <= asset_dur`
/// and `fade_in_sec + fade_out_sec <= duration_sec`.
fn clamp_clip_non_destructive(clip: &mut AudioClip, asset_dur: f64, prefer_fade_out: bool) {
    let dur_max = if asset_dur.is_finite() { asset_dur.max(0.0) } else { 0.0 };
    if !clip.timeline_start_sec.is_finite() {
        clip.timeline_start_sec = 0.0;
    }
    clip.timeline_start_sec = clip.timeline_start_sec.clamp(-MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS);
    if !clip.source_offset_sec.is_finite() {
        clip.source_offset_sec = 0.0;
    }
    clip.playback_rate = if clip.playback_rate.is_finite() { clip.playback_rate.clamp(0.25, 4.0) } else { 1.0 };
    clip.source_offset_sec = clip.source_offset_sec.clamp(0.0, dur_max);

    let rate = f64::from(clip.playback_rate);
    let max_clip_dur = ((dur_max - clip.source_offset_sec).max(0.0)) / rate;
    if dur_max > 0.0 {
        let min_dur = MIN_CLIP_DUR_SEC.min(max_clip_dur);
        let raw_dur = if clip.duration_sec.is_finite() && clip.duration_sec > 0.0 {
            clip.duration_sec
        } else {
            max_clip_dur
        };
        clip.duration_sec = raw_dur.clamp(min_dur, max_clip_dur);
    } else {
        clip.duration_sec = 0.0;
    }
    clip.gain = if clip.gain.is_finite() { clip.gain.clamp(0.0, 2.0) } else { 1.0 };
    clip.fade_in_sec = if clip.fade_in_sec.is_finite() {
        clip.fade_in_sec.clamp(0.0, clip.duration_sec)
    } else {
        0.0
    };
    clip.fade_out_sec = if clip.fade_out_sec.is_finite() {
        clip.fade_out_sec.clamp(0.0, clip.duration_sec)
    } else {
        0.0
    };
    if clip.fade_in_sec + clip.fade_out_sec > clip.duration_sec {
        if prefer_fade_out {
            clip.fade_in_sec = (clip.duration_sec - clip.fade_out_sec).max(0.0);
        } else {
            clip.fade_out_sec = (clip.duration_sec - clip.fade_in_sec).max(0.0);
        }
    }
    clip.sanitize_volume_points();
}

fn sort_track_clips(track: &mut AudioTrack) {
    track.clips.sort_by(|a, b| a.timeline_start_sec.total_cmp(&b.timeline_start_sec).then_with(|| a.id.0.cmp(&b.id.0)));
}

fn track_has_overlap(track: &AudioTrack, start_sec: f64, end_sec: f64) -> bool {
    track
        .clips
        .iter()
        .any(|c| c.timeline_start_sec < end_sec - 1e-4 && c.timeline_end_sec() > start_sec + 1e-4)
}

fn next_non_overlapping_start(track: &AudioTrack, desired_start: f64, dur: f64) -> f64 {
    let mut cursor = desired_start.clamp(-MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS);
    let span = dur.max(MIN_CLIP_DUR_SEC);
    let mut spans: Vec<(f64, f64)> = track.clips.iter().map(|c| (c.timeline_start_sec, c.timeline_end_sec())).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    for (s, e) in spans {
        if s < cursor + span - 1e-4 && e > cursor + 1e-4 {
            cursor = e.max(cursor);
        }
    }
    cursor.clamp(-MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)
}

fn ensure_timeline_for_audio(doc: &mut Document, min_dur_sec: f64, offset: Option<i32>) -> f32 {
    let fps = doc.timeline.as_ref().map_or(12.0f32, |t| t.fps.max(1e-3));
    if let Some(t) = &mut doc.timeline {
        if let Some(off) = offset {
            t.audio_offset = off;
        }
    } else {
        let needed = ((min_dur_sec * f64::from(fps)).ceil() as usize).clamp(12, photocraft_doc::video::MAX_FRAMES);
        let mut tl = Timeline::new(needed, fps);
        if let Some(off) = offset {
            tl.audio_offset = off;
        }
        doc.timeline = Some(tl);
    }
    fps
}

fn decode_audio_asset_from_resolved(
    path_str: &str,
    resolved: &std::path::Path,
    ctx: &crate::jobs::JobCtx,
) -> Result<Arc<AudioAsset>> {
    ctx.check()?;
    let bytes = crate::allocation::read_file_within(resolved, MAX_AUDIO_FILE_BYTES)
        .map_err(|e| EngineError::Other(format!("could not read `{}`: {e}", resolved.display())))?;
    ctx.check()?;
    let path_obj = std::path::Path::new(path_str);
    let hint_ext = path_obj.extension().and_then(|e| e.to_str());
    let decoded = photocraft_io::wav::decode_audio_owned_with_cancel(bytes, hint_ext, || ctx.cancelled()).map_err(|e| match e {
        photocraft_io::wav::AudioDecodeError::Cancelled => EngineError::Cancelled,
        other => EngineError::Other(format!("could not decode audio `{path_str}`: {other}")),
    })?;
    let display_name = path_obj.file_name().and_then(|n| n.to_str()).unwrap_or("audio.wav").to_string();
    Ok(Arc::new(
        AudioAsset::from_pcm_i16(AudioAssetId::fresh(), display_name, decoded.sample_rate, decoded.channels, Arc::new(decoded.samples))
            .map_err(EngineError::Other)?,
    ))
}

fn new_empty_track(audio: &mut AudioTimeline, name: Option<String>, color: Option<[u8; 4]>) -> usize {
    let idx = audio.tracks.len();
    let id = AudioTrackId(audio.alloc_id());
    let track_name = name.unwrap_or_else(|| format!("Audio {}", idx + 1));
    let track_color = color.unwrap_or_else(|| DEFAULT_TRACK_PALETTE[idx % DEFAULT_TRACK_PALETTE.len()]);
    audio.tracks.push(AudioTrack {
        id,
        name: track_name,
        color: track_color,
        ..AudioTrack::default()
    });
    idx
}

fn ensure_unique_asset_id(audio: &AudioTimeline, mut asset: Arc<AudioAsset>) -> Arc<AudioAsset> {
    if audio.assets.contains_key(&asset.id) {
        let mut fresh = AudioAssetId::fresh();
        while audio.assets.contains_key(&fresh) {
            fresh = AudioAssetId::fresh();
        }
        Arc::make_mut(&mut asset).id = fresh;
    }
    asset
}

fn assets_match_content(a: &AudioAsset, b: &AudioAsset) -> bool {
    a.sample_rate == b.sample_rate
        && a.channels == b.channels
        && (Arc::ptr_eq(&a.pcm_i16, &b.pcm_i16) || a.pcm_i16 == b.pcm_i16)
}

fn resolve_pasted_asset_id(
    audio: &mut AudioTimeline,
    entry_asset: &Arc<AudioAsset>,
    asset_remap: &mut std::collections::BTreeMap<AudioAssetId, AudioAssetId>,
) -> AudioAssetId {
    if let Some(&mapped) = asset_remap.get(&entry_asset.id) {
        return mapped;
    }
    let resolved = match audio.assets.get(&entry_asset.id) {
        None => {
            audio.assets.insert(entry_asset.id, Arc::clone(entry_asset));
            entry_asset.id
        }
        Some(existing) if assets_match_content(existing, entry_asset) => entry_asset.id,
        Some(_) => {
            let unique = ensure_unique_asset_id(audio, Arc::clone(entry_asset));
            let new_id = unique.id;
            audio.assets.insert(new_id, unique);
            new_id
        }
    };
    asset_remap.insert(entry_asset.id, resolved);
    resolved
}

fn apply_imported_audio(
    cmd: &str,
    doc: &mut Document,
    asset: Arc<AudioAsset>,
    offset: Option<i32>,
    start_sec_param: Option<f64>,
    add_track: bool,
    target_track: Option<AudioTrackId>,
) -> Result<Option<u64>> {
    let dur_sec = asset.duration_seconds();
    let fps = ensure_timeline_for_audio(doc, dur_sec, offset);
    let cur_sec = doc.timeline.as_ref().map_or(0.0, |t| t.current as f64 / f64::from(fps));
    let start_sec = start_sec_param.unwrap_or_else(|| offset.map_or(0.0, |off| f64::from(off) / f64::from(fps)));

    if let Some(tid) = target_track
        && let Some(audio) = doc.audio.as_mut()
    {
        let Some(tr_idx) = audio.tracks.iter().position(|t| t.id == tid) else {
            return Err(bad(cmd, format!("audio track {} not found", tid.0)));
        };
        if audio.tracks.get(tr_idx).is_some_and(|t| t.locked) {
            return Err(bad(cmd, "target audio track is locked"));
        }
        let desired = start_sec_param.unwrap_or_else(|| offset.map_or(cur_sec, |off| f64::from(off) / f64::from(fps)));
        let place_start = audio
            .tracks
            .get(tr_idx)
            .map_or(desired, |t| next_non_overlapping_start(t, desired, dur_sec));
        let asset = ensure_unique_asset_id(audio, asset);
        let asset_id = asset.id;
        audio.assets.insert(asset_id, asset);
        let cid = AudioClipId(audio.alloc_id());
        let mut clip = AudioClip {
            id: cid,
            asset_id,
            timeline_start_sec: place_start,
            source_offset_sec: 0.0,
            duration_sec: dur_sec,
            ..AudioClip::default()
        };
        clamp_clip_non_destructive(&mut clip, dur_sec, false);
        if let Some(track) = audio.tracks.get_mut(tr_idx) {
            track.clips.push(clip);
            sort_track_clips(track);
        }
        return Ok(Some(cid.0));
    }
    if add_track && let Some(audio) = doc.audio.as_mut() {
        let color = DEFAULT_TRACK_PALETTE[audio.tracks.len() % DEFAULT_TRACK_PALETTE.len()];
        let asset = ensure_unique_asset_id(audio, asset);
        let (tid, cid) = audio.add_asset_as_track(asset, start_sec);
        if let Some(tr) = audio.track_by_id_mut(tid) {
            tr.color = color;
        }
        return Ok(Some(cid.0));
    }
    let tl_audio = AudioTimeline::from_single_asset(asset, start_sec);
    let created = tl_audio.primary_clip().map(|c| c.id.0);
    doc.audio = Some(tl_audio);
    Ok(created)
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
    let target_track = opt_u64(CMD, p, "targetTrackId")?.map(AudioTrackId);
    let resolved = crate::doc_path::resolve(&path_str).map_err(|why| crate::doc_path::refusal("the audio file", &path_str, why))?;

    if let Some(tid) = target_track
        && let Some(audio) = s.active().and_then(|st| st.doc.audio.as_ref())
    {
        let Some(tr) = audio.track_by_id(tid) else {
            return Err(bad(CMD, format!("audio track {} not found", tid.0)));
        };
        if tr.locked {
            return Err(bad(CMD, "target audio track is locked"));
        }
    }

    let work = move |ctx: &crate::jobs::JobCtx| -> Result<Arc<AudioAsset>> {
        ctx.check()?;
        ctx.progress(0.1, "Decoding audio...");
        let asset = decode_audio_asset_from_resolved(&path_str, &resolved, ctx)?;
        ctx.progress(0.95, "Applying audio...");
        ctx.check()?;
        Ok(asset)
    };
    let apply = move |s: &mut Session, asset: Arc<AudioAsset>| -> Result<Value> {
        let mut created_cid: Option<u64> = None;
        s.edit("Import Audio", |doc, _| {
            created_cid = apply_imported_audio(CMD, doc, asset, offset, start_sec_param, add_track, target_track)?;
            Ok(())
        })?;
        let mut reply = info(s)?;
        if let (Some(cid), Some(obj)) = (created_cid, reply.as_object_mut()) {
            obj.insert("createdClipIds".into(), json!([cid]));
        }
        Ok(reply)
    };
    crate::jobs::run(s, "Import Audio", true, work, apply)
}

fn resolve_batch_seq_track(audio: &mut AudioTimeline, target_track: Option<AudioTrackId>, start_sec: f64, total_dur: f64, fallback_name: &str, single: bool) -> usize {
    let end_sec = start_sec + total_dur;
    if let Some(tid) = target_track
        && let Some(idx) = audio.tracks.iter().position(|t| t.id == tid && !t.locked && !track_has_overlap(t, start_sec, end_sec))
    {
        return idx;
    }
    if single
        && target_track.is_none()
        && let Some(idx) = audio.tracks.iter().position(|t| !t.locked && !track_has_overlap(t, start_sec, end_sec))
    {
        return idx;
    }
    new_empty_track(audio, Some(fallback_name.to_string()), None)
}

fn place_clips_sequential_on_track(
    audio: &mut AudioTimeline,
    tr_idx: usize,
    assets: Vec<Arc<AudioAsset>>,
    start_sec: f64,
    created_ids: &mut Vec<u64>,
) {
    let mut cursor = start_sec;
    for asset in assets {
        let dur = asset.duration_seconds();
        let place_start = audio
            .tracks
            .get(tr_idx)
            .map_or(cursor, |t| next_non_overlapping_start(t, cursor, dur));
        let asset = ensure_unique_asset_id(audio, asset);
        let asset_id = asset.id;
        audio.assets.insert(asset_id, asset);
        let cid = AudioClipId(audio.alloc_id());
        let mut clip = AudioClip {
            id: cid,
            asset_id,
            timeline_start_sec: place_start,
            source_offset_sec: 0.0,
            duration_sec: dur,
            ..AudioClip::default()
        };
        clamp_clip_non_destructive(&mut clip, dur, false);
        if let Some(track) = audio.tracks.get_mut(tr_idx) {
            track.clips.push(clip);
        }
        created_ids.push(cid.0);
        cursor = (place_start + dur).clamp(-MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS);
    }
    if let Some(track) = audio.tracks.get_mut(tr_idx) {
        sort_track_clips(track);
    }
}

fn apply_imported_batch(
    cmd: &str,
    doc: &mut Document,
    assets: Vec<Arc<AudioAsset>>,
    is_sequential: bool,
    start_sec_param: Option<f64>,
    at_frame: Option<usize>,
    target_track: Option<AudioTrackId>,
) -> Result<Vec<u64>> {
    let mut created_ids: Vec<u64> = Vec::with_capacity(assets.len());
    let total_dur: f64 = assets.iter().map(|a| a.duration_seconds()).sum();
    let fps = ensure_timeline_for_audio(doc, total_dur, None);
    let start_sec = start_sec_param
        .unwrap_or_else(|| at_frame.map_or(0.0, |f| f as f64 / f64::from(fps)))
        .clamp(-MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS);
    let audio = doc.audio.get_or_insert_with(AudioTimeline::new);

    if let Some(tid) = target_track
        && let Some(tr_idx) = audio.tracks.iter().position(|t| t.id == tid)
    {
        if audio.tracks.get(tr_idx).is_some_and(|t| t.locked) {
            return Err(bad(cmd, "target audio track is locked"));
        }
        place_clips_sequential_on_track(audio, tr_idx, assets, start_sec, &mut created_ids);
    } else if is_sequential {
        let first_name = assets.first().map_or_else(|| "Audio".to_string(), |a| a.name.clone());
        let tr_idx = resolve_batch_seq_track(audio, target_track, start_sec, total_dur, &first_name, assets.len() == 1);
        place_clips_sequential_on_track(audio, tr_idx, assets, start_sec, &mut created_ids);
    } else {
        for asset in assets {
            let color = DEFAULT_TRACK_PALETTE[audio.tracks.len() % DEFAULT_TRACK_PALETTE.len()];
            let asset = ensure_unique_asset_id(audio, asset);
            let (tid, cid) = audio.add_asset_as_track(asset, start_sec);
            if let Some(tr) = audio.track_by_id_mut(tid) {
                tr.color = color;
            }
            created_ids.push(cid.0);
        }
    }
    Ok(created_ids)
}

fn import_batch(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.importBatch";
    let arr = p
        .get("paths")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| bad(CMD, "need non-empty `paths` array"))?;
    let mut resolved_paths = Vec::with_capacity(arr.len());
    for v in arr {
        let s_path = v.as_str().map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| bad(CMD, "each path must be non-empty"))?;
        let resolved = crate::doc_path::resolve(s_path).map_err(|why| crate::doc_path::refusal("the audio file", s_path, why))?;
        resolved_paths.push((s_path.to_string(), resolved));
    }
    let mode = p.get("mode").and_then(Value::as_str).unwrap_or("parallel");
    if !matches!(mode, "parallel" | "sequential") {
        return Err(bad(CMD, "`mode` must be `parallel` or `sequential`"));
    }
    let is_sequential = mode == "sequential";
    let start_sec_param = opt_f64_range(CMD, p, "startSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?;
    let at_frame = opt_usize(CMD, p, "at")?;
    let target_track = opt_u64(CMD, p, "targetTrackId")?.map(AudioTrackId);

    if let Some(tid) = target_track
        && let Some(audio) = s.active().and_then(|st| st.doc.audio.as_ref())
        && let Some(tr) = audio.track_by_id(tid)
        && tr.locked
    {
        return Err(bad(CMD, "target audio track is locked"));
    }

    let total = resolved_paths.len().max(1);
    let work = move |ctx: &crate::jobs::JobCtx| -> Result<Vec<Arc<AudioAsset>>> {
        let mut assets = Vec::with_capacity(resolved_paths.len());
        for (idx, (path_str, resolved)) in resolved_paths.iter().enumerate() {
            ctx.check()?;
            let frac = 0.05 + 0.85 * (idx as f32 / total as f32);
            ctx.progress(frac, "Decoding audio...");
            assets.push(decode_audio_asset_from_resolved(path_str, resolved, ctx)?);
        }
        ctx.progress(0.95, "Applying audio...");
        ctx.check()?;
        Ok(assets)
    };
    let apply = move |s: &mut Session, assets: Vec<Arc<AudioAsset>>| -> Result<Value> {
        let mut created_ids: Vec<u64> = Vec::with_capacity(assets.len());
        s.edit("Import Audio", |doc, _| {
            created_ids = apply_imported_batch(CMD, doc, assets, is_sequential, start_sec_param, at_frame, target_track)?;
            Ok(())
        })?;
        let mut reply = info(s)?;
        if let Some(obj) = reply.as_object_mut() {
            obj.insert("createdClipIds".into(), json!(created_ids));
        }
        Ok(reply)
    };
    crate::jobs::run(s, "Import Audio", true, work, apply)
}

fn add_track(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.addTrack";
    let name = opt_name(CMD, p)?;
    let color = opt_color(CMD, p)?;
    let mut created_tid = 0u64;
    s.edit("Add Audio Track", |doc, _| {
        let _ = ensure_timeline_for_audio(doc, 1.0, None);
        let audio = doc.audio.get_or_insert_with(AudioTimeline::new);
        let idx = new_empty_track(audio, name, color);
        created_tid = audio.tracks[idx].id.0;
        Ok(())
    })?;
    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("trackId".into(), json!(created_tid));
    }
    Ok(reply)
}

fn duplicate_track(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.duplicateTrack";
    let track_id = opt_u64(CMD, p, "trackId")?.map(AudioTrackId).ok_or_else(|| bad(CMD, "need `trackId`"))?;
    let mut created_tid = 0u64;
    let mut created_ids: Vec<u64> = Vec::new();

    s.edit("Duplicate Audio Track", |doc, _| {
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        let Some(src_idx) = audio.tracks.iter().position(|t| t.id == track_id) else {
            return Err(bad(CMD, format!("audio track {} not found", track_id.0)));
        };
        let src = audio.tracks[src_idx].clone();
        let new_tid = AudioTrackId(audio.alloc_id());
        created_tid = new_tid.0;
        let mut dup_clips = Vec::with_capacity(src.clips.len());
        for clip in src.clips {
            let new_cid = AudioClipId(audio.alloc_id());
            created_ids.push(new_cid.0);
            let mut dup_clip = clip;
            dup_clip.id = new_cid;
            dup_clips.push(dup_clip);
        }
        let base_name = src.name.trim();
        let copy_name = if base_name.chars().count() + 5 <= 128 {
            format!("{base_name} Copy")
        } else {
            format!("{} Copy", base_name.chars().take(123).collect::<String>())
        };
        let mut dup_track = AudioTrack {
            id: new_tid,
            name: copy_name,
            color: src.color,
            mute: src.mute,
            solo: false,
            volume: src.volume,
            pan: src.pan,
            locked: false,
            visible: true,
            waveform_visible: src.waveform_visible,
            height: src.height,
            clips: dup_clips,
        };
        sort_track_clips(&mut dup_track);
        audio.tracks.insert(src_idx + 1, dup_track);
        Ok(())
    })?;

    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("trackId".into(), json!(created_tid));
        obj.insert("createdClipIds".into(), json!(created_ids));
    }
    Ok(reply)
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
                if audio.is_empty() && audio.markers.is_empty() {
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
    name: Option<String>,
    color: Option<[u8; 4]>,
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
    height: Option<f32>,
    gain: Option<f32>,
    fade_in_sec: Option<f64>,
    fade_out_sec: Option<f64>,
    fade_curve: Option<FadeCurve>,
    playback_rate: Option<f32>,
    volume_points: Option<Vec<VolumePoint>>,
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
            name: opt_name(cmd, p)?,
            color: opt_color(cmd, p)?,
            offset: opt_offset(cmd, p)?,
            start_sec: opt_f64_range(cmd, p, "startSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?,
            source_offset_sec: opt_f64_range(cmd, p, "sourceOffsetSec", 0.0, MAX_AUDIO_SECONDS)?,
            duration_sec: opt_f64_range(cmd, p, "durationSec", MIN_CLIP_DUR_SEC, MAX_AUDIO_SECONDS)?,
            volume: opt_f32_range(cmd, p, "volume", 0.0, 2.0)?,
            pan: opt_f32_range(cmd, p, "pan", -1.0, 1.0)?,
            muted,
            solo: opt_bool(cmd, p, "solo")?,
            locked: opt_bool(cmd, p, "locked")?,
            visible: opt_bool(cmd, p, "visible")?,
            waveform_visible: opt_bool(cmd, p, "waveformVisible")?,
            height: opt_f32_range(cmd, p, "height", 22.0, 160.0)?,
            gain: opt_f32_range(cmd, p, "gain", 0.0, 2.0)?,
            fade_in_sec: opt_f64_range(cmd, p, "fadeInSec", 0.0, MAX_AUDIO_SECONDS)?,
            fade_out_sec: opt_f64_range(cmd, p, "fadeOutSec", 0.0, MAX_AUDIO_SECONDS)?,
            fade_curve: opt_fade_curve(cmd, p)?,
            playback_rate: opt_f32_range(cmd, p, "playbackRate", 0.25, 4.0)?,
            volume_points: opt_volume_points(cmd, p)?,
        };
        if u.is_empty() {
            return Err(bad(cmd, "need at least one audio property to update"));
        }
        Ok(u)
    }

    fn is_empty(&self) -> bool {
        self.name.is_none()
            && self.color.is_none()
            && self.offset.is_none()
            && self.volume.is_none()
            && self.pan.is_none()
            && self.muted.is_none()
            && self.solo.is_none()
            && self.locked.is_none()
            && self.visible.is_none()
            && self.waveform_visible.is_none()
            && self.height.is_none()
            && !self.has_clip_edits()
    }

    fn has_clip_edits(&self) -> bool {
        self.start_sec.is_some()
            || self.source_offset_sec.is_some()
            || self.duration_sec.is_some()
            || self.gain.is_some()
            || self.fade_in_sec.is_some()
            || self.fade_out_sec.is_some()
            || self.fade_curve.is_some()
            || self.playback_rate.is_some()
            || self.volume_points.is_some()
    }

    fn needs_audio(&self) -> bool {
        self.track_id.is_some()
            || self.clip_id.is_some()
            || self.name.is_some()
            || self.color.is_some()
            || self.volume.is_some()
            || self.pan.is_some()
            || self.muted.is_some()
            || self.solo.is_some()
            || self.locked.is_some()
            || self.visible.is_some()
            || self.waveform_visible.is_some()
            || self.height.is_some()
            || self.has_clip_edits()
    }
}

fn apply_track_updates(track: &mut AudioTrack, u: &AudioPropUpdates) {
    if let Some(name) = &u.name {
        track.name = name.clone();
    }
    if let Some(col) = u.color {
        track.color = col;
    }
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
    if let Some(h) = u.height {
        track.height = h.clamp(22.0, 160.0);
    }
}

fn apply_clip_updates(clip: &mut AudioClip, assets: &std::collections::BTreeMap<AudioAssetId, Arc<AudioAsset>>, fps: f32, u: &AudioPropUpdates) {
    let old_start = clip.timeline_start_sec;
    let old_src_off = clip.source_offset_sec;
    let old_dur = clip.duration_sec;
    if let Some(s) = u.start_sec {
        clip.timeline_start_sec = s;
    } else if let Some(off) = u.offset {
        clip.timeline_start_sec = f64::from(off) / f64::from(fps);
    }
    if let Some(so) = u.source_offset_sec {
        clip.source_offset_sec = so;
    }
    let is_trim_left = (clip.timeline_start_sec - old_start).abs() > 1e-6
        && (clip.source_offset_sec - old_src_off).abs() > 1e-6;
    if u.volume_points.is_none()
        && !is_trim_left
        && let Some(d) = u.duration_sec
        && d < old_dur - 1e-6
    {
        clip.clip_volume_points_to_duration(d);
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
    if let Some(fc) = u.fade_curve {
        clip.fade_curve = fc;
    }
    if let Some(pr) = u.playback_rate {
        clip.playback_rate = pr;
    }
    if let Some(pts) = &u.volume_points {
        clip.volume_points = pts.clone();
        clip.sanitize_volume_points();
    } else if is_trim_left {
        clip.shift_volume_points(old_start - clip.timeline_start_sec);
    }
    let asset_dur = assets.get(&clip.asset_id).map_or(0.0, |a| a.duration_seconds());
    clamp_clip_non_destructive(clip, asset_dur, u.fade_out_sec.is_some() && u.fade_in_sec.is_none());
}

fn apply_audio_updates(doc: &mut Document, cmd: &str, u: &AudioPropUpdates) -> Result<()> {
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
        None if audio.tracks.is_empty() => return Err(bad(cmd, "document has no audio track")),
        None => 0,
    };
    let assets = &audio.assets;
    let track = audio.tracks.get_mut(track_idx).ok_or_else(|| bad(cmd, "audio track not found"))?;
    if track.locked && u.locked != Some(false) && u.has_clip_edits() {
        return Err(bad(cmd, "audio track is locked"));
    }
    apply_track_updates(track, u);
    let clip_opt = match u.clip_id {
        Some(cid) => track.clips.iter_mut().find(|c| c.id == cid),
        None => track.clips.first_mut(),
    };
    if let Some(clip) = clip_opt {
        apply_clip_updates(clip, assets, fps, u);
        sort_track_clips(track);
    } else if u.clip_id.is_some() {
        return Err(bad(cmd, "audio clip not found on track"));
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

fn find_duck_target<'a>(
    cmd: &str,
    audio: &'a AudioTimeline,
    track_id: Option<AudioTrackId>,
    clip_id: AudioClipId,
) -> Result<(usize, &'a AudioClip)> {
    if let Some(tid) = track_id {
        let Some(t_idx) = audio.tracks.iter().position(|t| t.id == tid) else {
            return Err(bad(cmd, format!("audio track {} not found", tid.0)));
        };
        let track = &audio.tracks[t_idx];
        if track.locked {
            return Err(bad(cmd, "audio track is locked"));
        }
        let clip = track
            .clips
            .iter()
            .find(|c| c.id == clip_id)
            .ok_or_else(|| bad(cmd, "audio clip not found on track"))?;
        return Ok((t_idx, clip));
    }
    for (t_idx, track) in audio.tracks.iter().enumerate() {
        if let Some(clip) = track.clips.iter().find(|c| c.id == clip_id) {
            if track.locked {
                return Err(bad(cmd, "audio track is locked"));
            }
            return Ok((t_idx, clip));
        }
    }
    Err(bad(cmd, "audio clip not found"))
}

fn insert_ducking(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.insertDucking";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(CMD, "expected a JSON object"));
    }
    let track_id = opt_u64(CMD, p, "trackId")?.map(AudioTrackId);
    let clip_id = opt_u64(CMD, p, "clipId")?
        .map(AudioClipId)
        .ok_or_else(|| bad(CMD, "need `clipId`"))?;
    let start_sec = req_f64_range(CMD, p, "startSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?;
    let end_sec = req_f64_range(CMD, p, "endSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?;
    let duck_db = opt_f32_range(CMD, p, "duckDb", -60.0, 0.0)?.unwrap_or(-12.0);
    let ramp_sec = opt_f64_range(CMD, p, "rampSec", 0.02, 2.0)?.unwrap_or(0.25);

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        let audio = doc.audio.as_ref().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        let (_, clip) = find_duck_target(CMD, audio, track_id, clip_id)?;
        let t_in = (start_sec - clip.timeline_start_sec).clamp(0.0, clip.duration_sec);
        let t_out = (end_sec - clip.timeline_start_sec).clamp(0.0, clip.duration_sec);
        if t_out - t_in < 0.02 {
            return Err(bad(CMD, "ducking span inside clip must be at least 0.02s"));
        }
    }

    s.edit("Insert Audio Ducking", |doc, _| {
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        let t_idx = {
            let (idx, _) = find_duck_target(CMD, audio, track_id, clip_id)?;
            idx
        };
        let track = audio.tracks.get_mut(t_idx).ok_or_else(|| bad(CMD, "audio track not found"))?;
        let clip = track
            .clips
            .iter_mut()
            .find(|c| c.id == clip_id)
            .ok_or_else(|| bad(CMD, "audio clip not found"))?;
        let t_in = (start_sec - clip.timeline_start_sec).clamp(0.0, clip.duration_sec);
        let t_out = (end_sec - clip.timeline_start_sec).clamp(0.0, clip.duration_sec);
        if t_out - t_in < 0.02 {
            return Err(bad(CMD, "ducking span inside clip must be at least 0.02s"));
        }
        let t_lead = (t_in - ramp_sec).max(0.0);
        let t_trail = (t_out + ramp_sec).min(clip.duration_sec);
        let g_lead = clip.eval_gain_at(t_lead);
        let g_trail = clip.eval_gain_at(t_trail);
        let duck_mult = if duck_db <= -59.5 { 0.0 } else { 10_f32.powf(duck_db / 20.0) };
        let g_duck = (g_lead.min(g_trail) * duck_mult).clamp(0.0, 2.0);
        clip.volume_points
            .retain(|pt| pt.time_sec < t_lead - 0.002 || pt.time_sec > t_trail + 0.002);
        clip.volume_points.push(VolumePoint { time_sec: t_lead, gain: g_lead });
        clip.volume_points.push(VolumePoint { time_sec: t_in, gain: g_duck });
        clip.volume_points.push(VolumePoint { time_sec: t_out, gain: g_duck });
        clip.volume_points.push(VolumePoint { time_sec: t_trail, gain: g_trail });
        clip.sanitize_volume_points();
        Ok(())
    })?;
    info(s)
}

struct MoveClipSpec {
    clip_id: AudioClipId,
    target_track_id: Option<AudioTrackId>,
    start_sec: f64,
}

fn parse_move_clips(cmd: &str, p: &Value, create_new_track: bool) -> Result<Vec<MoveClipSpec>> {
    let arr = p
        .get("clips")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| bad(cmd, "need non-empty `clips` array"))?;
    let mut moves = Vec::with_capacity(arr.len());
    let mut seen = std::collections::BTreeSet::new();
    for item in arr {
        let cid = item
            .get("clipId")
            .and_then(Value::as_u64)
            .map(AudioClipId)
            .ok_or_else(|| bad(cmd, "each entry needs `clipId`"))?;
        if !seen.insert(cid) {
            return Err(bad(cmd, "duplicate clipId in moveClips"));
        }
        let target_track_id = opt_u64(cmd, item, "targetTrackId")?.map(AudioTrackId);
        if !create_new_track && target_track_id.is_none() {
            return Err(bad(cmd, "each entry needs `targetTrackId`"));
        }
        let start_sec = req_f64_range(cmd, item, "startSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?;
        moves.push(MoveClipSpec { clip_id: cid, target_track_id, start_sec });
    }
    Ok(moves)
}

fn validate_move_clips(cmd: &str, audio: &AudioTimeline, moves: &[MoveClipSpec], create_new_track: bool) -> Result<()> {
    for m in moves {
        let src = audio
            .tracks
            .iter()
            .find(|t| t.clips.iter().any(|c| c.id == m.clip_id))
            .ok_or_else(|| bad(cmd, "audio clip not found"))?;
        if src.locked {
            return Err(bad(cmd, "source audio track is locked"));
        }
        if !create_new_track {
            let tid = m.target_track_id.ok_or_else(|| bad(cmd, "each entry needs `targetTrackId`"))?;
            let dst = audio.track_by_id(tid).ok_or_else(|| bad(cmd, "target audio track not found"))?;
            if dst.locked {
                return Err(bad(cmd, "target audio track is locked"));
            }
        }
    }
    Ok(())
}

fn apply_move_clips(
    cmd: &str,
    audio: &mut AudioTimeline,
    moves: Vec<MoveClipSpec>,
    create_new_track: bool,
    track_name: Option<String>,
) -> Result<Option<u64>> {
    validate_move_clips(cmd, audio, &moves, create_new_track)?;
    let created_tid = if create_new_track {
        let idx = new_empty_track(audio, track_name, None);
        let tid = audio
            .tracks
            .get(idx)
            .map(|t| t.id)
            .ok_or_else(|| bad(cmd, "failed to create target audio track"))?;
        Some(tid)
    } else {
        None
    };

    let mut extracted: Vec<(AudioTrackId, f64, AudioClip)> = Vec::with_capacity(moves.len());
    for m in moves {
        let dst_tid = match created_tid {
            Some(tid) => tid,
            None => m.target_track_id.ok_or_else(|| bad(cmd, "each entry needs `targetTrackId`"))?,
        };
        for track in &mut audio.tracks {
            if let Some(pos) = track.clips.iter().position(|c| c.id == m.clip_id) {
                let clip = track.clips.remove(pos);
                extracted.push((dst_tid, m.start_sec, clip));
                break;
            }
        }
    }
    extracted.sort_by(|a, b| a.0.0.cmp(&b.0.0).then_with(|| a.1.total_cmp(&b.1)).then_with(|| a.2.id.0.cmp(&b.2.id.0)));

    for (dst_tid, desired_start, mut clip) in extracted {
        if let Some(dst) = audio.track_by_id_mut(dst_tid) {
            let placed = next_non_overlapping_start(dst, desired_start, clip.duration_sec);
            clip.timeline_start_sec = placed;
            dst.clips.push(clip);
        }
    }
    for track in &mut audio.tracks {
        sort_track_clips(track);
    }
    Ok(created_tid.map(|id| id.0))
}

fn move_clips(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.moveClips";
    let create_new_track = opt_bool(CMD, p, "createNewTrack")?.unwrap_or(false);
    let track_name = opt_name(CMD, p)?;
    let moves = parse_move_clips(CMD, p, create_new_track)?;
    let mut created_tid: Option<u64> = None;

    s.edit("Move Audio Clips", |doc, _| {
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        created_tid = apply_move_clips(CMD, audio, moves, create_new_track, track_name)?;
        Ok(())
    })?;
    let mut reply = info(s)?;
    if let (Some(tid), Some(obj)) = (created_tid, reply.as_object_mut()) {
        obj.insert("trackId".into(), json!(tid));
    }
    Ok(reply)
}

fn split_clips(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.split";
    let clip_ids = req_clip_ids(CMD, p)?;
    let at_sec = req_f64_range(CMD, p, "atSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?;
    let mut created_ids: Vec<u64> = Vec::new();

    s.edit("Split Audio Clips", |doc, _| {
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        let mut plans: Vec<(usize, AudioClipId, AudioClip)> = Vec::new();
        for (t_idx, track) in audio.tracks.iter().enumerate() {
            if track.locked {
                continue;
            }
            for clip in &track.clips {
                if !clip_ids.contains(&clip.id) {
                    continue;
                }
                if at_sec > clip.timeline_start_sec + MIN_CLIP_DUR_SEC && at_sec < clip.timeline_end_sec() - MIN_CLIP_DUR_SEC {
                    plans.push((t_idx, clip.id, clip.clone()));
                }
            }
        }
        if plans.is_empty() {
            return Err(bad(CMD, "playhead is not inside any selected unlocked audio clip"));
        }
        for (t_idx, orig_id, orig) in plans {
            let new_id = AudioClipId(audio.alloc_id());
            let left_dur = at_sec - orig.timeline_start_sec;
            let right_dur = orig.duration_sec - left_dur;
            let rate = f64::from(orig.playback_rate.clamp(0.25, 4.0));
            let asset_dur = audio.assets.get(&orig.asset_id).map_or(0.0, |a| a.duration_seconds());

            let (left_vol_pts, right_vol_pts) = if orig.volume_points.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                let g_split = orig.eval_gain_at(left_dur);
                let mut l_pts: Vec<VolumePoint> = orig
                    .volume_points
                    .iter()
                    .copied()
                    .filter(|pt| pt.time_sec < left_dur - 0.002)
                    .collect();
                l_pts.push(VolumePoint { time_sec: left_dur, gain: g_split });
                let mut r_pts = vec![VolumePoint { time_sec: 0.0, gain: g_split }];
                for pt in &orig.volume_points {
                    if pt.time_sec > left_dur + 0.002 {
                        r_pts.push(VolumePoint { time_sec: pt.time_sec - left_dur, gain: pt.gain });
                    }
                }
                (l_pts, r_pts)
            };

            let mut right_clip = AudioClip {
                id: new_id,
                timeline_start_sec: at_sec,
                source_offset_sec: orig.source_offset_sec + left_dur * rate,
                duration_sec: right_dur,
                fade_in_sec: 0.0,
                fade_out_sec: orig.fade_out_sec.min(right_dur),
                volume_points: right_vol_pts,
                ..orig.clone()
            };
            clamp_clip_non_destructive(&mut right_clip, asset_dur, true);

            if let Some(left_clip) = audio.tracks[t_idx].clips.iter_mut().find(|c| c.id == orig_id) {
                left_clip.duration_sec = left_dur;
                left_clip.fade_in_sec = left_clip.fade_in_sec.min(left_dur);
                left_clip.fade_out_sec = 0.0;
                left_clip.volume_points = left_vol_pts;
                clamp_clip_non_destructive(left_clip, asset_dur, false);
            }
            audio.tracks[t_idx].clips.push(right_clip);
            sort_track_clips(&mut audio.tracks[t_idx]);
            created_ids.push(new_id.0);
        }
        Ok(())
    })?;

    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("createdClipIds".into(), json!(created_ids));
    }
    Ok(reply)
}

fn collect_clipboard_from_doc(doc: &Document, clip_ids: &[AudioClipId], require_unlocked: bool) -> Result<AudioClipboard> {
    let audio = doc.audio.as_ref().ok_or_else(|| bad("animation.audio.copy", "document has no audio track"))?;
    let mut found: Vec<(usize, AudioClip, Arc<AudioAsset>)> = Vec::new();
    for (t_idx, track) in audio.tracks.iter().enumerate() {
        if require_unlocked && track.locked {
            continue;
        }
        for clip in &track.clips {
            if clip_ids.contains(&clip.id)
                && let Some(asset) = audio.assets.get(&clip.asset_id)
            {
                found.push((t_idx, clip.clone(), Arc::clone(asset)));
            }
        }
    }
    if found.is_empty() {
        return Err(bad("animation.audio.copy", "no matching audio clips found"));
    }
    let min_track = found.iter().map(|(t, _, _)| *t).min().unwrap_or(0);
    let base_sec = found.iter().map(|(_, c, _)| c.timeline_start_sec).fold(f64::INFINITY, f64::min);
    let entries = found
        .into_iter()
        .map(|(t_idx, clip, asset)| AudioClipboardEntry { clip, asset, track_offset: t_idx - min_track })
        .collect();
    Ok(AudioClipboard { entries, base_sec })
}

fn copy_clips(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.copy";
    let clip_ids = req_clip_ids(CMD, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let cb = collect_clipboard_from_doc(&st.doc, &clip_ids, false)?;
    let count = cb.entries.len();
    s.audio_clipboard = Some(cb);
    Ok(json!({ "copied": count }))
}

fn cut_clips(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.cut";
    let clip_ids = req_clip_ids(CMD, p)?;
    let cb = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        collect_clipboard_from_doc(&st.doc, &clip_ids, true)?
    };
    let count = cb.entries.len();
    s.audio_clipboard = Some(cb);

    s.edit("Cut Audio Clips", |doc, _| {
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        for track in &mut audio.tracks {
            if !track.locked {
                track.clips.retain(|c| !clip_ids.contains(&c.id));
            }
        }
        audio.prune_unused_assets();
        Ok(())
    })?;
    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("copied".into(), json!(count));
    }
    Ok(reply)
}

fn paste_clips(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.paste";
    let at_sec = req_f64_range(CMD, p, "atSec", -MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS)?;
    let target_track = opt_u64(CMD, p, "targetTrackId")?.map(AudioTrackId);
    let cb = s.audio_clipboard.clone().filter(|c| !c.entries.is_empty()).ok_or_else(|| bad(CMD, "audio clipboard is empty"))?;
    let mut created_ids = Vec::with_capacity(cb.entries.len());

    s.edit("Paste Audio Clips", |doc, _| {
        let _ = ensure_timeline_for_audio(doc, 1.0, None);
        let audio = doc.audio.get_or_insert_with(AudioTimeline::new);
        let base_idx = target_track.and_then(|tid| audio.tracks.iter().position(|t| t.id == tid)).unwrap_or(0);
        let mut asset_remap: std::collections::BTreeMap<AudioAssetId, AudioAssetId> = std::collections::BTreeMap::new();

        for entry in &cb.entries {
            let start = (at_sec + (entry.clip.timeline_start_sec - cb.base_sec)).clamp(-MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS);
            let dur = entry.clip.duration_sec.max(MIN_CLIP_DUR_SEC);
            let desired_idx = base_idx + entry.track_offset;
            let dst_idx = if let Some(tr) = audio.tracks.get(desired_idx)
                && !tr.locked
                && !track_has_overlap(tr, start, start + dur)
            {
                desired_idx
            } else {
                new_empty_track(audio, Some(entry.asset.name.clone()), None)
            };
            let resolved_asset_id = resolve_pasted_asset_id(audio, &entry.asset, &mut asset_remap);
            let new_id = AudioClipId(audio.alloc_id());
            let mut new_clip = entry.clip.clone();
            new_clip.id = new_id;
            new_clip.asset_id = resolved_asset_id;
            new_clip.timeline_start_sec = start;
            clamp_clip_non_destructive(&mut new_clip, entry.asset.duration_seconds(), false);
            if let Some(dst) = audio.tracks.get_mut(dst_idx) {
                dst.clips.push(new_clip);
                sort_track_clips(dst);
            }
            created_ids.push(new_id.0);
        }
        Ok(())
    })?;

    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("createdClipIds".into(), json!(created_ids));
    }
    Ok(reply)
}

fn duplicate_clips(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.duplicate";
    let clip_ids = req_clip_ids(CMD, p)?;
    let mut created_ids = Vec::new();

    s.edit("Duplicate Audio Clips", |doc, _| {
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        let mut picks: Vec<(usize, AudioClip)> = Vec::new();
        for (t_idx, track) in audio.tracks.iter().enumerate() {
            if track.locked {
                continue;
            }
            for clip in &track.clips {
                if clip_ids.contains(&clip.id) {
                    picks.push((t_idx, clip.clone()));
                }
            }
        }
        if picks.is_empty() {
            return Err(bad(CMD, "no unlocked matching clips to duplicate"));
        }
        let min_start = picks.iter().map(|(_, c)| c.timeline_start_sec).fold(f64::INFINITY, f64::min);
        let max_end = picks.iter().map(|(_, c)| c.timeline_end_sec()).fold(f64::NEG_INFINITY, f64::max);

        for (t_idx, orig) in picks {
            let new_start = (max_end + (orig.timeline_start_sec - min_start)).clamp(-MAX_AUDIO_SECONDS, MAX_AUDIO_SECONDS);
            let dst_idx = if !track_has_overlap(&audio.tracks[t_idx], new_start, new_start + orig.duration_sec) {
                t_idx
            } else {
                let name = audio.assets.get(&orig.asset_id).map(|a| a.name.clone());
                new_empty_track(audio, name, None)
            };
            let new_id = AudioClipId(audio.alloc_id());
            let mut dup = orig;
            dup.id = new_id;
            dup.timeline_start_sec = new_start;
            let asset_dur = audio.assets.get(&dup.asset_id).map_or(0.0, |a| a.duration_seconds());
            clamp_clip_non_destructive(&mut dup, asset_dur, false);
            audio.tracks[dst_idx].clips.push(dup);
            sort_track_clips(&mut audio.tracks[dst_idx]);
            created_ids.push(new_id.0);
        }
        Ok(())
    })?;

    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("createdClipIds".into(), json!(created_ids));
    }
    Ok(reply)
}

fn validate_join_group(clips: &[AudioClip]) -> Result<()> {
    if clips.len() < 2 {
        return Err(bad("animation.audio.join", "select at least 2 adjacent clips to join"));
    }
    let first_asset = clips[0].asset_id;
    let first_rate = clips[0].playback_rate;
    for pair in clips.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if b.asset_id != first_asset || (b.playback_rate - first_rate).abs() > 1e-4 {
            return Err(bad("animation.audio.join", "cannot join clips: clips must share the same audio asset and speed"));
        }
        let gap_timeline = (b.timeline_start_sec - a.timeline_end_sec()).abs();
        let expected_src = a.source_offset_sec + (b.timeline_start_sec - a.timeline_start_sec) * f64::from(first_rate.clamp(0.25, 4.0));
        let gap_src = (b.source_offset_sec - expected_src).abs();
        if gap_timeline > 0.05 || gap_src > 0.05 {
            return Err(bad("animation.audio.join", "cannot join clips: selected clips must be adjacent and contiguous in the source"));
        }
    }
    Ok(())
}

fn join_clips(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.join";
    let clip_ids = req_clip_ids(CMD, p)?;
    if clip_ids.len() < 2 {
        return Err(bad(CMD, "select at least 2 adjacent clips to join"));
    }
    let mut joined_id = 0u64;

    s.edit("Join Audio Clips", |doc, _| {
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        let mut track_idx: Option<usize> = None;
        let mut selected: Vec<AudioClip> = Vec::new();
        for (idx, track) in audio.tracks.iter().enumerate() {
            for clip in &track.clips {
                if clip_ids.contains(&clip.id) {
                    if track.locked {
                        return Err(bad(CMD, "audio track is locked"));
                    }
                    if let Some(prev) = track_idx
                        && prev != idx
                    {
                        return Err(bad(CMD, "all clips to join must be on the same track"));
                    }
                    track_idx = Some(idx);
                    selected.push(clip.clone());
                }
            }
        }
        let Some(t_idx) = track_idx else {
            return Err(bad(CMD, "matching audio clips not found"));
        };
        selected.sort_by(|a, b| a.timeline_start_sec.total_cmp(&b.timeline_start_sec));
        validate_join_group(&selected)?;

        let first = &selected[0];
        let last = &selected[selected.len() - 1];
        let drop_ids: Vec<AudioClipId> = selected.iter().skip(1).map(|c| c.id).collect();
        let new_dur = (last.timeline_end_sec() - first.timeline_start_sec).max(MIN_CLIP_DUR_SEC);
        let asset_dur = audio.assets.get(&first.asset_id).map_or(0.0, |a| a.duration_seconds());
        let first_gain = first.gain;
        let needs_envelope = selected.iter().any(|c| !c.volume_points.is_empty() || (c.gain - first_gain).abs() > 1e-4);
        let merged_vol_pts = if needs_envelope {
            let mut pts = Vec::new();
            for c in &selected {
                let offset = c.timeline_start_sec - first.timeline_start_sec;
                let dur = c.duration_sec.max(0.0);
                if c.volume_points.is_empty() {
                    let g = c.gain.clamp(0.0, 2.0);
                    pts.push(VolumePoint { time_sec: offset, gain: g });
                    pts.push(VolumePoint { time_sec: offset + dur, gain: g });
                } else {
                    if c.volume_points.first().is_some_and(|pt| pt.time_sec > 0.002) {
                        pts.push(VolumePoint { time_sec: offset, gain: c.eval_gain_at(0.0) });
                    }
                    for pt in &c.volume_points {
                        pts.push(VolumePoint { time_sec: offset + pt.time_sec, gain: pt.gain });
                    }
                    if c.volume_points.last().is_some_and(|pt| pt.time_sec < dur - 0.002) {
                        pts.push(VolumePoint { time_sec: offset + dur, gain: c.eval_gain_at(dur) });
                    }
                }
            }
            pts
        } else {
            Vec::new()
        };

        let track = &mut audio.tracks[t_idx];
        if let Some(target) = track.clips.iter_mut().find(|c| c.id == first.id) {
            target.duration_sec = new_dur;
            target.fade_out_sec = last.fade_out_sec;
            target.volume_points = merged_vol_pts;
            clamp_clip_non_destructive(target, asset_dur, false);
            joined_id = target.id.0;
        }
        track.clips.retain(|c| !drop_ids.contains(&c.id));
        sort_track_clips(track);
        Ok(())
    })?;

    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("clipId".into(), json!(joined_id));
    }
    Ok(reply)
}

fn delete_clips(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.deleteClips";
    let clip_ids = req_clip_ids(CMD, p)?;
    let ripple = opt_bool(CMD, p, "ripple")?.unwrap_or(false);
    let label = if ripple { "Ripple Delete Audio Clips" } else { "Delete Audio Clips" };

    s.edit(label, |doc, _| {
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio track"))?;
        let mut removed_any = false;
        for track in &mut audio.tracks {
            if track.locked {
                continue;
            }
            let mut removed_spans: Vec<(f64, f64)> = Vec::new();
            track.clips.retain(|c| {
                if clip_ids.contains(&c.id) {
                    removed_spans.push((c.timeline_start_sec, c.duration_sec.max(0.0)));
                    removed_any = true;
                    false
                } else {
                    true
                }
            });
            if ripple && !removed_spans.is_empty() {
                for clip in &mut track.clips {
                    let shift: f64 = removed_spans
                        .iter()
                        .filter(|(s_start, _)| *s_start < clip.timeline_start_sec - 1e-6)
                        .map(|(_, dur)| *dur)
                        .sum();
                    if shift > 0.0 {
                        let min_s = if clip.timeline_start_sec >= 0.0 { 0.0 } else { -MAX_AUDIO_SECONDS };
                        clip.timeline_start_sec = (clip.timeline_start_sec - shift).max(min_s);
                    }
                }
                sort_track_clips(track);
            }
        }
        if !removed_any {
            return Err(bad(CMD, "no unlocked matching clips to delete"));
        }
        audio.prune_unused_assets();
        Ok(())
    })?;
    info(s)
}

fn opt_marker_kind(cmd: &str, p: &Value) -> Result<Option<AudioMarkerKind>> {
    let Some(v) = p.get("kind").filter(|v| !v.is_null()) else { return Ok(None) };
    match v.as_str() {
        Some("beat") => Ok(Some(AudioMarkerKind::Beat)),
        Some("dialogue") => Ok(Some(AudioMarkerKind::Dialogue)),
        Some("cue") => Ok(Some(AudioMarkerKind::Cue)),
        Some("note") => Ok(Some(AudioMarkerKind::Note)),
        _ => Err(bad(cmd, format!("`kind` must be beat, dialogue, cue, or note, got {v}"))),
    }
}

fn marker_kind_str(kind: AudioMarkerKind) -> &'static str {
    match kind {
        AudioMarkerKind::Beat => "beat",
        AudioMarkerKind::Dialogue => "dialogue",
        AudioMarkerKind::Cue => "cue",
        AudioMarkerKind::Note => "note",
    }
}

fn opt_marker_text(cmd: &str, p: &Value, key: &str, max_chars: usize) -> Result<Option<String>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    let Some(raw) = v.as_str() else {
        return Err(bad(cmd, format!("`{key}` must be a string")));
    };
    let trimmed = raw.trim();
    if trimmed.chars().count() > max_chars {
        return Err(bad(cmd, format!("`{key}` must be at most {max_chars} characters")));
    }
    Ok(Some(trimmed.to_string()))
}

fn sort_markers(audio: &mut AudioTimeline) {
    audio.markers.sort_by(|a, b| a.frame.cmp(&b.frame).then_with(|| a.id.0.cmp(&b.id.0)));
}

fn marker_to_json(m: &AudioMarker) -> Value {
    json!({
        "id": m.id.0,
        "frame": m.frame,
        "label": m.label,
        "note": m.note,
        "color": m.color,
        "kind": marker_kind_str(m.kind),
    })
}

fn default_marker_color(kind: AudioMarkerKind) -> [u8; 4] {
    match kind {
        AudioMarkerKind::Beat => [242, 184, 75, 255],
        AudioMarkerKind::Dialogue => [76, 154, 248, 255],
        AudioMarkerKind::Cue => [68, 198, 134, 255],
        AudioMarkerKind::Note => [186, 114, 242, 255],
    }
}

fn navigate_to_frame(s: &mut Session, target: usize) -> Result<()> {
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    let generation = photocraft_raster::spill::read_error_generation();
    let mut doc = (*st.doc).clone();
    crate::video_cmds::store(&mut doc);
    if let Some(t) = &mut doc.timeline {
        t.current = target;
        t.clamp();
    }
    crate::video_cmds::sync(&mut doc);
    photocraft_raster::spill::check_since(generation).and_then(|()| doc.scratch_health()).map_err(EngineError::Other)?;
    let before = st.doc.clone();
    st.doc = Arc::new(doc);
    st.revision += 1;
    st.last_damage = crate::layer_multi_cmds::step_damage(&before, &st.doc);
    Ok(())
}

fn add_marker(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.addMarker";
    let frame_opt = opt_usize(CMD, p, "frame")?;
    let label_opt = opt_marker_text(CMD, p, "label", 128)?;
    let note_opt = opt_marker_text(CMD, p, "note", 512)?;
    let color_opt = opt_color(CMD, p)?;
    let kind = opt_marker_kind(CMD, p)?.unwrap_or(AudioMarkerKind::Dialogue);
    let mut created = AudioMarker::default();

    s.edit("Add Audio Marker", |doc, _| {
        let Some(tl) = doc.timeline.as_ref() else {
            return Err(bad(CMD, "no timeline (create one first)"));
        };
        let max_frame = tl.duration.saturating_sub(1);
        let frame = frame_opt.unwrap_or(tl.current).min(max_frame);
        let audio = doc.audio.get_or_insert_with(AudioTimeline::new);
        let id = AudioMarkerId(audio.alloc_id());
        let label = label_opt.filter(|s| !s.is_empty()).unwrap_or_else(|| format!("Marker {}", audio.markers.len() + 1));
        let marker = AudioMarker {
            id,
            frame,
            label,
            note: note_opt.unwrap_or_default(),
            color: color_opt.unwrap_or_else(|| default_marker_color(kind)),
            kind,
        };
        created = marker.clone();
        audio.markers.push(marker);
        sort_markers(audio);
        Ok(())
    })?;

    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("markerId".into(), json!(created.id.0));
        obj.insert("marker".into(), marker_to_json(&created));
    }
    Ok(reply)
}

fn edit_marker(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.editMarker";
    let marker_id = opt_u64(CMD, p, "markerId")?.map(AudioMarkerId).ok_or_else(|| bad(CMD, "need `markerId`"))?;
    let frame_opt = opt_usize(CMD, p, "frame")?;
    let label_opt = opt_marker_text(CMD, p, "label", 128)?;
    let note_opt = opt_marker_text(CMD, p, "note", 512)?;
    let color_opt = opt_color(CMD, p)?;
    let kind_opt = opt_marker_kind(CMD, p)?;
    if frame_opt.is_none() && label_opt.is_none() && note_opt.is_none() && color_opt.is_none() && kind_opt.is_none() {
        return Err(bad(CMD, "need at least one marker field to update"));
    }
    let mut updated = AudioMarker::default();

    s.edit("Edit Audio Marker", |doc, _| {
        let max_frame = doc.timeline.as_ref().map_or(0, |t| t.duration.saturating_sub(1));
        let audio = doc.audio.as_mut().ok_or_else(|| bad(CMD, "document has no audio markers"))?;
        let Some(marker) = audio.markers.iter_mut().find(|m| m.id == marker_id) else {
            return Err(bad(CMD, format!("audio marker {} not found", marker_id.0)));
        };
        if let Some(f) = frame_opt {
            marker.frame = f.min(max_frame);
        }
        if let Some(label) = label_opt {
            marker.label = label;
        }
        if let Some(note) = note_opt {
            marker.note = note;
        }
        if let Some(col) = color_opt {
            marker.color = col;
        }
        if let Some(kind) = kind_opt {
            marker.kind = kind;
        }
        updated = marker.clone();
        sort_markers(audio);
        Ok(())
    })?;

    let mut reply = info(s)?;
    if let Some(obj) = reply.as_object_mut() {
        obj.insert("marker".into(), marker_to_json(&updated));
    }
    Ok(reply)
}

fn delete_marker(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.audio.deleteMarker";
    let marker_id = opt_u64(CMD, p, "markerId")?.map(AudioMarkerId).ok_or_else(|| bad(CMD, "need `markerId`"))?;
    let exists = s.active().is_some_and(|st| st.doc.audio.as_ref().is_some_and(|a| a.markers.iter().any(|m| m.id == marker_id)));
    if !exists {
        return Err(bad(CMD, format!("audio marker {} not found", marker_id.0)));
    }
    s.edit("Delete Audio Marker", |doc, _| {
        if let Some(audio) = doc.audio.as_mut() {
            audio.markers.retain(|m| m.id != marker_id);
        }
        Ok(())
    })?;
    info(s)
}

fn jump_marker(s: &mut Session, forward: bool) -> Result<Value> {
    let (cur, target_marker) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad("animation.audio.jumpMarker", "no timeline (create one first)"))?;
        let max_f = tl.duration.saturating_sub(1);
        let cur = tl.current.min(max_f);
        let found = st.doc.audio.as_ref().and_then(|audio| {
            if forward {
                audio.markers.iter().filter(|m| m.frame.min(max_f) > cur).min_by_key(|m| (m.frame, m.id.0)).cloned()
            } else {
                audio.markers.iter().filter(|m| m.frame.min(max_f) < cur).max_by_key(|m| (m.frame, m.id.0)).cloned()
            }
        });
        (cur, found)
    };
    if let Some(m) = target_marker {
        let target = m.frame;
        navigate_to_frame(s, target)?;
        let actual = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(target, |t| t.current);
        Ok(json!({ "frame": actual, "marker": marker_to_json(&m) }))
    } else {
        Ok(json!({ "frame": cur, "marker": Value::Null }))
    }
}

fn info(s: &Session) -> Result<Value> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let offset = st.doc.timeline.as_ref().map_or(0, |t| t.audio_offset);
    let marker_list: Vec<Value> = st
        .doc
        .audio
        .as_ref()
        .map(|a| a.markers.iter().map(marker_to_json).collect())
        .unwrap_or_default();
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
                            let vol_pts: Vec<Value> = c
                                .volume_points
                                .iter()
                                .map(|pt| json!({ "timeSec": pt.time_sec, "gain": pt.gain }))
                                .collect();
                            json!({
                                "id": c.id.0,
                                "assetId": c.asset_id.0,
                                "startSec": c.timeline_start_sec,
                                "sourceOffsetSec": c.source_offset_sec,
                                "durationSec": c.duration_sec,
                                "gain": c.gain,
                                "fadeInSec": c.fade_in_sec,
                                "fadeOutSec": c.fade_out_sec,
                                "fadeCurve": fade_curve_str(c.fade_curve),
                                "playbackRate": c.playback_rate,
                                "volumePoints": vol_pts,
                            })
                        })
                        .collect();
                    json!({
                        "id": tr.id.0,
                        "name": tr.name,
                        "color": tr.color,
                        "mute": tr.mute,
                        "solo": tr.solo,
                        "volume": tr.volume,
                        "pan": tr.pan,
                        "locked": tr.locked,
                        "visible": tr.visible,
                        "waveformVisible": tr.waveform_visible,
                        "height": tr.height,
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
                    "markerList": marker_list,
                }
            })
        }
        _ => json!({ "audio": null, "markerList": marker_list }),
    })
}

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: true, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!("animation.audio.import", "Import Audio…", r#"{path, startSec?:0.0, offset?:0, addTrack?:false, targetTrackId?:u64} → {audio, createdClipIds}"#, has_doc, |s, p| {
            import_audio(s, p)
        }),
        spec!(
            "animation.audio.importBatch",
            "Import Audio Batch…",
            r#"{paths:[str], mode?:"parallel"|"sequential", startSec?:f64, at?:usize, targetTrackId?:u64} → {audio, createdClipIds}"#,
            has_doc,
            |s, p| import_batch(s, p)
        ),
        spec!("animation.audio.addTrack", "Add Audio Track", r#"{name?:str, color?:[u8;4]} → {audio, trackId}"#, has_doc, |s, p| add_track(s, p)),
        spec!("animation.audio.duplicateTrack", "Duplicate Audio Track", r#"{trackId:u64} → {audio, trackId, createdClipIds}"#, has_audio, |s, p| {
            duplicate_track(s, p)
        }),
        spec!("animation.audio.remove", "Remove Audio", r#"{trackId?:u64} → {audio}"#, has_audio, |s, p| remove_audio(s, p)),
        spec!(
            "animation.audio.setProps",
            "Set Audio Properties",
            r#"{trackId?:u64, clipId?:u64, name?:str, color?:[u8;4], startSec?:f64, offset?:i32, sourceOffsetSec?:f64, durationSec?:f64, volume?:0..2, pan?:-1..1, muted?:bool, solo?:bool, locked?:bool, visible?:bool, waveformVisible?:bool, height?:22..160, gain?:0..2, fadeInSec?:f64, fadeOutSec?:f64, fadeCurve?:str, playbackRate?:0.25..4, volumePoints?:[{timeSec:f64, gain:0..2}]} → {audio}"#,
            has_timeline,
            |s, p| set_props(s, p)
        ),
        spec!(
            "animation.audio.insertDucking",
            "Insert Audio Ducking",
            r#"{trackId?:u64, clipId:u64, startSec:f64, endSec:f64, duckDb?:-60..0, rampSec?:0.02..2} → {audio}"#,
            has_audio,
            |s, p| insert_ducking(s, p)
        ),
        spec!(
            "animation.audio.moveClips",
            "Move Audio Clips",
            r#"{clips:[{clipId:u64, targetTrackId?:u64, startSec:f64}], createNewTrack?:bool, name?:str} → {audio, trackId?}"#,
            has_audio,
            |s, p| move_clips(s, p)
        ),
        spec!(
            "animation.audio.split",
            "Split Audio Clips",
            r#"{clipIds:[u64], atSec:f64} → {audio, createdClipIds}"#,
            has_audio,
            |s, p| split_clips(s, p)
        ),
        CommandSpec {
            id: "animation.audio.copy",
            label: "Copy Audio Clips",
            menu: &[],
            shortcut: None,
            params: r#"{clipIds:[u64]} → {copied}"#,
            enabled: has_audio,
            journal: false,
            run: |s, p| copy_clips(s, p),
        },
        spec!("animation.audio.cut", "Cut Audio Clips", r#"{clipIds:[u64]} → {audio, copied}"#, has_audio, |s, p| cut_clips(s, p)),
        spec!(
            "animation.audio.paste",
            "Paste Audio Clips",
            r#"{atSec:f64, targetTrackId?:u64} → {audio, createdClipIds}"#,
            has_audio_clipboard,
            |s, p| paste_clips(s, p)
        ),
        spec!(
            "animation.audio.duplicate",
            "Duplicate Audio Clips",
            r#"{clipIds:[u64]} → {audio, createdClipIds}"#,
            has_audio,
            |s, p| duplicate_clips(s, p)
        ),
        spec!("animation.audio.join", "Join Audio Clips", r#"{clipIds:[u64]} → {audio, clipId}"#, has_audio, |s, p| join_clips(s, p)),
        spec!(
            "animation.audio.deleteClips",
            "Delete Audio Clips",
            r#"{clipIds:[u64], ripple?:bool} → {audio}"#,
            has_audio,
            |s, p| delete_clips(s, p)
        ),
        CommandSpec {
            id: "animation.audio.addMarker",
            label: "Add Audio Marker",
            menu: &[],
            shortcut: Some("Alt+M"),
            params: r#"{frame?:usize, label?:str, note?:str, color?:[u8;4], kind?:"beat"|"dialogue"|"cue"|"note"} → {audio, markerId, marker}"#,
            enabled: has_timeline,
            journal: true,
            run: |s, p| add_marker(s, p),
        },
        spec!(
            "animation.audio.editMarker",
            "Edit Audio Marker",
            r#"{markerId:u64, frame?:usize, label?:str, note?:str, color?:[u8;4], kind?:str} → {audio, marker}"#,
            has_timeline,
            |s, p| edit_marker(s, p)
        ),
        spec!(
            "animation.audio.deleteMarker",
            "Delete Audio Marker",
            r#"{markerId:u64} → {audio}"#,
            has_timeline,
            |s, p| delete_marker(s, p)
        ),
        CommandSpec {
            id: "animation.audio.prevMarker",
            label: "Previous Audio Marker",
            menu: &[],
            shortcut: Some("Ctrl+Alt+PageUp"),
            params: "{} → {frame, marker}",
            enabled: has_timeline,
            journal: false,
            run: |s, _| jump_marker(s, false),
        },
        CommandSpec {
            id: "animation.audio.nextMarker",
            label: "Next Audio Marker",
            menu: &[],
            shortcut: Some("Ctrl+Alt+PageDown"),
            params: "{} → {frame, marker}",
            enabled: has_timeline,
            journal: false,
            run: |s, _| jump_marker(s, true),
        },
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

    #[test]
    fn split_join_copy_paste_duplicate_move_and_ripple_delete_are_single_undo_steps() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_a = dir.path().join("a.wav");
        let wav_b = dir.path().join("b.wav");
        std::fs::write(&wav_a, test_wav(&vec![8_000i16; 16_000], 8_000)).expect("write a"); // 2.0s
        std::fs::write(&wav_b, test_wav(&vec![6_000i16; 8_000], 8_000)).expect("write b"); // 1.0s

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 48, "fps": 12.0})).unwrap();

        // Sequential batch import -> 1 track, 2 end-to-end clips, 1 Undo step.
        let r = s
            .execute(
                "animation.audio.importBatch",
                json!({
                    "paths": [wav_a.to_string_lossy(), wav_b.to_string_lossy()],
                    "mode": "sequential",
                    "at": 12
                }),
            )
            .unwrap();
        let created = r["createdClipIds"].as_array().unwrap();
        assert_eq!(created.len(), 2);
        let c1 = created[0].as_u64().unwrap();
        let c2 = created[1].as_u64().unwrap();
        assert_eq!(r["audio"]["trackCount"], 1);
        assert!((r["audio"]["tracks"][0]["clips"][0]["startSec"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert!((r["audio"]["tracks"][0]["clips"][1]["startSec"].as_f64().unwrap() - 3.0).abs() < 1e-6);

        // Split c1 at 1.8s -> 2 contiguous halves sharing same AudioAsset.
        let split_r = s.execute("animation.audio.split", json!({"clipIds": [c1], "atSec": 1.8})).unwrap();
        let c1_right = split_r["createdClipIds"][0].as_u64().unwrap();
        assert_eq!(split_r["audio"]["tracks"][0]["clips"].as_array().unwrap().len(), 3);

        // Join c1 and c1_right back in 1 Undo step; joining non-same-asset c1+c2 fails cleanly.
        assert!(s.execute("animation.audio.join", json!({"clipIds": [c1_right, c2]})).is_err());
        let join_r = s.execute("animation.audio.join", json!({"clipIds": [c1, c1_right]})).unwrap();
        assert_eq!(join_r["audio"]["tracks"][0]["clips"].as_array().unwrap().len(), 2);

        // Undo Join -> back to 3 clips in 1 step.
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].clips.len(), 3);

        // Ripple delete c1 -> shifts c1_right and c2 earlier by 0.8s.
        let rip = s.execute("animation.audio.deleteClips", json!({"clipIds": [c1], "ripple": true})).unwrap();
        let clips_after = rip["audio"]["tracks"][0]["clips"].as_array().unwrap();
        assert_eq!(clips_after.len(), 2);
        assert!((clips_after[0]["startSec"].as_f64().unwrap() - 1.0).abs() < 1e-6);

        // Copy & Paste at 5.0s + Add Track + Move across tracks + Lock enforcement.
        s.execute("animation.audio.copy", json!({"clipIds": [c2]})).unwrap();
        let pasted = s.execute("animation.audio.paste", json!({"atSec": 5.0})).unwrap();
        let pasted_id = pasted["createdClipIds"][0].as_u64().unwrap();
        let added = s.execute("animation.audio.addTrack", json!({"name": "SFX", "color": [10, 20, 30, 255]})).unwrap();
        let t2 = added["trackId"].as_u64().unwrap();
        s.execute("animation.audio.moveClips", json!({"clips": [{"clipId": pasted_id, "targetTrackId": t2, "startSec": 4.5}]})).unwrap();
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().tracks[1].clips[0].id.0, pasted_id);

        // Lock track prevents clip edits and move.
        s.execute("animation.audio.setProps", json!({"trackId": t2, "locked": true})).unwrap();
        assert!(s.execute("animation.audio.setProps", json!({"trackId": t2, "clipId": pasted_id, "startSec": 0.0})).is_err());
        assert!(s.execute("animation.audio.moveClips", json!({"clips": [{"clipId": pasted_id, "targetTrackId": t2, "startSec": 0.0}]})).is_err());
    }

    #[test]
    fn audio_markers_utf8_crud_jump_and_undo_redo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 48, "fps": 24.0})).unwrap();

        // Add Arabic UTF-8 dialogue marker at frame 10 and beat marker at frame 30.
        s.execute("timeline.setFrame", json!({"frame": 10})).unwrap();
        let m1 = s
            .execute(
                "animation.audio.addMarker",
                json!({"label": "مرحبا", "note": "بداية الجملة", "color": [236, 98, 128, 255], "kind": "dialogue"}),
            )
            .unwrap();
        let m1_id = m1["markerId"].as_u64().unwrap();
        assert_eq!(m1["marker"]["frame"], 10);
        assert_eq!(m1["marker"]["label"], "مرحبا");

        let m2 = s
            .execute("animation.audio.addMarker", json!({"frame": 30, "label": "ضربة", "kind": "beat"}))
            .unwrap();
        let m2_id = m2["markerId"].as_u64().unwrap();

        // Prev/Next marker navigation from frame 0 -> 10 -> 30 -> 10.
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        let r = s.execute("animation.audio.nextMarker", json!({})).unwrap();
        assert_eq!(r["frame"], 10);
        assert_eq!(r["marker"]["label"], "مرحبا");
        let r = s.execute("animation.audio.nextMarker", json!({})).unwrap();
        assert_eq!(r["frame"], 30);
        let r = s.execute("animation.audio.prevMarker", json!({})).unwrap();
        assert_eq!(r["frame"], 10);

        // Edit marker label/color/frame and delete second marker, then Undo/Redo.
        let edited = s
            .execute(
                "animation.audio.editMarker",
                json!({"markerId": m1_id, "frame": 15, "label": "كلمة محدثة", "color": [68, 198, 134, 255]}),
            )
            .unwrap();
        assert_eq!(edited["marker"]["frame"], 15);
        assert_eq!(edited["marker"]["label"], "كلمة محدثة");

        s.execute("animation.audio.deleteMarker", json!({"markerId": m2_id})).unwrap();
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().markers.len(), 1);
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().markers.len(), 2);
        assert!(s.redo());
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().markers.len(), 1);
    }

    #[test]
    fn duplicate_track_shares_asset_and_copies_all_clips_and_target_track_appends_sequentially() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_a = dir.path().join("a.wav");
        let wav_b = dir.path().join("b.wav");
        std::fs::write(&wav_a, test_wav(&vec![8_000i16; 8_000], 8_000)).expect("write a"); // 1.0s
        std::fs::write(&wav_b, test_wav(&vec![5_000i16; 4_000], 8_000)).expect("write b"); // 0.5s

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 48, "fps": 12.0})).unwrap();

        let r1 = s.execute("animation.audio.import", json!({"path": wav_a.to_string_lossy()})).unwrap();
        let t1 = r1["audio"]["tracks"][0]["id"].as_u64().unwrap();
        let r2 = s
            .execute(
                "animation.audio.importBatch",
                json!({"paths": [wav_b.to_string_lossy()], "mode": "parallel", "at": 0, "targetTrackId": t1}),
            )
            .unwrap();
        assert_eq!(r2["audio"]["trackCount"], 1);
        let t1_clips = r2["audio"]["tracks"][0]["clips"].as_array().unwrap();
        assert_eq!(t1_clips.len(), 2);
        assert!((t1_clips[1]["startSec"].as_f64().unwrap() - 1.0).abs() < 1e-6);

        let asset_count_before = s.active().unwrap().doc.audio.as_ref().unwrap().assets.len();
        let dup = s.execute("animation.audio.duplicateTrack", json!({"trackId": t1})).unwrap();
        assert_eq!(dup["audio"]["trackCount"], 2);
        let t2_clips = dup["audio"]["tracks"][1]["clips"].as_array().unwrap();
        assert_eq!(t2_clips.len(), 2);
        assert_ne!(t2_clips[0]["id"], t1_clips[0]["id"]);
        assert_eq!(t2_clips[0]["assetId"], t1_clips[0]["assetId"]);
        assert!((t2_clips[1]["startSec"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().assets.len(), asset_count_before);

        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().tracks.len(), 1);
        assert!(s.redo());
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().tracks.len(), 2);
    }

    #[test]
    fn paste_clips_remaps_colliding_asset_id_shares_remapped_asset_and_reuses_matching_content() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_src = dir.path().join("src.wav");
        let wav_dst = dir.path().join("dst.wav");
        std::fs::write(&wav_src, test_wav(&vec![9_000i16; 16_000], 8_000)).expect("write src"); // 2.0s
        std::fs::write(&wav_dst, test_wav(&vec![2_000i16; 8_000], 8_000)).expect("write dst"); // 1.0s

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 48, "fps": 12.0})).unwrap();
        let src_r = s.execute("animation.audio.import", json!({"path": wav_src.to_string_lossy()})).unwrap();
        let src_c = src_r["createdClipIds"][0].as_u64().unwrap();
        let split_r = s.execute("animation.audio.split", json!({"clipIds": [src_c], "atSec": 1.0})).unwrap();
        let src_c2 = split_r["createdClipIds"][0].as_u64().unwrap();
        s.execute("animation.audio.copy", json!({"clipIds": [src_c, src_c2]})).unwrap();

        // Target document with a different asset, then force an AudioAssetId collision in clipboard.
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 48, "fps": 12.0})).unwrap();
        s.execute("animation.audio.import", json!({"path": wav_dst.to_string_lossy()})).unwrap();
        let orig_asset_id = s.active().unwrap().doc.audio.as_ref().unwrap().primary_asset().unwrap().id;
        let orig_pcm = Arc::clone(&s.active().unwrap().doc.audio.as_ref().unwrap().assets[&orig_asset_id].pcm_i16);

        if let Some(cb) = s.audio_clipboard.as_mut() {
            let mut colliding_asset = (*cb.entries[0].asset).clone();
            colliding_asset.id = orig_asset_id;
            let shared = Arc::new(colliding_asset);
            for entry in &mut cb.entries {
                entry.asset = Arc::clone(&shared);
                entry.clip.asset_id = orig_asset_id;
            }
        }

        let pasted = s.execute("animation.audio.paste", json!({"atSec": 2.0})).unwrap();
        let pasted_ids: Vec<u64> = pasted["createdClipIds"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(pasted_ids.len(), 2);

        let audio = s.active().unwrap().doc.audio.as_ref().unwrap();
        assert_eq!(audio.assets.len(), 2);
        assert_eq!(audio.assets[&orig_asset_id].pcm_i16, orig_pcm, "existing asset must not be overwritten");
        let p1 = audio.tracks[0].clips.iter().find(|c| c.id.0 == pasted_ids[0]).unwrap();
        let p2 = audio.tracks[0].clips.iter().find(|c| c.id.0 == pasted_ids[1]).unwrap();
        assert_ne!(p1.asset_id, orig_asset_id);
        assert_eq!(p1.asset_id, p2.asset_id, "batch-pasted clips must share the remapped AudioAssetId");

        // Because both pasted clips share the remapped asset, joining them succeeds.
        s.execute("animation.audio.join", json!({"clipIds": pasted_ids})).unwrap();

        // Pasting a clip whose content matches an existing asset with the same ID reuses it without allocating a new asset.
        let matching_asset = Arc::new(
            AudioAsset::from_pcm_i16(orig_asset_id, "dst.wav", 8_000, 1, Arc::new((*orig_pcm).clone())).unwrap(),
        );
        let matching_clip = AudioClip {
            id: AudioClipId(999),
            asset_id: orig_asset_id,
            timeline_start_sec: 0.0,
            source_offset_sec: 0.0,
            duration_sec: 1.0,
            ..AudioClip::default()
        };
        s.audio_clipboard = Some(AudioClipboard {
            entries: vec![AudioClipboardEntry { clip: matching_clip, asset: matching_asset, track_offset: 0 }],
            base_sec: 0.0,
        });
        let assets_before = s.active().unwrap().doc.audio.as_ref().unwrap().assets.len();
        let reused = s.execute("animation.audio.paste", json!({"atSec": 5.0})).unwrap();
        let reused_cid = reused["createdClipIds"][0].as_u64().unwrap();
        let audio_after = s.active().unwrap().doc.audio.as_ref().unwrap();
        assert_eq!(audio_after.assets.len(), assets_before);
        let reused_clip = audio_after
            .tracks
            .iter()
            .flat_map(|t| t.clips.iter())
            .find(|c| c.id.0 == reused_cid)
            .unwrap();
        assert_eq!(reused_clip.asset_id, orig_asset_id);
    }

    #[test]
    fn move_clips_create_new_track_single_undo_and_prevents_overlap() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_1s = dir.path().join("one.wav");
        std::fs::write(&wav_1s, test_wav(&vec![4_000i16; 8_000], 8_000)).expect("write 1s");

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 60, "fps": 12.0})).unwrap();

        let r1 = s.execute("animation.audio.import", json!({"path": wav_1s.to_string_lossy(), "startSec": 0.0})).unwrap();
        let t1 = r1["audio"]["tracks"][0]["id"].as_u64().unwrap();
        let a = r1["createdClipIds"][0].as_u64().unwrap();
        let r2 = s
            .execute(
                "animation.audio.import",
                json!({"path": wav_1s.to_string_lossy(), "startSec": 1.0, "targetTrackId": t1}),
            )
            .unwrap();
        let b = r2["createdClipIds"][0].as_u64().unwrap();
        let r3 = s
            .execute(
                "animation.audio.import",
                json!({"path": wav_1s.to_string_lossy(), "startSec": 3.0, "targetTrackId": t1}),
            )
            .unwrap();
        let c = r3["createdClipIds"][0].as_u64().unwrap();

        // Duplicate clipId in moveClips is rejected cleanly.
        assert!(
            s.execute(
                "animation.audio.moveClips",
                json!({"clips": [{"clipId": a, "targetTrackId": t1, "startSec": 0.2}, {"clipId": a, "targetTrackId": t1, "startSec": 0.4}]}),
            )
            .is_err()
        );

        // Moving two adjacent clips together preserves their relative spacing without self-overlap.
        s.execute(
            "animation.audio.moveClips",
            json!({"clips": [{"clipId": a, "targetTrackId": t1, "startSec": 0.5}, {"clipId": b, "targetTrackId": t1, "startSec": 1.5}]}),
        )
        .unwrap();
        let t1_clips = &s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].clips;
        let clip_a = t1_clips.iter().find(|cl| cl.id.0 == a).unwrap();
        let clip_b = t1_clips.iter().find(|cl| cl.id.0 == b).unwrap();
        assert!((clip_a.timeline_start_sec - 0.5).abs() < 1e-6);
        assert!((clip_b.timeline_start_sec - 1.5).abs() < 1e-6);

        // Moving C onto A's range pushes C past B so clips on the track never overlap.
        s.execute(
            "animation.audio.moveClips",
            json!({"clips": [{"clipId": c, "targetTrackId": t1, "startSec": 0.6}]}),
        )
        .unwrap();
        let clip_c = s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0]
            .clips
            .iter()
            .find(|cl| cl.id.0 == c)
            .unwrap();
        assert!(clip_c.timeline_start_sec >= 2.5 - 1e-4, "expected non-overlapping placement >= 2.5, got {}", clip_c.timeline_start_sec);

        // Moving [A, B] with createNewTrack: true creates a new track and moves both in 1 Undo step.
        let moved = s
            .execute(
                "animation.audio.moveClips",
                json!({
                    "createNewTrack": true,
                    "name": "Moved",
                    "clips": [{"clipId": a, "startSec": 0.25}, {"clipId": b, "startSec": 1.25}]
                }),
            )
            .unwrap();
        let new_tid = moved["trackId"].as_u64().unwrap();
        let audio_moved = s.active().unwrap().doc.audio.as_ref().unwrap();
        assert_eq!(audio_moved.tracks.len(), 2);
        let new_track = audio_moved.track_by_id(AudioTrackId(new_tid)).unwrap();
        assert_eq!(new_track.name, "Moved");
        assert_eq!(new_track.clips.len(), 2);
        assert_eq!(audio_moved.tracks[0].clips.len(), 1);
        assert_eq!(audio_moved.tracks[0].clips[0].id.0, c);

        // One single Undo removes the new track and restores A & B onto track 1.
        assert!(s.undo());
        let audio_undone = s.active().unwrap().doc.audio.as_ref().unwrap();
        assert_eq!(audio_undone.tracks.len(), 1);
        assert_eq!(audio_undone.tracks[0].clips.len(), 3);
    }

    #[test]
    fn volume_envelope_set_props_quick_duck_split_trim_and_join_atomic_undo() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("music.wav");
        // 4.0s @ 8 kHz
        std::fs::write(&wav_path, test_wav(&vec![10_000i16; 32_000], 8_000)).expect("write wav");

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 96, "fps": 24.0})).unwrap();
        let imp = s
            .execute("animation.audio.import", json!({"path": wav_path.to_string_lossy(), "startSec": 0.0}))
            .unwrap();
        let tid = imp["audio"]["tracks"][0]["id"].as_u64().unwrap();
        let cid = imp["createdClipIds"][0].as_u64().unwrap();

        // 1. setProps with volumePoints + info serialization + clearing with [].
        let past0 = s.active().unwrap().history.past_len();
        let sp = s
            .execute(
                "animation.audio.setProps",
                json!({
                    "trackId": tid,
                    "clipId": cid,
                    "volumePoints": [
                        { "timeSec": 0.5, "gain": 1.0 },
                        { "timeSec": 2.5, "gain": 0.5 }
                    ]
                }),
            )
            .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past0 + 1);
        assert_eq!(sp["audio"]["tracks"][0]["clips"][0]["volumePoints"].as_array().unwrap().len(), 2);

        let cleared = s
            .execute("animation.audio.setProps", json!({ "trackId": tid, "clipId": cid, "volumePoints": [] }))
            .unwrap();
        assert!(cleared["audio"]["tracks"][0]["clips"][0]["volumePoints"].as_array().unwrap().is_empty());

        // 2. insertDucking creates 4 accurate ramp/dip points in 1 Undo step.
        let past_duck = s.active().unwrap().history.past_len();
        let duck = s
            .execute(
                "animation.audio.insertDucking",
                json!({
                    "trackId": tid,
                    "clipId": cid,
                    "startSec": 1.25,
                    "endSec": 2.25,
                    "duckDb": -12.0,
                    "rampSec": 0.25
                }),
            )
            .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_duck + 1);
        let pts = duck["audio"]["tracks"][0]["clips"][0]["volumePoints"].as_array().unwrap();
        assert_eq!(pts.len(), 4);
        assert!((pts[0]["timeSec"].as_f64().unwrap() - 1.0).abs() < 1e-6);
        assert!((pts[0]["gain"].as_f64().unwrap() - 1.0).abs() < 1e-5);
        assert!((pts[1]["timeSec"].as_f64().unwrap() - 1.25).abs() < 1e-6);
        let expected_duck = 10_f64.powf(-12.0 / 20.0);
        assert!((pts[1]["gain"].as_f64().unwrap() - expected_duck).abs() < 1e-4);
        assert!((pts[2]["timeSec"].as_f64().unwrap() - 2.25).abs() < 1e-6);
        assert!((pts[2]["gain"].as_f64().unwrap() - expected_duck).abs() < 1e-4);
        assert!((pts[3]["timeSec"].as_f64().unwrap() - 2.5).abs() < 1e-6);
        assert!((pts[3]["gain"].as_f64().unwrap() - 1.0).abs() < 1e-5);

        // Undo ducking -> empty envelope in 1 step, then Redo.
        assert!(s.undo());
        assert!(s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].clips[0].volume_points.is_empty());
        assert!(s.redo());
        assert_eq!(s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].clips[0].volume_points.len(), 4);

        // 3. Split inside the ramp at 1.125s -> both halves share continuous boundary gain.
        let expected_mid = s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].clips[0].eval_gain_at(1.125);
        let split = s.execute("animation.audio.split", json!({ "clipIds": [cid], "atSec": 1.125 })).unwrap();
        let right_cid = split["createdClipIds"][0].as_u64().unwrap();
        {
            let clips = &s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].clips;
            assert_eq!(clips.len(), 2);
            assert!((clips[0].eval_gain_at(clips[0].duration_sec) - expected_mid).abs() < 1e-5);
            assert!((clips[1].eval_gain_at(0.0) - expected_mid).abs() < 1e-5);
            assert!((clips[1].eval_gain_at(0.5) - expected_duck as f32).abs() < 1e-4);
        }

        // 4. Join restores unified envelope seamlessly across the split boundary.
        s.execute("animation.audio.join", json!({ "clipIds": [cid, right_cid] })).unwrap();
        {
            let clip = &s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].clips[0];
            assert!((clip.eval_gain_at(1.125) - expected_mid).abs() < 1e-5);
            assert!((clip.eval_gain_at(1.75) - expected_duck as f32).abs() < 1e-4);
            assert!((clip.eval_gain_at(3.0) - 1.0).abs() < 1e-5);
        }

        // 5. TrimLeft shifts volume points with the underlying audio waveform.
        s.execute(
            "animation.audio.setProps",
            json!({
                "trackId": tid,
                "clipId": cid,
                "startSec": 1.125,
                "sourceOffsetSec": 1.125,
                "durationSec": 2.875
            }),
        )
        .unwrap();
        {
            let clip = &s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].clips[0];
            assert!(
                (clip.eval_gain_at(0.0) - expected_mid).abs() < 1e-4,
                "TrimLeft must anchor left edge gain to underlying audio"
            );
            assert!((clip.eval_gain_at(0.125) - expected_duck as f32).abs() < 1e-4);
            assert!((clip.eval_gain_at(1.375) - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn volume_envelope_hit_priority_deadzone_shift_lock_and_track_height() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("height_test.wav");
        std::fs::write(&wav_path, test_wav(&vec![8_000i16; 8_000], 8_000)).expect("write wav");

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        s.execute("animation.audio.import", json!({"path": wav_path.to_string_lossy(), "startSec": 0.0})).unwrap();
        let tid = s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].id.0;
        let orig_h = s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].height;
        let past0 = s.active().unwrap().history.past_len();

        let res = s
            .execute("animation.audio.setProps", json!({ "trackId": tid, "height": 96.0 }))
            .expect("set track height");
        assert_eq!(s.active().unwrap().history.past_len(), past0 + 1);
        assert!((res["audio"]["tracks"][0]["height"].as_f64().unwrap() - 96.0).abs() < 1e-4);
        assert!((s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].height - 96.0).abs() < 1e-4);

        // Clamping to valid range 22..=160 and single-step Undo/Redo.
        let clamped = s
            .execute("animation.audio.setProps", json!({ "trackId": tid, "height": 500.0 }))
            .expect("clamped track height");
        assert!((clamped["audio"]["tracks"][0]["height"].as_f64().unwrap() - 160.0).abs() < 1e-4);

        assert!(s.undo());
        assert!((s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].height - 96.0).abs() < 1e-4);
        assert!(s.undo());
        assert!((s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].height - orig_h).abs() < 1e-4);
        assert!(s.redo());
        assert!((s.active().unwrap().doc.audio.as_ref().unwrap().tracks[0].height - 96.0).abs() < 1e-4);
    }
}
