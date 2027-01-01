//! Streaming stereo audio mixdown for Playblast export with headroom, soft-knee limiting,
//! constant-power (-3 dB) panning, and zero-drift cumulative fractional-FPS sample timing.

use std::io::Write;
use std::path::Path;

use photocraft_doc::{AudioAsset, AudioClip, AudioTimeline};

use crate::jobs::JobCtx;
use crate::{EngineError, Result};

const MIX_HEADROOM_GAIN: f32 = 0.891_250_9; // -1 dB headroom
const LIMITER_THRESHOLD: f32 = 0.85;
const LIMITER_KNEE: f32 = 0.14; // ceiling ~0.99
const MIX_CHUNK_FRAMES: usize = 4096;

/// Converts a floating-point timeline FPS into an exact rational `(num, den)` pair so
/// fractional broadcast rates (`23.976`, `29.97`, `59.94`) keep sample-accurate sync.
pub fn rational_fps(fps: f32) -> (u32, u32) {
    if !fps.is_finite() || fps <= 0.0 {
        return (24, 1);
    }
    if (fps - 23.976).abs() < 0.01 || (fps - (24_000.0 / 1001.0)).abs() < 0.01 {
        return (24_000, 1001);
    }
    if (fps - 29.97).abs() < 0.01 || (fps - (30_000.0 / 1001.0)).abs() < 0.01 {
        return (30_000, 1001);
    }
    if (fps - 59.94).abs() < 0.01 || (fps - (60_000.0 / 1001.0)).abs() < 0.01 {
        return (60_000, 1001);
    }
    let rounded = fps.round();
    if (fps - rounded).abs() < 1e-4 {
        return (rounded.clamp(1.0, 1000.0) as u32, 1);
    }
    let scaled = (f64::from(fps) * 1000.0).round().clamp(1.0, 1_000_000.0) as u32;
    (scaled, 1000)
}

/// Computes `round(frame * sample_rate * fps_den / fps_num)` using `u128` arithmetic so
/// cumulative audio boundaries stay drift-free across arbitrary scene lengths.
pub fn cumulative_sample_at_frame(frame: usize, sample_rate: u32, fps_num: u32, fps_den: u32) -> u64 {
    let den = u128::from(fps_num.max(1));
    let num = (frame as u128)
        .saturating_mul(u128::from(sample_rate))
        .saturating_mul(u128::from(fps_den));
    let rounded = (num.saturating_mul(2).saturating_add(den)) / (den.saturating_mul(2));
    u64::try_from(rounded).unwrap_or(u64::MAX)
}

/// Applies `-1 dB` headroom and a smooth `tanh` soft-knee limiter above `0.85`.
pub fn soft_limit_sample(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let v = x * MIX_HEADROOM_GAIN;
    let a = v.abs();
    if a <= LIMITER_THRESHOLD {
        v
    } else {
        v.signum() * (LIMITER_THRESHOLD + LIMITER_KNEE * ((a - LIMITER_THRESHOLD) / LIMITER_KNEE).tanh())
    }
}

/// Constant-power (`-3 dB` center) stereo pan law.
pub fn stereo_pan_gains(pan: f32) -> (f32, f32) {
    let p = if pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 };
    let angle = (p + 1.0) * 0.5 * std::f32::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

pub fn has_audible_overlap(audio: &AudioTimeline, start_sec: f64, end_sec: f64) -> bool {
    for track in &audio.tracks {
        if !audio.track_is_audible(track) {
            continue;
        }
        for clip in &track.clips {
            if clip.timeline_end_sec() > start_sec
                && clip.timeline_start_sec < end_sec
                && audio.assets.contains_key(&clip.asset_id)
            {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn accumulate_clip_chunk(
    asset: &AudioAsset,
    clip: &AudioClip,
    track_vol: f32,
    pan_l: f32,
    pan_r: f32,
    chunk_start_sec: f64,
    out_rate: f64,
    chunk_frames: usize,
    mix_l: &mut [f32],
    mix_r: &mut [f32],
) {
    let asset_dur = asset.duration_seconds();
    if asset_dur <= 0.0 || asset.frame_count() == 0 {
        return;
    }
    let chunk_end_sec = chunk_start_sec + chunk_frames as f64 / out_rate;
    let ov_start = chunk_start_sec.max(clip.timeline_start_sec);
    let ov_end = chunk_end_sec.min(clip.timeline_end_sec());
    if ov_end <= ov_start {
        return;
    }
    let i_start = (((ov_start - chunk_start_sec) * out_rate).floor().max(0.0) as usize).min(chunk_frames);
    let i_end = (((ov_end - chunk_start_sec) * out_rate).ceil().max(0.0) as usize).min(chunk_frames);
    let asset_rate = f64::from(asset.sample_rate.max(1));
    let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
    let src_off = clip.source_offset_sec.clamp(0.0, asset_dur);

    for i in i_start..i_end {
        let t = chunk_start_sec + i as f64 / out_rate;
        let local_sec = t - clip.timeline_start_sec;
        if local_sec < 0.0 || local_sec >= clip.duration_sec {
            continue;
        }
        let src_sec = (src_off + local_sec * rate).clamp(0.0, asset_dur);
        let (sl, sr) = asset.sample_interpolated_stereo(src_sec * asset_rate);
        let env = clip.fade_envelope(local_sec) as f32;
        let g = clip.eval_gain_at(local_sec) * track_vol * env;
        if let Some(slot_l) = mix_l.get_mut(i) {
            *slot_l += sl * g * pan_l;
        }
        if let Some(slot_r) = mix_r.get_mut(i) {
            *slot_r += sr * g * pan_r;
        }
    }
}

fn mix_chunk_stereo(
    audio: &AudioTimeline,
    chunk_start_sec: f64,
    out_rate: f64,
    chunk_frames: usize,
    mix_l: &mut [f32],
    mix_r: &mut [f32],
) {
    for slot in mix_l.iter_mut().take(chunk_frames) {
        *slot = 0.0;
    }
    for slot in mix_r.iter_mut().take(chunk_frames) {
        *slot = 0.0;
    }
    let chunk_end_sec = chunk_start_sec + chunk_frames as f64 / out_rate;
    for track in &audio.tracks {
        if !audio.track_is_audible(track) {
            continue;
        }
        let (pan_l, pan_r) = stereo_pan_gains(track.pan);
        let tr_vol = if track.volume.is_finite() { track.volume.clamp(0.0, 2.0) } else { 1.0 };
        for clip in &track.clips {
            if clip.timeline_end_sec() <= chunk_start_sec || clip.timeline_start_sec >= chunk_end_sec {
                continue;
            }
            let Some(asset) = audio.assets.get(&clip.asset_id) else {
                continue;
            };
            accumulate_clip_chunk(
                asset,
                clip,
                tr_vol,
                pan_l,
                pan_r,
                chunk_start_sec,
                out_rate,
                chunk_frames,
                mix_l,
                mix_r,
            );
        }
    }
}

fn write_stereo_wav_header<W: Write>(w: &mut W, sample_rate: u32, data_bytes: u32) -> std::io::Result<()> {
    let byte_rate = sample_rate.saturating_mul(4);
    let mut hdr = [0u8; 44];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&36u32.saturating_add(data_bytes).to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&1u16.to_le_bytes());
    hdr[22..24].copy_from_slice(&2u16.to_le_bytes());
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&4u16.to_le_bytes());
    hdr[34..36].copy_from_slice(&16u16.to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    w.write_all(&hdr)
}

fn quantize_to_i16(s: f32) -> i16 {
    (soft_limit_sample(s) * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16
}

/// Mixes audible tracks across `from..=to` (inclusive) into a stereo 16-bit PCM WAV file at
/// `wav_path`. Returns `Ok(false)` when no audible audio overlaps the range.
pub fn write_mixed_wav_to_path(
    audio: &AudioTimeline,
    from: usize,
    to: usize,
    fps_num: u32,
    fps_den: u32,
    wav_path: &Path,
    ctx: &JobCtx,
) -> Result<bool> {
    let sr = audio.output_sample_rate();
    let start_sample = cumulative_sample_at_frame(from, sr, fps_num, fps_den);
    let end_sample = cumulative_sample_at_frame(to.saturating_add(1), sr, fps_num, fps_den);
    let total_frames = end_sample.saturating_sub(start_sample);
    if total_frames == 0 {
        return Ok(false);
    }
    let out_rate = f64::from(sr.max(1));
    let start_sec = start_sample as f64 / out_rate;
    let end_sec = end_sample as f64 / out_rate;
    if !has_audible_overlap(audio, start_sec, end_sec) {
        return Ok(false);
    }
    let total_usize = usize::try_from(total_frames).map_err(|_| EngineError::Other("audio export range too large".into()))?;
    let data_bytes = total_frames
        .checked_mul(4)
        .and_then(|b| u32::try_from(b).ok())
        .ok_or_else(|| EngineError::Other("mixed WAV exceeds 4 GiB RIFF limit".into()))?;

    let res = stream_wav_chunks(audio, sr, start_sample, total_usize, data_bytes, wav_path, ctx);
    if res.is_err() {
        let _ = std::fs::remove_file(wav_path);
    }
    res.map(|()| true)
}

fn stream_wav_chunks(
    audio: &AudioTimeline,
    sr: u32,
    start_sample: u64,
    total_frames: usize,
    data_bytes: u32,
    wav_path: &Path,
    ctx: &JobCtx,
) -> Result<()> {
    let file = std::fs::File::create(wav_path).map_err(|e| EngineError::Other(format!("create WAV `{}`: {e}", wav_path.display())))?;
    let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);
    write_stereo_wav_header(&mut writer, sr, data_bytes).map_err(|e| EngineError::Other(format!("write WAV header: {e}")))?;

    let out_rate = f64::from(sr.max(1));
    let mut mix_l = vec![0.0f32; MIX_CHUNK_FRAMES];
    let mut mix_r = vec![0.0f32; MIX_CHUNK_FRAMES];
    let mut pcm_bytes = Vec::with_capacity(MIX_CHUNK_FRAMES * 4);
    let mut done = 0usize;

    while done < total_frames {
        ctx.check()?;
        let chunk = (total_frames - done).min(MIX_CHUNK_FRAMES);
        let chunk_start_sec = (start_sample + done as u64) as f64 / out_rate;
        mix_chunk_stereo(audio, chunk_start_sec, out_rate, chunk, &mut mix_l, &mut mix_r);
        pcm_bytes.clear();
        for i in 0..chunk {
            let l = quantize_to_i16(mix_l.get(i).copied().unwrap_or(0.0));
            let r = quantize_to_i16(mix_r.get(i).copied().unwrap_or(0.0));
            pcm_bytes.extend_from_slice(&l.to_le_bytes());
            pcm_bytes.extend_from_slice(&r.to_le_bytes());
        }
        writer.write_all(&pcm_bytes).map_err(|e| EngineError::Other(format!("write WAV data: {e}")))?;
        done += chunk;
        ctx.progress(0.08 * (done as f32 / total_frames.max(1) as f32), "Mixing audio...");
    }
    writer.flush().map_err(|e| EngineError::Other(format!("flush WAV: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use photocraft_doc::VolumePoint;

    use super::*;

    #[test]
    fn playblast_audio_mix_applies_clip_volume_envelope() {
        let sr = 8_000u32;
        let samples = vec![0.6f32; sr as usize]; // 1.0s constant signal @ 8 kHz
        let mut audio = AudioTimeline::from_f32_samples("duck.wav", &samples, sr, 1).expect("audio");
        audio.tracks[0].clips[0].volume_points = vec![
            VolumePoint { time_sec: 0.25, gain: 1.0 },
            VolumePoint { time_sec: 0.30, gain: 0.0 },
            VolumePoint { time_sec: 0.65, gain: 0.0 },
            VolumePoint { time_sec: 0.70, gain: 1.0 },
        ];

        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("mix.wav");
        let ctx = JobCtx::new();
        let wrote = write_mixed_wav_to_path(&audio, 0, 23, 24, 1, &wav_path, &ctx).expect("write wav");
        assert!(wrote);

        let bytes = std::fs::read(&wav_path).expect("read wav");
        assert!(bytes.len() > 44);
        let pcm = &bytes[44..];
        let sample_at_sec = |sec: f64| -> i16 {
            let frame = (sec * f64::from(sr)).round() as usize;
            let off = frame * 4;
            i16::from_le_bytes([pcm[off], pcm[off + 1]])
        };

        let full_before = sample_at_sec(0.10);
        let muted_dip = sample_at_sec(0.50);
        let full_after = sample_at_sec(0.85);

        assert!(full_before > 8_000, "expected full-level sample before dip, got {full_before}");
        assert_eq!(muted_dip, 0, "expected muted (0.0) duck dip to produce silence, got {muted_dip}");
        assert!(full_after > 8_000, "expected full-level sample after dip, got {full_after}");
    }
}
