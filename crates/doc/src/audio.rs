//! Monophonic PCM audio track stored with a [`crate::Document`] for 2D animation timing and
//! audio scrubbing.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

/// Longest audio track a document may hold (10 minutes at 48 kHz).
pub const MAX_AUDIO_FRAMES: usize = 600 * 48_000;
/// Highest supported sample rate in Hz.
pub const MAX_SAMPLE_RATE: u32 = 384_000;
/// Precomputed waveform peak buckets per second (`0..=255`).
pub const PEAKS_PER_SECOND: u32 = 200;

/// Embedded mono 16-bit PCM audio track with precomputed waveform peaks.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioTrack {
    pub name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub volume: f32,
    pub muted: bool,
    /// Mono 16-bit signed little-endian PCM bytes (`Arc<Vec<u8>>` for O(1) clones and `.pcraft` deduplication).
    pub pcm_i16_le: Arc<Vec<u8>>,
    /// Precomputed absolute amplitude peaks (`0..=255`) at [`PEAKS_PER_SECOND`] buckets/sec.
    pub peaks: Arc<Vec<u8>>,
}

impl AudioTrack {
    /// Builds an [`AudioTrack`] from normalized mono `f32` samples in `-1.0..=1.0`.
    pub fn from_f32_samples(name: impl Into<String>, samples: &[f32], sample_rate: u32, channels: u16) -> Result<Self, String> {
        if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
            return Err(format!("invalid audio sample rate {sample_rate} Hz (expected 1..={MAX_SAMPLE_RATE})"));
        }
        if channels == 0 {
            return Err("audio channel count must be at least 1".into());
        }
        if samples.is_empty() {
            return Err("audio track contains no samples".into());
        }
        if samples.len() > MAX_AUDIO_FRAMES {
            return Err(format!("audio exceeds maximum length of {MAX_AUDIO_FRAMES} samples"));
        }
        let mut pcm = Vec::with_capacity(samples.len().saturating_mul(2));
        for &s in samples {
            let clean = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            let q = (clean * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
            pcm.extend_from_slice(&q.to_le_bytes());
        }
        let arc_pcm = Arc::new(pcm);
        let peaks = Arc::new(compute_peaks(&arc_pcm, sample_rate));
        Ok(Self {
            name: name.into(),
            sample_rate,
            channels,
            volume: 1.0,
            muted: false,
            pcm_i16_le: arc_pcm,
            peaks,
        })
    }

    /// Reconstructs an [`AudioTrack`] from stored 16-bit little-endian mono PCM bytes.
    pub fn from_pcm_i16_le(
        name: String,
        sample_rate: u32,
        channels: u16,
        volume: f32,
        muted: bool,
        pcm_i16_le: Arc<Vec<u8>>,
    ) -> Result<Self, String> {
        if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
            return Err(format!("invalid audio sample rate {sample_rate} Hz"));
        }
        if channels == 0 {
            return Err("audio channel count must be at least 1".into());
        }
        if pcm_i16_le.is_empty() || !pcm_i16_le.len().is_multiple_of(2) {
            return Err("corrupt 16-bit PCM audio payload".into());
        }
        let sample_count = pcm_i16_le.len() / 2;
        if sample_count > MAX_AUDIO_FRAMES {
            return Err(format!("audio payload exceeds {MAX_AUDIO_FRAMES} samples"));
        }
        let vol = if volume.is_finite() { volume.clamp(0.0, 2.0) } else { 1.0 };
        let peaks = Arc::new(compute_peaks(&pcm_i16_le, sample_rate));
        Ok(Self { name, sample_rate, channels, volume: vol, muted, pcm_i16_le, peaks })
    }

    /// Total number of mono samples in the track.
    pub fn sample_count(&self) -> usize {
        self.pcm_i16_le.len() / 2
    }

    /// Duration of the track in seconds.
    pub fn duration_seconds(&self) -> f64 {
        self.sample_count() as f64 / f64::from(self.sample_rate.max(1))
    }

    /// Maximum normalized amplitude (`0.0..=1.0`) across the time interval `[t0, t1)` in seconds.
    pub fn peak_for_time_range(&self, t0: f64, t1: f64) -> f32 {
        if !t0.is_finite() || !t1.is_finite() || t1 <= t0 || self.peaks.is_empty() {
            return 0.0;
        }
        let dur = self.duration_seconds();
        if t1 <= 0.0 || t0 >= dur {
            return 0.0;
        }
        let rate = f64::from(PEAKS_PER_SECOND);
        let lo = (t0.max(0.0) * rate).floor() as usize;
        let hi = ((t1.min(dur) * rate).ceil() as usize).max(lo + 1).min(self.peaks.len());
        let Some(slice) = self.peaks.get(lo..hi) else {
            return 0.0;
        };
        let max_u8 = slice.iter().copied().max().unwrap_or(0);
        f32::from(max_u8) / 255.0
    }

    /// Extracts a 16-bit mono RIFF/WAVE slice starting at `start_sec` for `duration_sec`, applying
    /// `self.volume` and a linear `fade_ms` envelope at both ends to prevent speaker clicks.
    /// When `start_sec < 0.0` (positive `audio_offset`), leading silence is padded so timing aligns.
    pub fn extract_wav_slice(&self, start_sec: f64, duration_sec: f64, fade_ms: f32) -> Option<Vec<u8>> {
        if self.muted || !self.volume.is_finite() || self.volume <= 0.0001 {
            return None;
        }
        if !start_sec.is_finite() || !duration_sec.is_finite() || duration_sec <= 0.0 {
            return None;
        }
        let rate = f64::from(self.sample_rate.max(1));
        let start_idx = (start_sec * rate).round() as i64;
        let total_req = ((duration_sec * rate).round() as usize).clamp(1, MAX_AUDIO_FRAMES);
        let end_idx = start_idx.saturating_add(i64::try_from(total_req).ok()?);
        let total_samples = i64::try_from(self.sample_count()).ok()?;
        if end_idx <= 0 || start_idx >= total_samples {
            return None;
        }

        let leading_silence = usize::try_from((-start_idx).max(0)).unwrap_or(0).min(total_req);
        let src_start = usize::try_from(start_idx.max(0)).ok()?;
        let src_end = usize::try_from(end_idx.min(total_samples)).ok()?;
        let available = src_end.saturating_sub(src_start);
        let out_count = leading_silence.saturating_add(available).min(total_req);
        if out_count == 0 {
            return None;
        }

        let fade_samples = if fade_ms.is_finite() && fade_ms > 0.0 {
            ((fade_ms.clamp(0.0, 50.0) / 1000.0) * self.sample_rate as f32).round() as usize
        } else {
            0
        }
        .min(out_count / 2);

        let vol = f64::from(self.volume.clamp(0.0, 2.0));
        let data_bytes = u32::try_from(out_count.checked_mul(2)?).ok()?;
        let mut out = Vec::with_capacity(44usize.saturating_add(data_bytes as usize));
        write_wav_header(&mut out, self.sample_rate, data_bytes);

        for i in 0..out_count {
            let raw_sample = if i < leading_silence {
                0i16
            } else {
                let src_idx = src_start + (i - leading_silence);
                read_i16_le(&self.pcm_i16_le, src_idx).unwrap_or(0)
            };
            let fade_in = if fade_samples > 0 && i < fade_samples {
                i as f64 / fade_samples as f64
            } else {
                1.0
            };
            let fade_out = if fade_samples > 0 && i >= out_count - fade_samples {
                (out_count - 1 - i) as f64 / fade_samples as f64
            } else {
                1.0
            };
            let scaled = (f64::from(raw_sample) * vol * fade_in.min(fade_out)).round().clamp(-32_768.0, 32_767.0) as i16;
            out.extend_from_slice(&scaled.to_le_bytes());
        }
        Some(out)
    }

    /// Stable hash representing the track's buffer identity, playback parameters, and mute flag.
    pub fn identity_hash(&self) -> u64 {
        let mut h = DefaultHasher::new();
        (Arc::as_ptr(&self.pcm_i16_le) as usize).hash(&mut h);
        self.pcm_i16_le.len().hash(&mut h);
        self.sample_rate.hash(&mut h);
        self.volume.to_bits().hash(&mut h);
        self.muted.hash(&mut h);
        h.finish()
    }
}

fn read_i16_le(pcm: &[u8], sample_idx: usize) -> Option<i16> {
    let off = sample_idx.checked_mul(2)?;
    let b = pcm.get(off..off.checked_add(2)?)?;
    Some(i16::from_le_bytes([b.first().copied()?, b.get(1).copied()?]))
}

fn compute_peaks(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
    let samples = pcm.len() / 2;
    if samples == 0 || sample_rate == 0 {
        return Vec::new();
    }
    let step = (sample_rate / PEAKS_PER_SECOND).max(1) as usize;
    let bucket_count = samples.div_ceil(step);
    let mut peaks = Vec::with_capacity(bucket_count);
    for b in 0..bucket_count {
        let lo = b * step;
        let hi = (lo + step).min(samples);
        let mut max_abs = 0i32;
        for idx in lo..hi {
            if let Some(v) = read_i16_le(pcm, idx) {
                let a = i32::from(v).abs().min(32_767);
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
        let q = ((max_abs * 255) / 32_767).clamp(0, 255) as u8;
        peaks.push(q);
    }
    peaks
}

fn write_wav_header(out: &mut Vec<u8>, sample_rate: u32, data_bytes: u32) {
    let byte_rate = sample_rate.saturating_mul(2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&36u32.saturating_add(data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // Block align
    out.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_f32_samples_computes_peaks_and_validates() {
        let mut samples = vec![0.0f32; 4000];
        for s in samples.iter_mut().take(2000).skip(1000) {
            *s = 0.5;
        }
        let track = AudioTrack::from_f32_samples("voice.wav", &samples, 8000, 1).expect("valid track");
        assert_eq!(track.sample_count(), 4000);
        assert!((track.duration_seconds() - 0.5).abs() < 1e-6);
        assert!(track.peak_for_time_range(0.0, 0.1) < 0.02);
        assert!((track.peak_for_time_range(0.15, 0.22) - 0.5).abs() < 0.03);
        assert_eq!(track.peak_for_time_range(2.0, 3.0), 0.0);

        assert!(AudioTrack::from_f32_samples("bad", &[], 8000, 1).is_err());
        assert!(AudioTrack::from_f32_samples("bad", &[0.0], 0, 1).is_err());
        assert!(AudioTrack::from_f32_samples("bad", &[0.0], 8000, 0).is_err());
    }

    #[test]
    fn extract_wav_slice_applies_click_free_fade_and_leading_silence() {
        let samples = vec![1.0f32; 800]; // 0.1s at 8000 Hz
        let mut track = AudioTrack::from_f32_samples("tone.wav", &samples, 8000, 1).expect("track");

        // Negative start pads leading silence.
        let wav = track.extract_wav_slice(-0.025, 0.075, 4.0).expect("wav slice");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let pcm = &wav[44..];
        assert_eq!(pcm.len(), 600 * 2);
        // First 200 samples (0.025s) are silent.
        assert_eq!(i16::from_le_bytes([pcm[0], pcm[1]]), 0);
        // Very last sample faded out to 0.
        let last = i16::from_le_bytes([pcm[pcm.len() - 2], pcm[pcm.len() - 1]]);
        assert_eq!(last, 0);

        track.muted = true;
        assert!(track.extract_wav_slice(0.0, 0.05, 4.0).is_none());
    }
}
