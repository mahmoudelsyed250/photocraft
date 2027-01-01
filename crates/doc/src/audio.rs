//! Multi-track PCM audio model stored with a [`crate::Document`] for 2D animation timing,
//! waveform display, and click-free audio scrubbing.
//!
//! Decoded PCM is stored once as interleaved 16-bit signed integer samples inside
//! [`Arc<AudioAsset>`](AudioAsset) and referenced by [`AudioClip`]s via [`AudioAssetId`].
//! All clip timing (`timeline_start_sec`, `source_offset_sec`, `duration_sec`) is stored strictly
//! in real seconds (`f64`) so FPS changes never shift or silence audio.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, RwLock};

use serde::{Deserialize, Serialize};

/// Maximum uncompressed 16-bit PCM payload size per asset (512 MiB).
pub const MAX_AUDIO_PCM_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of `i16` samples across all channels in a single [`AudioAsset`] (256M samples).
pub const MAX_AUDIO_SAMPLES: usize = MAX_AUDIO_PCM_BYTES / 2;
/// Alias retained for format/codec callers bounding decoded audio lengths.
pub const MAX_AUDIO_FRAMES: usize = MAX_AUDIO_SAMPLES;
/// Highest supported sample rate in Hz.
pub const MAX_SAMPLE_RATE: u32 = 384_000;
/// Maximum supported channel count per asset.
pub const MAX_AUDIO_CHANNELS: u16 = 8;
/// Default legacy peak bucket rate per second.
pub const PEAKS_PER_SECOND: u32 = 200;
/// Multi-resolution peak pyramid bin sizes (in source frames per bin).
pub const PEAK_PYRAMID_BIN_SIZES: [usize; 3] = [64, 512, 4096];
/// Maximum number of volume envelope control points stored on a single [`AudioClip`].
pub const MAX_VOLUME_POINTS: usize = 512;

const SYNC_PEAK_BUILD_LIMIT_FRAMES: usize = 240_000;
const PEAK_CHUNK_FRAMES: usize = 65_536;

static NEXT_AUDIO_ENTITY_ID: AtomicU64 = AtomicU64::new(1);

fn fresh_u64() -> u64 {
    NEXT_AUDIO_ENTITY_ID.fetch_add(1, Ordering::Relaxed).max(1)
}

/// Unique identifier for an [`AudioAsset`] inside an [`AudioTimeline`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AudioAssetId(pub u64);

impl AudioAssetId {
    pub fn fresh() -> Self {
        Self(fresh_u64())
    }
}

/// Unique identifier for an [`AudioTrack`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AudioTrackId(pub u64);

impl AudioTrackId {
    pub fn fresh() -> Self {
        Self(fresh_u64())
    }
}

/// Unique identifier for an [`AudioClip`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AudioClipId(pub u64);

impl AudioClipId {
    pub fn fresh() -> Self {
        Self(fresh_u64())
    }
}

/// Unique identifier for an [`AudioMarker`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AudioMarkerId(pub u64);

impl AudioMarkerId {
    pub fn fresh() -> Self {
        Self(fresh_u64())
    }
}

/// Fade envelope curve applied to clip fade-in and fade-out regions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FadeCurve {
    #[default]
    Linear,
    EqualPower,
    Exponential,
}

impl FadeCurve {
    pub fn eval(self, t: f64) -> f64 {
        let u = if t.is_finite() { t.clamp(0.0, 1.0) } else { 1.0 };
        match self {
            Self::Linear => u,
            Self::EqualPower => (u * std::f64::consts::FRAC_PI_2).sin(),
            Self::Exponential => u * u,
        }
    }
}

/// Semantic category for an [`AudioMarker`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AudioMarkerKind {
    #[default]
    Beat,
    Dialogue,
    Cue,
    Note,
}

/// Quantized bipolar peak bucket (`-127..=127`) for accurate waveform rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PeakBin {
    pub min: i8,
    pub max: i8,
}

impl PeakBin {
    /// Maximum normalized absolute amplitude (`0.0..=1.0`).
    pub fn amplitude(self) -> f32 {
        let lo = i32::from(self.min).abs();
        let hi = i32::from(self.max).abs();
        (lo.max(hi) as f32 / 127.0).clamp(0.0, 1.0)
    }

    /// Normalized `(min, max)` pair in `-1.0..=1.0`.
    pub fn range_f32(self) -> (f32, f32) {
        (
            (f32::from(self.min) / 127.0).clamp(-1.0, 1.0),
            (f32::from(self.max) / 127.0).clamp(-1.0, 1.0),
        )
    }
}

/// Multi-resolution waveform peak cache (`64 / 512 / 4096` frames/bin) built progressively.
#[derive(Debug)]
pub struct PeakPyramid {
    levels: RwLock<[Vec<PeakBin>; 3]>,
    completed_frames: AtomicUsize,
    total_frames: usize,
}

impl PeakPyramid {
    pub fn new(total_frames: usize) -> Self {
        let cap0 = total_frames.div_ceil(PEAK_PYRAMID_BIN_SIZES[0]);
        let cap1 = total_frames.div_ceil(PEAK_PYRAMID_BIN_SIZES[1]);
        let cap2 = total_frames.div_ceil(PEAK_PYRAMID_BIN_SIZES[2]);
        Self {
            levels: RwLock::new([
                Vec::with_capacity(cap0),
                Vec::with_capacity(cap1),
                Vec::with_capacity(cap2),
            ]),
            completed_frames: AtomicUsize::new(0),
            total_frames,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.completed_frames.load(Ordering::Acquire) >= self.total_frames
    }

    pub fn progress(&self) -> f32 {
        if self.total_frames == 0 {
            return 1.0;
        }
        (self.completed_frames.load(Ordering::Acquire) as f32 / self.total_frames as f32).clamp(0.0, 1.0)
    }

    /// Computes up to `chunk_frames` of all three pyramid resolutions, returning `true` when done.
    pub fn compute_chunk(&self, pcm_i16: &[i16], channels: u16, chunk_frames: usize) -> bool {
        let ch = usize::from(channels.max(1));
        let total = (pcm_i16.len() / ch).min(self.total_frames);
        let cur = self.completed_frames.load(Ordering::Acquire);
        if cur >= total {
            self.completed_frames.store(self.total_frames, Ordering::Release);
            return true;
        }
        let target = cur.saturating_add(chunk_frames.max(PEAK_PYRAMID_BIN_SIZES[2])).min(total);
        // Align non-final chunks to the coarsest bin boundary so partial bins never split.
        let end = if target < total {
            let step = PEAK_PYRAMID_BIN_SIZES[2];
            ((target / step) * step).max(cur)
        } else {
            total
        };
        if end <= cur {
            return end >= total;
        }

        let mut lvl0_chunk = Vec::new();
        let mut lvl1_chunk = Vec::new();
        let mut lvl2_chunk = Vec::new();
        compute_level_range(pcm_i16, ch, cur, end, PEAK_PYRAMID_BIN_SIZES[0], &mut lvl0_chunk);
        compute_level_range(pcm_i16, ch, cur, end, PEAK_PYRAMID_BIN_SIZES[1], &mut lvl1_chunk);
        compute_level_range(pcm_i16, ch, cur, end, PEAK_PYRAMID_BIN_SIZES[2], &mut lvl2_chunk);

        let mut guard = self.levels.write().unwrap_or_else(PoisonError::into_inner);
        guard[0].extend_from_slice(&lvl0_chunk);
        guard[1].extend_from_slice(&lvl1_chunk);
        guard[2].extend_from_slice(&lvl2_chunk);
        drop(guard);

        let stored = if end >= total { self.total_frames } else { end };
        self.completed_frames.store(stored, Ordering::Release);
        stored >= self.total_frames
    }

    /// Queries normalized `(min, max)` in `-1.0..=1.0` across `[t0, t1)` seconds.
    pub fn query_min_max(&self, pcm_i16: &[i16], channels: u16, sample_rate: u32, t0: f64, t1: f64) -> (f32, f32) {
        if !t0.is_finite() || !t1.is_finite() || t1 <= t0 || sample_rate == 0 || self.total_frames == 0 {
            return (0.0, 0.0);
        }
        let ch = usize::from(channels.max(1));
        let total = pcm_i16.len() / ch;
        let rate = f64::from(sample_rate);
        let dur = total as f64 / rate;
        if t1 <= 0.0 || t0 >= dur {
            return (0.0, 0.0);
        }
        let f0 = ((t0.max(0.0) * rate).floor() as usize).min(total);
        let f1 = ((t1.min(dur) * rate).ceil() as usize).max(f0 + 1).min(total);
        let span = f1.saturating_sub(f0);

        let level_idx = select_pyramid_level(span);
        let bin_size = PEAK_PYRAMID_BIN_SIZES[level_idx];
        let done = self.completed_frames.load(Ordering::Acquire);
        if f1 <= done && span >= bin_size {
            let guard = self.levels.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(res) = query_level_bins(&guard[level_idx], bin_size, f0, f1) {
                return res;
            }
        }
        bounded_strided_min_max(pcm_i16, ch, f0, f1)
    }

    /// Queries `count` consecutive uniform `[start_sec + i * step_sec, start_sec + (i + 1) * step_sec)`
    /// intervals into `out` while holding the pyramid read lock at most once.
    #[allow(clippy::too_many_arguments)]
    pub fn query_min_max_uniform(
        &self,
        pcm_i16: &[i16],
        channels: u16,
        sample_rate: u32,
        start_sec: f64,
        step_sec: f64,
        count: usize,
        out: &mut Vec<(f32, f32)>,
    ) {
        out.clear();
        if count == 0 {
            return;
        }
        out.reserve(count);
        if !start_sec.is_finite() || !step_sec.is_finite() || step_sec <= 0.0 || sample_rate == 0 || self.total_frames == 0 {
            out.resize(count, (0.0, 0.0));
            return;
        }
        let ch = usize::from(channels.max(1));
        let total = pcm_i16.len() / ch;
        let rate = f64::from(sample_rate);
        let dur = total as f64 / rate;
        let done = self.completed_frames.load(Ordering::Acquire);
        let guard = self.levels.read().unwrap_or_else(PoisonError::into_inner);

        for i in 0..count {
            let t0 = start_sec + (i as f64) * step_sec;
            let t1 = start_sec + ((i + 1) as f64) * step_sec;
            if !t0.is_finite() || !t1.is_finite() || t1 <= t0 || t1 <= 0.0 || t0 >= dur {
                out.push((0.0, 0.0));
                continue;
            }
            let f0 = ((t0.max(0.0) * rate).floor() as usize).min(total);
            let f1 = ((t1.min(dur) * rate).ceil() as usize).max(f0 + 1).min(total);
            let span = f1.saturating_sub(f0);
            let level_idx = select_pyramid_level(span);
            let bin_size = PEAK_PYRAMID_BIN_SIZES[level_idx];
            if f1 <= done
                && span >= bin_size
                && let Some(res) = query_level_bins(&guard[level_idx], bin_size, f0, f1)
            {
                out.push(res);
                continue;
            }
            out.push(bounded_strided_min_max(pcm_i16, ch, f0, f1));
        }
    }
}

fn select_pyramid_level(span: usize) -> usize {
    if span >= PEAK_PYRAMID_BIN_SIZES[2] * 2 {
        2
    } else if span >= PEAK_PYRAMID_BIN_SIZES[1] * 2 {
        1
    } else {
        0
    }
}

fn query_level_bins(bins: &[PeakBin], bin_size: usize, f0: usize, f1: usize) -> Option<(f32, f32)> {
    let b0 = f0 / bin_size;
    let b1 = f1.div_ceil(bin_size).min(bins.len());
    let slice = bins.get(b0..b1)?;
    if slice.is_empty() {
        return None;
    }
    let mut min_v = 127i8;
    let mut max_v = -127i8;
    for bin in slice {
        min_v = min_v.min(bin.min);
        max_v = max_v.max(bin.max);
    }
    Some(PeakBin { min: min_v, max: max_v }.range_f32())
}

fn quantize_i16_to_i8(v: i16) -> i8 {
    (i32::from(v) >> 8).clamp(-127, 127) as i8
}

fn compute_level_range(pcm_i16: &[i16], channels: usize, start_frame: usize, end_frame: usize, bin_size: usize, out: &mut Vec<PeakBin>) {
    let mut f = start_frame;
    while f < end_frame {
        let hi = f.saturating_add(bin_size).min(end_frame);
        let mut min_s = i16::MAX;
        let mut max_s = i16::MIN;
        for frame in f..hi {
            let base = frame.saturating_mul(channels);
            if let Some(slice) = pcm_i16.get(base..base + channels) {
                for &s in slice {
                    min_s = min_s.min(s);
                    max_s = max_s.max(s);
                }
            }
        }
        if min_s == i16::MAX {
            out.push(PeakBin::default());
        } else {
            out.push(PeakBin { min: quantize_i16_to_i8(min_s), max: quantize_i16_to_i8(max_s) });
        }
        f = hi;
    }
}

fn bounded_strided_min_max(pcm_i16: &[i16], channels: usize, f0: usize, f1: usize) -> (f32, f32) {
    let span = f1.saturating_sub(f0);
    if span == 0 {
        return (0.0, 0.0);
    }
    let stride = (span / 64).max(1);
    let mut min_v = 1.0f32;
    let mut max_v = -1.0f32;
    let mut any = false;
    let mut f = f0;
    while f < f1 {
        let base = f.saturating_mul(channels);
        if let Some(slice) = pcm_i16.get(base..base + channels) {
            for &s in slice {
                let norm = (f32::from(s) / 32_767.0).clamp(-1.0, 1.0);
                min_v = min_v.min(norm);
                max_v = max_v.max(norm);
                any = true;
            }
        }
        f = f.saturating_add(stride);
    }
    if any { (min_v, max_v) } else { (0.0, 0.0) }
}

type PeakJob = (Arc<Vec<i16>>, u16, Arc<PeakPyramid>);
type PeakQueue = Arc<(Mutex<VecDeque<PeakJob>>, Condvar)>;

#[cfg(not(target_arch = "wasm32"))]
fn enqueue_peak_build(pcm: Arc<Vec<i16>>, channels: u16, pyramid: Arc<PeakPyramid>) {
    static WORKER: OnceLock<PeakQueue> = OnceLock::new();
    let slot = WORKER.get_or_init(|| {
        let q: PeakQueue = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
        let bg = Arc::clone(&q);
        let _ = std::thread::Builder::new().name("pc-audio-peaks".into()).spawn(move || {
            loop {
                let job = {
                    let mut guard = bg.0.lock().unwrap_or_else(PoisonError::into_inner);
                    while guard.is_empty() {
                        guard = bg.1.wait(guard).unwrap_or_else(PoisonError::into_inner);
                    }
                    guard.pop_front()
                };
                if let Some((pcm_ref, ch, pyr)) = job {
                    while !pyr.compute_chunk(&pcm_ref, ch, PEAK_CHUNK_FRAMES) {
                        std::thread::yield_now();
                    }
                }
            }
        });
        q
    });
    let mut guard = slot.0.lock().unwrap_or_else(PoisonError::into_inner);
    guard.push_back((pcm, channels, pyramid));
    slot.1.notify_one();
}

#[cfg(target_arch = "wasm32")]
fn enqueue_peak_build(pcm: Arc<Vec<i16>>, channels: u16, pyramid: Arc<PeakPyramid>) {
    let _ = pyramid.compute_chunk(&pcm, channels, usize::MAX);
}

/// Shared, immutable decoded audio asset stored as interleaved `i16` PCM.
///
/// Multiple [`AudioClip`]s (split, duplicated, or looped) reference the same [`Arc<AudioAsset>`]
/// with zero sample-buffer duplication.
#[derive(Clone, Debug)]
pub struct AudioAsset {
    pub id: AudioAssetId,
    pub name: String,
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved 16-bit signed PCM samples (`len == frame_count * channels`).
    pub pcm_i16: Arc<Vec<i16>>,
    /// Progressive multi-resolution peak cache (excluded from [`PartialEq`]).
    pub peaks: Arc<PeakPyramid>,
}

impl PartialEq for AudioAsset {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.name == other.name
            && self.sample_rate == other.sample_rate
            && self.channels == other.channels
            && self.pcm_i16 == other.pcm_i16
    }
}

impl AudioAsset {
    /// Validates interleaved `i16` PCM and constructs a shared [`AudioAsset`].
    pub fn from_pcm_i16(
        id: AudioAssetId,
        name: impl Into<String>,
        sample_rate: u32,
        channels: u16,
        pcm_i16: Arc<Vec<i16>>,
    ) -> Result<Self, String> {
        if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
            return Err(format!("invalid audio sample rate {sample_rate} Hz (expected 1..={MAX_SAMPLE_RATE})"));
        }
        if channels == 0 || channels > MAX_AUDIO_CHANNELS {
            return Err(format!("invalid audio channel count {channels} (expected 1..={MAX_AUDIO_CHANNELS})"));
        }
        let ch = usize::from(channels);
        if pcm_i16.is_empty() || !pcm_i16.len().is_multiple_of(ch) {
            return Err("corrupt or empty interleaved 16-bit PCM audio payload".into());
        }
        if pcm_i16.len() > MAX_AUDIO_SAMPLES {
            return Err(format!("audio exceeds maximum length of {MAX_AUDIO_SAMPLES} samples"));
        }
        let frame_count = pcm_i16.len() / ch;
        let peaks = Arc::new(PeakPyramid::new(frame_count));
        if frame_count <= SYNC_PEAK_BUILD_LIMIT_FRAMES {
            let _ = peaks.compute_chunk(&pcm_i16, channels, frame_count);
        } else {
            let done = peaks.compute_chunk(&pcm_i16, channels, PEAK_CHUNK_FRAMES);
            if !done {
                enqueue_peak_build(Arc::clone(&pcm_i16), channels, Arc::clone(&peaks));
            }
        }
        Ok(Self {
            id,
            name: name.into(),
            sample_rate,
            channels,
            pcm_i16,
            peaks,
        })
    }

    /// Reconstructs an [`AudioAsset`] from little-endian 16-bit interleaved PCM bytes.
    pub fn from_pcm_i16_le_bytes(
        id: AudioAssetId,
        name: impl Into<String>,
        sample_rate: u32,
        channels: u16,
        bytes: &[u8],
    ) -> Result<Self, String> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(2) || bytes.len() > MAX_AUDIO_PCM_BYTES {
            return Err("corrupt 16-bit PCM audio byte payload".into());
        }
        let mut samples = Vec::with_capacity(bytes.len() / 2);
        for pair in bytes.as_chunks::<2>().0 {
            samples.push(i16::from_le_bytes(*pair));
        }
        Self::from_pcm_i16(id, name, sample_rate, channels, Arc::new(samples))
    }

    /// Serializes `pcm_i16` to little-endian bytes for `.pcraft` binary blob storage.
    pub fn to_pcm_i16_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pcm_i16.len().saturating_mul(2));
        for &s in self.pcm_i16.iter() {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    /// Builds a mono [`AudioAsset`] from normalized `f32` samples in `-1.0..=1.0`.
    pub fn from_f32_mono(id: AudioAssetId, name: impl Into<String>, samples: &[f32], sample_rate: u32) -> Result<Self, String> {
        if samples.is_empty() {
            return Err("audio track contains no samples".into());
        }
        if samples.len() > MAX_AUDIO_SAMPLES {
            return Err(format!("audio exceeds maximum length of {MAX_AUDIO_SAMPLES} samples"));
        }
        let mut pcm = Vec::with_capacity(samples.len());
        for &s in samples {
            let clean = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            pcm.push((clean * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16);
        }
        Self::from_pcm_i16(id, name, sample_rate, 1, Arc::new(pcm))
    }

    /// Total number of source frames (samples per channel).
    pub fn frame_count(&self) -> usize {
        self.pcm_i16.len() / usize::from(self.channels.max(1))
    }

    /// Duration of this asset in seconds.
    pub fn duration_seconds(&self) -> f64 {
        self.frame_count() as f64 / f64::from(self.sample_rate.max(1))
    }

    /// Bipolar normalized `(min, max)` waveform range across `[t0, t1)` seconds.
    pub fn min_max_for_time_range(&self, t0: f64, t1: f64) -> (f32, f32) {
        self.peaks.query_min_max(&self.pcm_i16, self.channels, self.sample_rate, t0, t1)
    }

    /// Queries `count` consecutive uniform `[start_sec + i * step_sec, start_sec + (i + 1) * step_sec)`
    /// waveform ranges into `out` under a single pyramid read lock.
    pub fn query_min_max_uniform(&self, start_sec: f64, step_sec: f64, count: usize, out: &mut Vec<(f32, f32)>) {
        self.peaks.query_min_max_uniform(&self.pcm_i16, self.channels, self.sample_rate, start_sec, step_sec, count, out);
    }

    /// Maximum normalized amplitude (`0.0..=1.0`) across `[t0, t1)` seconds.
    pub fn peak_for_time_range(&self, t0: f64, t1: f64) -> f32 {
        let (lo, hi) = self.min_max_for_time_range(t0, t1);
        lo.abs().max(hi.abs()).clamp(0.0, 1.0)
    }

    /// Linearly interpolates a stereo `(left, right)` sample at fractional source `frame_pos`.
    pub fn sample_interpolated_stereo(&self, frame_pos: f64) -> (f32, f32) {
        let total = self.frame_count();
        if total == 0 || !frame_pos.is_finite() {
            return (0.0, 0.0);
        }
        let clamped = frame_pos.clamp(0.0, (total - 1) as f64);
        let i0 = (clamped.floor() as usize).min(total - 1);
        let i1 = (i0 + 1).min(total - 1);
        let frac = (clamped - i0 as f64) as f32;
        let (l0, r0) = self.read_stereo_frame(i0);
        let (l1, r1) = self.read_stereo_frame(i1);
        (l0 + (l1 - l0) * frac, r0 + (r1 - r0) * frac)
    }

    fn read_stereo_frame(&self, frame_idx: usize) -> (f32, f32) {
        let ch = usize::from(self.channels.max(1));
        let base = frame_idx.saturating_mul(ch);
        let Some(slice) = self.pcm_i16.get(base..base + ch) else {
            return (0.0, 0.0);
        };
        if ch == 1 {
            let v = f32::from(slice.first().copied().unwrap_or(0)) / 32_768.0;
            (v, v)
        } else {
            let l = f32::from(slice.first().copied().unwrap_or(0)) / 32_768.0;
            let r = f32::from(slice.get(1).copied().unwrap_or(0)) / 32_768.0;
            (l, r)
        }
    }

    pub fn identity_hash(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.id.hash(&mut h);
        (Arc::as_ptr(&self.pcm_i16) as usize).hash(&mut h);
        self.pcm_i16.len().hash(&mut h);
        self.sample_rate.hash(&mut h);
        self.channels.hash(&mut h);
        h.finish()
    }
}

/// Piecewise-linear volume envelope control point anchored in clip-local seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VolumePoint {
    pub time_sec: f64,
    pub gain: f32,
}

/// Non-destructive audio clip placed on an [`AudioTrack`] using seconds-only positioning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AudioClip {
    pub id: AudioClipId,
    pub asset_id: AudioAssetId,
    /// Timeline start position in real seconds (`f64`).
    pub timeline_start_sec: f64,
    /// Offset into the source asset in seconds (`0.0..=asset_duration_sec`).
    pub source_offset_sec: f64,
    /// Clip duration on the timeline in seconds (`> 0.0`).
    pub duration_sec: f64,
    /// Linear clip gain multiplier (`0.0..=2.0`, default `1.0`).
    pub gain: f32,
    pub fade_in_sec: f64,
    pub fade_out_sec: f64,
    pub fade_curve: FadeCurve,
    /// Playback speed multiplier (`0.25..=4.0`, default `1.0`).
    pub playback_rate: f32,
    /// Optional piecewise-linear volume envelope control points (in clip-local seconds).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub volume_points: Vec<VolumePoint>,
}

impl Default for AudioClip {
    fn default() -> Self {
        Self {
            id: AudioClipId(0),
            asset_id: AudioAssetId(0),
            timeline_start_sec: 0.0,
            source_offset_sec: 0.0,
            duration_sec: 0.0,
            gain: 1.0,
            fade_in_sec: 0.0,
            fade_out_sec: 0.0,
            fade_curve: FadeCurve::Linear,
            playback_rate: 1.0,
            volume_points: Vec::new(),
        }
    }
}

impl AudioClip {
    /// Clamps, sorts, deduplicates (<= 0.002 s keeping the later entry), and caps `volume_points`.
    pub fn sanitize_volume_points(&mut self) {
        if self.volume_points.is_empty() {
            return;
        }
        let max_t = if self.duration_sec.is_finite() { self.duration_sec.max(0.0) } else { 0.0 };
        self.volume_points.retain(|pt| pt.time_sec.is_finite());
        for pt in &mut self.volume_points {
            pt.time_sec = pt.time_sec.clamp(0.0, max_t);
            pt.gain = if pt.gain.is_finite() { pt.gain.clamp(0.0, 2.0) } else { 1.0 };
        }
        self.volume_points.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        let mut deduped: Vec<VolumePoint> = Vec::with_capacity(self.volume_points.len().min(MAX_VOLUME_POINTS));
        for pt in self.volume_points.drain(..) {
            if let Some(last) = deduped.last_mut()
                && (pt.time_sec - last.time_sec).abs() <= 0.002
            {
                *last = pt;
            } else {
                deduped.push(pt);
            }
        }
        deduped.truncate(MAX_VOLUME_POINTS);
        self.volume_points = deduped;
    }

    /// Evaluates the piecewise-linear volume envelope gain at clip-local `local_sec` (zero allocation).
    pub fn eval_gain_at(&self, local_sec: f64) -> f32 {
        let pts = &self.volume_points;
        let Some(first) = pts.first() else {
            return if self.gain.is_finite() { self.gain.clamp(0.0, 2.0) } else { 1.0 };
        };
        if !local_sec.is_finite() || local_sec <= first.time_sec {
            return if first.gain.is_finite() { first.gain.clamp(0.0, 2.0) } else { 1.0 };
        }
        let Some(last) = pts.last() else {
            return if self.gain.is_finite() { self.gain.clamp(0.0, 2.0) } else { 1.0 };
        };
        if local_sec >= last.time_sec {
            return if last.gain.is_finite() { last.gain.clamp(0.0, 2.0) } else { 1.0 };
        }
        let idx = pts.partition_point(|pt| pt.time_sec <= local_sec);
        let Some(a) = idx.checked_sub(1).and_then(|i| pts.get(i)) else {
            return if first.gain.is_finite() { first.gain.clamp(0.0, 2.0) } else { 1.0 };
        };
        let Some(b) = pts.get(idx) else {
            return if last.gain.is_finite() { last.gain.clamp(0.0, 2.0) } else { 1.0 };
        };
        let ga = if a.gain.is_finite() { a.gain.clamp(0.0, 2.0) } else { 1.0 };
        let gb = if b.gain.is_finite() { b.gain.clamp(0.0, 2.0) } else { 1.0 };
        let span = b.time_sec - a.time_sec;
        if !span.is_finite() || span <= 1e-9 {
            return gb;
        }
        let t = ((local_sec - a.time_sec) / span).clamp(0.0, 1.0) as f32;
        (ga + (gb - ga) * t).clamp(0.0, 2.0)
    }

    /// Shifts `volume_points` by `delta_sec` while preserving continuous edge gains when points are clipped.
    pub fn shift_volume_points(&mut self, delta_sec: f64) {
        if !delta_sec.is_finite() || delta_sec.abs() <= 1e-6 || self.volume_points.is_empty() {
            return;
        }
        let max_dur = if self.duration_sec.is_finite() { self.duration_sec.max(0.0) } else { 0.0 };
        let dropped_left = self.volume_points.iter().any(|pt| pt.time_sec + delta_sec < -1e-6);
        let dropped_right = self.volume_points.iter().any(|pt| pt.time_sec + delta_sec > max_dur + 1e-6);
        let left_gain = dropped_left.then(|| self.eval_gain_at((-delta_sec).max(0.0)));
        let right_gain = dropped_right.then(|| self.eval_gain_at((max_dur - delta_sec).max(0.0)));

        let mut next = Vec::with_capacity(self.volume_points.len() + 2);
        if let Some(g) = left_gain {
            next.push(VolumePoint { time_sec: 0.0, gain: g });
        }
        for pt in &self.volume_points {
            let shifted = pt.time_sec + delta_sec;
            if shifted >= -1e-6 && shifted <= max_dur + 1e-6 {
                next.push(VolumePoint { time_sec: shifted.clamp(0.0, max_dur), gain: pt.gain });
            }
        }
        if let Some(g) = right_gain {
            next.push(VolumePoint { time_sec: max_dur, gain: g });
        }
        self.volume_points = next;
        self.sanitize_volume_points();
    }

    /// Clips `volume_points` when trimming the right edge to `new_dur`, preserving the exact
    /// interpolated boundary gain at `new_dur` whenever any point extends beyond it.
    pub fn clip_volume_points_to_duration(&mut self, new_dur: f64) {
        if !new_dur.is_finite() || self.volume_points.is_empty() {
            return;
        }
        let dur = new_dur.max(0.0);
        if !self.volume_points.iter().any(|pt| pt.time_sec > dur + 1e-6) {
            return;
        }
        let g_end = self.eval_gain_at(dur);
        self.volume_points.retain(|pt| pt.time_sec <= dur + 1e-6);
        for pt in &mut self.volume_points {
            pt.time_sec = pt.time_sec.min(dur);
        }
        self.volume_points.push(VolumePoint { time_sec: dur, gain: g_end });
        self.sanitize_volume_points();
    }

    /// Clamps clip timing and gain parameters safely within valid asset bounds.
    pub fn sanitize(&mut self, asset_duration_sec: f64) {
        let max_dur = if asset_duration_sec.is_finite() { asset_duration_sec.max(0.0) } else { 0.0 };
        if !self.timeline_start_sec.is_finite() {
            self.timeline_start_sec = 0.0;
        }
        self.timeline_start_sec = self.timeline_start_sec.clamp(-36_000.0, 36_000.0);
        if !self.source_offset_sec.is_finite() {
            self.source_offset_sec = 0.0;
        }
        self.source_offset_sec = self.source_offset_sec.clamp(0.0, max_dur);
        let rate = if self.playback_rate.is_finite() { self.playback_rate.clamp(0.25, 4.0) } else { 1.0 };
        self.playback_rate = rate;
        let max_clip_dur = (max_dur - self.source_offset_sec).max(0.0) / f64::from(rate);
        if !self.duration_sec.is_finite() || self.duration_sec <= 0.0 {
            self.duration_sec = max_clip_dur;
        } else {
            self.duration_sec = self.duration_sec.clamp(0.0, max_clip_dur);
        }
        self.gain = if self.gain.is_finite() { self.gain.clamp(0.0, 2.0) } else { 1.0 };
        self.fade_in_sec = if self.fade_in_sec.is_finite() {
            self.fade_in_sec.clamp(0.0, self.duration_sec)
        } else {
            0.0
        };
        self.fade_out_sec = if self.fade_out_sec.is_finite() {
            self.fade_out_sec.clamp(0.0, self.duration_sec)
        } else {
            0.0
        };
        if self.fade_in_sec + self.fade_out_sec > self.duration_sec {
            self.fade_out_sec = (self.duration_sec - self.fade_in_sec).max(0.0);
        }
        self.sanitize_volume_points();
    }

    pub fn timeline_end_sec(&self) -> f64 {
        self.timeline_start_sec + self.duration_sec.max(0.0)
    }

    pub fn fade_envelope(&self, local_sec: f64) -> f64 {
        let dur = self.duration_sec.max(1e-6);
        let mut env = 1.0;
        if self.fade_in_sec > 1e-6 && local_sec < self.fade_in_sec {
            env *= self.fade_curve.eval(local_sec / self.fade_in_sec);
        }
        if self.fade_out_sec > 1e-6 && local_sec > dur - self.fade_out_sec {
            env *= self.fade_curve.eval((dur - local_sec) / self.fade_out_sec);
        }
        env.clamp(0.0, 1.0)
    }
}

fn default_track_volume() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_track_height() -> f32 {
    34.0
}

fn default_track_color() -> [u8; 4] {
    [76, 154, 248, 255]
}

/// An audio track containing ordered non-destructive [`AudioClip`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AudioTrack {
    pub id: AudioTrackId,
    pub name: String,
    #[serde(default = "default_track_color")]
    pub color: [u8; 4],
    pub mute: bool,
    pub solo: bool,
    #[serde(default = "default_track_volume")]
    pub volume: f32,
    /// Stereo pan (`-1.0` left .. `0.0` center .. `1.0` right).
    pub pan: f32,
    pub locked: bool,
    #[serde(default = "default_true")]
    pub visible: bool,
    #[serde(default = "default_true")]
    pub waveform_visible: bool,
    #[serde(default = "default_track_height")]
    pub height: f32,
    pub clips: Vec<AudioClip>,
}

impl Default for AudioTrack {
    fn default() -> Self {
        Self {
            id: AudioTrackId(0),
            name: "Audio 1".into(),
            color: default_track_color(),
            mute: false,
            solo: false,
            volume: 1.0,
            pan: 0.0,
            locked: false,
            visible: true,
            waveform_visible: true,
            height: 34.0,
            clips: Vec::new(),
        }
    }
}

impl AudioTrack {
    pub fn sanitize(&mut self, assets: &BTreeMap<AudioAssetId, Arc<AudioAsset>>) {
        self.volume = if self.volume.is_finite() { self.volume.clamp(0.0, 2.0) } else { 1.0 };
        self.pan = if self.pan.is_finite() { self.pan.clamp(-1.0, 1.0) } else { 0.0 };
        self.height = if self.height.is_finite() { self.height.clamp(22.0, 160.0) } else { 34.0 };
        for clip in &mut self.clips {
            let dur = assets.get(&clip.asset_id).map_or(0.0, |a| a.duration_seconds());
            clip.sanitize(dur);
        }
    }
}

/// Frame-anchored cue/beat/dialogue marker associated with the audio timeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AudioMarker {
    pub id: AudioMarkerId,
    pub frame: usize,
    pub label: String,
    pub note: String,
    #[serde(default = "default_track_color")]
    pub color: [u8; 4],
    pub kind: AudioMarkerKind,
}

impl Default for AudioMarker {
    fn default() -> Self {
        Self {
            id: AudioMarkerId(0),
            frame: 0,
            label: String::new(),
            note: String::new(),
            color: [242, 184, 75, 255],
            kind: AudioMarkerKind::Beat,
        }
    }
}

/// Complete multi-track audio workspace stored on [`crate::Document`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioTimeline {
    pub assets: BTreeMap<AudioAssetId, Arc<AudioAsset>>,
    pub tracks: Vec<AudioTrack>,
    pub markers: Vec<AudioMarker>,
    pub next_id: u64,
}

impl AudioTimeline {
    pub fn new() -> Self {
        Self { assets: BTreeMap::new(), tracks: Vec::new(), markers: Vec::new(), next_id: 1 }
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id.max(1);
        self.next_id = id.saturating_add(1);
        id
    }

    /// Creates a single-track [`AudioTimeline`] from an existing shared [`Arc<AudioAsset>`].
    pub fn from_single_asset(asset: Arc<AudioAsset>, start_sec: f64) -> Self {
        let mut tl = Self::new();
        let _ = tl.add_asset_as_track(asset, start_sec);
        tl
    }

    /// Convenience builder from normalized `f32` samples (used by tests & legacy callers).
    pub fn from_f32_samples(name: impl Into<String>, samples: &[f32], sample_rate: u32, _source_channels: u16) -> Result<Self, String> {
        let asset_id = AudioAssetId::fresh();
        let asset = Arc::new(AudioAsset::from_f32_mono(asset_id, name, samples, sample_rate)?);
        Ok(Self::from_single_asset(asset, 0.0))
    }

    /// Registers `asset` (if not already present) and appends a new track holding one full-length clip.
    pub fn add_asset_as_track(&mut self, asset: Arc<AudioAsset>, start_sec: f64) -> (AudioTrackId, AudioClipId) {
        let asset_id = asset.id;
        let track_name = asset.name.clone();
        let dur_sec = asset.duration_seconds();
        self.assets.insert(asset_id, asset);

        let track_id = AudioTrackId(self.alloc_id());
        let clip_id = AudioClipId(self.alloc_id());
        let mut clip = AudioClip {
            id: clip_id,
            asset_id,
            timeline_start_sec: if start_sec.is_finite() { start_sec.clamp(-36_000.0, 36_000.0) } else { 0.0 },
            source_offset_sec: 0.0,
            duration_sec: dur_sec,
            ..AudioClip::default()
        };
        clip.sanitize(dur_sec);

        let track = AudioTrack { id: track_id, name: track_name, clips: vec![clip], ..AudioTrack::default() };
        self.tracks.push(track);
        (track_id, clip_id)
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    pub fn primary_track(&self) -> Option<&AudioTrack> {
        self.tracks.first()
    }

    pub fn primary_track_mut(&mut self) -> Option<&mut AudioTrack> {
        self.tracks.first_mut()
    }

    pub fn primary_clip(&self) -> Option<&AudioClip> {
        self.tracks.first().and_then(|t| t.clips.first())
    }

    pub fn primary_clip_mut(&mut self) -> Option<&mut AudioClip> {
        self.tracks.first_mut().and_then(|t| t.clips.first_mut())
    }

    pub fn primary_asset(&self) -> Option<&AudioAsset> {
        self.primary_clip()
            .and_then(|c| self.assets.get(&c.asset_id))
            .map(Arc::as_ref)
            .or_else(|| self.assets.values().next().map(Arc::as_ref))
    }

    pub fn track_by_id(&self, id: AudioTrackId) -> Option<&AudioTrack> {
        self.tracks.iter().find(|t| t.id == id)
    }

    pub fn track_by_id_mut(&mut self, id: AudioTrackId) -> Option<&mut AudioTrack> {
        self.tracks.iter_mut().find(|t| t.id == id)
    }

    pub fn any_solo(&self) -> bool {
        self.tracks.iter().any(|t| t.solo)
    }

    pub fn track_is_audible(&self, track: &AudioTrack) -> bool {
        if track.mute || !track.volume.is_finite() || track.volume <= 0.0001 {
            return false;
        }
        !self.any_solo() || track.solo
    }

    pub fn any_peaks_building(&self) -> bool {
        self.assets.values().any(|a| !a.peaks.is_complete())
    }

    /// Removes assets not referenced by any remaining clip.
    pub fn prune_unused_assets(&mut self) {
        let mut used = std::collections::BTreeSet::new();
        for t in &self.tracks {
            for c in &t.clips {
                used.insert(c.asset_id);
            }
        }
        self.assets.retain(|id, _| used.contains(id));
    }

    /// True timeline end across all clips in seconds.
    pub fn total_duration_seconds(&self) -> f64 {
        let mut max_end = 0.0f64;
        for track in &self.tracks {
            for clip in &track.clips {
                max_end = max_end.max(clip.timeline_end_sec());
            }
        }
        max_end
    }

    /// Primary native sample rate preserved for device playback (never hardcoded to 44.1 kHz).
    pub fn output_sample_rate(&self) -> u32 {
        self.primary_asset()
            .map(|a| a.sample_rate)
            .or_else(|| self.assets.values().next().map(|a| a.sample_rate))
            .unwrap_or(48_000)
            .clamp(1, MAX_SAMPLE_RATE)
    }

    /// Evaluates mixed bipolar `(min, max)` waveform peak across `[t0, t1)` seconds.
    pub fn min_max_for_time_range(&self, t0: f64, t1: f64) -> (f32, f32) {
        if !t0.is_finite() || !t1.is_finite() || t1 <= t0 {
            return (0.0, 0.0);
        }
        let mut min_v = 0.0f32;
        let mut max_v = 0.0f32;
        let mut any = false;
        for track in &self.tracks {
            if !self.track_is_audible(track) {
                continue;
            }
            let (lo, hi) = self.track_min_max_for_time_range(track, t0, t1);
            if lo != 0.0 || hi != 0.0 {
                min_v = if any { min_v.min(lo) } else { lo };
                max_v = if any { max_v.max(hi) } else { hi };
                any = true;
            }
        }
        if any { (min_v.clamp(-1.0, 1.0), max_v.clamp(-1.0, 1.0)) } else { (0.0, 0.0) }
    }

    /// Evaluates bipolar `(min, max)` waveform range for a single `track` across `[t0, t1)` seconds.
    pub fn track_min_max_for_time_range(&self, track: &AudioTrack, t0: f64, t1: f64) -> (f32, f32) {
        if !t0.is_finite() || !t1.is_finite() || t1 <= t0 {
            return (0.0, 0.0);
        }
        let vol = if track.volume.is_finite() { track.volume.clamp(0.0, 2.0) } else { 1.0 };
        let mut min_v = 0.0f32;
        let mut max_v = 0.0f32;
        let mut any = false;
        for clip in &track.clips {
            let c_start = clip.timeline_start_sec;
            let c_end = clip.timeline_end_sec();
            let ov0 = t0.max(c_start);
            let ov1 = t1.min(c_end);
            if ov1 <= ov0 {
                continue;
            }
            let Some(asset) = self.assets.get(&clip.asset_id) else {
                continue;
            };
            let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
            let s0 = clip.source_offset_sec + (ov0 - c_start) * rate;
            let s1 = clip.source_offset_sec + (ov1 - c_start) * rate;
            let (lo, hi) = asset.min_max_for_time_range(s0, s1);
            let local_mid = (0.5 * (ov0 + ov1) - c_start).clamp(0.0, clip.duration_sec.max(0.0));
            let scale = vol * clip.eval_gain_at(local_mid);
            let lo_s = (lo * scale).clamp(-1.0, 1.0);
            let hi_s = (hi * scale).clamp(-1.0, 1.0);
            min_v = if any { min_v.min(lo_s) } else { lo_s };
            max_v = if any { max_v.max(hi_s) } else { hi_s };
            any = true;
        }
        if any { (min_v, max_v) } else { (0.0, 0.0) }
    }

    /// Maximum normalized amplitude (`0.0..=1.0`) across `[t0, t1)` seconds.
    pub fn peak_for_time_range(&self, t0: f64, t1: f64) -> f32 {
        let (lo, hi) = self.min_max_for_time_range(t0, t1);
        lo.abs().max(hi.abs()).clamp(0.0, 1.0)
    }

    /// Mixes all audible tracks/clips across `[start_sec, start_sec + duration_sec)` into a
    /// click-free 16-bit stereo RIFF/WAVE payload at `output_sample_rate()`.
    pub fn extract_wav_slice(&self, start_sec: f64, duration_sec: f64, fade_ms: f32) -> Option<Vec<u8>> {
        if !start_sec.is_finite() || !duration_sec.is_finite() || duration_sec <= 0.0 {
            return None;
        }
        let slice_end = start_sec + duration_sec;
        if !self.has_audible_overlap(start_sec, slice_end) {
            return None;
        }
        let out_sr = self.output_sample_rate();
        let out_frames = ((duration_sec * f64::from(out_sr)).round() as usize).clamp(1, MAX_AUDIO_SAMPLES / 2);
        let data_bytes = u32::try_from(out_frames.checked_mul(4)?).ok()?;
        let fade_samples = if fade_ms.is_finite() && fade_ms > 0.0 {
            ((fade_ms.clamp(0.0, 50.0) / 1000.0) * out_sr as f32).round() as usize
        } else {
            0
        }
        .min(out_frames / 2);

        let mut mix_l = vec![0.0f32; out_frames];
        let mut mix_r = vec![0.0f32; out_frames];
        self.accumulate_stereo_mix(start_sec, out_sr, out_frames, &mut mix_l, &mut mix_r);

        let mut out = Vec::with_capacity(44usize.saturating_add(data_bytes as usize));
        write_stereo_wav_header(&mut out, out_sr, data_bytes);
        for i in 0..out_frames {
            let fade_in = if fade_samples > 0 && i < fade_samples {
                i as f32 / fade_samples as f32
            } else {
                1.0
            };
            let fade_out = if fade_samples > 0 && i >= out_frames - fade_samples {
                (out_frames - 1 - i) as f32 / fade_samples as f32
            } else {
                1.0
            };
            let env = fade_in.min(fade_out);
            let l_q = (mix_l.get(i).copied().unwrap_or(0.0) * env * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
            let r_q = (mix_r.get(i).copied().unwrap_or(0.0) * env * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
            out.extend_from_slice(&l_q.to_le_bytes());
            out.extend_from_slice(&r_q.to_le_bytes());
        }
        Some(out)
    }

    /// Mixes audible tracks across `[start_sec, start_sec + duration_sec)` into mono `f32` samples at `target_sr`.
    pub fn mix_mono_f32_slice(&self, start_sec: f64, duration_sec: f64, target_sr: u32) -> Vec<f32> {
        if !start_sec.is_finite() || !duration_sec.is_finite() || duration_sec <= 0.0 || target_sr == 0 {
            return Vec::new();
        }
        let sr = target_sr.clamp(1, MAX_SAMPLE_RATE);
        let out_frames = ((duration_sec * f64::from(sr)).round() as usize).clamp(1, MAX_AUDIO_SAMPLES);
        let mut mix_l = vec![0.0f32; out_frames];
        let mut mix_r = vec![0.0f32; out_frames];
        self.accumulate_stereo_mix(start_sec, sr, out_frames, &mut mix_l, &mut mix_r);
        let mut mono = Vec::with_capacity(out_frames);
        for (l, r) in mix_l.iter().zip(mix_r.iter()) {
            mono.push(((l + r) * 0.5).clamp(-1.0, 1.0));
        }
        mono
    }

    fn has_audible_overlap(&self, start_sec: f64, end_sec: f64) -> bool {
        for track in &self.tracks {
            if !self.track_is_audible(track) {
                continue;
            }
            for clip in &track.clips {
                if clip.timeline_end_sec() > start_sec
                    && clip.timeline_start_sec < end_sec
                    && self.assets.contains_key(&clip.asset_id)
                {
                    return true;
                }
            }
        }
        false
    }

    fn accumulate_stereo_mix(&self, start_sec: f64, out_sr: u32, out_frames: usize, mix_l: &mut [f32], mix_r: &mut [f32]) {
        let out_rate = f64::from(out_sr.max(1));
        let slice_end = start_sec + out_frames as f64 / out_rate;
        for track in &self.tracks {
            if !self.track_is_audible(track) {
                continue;
            }
            let (pan_l, pan_r) = stereo_pan_gains(track.pan);
            let tr_vol = track.volume.clamp(0.0, 2.0);
            for clip in &track.clips {
                let c_start = clip.timeline_start_sec;
                let c_end = clip.timeline_end_sec();
                if c_end <= start_sec || c_start >= slice_end {
                    continue;
                }
                let Some(asset) = self.assets.get(&clip.asset_id) else {
                    continue;
                };
                mix_clip_into_stereo(asset, clip, tr_vol, pan_l, pan_r, start_sec, out_rate, out_frames, mix_l, mix_r);
            }
        }
    }

    pub fn identity_hash(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.tracks.len().hash(&mut h);
        for track in &self.tracks {
            track.id.hash(&mut h);
            track.mute.hash(&mut h);
            track.solo.hash(&mut h);
            track.volume.to_bits().hash(&mut h);
            track.pan.to_bits().hash(&mut h);
            track.clips.len().hash(&mut h);
            for clip in &track.clips {
                clip.id.hash(&mut h);
                clip.asset_id.hash(&mut h);
                clip.timeline_start_sec.to_bits().hash(&mut h);
                clip.source_offset_sec.to_bits().hash(&mut h);
                clip.duration_sec.to_bits().hash(&mut h);
                clip.gain.to_bits().hash(&mut h);
                clip.fade_in_sec.to_bits().hash(&mut h);
                clip.fade_out_sec.to_bits().hash(&mut h);
                clip.fade_curve.hash(&mut h);
                clip.playback_rate.to_bits().hash(&mut h);
                clip.volume_points.len().hash(&mut h);
                for pt in &clip.volume_points {
                    pt.time_sec.to_bits().hash(&mut h);
                    pt.gain.to_bits().hash(&mut h);
                }
                if let Some(asset) = self.assets.get(&clip.asset_id) {
                    asset.identity_hash().hash(&mut h);
                }
            }
        }
        h.finish()
    }
}

fn stereo_pan_gains(pan: f32) -> (f32, f32) {
    let p = if pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 };
    let angle = (p + 1.0) * 0.5 * std::f32::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

#[allow(clippy::too_many_arguments)]
fn mix_clip_into_stereo(
    asset: &AudioAsset,
    clip: &AudioClip,
    track_vol: f32,
    pan_l: f32,
    pan_r: f32,
    slice_start_sec: f64,
    out_rate: f64,
    out_frames: usize,
    mix_l: &mut [f32],
    mix_r: &mut [f32],
) {
    let asset_dur = asset.duration_seconds();
    if asset_dur <= 0.0 || asset.frame_count() == 0 {
        return;
    }
    let ov_start = slice_start_sec.max(clip.timeline_start_sec);
    let ov_end = (slice_start_sec + out_frames as f64 / out_rate).min(clip.timeline_end_sec());
    if ov_end <= ov_start {
        return;
    }
    let i_start = (((ov_start - slice_start_sec) * out_rate).floor().max(0.0) as usize).min(out_frames);
    let i_end = (((ov_end - slice_start_sec) * out_rate).ceil().max(0.0) as usize).min(out_frames);
    let asset_rate = f64::from(asset.sample_rate.max(1));
    let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
    let src_off = clip.source_offset_sec.clamp(0.0, asset_dur);

    for i in i_start..i_end {
        let t = slice_start_sec + i as f64 / out_rate;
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

fn write_stereo_wav_header(out: &mut Vec<u8>, sample_rate: u32, data_bytes: u32) {
    let byte_rate = sample_rate.saturating_mul(4);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&36u32.saturating_add(data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // Stereo
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes()); // Block align (2ch * 2 bytes)
    out.extend_from_slice(&16u16.to_le_bytes()); // Bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_f32_samples_computes_bipolar_pyramid_and_validates() {
        let mut samples = vec![0.0f32; 4000];
        for (idx, s) in samples.iter_mut().enumerate().take(2000).skip(1000) {
            *s = if idx.is_multiple_of(2) { 0.5 } else { -0.25 };
        }
        let tl = AudioTimeline::from_f32_samples("voice.wav", &samples, 8000, 1).expect("valid audio timeline");
        let asset = tl.primary_asset().expect("primary asset");
        assert_eq!(asset.frame_count(), 4000);
        assert!((asset.duration_seconds() - 0.5).abs() < 1e-6);
        assert!(tl.peak_for_time_range(0.0, 0.1) < 0.02);
        let (lo, hi) = tl.min_max_for_time_range(0.15, 0.22);
        assert!(lo < -0.20 && hi > 0.45, "got ({lo}, {hi})");
        assert_eq!(tl.peak_for_time_range(2.0, 3.0), 0.0);

        assert!(AudioTimeline::from_f32_samples("bad", &[], 8000, 1).is_err());
        assert!(AudioTimeline::from_f32_samples("bad", &[0.0], 0, 1).is_err());
    }

    #[test]
    fn shared_asset_and_partial_eq_ignores_peak_build_progress() {
        let pcm = Arc::new(vec![16_000i16; 16_000]);
        let a1 = AudioAsset::from_pcm_i16(AudioAssetId(10), "clip.wav", 48_000, 1, Arc::clone(&pcm)).expect("a1");
        let a2 = AudioAsset::from_pcm_i16(AudioAssetId(10), "clip.wav", 48_000, 1, Arc::clone(&pcm)).expect("a2");
        assert_eq!(a1, a2);
        assert_eq!(Arc::as_ptr(&a1.pcm_i16), Arc::as_ptr(&a2.pcm_i16));
    }

    #[test]
    fn extract_wav_slice_preserves_sample_rate_and_applies_click_free_fade() {
        let samples = vec![1.0f32; 4800]; // 0.1s at 48,000 Hz
        let mut tl = AudioTimeline::from_f32_samples("tone.wav", &samples, 48_000, 1).expect("track");

        let wav = tl.extract_wav_slice(-0.02, 0.06, 4.0).expect("wav slice");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let sr = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
        assert_eq!(sr, 48_000);
        let pcm = &wav[44..];
        assert_eq!(pcm.len(), 2880 * 4); // 0.06s stereo @ 48kHz
        assert_eq!(i16::from_le_bytes([pcm[0], pcm[1]]), 0);
        let last_l = i16::from_le_bytes([pcm[pcm.len() - 4], pcm[pcm.len() - 3]]);
        assert_eq!(last_l, 0);

        tl.tracks[0].mute = true;
        assert!(tl.extract_wav_slice(0.0, 0.05, 4.0).is_none());
    }

    #[test]
    fn clip_sanitize_clamps_source_offset_so_low_fps_never_silences() {
        let mut clip = AudioClip {
            id: AudioClipId(1),
            asset_id: AudioAssetId(1),
            timeline_start_sec: 1.5,
            source_offset_sec: 999.0,
            duration_sec: 5.0,
            ..AudioClip::default()
        };
        clip.sanitize(10.0);
        assert!((clip.source_offset_sec - 10.0).abs() < 1e-6);
        assert!((clip.timeline_start_sec - 1.5).abs() < 1e-6);
    }

    #[test]
    fn clip_sanitize_clamps_duration_and_overlapping_fades() {
        let mut clip = AudioClip {
            id: AudioClipId(2),
            asset_id: AudioAssetId(1),
            timeline_start_sec: 0.0,
            source_offset_sec: 4.0,
            duration_sec: 20.0,
            playback_rate: 2.0,
            fade_in_sec: 2.5,
            fade_out_sec: 2.0,
            ..AudioClip::default()
        };
        clip.sanitize(10.0);
        // max_clip_dur = (10.0 - 4.0) / 2.0 = 3.0
        assert!((clip.duration_sec - 3.0).abs() < 1e-9);
        assert!((clip.fade_in_sec - 2.5).abs() < 1e-9);
        assert!((clip.fade_out_sec - 0.5).abs() < 1e-9);
        assert!(clip.fade_in_sec + clip.fade_out_sec <= clip.duration_sec + 1e-9);
    }

    #[test]
    fn query_min_max_uniform_matches_single_queries() {
        let n = 20_000usize;
        let samples: Vec<f32> = (0..n)
            .map(|i| {
                let s = ((i as f32) * 0.037).sin() * 0.8;
                if i.is_multiple_of(5) { -s.abs() } else { s }
            })
            .collect();
        let asset = AudioAsset::from_f32_mono(AudioAssetId(99), "sweep.wav", &samples, 8_000).expect("asset");

        for (start, step, count) in [
            (-0.1, 0.05, 60),   // includes pre-zero, fine/level-0 bins, and post-duration tail
            (0.0, 0.25, 12),    // hits level-1 (512) and level-2 (4096) bins
            (0.1, 0.002, 40),   // sub-bin strided fallback
        ] {
            let mut batch = Vec::new();
            asset.query_min_max_uniform(start, step, count, &mut batch);
            assert_eq!(batch.len(), count);
            for (i, &got) in batch.iter().enumerate() {
                let t0 = start + (i as f64) * step;
                let t1 = start + ((i + 1) as f64) * step;
                let expected = asset.min_max_for_time_range(t0, t1);
                assert_eq!(got, expected, "mismatch at step={step} i={i} [{t0}, {t1})");
            }
        }
    }

    #[test]
    fn volume_envelope_evaluates_linearly_clamps_sanitizes_and_hashes() {
        let mut clip = AudioClip {
            id: AudioClipId(7),
            asset_id: AudioAssetId(1),
            timeline_start_sec: 0.0,
            source_offset_sec: 0.0,
            duration_sec: 4.0,
            gain: 0.75,
            ..AudioClip::default()
        };
        // Empty volume_points falls back to flat clip.gain.
        assert!((clip.eval_gain_at(0.0) - 0.75).abs() < 1e-6);
        assert!((clip.eval_gain_at(2.5) - 0.75).abs() < 1e-6);

        // Unsorted, out-of-range, non-finite, and near-duplicate points sanitize cleanly.
        clip.volume_points = vec![
            VolumePoint { time_sec: f64::NAN, gain: 0.5 },
            VolumePoint { time_sec: 3.0, gain: 1.0 },
            VolumePoint { time_sec: 1.0, gain: 1.0 },
            VolumePoint { time_sec: 1.001, gain: 0.0 }, // within 0.002s -> replaces 1.0 keeping later (0.0 mute)
            VolumePoint { time_sec: 2.0, gain: 0.0 },
            VolumePoint { time_sec: 10.0, gain: 9.0 }, // clamped to duration 4.0 and gain 2.0
            VolumePoint { time_sec: -1.0, gain: f32::NAN }, // clamped to 0.0 and gain fallback 1.0
        ];
        clip.sanitize_volume_points();
        assert_eq!(clip.volume_points.len(), 5);
        assert!((clip.volume_points[0].time_sec - 0.0).abs() < 1e-9);
        assert!((clip.volume_points[0].gain - 1.0).abs() < 1e-6);
        assert!((clip.volume_points[1].time_sec - 1.001).abs() < 1e-9);
        assert_eq!(clip.volume_points[1].gain, 0.0);
        assert!((clip.volume_points[4].time_sec - 4.0).abs() < 1e-9);
        assert!((clip.volume_points[4].gain - 2.0).abs() < 1e-6);

        // Piecewise-linear interpolation, clamping before first & after last, and -inf mute.
        clip.volume_points = vec![
            VolumePoint { time_sec: 1.0, gain: 1.0 },
            VolumePoint { time_sec: 2.0, gain: 0.0 },
            VolumePoint { time_sec: 3.0, gain: 0.0 },
            VolumePoint { time_sec: 3.5, gain: 1.5 },
        ];
        assert!((clip.eval_gain_at(-0.5) - 1.0).abs() < 1e-6);
        assert!((clip.eval_gain_at(0.5) - 1.0).abs() < 1e-6);
        assert!((clip.eval_gain_at(1.5) - 0.5).abs() < 1e-6);
        assert_eq!(clip.eval_gain_at(2.5), 0.0);
        assert!((clip.eval_gain_at(3.25) - 0.75).abs() < 1e-6);
        assert!((clip.eval_gain_at(9.0) - 1.5).abs() < 1e-6);

        // Max cap enforcement.
        let mut capped = clip.clone();
        capped.duration_sec = 100.0;
        capped.volume_points = (0..600)
            .map(|i| VolumePoint { time_sec: i as f64 * 0.1, gain: 1.0 })
            .collect();
        capped.sanitize_volume_points();
        assert_eq!(capped.volume_points.len(), MAX_VOLUME_POINTS);

        // shift_volume_points preserves continuous boundary gain across left trim.
        let mut shifted = AudioClip {
            duration_sec: 4.0,
            volume_points: vec![
                VolumePoint { time_sec: 0.0, gain: 1.0 },
                VolumePoint { time_sec: 2.0, gain: 0.2 },
                VolumePoint { time_sec: 4.0, gain: 1.0 },
            ],
            ..AudioClip::default()
        };
        shifted.duration_sec = 3.0;
        shifted.shift_volume_points(-1.0);
        assert!((shifted.eval_gain_at(0.0) - 0.6).abs() < 1e-5, "trimmed left edge must retain interpolated 0.6 gain");
        assert!((shifted.eval_gain_at(1.0) - 0.2).abs() < 1e-5);
        assert!((shifted.eval_gain_at(3.0) - 1.0).abs() < 1e-5);

        // AudioTimeline::identity_hash changes when volume_points change.
        let mut tl = AudioTimeline::from_f32_samples("env.wav", &vec![0.5f32; 8000], 8000, 1).expect("tl");
        let h0 = tl.identity_hash();
        tl.tracks[0].clips[0].volume_points = vec![
            VolumePoint { time_sec: 0.2, gain: 1.0 },
            VolumePoint { time_sec: 0.6, gain: 0.25 },
        ];
        let h1 = tl.identity_hash();
        assert_ne!(h0, h1, "identity_hash must change when volume_points are added");
        tl.tracks[0].clips[0].volume_points[1].gain = 0.5;
        let h2 = tl.identity_hash();
        assert_ne!(h1, h2, "identity_hash must change when volume_points are edited");
    }

    #[test]
    fn clip_volume_points_to_duration_preserves_interpolated_right_edge_gain() {
        let mut clip = AudioClip {
            id: AudioClipId(9),
            asset_id: AudioAssetId(1),
            timeline_start_sec: 0.0,
            source_offset_sec: 0.0,
            duration_sec: 4.0,
            gain: 1.0,
            volume_points: vec![
                VolumePoint { time_sec: 0.0, gain: 1.0 },
                VolumePoint { time_sec: 1.0, gain: 1.0 },
                VolumePoint { time_sec: 3.0, gain: 0.2 },
                VolumePoint { time_sec: 4.0, gain: 1.6 },
            ],
            ..AudioClip::default()
        };
        // Trimming at 2.0s crosses the 1.0..3.0 slope (1.0 -> 0.2), so exact gain at 2.0s is 0.6.
        clip.clip_volume_points_to_duration(2.0);
        assert!(clip.volume_points.iter().all(|pt| pt.time_sec <= 2.0 + 1e-9));
        let last = clip.volume_points.last().expect("endpoint");
        assert!((last.time_sec - 2.0).abs() < 1e-9);
        assert!((last.gain - 0.6).abs() < 1e-5, "expected interpolated gain 0.6, got {}", last.gain);
        assert!((clip.eval_gain_at(2.0) - 0.6).abs() < 1e-5);
        assert!((clip.eval_gain_at(1.5) - 0.8).abs() < 1e-5);
        assert_eq!(clip.volume_points.len(), 3);

        // No-op when no points exceed new_dur.
        let before = clip.volume_points.clone();
        clip.clip_volume_points_to_duration(2.5);
        assert_eq!(clip.volume_points, before);
    }
}
