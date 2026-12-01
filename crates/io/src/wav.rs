//! WAV (RIFF/WAVE) decoding for the animation audio lane.
//!
//! A pure-`std` decoder: it reads the samples the document needs (mono, 32-bit float) and nothing
//! else. It is the import-side half of the audio support; `photocraft_doc::audio` stores the
//! samples and their peaks, so this module never touches a document.
//!
//! Input is hostile: every length is checked, every read goes through `get`, chunk sizes may lie,
//! and a file whose duration would allocate absurd memory is refused before a buffer is reserved.

use std::fmt;

/// Longest audio a track may hold, in seconds. Matches `photocraft_doc::audio::MAX_AUDIO_FRAMES`
/// (10 minutes at 48 kHz, about 57.6 MB stored as 16-bit PCM).
pub const MAX_DECODED_SECONDS: u32 = 600;

/// A decoded mono track: samples in `-1.0..=1.0`, plus the source's own rate and channel count.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Why a file could not be decoded. Every variant is a `Result`, never a panic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WavError {
    /// Shorter than a RIFF header.
    TooShort,
    NotRiff,
    NotWave,
    MissingFmt,
    MissingData,
    /// A sample format this decoder does not read (ADPCM, μ-law, …).
    UnsupportedFormat { tag: u16, bits: u16 },
    /// Longer than [`MAX_DECODED_SECONDS`].
    TooLong { seconds: u32 },
    /// A length, chunk or field that does not hold together.
    Malformed(String),
}

impl fmt::Display for WavError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WavError::TooShort => write!(f, "the file is too short to be a WAV file"),
            WavError::NotRiff => write!(f, "the file is not a RIFF file"),
            WavError::NotWave => write!(f, "the RIFF file is not a WAVE file"),
            WavError::MissingFmt => write!(f, "the WAV file has no `fmt ` chunk"),
            WavError::MissingData => write!(f, "the WAV file has no `data` chunk"),
            WavError::UnsupportedFormat { tag, bits } => {
                write!(f, "unsupported WAV sample format (tag {tag}, {bits}-bit); import PCM or float instead")
            }
            WavError::TooLong { seconds } => {
                write!(f, "the audio is {seconds} seconds long; a track holds at most {MAX_DECODED_SECONDS}")
            }
            WavError::Malformed(why) => write!(f, "damaged WAV file: {why}"),
        }
    }
}

impl std::error::Error for WavError {}

/// Format-tag values this decoder reads.
const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Most channels a track may be mixed down from.
const MAX_CHANNELS: u16 = 8;
/// Highest sample rate accepted (a damaged header may name anything).
const MAX_SAMPLE_RATE: u32 = 384_000;

#[derive(Clone, Copy, Debug)]
struct Fmt {
    tag: u16,
    channels: u16,
    sample_rate: u32,
    block_align: u16,
    bits: u16,
}

fn u16le(bytes: &[u8], at: usize) -> Option<u16> {
    let b = bytes.get(at..at.checked_add(2)?)?;
    Some(u16::from_le_bytes([b.first().copied()?, b.get(1).copied()?]))
}

fn u32le(bytes: &[u8], at: usize) -> Option<u32> {
    let b = bytes.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([b.first().copied()?, b.get(1).copied()?, b.get(2).copied()?, b.get(3).copied()?]))
}

/// Decode a WAV file into a mono track at its own sample rate.
pub fn decode_wav(bytes: &[u8]) -> Result<DecodedAudio, WavError> {
    if bytes.len() < 12 {
        return Err(WavError::TooShort);
    }
    if bytes.get(0..4) != Some(b"RIFF".as_slice()) {
        return Err(WavError::NotRiff);
    }
    if bytes.get(8..12) != Some(b"WAVE".as_slice()) {
        return Err(WavError::NotWave);
    }
    // A RIFF size of 0 means "unknown" in the wild; never trust it past the file's own bytes.
    let declared = u32le(bytes, 4).ok_or(WavError::TooShort)? as usize;
    let end = 8usize.saturating_add(declared).min(bytes.len());

    let mut fmt: Option<Fmt> = None;
    let mut data: Option<&[u8]> = None;
    let mut at = 12usize;
    while at.checked_add(8).is_some_and(|header_end| header_end <= end) {
        let id = bytes.get(at..at + 4).ok_or_else(|| WavError::Malformed("chunk header past the end".into()))?;
        let size = u32le(bytes, at + 4).ok_or_else(|| WavError::Malformed("chunk size past the end".into()))? as usize;
        let body = at + 8;
        let body_end = body.checked_add(size).ok_or_else(|| WavError::Malformed("chunk size overflows".into()))?;
        if body_end > end {
            return Err(WavError::Malformed("a chunk runs past the end of the file".into()));
        }
        match id {
            b"fmt " => fmt = Some(parse_fmt(bytes, body, size)?),
            b"data" => data = Some(bytes.get(body..body_end).ok_or_else(|| WavError::Malformed("data chunk past the end".into()))?),
            _ => {}
        }
        // Chunks are word-aligned: an odd size has one pad byte that is not counted.
        at = body_end.saturating_add(size & 1);
        if at <= body {
            break;
        }
    }

    let fmt = fmt.ok_or(WavError::MissingFmt)?;
    let data = data.ok_or(WavError::MissingData)?;
    decode_samples(fmt, data)
}

fn parse_fmt(bytes: &[u8], body: usize, size: usize) -> Result<Fmt, WavError> {
    if size < 16 {
        return Err(WavError::Malformed("the `fmt ` chunk is too short".into()));
    }
    let chunk = bytes.get(body..body.saturating_add(size)).ok_or_else(|| WavError::Malformed("`fmt ` past the end".into()))?;
    let mut tag = u16le(chunk, 0).ok_or_else(|| WavError::Malformed("`fmt ` has no tag".into()))?;
    let channels = u16le(chunk, 2).ok_or_else(|| WavError::Malformed("`fmt ` has no channel count".into()))?;
    let sample_rate = u32le(chunk, 4).ok_or_else(|| WavError::Malformed("`fmt ` has no sample rate".into()))?;
    let block_align = u16le(chunk, 12).ok_or_else(|| WavError::Malformed("`fmt ` has no block size".into()))?;
    let bits = u16le(chunk, 14).ok_or_else(|| WavError::Malformed("`fmt ` has no sample width".into()))?;

    if tag == WAVE_FORMAT_EXTENSIBLE {
        // The real format is the first two bytes of the sub-format GUID, at offset 24.
        if size < 26 {
            return Err(WavError::Malformed("an extensible `fmt ` chunk is too short".into()));
        }
        tag = u16le(chunk, 24).ok_or_else(|| WavError::Malformed("the sub-format is missing".into()))?;
    }
    if channels == 0 || channels > MAX_CHANNELS {
        return Err(WavError::Malformed(format!("{channels} channels is not a sound track")));
    }
    if sample_rate == 0 || sample_rate > MAX_SAMPLE_RATE {
        return Err(WavError::Malformed(format!("{sample_rate} Hz is not a sound sample rate")));
    }
    match (tag, bits) {
        (WAVE_FORMAT_PCM, 8 | 16 | 24 | 32) | (WAVE_FORMAT_IEEE_FLOAT, 32 | 64) => {}
        _ => return Err(WavError::UnsupportedFormat { tag, bits }),
    }
    Ok(Fmt { tag, channels, sample_rate, block_align, bits })
}

fn decode_samples(fmt: Fmt, data: &[u8]) -> Result<DecodedAudio, WavError> {
    let width = usize::from(fmt.bits / 8);
    let channels = usize::from(fmt.channels);
    let frame_bytes = channels.checked_mul(width).ok_or_else(|| WavError::Malformed("sample width overflows".into()))?;
    // A wrong block size is common; the sample width and channel count are the truth.
    let block = usize::from(fmt.block_align).max(frame_bytes);
    if block == 0 {
        return Err(WavError::Malformed("the block size is zero".into()));
    }
    let frames = data.len() / block;
    if frames == 0 {
        return Err(WavError::Malformed("the `data` chunk holds no samples".into()));
    }
    let seconds = frames / fmt.sample_rate.max(1) as usize;
    if seconds > MAX_DECODED_SECONDS as usize {
        return Err(WavError::TooLong { seconds: u32::try_from(seconds).unwrap_or(u32::MAX) });
    }

    // `frames` is bounded by the bytes already in memory, so this reservation cannot explode.
    let mut samples = Vec::with_capacity(frames);
    for frame in data.chunks_exact(block).take(frames) {
        let mut sum = 0.0f64;
        for channel in 0..channels {
            let at = channel * width;
            let Some(sample) = frame.get(at..at + width) else { break };
            let value = match (fmt.tag, width) {
                (WAVE_FORMAT_PCM, 1) => (f64::from(sample.first().copied().unwrap_or(0)) - 128.0) / 128.0,
                (WAVE_FORMAT_PCM, 2) => {
                    let b = [sample.first().copied().unwrap_or(0), sample.get(1).copied().unwrap_or(0)];
                    f64::from(i16::from_le_bytes(b)) / 32_768.0
                }
                (WAVE_FORMAT_PCM, 3) => {
                    let b = [
                        sample.first().copied().unwrap_or(0),
                        sample.get(1).copied().unwrap_or(0),
                        sample.get(2).copied().unwrap_or(0),
                        0,
                    ];
                    f64::from(i32::from_le_bytes(b) >> 8) / 8_388_608.0
                }
                (WAVE_FORMAT_PCM, 4) => {
                    let b = [
                        sample.first().copied().unwrap_or(0),
                        sample.get(1).copied().unwrap_or(0),
                        sample.get(2).copied().unwrap_or(0),
                        sample.get(3).copied().unwrap_or(0),
                    ];
                    f64::from(i32::from_le_bytes(b)) / 2_147_483_648.0
                }
                (WAVE_FORMAT_IEEE_FLOAT, 4) => {
                    let b = [
                        sample.first().copied().unwrap_or(0),
                        sample.get(1).copied().unwrap_or(0),
                        sample.get(2).copied().unwrap_or(0),
                        sample.get(3).copied().unwrap_or(0),
                    ];
                    f64::from(f32::from_le_bytes(b))
                }
                (WAVE_FORMAT_IEEE_FLOAT, 8) => {
                    let mut b = [0u8; 8];
                    for (slot, byte) in b.iter_mut().zip(sample) {
                        *slot = *byte;
                    }
                    f64::from_le_bytes(b)
                }
                _ => 0.0,
            };
            // A damaged float payload may hold NaN; silence is the only safe value to keep.
            sum += if value.is_finite() { value } else { 0.0 };
        }
        let mixed = (sum / f64::from(fmt.channels)).clamp(-1.0, 1.0);
        samples.push(mixed as f32);
    }
    Ok(DecodedAudio { samples, sample_rate: fmt.sample_rate, channels: fmt.channels })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A RIFF/WAVE file with one `fmt ` and one `data` chunk.
    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let block = channels * (bits / 8);
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&tag.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&rate.to_le_bytes());
        fmt.extend_from_slice(&(rate * u32::from(block)).to_le_bytes());
        fmt.extend_from_slice(&block.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());

        let mut chunks = Vec::new();
        chunks.extend_from_slice(b"fmt ");
        chunks.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        chunks.extend_from_slice(&fmt);
        chunks.extend_from_slice(b"data");
        chunks.extend_from_slice(&(data.len() as u32).to_le_bytes());
        chunks.extend_from_slice(data);

        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((chunks.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(&chunks);
        out
    }

    #[test]
    fn decodes_16_bit_stereo_to_mono() {
        let frame = |l: i16, r: i16| {
            let mut v = Vec::new();
            v.extend_from_slice(&l.to_le_bytes());
            v.extend_from_slice(&r.to_le_bytes());
            v
        };
        let mut data = frame(16_384, -16_384);
        data.extend_from_slice(&frame(-32_768, 32_767));
        let audio = decode_wav(&wav(1, 2, 48_000, 16, &data)).expect("stereo PCM decodes");
        assert_eq!(audio.sample_rate, 48_000);
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.samples.len(), 2);
        assert!(audio.samples[0].abs() < 1e-6, "opposite channels cancel: {}", audio.samples[0]);
        assert!(audio.samples[1] > 0.99, "one nearly silent channel: {}", audio.samples[1]);
    }

    #[test]
    fn decodes_8_24_and_float_widths() {
        let eight = decode_wav(&wav(1, 1, 8_000, 8, &[0, 128, 255])).expect("8-bit PCM");
        assert_eq!(eight.samples.first().copied(), Some(-1.0));
        assert_eq!(eight.samples.get(1).copied(), Some(0.0));

        let twenty_four = decode_wav(&wav(1, 1, 44_100, 24, &[0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80])).expect("24-bit PCM");
        assert!(twenty_four.samples[0] > 0.99);
        assert_eq!(twenty_four.samples[1], -1.0);

        let float = decode_wav(&wav(3, 1, 48_000, 32, &0.5f32.to_le_bytes())).expect("32-bit float");
        assert_eq!(float.samples, vec![0.5]);
    }

    #[test]
    fn skips_unknown_chunks_and_odd_padding() {
        let mut file = wav(1, 1, 48_000, 16, &[0, 64]);
        // Insert a 3-byte odd chunk with its pad byte right after the WAVE header.
        let mut odd = Vec::new();
        odd.extend_from_slice(b"junk");
        odd.extend_from_slice(&3u32.to_le_bytes());
        odd.extend_from_slice(&[1, 2, 3, 0]);
        let mut rebuilt = file.drain(..12).collect::<Vec<_>>();
        rebuilt.extend_from_slice(&odd);
        rebuilt.append(&mut file);
        let size = (rebuilt.len() - 8) as u32;
        rebuilt[4..8].copy_from_slice(&size.to_le_bytes());
        let audio = decode_wav(&rebuilt).expect("a junk chunk with padding is skipped");
        assert_eq!(audio.samples.len(), 1);
    }

    #[test]
    fn hostile_input_is_an_error_never_a_panic() {
        assert_eq!(decode_wav(&[]), Err(WavError::TooShort));
        assert_eq!(decode_wav(b"not a riff file at all"), Err(WavError::NotRiff));
        let mut not_wave = wav(1, 1, 8_000, 8, &[0]);
        not_wave[8..12].copy_from_slice(b"AVI ");
        assert_eq!(decode_wav(&not_wave), Err(WavError::NotWave));

        let missing_data = {
            let mut f = wav(1, 1, 8_000, 8, &[0]);
            let at = f.windows(4).position(|w| w == b"data").expect("data chunk");
            f.truncate(at);
            let size = (f.len() - 8) as u32;
            f[4..8].copy_from_slice(&size.to_le_bytes());
            f
        };
        assert!(matches!(decode_wav(&missing_data), Err(WavError::MissingData)));

        let mut lying = wav(1, 1, 8_000, 8, &[0, 1, 2]);
        let at = lying.windows(4).position(|w| w == b"data").expect("data chunk");
        lying[at + 4..at + 8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(decode_wav(&lying), Err(WavError::Malformed(_))));

        let empty = wav(1, 1, 8_000, 8, &[]);
        assert!(matches!(decode_wav(&empty), Err(WavError::Malformed(_))));

        let zero_channels = wav(1, 0, 8_000, 8, &[0]);
        assert!(matches!(decode_wav(&zero_channels), Err(WavError::Malformed(_))));

        let bad_rate = wav(1, 1, 0, 8, &[0]);
        assert!(matches!(decode_wav(&bad_rate), Err(WavError::Malformed(_))));

        let adpcm = wav(2, 1, 8_000, 4, &[0]);
        assert!(matches!(decode_wav(&adpcm), Err(WavError::UnsupportedFormat { tag: 2, .. })));
    }

    #[test]
    fn a_long_file_is_refused_before_it_is_decoded() {
        // Ten minutes and one second of 8-bit mono at 8 kHz: real bytes, so only the cap can refuse it.
        let frames = (MAX_DECODED_SECONDS + 1) * 8_000;
        let data = vec![128u8; frames as usize];
        let file = wav(1, 1, 8_000, 8, &data);
        assert_eq!(decode_wav(&file), Err(WavError::TooLong { seconds: MAX_DECODED_SECONDS + 1 }));
    }
}
