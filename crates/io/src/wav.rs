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

/// A decoded interleaved 16-bit PCM audio buffer with its native sample rate and channel count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedAudioPcm {
    pub samples: Vec<i16>,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Why multi-format audio decoding failed. Every variant is returned cleanly as `Result`, never a panic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioDecodeError {
    EmptyInput,
    UnsupportedOrCorrupt(String),
    NoAudioTrack,
    TooLong,
    InvalidStream(String),
    Cancelled,
}

impl fmt::Display for AudioDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "audio file is empty"),
            Self::UnsupportedOrCorrupt(why) => write!(f, "unsupported or corrupt audio file: {why}"),
            Self::NoAudioTrack => write!(f, "no decodable audio stream found in file"),
            Self::TooLong => write!(f, "decoded audio exceeds the 512 MiB PCM memory limit"),
            Self::InvalidStream(why) => write!(f, "invalid audio stream parameters: {why}"),
            Self::Cancelled => write!(f, "audio decoding was cancelled"),
        }
    }
}

impl std::error::Error for AudioDecodeError {}

#[allow(clippy::type_complexity)]
fn append_decoded_packet(
    decoded: symphonia::core::audio::AudioBufferRef<'_>,
    out_rate: &mut Option<u32>,
    out_channels: &mut Option<u16>,
    sample_buf: &mut Option<(usize, u32, usize, symphonia::core::audio::SampleBuffer<i16>)>,
    out_samples: &mut Vec<i16>,
) -> Result<(), AudioDecodeError> {
    use symphonia::core::audio::SampleBuffer;

    let spec = *decoded.spec();
    let ch_count = spec.channels.count();
    if spec.rate == 0 || spec.rate > MAX_SAMPLE_RATE {
        return Err(AudioDecodeError::InvalidStream(format!("{} Hz is outside 1..={MAX_SAMPLE_RATE}", spec.rate)));
    }
    if ch_count == 0 || ch_count > usize::from(photocraft_doc::MAX_AUDIO_CHANNELS) {
        return Err(AudioDecodeError::InvalidStream(format!("{ch_count} channels is unsupported")));
    }
    let ch_u16 = u16::try_from(ch_count).map_err(|_| AudioDecodeError::InvalidStream("invalid channel count".into()))?;
    if let (Some(prev_r), Some(prev_c)) = (*out_rate, *out_channels)
        && (prev_r != spec.rate || prev_c != ch_u16)
    {
        return Err(AudioDecodeError::InvalidStream("mid-stream sample rate or channel change is unsupported".into()));
    }
    *out_rate = Some(spec.rate);
    *out_channels = Some(ch_u16);

    let pkt_cap = decoded.capacity();
    let pkt_frames = decoded.frames();
    let cap_samples = pkt_cap.checked_mul(ch_count).ok_or(AudioDecodeError::TooLong)?;
    let needed_samples = pkt_frames.checked_mul(ch_count).ok_or(AudioDecodeError::TooLong)?;
    if cap_samples > photocraft_doc::MAX_AUDIO_SAMPLES
        || out_samples.len().checked_add(needed_samples).is_none_or(|t| t > photocraft_doc::MAX_AUDIO_SAMPLES)
    {
        return Err(AudioDecodeError::TooLong);
    }

    let reuse = matches!(
        sample_buf.as_ref(),
        Some((cap, r, c, _)) if *cap >= pkt_cap && *r == spec.rate && *c == ch_count
    );
    if !reuse {
        *sample_buf = Some((pkt_cap, spec.rate, ch_count, SampleBuffer::<i16>::new(pkt_cap as u64, spec)));
    }
    if let Some((_, _, _, buf)) = sample_buf.as_mut() {
        buf.copy_interleaved_ref(decoded);
        out_samples.extend_from_slice(buf.samples());
    }
    Ok(())
}

type ProbedAudioStream = (
    Box<dyn symphonia::core::formats::FormatReader>,
    u32,
    Box<dyn symphonia::core::codecs::Decoder>,
);

fn probe_audio_stream(bytes: Vec<u8>, hint_ext: Option<&str>) -> Result<ProbedAudioStream, AudioDecodeError> {
    use std::io::Cursor;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let mut hint = Hint::new();
    if let Some(ext) = hint_ext.map(str::trim).filter(|s| !s.is_empty()) {
        hint.with_extension(ext.trim_start_matches('.'));
    }

    let mss = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let format = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(|e| AudioDecodeError::UnsupportedOrCorrupt(e.to_string()))?
        .format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or(AudioDecodeError::NoAudioTrack)?;
    let track_id = track.id;
    let decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| AudioDecodeError::UnsupportedOrCorrupt(e.to_string()))?;

    Ok((format, track_id, decoder))
}

/// Decodes owned MP3, FLAC, WAV, AIFF, OGG, or M4A/AAC bytes into interleaved `i16` PCM while
/// checking `is_cancelled` periodically to abort long decodes cleanly.
pub fn decode_audio_owned_with_cancel(
    bytes: Vec<u8>,
    hint_ext: Option<&str>,
    is_cancelled: impl Fn() -> bool,
) -> Result<DecodedAudioPcm, AudioDecodeError> {
    use symphonia::core::errors::Error as SymphoniaError;

    if bytes.is_empty() {
        return Err(AudioDecodeError::EmptyInput);
    }
    if is_cancelled() {
        return Err(AudioDecodeError::Cancelled);
    }

    let (mut format, track_id, mut decoder) = probe_audio_stream(bytes, hint_ext)?;

    let mut out_samples: Vec<i16> = Vec::new();
    let mut out_rate: Option<u32> = None;
    let mut out_channels: Option<u16> = None;
    let mut sample_buf = None;
    let mut consecutive_errors = 0usize;
    let mut resets = 0usize;
    let mut packet_count = 0usize;

    loop {
        if packet_count.is_multiple_of(64) && is_cancelled() {
            return Err(AudioDecodeError::Cancelled);
        }
        packet_count = packet_count.wrapping_add(1);

        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err)) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) if resets < 4 => {
                resets += 1;
                decoder.reset();
                continue;
            }
            Err(e) => return Err(AudioDecodeError::UnsupportedOrCorrupt(e.to_string())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                consecutive_errors = 0;
                append_decoded_packet(decoded, &mut out_rate, &mut out_channels, &mut sample_buf, &mut out_samples)?;
            }
            Err(SymphoniaError::DecodeError(_)) if consecutive_errors < 64 => {
                consecutive_errors += 1;
            }
            Err(SymphoniaError::IoError(err)) if err.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) if resets < 4 => {
                resets += 1;
                decoder.reset();
            }
            Err(e) => return Err(AudioDecodeError::UnsupportedOrCorrupt(e.to_string())),
        }
    }

    let (Some(sample_rate), Some(channels)) = (out_rate, out_channels) else {
        return Err(AudioDecodeError::NoAudioTrack);
    };
    if out_samples.is_empty() {
        return Err(AudioDecodeError::NoAudioTrack);
    }
    Ok(DecodedAudioPcm { samples: out_samples, sample_rate, channels })
}

/// Decodes owned MP3, FLAC, WAV, AIFF, OGG, or M4A/AAC bytes into interleaved `i16` PCM without
/// copying the input buffer.
pub fn decode_audio_owned(bytes: Vec<u8>, hint_ext: Option<&str>) -> Result<DecodedAudioPcm, AudioDecodeError> {
    decode_audio_owned_with_cancel(bytes, hint_ext, || false)
}

/// Decodes MP3, FLAC, WAV, AIFF, OGG, or M4A/AAC bytes into interleaved `i16` PCM while
/// preserving the source's true `sample_rate` and `channels` and enforcing strict memory bounds.
pub fn decode_audio(bytes: &[u8], hint_ext: Option<&str>) -> Result<DecodedAudioPcm, AudioDecodeError> {
    decode_audio_owned(bytes.to_vec(), hint_ext)
}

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

    #[test]
    fn decode_audio_preserves_sample_rate_and_interleaved_channels() {
        let mut pcm = Vec::new();
        for (l, r) in [(10_000i16, -10_000i16), (20_000, -20_000)] {
            pcm.extend_from_slice(&l.to_le_bytes());
            pcm.extend_from_slice(&r.to_le_bytes());
        }
        let file = wav(1, 2, 48_000, 16, &pcm);
        let decoded = decode_audio(&file, Some("wav")).expect("symphonia decodes 48kHz stereo WAV");
        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.samples, vec![10_000, -10_000, 20_000, -20_000]);
        assert!(decode_audio(&[], Some("wav")).is_err());
        assert!(decode_audio(b"not valid audio", Some("mp3")).is_err());
    }

    #[test]
    fn decode_audio_owned_avoids_copy_and_respects_cancellation() {
        let mut pcm = Vec::new();
        for (l, r) in [(10_000i16, -10_000i16), (20_000, -20_000)] {
            pcm.extend_from_slice(&l.to_le_bytes());
            pcm.extend_from_slice(&r.to_le_bytes());
        }
        let file = wav(1, 2, 48_000, 16, &pcm);
        let decoded = decode_audio_owned(file.clone(), Some("wav")).expect("owned decode succeeds");
        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.samples, vec![10_000, -10_000, 20_000, -20_000]);
        assert_eq!(decode_audio_owned(Vec::new(), Some("wav")), Err(AudioDecodeError::EmptyInput));
        assert!(decode_audio_owned(b"not valid audio".to_vec(), Some("mp3")).is_err());
        assert_eq!(decode_audio_owned_with_cancel(file, Some("wav"), || true), Err(AudioDecodeError::Cancelled));
    }
}
