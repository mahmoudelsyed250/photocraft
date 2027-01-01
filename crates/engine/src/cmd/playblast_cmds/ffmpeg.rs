//! FFmpeg discovery, Windows-hardened process spawning (`CREATE_NO_WINDOW`), bounded-channel
//! raw NV12 streaming, stderr draining, and clean partial-file teardown on Cancel.

use std::path::{Path, PathBuf};

use super::{PlayblastFormat, PlayblastVideoPreset};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaVideoCodec {
    ProRes4444,
    Vp9Alpha,
}

impl AlphaVideoCodec {
    pub fn codec_name(self) -> &'static str {
        match self {
            Self::ProRes4444 => "prores_ks",
            Self::Vp9Alpha => "libvpx-vp9",
        }
    }
}

/// Returns FFmpeg encoder CLI arguments for alpha-capable video codecs.
pub fn ffmpeg_alpha_video_encoder_args(codec: AlphaVideoCodec, preset: PlayblastVideoPreset) -> Vec<String> {
    match codec {
        AlphaVideoCodec::ProRes4444 => [
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-pix_fmt",
            "yuva444p10le",
            "-alpha_bits",
            "16",
            "-vendor",
            "apl0",
        ]
        .into_iter()
        .map(str::to_string)
        .collect(),
        AlphaVideoCodec::Vp9Alpha => {
            let (crf, speed) = match preset {
                PlayblastVideoPreset::Fast => ("32", "4"),
                PlayblastVideoPreset::Balanced => ("26", "2"),
                PlayblastVideoPreset::High => ("18", "1"),
            };
            [
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p",
                "-auto-alt-ref",
                "0",
                "-b:v",
                "0",
                "-crf",
                crf,
                "-deadline",
                "good",
                "-cpu-used",
                speed,
            ]
            .into_iter()
            .map(str::to_string)
            .collect()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoStreamFormat {
    H264Nv12(ResolvedVideoEncoder),
    AlphaRgba(AlphaVideoCodec),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoEncoderChoice {
    #[default]
    Auto,
    Cpu,
    Nvenc,
    Amf,
    Qsv,
    MediaFoundation,
    VideoToolbox,
}

impl VideoEncoderChoice {
    pub(super) fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "nvenc" => Some(Self::Nvenc),
            "amf" => Some(Self::Amf),
            "qsv" => Some(Self::Qsv),
            "mf" | "mediafoundation" => Some(Self::MediaFoundation),
            "videotoolbox" | "vt" => Some(Self::VideoToolbox),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedVideoEncoder {
    Cpu,
    Nvenc,
    Amf,
    Qsv,
    MediaFoundation,
    VideoToolbox,
}

impl ResolvedVideoEncoder {
    pub fn codec_name(self) -> &'static str {
        match self {
            Self::Cpu => "libx264",
            Self::Nvenc => "h264_nvenc",
            Self::Amf => "h264_amf",
            Self::Qsv => "h264_qsv",
            Self::MediaFoundation => "h264_mf",
            Self::VideoToolbox => "h264_videotoolbox",
        }
    }
}

/// Returns FFmpeg video encoder CLI arguments (after `-i` inputs) for `encoder` and `preset`.
pub fn ffmpeg_video_encoder_args(encoder: ResolvedVideoEncoder, preset: PlayblastVideoPreset) -> Vec<String> {
    let mut args: Vec<String> = vec!["-c:v".into(), encoder.codec_name().into()];
    match encoder {
        ResolvedVideoEncoder::Cpu => {
            let (p, crf) = preset.ffmpeg_preset_and_crf();
            args.extend(["-pix_fmt", "yuv420p", "-preset", p, "-crf"].into_iter().map(str::to_string));
            args.push(crf.to_string());
        }
        ResolvedVideoEncoder::Nvenc => {
            let (p, cq) = match preset {
                PlayblastVideoPreset::Fast => ("p2", "24"),
                PlayblastVideoPreset::Balanced => ("p4", "20"),
                PlayblastVideoPreset::High => ("p6", "17"),
            };
            args.extend(["-pix_fmt", "nv12", "-preset", p, "-rc", "vbr", "-cq", cq, "-b:v", "0"].into_iter().map(str::to_string));
        }
        ResolvedVideoEncoder::Amf => {
            let (q, qp) = match preset {
                PlayblastVideoPreset::Fast => ("speed", "24"),
                PlayblastVideoPreset::Balanced => ("balanced", "20"),
                PlayblastVideoPreset::High => ("quality", "17"),
            };
            args.extend(
                ["-pix_fmt", "nv12", "-quality", q, "-rc", "cqp", "-qp_i", qp, "-qp_p", qp]
                    .into_iter()
                    .map(str::to_string),
            );
        }
        ResolvedVideoEncoder::Qsv => {
            let (p, gq) = match preset {
                PlayblastVideoPreset::Fast => ("veryfast", "24"),
                PlayblastVideoPreset::Balanced => ("faster", "20"),
                PlayblastVideoPreset::High => ("medium", "17"),
            };
            args.extend(["-pix_fmt", "nv12", "-preset", p, "-global_quality", gq].into_iter().map(str::to_string));
        }
        ResolvedVideoEncoder::MediaFoundation => {
            let quality = match preset {
                PlayblastVideoPreset::Fast => "65",
                PlayblastVideoPreset::Balanced => "80",
                PlayblastVideoPreset::High => "92",
            };
            args.extend(
                ["-hw_encoding", "1", "-pix_fmt", "nv12", "-rate_control", "quality", "-quality", quality]
                    .into_iter()
                    .map(str::to_string),
            );
        }
        ResolvedVideoEncoder::VideoToolbox => {
            let qv = match preset {
                PlayblastVideoPreset::Fast => "55",
                PlayblastVideoPreset::Balanced => "70",
                PlayblastVideoPreset::High => "85",
            };
            args.extend(["-pix_fmt", "nv12", "-q:v", qv].into_iter().map(str::to_string));
        }
    }
    args
}

/// Guards GPU hardware encoders against dimensions smaller than `160px` or larger than `4096px`.
pub fn hw_encoder_dimensions_supported(width: u32, height: u32) -> bool {
    (160..=4096).contains(&width) && (160..=4096).contains(&height)
}

#[cfg(windows)]
const FFMPEG_BIN: &str = "ffmpeg.exe";
#[cfg(not(windows))]
const FFMPEG_BIN: &str = "ffmpeg";

fn find_in_path(bin: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Locates `ffmpeg` in order: (1) user-configured path, (2) next to `PhotoCraft.exe`, (3) `PATH`.
pub fn resolve_ffmpeg_path(configured: &str) -> Option<PathBuf> {
    if cfg!(target_arch = "wasm32") {
        return None;
    }
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        let p = Path::new(trimmed);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
        if !trimmed.contains('/') && !trimmed.contains('\\')
            && let Some(found) = find_in_path(trimmed)
        {
            return Some(found);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join(FFMPEG_BIN);
        if beside.is_file() {
            return Some(beside);
        }
    }
    find_in_path(FFMPEG_BIN)
}

/// Formats a copy-ready `ffmpeg` CLI command for a fallback `PNG Sequence + WAV` export.
pub fn build_ffmpeg_fallback_command(
    dir: &Path,
    stem: &str,
    from: usize,
    fps_num: u32,
    fps_den: u32,
    audio_file: Option<&str>,
    out_name: &str,
) -> String {
    let seq_pat = dir.join(format!("{stem}_%04d.png"));
    let out_path = dir.join(out_name);
    let fps_arg = if fps_den == 1 {
        format!("{fps_num}")
    } else {
        format!("{fps_num}/{fps_den}")
    };
    match audio_file {
        Some(wav) => format!(
            "ffmpeg -y -framerate {fps_arg} -start_number {from} -i \"{}\" -i \"{wav}\" -c:v libx264 -pix_fmt yuv420p -crf 18 -c:a aac -b:a 192k -movflags +faststart -shortest \"{}\"",
            seq_pat.display(),
            out_path.display()
        ),
        None => format!(
            "ffmpeg -y -framerate {fps_arg} -start_number {from} -i \"{}\" -c:v libx264 -pix_fmt yuv420p -crf 18 -movflags +faststart \"{}\"",
            seq_pat.display(),
            out_path.display()
        ),
    }
}

/// Formats a single FFmpeg concat demuxer `file '...'` line with Windows backslashes
/// normalized to `/` and single quotes safely escaped as `'\''`.
#[cfg(any(not(target_arch = "wasm32"), test))]
pub(super) fn format_ffmpeg_concat_entry(path: &Path) -> String {
    let normalized = path.to_string_lossy().replace('\\', "/");
    let escaped = normalized.replace('\'', r"'\''");
    format!("file '{escaped}'")
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::{
    EncodeProgressRange, VideoEncodeSpec, select_video_encoder, stream_frames_to_ffmpeg,
};

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod native {
    use std::collections::HashMap;
    use std::io::{BufWriter, Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Child, ChildStdin, Command, Stdio};
    use std::sync::mpsc::Receiver;
    use std::sync::{Arc, Mutex, OnceLock, PoisonError};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    use super::{
        AlphaVideoCodec, PlayblastFormat, PlayblastVideoPreset, ResolvedVideoEncoder, VideoEncoderChoice,
        VideoStreamFormat, ffmpeg_alpha_video_encoder_args, ffmpeg_video_encoder_args,
        hw_encoder_dimensions_supported,
    };
    use crate::jobs::JobCtx;
    use crate::{EngineError, Result};

    const MAX_STDERR_BYTES: usize = 8192;
    const MAX_NOTE_CHARS: usize = 120;
    const PROBE_FRAME_W: u32 = 256;
    const PROBE_FRAME_H: u32 = 256;
    const PROBE_TIMEOUT: Duration = Duration::from_secs(6);
    const PROBE_POLL_INTERVAL: Duration = Duration::from_millis(15);
    const BT709_COLOR_ARGS: [&str; 8] = [
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ];

    #[cfg(windows)]
    const HW_CANDIDATES: &[ResolvedVideoEncoder] = &[
        ResolvedVideoEncoder::Nvenc,
        ResolvedVideoEncoder::Amf,
        ResolvedVideoEncoder::Qsv,
        ResolvedVideoEncoder::MediaFoundation,
    ];
    #[cfg(target_os = "macos")]
    const HW_CANDIDATES: &[ResolvedVideoEncoder] = &[ResolvedVideoEncoder::VideoToolbox];
    #[cfg(all(not(windows), not(target_os = "macos")))]
    const HW_CANDIDATES: &[ResolvedVideoEncoder] = &[ResolvedVideoEncoder::Nvenc, ResolvedVideoEncoder::Qsv];

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct ProbeReport {
        available: Vec<ResolvedVideoEncoder>,
        failures: Vec<(ResolvedVideoEncoder, String)>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct EncoderSelection {
        pub encoder: ResolvedVideoEncoder,
        pub fallback: bool,
        pub note: Option<String>,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ProbeWait {
        Success,
        Failed,
        TimedOut,
    }

    enum ProbeOutcome {
        Ok,
        Failed(String),
        TimedOut,
    }

    static HW_ENCODER_CACHE: OnceLock<Mutex<HashMap<PathBuf, ProbeReport>>> = OnceLock::new();

    fn hw_encoder_cache() -> &'static Mutex<HashMap<PathBuf, ProbeReport>> {
        HW_ENCODER_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn new_ffmpeg_command(ffmpeg_exe: &Path) -> Command {
        let mut cmd = Command::new(ffmpeg_exe);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd
    }

    fn parse_compiled_hw_encoders(stdout: &str) -> Vec<ResolvedVideoEncoder> {
        HW_CANDIDATES
            .iter()
            .copied()
            .filter(|enc| {
                let codec = enc.codec_name();
                stdout.lines().any(|line| line.split_whitespace().nth(1) == Some(codec))
            })
            .collect()
    }

    fn list_compiled_hw_encoders(ffmpeg_exe: &Path) -> Vec<ResolvedVideoEncoder> {
        let mut cmd = new_ffmpeg_command(ffmpeg_exe);
        cmd.args(["-hide_banner", "-encoders"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let Ok(output) = cmd.output() else {
            return Vec::new();
        };
        if !output.status.success() {
            return Vec::new();
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_compiled_hw_encoders(&stdout)
    }

    fn wait_child_with_timeout(child: &mut Child, timeout: Duration) -> ProbeWait {
        let deadline = Instant::now() + timeout;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    return if status.success() { ProbeWait::Success } else { ProbeWait::Failed };
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return ProbeWait::TimedOut;
                    }
                    std::thread::sleep(PROBE_POLL_INTERVAL);
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return ProbeWait::Failed;
                }
            }
        }
    }

    fn strip_ffmpeg_log_prefix(line: &str) -> &str {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix('[')
            && let Some((_, tail)) = rest.split_once(']')
        {
            return tail.trim();
        }
        trimmed
    }

    pub(super) fn summarize_probe_stderr(stderr: &str) -> String {
        let mut first_clean: Option<&str> = None;
        for raw in stderr.lines() {
            let clean = strip_ffmpeg_log_prefix(raw);
            if clean.is_empty() {
                continue;
            }
            if first_clean.is_none() {
                first_clean = Some(clean);
            }
            let low = clean.to_ascii_lowercase();
            let is_generic = low.starts_with("error while opening encoder")
                || low.starts_with("error initializing output")
                || low.starts_with("conversion failed");
            if !is_generic {
                return truncate_chars(clean, MAX_NOTE_CHARS);
            }
        }
        first_clean.map_or_else(|| "encoder probe failed".into(), |s| truncate_chars(s, MAX_NOTE_CHARS))
    }

    fn truncate_chars(s: &str, max_chars: usize) -> String {
        let count = s.chars().count();
        if count <= max_chars {
            return s.to_string();
        }
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }

    fn nv12_frame_byte_len(width: u32, height: u32) -> Option<usize> {
        let w = usize::try_from(width).ok()?;
        let h = usize::try_from(height).ok()?;
        let y_len = w.checked_mul(h)?;
        let uv_len = (w / 2).checked_mul(h / 2)?.checked_mul(2)?;
        y_len.checked_add(uv_len)
    }

    fn rgba_frame_byte_len(width: u32, height: u32) -> Option<usize> {
        let w = usize::try_from(width).ok()?;
        let h = usize::try_from(height).ok()?;
        w.checked_mul(h)?.checked_mul(4)
    }

    fn expected_stream_frame_len(stream_format: VideoStreamFormat, width: u32, height: u32) -> Result<usize> {
        match stream_format {
            VideoStreamFormat::H264Nv12(_) => {
                if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
                    return Err(EngineError::Other(format!(
                        "playblast NV12 requires even dimensions, got {width}x{height}"
                    )));
                }
                nv12_frame_byte_len(width, height).ok_or_else(|| {
                    EngineError::Other(format!("playblast NV12 frame size overflow for {width}x{height}"))
                })
            }
            VideoStreamFormat::AlphaRgba(_) => rgba_frame_byte_len(width, height).ok_or_else(|| {
                EngineError::Other(format!("playblast RGBA frame size overflow for {width}x{height}"))
            }),
        }
    }

    fn build_probe_nv12_black_frame() -> Vec<u8> {
        let y_len = (PROBE_FRAME_W as usize) * (PROBE_FRAME_H as usize);
        let uv_len = (PROBE_FRAME_W as usize / 2) * (PROBE_FRAME_H as usize / 2) * 2;
        let mut frame = vec![16u8; y_len + uv_len];
        if let Some(uv) = frame.get_mut(y_len..) {
            uv.fill(128u8);
        }
        frame
    }

    fn probe_hw_encoder(ffmpeg_exe: &Path, encoder: ResolvedVideoEncoder) -> ProbeOutcome {
        let mut cmd = new_ffmpeg_command(ffmpeg_exe);
        cmd.args(["-hide_banner", "-loglevel", "error"])
            .args(["-f", "rawvideo", "-pix_fmt", "nv12"])
            .args(["-video_size", &format!("{PROBE_FRAME_W}x{PROBE_FRAME_H}")])
            .args(["-framerate", "24", "-i", "pipe:0"])
            .args(["-frames:v", "1"])
            .args(ffmpeg_video_encoder_args(encoder, PlayblastVideoPreset::Balanced))
            .args(["-f", "null", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let Ok(mut child) = cmd.spawn() else {
            return ProbeOutcome::Failed("failed to spawn ffmpeg".into());
        };
        let stderr_handle = spawn_stderr_drainer(child.stderr.take());
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            let _ = stderr_handle.join();
            return ProbeOutcome::Failed("ffmpeg stdin unavailable".into());
        };
        let writer_handle = std::thread::Builder::new().name("pc-ffmpeg-probe".into()).spawn(move || {
            let frame = build_probe_nv12_black_frame();
            let _ = stdin.write_all(&frame);
            let _ = stdin.flush();
        });
        let Ok(writer_handle) = writer_handle else {
            let _ = child.kill();
            let _ = child.wait();
            let _ = stderr_handle.join();
            return ProbeOutcome::Failed("probe writer thread failed".into());
        };
        let wait_res = wait_child_with_timeout(&mut child, PROBE_TIMEOUT);
        let _ = writer_handle.join();
        let stderr_text = stderr_handle.join().unwrap_or_default();
        match wait_res {
            ProbeWait::Success => ProbeOutcome::Ok,
            ProbeWait::TimedOut => ProbeOutcome::TimedOut,
            ProbeWait::Failed => ProbeOutcome::Failed(summarize_probe_stderr(&stderr_text)),
        }
    }

    fn detect_available_hw_encoders(ffmpeg_exe: &Path) -> ProbeReport {
        let key = ffmpeg_exe.to_path_buf();
        {
            let cache = hw_encoder_cache().lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(cached) = cache.get(&key) {
                return cached.clone();
            }
        }
        let candidates = list_compiled_hw_encoders(ffmpeg_exe);
        let mut report = ProbeReport::default();
        let mut any_timed_out = false;
        for enc in candidates {
            match probe_hw_encoder(ffmpeg_exe, enc) {
                ProbeOutcome::Ok => report.available.push(enc),
                ProbeOutcome::Failed(reason) => report.failures.push((enc, reason)),
                ProbeOutcome::TimedOut => {
                    any_timed_out = true;
                    report.failures.push((enc, "probe timed out".into()));
                }
            }
        }
        if !(report.available.is_empty() && any_timed_out) {
            let mut cache = hw_encoder_cache().lock().unwrap_or_else(PoisonError::into_inner);
            cache.insert(key, report.clone());
        }
        report
    }

    fn is_driver_version_reason(reason: &str) -> bool {
        let low = reason.to_ascii_lowercase();
        low.contains("driver") || low.contains("api version") || low.contains("minimum required")
    }

    pub(super) fn auto_selection_note(
        chosen: ResolvedVideoEncoder,
        failures: &[(ResolvedVideoEncoder, String)],
    ) -> Option<String> {
        if chosen == ResolvedVideoEncoder::MediaFoundation
            && let Some((_, reason)) = failures
                .iter()
                .find(|(enc, reason)| *enc == ResolvedVideoEncoder::Nvenc && is_driver_version_reason(reason))
        {
            return Some(format!("NVENC skipped ({reason}); using Media Foundation"));
        }
        None
    }

    fn auto_cpu_fallback_note(failures: &[(ResolvedVideoEncoder, String)]) -> Option<String> {
        if let Some((enc, reason)) = failures
            .iter()
            .find(|(_, reason)| is_driver_version_reason(reason))
            .or_else(|| failures.first())
        {
            return Some(format!("GPU unavailable ({}: {reason}); using CPU", enc.codec_name()));
        }
        Some("no GPU encoder available; using CPU".into())
    }

    fn pick_explicit_hw(report: &ProbeReport, target: ResolvedVideoEncoder) -> EncoderSelection {
        if report.available.contains(&target) {
            return EncoderSelection { encoder: target, fallback: false, note: None };
        }
        let note = match report.failures.iter().find(|(enc, _)| *enc == target) {
            Some((_, reason)) => format!("{} unavailable ({reason}); using CPU", target.codec_name()),
            None => format!("{} not available in FFmpeg; using CPU", target.codec_name()),
        };
        EncoderSelection { encoder: ResolvedVideoEncoder::Cpu, fallback: true, note: Some(note) }
    }

    pub(crate) fn select_video_encoder(
        ffmpeg_exe: &Path,
        requested: VideoEncoderChoice,
        width: u32,
        height: u32,
    ) -> EncoderSelection {
        if requested == VideoEncoderChoice::Cpu {
            return EncoderSelection { encoder: ResolvedVideoEncoder::Cpu, fallback: false, note: None };
        }
        if !hw_encoder_dimensions_supported(width, height) {
            return EncoderSelection {
                encoder: ResolvedVideoEncoder::Cpu,
                fallback: true,
                note: Some(format!("{width}x{height} outside GPU limits (160..=4096); using CPU")),
            };
        }
        let report = detect_available_hw_encoders(ffmpeg_exe);
        match requested {
            VideoEncoderChoice::Cpu => EncoderSelection { encoder: ResolvedVideoEncoder::Cpu, fallback: false, note: None },
            VideoEncoderChoice::Auto => match report.available.first().copied() {
                Some(enc) => EncoderSelection {
                    encoder: enc,
                    fallback: false,
                    note: auto_selection_note(enc, &report.failures),
                },
                None => EncoderSelection {
                    encoder: ResolvedVideoEncoder::Cpu,
                    fallback: !report.failures.is_empty(),
                    note: auto_cpu_fallback_note(&report.failures),
                },
            },
            VideoEncoderChoice::Nvenc => pick_explicit_hw(&report, ResolvedVideoEncoder::Nvenc),
            VideoEncoderChoice::Amf => pick_explicit_hw(&report, ResolvedVideoEncoder::Amf),
            VideoEncoderChoice::Qsv => pick_explicit_hw(&report, ResolvedVideoEncoder::Qsv),
            VideoEncoderChoice::MediaFoundation => pick_explicit_hw(&report, ResolvedVideoEncoder::MediaFoundation),
            VideoEncoderChoice::VideoToolbox => pick_explicit_hw(&report, ResolvedVideoEncoder::VideoToolbox),
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) struct EncodeProgressRange {
        pub start_frac: f32,
        pub end_frac: f32,
        pub global_offset: usize,
        pub global_total: usize,
        pub chunk_index: Option<(usize, usize)>,
    }

    pub(crate) struct VideoEncodeSpec<'a> {
        pub ffmpeg_exe: &'a Path,
        pub out_path: &'a Path,
        pub wav_path: Option<&'a Path>,
        pub width: u32,
        pub height: u32,
        pub fps_num: u32,
        pub fps_den: u32,
        pub stream_format: VideoStreamFormat,
        pub video_preset: PlayblastVideoPreset,
        pub total_frames: usize,
        pub progress: Option<EncodeProgressRange>,
    }

    fn spawn_ffmpeg(spec: &VideoEncodeSpec<'_>) -> Result<Child> {
        let mut cmd = new_ffmpeg_command(spec.ffmpeg_exe);
        let fps_arg = if spec.fps_den == 1 {
            format!("{}", spec.fps_num)
        } else {
            format!("{}/{}", spec.fps_num, spec.fps_den)
        };
        cmd.arg("-y").args(["-f", "rawvideo"]);
        match spec.stream_format {
            VideoStreamFormat::H264Nv12(_) => {
                cmd.args(["-pix_fmt", "nv12"]).args(BT709_COLOR_ARGS);
            }
            VideoStreamFormat::AlphaRgba(_) => {
                cmd.args(["-pix_fmt", "rgba"]);
            }
        }
        cmd.args(["-video_size", &format!("{}x{}", spec.width, spec.height)])
            .args(["-framerate", &fps_arg])
            .args(["-i", "pipe:0"]);
        if let Some(wav) = spec.wav_path {
            cmd.arg("-i").arg(wav);
        }
        match spec.stream_format {
            VideoStreamFormat::H264Nv12(encoder) => {
                cmd.args(ffmpeg_video_encoder_args(encoder, spec.video_preset))
                    .args(["-movflags", "+faststart"]);
                if spec.wav_path.is_some() {
                    cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
                }
                cmd.args(BT709_COLOR_ARGS);
            }
            VideoStreamFormat::AlphaRgba(AlphaVideoCodec::ProRes4444) => {
                cmd.args(ffmpeg_alpha_video_encoder_args(AlphaVideoCodec::ProRes4444, spec.video_preset))
                    .args(["-movflags", "+faststart"]);
                if spec.wav_path.is_some() {
                    cmd.args(["-c:a", "pcm_s16le", "-shortest"]);
                }
            }
            VideoStreamFormat::AlphaRgba(AlphaVideoCodec::Vp9Alpha) => {
                cmd.args(ffmpeg_alpha_video_encoder_args(AlphaVideoCodec::Vp9Alpha, spec.video_preset));
                if spec.wav_path.is_some() {
                    cmd.args(["-c:a", "libopus", "-b:a", "160k", "-shortest"]);
                }
            }
        }
        cmd.arg(spec.out_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        cmd.spawn()
            .map_err(|e| EngineError::Other(format!("failed to start ffmpeg (`{}`): {e}", spec.ffmpeg_exe.display())))
    }

    fn spawn_stderr_drainer(stderr: Option<std::process::ChildStderr>) -> JoinHandle<String> {
        std::thread::Builder::new()
            .name("pc-ffmpeg-stderr".into())
            .spawn(move || {
                let Some(mut pipe) = stderr else {
                    return String::new();
                };
                let mut captured = Vec::new();
                let mut buf = [0u8; 2048];
                while let Ok(n) = pipe.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    if captured.len() < MAX_STDERR_BYTES {
                        let room = MAX_STDERR_BYTES - captured.len();
                        let take = n.min(room);
                        if let Some(slice) = buf.get(..take) {
                            captured.extend_from_slice(slice);
                        }
                    }
                }
                String::from_utf8_lossy(&captured).trim().to_string()
            })
            .unwrap_or_else(|_| std::thread::spawn(String::new))
    }

    fn abort_ffmpeg(
        writer: Option<BufWriter<ChildStdin>>,
        rx: Receiver<Result<Arc<Vec<u8>>>>,
        mut child: Child,
        stderr_handle: JoinHandle<String>,
        render_handle: JoinHandle<()>,
        out_path: &Path,
    ) {
        drop(rx);
        drop(writer);
        let _ = child.kill();
        let _ = child.wait();
        let _ = stderr_handle.join();
        let _ = render_handle.join();
        let _ = std::fs::remove_file(out_path);
    }

    fn report_encode_progress(spec: &VideoEncodeSpec<'_>, written: usize, total: usize, ctx: &JobCtx) {
        if let Some(range) = spec.progress {
            let local = written as f32 / total.max(1) as f32;
            let frac = (range.start_frac + (range.end_frac - range.start_frac) * local).clamp(0.0, 0.99);
            let done = range.global_offset.saturating_add(written);
            let gtotal = range.global_total.max(1);
            let msg = match range.chunk_index {
                Some((ci, ct)) => format!("Chunk {ci} / {ct}: encoding frame {done} / {gtotal}..."),
                None => format!("Encoding frame {done} / {gtotal}..."),
            };
            ctx.progress(frac, &msg);
        } else {
            let frac = 0.10 + 0.85 * (written as f32 / total.max(1) as f32);
            ctx.progress(frac, &format!("Encoding frame {written} / {total}..."));
        }
    }

    fn report_finalize_progress(spec: &VideoEncodeSpec<'_>, ctx: &JobCtx) {
        if let Some(range) = spec.progress {
            let msg = match range.chunk_index {
                Some((ci, ct)) => format!("Finalizing chunk {ci} / {ct}..."),
                None => "Finalizing video...".to_string(),
            };
            ctx.progress(range.end_frac.clamp(0.0, 0.99), &msg);
        } else {
            ctx.progress(0.96, "Finalizing video...");
        }
    }

    fn finalize_ffmpeg(
        mut writer: BufWriter<ChildStdin>,
        mut child: Child,
        stderr_handle: JoinHandle<String>,
        render_handle: JoinHandle<()>,
        spec: &VideoEncodeSpec<'_>,
        rx: Receiver<Result<Arc<Vec<u8>>>>,
        ctx: &JobCtx,
    ) -> Result<()> {
        if let Err(e) = writer.flush() {
            let err_msg = format!("flush ffmpeg pipe failed: {e}");
            abort_ffmpeg(Some(writer), rx, child, stderr_handle, render_handle, spec.out_path);
            return Err(EngineError::Other(err_msg));
        }
        drop(writer);
        drop(rx);
        let _ = render_handle.join();
        report_finalize_progress(spec, ctx);

        let status = child
            .wait()
            .map_err(|e| EngineError::Other(format!("wait for ffmpeg failed: {e}")))?;
        let stderr_text = stderr_handle.join().unwrap_or_default();
        if ctx.cancelled() {
            let _ = std::fs::remove_file(spec.out_path);
            return Err(EngineError::Cancelled);
        }
        if !status.success() {
            let _ = std::fs::remove_file(spec.out_path);
            let detail = if stderr_text.is_empty() {
                format!("ffmpeg exited with status {status}")
            } else {
                format!("ffmpeg failed ({status}): {stderr_text}")
            };
            return Err(EngineError::Other(detail));
        }
        Ok(())
    }

    pub(crate) fn stream_frames_to_ffmpeg(
        spec: &VideoEncodeSpec<'_>,
        rx: Receiver<Result<Arc<Vec<u8>>>>,
        render_handle: JoinHandle<()>,
        ctx: &JobCtx,
    ) -> Result<()> {
        let expected_frame_len = match expected_stream_frame_len(spec.stream_format, spec.width, spec.height) {
            Ok(len) => len,
            Err(err) => {
                drop(rx);
                let _ = render_handle.join();
                return Err(err);
            }
        };
        if let Some(parent) = spec.out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", parent.display())))?;
        }
        let mut child = spawn_ffmpeg(spec)?;
        let stderr_handle = spawn_stderr_drainer(child.stderr.take());
        let Some(stdin) = child.stdin.take() else {
            abort_ffmpeg(None, rx, child, stderr_handle, render_handle, spec.out_path);
            return Err(EngineError::Other("ffmpeg stdin pipe unavailable".into()));
        };
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, stdin);
        let mut written = 0usize;
        let total = spec.total_frames.max(1);

        loop {
            if ctx.cancelled() {
                abort_ffmpeg(Some(writer), rx, child, stderr_handle, render_handle, spec.out_path);
                return Err(EngineError::Cancelled);
            }
            let Ok(frame_res) = rx.recv() else {
                break;
            };
            let bytes = match frame_res {
                Ok(b) => b,
                Err(err) => {
                    abort_ffmpeg(Some(writer), rx, child, stderr_handle, render_handle, spec.out_path);
                    return Err(err);
                }
            };
            if bytes.len() != expected_frame_len {
                let kind = match spec.stream_format {
                    VideoStreamFormat::H264Nv12(_) => "NV12",
                    VideoStreamFormat::AlphaRgba(_) => "RGBA",
                };
                let err_msg = format!(
                    "playblast {kind} frame size mismatch: got {} bytes, expected {} ({}x{} {kind})",
                    bytes.len(),
                    expected_frame_len,
                    spec.width,
                    spec.height
                );
                abort_ffmpeg(Some(writer), rx, child, stderr_handle, render_handle, spec.out_path);
                return Err(EngineError::Other(err_msg));
            }
            if let Err(e) = writer.write_all(&bytes) {
                let err_msg = format!("write frame to ffmpeg failed: {e}");
                abort_ffmpeg(Some(writer), rx, child, stderr_handle, render_handle, spec.out_path);
                return Err(EngineError::Other(err_msg));
            }
            written += 1;
            report_encode_progress(spec, written, total, ctx);
        }

        finalize_ffmpeg(writer, child, stderr_handle, render_handle, spec, rx, ctx)
    }

    fn write_concat_list_file(chunk_paths: &[PathBuf]) -> Result<PathBuf> {
        let chunk_dir = chunk_paths
            .first()
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let list_path = chunk_dir.join("concat_list.txt");
        let cwd = std::env::current_dir().ok();
        let mut content = String::new();
        for p in chunk_paths {
            let resolved = if p.is_absolute() {
                p.clone()
            } else if let Some(base) = cwd.as_ref() {
                base.join(p)
            } else {
                p.clone()
            };
            content.push_str(&super::format_ffmpeg_concat_entry(&resolved));
            content.push('\n');
        }
        std::fs::write(&list_path, content)
            .map_err(|e| EngineError::Other(format!("write `{}`: {e}", list_path.display())))?;
        Ok(list_path)
    }

    fn wait_concat_child(
        mut child: Child,
        stderr_handle: JoinHandle<String>,
        out_path: &Path,
        ctx: &JobCtx,
    ) -> Result<()> {
        let status = loop {
            if ctx.cancelled() {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stderr_handle.join();
                let _ = std::fs::remove_file(out_path);
                return Err(EngineError::Cancelled);
            }
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stderr_handle.join();
                    let _ = std::fs::remove_file(out_path);
                    return Err(EngineError::Other(format!("wait for ffmpeg concat failed: {e}")));
                }
            }
        };
        let stderr_text = stderr_handle.join().unwrap_or_default();
        if ctx.cancelled() {
            let _ = std::fs::remove_file(out_path);
            return Err(EngineError::Cancelled);
        }
        if !status.success() {
            let _ = std::fs::remove_file(out_path);
            let detail = if stderr_text.is_empty() {
                format!("ffmpeg concat exited with status {status}")
            } else {
                format!("ffmpeg concat failed ({status}): {stderr_text}")
            };
            return Err(EngineError::Other(detail));
        }
        Ok(())
    }

    /// Stream-copies ordered video chunks into `out_path` via FFmpeg's concat demuxer without
    /// re-encoding video, optionally muxing `wav_path` with format-appropriate audio.
    pub(in crate::cmd::playblast_cmds) fn concat_video_chunks(
        ffmpeg_exe: &Path,
        chunk_paths: &[PathBuf],
        wav_path: Option<&Path>,
        out_path: &Path,
        fmt: PlayblastFormat,
        ctx: &JobCtx,
    ) -> Result<()> {
        if chunk_paths.is_empty() {
            return Err(EngineError::Other("no video chunks to concatenate".into()));
        }
        ctx.check()?;
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", parent.display())))?;
        }
        let list_path = write_concat_list_file(chunk_paths)?;

        let mut cmd = new_ffmpeg_command(ffmpeg_exe);
        cmd.arg("-y")
            .args(["-f", "concat", "-safe", "0", "-i"])
            .arg(&list_path);
        if let Some(wav) = wav_path {
            cmd.arg("-i").arg(wav);
        }
        cmd.args(["-c:v", "copy"]);
        match fmt {
            PlayblastFormat::WebmVp9Alpha => {
                if wav_path.is_some() {
                    cmd.args(["-c:a", "libopus", "-b:a", "160k", "-shortest"]);
                }
            }
            PlayblastFormat::MovProRes4444 => {
                if wav_path.is_some() {
                    cmd.args(["-c:a", "pcm_s16le", "-shortest"]);
                }
                cmd.args(["-movflags", "+faststart"]);
            }
            _ => {
                if wav_path.is_some() {
                    cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
                }
                cmd.args(["-movflags", "+faststart"]);
            }
        }
        cmd.arg(out_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| EngineError::Other(format!("failed to start ffmpeg concat (`{}`): {e}", ffmpeg_exe.display())))?;
        let stderr_handle = spawn_stderr_drainer(child.stderr.take());
        wait_concat_child(child, stderr_handle, out_path, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn ffmpeg_video_encoder_args_matches_all_encoders_and_presets() {
        assert_eq!(ResolvedVideoEncoder::Cpu.codec_name(), "libx264");
        assert_eq!(ResolvedVideoEncoder::Nvenc.codec_name(), "h264_nvenc");
        assert_eq!(ResolvedVideoEncoder::Amf.codec_name(), "h264_amf");
        assert_eq!(ResolvedVideoEncoder::Qsv.codec_name(), "h264_qsv");
        assert_eq!(ResolvedVideoEncoder::MediaFoundation.codec_name(), "h264_mf");
        assert_eq!(ResolvedVideoEncoder::VideoToolbox.codec_name(), "h264_videotoolbox");

        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Cpu, PlayblastVideoPreset::Fast),
            s(&["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "22"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Cpu, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "faster", "-crf", "19"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Cpu, PlayblastVideoPreset::High),
            s(&["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "17"])
        );

        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Nvenc, PlayblastVideoPreset::Fast),
            s(&["-c:v", "h264_nvenc", "-pix_fmt", "nv12", "-preset", "p2", "-rc", "vbr", "-cq", "24", "-b:v", "0"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Nvenc, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "h264_nvenc", "-pix_fmt", "nv12", "-preset", "p4", "-rc", "vbr", "-cq", "20", "-b:v", "0"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Nvenc, PlayblastVideoPreset::High),
            s(&["-c:v", "h264_nvenc", "-pix_fmt", "nv12", "-preset", "p6", "-rc", "vbr", "-cq", "17", "-b:v", "0"])
        );

        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Amf, PlayblastVideoPreset::Fast),
            s(&["-c:v", "h264_amf", "-pix_fmt", "nv12", "-quality", "speed", "-rc", "cqp", "-qp_i", "24", "-qp_p", "24"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Amf, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "h264_amf", "-pix_fmt", "nv12", "-quality", "balanced", "-rc", "cqp", "-qp_i", "20", "-qp_p", "20"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Amf, PlayblastVideoPreset::High),
            s(&["-c:v", "h264_amf", "-pix_fmt", "nv12", "-quality", "quality", "-rc", "cqp", "-qp_i", "17", "-qp_p", "17"])
        );

        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Qsv, PlayblastVideoPreset::Fast),
            s(&["-c:v", "h264_qsv", "-pix_fmt", "nv12", "-preset", "veryfast", "-global_quality", "24"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Qsv, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "h264_qsv", "-pix_fmt", "nv12", "-preset", "faster", "-global_quality", "20"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Qsv, PlayblastVideoPreset::High),
            s(&["-c:v", "h264_qsv", "-pix_fmt", "nv12", "-preset", "medium", "-global_quality", "17"])
        );

        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::MediaFoundation, PlayblastVideoPreset::Fast),
            s(&["-c:v", "h264_mf", "-hw_encoding", "1", "-pix_fmt", "nv12", "-rate_control", "quality", "-quality", "65"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::MediaFoundation, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "h264_mf", "-hw_encoding", "1", "-pix_fmt", "nv12", "-rate_control", "quality", "-quality", "80"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::MediaFoundation, PlayblastVideoPreset::High),
            s(&["-c:v", "h264_mf", "-hw_encoding", "1", "-pix_fmt", "nv12", "-rate_control", "quality", "-quality", "92"])
        );

        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::VideoToolbox, PlayblastVideoPreset::Fast),
            s(&["-c:v", "h264_videotoolbox", "-pix_fmt", "nv12", "-q:v", "55"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::VideoToolbox, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "h264_videotoolbox", "-pix_fmt", "nv12", "-q:v", "70"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::VideoToolbox, PlayblastVideoPreset::High),
            s(&["-c:v", "h264_videotoolbox", "-pix_fmt", "nv12", "-q:v", "85"])
        );
    }

    #[test]
    fn hw_encoder_dimensions_guard_rejects_tiny_and_over_4k() {
        assert!(!hw_encoder_dimensions_supported(18, 16));
        assert!(!hw_encoder_dimensions_supported(159, 160));
        assert!(!hw_encoder_dimensions_supported(160, 159));
        assert!(!hw_encoder_dimensions_supported(8192, 4320));
        assert!(!hw_encoder_dimensions_supported(4097, 1080));
        assert!(!hw_encoder_dimensions_supported(1920, 4097));
        assert!(hw_encoder_dimensions_supported(160, 160));
        assert!(hw_encoder_dimensions_supported(1920, 1080));
        assert!(hw_encoder_dimensions_supported(4096, 4096));

        #[cfg(not(target_arch = "wasm32"))]
        {
            let bogus = Path::new("nonexistent-ffmpeg-binary");
            let cpu_ok = native::select_video_encoder(bogus, VideoEncoderChoice::Cpu, 1920, 1080);
            assert_eq!((cpu_ok.encoder, cpu_ok.fallback, cpu_ok.note), (ResolvedVideoEncoder::Cpu, false, None));

            let cpu_small = native::select_video_encoder(bogus, VideoEncoderChoice::Cpu, 18, 16);
            assert_eq!((cpu_small.encoder, cpu_small.fallback, cpu_small.note), (ResolvedVideoEncoder::Cpu, false, None));

            let auto_small = native::select_video_encoder(bogus, VideoEncoderChoice::Auto, 18, 16);
            assert_eq!((auto_small.encoder, auto_small.fallback), (ResolvedVideoEncoder::Cpu, true));
            assert!(auto_small.note.is_some());

            let nvenc_8k = native::select_video_encoder(bogus, VideoEncoderChoice::Nvenc, 8192, 4320);
            assert_eq!((nvenc_8k.encoder, nvenc_8k.fallback), (ResolvedVideoEncoder::Cpu, true));
            assert!(nvenc_8k.note.is_some());

            let reason = native::summarize_probe_stderr(
                "[h264_nvenc @ 0x123] Driver does not support the required nvenc API version. Required: 12.2 Found: 12.1\n\
                 [vost#0:0/h264_nvenc @ 0x456] Error while opening encoder",
            );
            assert!(reason.contains("Driver does not support"));
            let mf_note = native::auto_selection_note(
                ResolvedVideoEncoder::MediaFoundation,
                &[(ResolvedVideoEncoder::Nvenc, reason)],
            );
            assert!(mf_note.as_deref().is_some_and(|n| n.contains("Media Foundation")));
        }
    }

    #[test]
    fn format_ffmpeg_concat_entry_escapes_windows_paths_and_quotes() {
        let win_path = Path::new(r"D:\My Projects\Director's Cut\shot 01\chunk_0000.mp4");
        assert_eq!(
            format_ffmpeg_concat_entry(win_path),
            r"file 'D:/My Projects/Director'\''s Cut/shot 01/chunk_0000.mp4'"
        );

        let multi_quote = Path::new(r"C:\a'b'c\chunk_0001.mov");
        assert_eq!(
            format_ffmpeg_concat_entry(multi_quote),
            r"file 'C:/a'\''b'\''c/chunk_0001.mov'"
        );

        let unix_path = Path::new("/tmp/renders/chunk 0002.mp4");
        assert_eq!(
            format_ffmpeg_concat_entry(unix_path),
            "file '/tmp/renders/chunk 0002.mp4'"
        );
    }

    #[test]
    fn alpha_video_encoder_args_prores4444_and_vp9_alpha_presets() {
        assert_eq!(AlphaVideoCodec::ProRes4444.codec_name(), "prores_ks");
        assert_eq!(AlphaVideoCodec::Vp9Alpha.codec_name(), "libvpx-vp9");

        let expected_prores = s(&[
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-pix_fmt",
            "yuva444p10le",
            "-alpha_bits",
            "16",
            "-vendor",
            "apl0",
        ]);
        for preset in [PlayblastVideoPreset::Fast, PlayblastVideoPreset::Balanced, PlayblastVideoPreset::High] {
            assert_eq!(ffmpeg_alpha_video_encoder_args(AlphaVideoCodec::ProRes4444, preset), expected_prores);
        }

        assert_eq!(
            ffmpeg_alpha_video_encoder_args(AlphaVideoCodec::Vp9Alpha, PlayblastVideoPreset::Fast),
            s(&[
                "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0",
                "-b:v", "0", "-crf", "32", "-deadline", "good", "-cpu-used", "4"
            ])
        );
        assert_eq!(
            ffmpeg_alpha_video_encoder_args(AlphaVideoCodec::Vp9Alpha, PlayblastVideoPreset::Balanced),
            s(&[
                "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0",
                "-b:v", "0", "-crf", "26", "-deadline", "good", "-cpu-used", "2"
            ])
        );
        assert_eq!(
            ffmpeg_alpha_video_encoder_args(AlphaVideoCodec::Vp9Alpha, PlayblastVideoPreset::High),
            s(&[
                "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0",
                "-b:v", "0", "-crf", "18", "-deadline", "good", "-cpu-used", "1"
            ])
        );
    }
}
