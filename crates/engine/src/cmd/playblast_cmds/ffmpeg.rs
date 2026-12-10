//! FFmpeg discovery, Windows-hardened process spawning (`CREATE_NO_WINDOW`), bounded-channel
//! raw RGB24 streaming, stderr draining, and clean partial-file teardown on Cancel.

use std::path::{Path, PathBuf};

use super::PlayblastVideoPreset;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoEncoderChoice {
    #[default]
    Auto,
    Cpu,
    Nvenc,
    Amf,
    Qsv,
}

impl VideoEncoderChoice {
    pub(super) fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            "nvenc" => Some(Self::Nvenc),
            "amf" => Some(Self::Amf),
            "qsv" => Some(Self::Qsv),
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
}

impl ResolvedVideoEncoder {
    pub fn codec_name(self) -> &'static str {
        match self {
            Self::Cpu => "libx264",
            Self::Nvenc => "h264_nvenc",
            Self::Amf => "h264_amf",
            Self::Qsv => "h264_qsv",
        }
    }
}

/// Returns FFmpeg video encoder CLI arguments (after `-i` inputs) for `encoder` and `preset`.
pub fn ffmpeg_video_encoder_args(encoder: ResolvedVideoEncoder, preset: PlayblastVideoPreset) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "-c:v".into(),
        encoder.codec_name().into(),
        "-pix_fmt".into(),
        "yuv420p".into(),
    ];
    match encoder {
        ResolvedVideoEncoder::Cpu => {
            let (p, crf) = preset.ffmpeg_preset_and_crf();
            args.extend(["-preset", p, "-crf"].into_iter().map(str::to_string));
            args.push(crf.to_string());
        }
        ResolvedVideoEncoder::Nvenc => {
            let (p, cq) = match preset {
                PlayblastVideoPreset::Fast => ("p2", "24"),
                PlayblastVideoPreset::Balanced => ("p4", "20"),
                PlayblastVideoPreset::High => ("p6", "17"),
            };
            args.extend(["-preset", p, "-rc", "vbr", "-cq", cq, "-b:v", "0"].into_iter().map(str::to_string));
        }
        ResolvedVideoEncoder::Amf => {
            let (q, qp) = match preset {
                PlayblastVideoPreset::Fast => ("speed", "24"),
                PlayblastVideoPreset::Balanced => ("balanced", "20"),
                PlayblastVideoPreset::High => ("quality", "17"),
            };
            args.extend(["-quality", q, "-rc", "cqp", "-qp_i", qp, "-qp_p", qp].into_iter().map(str::to_string));
        }
        ResolvedVideoEncoder::Qsv => {
            let (p, gq) = match preset {
                PlayblastVideoPreset::Fast => ("veryfast", "24"),
                PlayblastVideoPreset::Balanced => ("faster", "20"),
                PlayblastVideoPreset::High => ("medium", "17"),
            };
            args.extend(["-preset", p, "-global_quality", gq].into_iter().map(str::to_string));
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

#[cfg(not(target_arch = "wasm32"))]
pub(super) mod native {
    use std::collections::HashMap;
    use std::io::{BufWriter, Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Child, ChildStdin, Command, Stdio};
    use std::sync::mpsc::Receiver;
    use std::sync::{Arc, Mutex, OnceLock, PoisonError};
    use std::thread::JoinHandle;
    use std::time::{Duration, Instant};

    use super::{
        PlayblastVideoPreset, ResolvedVideoEncoder, VideoEncoderChoice, ffmpeg_video_encoder_args,
        hw_encoder_dimensions_supported,
    };
    use crate::jobs::JobCtx;
    use crate::{EngineError, Result};

    const MAX_STDERR_BYTES: usize = 8192;
    const PROBE_FRAME_W: u32 = 256;
    const PROBE_FRAME_H: u32 = 256;
    const PROBE_TIMEOUT: Duration = Duration::from_secs(3);
    const PROBE_POLL_INTERVAL: Duration = Duration::from_millis(15);
    const HW_CANDIDATES: [ResolvedVideoEncoder; 3] = [
        ResolvedVideoEncoder::Nvenc,
        ResolvedVideoEncoder::Amf,
        ResolvedVideoEncoder::Qsv,
    ];

    static HW_ENCODER_CACHE: OnceLock<Mutex<HashMap<PathBuf, Vec<ResolvedVideoEncoder>>>> = OnceLock::new();

    fn hw_encoder_cache() -> &'static Mutex<HashMap<PathBuf, Vec<ResolvedVideoEncoder>>> {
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
            .into_iter()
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

    fn wait_child_with_timeout(child: &mut Child, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            match child.try_wait() {
                Ok(Some(status)) => return status.success(),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        let _ = child.kill();
                        let _ = child.wait();
                        return false;
                    }
                    std::thread::sleep(PROBE_POLL_INTERVAL);
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
            }
        }
    }

    fn probe_hw_encoder(ffmpeg_exe: &Path, encoder: ResolvedVideoEncoder) -> bool {
        let mut cmd = new_ffmpeg_command(ffmpeg_exe);
        cmd.args(["-hide_banner", "-loglevel", "error"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24"])
            .args(["-video_size", &format!("{PROBE_FRAME_W}x{PROBE_FRAME_H}")])
            .args(["-framerate", "24", "-i", "pipe:0"])
            .args(["-frames:v", "1", "-c:v", encoder.codec_name(), "-pix_fmt", "yuv420p"])
            .args(["-f", "null", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let Ok(mut child) = cmd.spawn() else {
            return false;
        };
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return false;
        };
        let writer_handle = std::thread::Builder::new().name("pc-ffmpeg-probe".into()).spawn(move || {
            let frame = vec![0u8; (PROBE_FRAME_W as usize) * (PROBE_FRAME_H as usize) * 3];
            let _ = stdin.write_all(&frame);
            let _ = stdin.flush();
        });
        let Ok(writer_handle) = writer_handle else {
            let _ = child.kill();
            let _ = child.wait();
            return false;
        };
        let ok = wait_child_with_timeout(&mut child, PROBE_TIMEOUT);
        let _ = writer_handle.join();
        ok
    }

    fn detect_available_hw_encoders(ffmpeg_exe: &Path) -> Vec<ResolvedVideoEncoder> {
        let key = ffmpeg_exe.to_path_buf();
        {
            let cache = hw_encoder_cache().lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(cached) = cache.get(&key) {
                return cached.clone();
            }
        }
        let candidates = list_compiled_hw_encoders(ffmpeg_exe);
        let available: Vec<ResolvedVideoEncoder> = candidates
            .into_iter()
            .filter(|&enc| probe_hw_encoder(ffmpeg_exe, enc))
            .collect();
        let mut cache = hw_encoder_cache().lock().unwrap_or_else(PoisonError::into_inner);
        cache.insert(key, available.clone());
        available
    }

    fn pick_explicit_hw(available: &[ResolvedVideoEncoder], target: ResolvedVideoEncoder) -> (ResolvedVideoEncoder, bool) {
        if available.contains(&target) {
            (target, false)
        } else {
            (ResolvedVideoEncoder::Cpu, true)
        }
    }

    pub(in crate::cmd::playblast_cmds) fn select_video_encoder(
        ffmpeg_exe: &Path,
        requested: VideoEncoderChoice,
        width: u32,
        height: u32,
    ) -> (ResolvedVideoEncoder, bool) {
        if requested == VideoEncoderChoice::Cpu {
            return (ResolvedVideoEncoder::Cpu, false);
        }
        if !hw_encoder_dimensions_supported(width, height) {
            return (ResolvedVideoEncoder::Cpu, requested != VideoEncoderChoice::Cpu);
        }
        let available = detect_available_hw_encoders(ffmpeg_exe);
        match requested {
            VideoEncoderChoice::Cpu => (ResolvedVideoEncoder::Cpu, false),
            VideoEncoderChoice::Auto => available
                .first()
                .copied()
                .map_or((ResolvedVideoEncoder::Cpu, false), |enc| (enc, false)),
            VideoEncoderChoice::Nvenc => pick_explicit_hw(&available, ResolvedVideoEncoder::Nvenc),
            VideoEncoderChoice::Amf => pick_explicit_hw(&available, ResolvedVideoEncoder::Amf),
            VideoEncoderChoice::Qsv => pick_explicit_hw(&available, ResolvedVideoEncoder::Qsv),
        }
    }

    pub(in crate::cmd::playblast_cmds) struct VideoEncodeSpec<'a> {
        pub ffmpeg_exe: &'a Path,
        pub out_path: &'a Path,
        pub wav_path: Option<&'a Path>,
        pub width: u32,
        pub height: u32,
        pub fps_num: u32,
        pub fps_den: u32,
        pub encoder: ResolvedVideoEncoder,
        pub video_preset: PlayblastVideoPreset,
        pub total_frames: usize,
    }

    fn spawn_ffmpeg(spec: &VideoEncodeSpec<'_>) -> Result<Child> {
        let mut cmd = new_ffmpeg_command(spec.ffmpeg_exe);
        let fps_arg = if spec.fps_den == 1 {
            format!("{}", spec.fps_num)
        } else {
            format!("{}/{}", spec.fps_num, spec.fps_den)
        };
        cmd.arg("-y")
            .args(["-f", "rawvideo"])
            .args(["-pix_fmt", "rgb24"])
            .args(["-video_size", &format!("{}x{}", spec.width, spec.height)])
            .args(["-framerate", &fps_arg])
            .args(["-i", "pipe:0"]);
        if let Some(wav) = spec.wav_path {
            cmd.arg("-i").arg(wav);
        }
        cmd.args(ffmpeg_video_encoder_args(spec.encoder, spec.video_preset))
            .args(["-movflags", "+faststart"]);
        if spec.wav_path.is_some() {
            cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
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

    fn finalize_ffmpeg(
        mut writer: BufWriter<ChildStdin>,
        mut child: Child,
        stderr_handle: JoinHandle<String>,
        render_handle: JoinHandle<()>,
        out_path: &Path,
        rx: Receiver<Result<Arc<Vec<u8>>>>,
        ctx: &JobCtx,
    ) -> Result<()> {
        if let Err(e) = writer.flush() {
            let err_msg = format!("flush ffmpeg pipe failed: {e}");
            abort_ffmpeg(Some(writer), rx, child, stderr_handle, render_handle, out_path);
            return Err(EngineError::Other(err_msg));
        }
        drop(writer);
        drop(rx);
        let _ = render_handle.join();
        ctx.progress(0.96, "Finalizing video...");

        let status = child
            .wait()
            .map_err(|e| EngineError::Other(format!("wait for ffmpeg failed: {e}")))?;
        let stderr_text = stderr_handle.join().unwrap_or_default();
        if ctx.cancelled() {
            let _ = std::fs::remove_file(out_path);
            return Err(EngineError::Cancelled);
        }
        if !status.success() {
            let _ = std::fs::remove_file(out_path);
            let detail = if stderr_text.is_empty() {
                format!("ffmpeg exited with status {status}")
            } else {
                format!("ffmpeg failed ({status}): {stderr_text}")
            };
            return Err(EngineError::Other(detail));
        }
        Ok(())
    }

    pub(in crate::cmd::playblast_cmds) fn stream_frames_to_ffmpeg(
        spec: &VideoEncodeSpec<'_>,
        rx: Receiver<Result<Arc<Vec<u8>>>>,
        render_handle: JoinHandle<()>,
        ctx: &JobCtx,
    ) -> Result<()> {
        let Some(expected_rgb24_len) = (spec.width as usize)
            .checked_mul(spec.height as usize)
            .and_then(|px| px.checked_mul(3))
        else {
            drop(rx);
            let _ = render_handle.join();
            return Err(EngineError::Other(format!(
                "playblast RGB24 frame size overflow for {}x{}",
                spec.width, spec.height
            )));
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
            if bytes.len() != expected_rgb24_len {
                let err_msg = format!(
                    "playblast RGB24 frame size mismatch: got {} bytes, expected {} ({}x{}x3)",
                    bytes.len(),
                    expected_rgb24_len,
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
            let frac = 0.10 + 0.85 * (written as f32 / total as f32);
            ctx.progress(frac, &format!("Encoding frame {written} / {total}..."));
        }

        finalize_ffmpeg(writer, child, stderr_handle, render_handle, spec.out_path, rx, ctx)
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
            s(&["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-preset", "p2", "-rc", "vbr", "-cq", "24", "-b:v", "0"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Nvenc, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-preset", "p4", "-rc", "vbr", "-cq", "20", "-b:v", "0"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Nvenc, PlayblastVideoPreset::High),
            s(&["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-preset", "p6", "-rc", "vbr", "-cq", "17", "-b:v", "0"])
        );

        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Amf, PlayblastVideoPreset::Fast),
            s(&["-c:v", "h264_amf", "-pix_fmt", "yuv420p", "-quality", "speed", "-rc", "cqp", "-qp_i", "24", "-qp_p", "24"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Amf, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "h264_amf", "-pix_fmt", "yuv420p", "-quality", "balanced", "-rc", "cqp", "-qp_i", "20", "-qp_p", "20"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Amf, PlayblastVideoPreset::High),
            s(&["-c:v", "h264_amf", "-pix_fmt", "yuv420p", "-quality", "quality", "-rc", "cqp", "-qp_i", "17", "-qp_p", "17"])
        );

        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Qsv, PlayblastVideoPreset::Fast),
            s(&["-c:v", "h264_qsv", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-global_quality", "24"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Qsv, PlayblastVideoPreset::Balanced),
            s(&["-c:v", "h264_qsv", "-pix_fmt", "yuv420p", "-preset", "faster", "-global_quality", "20"])
        );
        assert_eq!(
            ffmpeg_video_encoder_args(ResolvedVideoEncoder::Qsv, PlayblastVideoPreset::High),
            s(&["-c:v", "h264_qsv", "-pix_fmt", "yuv420p", "-preset", "medium", "-global_quality", "17"])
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
            assert_eq!(native::select_video_encoder(bogus, VideoEncoderChoice::Cpu, 1920, 1080), (ResolvedVideoEncoder::Cpu, false));
            assert_eq!(native::select_video_encoder(bogus, VideoEncoderChoice::Cpu, 18, 16), (ResolvedVideoEncoder::Cpu, false));
            assert_eq!(native::select_video_encoder(bogus, VideoEncoderChoice::Auto, 18, 16), (ResolvedVideoEncoder::Cpu, true));
            assert_eq!(native::select_video_encoder(bogus, VideoEncoderChoice::Nvenc, 8192, 4320), (ResolvedVideoEncoder::Cpu, true));
        }
    }
}
