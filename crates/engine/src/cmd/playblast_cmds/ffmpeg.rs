//! FFmpeg discovery, Windows-hardened process spawning (`CREATE_NO_WINDOW`), bounded-channel
//! raw RGB24 streaming, stderr draining, and clean partial-file teardown on Cancel.

use std::path::{Path, PathBuf};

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
    use std::io::{BufWriter, Read, Write};
    use std::path::Path;
    use std::process::{Child, ChildStdin, Command, Stdio};
    use std::sync::Arc;
    use std::sync::mpsc::Receiver;
    use std::thread::JoinHandle;

    use crate::jobs::JobCtx;
    use crate::{EngineError, Result};

    const MAX_STDERR_BYTES: usize = 8192;

    pub(in crate::cmd::playblast_cmds) struct VideoEncodeSpec<'a> {
        pub ffmpeg_exe: &'a Path,
        pub out_path: &'a Path,
        pub wav_path: Option<&'a Path>,
        pub width: u32,
        pub height: u32,
        pub fps_num: u32,
        pub fps_den: u32,
        pub preset: &'a str,
        pub crf: u8,
        pub total_frames: usize,
    }

    fn spawn_ffmpeg(spec: &VideoEncodeSpec<'_>) -> Result<Child> {
        let mut cmd = Command::new(spec.ffmpeg_exe);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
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
        cmd.args(["-c:v", "libx264"])
            .args(["-pix_fmt", "yuv420p"])
            .args(["-preset", spec.preset])
            .args(["-crf", &spec.crf.to_string()])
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
        let mut writer = BufWriter::with_capacity(256 * 1024, stdin);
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
