//! Fast animation preview export (`file.export.playblast`): composites frames across a requested
//! range at configurable scale (`0.1..=1.0`), streaming GIF frames one at a time directly to disk
//! and reusing the previous frame's encoded result across consecutive held cels.

use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_PLAYBLAST_FRAMES: usize = 10_000;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlayblastFormat {
    Gif,
    Png,
    Jpg,
    Webp,
}

impl PlayblastFormat {
    fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "gif" => Some(Self::Gif),
            "png" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpg),
            "webp" => Some(Self::Webp),
            _ => None,
        }
    }

    fn ext(self) -> &'static str {
        match self {
            Self::Gif => "gif",
            Self::Png => "png",
            Self::Jpg => "jpg",
            Self::Webp => "webp",
        }
    }
}

fn opt_frame_bound(cmd: &str, p: &Value, key: &str, max_inclusive: usize) -> Result<Option<usize>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    let idx = v
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= max_inclusive)
        .ok_or_else(|| bad(cmd, format!("`{key}` must be an integer in 0..={max_inclusive}, got {v}")))?;
    Ok(Some(idx))
}

fn scale_param(cmd: &str, p: &Value) -> Result<f32> {
    let Some(v) = p.get("scale").filter(|v| !v.is_null()) else { return Ok(1.0) };
    v.as_f64()
        .filter(|s| s.is_finite() && (0.1..=1.0).contains(s))
        .map(|s| s as f32)
        .ok_or_else(|| bad(cmd, format!("`scale` must be a number in 0.1..=1.0, got {v}")))
}

fn use_camera_param(cmd: &str, p: &Value) -> Result<bool> {
    match p.get("useCamera") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`useCamera` must be a boolean, got {v}"))),
    }
}

fn transparent_bg_param(cmd: &str, p: &Value) -> Result<bool> {
    match p.get("transparentBackground") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`transparentBackground` must be a boolean, got {v}"))),
    }
}

/// Hides a locked white/opaque Background layer on an export snapshot when transparent output is requested.
fn hide_background_layer(doc: &mut photocraft_doc::Document) {
    if let Some(id) = doc.layers.first().map(|l| l.id)
        && doc.is_background(id)
        && let Some(bottom) = doc.layers.first_mut()
    {
        bottom.visible = false;
    }
}

fn render_playblast_frame(base: &photocraft_doc::Document, frame: usize, out_w: u32, out_h: u32, use_camera: bool) -> photocraft_compose::Buffer {
    let resolved = base.frame_at(frame);
    let cam_pose = if use_camera {
        base.timeline
            .as_ref()
            .and_then(|t| t.camera.as_ref())
            .filter(|c| c.enabled)
            .map(|c| c.eval_at(frame))
            .filter(|p| !p.is_identity())
    } else {
        None
    };
    let Some(pose) = cam_pose else {
        return photocraft_compose::render_reduced(resolved.doc(), out_w, out_h);
    };
    let doc = resolved.doc();
    let src = if doc.size.area() <= 4_194_304 {
        photocraft_compose::render(doc, doc.bounds())
    } else {
        let src_w = out_w.saturating_mul(2).clamp(1, doc.size.width.max(1));
        let src_h = out_h.saturating_mul(2).clamp(1, doc.size.height.max(1));
        photocraft_compose::render_reduced(doc, src_w, src_h)
    };
    photocraft_compose::camera::apply_camera_to_buffer(&src, doc.size, pose, out_w, out_h)
}

fn encode_frame_bytes(buf: &photocraft_compose::Buffer, w: u32, h: u32, fmt: PlayblastFormat, transparent_bg: bool) -> Result<Vec<u8>> {
    use photocraft_codecs::{ChannelLayout, EncodeOptions, Format, Image, PngCompression};
    match fmt {
        PlayblastFormat::Png => {
            let rgba = if transparent_bg { buf.to_rgba8() } else { buf.over_background([1.0, 1.0, 1.0]).to_rgba8() };
            let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba.pixels).map_err(|e| EngineError::Other(e.to_string()))?;
            let opts = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
            photocraft_codecs::encode(&img, Format::Png, &opts).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Webp => {
            let rgba = if transparent_bg { buf.to_rgba8() } else { buf.over_background([1.0, 1.0, 1.0]).to_rgba8() };
            let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba.pixels).map_err(|e| EngineError::Other(e.to_string()))?;
            photocraft_codecs::encode(&img, Format::WebP, &EncodeOptions::default()).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Jpg => {
            let opaque = buf.over_background([1.0, 1.0, 1.0]).to_rgba8();
            let mut rgb = Vec::with_capacity((w as usize).saturating_mul(h as usize).saturating_mul(3));
            for &[r, g, b, _] in opaque.pixels.as_chunks::<4>().0 {
                rgb.extend_from_slice(&[r, g, b]);
            }
            let img = Image::from_u8(w, h, ChannelLayout::Rgb, rgb).map_err(|e| EngineError::Other(e.to_string()))?;
            photocraft_codecs::encode(&img, Format::Jpeg, &EncodeOptions::default()).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Gif => Err(EngineError::Other("internal GIF dispatch error".into())),
    }
}

#[allow(clippy::too_many_arguments)]
fn export_playblast_gif(
    base: &photocraft_doc::Document,
    path: &str,
    from: usize,
    to: usize,
    out_w: u32,
    out_h: u32,
    fps: f32,
    use_camera: bool,
    transparent_bg: bool,
) -> Result<usize> {
    crate::video_cmds::check_gif_frame_limits(u64::from(out_w), u64::from(out_h)).map_err(EngineError::Other)?;
    let delay = (100.0 / fps).round().clamp(1.0, 65535.0) as u16;
    let mut unique_rendered = 0usize;
    crate::video_cmds::stream_gif_to_file(path, out_w, out_h, true, |enc| {
        let mut last: Option<(u64, crate::video_cmds::EncodedGifFrame)> = None;
        for f in from..=to {
            let stamp = base.content_stamp(f);
            if let Some((prev_stamp, prev)) = &last
                && *prev_stamp == stamp
            {
                enc.write_encoded_frame(prev, delay)?;
                continue;
            }
            let buf = render_playblast_frame(base, f, out_w, out_h, use_camera);
            unique_rendered += 1;
            let px = if transparent_bg { buf.into_px() } else { buf.over_background([1.0, 1.0, 1.0]).into_px() };
            let gf = crate::video_cmds::gif_frame(px, out_w as usize, delay)?;
            let encoded = crate::video_cmds::encode_gif_frame_lzw(gf, out_w as usize, out_h as usize)?;
            enc.write_encoded_frame(&encoded, delay)?;
            last = Some((stamp, encoded));
        }
        Ok(())
    })?;
    Ok(unique_rendered)
}

#[allow(clippy::too_many_arguments)]
fn export_playblast_sequence(
    base: &photocraft_doc::Document,
    path: &str,
    fmt: PlayblastFormat,
    from: usize,
    to: usize,
    out_w: u32,
    out_h: u32,
    use_camera: bool,
    transparent_bg: bool,
) -> Result<usize> {
    std::fs::create_dir_all(path).map_err(|e| EngineError::Other(format!("mkdir `{path}`: {e}")))?;
    let stem = crate::video_cmds::safe_stem(&base.name);
    let ext = fmt.ext();
    let mut unique_rendered = 0usize;
    let mut last: Option<(u64, Vec<u8>)> = None;
    for f in from..=to {
        let stamp = base.content_stamp(f);
        let file_path = format!("{path}/{stem}_{f:04}.{ext}");
        if let Some((prev_stamp, prev_bytes)) = &last
            && *prev_stamp == stamp
        {
            crate::file_cmds::write_file(&file_path, prev_bytes)?;
            continue;
        }
        let buf = render_playblast_frame(base, f, out_w, out_h, use_camera);
        let bytes = encode_frame_bytes(&buf, out_w, out_h, fmt, transparent_bg)?;
        drop(buf);
        unique_rendered += 1;
        crate::file_cmds::write_file(&file_path, &bytes)?;
        last = Some((stamp, bytes));
    }
    Ok(unique_rendered)
}

fn playblast(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "file.export.playblast";
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad(CMD, "need a non-empty `path`"))?
        .to_string();
    let fmt_str = p.get("format").and_then(Value::as_str).unwrap_or("gif");
    let fmt = PlayblastFormat::parse(fmt_str).ok_or_else(|| bad(CMD, format!("unsupported playblast `format`: `{fmt_str}`")))?;
    let scale = scale_param(CMD, p)?;
    let use_camera = use_camera_param(CMD, p)?;
    let transparent_bg = transparent_bg_param(CMD, p)?;

    let st = s.active().ok_or(EngineError::NoDocument)?;
    let mut base = crate::video_cmds::snapshot_for_write(&st.doc);
    if transparent_bg {
        hide_background_layer(&mut base);
    }
    let duration = base.timeline.as_ref().map_or(1, |t| t.duration).max(1);
    let max_idx = duration - 1;
    let default_from = base.timeline.as_ref().map_or(0, |t| t.work_start.min(max_idx));
    let default_to = base.timeline.as_ref().map_or(max_idx, |t| t.work_end.saturating_sub(1).clamp(default_from, max_idx));
    let from = opt_frame_bound(CMD, p, "from", max_idx)?.unwrap_or(default_from);
    let to = opt_frame_bound(CMD, p, "to", max_idx)?.unwrap_or(default_to);
    if from > to {
        return Err(bad(CMD, format!("`from` ({from}) must be <= `to` ({to})")));
    }
    let count = to - from + 1;
    if count > MAX_PLAYBLAST_FRAMES {
        return Err(bad(CMD, format!("playblast range {count} frames exceeds limit {MAX_PLAYBLAST_FRAMES}")));
    }

    let out_w = ((base.size.width as f64 * f64::from(scale)).round() as u32).clamp(1, base.size.width.max(1));
    let out_h = ((base.size.height as f64 * f64::from(scale)).round() as u32).clamp(1, base.size.height.max(1));
    let fps = base.timeline.as_ref().map(|t| t.fps).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(12.0);

    let unique_rendered = if fmt == PlayblastFormat::Gif {
        export_playblast_gif(&base, &path, from, to, out_w, out_h, fps, use_camera, transparent_bg)?
    } else {
        export_playblast_sequence(&base, &path, fmt, from, to, out_w, out_h, use_camera, transparent_bg)?
    };

    Ok(json!({
        "frames": count,
        "uniqueRendered": unique_rendered,
        "width": out_w,
        "height": out_h,
        "format": fmt.ext(),
        "path": path,
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: "file.export.playblast",
        label: "Export Playblast…",
        menu: &[],
        shortcut: None,
        params: r#"{path, format?:"gif"|"png"|"jpg"|"webp", from?:0, to?:end, scale?:1.0, useCamera?:true, transparentBackground?:false} → {frames, uniqueRendered, width, height, format, path}"#,
        enabled: has_doc,
        journal: false,
        run: |s, p| playblast(s, p),
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playblast_deduplicates_held_frames_and_scales_output() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        // Hold frame 0 for 4 frames, then insert cel on frame 4..=5.
        s.execute("animation.hold", json!({"frame": 0, "by": 3})).unwrap();
        s.execute("animation.insertCel", json!({"frame": 4})).unwrap();

        let gif_path = dir.path().join("preview.gif");
        let r = s
            .execute(
                "file.export.playblast",
                json!({"path": gif_path.to_string_lossy(), "format": "gif", "from": 0, "to": 5, "scale": 0.5}),
            )
            .expect("gif playblast");
        assert_eq!(r["frames"], 6);
        assert!(r["uniqueRendered"].as_u64().unwrap() < 6, "held frames reuse cache: {r}");
        assert_eq!(r["width"], 16);
        assert_eq!(r["height"], 8);
        assert!(gif_path.is_file());

        let seq_dir = dir.path().join("seq");
        let r2 = s
            .execute(
                "file.export.playblast",
                json!({"path": seq_dir.to_string_lossy(), "format": "png", "from": 0, "to": 3, "scale": 0.5}),
            )
            .expect("png playblast");
        assert_eq!(r2["frames"], 4);
        assert_eq!(r2["uniqueRendered"], 1);
    }

    #[test]
    fn playblast_rejects_hostile_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        assert!(s.execute("file.export.playblast", json!({})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.gif", "scale": 0.0})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.gif", "scale": 2.5})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.gif", "from": 3, "to": 1})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.gif", "to": 999999})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.avi", "format": "avi"})).is_err());
    }

    #[test]
    fn playblast_applies_camera_track_when_enabled() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 2, "x": 10.0, "zoom": 1.5, "interp": "hold"})).unwrap();

        let seq_dir = dir.path().join("cam_seq");
        let r = s
            .execute(
                "file.export.playblast",
                json!({"path": seq_dir.to_string_lossy(), "format": "png", "from": 0, "to": 3, "useCamera": true}),
            )
            .expect("camera playblast");
        assert_eq!(r["frames"], 4);
        assert_eq!(r["uniqueRendered"], 3, "frames 2 and 3 hold same pose, 0->1->2 animate camera");
    }

    #[test]
    fn playblast_transparent_background_hides_white_bg_only_in_export() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "white"})).unwrap();
        s.execute("timeline.create", json!({"duration": 2, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();

        let trans_dir = dir.path().join("trans");
        s.execute(
            "file.export.playblast",
            json!({"path": trans_dir.to_string_lossy(), "format": "png", "from": 0, "to": 1, "transparentBackground": true}),
        )
        .expect("transparent png playblast");
        let trans_file = std::fs::read_dir(&trans_dir).unwrap().next().unwrap().unwrap().path();
        let trans_img = photocraft_codecs::decode(&std::fs::read(&trans_file).unwrap()).unwrap();
        assert_eq!(&trans_img.data()[..4], &[0, 0, 0, 0], "transparentBackground must hide white Background layer");

        let opaque_dir = dir.path().join("opaque");
        s.execute(
            "file.export.playblast",
            json!({"path": opaque_dir.to_string_lossy(), "format": "png", "from": 0, "to": 1, "transparentBackground": false}),
        )
        .expect("opaque png playblast");
        let opaque_file = std::fs::read_dir(&opaque_dir).unwrap().next().unwrap().unwrap().path();
        let opaque_img = photocraft_codecs::decode(&std::fs::read(&opaque_file).unwrap()).unwrap();
        assert_eq!(&opaque_img.data()[..4], &[255, 255, 255, 255], "default playblast keeps opaque white background");

        let live_bg = &s.active().unwrap().doc.layers[0];
        assert!(live_bg.visible, "live document Background layer must remain visible");
    }
}
