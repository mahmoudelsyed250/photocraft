//! Sprite Sheet (PNG + JSON) playblast exporter supporting Auto Grid, Horizontal Strip,
//! Fixed Columns, and Shelf-Packed layouts, transparent trimming, frame deduplication,
//! Standard / Unity / Godot JSON metadata, and live dimension preview estimation.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use photocraft_codecs::{ChannelLayout, EncodeOptions, Format, Image, PngCompression};
use photocraft_doc::Document;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::jobs::JobCtx;
use crate::{EngineError, Result};

const MAX_ATLAS_DIM: u32 = 16_384;
const MAX_ATLAS_RGBA_BYTES: usize = 256 * 1024 * 1024;
const MAX_PADDING_PX: u32 = 64;
const MAX_FIXED_COLS: u32 = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SpriteSheetLayout {
    #[default]
    AutoGrid,
    HorizontalStrip,
    FixedColumns(u32),
    Packed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SpriteSheetJsonFormat {
    #[default]
    Standard,
    Unity,
    Godot,
}

impl SpriteSheetJsonFormat {
    pub const ALL: [Self; 3] = [Self::Standard, Self::Unity, Self::Godot];

    pub fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard (JSON)",
            Self::Unity => "Unity (JSON)",
            Self::Godot => "Godot (JSON)",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SpriteSheetPivotPreset {
    #[default]
    Center,
    BottomCenter,
    TopLeft,
    Custom([f32; 2]),
}

impl SpriteSheetPivotPreset {
    pub fn coords(self) -> [f32; 2] {
        match self {
            Self::Center => [0.5, 0.5],
            Self::BottomCenter => [0.5, 1.0],
            Self::TopLeft => [0.0, 0.0],
            Self::Custom([x, y]) => [
                if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.5 },
                if y.is_finite() { y.clamp(0.0, 1.0) } else { 0.5 },
            ],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Center => "Center (0.5, 0.5)",
            Self::BottomCenter => "Bottom-Center (0.5, 1.0)",
            Self::TopLeft => "Top-Left (0.0, 0.0)",
            Self::Custom(_) => "Custom",
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_padding_px() -> u32 {
    2
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SpriteSheetConfig {
    pub layout: SpriteSheetLayout,
    #[serde(default = "default_true")]
    pub trim_transparent: bool,
    #[serde(default = "default_padding_px")]
    pub padding_px: u32,
    #[serde(default = "default_true")]
    pub deduplicate: bool,
    #[serde(default = "default_true")]
    pub merge_holds: bool,
    pub json_format: SpriteSheetJsonFormat,
    pub pivot: SpriteSheetPivotPreset,
}

impl Default for SpriteSheetConfig {
    fn default() -> Self {
        Self {
            layout: SpriteSheetLayout::AutoGrid,
            trim_transparent: true,
            padding_px: default_padding_px(),
            deduplicate: true,
            merge_holds: true,
            json_format: SpriteSheetJsonFormat::Standard,
            pivot: SpriteSheetPivotPreset::Center,
        }
    }
}

impl SpriteSheetConfig {
    pub fn sanitized(&self) -> Self {
        let layout = match self.layout {
            SpriteSheetLayout::FixedColumns(c) => SpriteSheetLayout::FixedColumns(c.clamp(1, MAX_FIXED_COLS)),
            other => other,
        };
        let pivot = match self.pivot {
            SpriteSheetPivotPreset::Custom(xy) => SpriteSheetPivotPreset::Custom(SpriteSheetPivotPreset::Custom(xy).coords()),
            other => other,
        };
        Self {
            layout,
            trim_transparent: self.trim_transparent,
            padding_px: self.padding_px.min(MAX_PADDING_PX),
            deduplicate: self.deduplicate,
            merge_holds: self.merge_holds,
            json_format: self.json_format,
            pivot,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpriteSheetPreview {
    pub total_frames: usize,
    pub unique_frames: usize,
    pub cols: u32,
    pub rows: u32,
    pub est_width: u32,
    pub est_height: u32,
    pub is_upper_bound: bool,
    pub exceeds_4096: bool,
    pub exceeds_8192: bool,
}

fn grid_cols_rows(layout: SpriteSheetLayout, unique_frames: usize) -> (u32, u32) {
    let n = u32::try_from(unique_frames.max(1)).unwrap_or(u32::MAX);
    match layout {
        SpriteSheetLayout::AutoGrid | SpriteSheetLayout::Packed => {
            let cols = (f64::from(n).sqrt().ceil() as u32).max(1);
            let rows = n.div_ceil(cols).max(1);
            (cols, rows)
        }
        SpriteSheetLayout::HorizontalStrip => (n, 1),
        SpriteSheetLayout::FixedColumns(c) => {
            let cols = c.clamp(1, MAX_FIXED_COLS).min(n).max(1);
            let rows = n.div_ceil(cols).max(1);
            (cols, rows)
        }
    }
}

/// Estimates final Sprite Sheet dimensions and GPU texture warnings with zero pixel rendering.
pub fn estimate_sprite_sheet_preview(
    doc: &Document,
    from: usize,
    to: usize,
    frame_w: u32,
    frame_h: u32,
    cfg: &SpriteSheetConfig,
) -> SpriteSheetPreview {
    let clean = cfg.sanitized();
    let total_frames = to.saturating_sub(from).saturating_add(1);
    let unique_frames = if clean.deduplicate {
        let mut seen = HashSet::with_capacity(total_frames.min(1024));
        for f in from..=to {
            seen.insert(super::playblast_frame_stamp(doc, f));
        }
        seen.len().max(1)
    } else {
        total_frames.max(1)
    };
    let (cols, rows) = grid_cols_rows(clean.layout, unique_frames);
    let pad = clean.padding_px;
    let est_width = cols
        .saturating_mul(frame_w)
        .saturating_add(cols.saturating_add(1).saturating_mul(pad));
    let est_height = rows
        .saturating_mul(frame_h)
        .saturating_add(rows.saturating_add(1).saturating_mul(pad));
    SpriteSheetPreview {
        total_frames,
        unique_frames,
        cols,
        rows,
        est_width,
        est_height,
        is_upper_bound: clean.trim_transparent,
        exceeds_4096: est_width > 4096 || est_height > 4096,
        exceeds_8192: est_width > 8192 || est_height > 8192,
    }
}

struct TrimmedCell {
    pixels: Vec<u8>,
    cell_w: u32,
    cell_h: u32,
    trimmed: bool,
    trim_x: u32,
    trim_y: u32,
    trim_w: u32,
    trim_h: u32,
}

#[derive(Clone, Copy)]
struct PlacedCell {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

fn trim_rgba8_cell(rgba: Vec<u8>, src_w: u32, src_h: u32, trim: bool) -> TrimmedCell {
    if !trim || src_w == 0 || src_h == 0 {
        return TrimmedCell {
            pixels: rgba,
            cell_w: src_w.max(1),
            cell_h: src_h.max(1),
            trimmed: false,
            trim_x: 0,
            trim_y: 0,
            trim_w: src_w,
            trim_h: src_h,
        };
    }
    let w = src_w as usize;
    let h = src_h as usize;
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut found = false;

    for y in 0..h {
        let row_start = y.saturating_mul(w).saturating_mul(4);
        let Some(row) = rgba.get(row_start..row_start + w * 4) else {
            break;
        };
        for (x, px) in row.as_chunks::<4>().0.iter().enumerate() {
            if px[3] > 0 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                found = true;
            }
        }
    }

    if !found {
        return TrimmedCell {
            pixels: vec![0u8; 4],
            cell_w: 1,
            cell_h: 1,
            trimmed: true,
            trim_x: 0,
            trim_y: 0,
            trim_w: 0,
            trim_h: 0,
        };
    }

    let tw = (max_x - min_x + 1) as u32;
    let th = (max_y - min_y + 1) as u32;
    let tx = min_x as u32;
    let ty = min_y as u32;
    let trimmed = tx > 0 || ty > 0 || tw < src_w || th < src_h;
    if !trimmed {
        return TrimmedCell {
            pixels: rgba,
            cell_w: src_w,
            cell_h: src_h,
            trimmed: false,
            trim_x: 0,
            trim_y: 0,
            trim_w: src_w,
            trim_h: src_h,
        };
    }

    let crop_row_bytes = (tw as usize).saturating_mul(4);
    let mut cropped = vec![0u8; (th as usize).saturating_mul(crop_row_bytes)];
    let src_stride = w.saturating_mul(4);
    for dy in 0..(th as usize) {
        let sy = min_y + dy;
        let s_off = sy * src_stride + min_x * 4;
        let d_off = dy * crop_row_bytes;
        if let (Some(src_row), Some(dst_row)) = (
            rgba.get(s_off..s_off + crop_row_bytes),
            cropped.get_mut(d_off..d_off + crop_row_bytes),
        ) {
            dst_row.copy_from_slice(src_row);
        }
    }
    TrimmedCell {
        pixels: cropped,
        cell_w: tw,
        cell_h: th,
        trimmed: true,
        trim_x: tx,
        trim_y: ty,
        trim_w: tw,
        trim_h: th,
    }
}

fn pack_grid_cells(cells: &[TrimmedCell], layout: SpriteSheetLayout, pad: u32) -> (Vec<PlacedCell>, u32, u32) {
    let (cols, rows) = grid_cols_rows(layout, cells.len());
    let max_w = cells.iter().map(|c| c.cell_w).max().unwrap_or(1).max(1);
    let max_h = cells.iter().map(|c| c.cell_h).max().unwrap_or(1).max(1);
    let mut placed = Vec::with_capacity(cells.len());
    for (i, cell) in cells.iter().enumerate() {
        let idx = i as u32;
        let col = idx % cols;
        let row = idx / cols;
        let x = pad.saturating_add(col.saturating_mul(max_w.saturating_add(pad)));
        let y = pad.saturating_add(row.saturating_mul(max_h.saturating_add(pad)));
        placed.push(PlacedCell { x, y, w: cell.cell_w, h: cell.cell_h });
    }
    let atlas_w = cols
        .saturating_mul(max_w)
        .saturating_add(cols.saturating_add(1).saturating_mul(pad));
    let atlas_h = rows
        .saturating_mul(max_h)
        .saturating_add(rows.saturating_add(1).saturating_mul(pad));
    (placed, atlas_w, atlas_h)
}

fn pack_shelf_cells(cells: &[TrimmedCell], pad: u32) -> (Vec<PlacedCell>, u32, u32) {
    let mut order: Vec<usize> = (0..cells.len()).collect();
    order.sort_by(|&a, &b| {
        let ca = cells.get(a);
        let cb = cells.get(b);
        let key_a = ca.map_or((0, 0), |c| (c.cell_h, c.cell_w));
        let key_b = cb.map_or((0, 0), |c| (c.cell_h, c.cell_w));
        key_b.cmp(&key_a).then_with(|| a.cmp(&b))
    });

    let max_w = cells.iter().map(|c| c.cell_w).max().unwrap_or(1).max(1);
    let total_area: u64 = cells
        .iter()
        .map(|c| u64::from(c.cell_w.saturating_add(pad)) * u64::from(c.cell_h.saturating_add(pad)))
        .sum();
    let min_w = max_w.saturating_add(pad.saturating_mul(2));
    let raw_target = ((total_area as f64 * 1.15).sqrt().ceil() as u32).max(min_w);
    let target_w = raw_target.div_ceil(16).saturating_mul(16).max(min_w);

    let mut placed = vec![PlacedCell { x: 0, y: 0, w: 0, h: 0 }; cells.len()];
    let mut cur_x = pad;
    let mut cur_y = pad;
    let mut shelf_h = 0u32;
    let mut used_w = pad;

    for idx in order {
        let Some(cell) = cells.get(idx) else {
            continue;
        };
        if cur_x > pad && cur_x.saturating_add(cell.cell_w).saturating_add(pad) > target_w {
            cur_y = cur_y.saturating_add(shelf_h).saturating_add(pad);
            cur_x = pad;
            shelf_h = 0;
        }
        if let Some(slot) = placed.get_mut(idx) {
            *slot = PlacedCell { x: cur_x, y: cur_y, w: cell.cell_w, h: cell.cell_h };
        }
        cur_x = cur_x.saturating_add(cell.cell_w).saturating_add(pad);
        used_w = used_w.max(cur_x);
        shelf_h = shelf_h.max(cell.cell_h);
    }
    let atlas_w = used_w.max(1);
    let atlas_h = cur_y.saturating_add(shelf_h).saturating_add(pad).max(1);
    (placed, atlas_w, atlas_h)
}

fn pack_cells(cells: &[TrimmedCell], layout: SpriteSheetLayout, pad: u32) -> (Vec<PlacedCell>, u32, u32) {
    match layout {
        SpriteSheetLayout::Packed => pack_shelf_cells(cells, pad),
        _ => pack_grid_cells(cells, layout, pad),
    }
}

fn blit_cells_to_atlas(cells: &[TrimmedCell], placed: &[PlacedCell], atlas_w: u32, atlas_h: u32) -> Result<Vec<u8>> {
    if atlas_w > MAX_ATLAS_DIM || atlas_h > MAX_ATLAS_DIM {
        return Err(EngineError::Other(format!(
            "sprite sheet atlas {atlas_w}x{atlas_h} exceeds maximum dimension ({MAX_ATLAS_DIM}px); enable Trim/Deduplicate or reduce resolution"
        )));
    }
    let total_bytes = (atlas_w as usize)
        .checked_mul(atlas_h as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| EngineError::Other(format!("sprite sheet atlas {atlas_w}x{atlas_h} size overflow")))?;
    if total_bytes > MAX_ATLAS_RGBA_BYTES {
        return Err(EngineError::Other(format!(
            "sprite sheet atlas {atlas_w}x{atlas_h} ({} MiB) exceeds 256 MiB limit; reduce resolution or frame range",
            total_bytes / (1024 * 1024)
        )));
    }

    let mut atlas = vec![0u8; total_bytes];
    let dst_stride = (atlas_w as usize).saturating_mul(4);
    for (cell, pos) in cells.iter().zip(placed.iter()) {
        let row_bytes = (cell.cell_w as usize).saturating_mul(4);
        for dy in 0..(cell.cell_h as usize) {
            let s_off = dy.saturating_mul(row_bytes);
            let d_off = (pos.y as usize + dy)
                .saturating_mul(dst_stride)
                .saturating_add((pos.x as usize).saturating_mul(4));
            if let (Some(src), Some(dst)) = (
                cell.pixels.get(s_off..s_off + row_bytes),
                atlas.get_mut(d_off..d_off + row_bytes),
            ) {
                dst.copy_from_slice(src);
            }
        }
    }
    Ok(atlas)
}

struct SpriteSheetJsonMeta<'a> {
    stem: &'a str,
    png_filename: &'a str,
    atlas_w: u32,
    atlas_h: u32,
    src_w: u32,
    src_h: u32,
    fps: f32,
    deduplicated: bool,
    merge_holds: bool,
    pivot: [f32; 2],
    json_format: SpriteSheetJsonFormat,
}

/// Groups consecutive identical unique-cel indices into `(first_frame_idx, unique_idx, run_len)`.
fn build_frame_runs(frame_to_unique: &[usize], merge_holds: bool) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::with_capacity(frame_to_unique.len());
    for (fi, &u) in frame_to_unique.iter().enumerate() {
        if merge_holds
            && let Some(last) = runs.last_mut()
            && last.1 == u
        {
            last.2 = last.2.saturating_add(1);
            continue;
        }
        runs.push((fi, u, 1));
    }
    runs
}

fn build_sprite_sheet_json(
    cells: &[TrimmedCell],
    placed: &[PlacedCell],
    frame_to_unique: &[usize],
    meta: &SpriteSheetJsonMeta<'_>,
) -> Value {
    let duration_ms = (1000.0 / f64::from(meta.fps.max(1e-3))).round().max(1.0) as u64;
    let [px, py] = meta.pivot;
    let runs = build_frame_runs(frame_to_unique, meta.merge_holds);

    match meta.json_format {
        SpriteSheetJsonFormat::Standard => {
            let mut frames = Vec::with_capacity(runs.len());
            for (fi, u, run_len) in runs {
                let (Some(cell), Some(pos)) = (cells.get(u), placed.get(u)) else {
                    continue;
                };
                frames.push(json!({
                    "filename": format!("{}_{:04}.png", meta.stem, fi + 1),
                    "frameIndex": fi,
                    "uniqueIndex": u,
                    "frame": { "x": pos.x, "y": pos.y, "w": pos.w, "h": pos.h },
                    "trimmed": cell.trimmed,
                    "spriteSourceSize": { "x": cell.trim_x, "y": cell.trim_y, "w": cell.trim_w, "h": cell.trim_h },
                    "sourceSize": { "w": meta.src_w, "h": meta.src_h },
                    "pivot": { "x": px, "y": py },
                    "duration": duration_ms.saturating_mul(run_len as u64),
                }));
            }
            json!({
                "frames": frames,
                "meta": {
                    "app": "PhotoCraft",
                    "image": meta.png_filename,
                    "format": "RGBA8888",
                    "size": { "w": meta.atlas_w, "h": meta.atlas_h },
                    "scale": "1",
                    "fps": meta.fps,
                    "totalFrames": frame_to_unique.len(),
                    "uniqueFrames": cells.len(),
                    "deduplicated": meta.deduplicated,
                    "mergedHolds": meta.merge_holds,
                }
            })
        }
        SpriteSheetJsonFormat::Unity => {
            let mut sprites = Vec::with_capacity(runs.len());
            for (fi, u, run_len) in runs {
                let (Some(cell), Some(pos)) = (cells.get(u), placed.get(u)) else {
                    continue;
                };
                let unity_y = meta.atlas_h.saturating_sub(pos.y.saturating_add(pos.h));
                sprites.push(json!({
                    "name": format!("{}_{:04}", meta.stem, fi + 1),
                    "frameIndex": fi,
                    "uniqueIndex": u,
                    "rect": { "x": pos.x, "y": unity_y, "width": pos.w, "height": pos.h },
                    "sourceSize": { "w": meta.src_w, "h": meta.src_h },
                    "trimOffset": { "x": cell.trim_x, "y": cell.trim_y },
                    "pivot": { "x": px, "y": 1.0 - py },
                    "durationMs": duration_ms.saturating_mul(run_len as u64),
                }));
            }
            json!({
                "image": meta.png_filename,
                "textureSize": { "w": meta.atlas_w, "h": meta.atlas_h },
                "fps": meta.fps,
                "sprites": sprites,
            })
        }
        SpriteSheetJsonFormat::Godot => {
            let mut frames = Vec::with_capacity(runs.len());
            for (_, u, run_len) in runs {
                let (Some(cell), Some(pos)) = (cells.get(u), placed.get(u)) else {
                    continue;
                };
                let margin_w = meta.src_w.saturating_sub(cell.trim_w);
                let margin_h = meta.src_h.saturating_sub(cell.trim_h);
                frames.push(json!({
                    "region": [pos.x, pos.y, pos.w, pos.h],
                    "margin": [cell.trim_x, cell.trim_y, margin_w, margin_h],
                    "pivot": [px, py],
                    "duration": run_len as f64,
                }));
            }
            json!({
                "atlas": meta.png_filename,
                "size": [meta.atlas_w, meta.atlas_h],
                "fps": meta.fps,
                "animations": [{
                    "name": meta.stem,
                    "loop": true,
                    "frames": frames,
                }]
            })
        }
    }
}

fn resolve_sprite_sheet_paths(raw_path: &str, fallback_stem: &str) -> (PathBuf, PathBuf, String, String) {
    let input = Path::new(raw_path);
    let png_path = if input
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"))
    {
        input.to_path_buf()
    } else {
        input.with_extension("png")
    };
    let json_path = png_path.with_extension("json");
    let stem = png_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| fallback_stem.to_string());
    let png_filename = png_path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("{stem}.png"));
    (png_path, json_path, stem, png_filename)
}

fn map_unique_frames(doc: &Document, from: usize, to: usize, deduplicate: bool) -> (Vec<usize>, Vec<usize>) {
    let total = to.saturating_sub(from).saturating_add(1);
    let mut unique_frame_indices = Vec::with_capacity(total);
    let mut frame_to_unique = Vec::with_capacity(total);
    if !deduplicate {
        for (i, f) in (from..=to).enumerate() {
            unique_frame_indices.push(f);
            frame_to_unique.push(i);
        }
        return (unique_frame_indices, frame_to_unique);
    }
    let mut stamp_to_unique: HashMap<u64, usize> = HashMap::with_capacity(total);
    for f in from..=to {
        let stamp = super::playblast_frame_stamp(doc, f);
        if let Some(&u) = stamp_to_unique.get(&stamp) {
            frame_to_unique.push(u);
        } else {
            let u = unique_frame_indices.len();
            stamp_to_unique.insert(stamp, u);
            unique_frame_indices.push(f);
            frame_to_unique.push(u);
        }
    }
    (unique_frame_indices, frame_to_unique)
}

fn render_sprite_sheet_cells(
    cfg: &super::PlayblastJobConfig,
    unique_frame_indices: &[usize],
    opts: super::FrameRenderOpts,
    trim_transparent: bool,
    ctx: &JobCtx,
) -> Result<Vec<TrimmedCell>> {
    let unique_count = unique_frame_indices.len();
    let batch_size = super::dynamic_batch_size(cfg.content_w, cfg.content_h);
    #[cfg(not(target_arch = "wasm32"))]
    let prefetcher = if crate::video_cmds::doc_has_linked_video(&cfg.base) {
        super::LinkedFilePrefetcher::start(&cfg.base, cfg.from, cfg.to, ctx)
    } else {
        None
    };

    let mut cells = Vec::with_capacity(unique_count);
    let mut done = 0usize;
    for chunk in unique_frame_indices.chunks(batch_size) {
        ctx.check()?;
        #[cfg(not(target_arch = "wasm32"))]
        let batch_cells: Vec<TrimmedCell> = if chunk.len() > 1 {
            use rayon::prelude::*;
            chunk
                .par_iter()
                .map(|&f| {
                    let rgba = super::render_clean_rgba8_frame_with_prefetch(
                        &cfg.base,
                        f,
                        opts,
                        cfg.transparent_bg,
                        prefetcher.as_ref(),
                    );
                    trim_rgba8_cell(rgba, cfg.content_w, cfg.content_h, trim_transparent)
                })
                .collect()
        } else {
            chunk
                .iter()
                .map(|&f| {
                    let rgba = super::render_clean_rgba8_frame_with_prefetch(
                        &cfg.base,
                        f,
                        opts,
                        cfg.transparent_bg,
                        prefetcher.as_ref(),
                    );
                    trim_rgba8_cell(rgba, cfg.content_w, cfg.content_h, trim_transparent)
                })
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let batch_cells: Vec<TrimmedCell> = chunk
            .iter()
            .map(|&f| {
                let rgba = super::render_clean_rgba8_frame(&cfg.base, f, opts, cfg.transparent_bg);
                trim_rgba8_cell(rgba, cfg.content_w, cfg.content_h, trim_transparent)
            })
            .collect();
        cells.extend(batch_cells);
        done += chunk.len();
        ctx.check()?;
        let frac = 0.70 * (done as f32 / unique_count.max(1) as f32);
        ctx.progress(frac, &format!("Rendering sprite {done} / {unique_count}..."));
    }
    Ok(cells)
}

pub(super) fn export_playblast_sprite_sheet(cfg: &super::PlayblastJobConfig, ctx: &JobCtx) -> Result<Value> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(pool) = super::playblast_pool() {
        return pool.install(|| export_playblast_sprite_sheet_inner(cfg, ctx));
    }
    export_playblast_sprite_sheet_inner(cfg, ctx)
}

fn export_playblast_sprite_sheet_inner(cfg: &super::PlayblastJobConfig, ctx: &JobCtx) -> Result<Value> {
    ctx.check()?;
    let ss = cfg.sprite_sheet.sanitized();
    let total_frames = cfg.to.saturating_sub(cfg.from).saturating_add(1);
    let (unique_frame_indices, frame_to_unique) = map_unique_frames(&cfg.base, cfg.from, cfg.to, ss.deduplicate);
    let unique_count = unique_frame_indices.len();

    let opts = super::FrameRenderOpts::from_cfg(cfg);
    let cells = render_sprite_sheet_cells(cfg, &unique_frame_indices, opts, ss.trim_transparent, ctx)?;

    ctx.check()?;
    ctx.progress(0.75, "Packing sprite sheet...");
    let (placed, atlas_w, atlas_h) = pack_cells(&cells, ss.layout, ss.padding_px);
    let atlas_rgba = blit_cells_to_atlas(&cells, &placed, atlas_w, atlas_h)?;

    ctx.check()?;
    ctx.progress(0.85, "Encoding sprite sheet PNG...");
    let img = Image::from_u8(atlas_w, atlas_h, ChannelLayout::Rgba, atlas_rgba)
        .map_err(|e| EngineError::Other(e.to_string()))?;
    let encode_opts = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
    let png_bytes = photocraft_codecs::encode(&img, Format::Png, &encode_opts)
        .map_err(|e| EngineError::Other(e.to_string()))?;

    let fallback_stem = crate::video_cmds::safe_stem(&cfg.base.name);
    let (png_path, json_path, stem, png_filename) = resolve_sprite_sheet_paths(&cfg.path, &fallback_stem);
    if let Some(parent) = png_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", parent.display())))?;
    }

    let json_val = build_sprite_sheet_json(
        &cells,
        &placed,
        &frame_to_unique,
        &SpriteSheetJsonMeta {
            stem: &stem,
            png_filename: &png_filename,
            atlas_w,
            atlas_h,
            src_w: cfg.content_w,
            src_h: cfg.content_h,
            fps: cfg.fps,
            deduplicated: ss.deduplicate,
            merge_holds: ss.merge_holds,
            pivot: ss.pivot.coords(),
            json_format: ss.json_format,
        },
    );
    let json_bytes = serde_json::to_vec_pretty(&json_val)
        .map_err(|e| EngineError::Other(format!("serialize sprite sheet JSON: {e}")))?;

    ctx.check()?;
    ctx.progress(0.95, "Writing PNG + JSON...");
    super::write_file_atomic_portable(&png_path, &png_bytes)?;
    super::write_file_atomic_portable(&json_path, &json_bytes)?;
    ctx.progress(1.0, "Export complete");

    Ok(json!({
        "path": png_path.to_string_lossy(),
        "jsonPath": json_path.to_string_lossy(),
        "width": atlas_w,
        "height": atlas_h,
        "frames": total_frames,
        "uniqueRendered": unique_count,
        "format": "spritesheet",
        "fallback": false,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Session;

    fn paint_rect_on_active_layer(s: &mut Session, x0: u32, y0: u32, w: u32, h: u32, rgba: [f32; 4]) {
        s.edit("Paint Sprite", |doc, _| {
            if let Some(layer) = doc.layers.last_mut()
                && let Some(surf) = layer.surface_mut()
            {
                surf.fill_rect(photocraft_geom::Rect::from_xywh(x0 as i32, y0 as i32, w, h), &rgba);
            }
            Ok(())
        })
        .expect("paint sprite");
    }

    fn assert_standard_sheet(s: &mut Session, dir: &Path) {
        let std_png = dir.join("hero_std.png");
        let r_std = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": std_png.to_string_lossy(),
                    "format": "spritesheet",
                    "from": 0,
                    "to": 5,
                    "transparentBackground": true,
                    "spriteSheet": {
                        "layout": "packed",
                        "trimTransparent": true,
                        "paddingPx": 2,
                        "deduplicate": true,
                        "mergeHolds": false,
                        "jsonFormat": "standard",
                        "pivot": "bottomCenter"
                    }
                }),
            )
            .expect("standard spritesheet");
        assert_eq!(r_std["frames"], 6);
        assert_eq!(r_std["uniqueRendered"], 2);
        assert_eq!(r_std["format"], "spritesheet");
        let std_json_path = PathBuf::from(r_std["jsonPath"].as_str().unwrap());
        assert!(std_png.is_file() && std_json_path.is_file());
        let decoded = photocraft_codecs::decode(&std::fs::read(&std_png).unwrap()).unwrap();
        assert_eq!(decoded.width(), r_std["width"].as_u64().unwrap() as u32);
        assert_eq!(decoded.height(), r_std["height"].as_u64().unwrap() as u32);

        let std_doc: Value = serde_json::from_str(&std::fs::read_to_string(&std_json_path).unwrap()).unwrap();
        let std_frames = std_doc["frames"].as_array().unwrap();
        assert_eq!(std_frames.len(), 6);
        assert_eq!(std_doc["meta"]["uniqueFrames"], 2);
        assert_eq!(std_doc["meta"]["totalFrames"], 6);
        assert_eq!(std_doc["meta"]["deduplicated"], true);
        assert_eq!(std_frames[0]["uniqueIndex"], 0);
        assert_eq!(std_frames[2]["uniqueIndex"], 0);
        assert_eq!(std_frames[3]["uniqueIndex"], 1);
        assert_eq!(std_frames[5]["uniqueIndex"], 1);
        assert_eq!(std_frames[0]["duration"], 83);
        assert_eq!(std_frames[0]["spriteSourceSize"], json!({"x": 4, "y": 6, "w": 6, "h": 8}));
        assert_eq!(std_frames[3]["spriteSourceSize"], json!({"x": 12, "y": 18, "w": 10, "h": 4}));
        assert_eq!(std_frames[0]["pivot"], json!({"x": 0.5, "y": 1.0}));
    }

    fn assert_unity_and_godot_sheets(s: &mut Session, dir: &Path) {
        let unity_png = dir.join("hero_unity.png");
        let r_unity = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": unity_png.to_string_lossy(),
                    "format": "spritesheet",
                    "from": 0,
                    "to": 5,
                    "spriteSheet": {
                        "layout": "horizontalStrip",
                        "trimTransparent": true,
                        "paddingPx": 2,
                        "deduplicate": true,
                        "mergeHolds": false,
                        "jsonFormat": "unity",
                        "pivot": "bottomCenter"
                    }
                }),
            )
            .expect("unity spritesheet");
        let unity_doc: Value = serde_json::from_str(&std::fs::read_to_string(r_unity["jsonPath"].as_str().unwrap()).unwrap()).unwrap();
        let atlas_h = unity_doc["textureSize"]["h"].as_u64().unwrap();
        let sp0 = &unity_doc["sprites"][0];
        assert_eq!(unity_doc["sprites"].as_array().unwrap().len(), 6);
        assert_eq!(sp0["rect"]["y"].as_u64().unwrap(), atlas_h - (2 + 8));
        assert_eq!(sp0["pivot"]["y"].as_f64().unwrap(), 0.0);
        assert_eq!(sp0["durationMs"], 83);

        let godot_png = dir.join("hero_godot.png");
        let r_godot = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": godot_png.to_string_lossy(),
                    "format": "spritesheet",
                    "from": 0,
                    "to": 5,
                    "spriteSheet": {
                        "layout": { "fixedColumns": 1 },
                        "trimTransparent": true,
                        "paddingPx": 2,
                        "deduplicate": true,
                        "mergeHolds": false,
                        "jsonFormat": "godot",
                        "pivot": "topLeft"
                    }
                }),
            )
            .expect("godot spritesheet");
        let godot_doc: Value = serde_json::from_str(&std::fs::read_to_string(r_godot["jsonPath"].as_str().unwrap()).unwrap()).unwrap();
        let g_frames = godot_doc["animations"][0]["frames"].as_array().unwrap();
        assert_eq!(g_frames.len(), 6);
        assert_eq!(g_frames[0]["margin"], json!([4, 6, 26, 24]));
        assert_eq!(g_frames[3]["margin"], json!([12, 18, 22, 28]));
    }

    fn assert_preview_texture_warnings(doc: &Document) {
        let big_cfg = SpriteSheetConfig {
            layout: SpriteSheetLayout::HorizontalStrip,
            trim_transparent: true,
            padding_px: 4,
            deduplicate: false,
            merge_holds: true,
            json_format: SpriteSheetJsonFormat::Standard,
            pivot: SpriteSheetPivotPreset::Center,
        };
        let pv_4k = estimate_sprite_sheet_preview(doc, 0, 5, 1024, 512, &big_cfg);
        assert_eq!((pv_4k.total_frames, pv_4k.unique_frames, pv_4k.cols, pv_4k.rows), (6, 6, 6, 1));
        assert!(pv_4k.is_upper_bound);
        assert!(pv_4k.exceeds_4096);
        assert!(!pv_4k.exceeds_8192);

        let pv_8k = estimate_sprite_sheet_preview(doc, 0, 5, 2048, 512, &big_cfg);
        assert!(pv_8k.exceeds_4096);
        assert!(pv_8k.exceeds_8192);
    }

    #[test]
    fn sprite_sheet_dedupe_trim_pack_and_json_formats_standard_unity_godot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();

        // Drawing 1 on frames 0..=2: 6x8 opaque red block at (4, 6).
        paint_rect_on_active_layer(&mut s, 4, 6, 6, 8, [1.0, 0.0, 0.0, 1.0]);
        s.execute("animation.hold", json!({"frame": 0, "by": 2})).unwrap();

        // Drawing 2 on frames 3..=5: 10x4 opaque blue block at (12, 18).
        s.execute("animation.insertCel", json!({"frame": 3})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 3})).unwrap();
        paint_rect_on_active_layer(&mut s, 12, 18, 10, 4, [0.0, 0.0, 1.0, 1.0]);
        s.execute("animation.hold", json!({"frame": 3, "by": 2})).unwrap();

        assert_standard_sheet(&mut s, dir.path());
        assert_unity_and_godot_sheets(&mut s, dir.path());
        assert_preview_texture_warnings(&s.active().unwrap().doc);
    }

    #[test]
    fn parallel_sprite_sheet_export_matches_order_and_dedupe_with_live_loop() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 9, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();

        // 3 distinct drawings at frames 0, 1, 2 with distinct trim bounds, looped across 0..=8.
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        paint_rect_on_active_layer(&mut s, 2, 2, 4, 4, [1.0, 0.0, 0.0, 1.0]);
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        paint_rect_on_active_layer(&mut s, 8, 6, 6, 5, [0.0, 1.0, 0.0, 1.0]);
        s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        paint_rect_on_active_layer(&mut s, 14, 12, 8, 6, [0.0, 0.0, 1.0, 1.0]);
        s.execute("animation.loop.set", json!({"mode": "loop", "from": 0, "to": 2})).unwrap();

        let png_path = dir.path().join("loop_sheet.png");
        let res = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": png_path.to_string_lossy(),
                    "format": "spritesheet",
                    "from": 0,
                    "to": 8,
                    "transparentBackground": true,
                    "spriteSheet": {
                        "layout": "horizontalStrip",
                        "trimTransparent": true,
                        "paddingPx": 2,
                        "deduplicate": true,
                        "mergeHolds": false,
                        "jsonFormat": "standard",
                        "pivot": "center"
                    }
                }),
            )
            .expect("parallel sprite sheet with live loop");

        assert_eq!(res["frames"], 9);
        assert_eq!(res["uniqueRendered"], 3);
        let json_doc: Value = serde_json::from_str(&std::fs::read_to_string(res["jsonPath"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!(json_doc["meta"]["totalFrames"], 9);
        assert_eq!(json_doc["meta"]["uniqueFrames"], 3);
        let frames = json_doc["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 9);
        let unique_seq: Vec<u64> = frames.iter().map(|f| f["uniqueIndex"].as_u64().unwrap()).collect();
        assert_eq!(unique_seq, [0, 1, 2, 0, 1, 2, 0, 1, 2]);
        assert_eq!(frames[0]["spriteSourceSize"], json!({"x": 2, "y": 2, "w": 4, "h": 4}));
        assert_eq!(frames[1]["spriteSourceSize"], json!({"x": 8, "y": 6, "w": 6, "h": 5}));
        assert_eq!(frames[2]["spriteSourceSize"], json!({"x": 14, "y": 12, "w": 8, "h": 6}));
        assert_eq!(frames[6]["spriteSourceSize"], frames[0]["spriteSourceSize"]);
        assert_eq!(frames[7]["spriteSourceSize"], frames[1]["spriteSourceSize"]);
        assert_eq!(frames[8]["spriteSourceSize"], frames[2]["spriteSourceSize"]);
    }

    #[test]
    fn sprite_sheet_merge_holds_duration_custom_pivot_and_burn_in_preview_dims() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 10.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();

        // Drawing 1 held on frames 0..=2 (3 frames @ 10fps = 300ms), Drawing 2 held on frames 3..=4 (2 frames = 200ms).
        paint_rect_on_active_layer(&mut s, 4, 4, 6, 6, [1.0, 0.0, 0.0, 1.0]);
        s.execute("animation.hold", json!({"frame": 0, "by": 2})).unwrap();
        s.execute("animation.insertCel", json!({"frame": 3})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 3})).unwrap();
        paint_rect_on_active_layer(&mut s, 14, 14, 6, 6, [0.0, 0.0, 1.0, 1.0]);
        s.execute("animation.hold", json!({"frame": 3, "by": 1})).unwrap();

        // 1) Standard JSON with mergeHolds: true + Custom pivot [0.25, 0.75]
        let std_png = dir.path().join("merged_std.png");
        let std_res = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": std_png.to_string_lossy(),
                    "format": "spritesheet",
                    "from": 0,
                    "to": 4,
                    "transparentBackground": true,
                    "spriteSheet": {
                        "layout": "horizontalStrip",
                        "deduplicate": true,
                        "mergeHolds": true,
                        "jsonFormat": "standard",
                        "pivot": { "custom": [0.25, 0.75] }
                    }
                }),
            )
            .expect("merged standard sprite sheet");
        let std_json: Value = serde_json::from_str(&std::fs::read_to_string(std_res["jsonPath"].as_str().unwrap()).unwrap()).unwrap();
        let std_frames = std_json["frames"].as_array().unwrap();
        assert_eq!(std_frames.len(), 2, "5 held frames across 2 runs must merge into 2 JSON entries");
        assert_eq!(std_frames[0]["duration"], 300);
        assert_eq!(std_frames[1]["duration"], 200);
        assert!((std_frames[0]["pivot"]["x"].as_f64().unwrap() - 0.25).abs() < 1e-5);
        assert!((std_frames[0]["pivot"]["y"].as_f64().unwrap() - 0.75).abs() < 1e-5);

        // 2) Unity JSON with mergeHolds: true
        let unity_png = dir.path().join("merged_unity.png");
        let unity_res = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": unity_png.to_string_lossy(),
                    "format": "spritesheet",
                    "from": 0,
                    "to": 4,
                    "transparentBackground": true,
                    "spriteSheet": {
                        "layout": "horizontalStrip",
                        "deduplicate": true,
                        "mergeHolds": true,
                        "jsonFormat": "unity",
                        "pivot": { "custom": [0.25, 0.75] }
                    }
                }),
            )
            .expect("merged unity sprite sheet");
        let unity_json: Value =
            serde_json::from_str(&std::fs::read_to_string(unity_res["jsonPath"].as_str().unwrap()).unwrap()).unwrap();
        let unity_frames = unity_json["frames"].as_array().unwrap();
        assert_eq!(unity_frames.len(), 2);
        assert_eq!(unity_frames[0]["durationMs"], 300);
        assert_eq!(unity_frames[1]["durationMs"], 200);

        // 3) Godot JSON with mergeHolds: true emits relative run_len as f64 (3.0, 2.0), NOT hardcoded 1.0
        let godot_png = dir.path().join("merged_godot.png");
        let godot_res = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": godot_png.to_string_lossy(),
                    "format": "spritesheet",
                    "from": 0,
                    "to": 4,
                    "transparentBackground": true,
                    "spriteSheet": {
                        "layout": "horizontalStrip",
                        "deduplicate": true,
                        "mergeHolds": true,
                        "jsonFormat": "godot",
                        "pivot": { "custom": [0.25, 0.75] }
                    }
                }),
            )
            .expect("merged godot sprite sheet");
        let godot_json: Value =
            serde_json::from_str(&std::fs::read_to_string(godot_res["jsonPath"].as_str().unwrap()).unwrap()).unwrap();
        let godot_frames = godot_json["animations"][0]["frames"].as_array().unwrap();
        assert_eq!(godot_frames.len(), 2);
        assert!((godot_frames[0]["duration"].as_f64().unwrap() - 3.0).abs() < 1e-6);
        assert!((godot_frames[1]["duration"].as_f64().unwrap() - 2.0).abs() < 1e-6);
    }
}
