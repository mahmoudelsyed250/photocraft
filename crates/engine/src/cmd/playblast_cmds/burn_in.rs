//! Post-cache studio Burn-In Overlay (`OutsideFrame` letterbox bars or `Overlay` corner pills)
//! rendered with an embedded jitter-free 8x12 Monospace ASCII bitmap font and 1px outline.

use serde::{Deserialize, Serialize};

const GLYPH_W: u32 = 8;
const GLYPH_H: u32 = 12;
const MAX_CUSTOM_NOTE_CHARS: usize = 96;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BurnInSlot {
    #[default]
    Off,
    Scene,
    Camera,
    FrameTotal,
    Timecode,
    Fps,
    Resolution,
    Date,
    CustomNote,
}

impl BurnInSlot {
    pub const ALL: [Self; 9] = [
        Self::Off,
        Self::Scene,
        Self::Camera,
        Self::FrameTotal,
        Self::Timecode,
        Self::Fps,
        Self::Resolution,
        Self::Date,
        Self::CustomNote,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Scene => "Scene Name",
            Self::Camera => "Camera",
            Self::FrameTotal => "Frame / Total",
            Self::Timecode => "Timecode",
            Self::Fps => "FPS",
            Self::Resolution => "Resolution",
            Self::Date => "Date",
            Self::CustomNote => "Custom Note",
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Scene => 1,
            Self::Camera => 2,
            Self::FrameTotal => 3,
            Self::Timecode => 4,
            Self::Fps => 5,
            Self::Resolution => 6,
            Self::Date => 7,
            Self::CustomNote => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BurnInPlacement {
    #[default]
    OutsideFrame,
    Overlay,
}

impl BurnInPlacement {
    pub fn label(self) -> &'static str {
        match self {
            Self::OutsideFrame => "Outside Frame (Letterbox)",
            Self::Overlay => "Overlay (Corner Pills)",
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::OutsideFrame => 0,
            Self::Overlay => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BurnInSize {
    Small,
    #[default]
    Medium,
    Large,
}

impl BurnInSize {
    pub const ALL: [Self; 3] = [Self::Small, Self::Medium, Self::Large];

    pub fn label(self) -> &'static str {
        match self {
            Self::Small => "Small",
            Self::Medium => "Medium",
            Self::Large => "Large",
        }
    }

    fn tag(self) -> u8 {
        match self {
            Self::Small => 0,
            Self::Medium => 1,
            Self::Large => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BurnInPreset {
    StudioReview,
    ClientClean,
    FrameCounterOnly,
}

fn default_bg_opacity() -> f32 {
    0.65
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct BurnInConfig {
    pub enabled: bool,
    pub placement: BurnInPlacement,
    pub size: BurnInSize,
    #[serde(default = "default_bg_opacity")]
    pub bg_opacity: f32,
    pub custom_note: String,
    pub top_left: BurnInSlot,
    pub top_center: BurnInSlot,
    pub top_right: BurnInSlot,
    pub bottom_left: BurnInSlot,
    pub bottom_center: BurnInSlot,
    pub bottom_right: BurnInSlot,
}

impl Default for BurnInConfig {
    fn default() -> Self {
        let mut cfg = Self::from_preset(BurnInPreset::StudioReview);
        cfg.enabled = false;
        cfg
    }
}

impl BurnInConfig {
    pub fn from_preset(preset: BurnInPreset) -> Self {
        match preset {
            BurnInPreset::StudioReview => Self {
                enabled: true,
                placement: BurnInPlacement::OutsideFrame,
                size: BurnInSize::Medium,
                bg_opacity: 0.65,
                custom_note: String::new(),
                top_left: BurnInSlot::Scene,
                top_center: BurnInSlot::Camera,
                top_right: BurnInSlot::Date,
                bottom_left: BurnInSlot::FrameTotal,
                bottom_center: BurnInSlot::Timecode,
                bottom_right: BurnInSlot::CustomNote,
            },
            BurnInPreset::ClientClean => Self {
                enabled: true,
                placement: BurnInPlacement::Overlay,
                size: BurnInSize::Small,
                bg_opacity: 0.55,
                custom_note: String::new(),
                top_left: BurnInSlot::Scene,
                top_center: BurnInSlot::Off,
                top_right: BurnInSlot::Date,
                bottom_left: BurnInSlot::Off,
                bottom_center: BurnInSlot::Off,
                bottom_right: BurnInSlot::FrameTotal,
            },
            BurnInPreset::FrameCounterOnly => Self {
                enabled: true,
                placement: BurnInPlacement::Overlay,
                size: BurnInSize::Medium,
                bg_opacity: 0.65,
                custom_note: String::new(),
                top_left: BurnInSlot::Off,
                top_center: BurnInSlot::Off,
                top_right: BurnInSlot::Off,
                bottom_left: BurnInSlot::Off,
                bottom_center: BurnInSlot::Off,
                bottom_right: BurnInSlot::FrameTotal,
            },
        }
    }

    pub fn sanitized(&self) -> Self {
        let bg_opacity = if self.bg_opacity.is_finite() {
            self.bg_opacity.clamp(0.0, 1.0)
        } else {
            default_bg_opacity()
        };
        let custom_note = sanitize_ascii(&self.custom_note, MAX_CUSTOM_NOTE_CHARS);
        Self {
            enabled: self.enabled,
            placement: self.placement,
            size: self.size,
            bg_opacity,
            custom_note,
            top_left: self.top_left,
            top_center: self.top_center,
            top_right: self.top_right,
            bottom_left: self.bottom_left,
            bottom_center: self.bottom_center,
            bottom_right: self.bottom_right,
        }
    }

    /// Deterministic hash over all sanitized fields for chunk/sequence manifest cache invalidation.
    pub fn config_hash(&self) -> u64 {
        let clean = self.sanitized();
        let mut h = FNV_OFFSET_BASIS;
        let mix_u8 = |acc: &mut u64, b: u8| {
            *acc ^= u64::from(b);
            *acc = acc.wrapping_mul(FNV_PRIME);
        };
        mix_u8(&mut h, u8::from(clean.enabled));
        mix_u8(&mut h, clean.placement.tag());
        mix_u8(&mut h, clean.size.tag());
        let op_milli = (clean.bg_opacity * 1000.0).round() as u32;
        for b in op_milli.to_le_bytes() {
            mix_u8(&mut h, b);
        }
        for slot in [
            clean.top_left,
            clean.top_center,
            clean.top_right,
            clean.bottom_left,
            clean.bottom_center,
            clean.bottom_right,
        ] {
            mix_u8(&mut h, slot.tag());
        }
        for b in (clean.custom_note.len() as u64).to_le_bytes() {
            mix_u8(&mut h, b);
        }
        for b in clean.custom_note.as_bytes() {
            mix_u8(&mut h, *b);
        }
        h
    }

    fn has_top_slots(&self) -> bool {
        self.top_left != BurnInSlot::Off || self.top_center != BurnInSlot::Off || self.top_right != BurnInSlot::Off
    }

    fn has_bottom_slots(&self) -> bool {
        self.bottom_left != BurnInSlot::Off
            || self.bottom_center != BurnInSlot::Off
            || self.bottom_right != BurnInSlot::Off
    }
}

pub struct BurnInFrameMeta<'a> {
    pub scene_name: &'a str,
    pub camera_name: &'a str,
    pub frame_1based: usize,
    pub total_frames: usize,
    pub fps: f32,
    pub content_w: u32,
    pub content_h: u32,
    pub date_str: &'a str,
}

/// Returns today's local date formatted as `YYYY-MM-DD`.
pub fn today_date_string() -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        chrono::Local::now().format("%Y-%m-%d").to_string()
    }
    #[cfg(target_arch = "wasm32")]
    {
        "----/--/--".to_string()
    }
}

fn sanitize_ascii(raw: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_chars));
    let mut count = 0usize;
    for ch in raw.chars() {
        if count >= max_chars {
            break;
        }
        if (' '..='~').contains(&ch) {
            out.push(ch);
            count += 1;
        } else if ch.is_whitespace() {
            out.push(' ');
            count += 1;
        }
    }
    out
}

fn glyph_scale(content_w: u32, content_h: u32, size: BurnInSize) -> u32 {
    let long_edge = content_w.max(content_h);
    let base: u32 = if long_edge < 900 {
        1
    } else if long_edge < 1800 {
        2
    } else if long_edge < 3000 {
        3
    } else {
        4
    };
    match size {
        BurnInSize::Small => base.saturating_sub(1).max(1),
        BurnInSize::Medium => base,
        BurnInSize::Large => base.saturating_add(1).min(5),
    }
}

/// Computes `(top_bar_h, bottom_bar_h)` added outside the artwork when `OutsideFrame` is active.
pub fn burn_in_bar_heights(content_w: u32, content_h: u32, cfg: &BurnInConfig, needs_even: bool) -> (u32, u32) {
    if !cfg.enabled || cfg.placement == BurnInPlacement::Overlay {
        return (0, 0);
    }
    let top_active = cfg.has_top_slots();
    let bot_active = cfg.has_bottom_slots();
    if !top_active && !bot_active {
        return (0, 0);
    }
    let scale = glyph_scale(content_w, content_h, cfg.size);
    let glyph_h = GLYPH_H.saturating_mul(scale);
    let pad_y = (4 * scale).max(4);
    let bar_h = glyph_h.saturating_add(pad_y.saturating_mul(2)).max(20);
    let mut top_h = if top_active { bar_h } else { 0 };
    let mut bot_h = if bot_active { bar_h } else { 0 };
    if needs_even && !content_h.saturating_add(top_h).saturating_add(bot_h).is_multiple_of(2) {
        if bot_active {
            bot_h = bot_h.saturating_add(1);
        } else if top_active {
            top_h = top_h.saturating_add(1);
        } else {
            bot_h = bot_h.saturating_add(1);
        }
    }
    (top_h, bot_h)
}

/// Computes final `(output_w, output_h)` including any `OutsideFrame` letterbox bars.
pub fn burn_in_output_dimensions(content_w: u32, content_h: u32, cfg: &BurnInConfig, needs_even: bool) -> (u32, u32) {
    let (top_h, bot_h) = burn_in_bar_heights(content_w, content_h, cfg, needs_even);
    (content_w, content_h.saturating_add(top_h).saturating_add(bot_h))
}

fn format_fps(fps: f32) -> String {
    let clean = if fps.is_finite() && fps > 0.0 { fps } else { 24.0 };
    let rounded = clean.round();
    if (clean - rounded).abs() < 0.005 {
        format!("{} fps", rounded.max(1.0) as u32)
    } else {
        format!("{clean:.3} fps")
    }
}

fn format_timecode(frame_1based: usize, fps: f32) -> String {
    let nom_fps = if fps.is_finite() && fps > 0.0 { fps.round().max(1.0) as u64 } else { 24 };
    let f0 = frame_1based.saturating_sub(1) as u64;
    let ff = f0 % nom_fps;
    let total_sec = f0 / nom_fps;
    let ss = total_sec % 60;
    let mm = (total_sec / 60) % 60;
    let hh = (total_sec / 3600) % 100;
    format!("{hh:02}:{mm:02}:{ss:02}:{ff:02}")
}

/// Formats the ASCII display string for a single burn-in slot (returns `None` when `Off`).
pub fn format_slot_text(slot: BurnInSlot, cfg: &BurnInConfig, meta: &BurnInFrameMeta<'_>) -> Option<String> {
    match slot {
        BurnInSlot::Off => None,
        BurnInSlot::Scene => {
            let s = sanitize_ascii(meta.scene_name.trim(), 64);
            Some(if s.is_empty() { "Scene".into() } else { s })
        }
        BurnInSlot::Camera => {
            let s = sanitize_ascii(meta.camera_name.trim(), 48);
            Some(if s.is_empty() { "No Camera".into() } else { s })
        }
        BurnInSlot::FrameTotal => {
            if meta.total_frames >= 10_000 {
                Some(format!("F{:05} / {:05}", meta.frame_1based, meta.total_frames))
            } else {
                Some(format!("F{:04} / {:04}", meta.frame_1based, meta.total_frames))
            }
        }
        BurnInSlot::Timecode => Some(format_timecode(meta.frame_1based, meta.fps)),
        BurnInSlot::Fps => Some(format_fps(meta.fps)),
        BurnInSlot::Resolution => Some(format!("{}x{}", meta.content_w, meta.content_h)),
        BurnInSlot::Date => {
            let s = sanitize_ascii(meta.date_str.trim(), 32);
            Some(if s.is_empty() { "----/--/--".into() } else { s })
        }
        BurnInSlot::CustomNote => {
            let trimmed = sanitize_ascii(cfg.custom_note.trim(), MAX_CUSTOM_NOTE_CHARS);
            if trimmed.is_empty() {
                Some(format_fps(meta.fps))
            } else {
                Some(trimmed)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum HAlign {
    Left,
    Center,
    Right,
}

struct RgbaCanvas<'a> {
    pixels: &'a mut [u8],
    width: u32,
    height: u32,
}

impl<'a> RgbaCanvas<'a> {
    #[inline]
    fn blend_over_px(&mut self, x: i32, y: i32, src: [u8; 4]) {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let sa = u32::from(src[3]);
        if sa == 0 {
            return;
        }
        let idx = ((y as usize).saturating_mul(self.width as usize).saturating_add(x as usize)).saturating_mul(4);
        let Some(dst) = self.pixels.get_mut(idx..idx + 4) else {
            return;
        };
        if sa == 255 {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = 255;
            return;
        }
        let da = u32::from(dst[3]);
        if da == 0 {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
            return;
        }
        let inv_sa = 255 - sa;
        if da == 255 {
            dst[0] = ((u32::from(src[0]) * sa + u32::from(dst[0]) * inv_sa + 127) / 255) as u8;
            dst[1] = ((u32::from(src[1]) * sa + u32::from(dst[1]) * inv_sa + 127) / 255) as u8;
            dst[2] = ((u32::from(src[2]) * sa + u32::from(dst[2]) * inv_sa + 127) / 255) as u8;
            dst[3] = 255;
            return;
        }
        let sa_w = sa * 255;
        let da_w = da * inv_sa;
        let out_a_w = sa_w + da_w;
        if out_a_w == 0 {
            return;
        }
        let half = out_a_w / 2;
        dst[0] = ((u32::from(src[0]) * sa_w + u32::from(dst[0]) * da_w + half) / out_a_w).min(255) as u8;
        dst[1] = ((u32::from(src[1]) * sa_w + u32::from(dst[1]) * da_w + half) / out_a_w).min(255) as u8;
        dst[2] = ((u32::from(src[2]) * sa_w + u32::from(dst[2]) * da_w + half) / out_a_w).min(255) as u8;
        dst[3] = ((out_a_w + 127) / 255).min(255) as u8;
    }

    fn fill_rounded_rect(&mut self, x0: i32, y0: i32, w: i32, h: i32, radius: i32, color: [u8; 4]) {
        if w <= 0 || h <= 0 || color[3] == 0 {
            return;
        }
        let r = radius.max(0).min(w / 2).min(h / 2);
        let r2 = r * r;
        let x1 = x0.saturating_add(w);
        let y1 = y0.saturating_add(h);
        for y in y0..y1 {
            let dy = if y < y0 + r {
                (y0 + r) - y - 1
            } else if y >= y1 - r {
                y - (y1 - r)
            } else {
                0
            };
            for x in x0..x1 {
                let dx = if x < x0 + r {
                    (x0 + r) - x - 1
                } else if x >= x1 - r {
                    x - (x1 - r)
                } else {
                    0
                };
                if dx > 0 && dy > 0 && dx * dx + dy * dy > r2 {
                    continue;
                }
                self.blend_over_px(x, y, color);
            }
        }
    }

    fn draw_text_outlined(&mut self, text: &str, x0: i32, y0: i32, scale: u32) {
        let s = scale.max(1) as i32;
        let char_adv = (GLYPH_W as i32) * s;
        let mask_w = (text.len() as i32).saturating_mul(char_adv);
        let mask_h = (GLYPH_H as i32) * s;
        let Some(fg) = build_text_mask(text, mask_w, mask_h, s) else {
            return;
        };
        let mw = mask_w as usize;
        let black = [0u8, 0, 0, 255];
        for my in -1..=mask_h {
            for mx in -1..=mask_w {
                let is_fg = mx >= 0
                    && my >= 0
                    && mx < mask_w
                    && my < mask_h
                    && fg.get((my as usize) * mw + (mx as usize)).copied().unwrap_or(false);
                if !is_fg && mask_has_fg_neighbor(&fg, mask_w, mask_h, mx, my) {
                    self.blend_over_px(x0 + mx, y0 + my, black);
                }
            }
        }
        let white = [255u8, 255, 255, 255];
        for my in 0..mask_h {
            let row_off = (my as usize) * mw;
            for mx in 0..mask_w {
                if fg.get(row_off + (mx as usize)).copied().unwrap_or(false) {
                    self.blend_over_px(x0 + mx, y0 + my, white);
                }
            }
        }
    }
}

fn stamp_scaled_pixel(fg: &mut [bool], mw: usize, px_base: i32, py_base: i32, s: i32) {
    for sy in 0..s {
        let y_off = ((py_base + sy) as usize).saturating_mul(mw);
        for sx in 0..s {
            if let Some(cell) = fg.get_mut(y_off + (px_base + sx) as usize) {
                *cell = true;
            }
        }
    }
}

fn build_text_mask(text: &str, mask_w: i32, mask_h: i32, s: i32) -> Option<Vec<bool>> {
    if mask_w <= 0 || mask_h <= 0 {
        return None;
    }
    let mw = mask_w as usize;
    let total = mw.checked_mul(mask_h as usize)?;
    let mut fg = vec![false; total];
    let char_adv = (GLYPH_W as i32) * s;
    for (ci, b) in text.bytes().enumerate() {
        let glyph = glyph_bitmap(b);
        let gx_base = (ci as i32) * char_adv;
        for (row, &bits) in glyph.iter().enumerate() {
            if bits == 0 {
                continue;
            }
            for col in 0..8 {
                if (bits & (0x80 >> col)) != 0 {
                    stamp_scaled_pixel(&mut fg, mw, gx_base + col * s, (row as i32) * s, s);
                }
            }
        }
    }
    Some(fg)
}

fn mask_has_fg_neighbor(fg: &[bool], mask_w: i32, mask_h: i32, mx: i32, my: i32) -> bool {
    let mw = mask_w as usize;
    for dy in -1..=1 {
        for dx in -1..=1 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = mx + dx;
            let ny = my + dy;
            if nx >= 0
                && ny >= 0
                && nx < mask_w
                && ny < mask_h
                && fg.get((ny as usize) * mw + (nx as usize)).copied().unwrap_or(false)
            {
                return true;
            }
        }
    }
    false
}

fn slot_text_x(width: u32, text_w: i32, margin_x: i32, align: HAlign) -> i32 {
    let w = width as i32;
    match align {
        HAlign::Left => margin_x,
        HAlign::Center => (w - text_w) / 2,
        HAlign::Right => (w - margin_x - text_w).max(margin_x),
    }
}

fn clip_text_to_width(text: &str, max_px: i32, scale: u32) -> &str {
    let char_w = (GLYPH_W.saturating_mul(scale.max(1))) as i32;
    if char_w <= 0 || max_px <= 0 {
        return "";
    }
    let max_chars = (max_px / char_w) as usize;
    if text.len() <= max_chars {
        text
    } else {
        text.get(..max_chars).unwrap_or(text)
    }
}

fn draw_bar_row(
    canvas: &mut RgbaCanvas<'_>,
    slots: [BurnInSlot; 3],
    bar_y0: i32,
    bar_h: i32,
    scale: u32,
    cfg: &BurnInConfig,
    meta: &BurnInFrameMeta<'_>,
) {
    let margin_x = (8 * scale).max(8) as i32;
    let text_h = (GLYPH_H * scale) as i32;
    let text_y = bar_y0 + (bar_h - text_h) / 2;
    let max_slot_w = ((canvas.width as i32) - margin_x * 2).max(0);
    let aligns = [HAlign::Left, HAlign::Center, HAlign::Right];
    for (slot, align) in slots.into_iter().zip(aligns) {
        let Some(raw) = format_slot_text(slot, cfg, meta) else {
            continue;
        };
        let clipped = clip_text_to_width(&raw, max_slot_w, scale);
        if clipped.is_empty() {
            continue;
        }
        let text_w = (clipped.len() as i32) * (GLYPH_W * scale) as i32;
        let x = slot_text_x(canvas.width, text_w, margin_x, align);
        canvas.draw_text_outlined(clipped, x, text_y, scale);
    }
}

fn draw_overlay_row(
    canvas: &mut RgbaCanvas<'_>,
    slots: [BurnInSlot; 3],
    is_top: bool,
    scale: u32,
    cfg: &BurnInConfig,
    meta: &BurnInFrameMeta<'_>,
) {
    let margin_x = (10 * scale).max(8) as i32;
    let margin_y = (8 * scale).max(6) as i32;
    let pad_x = (6 * scale).max(5) as i32;
    let pad_y = (4 * scale).max(3) as i32;
    let radius = (4 * scale).max(3) as i32;
    let text_h = (GLYPH_H * scale) as i32;
    let pill_h = text_h + pad_y * 2;
    let pill_y = if is_top {
        margin_y
    } else {
        ((canvas.height as i32) - margin_y - pill_h).max(margin_y)
    };
    let bg_alpha = (cfg.bg_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    let pill_bg = [0u8, 0, 0, bg_alpha];
    let max_text_w = ((canvas.width as i32) - (margin_x + pad_x) * 2).max(0);
    let aligns = [HAlign::Left, HAlign::Center, HAlign::Right];

    for (slot, align) in slots.into_iter().zip(aligns) {
        let Some(raw) = format_slot_text(slot, cfg, meta) else {
            continue;
        };
        let clipped = clip_text_to_width(&raw, max_text_w, scale);
        if clipped.is_empty() {
            continue;
        }
        let text_w = (clipped.len() as i32) * (GLYPH_W * scale) as i32;
        let pill_w = text_w + pad_x * 2;
        let pill_x = slot_text_x(canvas.width, pill_w, margin_x, align);
        canvas.fill_rounded_rect(pill_x, pill_y, pill_w, pill_h, radius, pill_bg);
        canvas.draw_text_outlined(clipped, pill_x + pad_x, pill_y + pad_y, scale);
    }
}

/// Stamps studio Burn-In Overlay onto `src_rgba` (`content_w x content_h`), returning
/// `(out_rgba, out_w, out_h)`.
///
/// In `OutsideFrame` mode, artwork rows are copied verbatim without modifying a single pixel.
/// In `Overlay` mode, rounded corner pills are alpha-composited with source-over so transparent
/// alpha video exports stay valid.
pub fn stamp_rgba8(
    src_rgba: &[u8],
    content_w: u32,
    content_h: u32,
    cfg: &BurnInConfig,
    meta: &BurnInFrameMeta<'_>,
    needs_even: bool,
) -> (Vec<u8>, u32, u32) {
    let clean = cfg.sanitized();
    let expected_src = (content_w as usize).saturating_mul(content_h as usize).saturating_mul(4);
    if !clean.enabled || content_w == 0 || content_h == 0 || expected_src == 0 {
        return (src_rgba.to_vec(), content_w, content_h);
    }
    let scale = glyph_scale(content_w, content_h, clean.size);
    let top_slots = [clean.top_left, clean.top_center, clean.top_right];
    let bot_slots = [clean.bottom_left, clean.bottom_center, clean.bottom_right];

    match clean.placement {
        BurnInPlacement::OutsideFrame => {
            let (top_h, bot_h) = burn_in_bar_heights(content_w, content_h, &clean, needs_even);
            let out_h = content_h.saturating_add(top_h).saturating_add(bot_h);
            let row_bytes = (content_w as usize).saturating_mul(4);
            let out_len = (out_h as usize).saturating_mul(row_bytes);
            let mut out = vec![0u8; out_len];

            // Fill top and bottom letterbox bands with opaque black [0, 0, 0, 255].
            let top_bytes = (top_h as usize).saturating_mul(row_bytes);
            if let Some(top_band) = out.get_mut(..top_bytes) {
                for px in top_band.as_chunks_mut::<4>().0 {
                    *px = [0, 0, 0, 255];
                }
            }
            let content_end = top_bytes.saturating_add(expected_src);
            if let Some(bot_band) = out.get_mut(content_end..) {
                for px in bot_band.as_chunks_mut::<4>().0 {
                    *px = [0, 0, 0, 255];
                }
            }
            // Copy artwork rows verbatim into rows top_h..top_h + content_h.
            let copy_len = src_rgba.len().min(expected_src);
            if let (Some(dst_art), Some(src_art)) = (out.get_mut(top_bytes..top_bytes + copy_len), src_rgba.get(..copy_len)) {
                dst_art.copy_from_slice(src_art);
            }

            let mut canvas = RgbaCanvas { pixels: &mut out, width: content_w, height: out_h };
            if top_h > 0 {
                draw_bar_row(&mut canvas, top_slots, 0, top_h as i32, scale, &clean, meta);
            }
            if bot_h > 0 {
                draw_bar_row(
                    &mut canvas,
                    bot_slots,
                    top_h.saturating_add(content_h) as i32,
                    bot_h as i32,
                    scale,
                    &clean,
                    meta,
                );
            }
            (out, content_w, out_h)
        }
        BurnInPlacement::Overlay => {
            let mut out = vec![0u8; expected_src];
            let copy_len = src_rgba.len().min(expected_src);
            if let (Some(dst), Some(src)) = (out.get_mut(..copy_len), src_rgba.get(..copy_len)) {
                dst.copy_from_slice(src);
            }
            let mut canvas = RgbaCanvas { pixels: &mut out, width: content_w, height: content_h };
            if clean.has_top_slots() {
                draw_overlay_row(&mut canvas, top_slots, true, scale, &clean, meta);
            }
            if clean.has_bottom_slots() {
                draw_overlay_row(&mut canvas, bot_slots, false, scale, &clean, meta);
            }
            (out, content_w, content_h)
        }
    }
}

fn glyph_bitmap(byte: u8) -> &'static [u8; 12] {
    let idx = if (0x20..=0x7E).contains(&byte) {
        (byte - 0x20) as usize
    } else {
        (b'?' - 0x20) as usize
    };
    FONT_8X12.get(idx).unwrap_or(&FONT_8X12[0])
}

/// Complete fixed-width 8x12 ASCII printable (0x20..=0x7E) Monospace bitmap font (95 glyphs).
/// Each byte encodes 8 pixels (MSB = leftmost pixel, LSB = rightmost pixel) across 12 rows.
const FONT_8X12: [[u8; 12]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x20 ' '
    [0x00, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00], // 0x21 '!'
    [0x00, 0x66, 0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x22 '"'
    [0x00, 0x36, 0x36, 0x7F, 0x36, 0x36, 0x7F, 0x36, 0x36, 0x00, 0x00, 0x00], // 0x23 '#'
    [0x00, 0x18, 0x3E, 0x60, 0x60, 0x3C, 0x06, 0x06, 0x7C, 0x18, 0x00, 0x00], // 0x24 '$'
    [0x00, 0x62, 0x66, 0x0C, 0x18, 0x18, 0x30, 0x66, 0x46, 0x00, 0x00, 0x00], // 0x25 '%'
    [0x00, 0x38, 0x6C, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00, 0x00, 0x00], // 0x26 '&'
    [0x00, 0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x27 '\''
    [0x00, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00, 0x00, 0x00], // 0x28 '('
    [0x00, 0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00, 0x00, 0x00], // 0x29 ')'
    [0x00, 0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x2A '*'
    [0x00, 0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x2B '+'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30, 0x00, 0x00], // 0x2C ','
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x2D '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00], // 0x2E '.'
    [0x00, 0x02, 0x06, 0x0C, 0x18, 0x18, 0x30, 0x60, 0x40, 0x00, 0x00, 0x00], // 0x2F '/'
    [0x00, 0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00], // 0x30 '0'
    [0x00, 0x18, 0x38, 0x78, 0x18, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00, 0x00], // 0x31 '1'
    [0x00, 0x3C, 0x66, 0x06, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00, 0x00], // 0x32 '2'
    [0x00, 0x3C, 0x66, 0x06, 0x06, 0x1C, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00], // 0x33 '3'
    [0x00, 0x0C, 0x1C, 0x3C, 0x6C, 0xCC, 0xFE, 0x0C, 0x0C, 0x0C, 0x00, 0x00], // 0x34 '4'
    [0x00, 0x7E, 0x60, 0x60, 0x7C, 0x06, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00], // 0x35 '5'
    [0x00, 0x3C, 0x66, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00], // 0x36 '6'
    [0x00, 0x7E, 0x66, 0x06, 0x0C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00], // 0x37 '7'
    [0x00, 0x3C, 0x66, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00], // 0x38 '8'
    [0x00, 0x3C, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00], // 0x39 '9'
    [0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x00], // 0x3A ':'
    [0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x30, 0x00, 0x00], // 0x3B ';'
    [0x00, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x00, 0x00], // 0x3C '<'
    [0x00, 0x00, 0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x3D '='
    [0x00, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x00, 0x00], // 0x3E '>'
    [0x00, 0x3C, 0x66, 0x06, 0x0C, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00], // 0x3F '?'
    [0x00, 0x3C, 0x66, 0x6E, 0x6A, 0x6E, 0x60, 0x62, 0x66, 0x3C, 0x00, 0x00], // 0x40 '@'
    [0x00, 0x18, 0x3C, 0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00, 0x00], // 0x41 'A'
    [0x00, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x00, 0x00], // 0x42 'B'
    [0x00, 0x3C, 0x66, 0x60, 0x60, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00, 0x00], // 0x43 'C'
    [0x00, 0x78, 0x6C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00, 0x00], // 0x44 'D'
    [0x00, 0x7E, 0x60, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x60, 0x7E, 0x00, 0x00], // 0x45 'E'
    [0x00, 0x7E, 0x60, 0x60, 0x60, 0x7C, 0x60, 0x60, 0x60, 0x60, 0x00, 0x00], // 0x46 'F'
    [0x00, 0x3C, 0x66, 0x60, 0x60, 0x6E, 0x66, 0x66, 0x66, 0x3E, 0x00, 0x00], // 0x47 'G'
    [0x00, 0x66, 0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00], // 0x48 'H'
    [0x00, 0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00], // 0x49 'I'
    [0x00, 0x1E, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00, 0x00], // 0x4A 'J'
    [0x00, 0x66, 0x6C, 0x78, 0x70, 0x70, 0x78, 0x6C, 0x66, 0x66, 0x00, 0x00], // 0x4B 'K'
    [0x00, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00, 0x00], // 0x4C 'L'
    [0x00, 0xC6, 0xEE, 0xFE, 0xD6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x00, 0x00], // 0x4D 'M'
    [0x00, 0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00], // 0x4E 'N'
    [0x00, 0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00], // 0x4F 'O'
    [0x00, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x60, 0x00, 0x00], // 0x50 'P'
    [0x00, 0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00, 0x00], // 0x51 'Q'
    [0x00, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x66, 0x00, 0x00], // 0x52 'R'
    [0x00, 0x3C, 0x66, 0x60, 0x30, 0x1C, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00], // 0x53 'S'
    [0x00, 0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00], // 0x54 'T'
    [0x00, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00], // 0x55 'U'
    [0x00, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x3C, 0x18, 0x00, 0x00], // 0x56 'V'
    [0x00, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xD6, 0xFE, 0xEE, 0xC6, 0x00, 0x00], // 0x57 'W'
    [0x00, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x66, 0x66, 0x66, 0x00, 0x00], // 0x58 'X'
    [0x00, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00], // 0x59 'Y'
    [0x00, 0x7E, 0x06, 0x0C, 0x18, 0x18, 0x30, 0x60, 0x60, 0x7E, 0x00, 0x00], // 0x5A 'Z'
    [0x00, 0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00, 0x00], // 0x5B '['
    [0x00, 0x40, 0x60, 0x30, 0x18, 0x18, 0x0C, 0x06, 0x02, 0x00, 0x00, 0x00], // 0x5C '\\'
    [0x00, 0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00, 0x00], // 0x5D ']'
    [0x00, 0x18, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x5E '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00], // 0x5F '_'
    [0x00, 0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x60 '`'
    [0x00, 0x00, 0x00, 0x3C, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x00, 0x00], // 0x61 'a'
    [0x00, 0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x7C, 0x00, 0x00], // 0x62 'b'
    [0x00, 0x00, 0x00, 0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00, 0x00], // 0x63 'c'
    [0x00, 0x06, 0x06, 0x3E, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00, 0x00], // 0x64 'd'
    [0x00, 0x00, 0x00, 0x3C, 0x66, 0x7E, 0x60, 0x60, 0x66, 0x3C, 0x00, 0x00], // 0x65 'e'
    [0x00, 0x1C, 0x30, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x00, 0x00], // 0x66 'f'
    [0x00, 0x00, 0x00, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x66, 0x3C, 0x00], // 0x67 'g'
    [0x00, 0x60, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00], // 0x68 'h'
    [0x00, 0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00], // 0x69 'i'
    [0x00, 0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00], // 0x6A 'j'
    [0x00, 0x60, 0x60, 0x66, 0x6C, 0x78, 0x78, 0x6C, 0x66, 0x66, 0x00, 0x00], // 0x6B 'k'
    [0x00, 0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00], // 0x6C 'l'
    [0x00, 0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xD6, 0xC6, 0xC6, 0xC6, 0x00, 0x00], // 0x6D 'm'
    [0x00, 0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x00, 0x00], // 0x6E 'n'
    [0x00, 0x00, 0x00, 0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00, 0x00], // 0x6F 'o'
    [0x00, 0x00, 0x00, 0x7C, 0x66, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00], // 0x70 'p'
    [0x00, 0x00, 0x00, 0x3E, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x06, 0x06, 0x00], // 0x71 'q'
    [0x00, 0x00, 0x00, 0x7C, 0x66, 0x60, 0x60, 0x60, 0x60, 0x60, 0x00, 0x00], // 0x72 'r'
    [0x00, 0x00, 0x00, 0x3E, 0x60, 0x3C, 0x06, 0x06, 0x66, 0x3C, 0x00, 0x00], // 0x73 's'
    [0x00, 0x30, 0x30, 0x7C, 0x30, 0x30, 0x30, 0x30, 0x36, 0x1C, 0x00, 0x00], // 0x74 't'
    [0x00, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x00, 0x00], // 0x75 'u'
    [0x00, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x3C, 0x18, 0x00, 0x00], // 0x76 'v'
    [0x00, 0x00, 0x00, 0xC6, 0xC6, 0xC6, 0xD6, 0xD6, 0xFE, 0x6C, 0x00, 0x00], // 0x77 'w'
    [0x00, 0x00, 0x00, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x66, 0x66, 0x00, 0x00], // 0x78 'x'
    [0x00, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x3E, 0x06, 0x66, 0x3C, 0x00], // 0x79 'y'
    [0x00, 0x00, 0x00, 0x7E, 0x0C, 0x18, 0x30, 0x60, 0x60, 0x7E, 0x00, 0x00], // 0x7A 'z'
    [0x00, 0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x18, 0x18, 0x0E, 0x00, 0x00], // 0x7B '{'
    [0x00, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00], // 0x7C '|'
    [0x00, 0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x18, 0x18, 0x70, 0x00, 0x00], // 0x7D '}'
    [0x00, 0x32, 0x6E, 0x4C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // 0x7E '~'
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burn_in_outside_frame_preserves_artwork_pixels_and_overlay_stamps_corner_pills() {
        let content_w = 320u32;
        let content_h = 180u32;
        // Distinct non-uniform artwork pattern so any accidental modification is caught immediately.
        let mut src = vec![0u8; (content_w as usize) * (content_h as usize) * 4];
        for (i, px) in src.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = [(i % 251) as u8, ((i * 7) % 251) as u8, ((i * 13) % 251) as u8, 128];
        }
        let meta = BurnInFrameMeta {
            scene_name: "Shot_01",
            camera_name: "CamA",
            frame_1based: 12,
            total_frames: 48,
            fps: 24.0,
            content_w,
            content_h,
            date_str: "2027-01-01",
        };

        // 1. OutsideFrame: expands height, copies artwork rows bit-identically, draws non-black glyphs in bars.
        let cfg_out = BurnInConfig::from_preset(BurnInPreset::StudioReview);
        let (top_h, bot_h) = burn_in_bar_heights(content_w, content_h, &cfg_out, true);
        assert!(top_h >= 20 && bot_h >= 20);
        let (out_rgba, out_w, out_h) = stamp_rgba8(&src, content_w, content_h, &cfg_out, &meta, true);
        assert_eq!(out_w, content_w);
        assert_eq!(out_h, content_h + top_h + bot_h);
        assert!(out_h.is_multiple_of(2));

        let row_bytes = (content_w as usize) * 4;
        let art_start = (top_h as usize) * row_bytes;
        let art_end = art_start + src.len();
        assert_eq!(&out_rgba[art_start..art_end], src.as_slice(), "OutsideFrame must leave artwork bit-identical");

        let top_has_glyph = out_rgba[..art_start].as_chunks::<4>().0.iter().any(|p| p[0] == 255 && p[1] == 255 && p[2] == 255);
        let bot_has_glyph = out_rgba[art_end..].as_chunks::<4>().0.iter().any(|p| p[0] == 255 && p[1] == 255 && p[2] == 255);
        assert!(top_has_glyph, "top letterbox bar must contain rendered white text");
        assert!(bot_has_glyph, "bottom letterbox bar must contain rendered white text");

        // 2. Overlay: preserves exact dimensions and composites corner pill alpha cleanly over transparent pixels.
        let mut cfg_ov = BurnInConfig::from_preset(BurnInPreset::FrameCounterOnly);
        cfg_ov.bg_opacity = 0.5;
        let transparent_src = vec![0u8; (content_w as usize) * (content_h as usize) * 4];
        let (ov_rgba, ov_w, ov_h) = stamp_rgba8(&transparent_src, content_w, content_h, &cfg_ov, &meta, true);
        assert_eq!((ov_w, ov_h), (content_w, content_h));
        let has_translucent_pill = ov_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] > 100 && p[3] < 160);
        let has_white_glyph = ov_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .any(|p| p[0] == 255 && p[1] == 255 && p[2] == 255 && p[3] == 255);
        assert!(has_translucent_pill, "Overlay must render translucent corner pill with valid alpha");
        assert!(has_white_glyph, "Overlay must render crisp white glyph text");
        // Top-left corner stays fully transparent in FrameCounterOnly preset.
        assert_eq!(&ov_rgba[0..4], &[0, 0, 0, 0]);

        // 3. config_hash changes when any slot, placement, or custom note changes.
        let h0 = cfg_out.config_hash();
        let mut mod_slot = cfg_out.clone();
        mod_slot.top_left = BurnInSlot::Resolution;
        assert_ne!(h0, mod_slot.config_hash());

        let mut mod_place = cfg_out.clone();
        mod_place.placement = BurnInPlacement::Overlay;
        assert_ne!(h0, mod_place.config_hash());

        let mut mod_note = cfg_out.clone();
        mod_note.custom_note = "Director Pass v2".into();
        assert_ne!(h0, mod_note.config_hash());
    }
}
