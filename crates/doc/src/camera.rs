//! 2D animation camera keyframes and pose interpolation.
//!
//! Poses are stored relative to the canvas center: `(x, y)` shifts the camera center in document
//! pixels, `zoom` scales magnification (`1.0` = full canvas, `2.0` = 2× zoom-in), and `rotation`
//! turns the camera frame in degrees clockwise.

use std::hash::{Hash, Hasher};

use photocraft_geom::{Affine, Point, Size};
use serde::{Deserialize, Serialize};

/// Upper bound on keyframes a single camera track can hold.
pub const MAX_CAMERA_KEYS: usize = 50_000;
/// Minimum allowed camera zoom factor.
pub const MIN_CAMERA_ZOOM: f32 = 0.05;
/// Maximum allowed camera zoom factor.
pub const MAX_CAMERA_ZOOM: f32 = 20.0;
/// Maximum absolute pan offset in document pixels along each axis.
pub const MAX_CAMERA_OFFSET: f32 = 100_000.0;
/// Maximum absolute camera rotation angle in degrees.
pub const MAX_CAMERA_ROTATION: f32 = 3_600.0;

/// Interpolation curve from one camera keyframe to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CameraInterp {
    Hold,
    #[default]
    Linear,
    EaseInOut,
}

/// One animated 2D camera keyframe at 0-based `frame`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraKey {
    pub frame: u32,
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub rotation: f32,
    pub interp: CameraInterp,
}

impl Default for CameraKey {
    fn default() -> Self {
        Self {
            frame: 0,
            x: 0.0,
            y: 0.0,
            zoom: 1.0,
            rotation: 0.0,
            interp: CameraInterp::Linear,
        }
    }
}

impl CameraKey {
    /// Replaces non-finite floats with safe defaults and clamps every field into valid bounds.
    pub fn sanitize(&mut self) {
        self.x = finite_clamp(self.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
        self.y = finite_clamp(self.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
        self.zoom = finite_clamp(self.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
        self.rotation = finite_clamp(self.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION);
    }

    /// Extracts the plain spatial pose of this keyframe.
    pub fn pose(&self) -> CameraPose {
        CameraPose {
            x: finite_clamp(self.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            y: finite_clamp(self.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            zoom: finite_clamp(self.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            rotation: finite_clamp(self.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
        }
    }
}

/// Evaluated 2D camera transform on one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPose {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub rotation: f32,
}

impl Default for CameraPose {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0 }
    }
}

impl CameraPose {
    /// True when the pose matches the unmodified full-canvas camera within numerical tolerance.
    pub fn is_identity(self) -> bool {
        self.x.abs() < 1e-4
            && self.y.abs() < 1e-4
            && (self.zoom - 1.0).abs() < 1e-4
            && self.rotation.abs() < 1e-4
    }

    /// Feeds canonicalized bit representations into a frame content stamp hasher.
    pub fn hash_into(&self, h: &mut impl Hasher) {
        canon_bits(self.x).hash(h);
        canon_bits(self.y).hash(h);
        canon_bits(self.zoom).hash(h);
        canon_bits(self.rotation).hash(h);
    }

    /// Affine mapping output viewport pixels `[0..out_w, 0..out_h]` into document pixel space.
    pub fn doc_from_viewport_affine(self, doc_size: Size, out_size: Size) -> Affine {
        let dw = f64::from(doc_size.width.max(1));
        let dh = f64::from(doc_size.height.max(1));
        let ow = f64::from(out_size.width.max(1));
        let oh = f64::from(out_size.height.max(1));
        let zoom = f64::from(finite_clamp(self.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM));
        let ox = f64::from(finite_clamp(self.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET));
        let oy = f64::from(finite_clamp(self.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET));
        let rot = f64::from(finite_clamp(self.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)).to_radians();

        let to_center = Affine::translate(-(ow * 0.5), -(oh * 0.5));
        let scale = Affine { m: [(dw / ow) / zoom, 0.0, 0.0, (dh / oh) / zoom, 0.0, 0.0] };
        let rotate = Affine::rotate(rot);
        let to_doc = Affine::translate(dw * 0.5 + ox, dh * 0.5 + oy);
        to_center.then(&scale).then(&rotate).then(&to_doc)
    }

    /// Four corners `(TL, TR, BR, BL)` of the camera aperture in document pixel space.
    pub fn viewport_corners(self, doc_size: Size) -> [[f64; 2]; 4] {
        let w = f64::from(doc_size.width.max(1));
        let h = f64::from(doc_size.height.max(1));
        let aff = self.doc_from_viewport_affine(doc_size, doc_size);
        let pts = [Point::new(0.0, 0.0), Point::new(w, 0.0), Point::new(w, h), Point::new(0.0, h)];
        pts.map(|p| {
            let mapped = aff.apply(p);
            [mapped.x, mapped.y]
        })
    }
}

/// Optional document-level 2D animation camera track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraTrack {
    pub enabled: bool,
    pub keys: Vec<CameraKey>,
}

impl Default for CameraTrack {
    fn default() -> Self {
        Self { enabled: true, keys: Vec::new() }
    }
}

impl CameraTrack {
    /// Sanitizes values, sorts keyframes chronologically, removes duplicate frames, and caps count.
    pub fn normalize(&mut self) {
        for key in &mut self.keys {
            key.sanitize();
        }
        self.keys.sort_by_key(|k| k.frame);
        // Walk backwards so later duplicate entries replace earlier ones cleanly.
        let mut deduped: Vec<CameraKey> = Vec::with_capacity(self.keys.len().min(MAX_CAMERA_KEYS));
        for key in self.keys.drain(..) {
            if let Some(last) = deduped.last_mut()
                && last.frame == key.frame
            {
                *last = key;
            } else if deduped.len() < MAX_CAMERA_KEYS {
                deduped.push(key);
            }
        }
        self.keys = deduped;
    }

    /// Evaluates the interpolated camera pose at `frame`.
    pub fn eval_at(&self, frame: usize) -> CameraPose {
        if !self.enabled || self.keys.is_empty() {
            return CameraPose::default();
        }
        let idx = self.keys.partition_point(|k| (k.frame as usize) <= frame);
        if idx == 0 {
            return self.keys[0].pose();
        }
        if idx >= self.keys.len() {
            return self.keys[self.keys.len() - 1].pose();
        }
        let a = &self.keys[idx - 1];
        let b = &self.keys[idx];
        let span = b.frame.saturating_sub(a.frame);
        if span == 0 || a.interp == CameraInterp::Hold {
            return a.pose();
        }
        let raw_t = ((frame.saturating_sub(a.frame as usize)) as f32 / span as f32).clamp(0.0, 1.0);
        let u = match a.interp {
            CameraInterp::Hold => 0.0,
            CameraInterp::Linear => raw_t,
            CameraInterp::EaseInOut => raw_t * raw_t * (3.0 - 2.0 * raw_t),
        };
        let pa = a.pose();
        let pb = b.pose();
        CameraPose {
            x: finite_clamp(pa.x + (pb.x - pa.x) * u, pa.x, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            y: finite_clamp(pa.y + (pb.y - pa.y) * u, pa.y, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            zoom: finite_clamp(pa.zoom + (pb.zoom - pa.zoom) * u, pa.zoom, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            rotation: finite_clamp(pa.rotation + (pb.rotation - pa.rotation) * u, pa.rotation, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
        }
    }

    /// Inserts or replaces the keyframe at `key.frame`, maintaining sorted invariant.
    pub fn set_key(&mut self, mut key: CameraKey) {
        key.sanitize();
        if let Some(existing) = self.keys.iter_mut().find(|k| k.frame == key.frame) {
            *existing = key;
        } else if self.keys.len() < MAX_CAMERA_KEYS {
            let pos = self.keys.partition_point(|k| k.frame < key.frame);
            self.keys.insert(pos, key);
        }
    }

    /// Removes the keyframe at `frame`, returning true when a keyframe was present.
    pub fn delete_key(&mut self, frame: u32) -> bool {
        let before = self.keys.len();
        self.keys.retain(|k| k.frame != frame);
        self.keys.len() != before
    }

    /// Returns the keyframe authored directly on `frame`, if any.
    pub fn key_at(&self, frame: u32) -> Option<&CameraKey> {
        self.keys.binary_search_by_key(&frame, |k| k.frame).ok().and_then(|i| self.keys.get(i))
    }
}

fn finite_clamp(v: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if v.is_finite() { v.clamp(min, max) } else { fallback }
}

fn canon_bits(v: f32) -> u32 {
    if !v.is_finite() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_hold_linear_and_ease_in_out() {
        let mut track = CameraTrack { enabled: true, keys: Vec::new() };
        track.set_key(CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, interp: CameraInterp::Linear });
        track.set_key(CameraKey { frame: 4, x: 40.0, y: 20.0, zoom: 2.0, rotation: 20.0, interp: CameraInterp::Hold });
        track.set_key(CameraKey { frame: 8, x: 80.0, y: 0.0, zoom: 1.0, rotation: 0.0, interp: CameraInterp::EaseInOut });
        track.set_key(CameraKey { frame: 12, x: 160.0, y: 0.0, zoom: 1.0, rotation: 0.0, interp: CameraInterp::Linear });

        let mid_lin = track.eval_at(2);
        assert!((mid_lin.x - 20.0).abs() < 1e-4);
        assert!((mid_lin.zoom - 1.5).abs() < 1e-4);

        // 4..8 holds key at frame 4.
        let held = track.eval_at(7);
        assert!((held.x - 40.0).abs() < 1e-4);
        assert!((held.zoom - 2.0).abs() < 1e-4);

        // 8..12 smoothsteps: t=0.25 -> u = 0.0625 * 2.5 = 0.15625, dx = 80 * 0.15625 = 12.5.
        let eased = track.eval_at(9);
        assert!((eased.x - 92.5).abs() < 1e-3);
        assert!((track.eval_at(10).x - 120.0).abs() < 1e-4);
    }

    #[test]
    fn sanitizes_non_finite_values_and_computes_viewport_corners() {
        let mut bad = CameraKey {
            frame: 0,
            x: f32::NAN,
            y: f32::INFINITY,
            zoom: -5.0,
            rotation: f32::NEG_INFINITY,
            interp: CameraInterp::Linear,
        };
        bad.sanitize();
        assert_eq!(bad.x, 0.0);
        assert_eq!(bad.y, 0.0);
        assert_eq!(bad.zoom, MIN_CAMERA_ZOOM);
        assert_eq!(bad.rotation, 0.0);

        let pose = CameraPose { x: 10.0, y: 0.0, zoom: 2.0, rotation: 0.0 };
        let corners = pose.viewport_corners(Size::new(100, 80));
        // Centered at (50+10, 40) = (60, 40) with half-size (25, 20) -> X in [35, 85], Y in [20, 60].
        assert!((corners[0][0] - 35.0).abs() < 1e-6);
        assert!((corners[0][1] - 20.0).abs() < 1e-6);
        assert!((corners[2][0] - 85.0).abs() < 1e-6);
        assert!((corners[2][1] - 60.0).abs() < 1e-6);
    }
}
