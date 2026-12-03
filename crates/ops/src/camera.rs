//! 2D animation camera evaluation helpers re-exported at the operations layer.

pub use photocraft_doc::{
    CameraAspectPreset, CameraCut, CameraCutTrack, CameraId, CameraInterp, CameraKey, CameraMotionBlur, CameraPose, CameraRig, CameraSafeGuides,
    CameraTrack, HandheldPreset, HandheldShake, ImpactShake, pivot_zoom_rotate_offset,
};
use photocraft_doc::{Affine, Size};

/// Evaluates the interpolated camera pose at `frame`.
pub fn camera_at(track: &CameraTrack, frame: usize) -> CameraPose {
    track.eval_at(frame)
}

/// Maps output viewport pixels of `out_size` into document pixels for `pose`.
pub fn camera_affine(pose: CameraPose, doc_size: Size, out_size: Size) -> Affine {
    pose.doc_from_viewport_affine(doc_size, out_size)
}

/// Returns the four corners `(TL, TR, BR, BL)` of the camera frame in document space.
pub fn camera_viewport_corners(pose: CameraPose, doc_size: Size) -> [[f64; 2]; 4] {
    pose.viewport_corners(doc_size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_helpers_delegate_cleanly() {
        let mut track = CameraTrack::default();
        track.set_key(CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, interp: CameraInterp::Linear, ..Default::default() });
        track.set_key(CameraKey { frame: 2, x: 20.0, y: 10.0, zoom: 2.0, rotation: 0.0, interp: CameraInterp::Linear, ..Default::default() });

        let pose = camera_at(&track, 1);
        assert!((pose.x - 10.0).abs() < 1e-4);
        assert!((pose.zoom - 2.0_f32.sqrt()).abs() < 1e-4);

        let corners = camera_viewport_corners(pose, Size::new(120, 90));
        assert!(corners[0][0] > 0.0 && corners[2][0] < 120.0);
        let aff = camera_affine(pose, Size::new(120, 90), Size::new(60, 45));
        assert!(aff.determinant().is_finite());
    }
}
