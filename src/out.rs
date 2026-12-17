//! What a run leaves behind: cameras, points, and the two files the rest of
//! the family reads (scene.ply and poses.json, as vdvlt's docs/BACKEND.md
//! describes them).

use crate::fsx;
use crate::util::reserve;
use std::path::Path;

/// One frame's camera: row-major 4x4 camera-to-world (OpenCV axes: +X right,
/// +Y down, +Z forward) and row-major 3x3 intrinsics at the working size.
#[derive(Clone, Debug)]
pub struct Camera {
    pub c2w: [f64; 16],
    pub k: [f64; 9],
    /// Radial lens distortion k1, k2 (OpenCV's), zero until the cameras are refined.
    pub dist: [f64; 2],
}

/// Decode the camera head's nine numbers per frame (translation, quaternion
/// xyzw, vertical and horizontal field of view; camera from world) and
/// re-express every camera in the first one's frame, so frame 0 is the
/// identity. `dims` is each frame's working height and width.
pub fn cameras(enc: &[[f32; 9]], dims: &[(usize, usize)]) -> Result<Vec<Camera>, String> {
    // World-from-camera rotation (row-major) and camera position, per frame.
    let mut world: Vec<([f64; 9], [f64; 3])> = Vec::with_capacity(enc.len());
    let mut ks = Vec::with_capacity(enc.len());
    for (n, e) in enc.iter().enumerate() {
        let e = e.map(|v| v as f64);
        let (h, w) = dims[n];
        let (i, j, k, r) = (e[3], e[4], e[5], e[6]);
        let s = 2.0 / (i * i + j * j + k * k + r * r);
        // Camera-from-world rotation.
        let m = [
            1.0 - s * (j * j + k * k),
            s * (i * j - k * r),
            s * (i * k + j * r),
            s * (i * j + k * r),
            1.0 - s * (i * i + k * k),
            s * (j * k - i * r),
            s * (i * k - j * r),
            s * (j * k + i * r),
            1.0 - s * (i * i + j * j),
        ];
        let t = [e[0], e[1], e[2]];
        // Inverse of [R | t]: [R^T | -R^T t].
        let rt = [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
        let c = [0, 1, 2].map(|a| -(rt[a * 3] * t[0] + rt[a * 3 + 1] * t[1] + rt[a * 3 + 2] * t[2]));
        let (fy, fx) = ((h as f64 / 2.0) / (e[7] / 2.0).tan(), (w as f64 / 2.0) / (e[8] / 2.0).tan());
        let kk = [fx, 0.0, w as f64 / 2.0, 0.0, fy, h as f64 / 2.0, 0.0, 0.0, 1.0];
        if rt.iter().chain(&c).chain(&kk).any(|v| !v.is_finite()) || fx <= 0.0 || fy <= 0.0 {
            return Err(format!("frame {n}: the camera is not a finite number: the reconstruction diverged"));
        }
        world.push((rt, c));
        ks.push(kk);
    }
    // Camera 0 from world = inverse of world from camera 0.
    let (r0, c0) = world[0];
    let inv = [r0[0], r0[3], r0[6], r0[1], r0[4], r0[7], r0[2], r0[5], r0[8]];
    let mul = |a: &[f64; 9], b: &[f64; 9]| -> [f64; 9] { std::array::from_fn(|i| (0..3).map(|k| a[(i / 3) * 3 + k] * b[k * 3 + i % 3]).sum()) };
    Ok(world
        .iter()
        .zip(ks)
        .map(|((r, c), k)| {
            let rr = mul(&inv, r);
            let d = [c[0] - c0[0], c[1] - c0[1], c[2] - c0[2]];
            let t = [0, 1, 2].map(|a| inv[a * 3] * d[0] + inv[a * 3 + 1] * d[1] + inv[a * 3 + 2] * d[2]);
            Camera { c2w: [rr[0], rr[1], rr[2], t[0], rr[3], rr[4], rr[5], t[1], rr[6], rr[7], rr[8], t[2], 0.0, 0.0, 0.0, 1.0], k, dist: [0.0; 2] }
        })
        .collect())
}

/// A frame's lens distortion for poses.json: nothing for a lens without any,
/// so a run that was not refined is written as dvlt writes it.
pub fn dist_json(c: &Camera) -> String {
    if c.dist == [0.0; 2] {
        return String::new();
    }
    format!(",\n      \"distortion\": [{:.6}, {:.6}]", c.dist[0], c.dist[1])
}

/// poses.json, in the layout and precision dvlt writes.
pub fn write_poses(path: &Path, cams: &[Camera]) -> Result<(), String> {
    // Six decimals; a value that rounds to zero is written without a sign.
    let num = |x: &f64| if (x * 1e6).round() == 0.0 { "0.000000".to_string() } else { format!("{x:.6}") };
    let list = |v: &[f64]| v.iter().map(num).collect::<Vec<_>>().join(", ");
    let mut s = String::from("{\n  \"frames\": [\n");
    for (i, c) in cams.iter().enumerate() {
        s.push_str(&format!(
            "    {{\n      \"extrinsics_c2w\": [{}],\n      \"intrinsics\": [{}]{}\n    }}{}\n",
            list(&c.c2w),
            list(&c.k),
            dist_json(c),
            if i + 1 < cams.len() { "," } else { "" }
        ));
    }
    s.push_str("  ]\n}\n");
    fsx::write_text(path, &s)
}

/// The points of a run: every pixel whose doubt is under `limit`, as a world
/// point with its photo's colour. `count` is how many that is (keep::cut
/// says), less any that did not come out as finite numbers. `dims` is each
/// frame's working height and width.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn cloud(cams: &[Camera], depths: &[Vec<f32>], doubts: &[Vec<u16>], limit: u32, count: usize, frames: &[Vec<u8>], dims: &[(usize, usize)]) -> Result<(Vec<[f32; 3]>, Vec<[u8; 3]>), String> {
    let (mut xyz, mut rgb) = (Vec::new(), Vec::new());
    reserve(&mut xyz, count, "the point cloud")?;
    reserve(&mut rgb, count, "the point cloud's colours")?;
    for (f, cam) in cams.iter().enumerate() {
        let (m, k) = (cam.c2w.map(|v| v as f32), cam.k.map(|v| v as f32));
        let (h, w) = dims[f];
        for y in 0..h {
            let ry = (y as f32 - k[5]) / k[4];
            for x in 0..w {
                let i = y * w + x;
                if doubts[f][i] as u32 >= limit {
                    continue;
                }
                let d = depths[f][i];
                let c = [(x as f32 - k[2]) / k[0] * d, ry * d, d];
                let p = [0, 1, 2].map(|a| m[a * 4] * c[0] + m[a * 4 + 1] * c[1] + m[a * 4 + 2] * c[2] + m[a * 4 + 3]);
                // One NaN would poison every bound and the up estimate.
                if p.iter().all(|v| v.is_finite()) {
                    xyz.push(p);
                    rgb.push([frames[f][i * 3], frames[f][i * 3 + 1], frames[f][i * 3 + 2]]);
                }
            }
        }
    }
    Ok((xyz, rgb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_camera_is_the_origin() {
        // Two cameras with arbitrary poses; quaternions deliberately not unit length.
        let enc = [[0.3f32, -0.2, 1.5, 0.2, -0.4, 0.1, 1.7, 0.8, 1.1], [-1.0, 0.4, 0.2, -0.3, 0.9, 0.5, 0.2, 0.8, 1.1]];
        let cams = cameras(&enc, &[(336, 512); 2]).unwrap();
        let id = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        for (a, b) in cams[0].c2w.iter().zip(id) {
            assert!((a - b).abs() < 1e-12);
        }
        // The second is a rigid motion: its rotation's rows are unit and orthogonal.
        let m = cams[1].c2w;
        let dot = |a: usize, b: usize| (0..3).map(|i| m[a * 4 + i] * m[b * 4 + i]).sum::<f64>();
        assert!((dot(0, 0) - 1.0).abs() < 1e-12 && dot(0, 1).abs() < 1e-12 && dot(1, 2).abs() < 1e-12);
        // Field of view to focal length: half the height over tan(half the vertical angle).
        assert!((cams[0].k[4] - 168.0 / (0.4f32 as f64).tan()).abs() < 1e-3);
        assert_eq!((cams[0].k[2], cams[0].k[5]), (256.0, 168.0));
        // A frame on the grid turned a quarter: its own height and width.
        let cams = cameras(&enc, &[(336, 512), (512, 336)]).unwrap();
        assert_eq!((cams[1].k[2], cams[1].k[5]), (168.0, 256.0));
        assert!((cams[1].k[4] - 256.0 / (0.4f32 as f64).tan()).abs() < 1e-3);
    }

    #[test]
    fn relative_pose_matches_composition_by_hand() {
        // Camera 0 at the world origin looking along +Z; camera 1 the same, one unit to its right.
        // Camera-from-world translation of camera 1 is then -1 in x.
        let enc = [[0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]];
        let cams = cameras(&enc, &[(16, 16); 2]).unwrap();
        assert!((cams[1].c2w[3] - 1.0).abs() < 1e-12 && cams[1].c2w[7].abs() < 1e-12);
        assert!(cameras(&[[0.0; 9]], &[(16, 16)]).is_err(), "a zero quaternion is not a camera");
    }

    #[test]
    fn the_cloud_holds_the_trusted_pixels_in_order() {
        let cams = cameras(&[[0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]], &[(2, 2)]).unwrap();
        let depth = vec![vec![1.0f32, 2.0, 3.0, f32::INFINITY]];
        let doubt = vec![vec![0u16, 5, 0, 0]];
        let frames = vec![(0..12u8).collect::<Vec<u8>>()];
        let (xyz, rgb) = cloud(&cams, &depth, &doubt, 1, 3, &frames, &[(2, 2)]).unwrap();
        // Pixel 1 is doubted, pixel 3 is not a finite point: pixels 0 and 2 remain.
        assert_eq!(rgb, vec![[0, 1, 2], [6, 7, 8]]);
        assert_eq!((xyz[0][2], xyz[1][2]), (1.0, 3.0));
        // Pixel (0, 1) is left of and level with the centre (1, 1): x < 0, y = 0.
        assert!(xyz[1][0] < 0.0 && xyz[1][1] == 0.0);
    }
}
