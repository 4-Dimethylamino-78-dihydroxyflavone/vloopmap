//! Panoramas: a whole sphere in one picture twice as wide as it is high
//! (equirectangular; what a 360 camera's own software writes). The model
//! was trained on ordinary lenses and no one ordinary view holds a sphere,
//! so each panorama is drawn as the six faces of a cube about the camera:
//! front, right, back, left, up, down, each 90 degrees wide. Nothing is
//! lost and nothing is drawn twice.
//!
//! The six faces of a panorama are one camera: they share its place and
//! stand at quarter turns to each other. The model is not told and puts
//! them where it likes; the refinement of the cameras (`refine::Rig`) holds
//! them together, one pose a panorama, and their lens is known, not fitted.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::img::{self, Rgb};
use crate::m3::{self, M3};

/// What the faces are called, in the order they are drawn.
pub const NAMES: [&str; 6] = ["front", "right", "back", "left", "up", "down"];

/// Each face's turn: a ray in the panorama's frame (x right, y down, z into
/// the middle of the picture) to the same ray in the face's.
pub const TURNS: [M3; 6] = [
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
];

/// Whether the photos are panoramas: every one twice as wide as it is high.
pub fn all(sizes: &[(u32, u32)]) -> bool {
    !sizes.is_empty() && sizes.iter().all(|(w, h)| *w == 2 * *h && *w >= 1024)
}

/// A face's side for a panorama `w` wide: a quarter of the way round. Its
/// focal length is half of that.
pub fn side(w: u32) -> usize {
    (w / 4) as usize
}

/// Where in a panorama `w` by `h` the pixel (x, y) of face `k` looks.
pub fn source(k: usize, side: usize, w: usize, h: usize, x: f64, y: f64) -> (f64, f64) {
    use std::f64::consts::PI;
    let (c, f) = ((side as f64 - 1.0) / 2.0, side as f64 / 2.0);
    let d = m3::mulv(&m3::transpose(&TURNS[k]), [(x - c) / f, (y - c) / f, 1.0]);
    let (round, up) = (d[0].atan2(d[2]), (-d[1]).atan2((d[0] * d[0] + d[2] * d[2]).sqrt()));
    ((round + PI) / (2.0 * PI) * w as f64 - 0.5, (PI / 2.0 - up) / PI * h as f64 - 0.5)
}

fn face(pic: &Rgb, k: usize, side: usize) -> Vec<u8> {
    let mut out = vec![0u8; side * side * 3];
    for y in 0..side {
        for x in 0..side {
            let (sx, sy) = source(k, side, pic.w, pic.h, x as f64, y as f64);
            // The picture closes on itself left to right and stops at the poles.
            let sx = sx.rem_euclid(pic.w as f64);
            let sy = sy.clamp(0.0, (pic.h - 1) as f64);
            let (x0, y0) = (sx as usize % pic.w, sy as usize);
            let (x1, y1) = ((x0 + 1) % pic.w, (y0 + 1).min(pic.h - 1));
            let (fx, fy) = (sx - sx.floor(), sy - y0 as f64);
            for c in 0..3 {
                let p = |xx: usize, yy: usize| pic.px[(yy * pic.w + xx) * 3 + c] as f64;
                let v = p(x0, y0) * (1.0 - fx) * (1.0 - fy) + p(x1, y0) * fx * (1.0 - fy) + p(x0, y1) * (1.0 - fx) * fy + p(x1, y1) * fx * fy;
                out[(y * side + x) * 3 + c] = (v + 0.5) as u8;
            }
        }
    }
    out
}

/// Draw the six faces of every panorama as PNG files in `dir`, named for
/// the panorama and the face. Returns them in order: six a panorama.
pub fn faces(paths: &[PathBuf], sizes: &[(u32, u32)], dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let clash = !crate::near::stems_differ(paths);
    let mut out: Vec<PathBuf> = Vec::with_capacity(paths.len() * 6);
    for (i, p) in paths.iter().enumerate() {
        let stem = p.file_stem().unwrap_or_default().to_string_lossy();
        for n in NAMES {
            out.push(dir.join(if clash { format!("{i:05}_{stem}_{n}.png") } else { format!("{stem}_{n}.png") }));
        }
    }
    let next = Mutex::new(0usize);
    let failed: Mutex<Option<String>> = Mutex::new(None);
    // A decoded panorama is hundreds of megabytes: few at a time.
    let workers = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(4).min(paths.len()).min(4);
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = {
                    let mut at = next.lock().unwrap();
                    let i = *at;
                    *at += 1;
                    i
                };
                if i >= paths.len() || failed.lock().unwrap().is_some() {
                    break;
                }
                let one = || -> Result<(), String> {
                    let bytes = std::fs::read(&paths[i]).map_err(|e| format!("{}: {e}", paths[i].display()))?;
                    let (pic, _) = img::load(&paths[i], &bytes, 1)?;
                    let side = side(sizes[i].0);
                    for k in 0..6 {
                        let px = face(&pic, k, side);
                        crate::fsx::write_atomic(&out[i * 6 + k], |w| {
                            let mut enc = png::Encoder::new(w, side as u32, side as u32);
                            enc.set_color(png::ColorType::Rgb);
                            enc.set_depth(png::BitDepth::Eight);
                            enc.set_compression(png::Compression::Fast);
                            let mut wr = enc.write_header().map_err(std::io::Error::other)?;
                            wr.write_image_data(&px).map_err(std::io::Error::other)?;
                            wr.finish().map_err(std::io::Error::other)
                        })?;
                    }
                    Ok(())
                };
                if let Err(e) = one() {
                    *failed.lock().unwrap() = Some(e);
                }
            });
        }
    });
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panorama_is_twice_as_wide_as_high_and_nothing_else_is() {
        assert!(all(&[(11904, 5952), (11904, 5952)]));
        assert!(!all(&[(11904, 5952), (4000, 3000)]));
        assert!(!all(&[(200, 100)]));
        assert!(!all(&[]));
    }

    #[test]
    fn the_faces_are_turns_and_look_where_they_are_named_for() {
        for t in &TURNS {
            let i = m3::mul(t, &m3::transpose(t));
            assert!((0..3).all(|r| (0..3).all(|c| (i[r][c] - if r == c { 1.0 } else { 0.0 }).abs() < 1e-12)));
            assert!((m3::dot(m3::cross(t[0], t[1]), t[2]) - 1.0).abs() < 1e-12, "a mirror, not a turn");
        }
        let (w, h, side) = (4000, 2000, 1000);
        let mid = (side as f64 - 1.0) / 2.0;
        // The middle of each face, in pixel edges: the picture's middle, a
        // quarter round to the right, half round (either edge), a quarter to
        // the left, the top row, the bottom row.
        let want = [Some(2000.0), Some(3000.0), None, Some(1000.0), None, None];
        let rows = [1000.0, 1000.0, 1000.0, 1000.0, 0.0, 2000.0];
        for k in 0..6 {
            let (x, y) = source(k, side, w, h, mid, mid);
            assert!((y + 0.5 - rows[k]).abs() < 1e-6, "face {k}: {x} {y}");
            if let Some(col) = want[k] {
                assert!((x + 0.5 - col).abs() < 1e-6, "face {k}: {x} {y}");
            }
        }
        let back = source(2, side, w, h, mid, mid).0 + 0.5;
        assert!(back.abs() < 1e-6 || (back - 4000.0).abs() < 1e-6, "{back}");
        // Right of the front face's middle is right in the panorama, below is below.
        let (x, y) = source(0, side, w, h, mid + 100.0, mid + 100.0);
        assert!(x > 2000.0 && y > 1000.0);
    }
}
