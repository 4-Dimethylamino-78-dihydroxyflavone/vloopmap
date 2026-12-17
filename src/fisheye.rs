//! Photos taken through a circular fisheye: a disc of light in a black
//! frame, half a sphere squeezed into it. The model was trained on ordinary
//! lenses and reads such a photo as a view some 100 degrees wide, so what it
//! builds is bent. Here the disc is found and each photo is drawn again as
//! the ordinary wide view its middle holds, and the run goes on with those.
//!
//! The lens is taken to spread angle evenly from the middle to the edge of
//! the disc (equidistant), the edge being half of `across` degrees off the
//! axis: 180 for a circular fisheye. What is left to that guess, the
//! refinement of the cameras fits afterwards as lens distortion.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::img::{self, Rgb};

/// The redrawn view reaches this far off the axis at the middle of its
/// sides (64 degrees at its corners). Further out a flat picture stretches
/// what the lens saw more than four times.
const HALF_VIEW_DEG: f64 = 55.0;
/// A pixel no brighter than this in every photo looked at is outside the disc.
const DARK: u8 = 24;
/// Photos looked at to find the disc.
const LOOKS: usize = 24;

/// The disc of light: its middle and radius in pixels of the upright photo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Disc {
    pub cx: f64,
    pub cy: f64,
    pub r: f64,
}

/// The disc in a picture of which pixels are lit, if the picture is one:
/// dark corners, a round patch of light that fills its circle and nothing
/// lit outside it. The disc may be wider than the frame and cut off by its
/// sides (a 360 camera's single lens): the circle is fitted to the edge of
/// the light where the frame shows it.
pub fn disc_of(lit: &[bool], w: usize, h: usize) -> Option<Disc> {
    if w < 3 || h < 3 {
        return None;
    }
    // The edge of the light: lit pixels with a dark neighbour, the frame's own border left out.
    let mut edge: Vec<(f64, f64)> = Vec::new();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            if lit[i] && !(lit[i - 1] && lit[i + 1] && lit[i - w] && lit[i + w]) {
                edge.push((x as f64, y as f64));
            }
        }
    }
    let all = edge.len();
    if all < 24 {
        return None;
    }
    // The circle through them by least squares (x^2 + y^2 = 2 a x + 2 b y + c),
    // three times, each time without the points furthest from the last.
    let mut d = Disc { cx: 0.0, cy: 0.0, r: 0.0 };
    for _ in 0..3 {
        let (mx, my) = (edge.iter().map(|p| p.0).sum::<f64>() / edge.len() as f64, edge.iter().map(|p| p.1).sum::<f64>() / edge.len() as f64);
        let (mut sxx, mut sxy, mut syy, mut sxz, mut syz, mut sz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for (x, y) in &edge {
            let (x, y) = (x - mx, y - my);
            let z = x * x + y * y;
            (sxx, sxy, syy, sxz, syz, sz) = (sxx + x * x, sxy + x * y, syy + y * y, sxz + x * z, syz + y * z, sz + z);
        }
        let det = sxx * syy - sxy * sxy;
        if det.abs() < 1e-9 {
            return None;
        }
        let (a, b) = ((sxz * syy - syz * sxy) / det / 2.0, (syz * sxx - sxz * sxy) / det / 2.0);
        d = Disc { cx: mx + a, cy: my + b, r: (a * a + b * b + sz / edge.len() as f64).sqrt() };
        let off = |p: &(f64, f64)| (((p.0 - d.cx).powi(2) + (p.1 - d.cy).powi(2)).sqrt() - d.r).abs();
        let mut by: Vec<f64> = edge.iter().map(off).collect();
        by.sort_by(|a, b| a.total_cmp(b));
        let cut = (2.0 * by[by.len() / 2]).max(1.5);
        edge.retain(|p| off(p) < cut);
        if edge.len() < 24 {
            return None;
        }
    }
    // Round: most of the edge lies on the circle, and the circle is of the frame's size.
    let least = w.min(h) as f64;
    if edge.len() * 10 < all * 7 || d.r < 0.25 * least || d.r > 0.58 * least {
        return None;
    }
    let (mut inside, mut lit_in, mut outside, mut lit_out) = (0usize, 0usize, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let far = ((x as f64 - d.cx).powi(2) + (y as f64 - d.cy).powi(2)).sqrt() / d.r;
            if far < 0.95 {
                inside += 1;
                lit_in += lit[y * w + x] as usize;
            } else if far > 1.05 {
                outside += 1;
                lit_out += lit[y * w + x] as usize;
            }
        }
    }
    // The frame must have a real margin of black around the disc, or it is only a vignette.
    let round = outside * 12 >= w * h && lit_in * 10 >= inside * 9 && lit_out * 50 <= outside;
    round.then_some(d)
}

/// The disc the photos share, when they are all one size and show one.
pub fn find(paths: &[PathBuf], sizes: &[(u32, u32)]) -> Option<Disc> {
    if sizes.iter().any(|s| *s != sizes[0]) {
        return None;
    }
    let step = paths.len().div_ceil(LOOKS).max(1);
    // The brightest each pixel gets over the photos looked at: one dark scene does not hide the disc.
    let mut most: Option<(usize, usize, usize, Vec<u8>)> = None;
    for p in paths.iter().step_by(step) {
        let bytes = std::fs::read(p).ok()?;
        let (pic, shrunk) = img::load(p, &bytes, 8).ok()?;
        let grey: Vec<u8> = pic.px.chunks_exact(3).map(|c| ((c[0] as u32 * 3 + c[1] as u32 * 6 + c[2] as u32) / 10) as u8).collect();
        match &mut most {
            None => most = Some((pic.w, pic.h, shrunk, grey)),
            Some((w, h, _, m)) if (*w, *h) == (pic.w, pic.h) => m.iter_mut().zip(&grey).for_each(|(a, b)| *a = (*a).max(*b)),
            Some(_) => return None,
        }
    }
    let (w, h, shrunk, most) = most?;
    let lit: Vec<bool> = most.iter().map(|v| *v > DARK).collect();
    let d = disc_of(&lit, w, h)?;
    let s = shrunk as f64;
    Some(Disc { cx: (d.cx + 0.5) * s - 0.5, cy: (d.cy + 0.5) * s - 0.5, r: d.r * s })
}

/// The redrawn view for a disc seen through a lens `across` degrees wide:
/// its side in pixels and its focal length. The middle keeps the photo's
/// own detail.
pub fn view(d: Disc, across: f64) -> (usize, f64) {
    let f = d.r / (across / 2.0).to_radians();
    let half = (f * HALF_VIEW_DEG.to_radians().tan()).floor() as usize;
    (2 * half, f)
}

/// Where in the fisheye photo the redrawn view's pixel (x, y) looks.
pub fn source(d: Disc, side: usize, f: f64, x: f64, y: f64) -> (f64, f64) {
    let c = (side as f64 - 1.0) / 2.0;
    let (px, py) = ((x - c) / f, (y - c) / f);
    let flat = (px * px + py * py).sqrt();
    if flat < 1e-12 {
        return (d.cx, d.cy);
    }
    // A flat picture puts the angle t at tan(t) from the middle; this lens puts it at t.
    let bent = flat.atan() / flat;
    (d.cx + px * bent * f, d.cy + py * bent * f)
}

fn redraw(pic: &Rgb, d: Disc, side: usize, f: f64) -> Vec<u8> {
    let mut out = vec![0u8; side * side * 3];
    for y in 0..side {
        for x in 0..side {
            let (sx, sy) = source(d, side, f, x as f64, y as f64);
            if !(sx >= 0.0 && sy >= 0.0 && sx < (pic.w - 1) as f64 && sy < (pic.h - 1) as f64) {
                continue;
            }
            let (x0, y0) = (sx as usize, sy as usize);
            let (fx, fy) = (sx - x0 as f64, sy - y0 as f64);
            for c in 0..3 {
                let p = |xx: usize, yy: usize| pic.px[(yy * pic.w + xx) * 3 + c] as f64;
                let v = p(x0, y0) * (1.0 - fx) * (1.0 - fy) + p(x0 + 1, y0) * fx * (1.0 - fy) + p(x0, y0 + 1) * (1.0 - fx) * fy + p(x0 + 1, y0 + 1) * fx * fy;
                out[(y * side + x) * 3 + c] = (v + 0.5) as u8;
            }
        }
    }
    out
}

/// Draw every photo again as a flat view, as PNG files in `dir` under the
/// photos' own names. Returns the new files, in order.
pub fn flatten(paths: &[PathBuf], d: Disc, across: f64, dir: &Path) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let (side, f) = view(d, across);
    // Two photos of one name (from two folders) must not land on one file.
    let clash = !crate::near::stems_differ(paths);
    let out: Vec<PathBuf> = paths
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let stem = p.file_stem().unwrap_or_default().to_string_lossy();
            dir.join(if clash { format!("{i:05}_{stem}.png") } else { format!("{stem}.png") })
        })
        .collect();
    let next = Mutex::new(0usize);
    let failed: Mutex<Option<String>> = Mutex::new(None);
    let workers = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(4).min(paths.len()).min(8);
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
                    let px = redraw(&pic, d, side, f);
                    crate::fsx::write_atomic(&out[i], |w| {
                        let mut enc = png::Encoder::new(w, side as u32, side as u32);
                        enc.set_color(png::ColorType::Rgb);
                        enc.set_depth(png::BitDepth::Eight);
                        enc.set_compression(png::Compression::Fast);
                        let mut wr = enc.write_header().map_err(std::io::Error::other)?;
                        wr.write_image_data(&px).map_err(std::io::Error::other)?;
                        wr.finish().map_err(std::io::Error::other)
                    })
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

/// A second dataset beside the flat one: the fisheye photos as they were
/// taken, each with the fisheye lens the refinement fitted, at the poses of
/// the COLMAP model in `out`/colmap. Nothing was redrawn, so nothing is lost;
/// a trainer that knows OPENCV_FISHEYE cuts its own views from it.
pub fn dataset(out: &Path, photos: &[PathBuf], sizes: &[(u32, u32)], lens: &[[f64; 6]]) -> Result<PathBuf, String> {
    let from = out.join("colmap").join("sparse").join("0");
    let root = out.join("colmap_fisheye");
    let (sparse, images) = (root.join("sparse").join("0"), root.join("images"));
    let io = |e: std::io::Error| format!("{}: {}", root.display(), crate::fsx::explain(&e));
    std::fs::create_dir_all(&sparse).map_err(io)?;
    std::fs::create_dir_all(&images).map_err(io)?;
    let name = |i: usize| format!("frame_{i:05}.{}", photos[i].extension().and_then(|e| e.to_str()).unwrap_or("jpg").to_ascii_lowercase());
    let posed = std::fs::read_to_string(from.join("images.txt")).map_err(io)?;
    let mut lines = String::new();
    for l in posed.lines() {
        let p: Vec<&str> = l.split_whitespace().collect();
        // A photo's line ends in the name of its flat view, frame_NNNNN.
        let at = p.last().and_then(|n| n.strip_prefix("frame_")).and_then(|n| n.get(..5)).and_then(|n| n.parse::<usize>().ok());
        match at {
            Some(i) if p.len() == 10 && !l.starts_with('#') && i < photos.len() => lines.push_str(&format!("{} {}\n", p[..9].join(" "), name(i))),
            _ => lines.push_str(&format!("{l}\n")),
        }
    }
    crate::fsx::write_text(&sparse.join("images.txt"), &lines)?;
    let mut cams = String::from("# CAMERA_ID MODEL WIDTH HEIGHT fx fy cx cy k1 k2 k3 k4\n");
    for (i, l) in lens.iter().enumerate() {
        cams.push_str(&format!("{} OPENCV_FISHEYE {} {} {:.6} {:.6} {:.6} {:.6} {:.8} {:.8} 0 0\n", i + 1, sizes[i].0, sizes[i].1, l[0], l[1], l[2] + 0.5, l[3] + 0.5, l[4], l[5]));
    }
    crate::fsx::write_text(&sparse.join("cameras.txt"), &cams)?;
    std::fs::copy(from.join("points3D.txt"), sparse.join("points3D.txt")).map_err(io)?;
    for (i, p) in photos.iter().enumerate() {
        std::fs::copy(p, images.join(name(i))).map_err(|e| format!("{}: {}", p.display(), crate::fsx::explain(&e)))?;
    }
    Ok(root)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(w: usize, h: usize, lit: impl Fn(f64, f64) -> bool) -> Vec<bool> {
        (0..w * h).map(|i| lit((i % w) as f64, (i / w) as f64)).collect()
    }

    #[test]
    fn a_disc_in_a_black_frame_is_found_and_an_ordinary_photo_is_not() {
        let d = disc_of(&frame(200, 200, |x, y| ((x - 104.0).powi(2) + (y - 97.0).powi(2)).sqrt() < 86.0), 200, 200).unwrap();
        assert!((d.cx - 104.0).abs() < 1.5 && (d.cy - 97.0).abs() < 1.5 && (d.r - 86.0).abs() < 1.5, "{d:?}");
        assert_eq!(disc_of(&vec![true; 200 * 150], 200, 150), None, "a photo lit all over");
        assert_eq!(disc_of(&frame(200, 150, |_, y| y > 20.0), 200, 150), None, "a dark sky is not a border");
        assert_eq!(disc_of(&frame(200, 200, |x, y| (x - 100.0).abs() < 80.0 && (y - 100.0).abs() < 80.0), 200, 200), None, "a square of light");
        assert_eq!(disc_of(&frame(200, 200, |x, y| ((x - 100.0).powi(2) + (y - 100.0).powi(2)).sqrt() < 135.0), 200, 200), None, "darkened corners only");
        assert_eq!(disc_of(&vec![false; 100], 10, 10), None);
        // A disc wider than its frame, cut off by all four sides.
        let d = disc_of(&frame(208, 208, |x, y| ((x - 103.0).powi(2) + (y - 98.0).powi(2)).sqrt() < 111.0), 208, 208).unwrap();
        assert!((d.cx - 103.0).abs() < 1.5 && (d.cy - 98.0).abs() < 1.5 && (d.r - 111.0).abs() < 1.5, "{d:?}");
    }

    #[test]
    fn the_flat_view_looks_where_the_lens_put_each_angle() {
        let d = Disc { cx: 1500.0, cy: 1490.0, r: 1300.0 };
        let (side, f) = view(d, 180.0);
        assert!((f - 1300.0 / std::f64::consts::FRAC_PI_2).abs() < 1e-9);
        let c = (side as f64 - 1.0) / 2.0;
        assert_eq!(source(d, side, f, c, c), (1500.0, 1490.0));
        // 45 degrees off the axis is f away in a flat picture and f pi/4 in the lens's.
        let (x, y) = source(d, side, f, c + f, c);
        assert!((x - (1500.0 + f * std::f64::consts::FRAC_PI_4)).abs() < 1e-6 && (y - 1490.0).abs() < 1e-9);
        // The whole view comes from inside the disc.
        let (x, y) = source(d, side, f, 0.0, 0.0);
        assert!(((x - d.cx).powi(2) + (y - d.cy).powi(2)).sqrt() < 0.75 * d.r);
    }
}
