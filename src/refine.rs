//! Refine the cameras: the model's poses are right to a few working pixels,
//! which is tens of pixels of the photo; a trainer wants one.
//!
//! No feature detector and no descriptor. The model's own depth says where a
//! corner of one photo lands in another and how its surroundings are turned
//! and scaled there, so the patch is drawn as the other photo would show it
//! and looked for by correlation near where it should be. Those matches are
//! the tracks of a bundle adjustment (Levenberg-Marquardt, the points taken
//! out by a Schur complement, Huber loss) over the poses, the points and one
//! focal scale for each lens setting.
//!
//! Measured on 15 phone photos of a room against bundle-adjusted cameras of
//! the same photos: 14.5 px median and one camera 174 px out before, 7 and
//! 16 after (tools/ba_proto.py, tools/pose_score.py).

use crate::img::{self, Crop};
use crate::m3::{self, M3, V3};
use crate::out::Camera;
use std::path::PathBuf;
use std::sync::Mutex;

/// Long side, in pixels, the photos are matched at (the JPEG's own shrink
/// that stays at or above it).
const MATCH_SIDE: usize = 1200;
/// Corner cells along the long side: one corner a cell.
const CELLS: usize = 28;
/// Other photos a photo's corners are looked for in.
const PARTNERS: usize = 10;
/// Half patch and search radius: coarse (a quarter of the matching size) and fine.
const COARSE: (usize, usize) = (5, 10);
const FINE: (usize, usize) = (10, 3);
/// Correlation a match must reach, coarse and fine, and how far the coarse
/// winner must stand above every other place.
const AGREE: (f32, f32) = (0.6, 0.8);
const ALONE: f32 = 0.05;
/// Huber threshold, matching pixels.
const HUBER: f64 = 1.5;
/// A photo with fewer matches than this keeps the pose it has.
const ENOUGH: usize = 30;
/// How far a point may sit from the depth the model gave it, in the photo it
/// was found in, before that counts like a pixel: one part in fifty. Most
/// corners are matched in one other photo only, and two sightings say
/// nothing of how far away a point is compared with the next pair's, so
/// without this a long row of photos is free to stretch and bend.
const DEPTH_SD: f64 = 0.02;
/// One standard deviation of a lens setting's distortion terms, as a prior:
/// wide enough for any ordinary lens, there so that a set that cannot tell
/// does not wander.
const BEND_SD: f64 = 0.2;
/// One standard deviation of how far a lens looks off the middle of its
/// sensor, as a fraction of the focal length: phones are a percent or so out.
const OFF_SD: f64 = 0.02;
/// An EXIF focal length is believed when the photo's own estimate is within
/// this of what the tag makes it. The estimates scatter by a few percent.
const TAG_TRUST: f64 = 0.25;
/// Two EXIF focal lengths within this of each other are one zoom setting.
const SAME_ZOOM: f64 = 0.02;
/// One standard deviation of a lens setting's focal scale, as a prior.
const FOCAL_SD: f64 = 0.03;

/// Photos with no focal length in their EXIF whose estimate is within this of
/// the median for their size are taken to be one lens setting. The model's
/// own scatter on a fixed lens is about 3 percent; a zoom ring moves it by
/// far more.
const ONE_LENS: f64 = 0.05;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Square pixels, and one focal length a lens setting. Nothing is taken to
/// be the same lens until the photos' tags and the model both say so.
///
/// `full` is each photo's two focal lengths as the model estimated them (in
/// pixels of the whole photo; they disagree by a few percent and wander,
/// which a lens does not), `sizes` the photos' upright sizes, `mm` each
/// photo's EXIF focal length and `body` the camera and lens its EXIF names.
///
/// - Photos are one camera when they have one size (upright or on its side)
///   and one name; photos with no name are a camera of their own.
/// - A camera has one number of pixels to the millimetre, whatever the zoom:
///   the median over its photos of estimate / mm. A photo whose estimate is
///   more than TAG_TRUST from what its tag makes it is not believed.
/// - The believed photos of one focal length (SAME_ZOOM) are one lens
///   setting and get pixels-per-millimetre times that length.
/// - A photo with no tag to believe joins the setting its estimate is
///   within ONE_LENS of. The rest share their median when they are within
///   ONE_LENS of it, and otherwise each is a setting of its own.
///
/// Returns each photo's focal length, the lens setting it belongs to (the
/// photos of one setting share a lens when the cameras are refined), how
/// many photos were set from EXIF and from a median, and a line a camera
/// saying what was found.
pub fn settle(full: &[(f64, f64)], sizes: &[(u32, u32)], mm: &[Option<f32>], body: &[Option<String>]) -> (Vec<f64>, Vec<usize>, usize, usize, Vec<String>) {
    let mut f: Vec<f64> = full.iter().map(|(fx, fy)| (fx * fy).sqrt()).collect();
    let mut group = vec![usize::MAX; f.len()];
    let key = |i: usize| (sizes[i].0.max(sizes[i].1), sizes[i].0.min(sizes[i].1), body[i].clone());
    let mut classes: Vec<(u32, u32, Option<String>)> = (0..f.len()).map(key).collect();
    classes.sort();
    classes.dedup();
    let (mut groups, mut by_exif, mut by_median, mut said) = (0, 0, 0, Vec::new());
    for class in classes {
        let of: Vec<usize> = (0..f.len()).filter(|i| key(*i) == class).collect();
        let (with, mut without): (Vec<usize>, Vec<usize>) = of.iter().partition(|i| mm[**i].is_some());
        let untagged = without.len();
        let rate = |i: &usize| f[*i] / mm[*i].unwrap() as f64;
        let all = if with.is_empty() { 1.0 } else { median(with.iter().map(rate).collect()) };
        let (mut with, odd): (Vec<usize>, Vec<usize>) = with.into_iter().partition(|i| (rate(i) / all - 1.0).abs() <= TAG_TRUST);
        let doubted = odd.len();
        without.extend(odd);
        // The settings: believed tags in order, a new one where the length steps.
        let mut settings: Vec<(f32, f64, usize, usize)> = Vec::new(); // mm, pixels, group, photos
        if !with.is_empty() {
            let per_mm = median(with.iter().map(|i| f[*i] / mm[*i].unwrap() as f64).collect());
            with.sort_by(|a, b| mm[*a].unwrap().total_cmp(&mm[*b].unwrap()));
            for i in &with {
                let m = mm[*i].unwrap();
                if settings.last().is_none_or(|s| (m / s.0 - 1.0).abs() as f64 > SAME_ZOOM) {
                    settings.push((m, per_mm * m as f64, groups, 0));
                    groups += 1;
                }
                let s = settings.last_mut().unwrap();
                (f[*i], group[*i]) = (s.1, s.2);
                s.3 += 1;
            }
            by_exif += with.len();
        }
        let mut joined = 0;
        without.retain(|i| {
            let near = settings.iter().min_by(|a, b| (a.1 / f[*i]).ln().abs().total_cmp(&(b.1 / f[*i]).ln().abs()));
            let same = near.is_some_and(|s| (f[*i] / s.1 - 1.0).abs() <= ONE_LENS);
            if same {
                (f[*i], group[*i]) = (near.unwrap().1, near.unwrap().2);
                joined += 1;
            }
            !same
        });
        by_median += joined;
        let (mut shared, mut alone) = (0, 0);
        if !without.is_empty() {
            let m = median(without.iter().map(|i| f[*i]).collect());
            let together = groups;
            groups += 1;
            for i in without {
                if (f[i] / m - 1.0).abs() <= ONE_LENS {
                    (f[i], group[i]) = (m, together);
                    shared += 1;
                } else {
                    group[i] = groups;
                    groups += 1;
                    alone += 1;
                }
            }
            by_median += shared;
        }
        let mut line = format!("{} {}x{}, {} photos:", class.2.as_deref().unwrap_or("a camera its photos do not name"), class.0, class.1, of.len());
        for s in &settings {
            line.push_str(&format!(" {} at {} mm ({:.0} px);", s.3, s.0, s.1));
        }
        if settings.is_empty() {
            line.push_str(" no focal length in the tags;");
        }
        if doubted > 0 {
            line.push_str(&format!(" {doubted} whose tag the model contradicts;"));
        }
        if untagged > 0 && !settings.is_empty() {
            line.push_str(&format!(" {untagged} with no tag;"));
        }
        if joined + shared + alone > 0 {
            line.push_str(&format!(" of those, {joined} look like a setting above, {shared} share their median, {alone} stand alone;"));
        }
        said.push(line.trim_end_matches(';').to_string());
    }
    (f, group, by_exif, by_median, said)
}

/// 8-bit grey, rows top to bottom.
struct Gray {
    w: usize,
    h: usize,
    px: Vec<u8>,
}

impl Gray {
    /// Bilinear; None off the picture.
    fn at(&self, x: f64, y: f64) -> Option<f32> {
        if !(x >= 0.0 && y >= 0.0 && x < (self.w - 1) as f64 && y < (self.h - 1) as f64) {
            return None;
        }
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let p = |xx: usize, yy: usize| self.px[yy * self.w + xx] as f32;
        let top = p(x0, y0) + (p(x0 + 1, y0) - p(x0, y0)) * fx;
        let bot = p(x0, y0 + 1) + (p(x0 + 1, y0 + 1) - p(x0, y0 + 1)) * fx;
        Some(top + (bot - top) * fy)
    }

    /// Every n by n block averaged to one pixel.
    fn shrunk(&self, n: usize) -> Gray {
        let (w, h) = (self.w / n, self.h / n);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let mut s = 0u32;
                for yy in 0..n {
                    for xx in 0..n {
                        s += self.px[(y * n + yy) * self.w + x * n + xx] as u32;
                    }
                }
                px.push((s / (n * n) as u32) as u8);
            }
        }
        Gray { w, h, px }
    }
}

/// The part of a photo the model was shown, grey, at the matching size.
fn gray(path: &PathBuf, crop: Crop) -> Result<Gray, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let long = crop.w.max(crop.h) as usize;
    let shrink = [8, 4, 2].into_iter().find(|k| long / k >= MATCH_SIDE).unwrap_or(1);
    let (im, k) = img::load(path, &bytes, shrink)?;
    let (x0, y0) = (crop.x0 as usize / k, crop.y0 as usize / k);
    let (w, h) = (((crop.w as usize).div_ceil(k)).min(im.w - x0), ((crop.h as usize).div_ceil(k)).min(im.h - y0));
    let mut px = Vec::with_capacity(w * h);
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            let p = &im.px[(y * im.w + x) * 3..][..3];
            px.push(((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29) >> 8) as u8);
        }
    }
    let g = Gray { w, h, px };
    // A file that could not be decoded smaller (a PNG) may be far too large.
    let n = w.max(h) / (2 * MATCH_SIDE);
    Ok(if n >= 2 { g.shrunk(n) } else { g })
}

/// A camera in the pixels of its matching picture: world to camera, and a pinhole.
#[derive(Clone, Copy)]
struct Cm {
    r: M3,
    t: V3,
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
}

impl Cm {
    fn cam(&self, x: V3) -> V3 {
        let p = m3::mulv(&self.r, x);
        [p[0] + self.t[0], p[1] + self.t[1], p[2] + self.t[2]]
    }
    fn project(&self, x: V3) -> Option<(f64, f64)> {
        let c = self.cam(x);
        (c[2] > 1e-6).then(|| (self.fx * c[0] / c[2] + self.cx, self.fy * c[1] / c[2] + self.cy))
    }
    /// The world point seen at pixel (u, v) at depth z.
    fn lift(&self, u: f64, v: f64, z: f64) -> V3 {
        let c = [(u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z];
        m3::mulv(&m3::transpose(&self.r), m3::sub(c, self.t))
    }
}

/// What a run hands over: the photos and what the model made of them.
pub struct Job<'a> {
    pub paths: &'a [PathBuf],
    /// The part of each photo (upright, full size) the model was shown.
    pub crops: &'a [Crop],
    /// Each frame's working height and width.
    pub dims: &'a [(usize, usize)],
    pub depths: &'a [Vec<f32>],
    pub doubts: &'a [Vec<u16>],
    /// Only pixels whose doubt is under this are matched. With people left out,
    /// `doubts` is not the cloud's: the margin around them is matched and makes
    /// no points (run.rs).
    pub limit: u32,
    /// The lens setting of each photo (`settle`).
    pub groups: &'a [usize],
    /// The photos are flat views drawn from a circular fisheye: its lens is
    /// what is fitted, on the fisheye's own pixels.
    pub fish: Option<Fish>,
    /// The fisheye photos as they were taken and their size, when `fish`
    /// is set: what the flat views leave out is looked for in these.
    pub taken: &'a [PathBuf],
    pub taken_sizes: &'a [(u32, u32)],
    /// The photos are views of fewer cameras: so many in a row to each.
    pub rig: Option<&'a Rig>,
}

/// Views that are one camera: every `turns.len()` photos in a row share a
/// place and stand to each other as `turns` says (a ray in the camera's
/// frame to the same ray in the view's). The adjustment moves the camera,
/// not its views. Each view is an ordinary square picture `side` across at
/// a focal length of `f` pixels, drawn so and not fitted.
pub struct Rig {
    pub turns: Vec<M3>,
    pub f: f64,
    pub side: usize,
}

/// How the flat views were drawn from the fisheye photos: the lens's middle
/// in the photo, the pixels it was taken to spread a radian over (which is
/// also the flat view's focal length), and the flat view's side.
#[derive(Clone, Copy)]
pub struct Fish {
    pub cx: f64,
    pub cy: f64,
    pub f: f64,
    pub side: usize,
    /// The radius of the disc of light.
    pub r: f64,
}

/// A ray's slopes (x, y) as a lens that spreads angle evenly lays them out:
/// (x, y) atan(r) / r, and how that moves with x and y. An ordinary lens
/// leaves them as they are.
fn spread(fish: bool, x: f64, y: f64) -> (f64, f64, [f64; 4]) {
    if !fish {
        return (x, y, [1.0, 0.0, 0.0, 1.0]);
    }
    let r2 = x * x + y * y;
    let (s, g) = if r2 < 1e-6 {
        (1.0 - r2 / 3.0, -2.0 / 3.0 + 0.8 * r2)
    } else {
        let r = r2.sqrt();
        let s = r.atan() / r;
        (s, (1.0 / (1.0 + r2) - s) / r2)
    };
    (x * s, y * s, [s + g * x * x, g * x * y, g * x * y, s + g * y * y])
}

/// The flat view of a fisheye whose lens came out as scale `e` and bend
/// `k`, as the nearest ordinary lens: its focal length as a multiple of the
/// drawn one, and k1, k2. Fitted over the view out to its corners.
fn as_flat(e: f64, k: [f64; 2]) -> (f64, [f64; 2]) {
    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for i in 1..=64 {
        // q: how far from the middle of the flat view, in focal lengths.
        let q = 1.8 * i as f64 / 64.0;
        let want = q.atan();
        let mut th = want / e;
        for _ in 0..12 {
            let (t2, t4) = (th * th, th * th * th * th);
            let f = e * th * (1.0 + k[0] * t2 + k[1] * t4) - want;
            let d = e * (1.0 + 3.0 * k[0] * t2 + 5.0 * k[1] * t4);
            th -= f / d.max(1e-6);
        }
        if !(th > 0.0 && th < 1.45) {
            continue;
        }
        let t = th.tan();
        let row = [t, t * t * t, t * t * t * t * t];
        for r in 0..3 {
            b[r] += q * row[r] * q;
            for c in 0..3 {
                a[r][c] += q * row[r] * row[c];
            }
        }
    }
    match inv3(&a) {
        Some(inv) => {
            let v = m3::mulv(&inv, b);
            (v[0], [v[1] / v[0], v[2] / v[0]])
        }
        None => (e, [0.0, 0.0]),
    }
}

/// One frame's depth, read at a matching pixel.
struct Depth<'a> {
    d: &'a [f32],
    q: &'a [u16],
    limit: u32,
    w: usize,
    h: usize,
    sx: f64,
    sy: f64,
}

impl Depth<'_> {
    /// Depth at matching pixel (u, v): bilinear, and only on a surface (the
    /// four neighbours are all trusted and within a tenth of each other).
    fn at(&self, u: f64, v: f64) -> Option<f64> {
        let (x, y) = ((u + 0.5) / self.sx - 0.5, (v + 0.5) / self.sy - 0.5);
        if !(x >= 0.0 && y >= 0.0 && x < (self.w - 1) as f64 && y < (self.h - 1) as f64) {
            return None;
        }
        let (x0, y0) = (x as usize, y as usize);
        let mut z = [0.0f64; 4];
        for (n, (xx, yy)) in [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)].into_iter().enumerate() {
            let i = yy * self.w + xx;
            if self.q[i] as u32 >= self.limit {
                return None;
            }
            z[n] = self.d[i] as f64;
        }
        let (lo, hi) = (z.iter().cloned().fold(f64::MAX, f64::min), z.iter().cloned().fold(0.0, f64::max));
        if !(lo > 0.0 && hi <= lo * 1.1) {
            return None;
        }
        let (fx, fy) = (x - x0 as f64, y - y0 as f64);
        Some((z[0] + (z[1] - z[0]) * fx) * (1.0 - fy) + (z[2] + (z[3] - z[2]) * fx) * fy)
    }
}

/// The best corner of each cell: where the smaller eigenvalue of the
/// gradients' second moments over an 11 by 11 window is largest.
fn corners(g: &Gray, margin: usize) -> Vec<(f64, f64)> {
    let cell = (g.w.max(g.h) / CELLS).max(16);
    let grad = |x: usize, y: usize| {
        let p = |xx: usize, yy: usize| g.px[yy * g.w + xx] as f32;
        (p(x + 1, y) - p(x - 1, y), p(x, y + 1) - p(x, y - 1))
    };
    let mut out = Vec::new();
    let (mut cy, lim) = (margin, margin.max(7));
    while cy + lim < g.h {
        let mut cx = margin;
        while cx + lim < g.w {
            let mut best = (30.0f32 * 121.0, None);
            for y in (cy.max(lim)..(cy + cell).min(g.h - lim)).step_by(4) {
                for x in (cx.max(lim)..(cx + cell).min(g.w - lim)).step_by(4) {
                    let (mut a, mut b, mut c) = (0.0f32, 0.0f32, 0.0f32);
                    for yy in y - 5..=y + 5 {
                        for xx in x - 5..=x + 5 {
                            let (ix, iy) = grad(xx, yy);
                            a += ix * ix;
                            b += ix * iy;
                            c += iy * iy;
                        }
                    }
                    let low = 0.5 * (a + c - ((a - c) * (a - c) + 4.0 * b * b).sqrt());
                    if low > best.0 {
                        best = (low, Some((x as f64, y as f64)));
                    }
                }
            }
            out.extend(best.1);
            cx += cell;
        }
        cy += cell;
    }
    out
}

/// Look for the patch of `from` around `c` in `to`, drawn there through the
/// map `a` (offsets in `from` to offsets in `to`) about `g`. Returns where it
/// is, as an offset in `from`'s pixels, when the correlation reaches `agree`
/// and stands `alone` above every place more than two pixels away.
#[allow(clippy::too_many_arguments)]
fn find(from: &Gray, c: (f64, f64), to: &Gray, g: (f64, f64), a: &[f64; 4], (half, reach): (usize, usize), agree: f32, alone: f32) -> Option<(f64, f64)> {
    let (n, m) = (2 * half + 1, 2 * (half + reach) + 1);
    let mut tpl = Vec::with_capacity(n * n);
    for dy in 0..n {
        for dx in 0..n {
            tpl.push(from.at(c.0 + dx as f64 - half as f64, c.1 + dy as f64 - half as f64)?);
        }
    }
    let mean = tpl.iter().sum::<f32>() / tpl.len() as f32;
    tpl.iter_mut().for_each(|v| *v -= mean);
    let energy = tpl.iter().map(|v| v * v).sum::<f32>();
    if energy < 16.0 * tpl.len() as f32 {
        return None; // nothing to hold on to
    }
    let mut win = Vec::with_capacity(m * m);
    let o = (half + reach) as f64;
    for dy in 0..m {
        for dx in 0..m {
            let (ex, ey) = (dx as f64 - o, dy as f64 - o);
            win.push(to.at(g.0 + a[0] * ex + a[1] * ey, g.1 + a[2] * ex + a[3] * ey)?);
        }
    }
    let side = 2 * reach + 1;
    let mut score = vec![0.0f32; side * side];
    for sy in 0..side {
        for sx in 0..side {
            let (mut s, mut ss, mut st) = (0.0f32, 0.0f32, 0.0f32);
            for dy in 0..n {
                let row = &win[(sy + dy) * m + sx..][..n];
                let t = &tpl[dy * n..][..n];
                for (w, t) in row.iter().zip(t) {
                    s += w;
                    ss += w * w;
                    st += w * t;
                }
            }
            let var = ss - s * s / (n * n) as f32;
            score[sy * side + sx] = if var > 1e-3 { st / (var * energy).sqrt() } else { 0.0 };
        }
    }
    let (at, best) = score.iter().copied().enumerate().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let (bx, by) = (at % side, at / side);
    if best < agree || bx == 0 || by == 0 || bx == side - 1 || by == side - 1 {
        return None;
    }
    if alone > 0.0 {
        for sy in 0..side {
            for sx in 0..side {
                if (sx.abs_diff(bx) > 2 || sy.abs_diff(by) > 2) && score[sy * side + sx] > best - alone {
                    return None;
                }
            }
        }
    }
    // The top of the parabola through the best and its neighbours.
    let top = |l: f32, c: f32, r: f32| {
        let d = l - 2.0 * c + r;
        if d < -1e-6 {
            (0.5 * (l - r) / d).clamp(-0.5, 0.5) as f64
        } else {
            0.0
        }
    };
    let s = |x: usize, y: usize| score[y * side + x];
    Some((bx as f64 - reach as f64 + top(s(bx - 1, by), best, s(bx + 1, by)), by as f64 - reach as f64 + top(s(bx, by - 1), best, s(bx, by + 1))))
}

/// One sighting of a point: which camera, which point, where (matching pixels).
#[derive(Clone, Copy)]
struct Obs {
    cam: usize,
    pt: usize,
    u: f64,
    v: f64,
}

fn exp(w: V3) -> M3 {
    let th = m3::norm(w);
    if th < 1e-12 {
        return m3::IDENT;
    }
    let k = m3::scale(w, 1.0 / th);
    let kx: M3 = [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]];
    let kk = m3::mul(&kx, &kx);
    let (s, c) = (th.sin(), 1.0 - th.cos());
    let mut r = m3::IDENT;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += s * kx[i][j] + c * kk[i][j];
        }
    }
    r
}

/// Solve a x = b for symmetric positive definite `a` (n by n, row-major),
/// in place; false when it is not positive definite.
fn cholesky_solve(a: &mut [f64], b: &mut [f64], n: usize) -> bool {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if !(d > 1e-300) {
            return false;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    true
}

fn inv3(m: &M3) -> Option<M3> {
    let c = |a: usize, b: usize, c: usize, d: usize| m[a][b] * m[c][d] - m[a][d] * m[c][b];
    let det = m[0][0] * c(1, 1, 2, 2) - m[0][1] * c(1, 0, 2, 2) + m[0][2] * c(1, 0, 2, 1);
    if !(det.abs() > 1e-300) {
        return None;
    }
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (p, q) = ((i + 1) % 3, (i + 2) % 3);
            r[i][j] = (m[a][p] * m[b][q] - m[a][q] * m[b][p]) / det;
        }
    }
    Some(r)
}

/// The cameras, the lens settings' focal scales and the points being adjusted.
#[derive(Clone)]
struct State {
    cams: Vec<Cm>,
    /// log of each lens setting's focal scale.
    g: Vec<f64>,
    /// Each lens setting's radial distortion k1, k2.
    k: Vec<[f64; 2]>,
    /// How far each lens setting looks off the middle of the sensor, in focal
    /// lengths, along the sensor's own x and y.
    off: Vec<[f64; 2]>,
    pts: Vec<V3>,
}

struct Problem<'a> {
    obs: &'a [Obs],
    /// Each camera's place among the free ones; None is held where it is.
    slot: &'a [Option<usize>],
    group: &'a [usize],
    free: usize,
    /// For each point, the camera it was found in and the model's depth there.
    anchor: &'a [(usize, f64)],
    /// For each camera, the sensor's x and y in the upright picture (2x2, by rows).
    held: &'a [[f64; 4]],
    /// The lens spreads angle evenly (a fisheye), and how much its focal length and middle are trusted is less.
    fish: bool,
    /// The views' turns when so many sightings' cameras in a row are one
    /// camera (`Rig`); empty when every photo is its own. `slot`, `group`
    /// and `held` then go by camera, the sightings by view.
    rig: &'a [M3],
    /// The lens is known: nothing of it is fitted.
    exact: bool,
}

impl Problem<'_> {
    /// The camera a view belongs to.
    fn pose(&self, view: usize) -> usize {
        view / self.rig.len().max(1)
    }

    /// A point in its camera's frame, as the view sees it.
    fn turn(&self, view: usize, p: V3) -> V3 {
        if self.rig.is_empty() { p } else { m3::mulv(&self.rig[view % self.rig.len()], p) }
    }

    fn n(&self, s: &State) -> usize {
        6 * self.free + 5 * s.g.len()
    }

    /// One sighting's residual (pixels) and the camera-frame point.
    fn residual(&self, s: &State, o: &Obs) -> ([f64; 2], V3, f64) {
        let at = self.pose(o.cam);
        let c = &s.cams[at];
        let p = self.turn(o.cam, c.cam(s.pts[o.pt]));
        let gi = self.group[at];
        let e = s.g[gi].exp();
        let z = p[2].max(1e-9);
        let (x, y, _) = spread(self.fish, p[0] / z, p[1] / z);
        let r2 = x * x + y * y;
        let d = 1.0 + s.k[gi][0] * r2 + s.k[gi][1] * r2 * r2;
        let (m, f) = (&self.held[at], s.off[gi]);
        let (ox, oy) = (m[0] * f[0] + m[1] * f[1], m[2] * f[0] + m[3] * f[1]);
        ([c.fx * e * (x * d + ox) + c.cx - o.u, c.fy * e * (y * d + oy) + c.cy - o.v], p, e)
    }

    /// What the focal scale and the lens's middle are held with. A fisheye's
    /// are a guess from the edge of its disc, and are held a tenth as hard.
    /// A lens that is known is held so hard it does not move.
    fn trust(&self) -> (f64, f64, f64) {
        if self.exact {
            (1e12, 1e12, 1e12)
        } else if self.fish {
            (PRIOR * 0.01, BEND, OFF * 0.01)
        } else {
            (PRIOR, BEND, OFF)
        }
    }

    /// How far point `pt` is from its depth, in units of DEPTH_SD.
    fn depth_off(&self, s: &State, pt: usize) -> f64 {
        let (cam, z0) = self.anchor[pt];
        (self.turn(cam, s.cams[self.pose(cam)].cam(s.pts[pt]))[2] / z0 - 1.0) / DEPTH_SD
    }

    /// Whether sighting `i` is the first of its point: the one in the photo it was found in.
    fn first(&self, i: usize) -> bool {
        i == 0 || self.obs[i - 1].pt != self.obs[i].pt
    }

    fn cost(&self, s: &State) -> f64 {
        let huber = |d: f64, at: f64| if d <= at { 0.5 * d * d } else { at * (d - 0.5 * at) };
        let data: f64 = self
            .obs
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let r = self.residual(s, o).0;
                huber((r[0] * r[0] + r[1] * r[1]).sqrt(), HUBER) + if self.first(i) { huber(self.depth_off(s, o.pt).abs(), 2.0) } else { 0.0 }
            })
            .sum();
        let (prior, bend, off) = self.trust();
        data + s.g.iter().map(|g| 0.5 * prior * g * g).sum::<f64>() + s.k.iter().map(|k| 0.5 * bend * (k[0] * k[0] + k[1] * k[1])).sum::<f64>() + s.off.iter().map(|k| 0.5 * off * (k[0] * k[0] + k[1] * k[1])).sum::<f64>()
    }

    /// One damped step from `s`, or None when the system cannot be solved.
    fn step(&self, s: &State, lambda: f64) -> Option<State> {
        let n = self.n(s);
        let mut h = vec![0.0f64; n * n];
        let mut b = vec![0.0f64; n];
        // Per point: its 3x3 block, its right-hand side, and for each of its
        // sightings the 7 camera-side unknowns it touches and their coupling.
        let np = s.pts.len();
        let mut v = vec![[[0.0f64; 3]; 3]; np];
        let mut bp = vec![[0.0f64; 3]; np];
        let mut w: Vec<([usize; 11], [[f64; 3]; 11])> = Vec::with_capacity(self.obs.len());
        for (at, o) in self.obs.iter().enumerate() {
            let (r, p, e) = self.residual(s, o);
            let cam = self.pose(o.cam);
            let c = &s.cams[cam];
            let d = (r[0] * r[0] + r[1] * r[1]).sqrt();
            let wt = if d <= HUBER { 1.0 } else { HUBER / d };
            let z = p[2].max(1e-9);
            let (fx, fy) = (c.fx * e, c.fy * e);
            // The bent ray: (x, y) d(r2), with d = 1 + k1 r2 + k2 r2^2.
            let gi = self.group[cam];
            let (x0, y0) = (p[0] / z, p[1] / z);
            let (x, y, sp) = spread(self.fish, x0, y0);
            let r2 = x * x + y * y;
            let d = 1.0 + s.k[gi][0] * r2 + s.k[gi][1] * r2 * r2;
            let dd = s.k[gi][0] + 2.0 * s.k[gi][1] * r2;
            let (ja, jb, jd) = (d + 2.0 * x * x * dd, 2.0 * x * y * dd, d + 2.0 * y * y * dd);
            // Through the lens's spreading of the slopes, when it has one.
            let (a11, a12, a21, a22) = (ja * sp[0] + jb * sp[2], ja * sp[1] + jb * sp[3], jb * sp[0] + jd * sp[2], jb * sp[1] + jd * sp[3]);
            let mut jp = [[fx * a11 / z, fx * a12 / z, -fx * (a11 * x0 + a12 * y0) / z], [fy * a21 / z, fy * a22 / z, -fy * (a21 * x0 + a22 * y0) / z]];
            // A view of a rig sees the camera's frame turned: so are the
            // slopes, and the depth is along the view's axis, not the camera's.
            let mut axis = [0.0, 0.0, 1.0];
            if !self.rig.is_empty() {
                let rv = &self.rig[o.cam % self.rig.len()];
                jp = [0, 1].map(|a| [0, 1, 2].map(|k| (0..3).map(|i| jp[a][i] * rv[i][k]).sum()));
                axis = rv[2];
            }
            // The point as the camera turns it, before the shift: what a small turn moves.
            let q = m3::mulv(&c.r, s.pts[o.pt]);
            let turn: M3 = [[0.0, q[2], -q[1]], [-q[2], 0.0, q[0]], [q[1], -q[0], 0.0]];
            let mut jc = [[0.0f64; 11]; 2];
            let mut jx = [[0.0f64; 3]; 2];
            for a in 0..2 {
                for k in 0..3 {
                    jc[a][k] = (0..3).map(|i| jp[a][i] * turn[i][k]).sum();
                    jc[a][3 + k] = jp[a][k];
                    jx[a][k] = (0..3).map(|i| jp[a][i] * c.r[i][k]).sum();
                }
            }
            let (m, f) = (&self.held[cam], s.off[gi]);
            (jc[0][6], jc[1][6]) = (fx * (x * d + m[0] * f[0] + m[1] * f[1]), fy * (y * d + m[2] * f[0] + m[3] * f[1]));
            (jc[0][9], jc[1][9]) = (fx * m[0], fy * m[2]);
            (jc[0][10], jc[1][10]) = (fx * m[1], fy * m[3]);
            (jc[0][7], jc[1][7]) = (fx * x * r2, fy * y * r2);
            (jc[0][8], jc[1][8]) = (fx * x * r2 * r2, fy * y * r2 * r2);
            let mut idx = [usize::MAX; 11];
            if let Some(slot) = self.slot[cam] {
                for (k, i) in idx.iter_mut().take(6).enumerate() {
                    *i = 6 * slot + k;
                }
            }
            for k in 0..5 {
                idx[6 + k] = 6 * self.free + 5 * gi + k;
            }
            let mut wo = [[0.0f64; 3]; 11];
            for i in 0..11 {
                if idx[i] == usize::MAX {
                    continue;
                }
                b[idx[i]] -= wt * (jc[0][i] * r[0] + jc[1][i] * r[1]);
                for j in 0..11 {
                    if idx[j] != usize::MAX {
                        h[idx[i] * n + idx[j]] += wt * (jc[0][i] * jc[0][j] + jc[1][i] * jc[1][j]);
                    }
                }
                for k in 0..3 {
                    wo[i][k] = wt * (jc[0][i] * jx[0][k] + jc[1][i] * jx[1][k]);
                }
            }
            for i in 0..3 {
                bp[o.pt][i] -= wt * (jx[0][i] * r[0] + jx[1][i] * r[1]);
                for j in 0..3 {
                    v[o.pt][i][j] += wt * (jx[0][i] * jx[0][j] + jx[1][i] * jx[1][j]);
                }
            }
            if self.first(at) {
                // The point's depth in this camera, held near the model's: one
                // more row, in the camera's turn and shift and in the point.
                let off = self.depth_off(s, o.pt);
                let wt = if off.abs() <= 2.0 { 1.0 } else { 2.0 / off.abs() };
                let k = 1.0 / (self.anchor[o.pt].1 * DEPTH_SD);
                let (mut ja, mut jz) = ([0.0f64; 6], [0.0f64; 3]);
                for j in 0..3 {
                    ja[j] = k * (0..3).map(|i| axis[i] * turn[i][j]).sum::<f64>();
                    ja[3 + j] = k * axis[j];
                    jz[j] = k * (0..3).map(|i| axis[i] * c.r[i][j]).sum::<f64>();
                }
                for i in 0..6 {
                    if idx[i] == usize::MAX {
                        continue;
                    }
                    b[idx[i]] -= wt * ja[i] * off;
                    for j in 0..6 {
                        h[idx[i] * n + idx[j]] += wt * ja[i] * ja[j];
                    }
                    for j in 0..3 {
                        wo[i][j] += wt * ja[i] * jz[j];
                    }
                }
                for i in 0..3 {
                    bp[o.pt][i] -= wt * jz[i] * off;
                    for j in 0..3 {
                        v[o.pt][i][j] += wt * jz[i] * jz[j];
                    }
                }
            }
            w.push((idx, wo));
        }
        let (prior, bend, off_w) = self.trust();
        for (k, g) in s.g.iter().enumerate() {
            let i = 6 * self.free + 5 * k;
            h[i * n + i] += prior;
            b[i] -= prior * g;
            for a in 0..2 {
                let j = i + 1 + a;
                h[j * n + j] += bend;
                b[j] -= bend * s.k[k][a];
                h[(j + 2) * n + j + 2] += off_w;
                b[j + 2] -= off_w * s.off[k][a];
            }
        }
        for i in 0..n {
            h[i * n + i] += lambda * (h[i * n + i] + 1e-6);
        }
        // Take the points out: S = H - W V^-1 W^T, a sighting pair at a time.
        let mut vinv = Vec::with_capacity(np);
        for m in v.iter_mut() {
            for i in 0..3 {
                m[i][i] += lambda * (m[i][i] + 1e-9);
            }
            vinv.push(inv3(m)?);
        }
        let mut at = 0;
        while at < self.obs.len() {
            let pt = self.obs[at].pt;
            let end = (at..self.obs.len()).find(|k| self.obs[*k].pt != pt).unwrap_or(self.obs.len());
            for a in at..end {
                let (ia, wa) = &w[a];
                let mut y = [[0.0f64; 3]; 11];
                for i in 0..11 {
                    for k in 0..3 {
                        y[i][k] = (0..3).map(|l| wa[i][l] * vinv[pt][l][k]).sum();
                    }
                }
                for i in 0..11 {
                    if ia[i] == usize::MAX {
                        continue;
                    }
                    b[ia[i]] -= (0..3).map(|k| y[i][k] * bp[pt][k]).sum::<f64>();
                    for c in at..end {
                        let (ic, wc) = &w[c];
                        for j in 0..11 {
                            if ic[j] != usize::MAX {
                                h[ia[i] * n + ic[j]] -= (0..3).map(|k| y[i][k] * wc[j][k]).sum::<f64>();
                            }
                        }
                    }
                }
            }
            at = end;
        }
        if !cholesky_solve(&mut h, &mut b, n) {
            return None;
        }
        let mut out = s.clone();
        for (i, c) in out.cams.iter_mut().enumerate() {
            if let Some(slot) = self.slot[i] {
                let d = &b[6 * slot..6 * slot + 6];
                let turn = exp([d[0], d[1], d[2]]);
                // The camera turns about its own centre's image of the world: R <- exp(w) R, t stays, then shifts.
                c.r = m3::mul(&turn, &c.r);
                c.t = [c.t[0] + d[3], c.t[1] + d[4], c.t[2] + d[5]];
            }
        }
        for (k, g) in out.g.iter_mut().enumerate() {
            let d = &b[6 * self.free + 5 * k..6 * self.free + 5 * k + 5];
            *g += d[0];
            out.k[k] = [out.k[k][0] + d[1], out.k[k][1] + d[2]];
            out.off[k] = [out.off[k][0] + d[3], out.off[k][1] + d[4]];
        }
        // Back to the points: V^-1 (bp - W^T dc).
        let mut rhs = bp;
        for (o, (idx, wo)) in self.obs.iter().zip(&w) {
            for i in 0..11 {
                if idx[i] != usize::MAX {
                    for k in 0..3 {
                        rhs[o.pt][k] -= wo[i][k] * b[idx[i]];
                    }
                }
            }
        }
        for (p, (r, vi)) in out.pts.iter_mut().zip(rhs.iter().zip(&vinv)) {
            let d = m3::mulv(vi, *r);
            *p = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
        }
        out.cams.iter().all(|c| c.t.iter().all(|v| v.is_finite())).then_some(out)
    }

    /// Levenberg-Marquardt from `s`; returns where it settled.
    fn solve(&self, mut s: State) -> State {
        let (mut cost, mut lambda) = (self.cost(&s), 1e-3);
        for _ in 0..40 {
            match self.step(&s, lambda) {
                Some(next) if self.cost(&next) < cost => {
                    let c = self.cost(&next);
                    let gain = (cost - c) / cost.max(1e-12);
                    (s, cost, lambda) = (next, c, (lambda / 3.0).max(1e-7));
                    if gain < 1e-4 {
                        break;
                    }
                }
                _ => {
                    lambda *= 5.0;
                    if lambda > 1e6 {
                        break;
                    }
                }
            }
        }
        s
    }

    fn sizes(&self, s: &State) -> Vec<f64> {
        self.obs
            .iter()
            .map(|o| {
                let r = self.residual(s, o).0;
                (r[0] * r[0] + r[1] * r[1]).sqrt()
            })
            .collect()
    }
}

/// What a 3 percent change of a lens setting's focal length costs: as much
/// as a hundred sightings two pixels out.
const PRIOR: f64 = 400.0 / (FOCAL_SD * FOCAL_SD);
const BEND: f64 = 25.0 / (BEND_SD * BEND_SD);
const OFF: f64 = 400.0 / (OFF_SD * OFF_SD);

/// Refine `cams` in place. Says what it did in a line; an error leaves the
/// cameras as they were.
/// Refines `cams`. Says what was done, and for a fisheye set gives each
/// photo's lens in the fisheye photo's own pixels: fx, fy, cx, cy, k1, k2
/// of the OPENCV_FISHEYE model.
pub fn run(job: &Job, cams: &mut [Camera]) -> Result<(String, Vec<[f64; 6]>), String> {
    let n = cams.len();
    // The photos, grey, at the matching size and a quarter of it.
    let slots: Mutex<Vec<Option<Result<(Gray, Gray), String>>>> = Mutex::new((0..n).map(|_| None).collect());
    let next = Mutex::new(0usize);
    let workers = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(4).min(n);
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = {
                    let mut at = next.lock().unwrap();
                    let i = *at;
                    *at += 1;
                    i
                };
                if i >= n {
                    break;
                }
                let r = gray(&job.paths[i], job.crops[i]).map(|g| {
                    let small = g.shrunk(4);
                    (g, small)
                });
                slots.lock().unwrap()[i] = Some(r);
            });
        }
    });
    let pics = slots.into_inner().unwrap().into_iter().map(|s| s.unwrap()).collect::<Result<Vec<_>, _>>()?;
    // A fisheye's photos as they were taken, the same way.
    let mut raw: Vec<(Gray, Gray)> = Vec::new();
    if job.fish.is_some() && job.taken.len() == n {
        let slots: Mutex<Vec<Option<Result<(Gray, Gray), String>>>> = Mutex::new((0..n).map(|_| None).collect());
        let next = Mutex::new(0usize);
        std::thread::scope(|sc| {
            for _ in 0..workers {
                sc.spawn(|| loop {
                    let i = {
                        let mut at = next.lock().unwrap();
                        let i = *at;
                        *at += 1;
                        i
                    };
                    if i >= n {
                        break;
                    }
                    let (w, h) = job.taken_sizes[i];
                    let r = gray(&job.taken[i], Crop { x0: 0, y0: 0, w, h }).map(|g| {
                        let small = g.shrunk(4);
                        (g, small)
                    });
                    slots.lock().unwrap()[i] = Some(r);
                });
            }
        });
        raw = slots.into_inner().unwrap().into_iter().map(|s| s.unwrap()).collect::<Result<Vec<_>, _>>()?;
    }
    // Twice: cameras that are nearly right find matches the first ones missed.
    // A fisheye's lens, a setting: log focal scale, k1, k2 and its middle. It
    // starts at what the model made of the flat views' field of view.
    let groups = job.groups.iter().max().map_or(0, |g| g + 1);
    let mut lens = vec![[0.0f64; 5]; groups];
    if let Some(fz) = &job.fish {
        for (g, l) in lens.iter_mut().enumerate() {
            let seen: Vec<f64> = (0..n).filter(|i| job.groups[*i] == g).map(|i| cams[i].k[0] * job.crops[i].w as f64 / job.dims[i].1 as f64 / fz.f).collect();
            l[0] = median(seen).clamp(0.7, 1.4).ln();
        }
    }
    let mut said = round(job, &pics, &raw, cams, &mut lens)?;
    // Twice: cameras that are nearly right find matches the first ones missed.
    for _ in 1..2 {
        match round(job, &pics, &raw, cams, &mut lens) {
            Ok(next) => said = format!("{said}; then again, {next}"),
            Err(_) => break,
        }
    }
    let fitted = job.fish.map_or(Vec::new(), |fz| {
        job.groups
            .iter()
            .map(|g| {
                let (l, f) = (lens[*g], fz.f * lens[*g][0].exp());
                [f, f, fz.cx + f * l[3], fz.cy + f * l[4], l[1], l[2]]
            })
            .collect()
    });
    Ok((said, fitted))
}

/// One round: match from the cameras as they stand, adjust, write them back.
fn round(job: &Job, pics: &[(Gray, Gray)], raw: &[(Gray, Gray)], cams: &mut [Camera], lens: &mut [[f64; 5]]) -> Result<String, String> {
    let n = cams.len();
    let workers = std::thread::available_parallelism().map(|c| c.get()).unwrap_or(4).min(n);

    // Each camera in its picture's pixels. A working pixel x is matching pixel sx (x + 1/2) - 1/2;
    // a camera's middle is kept as a place (the picture's middle is half its width), not as a pixel.
    let scale: Vec<(f64, f64)> = (0..n).map(|i| (pics[i].0.w as f64 / job.dims[i].1 as f64, pics[i].0.h as f64 / job.dims[i].0 as f64)).collect();
    let mut cm: Vec<Cm> = Vec::with_capacity(n);
    for (c, (sx, sy)) in cams.iter().zip(&scale) {
        let m = &c.c2w;
        let r: M3 = [[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]];
        let t = m3::scale(m3::mulv(&r, [m[3], m[7], m[11]]), -1.0);
        cm.push(Cm { r, t, fx: c.k[0] * sx, fy: c.k[4] * sy, cx: sx * c.k[2] - 0.5, cy: sy * c.k[5] - 0.5 });
    }
    // Views that are one camera: the camera is where its views agree it is
    // (the view the others turn least from, the middle of their places),
    // and every view is put where that camera has it, with the lens it was
    // drawn with. What the model made of a view on its own is dropped.
    let turns: &[M3] = job.rig.map_or(&[], |r| &r.turns);
    let nv = turns.len().max(1);
    let np = n / nv;
    let mut poses: Vec<Cm> = Vec::new();
    if let Some(rig) = job.rig {
        if n % nv != 0 {
            return Err(format!("{n} views are not {nv} to a camera"));
        }
        let centre = |c: &Cm| m3::scale(m3::mulv(&m3::transpose(&c.r), c.t), -1.0);
        for p in 0..np {
            let rot: Vec<M3> = (0..nv).map(|v| m3::mul(&m3::transpose(&turns[v]), &cm[p * nv + v].r)).collect();
            let off = |a: usize| median((0..nv).filter(|b| *b != a).map(|b| m3::angle_deg(&m3::mul(&rot[a], &m3::transpose(&rot[b])))).collect());
            let best = (0..nv).min_by(|a, b| off(*a).total_cmp(&off(*b))).unwrap();
            let at = [0, 1, 2].map(|k| median((0..nv).map(|v| centre(&cm[p * nv + v])[k]).collect()));
            let r = rot[best];
            let t = m3::scale(m3::mulv(&r, at), -1.0);
            let (i, c) = (p * nv, &job.crops[p * nv]);
            let (mx, my) = (c.w as f64 / pics[i].0.w as f64, c.h as f64 / pics[i].0.h as f64);
            let mid = (rig.side as f64 - 1.0) / 2.0;
            let pose = Cm { r, t, fx: rig.f / mx, fy: rig.f / my, cx: (mid - c.x0 as f64 + 0.5) / mx - 0.5, cy: (mid - c.y0 as f64 + 0.5) / my - 0.5 };
            for v in 0..nv {
                cm[p * nv + v] = Cm { r: m3::mul(&turns[v], &r), t: m3::mulv(&turns[v], t), ..pose };
            }
            poses.push(pose);
        }
    }
    let depth: Vec<Depth> = (0..n).map(|i| Depth { d: &job.depths[i], q: &job.doubts[i], limit: job.limit, w: job.dims[i].1, h: job.dims[i].0, sx: scale[i].0, sy: scale[i].1 }).collect();

    // A fisheye: where a point of the world falls in photo `j` as it was
    // taken, through the lens as it stands, in that picture's matching
    // pixels; and a pixel of a flat view or of a photo as taken, in the
    // pixels the adjustment works in (the photo as taken, at the flat view's
    // matching size).
    let lens_now: &[[f64; 5]] = lens;
    let per: Vec<f64> = (0..n).map(|i| job.crops[i].w as f64 / pics[i].0.w as f64).collect();
    let per_raw: Vec<f64> = (0..raw.len()).map(|i| job.taken_sizes[i].0 as f64 / raw[i].0.w as f64).collect();
    let through = |j: usize, x: V3| -> Option<(f64, f64)> {
        let (fz, p) = (job.fish.as_ref()?, cm[j].cam(x));
        if raw.is_empty() || p[2] <= 1e-6 {
            return None;
        }
        let (sx, sy, _) = spread(true, p[0] / p[2], p[1] / p[2]);
        let l = &lens_now[job.groups[j]];
        let r2 = sx * sx + sy * sy;
        let (d, f) = (1.0 + l[1] * r2 + l[2] * r2 * r2, fz.f * l[0].exp());
        let (u, v) = (f * (sx * d + l[3]) + fz.cx, f * (sy * d + l[4]) + fz.cy);
        // Not at the very edge of the disc, where the light gives out.
        (((u - fz.cx).powi(2) + (v - fz.cy).powi(2)).sqrt() < 0.95 * fz.r).then(|| ((u + 0.5) / per_raw[j] - 0.5, (v + 0.5) / per_raw[j] - 0.5))
    };
    let from_flat = |i: usize, u: f64, v: f64| -> (f64, f64) {
        let Some(fz) = &job.fish else { return (u, v) };
        let (m, c) = (per[i], &job.crops[i]);
        let d = crate::fisheye::Disc { cx: fz.cx, cy: fz.cy, r: 0.0 };
        let (x, y) = crate::fisheye::source(d, fz.side, fz.f, (u + 0.5) * m - 0.5 + c.x0 as f64, (v + 0.5) * m - 0.5 + c.y0 as f64);
        ((x + 0.5) / m - 0.5, (y + 0.5) / m - 0.5)
    };
    let from_raw = |j: usize, u: f64, v: f64| -> (f64, f64) { (((u + 0.5) * per_raw[j] - 0.5 + 0.5) / per[j] - 0.5, ((v + 0.5) * per_raw[j] - 0.5 + 0.5) / per[j] - 0.5) };
    // Tracks: a corner, its point from the depth, and where the others show it.
    let found: Mutex<Vec<Vec<(V3, f64, Vec<Obs>)>>> = Mutex::new((0..n).map(|_| Vec::new()).collect());
    let next = Mutex::new(0usize);
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| loop {
                let i = {
                    let mut at = next.lock().unwrap();
                    let i = *at;
                    *at += 1;
                    i
                };
                if i >= n {
                    break;
                }
                let (g, small) = &pics[i];
                // Which photos see the same things: by a coarse grid of this one's points.
                let mut seen = vec![0usize; n];
                let mut asked = 0;
                for gy in 0..9 {
                    for gx in 0..12 {
                        let (u, v) = ((gx as f64 + 0.5) / 12.0 * g.w as f64, (gy as f64 + 0.5) / 9.0 * g.h as f64);
                        let Some(z) = depth[i].at(u, v) else { continue };
                        let x = cm[i].lift(u, v, z);
                        asked += 1;
                        for j in (0..n).filter(|j| *j / nv != i / nv) {
                            if cm[j].project(x).is_some_and(|(pu, pv)| pu > 0.0 && pv > 0.0 && pu < pics[j].0.w as f64 && pv < pics[j].0.h as f64) || through(j, x).is_some() {
                                seen[j] += 1;
                            }
                        }
                    }
                }
                let mut partners: Vec<usize> = (0..n).filter(|j| seen[*j] * 5 >= asked.max(1)).collect();
                partners.sort_by_key(|j| std::cmp::Reverse(seen[*j]));
                partners.truncate(PARTNERS);

                let mut tracks = Vec::new();
                let step = 8.0;
                for (u, v) in corners(g, 4 * (COARSE.0 + 1) + 2) {
                    let Some(z) = depth[i].at(u, v) else { continue };
                    let x = cm[i].lift(u, v, z);
                    let (xu, xv) = (cm[i].lift(u + step, v, z), cm[i].lift(u, v + step, z));
                    let (fu, fv) = from_flat(i, u, v);
                    let mut obs = vec![Obs { cam: i, pt: 0, u: fu, v: fv }];
                    // The corner in another picture, given where the point and its two neighbours should fall there.
                    let hit = |(tg, tsmall): &(Gray, Gray), g0: (f64, f64), g1: (f64, f64), g2: (f64, f64), least: f64| -> Option<(f64, f64)> {
                        // Offsets here to offsets there, in each picture's own pixels.
                        let a = [(g1.0 - g0.0) / step, (g2.0 - g0.0) / step, (g1.1 - g0.1) / step, (g2.1 - g0.1) / step];
                        let size = (a[0] * a[3] - a[1] * a[2]).abs().sqrt();
                        if !(least..2.5).contains(&size) {
                            return None;
                        }
                        let quarter = |p: (f64, f64)| ((p.0 + 0.5) / 4.0 - 0.5, (p.1 + 0.5) / 4.0 - 0.5);
                        let e = find(small, quarter((u, v)), tsmall, quarter(g0), &a, COARSE, AGREE.0, ALONE)?;
                        let near = (g0.0 + 4.0 * (a[0] * e.0 + a[1] * e.1), g0.1 + 4.0 * (a[2] * e.0 + a[3] * e.1));
                        let e = find(g, (u, v), tg, near, &a, FINE, AGREE.1, 0.0)?;
                        Some((near.0 + a[0] * e.0 + a[1] * e.1, near.1 + a[2] * e.0 + a[3] * e.1))
                    };
                    for &j in &partners {
                        // In the other's ordinary view where that holds it; where a
                        // fisheye's flat view has left it out, in the photo as it was taken.
                        let edge = 24.0;
                        let held = |p: (f64, f64)| p.0 > edge && p.1 > edge && p.0 < pics[j].0.w as f64 - edge && p.1 < pics[j].0.h as f64 - edge;
                        if let (Some(g0), Some(g1), Some(g2)) = (cm[j].project(x), cm[j].project(xu), cm[j].project(xv)) {
                            if raw.is_empty() || held(g0) {
                                if let Some((mu, mv)) = hit(&pics[j], g0, g1, g2, 0.4) {
                                    let (mu, mv) = from_flat(j, mu, mv);
                                    obs.push(Obs { cam: j, pt: 0, u: mu, v: mv });
                                }
                                continue;
                            }
                        }
                        let (Some(g0), Some(g1), Some(g2)) = (through(j, x), through(j, xu), through(j, xv)) else { continue };
                        // A photo as taken is matched smaller than a flat view, and holds its edge smaller still.
                        if let Some((mu, mv)) = hit(&raw[j], g0, g1, g2, 0.12) {
                            let (mu, mv) = from_raw(j, mu, mv);
                            obs.push(Obs { cam: j, pt: 0, u: mu, v: mv });
                        }
                    }
                    if obs.len() >= 2 {
                        tracks.push((x, z, obs));
                    }
                }
                found.lock().unwrap()[i] = tracks;
            });
        }
    });
    let mut pts = Vec::new();
    let mut seen_at: Vec<(usize, f64)> = Vec::new(); // the camera a point came from and its depth there
    let mut obs: Vec<Obs> = Vec::new();
    for tracks in found.into_inner().unwrap() {
        for (x, z, o) in tracks {
            seen_at.push((o[0].cam, z));
            obs.extend(o.into_iter().map(|o| Obs { pt: pts.len(), ..o }));
            pts.push(x);
        }
    }
    // A fisheye is fitted where its light fell: each sighting goes back to
    // the fisheye photo's pixel it was drawn from, at the matching size.
    let far = obs.iter().filter(|o| job.fish.is_some_and(|fz| ((o.u + 0.5) * per[o.cam] - 0.5 - fz.cx).hypot((o.v + 0.5) * per[o.cam] - 0.5 - fz.cy) > fz.f * 55f64.to_radians())).count();
    let mut seen_by = cm.clone();
    if let Some(fz) = &job.fish {
        for (c, m) in seen_by.iter_mut().zip(&per) {
            (c.fx, c.fy, c.cx, c.cy) = (fz.f / m, fz.f / m, (fz.cx + 0.5) / m - 0.5, (fz.cy + 0.5) / m - 0.5);
        }
    }
    let fish = job.fish.is_some();
    let exact = job.rig.is_some();
    let count = |obs: &[Obs]| {
        let mut c = vec![0usize; np];
        obs.iter().for_each(|o| c[o.cam / nv] += 1);
        c
    };
    let per = count(&obs);
    if per.iter().filter(|c| **c >= ENOUGH).count() < 2 {
        return Err(format!("too few matches between the photos ({} in all)", obs.len()));
    }

    // The first camera is where the world is; one with too few matches stays put.
    let mut slot = vec![None; np];
    let mut free = 0;
    for i in 1..np {
        if per[i] >= ENOUGH {
            slot[i] = Some(free);
            free += 1;
        }
    }
    // The cameras of a rig have one lens, and it is known.
    let group: Vec<usize> = if exact { vec![0; np] } else { job.groups.to_vec() };
    let groups = group.iter().max().map_or(0, |g| g + 1);
    // A lens setting's distortion, from the round before if there was one.
    let mut bend = vec![[0.0; 2]; groups];
    if !exact {
        for (c, g) in cams.iter().zip(&group) {
            bend[*g] = c.dist;
        }
        poses = seen_by;
    }
    let base: Vec<M3> = poses.iter().map(|c| c.r).collect();
    let mut start = State { cams: poses, g: vec![0.0; groups], k: bend, off: vec![[0.0; 2]; groups], pts };
    if fish {
        for (g, l) in lens.iter().enumerate() {
            (start.g[g], start.k[g], start.off[g]) = (l[0], [l[1], l[2]], [l[3], l[4]]);
        }
    }
    // A photo held upside down or on its side has its sensor turned in the upright picture.
    let held: Vec<[f64; 4]> = job
        .paths
        .iter()
        .step_by(nv)
        .map(|p| match crate::exif::info(p).map_or(1, |i| i.orientation) {
            3 => [-1.0, 0.0, 0.0, -1.0],
            6 => [0.0, -1.0, 1.0, 0.0],
            8 => [0.0, 1.0, -1.0, 0.0],
            _ => [1.0, 0.0, 0.0, 1.0],
        })
        .collect();
    let before = median(Problem { obs: &obs, slot: &slot, group: &group, free, anchor: &seen_at, held: &held, fish, rig: turns, exact }.sizes(&start));
    let mut state = start.clone();
    // Twice: the second time without the sightings the first showed to be wrong.
    for round in 0..2 {
        let p = Problem { obs: &obs, slot: &slot, group: &group, free, anchor: &seen_at, held: &held, fish, rig: turns, exact };
        state = p.solve(state);
        if round == 0 {
            let r = p.sizes(&state);
            let cut = (3.0 * median(r.clone())).max(4.0);
            // A point is kept whole or not at all: its sightings stay together.
            let mut bad = vec![false; state.pts.len()];
            obs.iter().zip(&r).filter(|(_, r)| **r > cut).for_each(|(o, _)| bad[o.pt] = true);
            obs.retain(|o| !bad[o.pt]);
        }
    }
    let p = Problem { obs: &obs, slot: &slot, group: &group, free, anchor: &seen_at, held: &held, fish, rig: turns, exact };
    let after = median(p.sizes(&state));
    if !(after.is_finite() && after < before) {
        return Err(format!("the adjustment did not improve on the model ({before:.1} px before, {after:.1} after)"));
    }

    // The adjustment is free to change the size of the world; the depth maps
    // are not. Put the cameras back at the size the depths were made at.
    let mut used = vec![false; state.pts.len()];
    obs.iter().for_each(|o| used[o.pt] = true);
    let grow = median((0..state.pts.len()).filter(|k| used[*k]).map(|k| p.turn(seen_at[k].0, state.cams[p.pose(seen_at[k].0)].cam(state.pts[k]))[2] / seen_at[k].1).filter(|v| v.is_finite() && *v > 0.0).collect::<Vec<_>>());
    let centre = |c: &Cm| m3::scale(m3::mulv(&m3::transpose(&c.r), c.t), -1.0);
    let c0 = centre(&state.cams[0]);
    let (mut turned, mut moved) = (Vec::new(), 0);
    for (view, cam) in cams.iter_mut().enumerate() {
        // Every camera takes the world's size and its lens setting's focal
        // length, also one that was held where it was.
        let i = view / nv;
        let c = &state.cams[i];
        let at = centre(c);
        let at = [0, 1, 2].map(|k| c0[k] + (at[k] - c0[k]) / grow);
        let e = state.g[group[i]].exp();
        if slot[i].is_some() && view % nv == 0 {
            turned.push(m3::angle_deg(&m3::mul(&c.r, &m3::transpose(&base[i]))));
            moved += 1;
        }
        let r = if exact { m3::mul(&turns[view % nv], &c.r) } else { c.r };
        for row in 0..3 {
            for col in 0..3 {
                cam.c2w[row * 4 + col] = r[col][row];
            }
            cam.c2w[row * 4 + 3] = at[row];
        }
        if let Some(rig) = job.rig {
            // A view of a rig keeps the lens it was drawn with.
            let cr = &job.crops[view];
            let (sx, sy) = (job.dims[view].1 as f64 / cr.w as f64, job.dims[view].0 as f64 / cr.h as f64);
            let mid = (rig.side as f64 - 1.0) / 2.0;
            cam.k[0] = rig.f * sx;
            cam.k[4] = rig.f * sy;
            cam.k[2] = (mid - cr.x0 as f64 + 0.5) * sx;
            cam.k[5] = (mid - cr.y0 as f64 + 0.5) * sy;
            cam.dist = [0.0; 2];
            continue;
        }
        if let Some(fz) = &job.fish {
            // The flat view, as the nearest ordinary lens to what the fisheye came out as.
            let (gi, cr) = (job.groups[i], &job.crops[i]);
            let (a, k) = as_flat(e, state.k[gi]);
            let (sx, sy) = (job.dims[i].1 as f64 / cr.w as f64, job.dims[i].0 as f64 / cr.h as f64);
            let mid = (fz.side as f64 - 1.0) / 2.0;
            cam.k[0] = fz.f * a * sx;
            cam.k[4] = fz.f * a * sy;
            cam.dist = k;
            cam.k[2] = (mid - cr.x0 as f64 + 0.5 + fz.f * e * state.off[gi][0]) * sx;
            cam.k[5] = (mid - cr.y0 as f64 + 0.5 + fz.f * e * state.off[gi][1]) * sy;
            continue;
        }
        cam.k[0] *= e;
        cam.k[4] *= e;
        cam.dist = state.k[job.groups[i]];
        // The lens's middle, in working pixels of the upright picture.
        let (m, f) = (&held[i], state.off[job.groups[i]]);
        cam.k[2] += cam.k[0] * (m[0] * f[0] + m[1] * f[1]);
        cam.k[5] += cam.k[4] * (m[2] * f[0] + m[3] * f[1]);
    }
    if fish {
        for (g, l) in lens.iter_mut().enumerate() {
            *l = [state.g[g], state.k[g][0], state.k[g][1], state.off[g][0], state.off[g][1]];
        }
    }
    let focal = state.g.iter().map(|g| (g.exp() - 1.0).abs()).fold(0.0, f64::max);
    Ok(format!(
        "{} sightings of {} corners{}; matches were {before:.1} px out and are {after:.2} (matching size); {moved} of {np} cameras moved, turned {:.2} deg at the median and {:.2} at most; focal lengths changed by up to {:.1} percent; the first photo's lens bends by k1 {:.4}, k2 {:.4} and looks {:.2}, {:.2} percent of its focal length off the middle",
        obs.len(),
        used.iter().filter(|u| **u).count(),
        if fish { format!(" ({far} found beyond the flat views, in the photos as taken)") } else { String::new() },
        median(turned.clone()),
        turned.iter().cloned().fold(0.0, f64::max),
        focal * 100.0,
        state.k[job.groups[0]][0],
        state.k[job.groups[0]][1],
        state.off[job.groups[0]][0] * 100.0,
        state.off[job.groups[0]][1] * 100.0
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focals_are_squared_and_shared_within_a_lens_setting() {
        // No EXIF. Three of one lens (one held upright), one zoomed in, one of another camera.
        let full = [(3160.0, 3056.0), (3247.0, 3134.0), (2870.0, 3455.0), (6100.0, 5900.0), (800.0, 810.0)];
        let sizes = [(4032, 3024), (4032, 3024), (3024, 4032), (4032, 3024), (1024, 678)];
        let none = vec![None; 5];
        let (f, group, by_exif, by_median, _) = settle(&full, &sizes, &[None; 5], &none);
        assert_eq!((by_exif, by_median), (0, 4));
        let mid = (3247.0f64 * 3134.0).sqrt();
        assert!(f[..3].iter().all(|v| *v == mid), "one lens, one focal length: {f:?}");
        assert!((f[3] - (6100.0f64 * 5900.0).sqrt()).abs() < 1e-9, "the zoomed photo keeps its own");
        assert!((f[4] - (800.0f64 * 810.0).sqrt()).abs() < 1e-9);
        assert!(group[0] == group[1] && group[1] == group[2] && group[3] != group[0] && group[4] != group[0] && group[4] != group[3], "{group:?}");

        // With EXIF: 24 mm, 24 mm, 24 mm and 46 mm on one camera. Pixels per
        // millimetre is the median of the four; the zoomed photo is that times 46.
        let (f, group, by_exif, by_median, said) = settle(&full, &sizes, &[Some(24.0), Some(24.0), Some(24.0), Some(46.0), None], &none);
        assert_eq!((by_exif, by_median), (4, 1));
        let per_mm = f[0] / 24.0;
        assert!(f[..3].iter().all(|v| *v == f[0]));
        assert!((f[3] - per_mm * 46.0).abs() < 1e-9 && (per_mm - (2870.0f64 * 3455.0).sqrt() / 24.0).abs() < 1e-9, "{per_mm}");
        assert!(group[..3].iter().all(|g| *g == group[0]) && group[3] != group[0] && group[4] != group[0] && group[4] != group[3], "a zoom setting is a lens of its own: {group:?}");
        assert!(said.len() == 2 && said[1].contains("3 at 24 mm") && said[1].contains("1 at 46 mm"), "{said:?}");
        // Two cameras of one size are two lenses, whatever their tags agree on.
        let names = [Some("A".to_string()), Some("A".to_string()), Some("B".to_string()), Some("B".to_string()), None];
        let alike = [(3160.0, 3056.0), (3247.0, 3134.0), (3150.0, 3150.0), (3170.0, 3170.0), (3100.0, 3100.0)];
        let (_, group, ..) = settle(&alike, &[(4032, 3024); 5], &[Some(24.0); 5], &names);
        assert!(group[0] == group[1] && group[2] == group[3] && group[0] != group[2] && group[4] != group[0] && group[4] != group[2], "{group:?}");
    }

    #[test]
    fn an_exif_focal_length_the_photo_contradicts_is_not_believed() {
        // Five photos of one lens; two say 1.35 mm where the others say 4.5.
        let full = [(2950.0, 2950.0), (2960.0, 2960.0), (2940.0, 2940.0), (2955.0, 2955.0), (2945.0, 2945.0)];
        let (f, group, by_exif, by_median, said) = settle(&full, &[(4000, 3000); 5], &[Some(1.35), Some(1.35), Some(4.5), Some(4.5), Some(4.5)], &vec![Some("OM TG-7".to_string()); 5]);
        assert!(said[0].starts_with("OM TG-7 4000x3000, 5 photos: 3 at 4.5 mm") && said[0].contains("2 whose tag the model contradicts"), "{said:?}");
        assert_eq!((by_exif, by_median), (3, 2));
        assert!(f.iter().all(|v| (v / 2950.0 - 1.0).abs() < 0.01), "{f:?}");
        assert!(group.iter().all(|g| *g == group[0]), "one lens, one group: {group:?}");
    }

    #[test]
    fn a_fisheye_spreads_angle_evenly_and_its_flat_view_is_the_lens_it_was_drawn_with() {
        // 45 degrees off the axis is a slope of 1 and lands at pi/4.
        let (x, y, _) = spread(true, 1.0, 0.0);
        assert!((x - std::f64::consts::FRAC_PI_4).abs() < 1e-12 && y == 0.0);
        assert_eq!(spread(false, 0.3, -0.2), (0.3, -0.2, [1.0, 0.0, 0.0, 1.0]));
        // The slopes it reports are the ones it has, near the middle and far from it.
        for (x, y) in [(1e-5, -2e-5), (0.4, -0.7), (1.3, 0.2)] {
            let (_, _, m) = spread(true, x, y);
            let h = 1e-6;
            let (a, b) = (spread(true, x + h, y), spread(true, x - h, y));
            let (c, d) = (spread(true, x, y + h), spread(true, x, y - h));
            let num = [(a.0 - b.0) / (2.0 * h), (c.0 - d.0) / (2.0 * h), (a.1 - b.1) / (2.0 * h), (c.1 - d.1) / (2.0 * h)];
            assert!(m.iter().zip(&num).all(|(p, q)| (p - q).abs() < 1e-6), "{m:?} against {num:?}");
        }
        // A lens that is what the flat view was drawn for leaves a plain pinhole.
        let (a, k) = as_flat(1.0, [0.0, 0.0]);
        assert!((a - 1.0).abs() < 1e-6 && k[0].abs() < 1e-6 && k[1].abs() < 1e-6, "{a} {k:?}");
        // One that spreads a tenth wider is a longer focal length and bends outward.
        let (a, k) = as_flat(1.1, [0.0, 0.0]);
        assert!(a > 1.05 && a < 1.15 && k[0] > 0.0, "{a} {k:?}");
    }

    #[test]
    fn a_patch_is_found_where_it_was_moved_to() {
        // A picture of smooth noise, and the same picture shifted by (3.5, -2.25).
        let (w, h) = (160usize, 120usize);
        let tex = |x: f64, y: f64| 128.0 + 50.0 * (x * 0.31).sin() * (y * 0.23).cos() + 40.0 * (x * 0.11 + y * 0.17).sin() + 25.0 * (x * 0.53 - y * 0.41).cos();
        let pic = |dx: f64, dy: f64| Gray { w, h, px: (0..w * h).map(|i| tex((i % w) as f64 - dx, (i / w) as f64 - dy).clamp(0.0, 255.0) as u8).collect() };
        let (a, b) = (pic(0.0, 0.0), pic(3.5, -2.25));
        let e = find(&a, (80.0, 60.0), &b, (80.0, 60.0), &[1.0, 0.0, 0.0, 1.0], (10, 6), 0.8, 0.0).unwrap();
        assert!((e.0 - 3.5).abs() < 0.3 && (e.1 + 2.25).abs() < 0.3, "{e:?}");
        // A flat patch is nothing to hold on to.
        let flat = Gray { w, h, px: vec![90; w * h] };
        assert!(find(&flat, (80.0, 60.0), &b, (80.0, 60.0), &[1.0, 0.0, 0.0, 1.0], (10, 6), 0.8, 0.0).is_none());
    }

    #[test]
    fn cameras_knocked_out_of_place_are_put_back() {
        // Four cameras in a row looking at a cloud of points; three are disturbed.
        let truth: Vec<Cm> = (0..4).map(|i| Cm { r: exp([0.0, -0.08 * i as f64, 0.0]), t: [-0.4 * i as f64, 0.0, 0.0], fx: 900.0, fy: 900.0, cx: 500.0, cy: 400.0 }).collect();
        let mut rng = 12345u64;
        let mut rand = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let pts: Vec<V3> = (0..300).map(|_| [rand() * 3.0 - 1.0, rand() * 2.0 - 1.0, 3.0 + rand() * 2.0]).collect();
        let mut obs = Vec::new();
        for (k, x) in pts.iter().enumerate() {
            for (i, c) in truth.iter().enumerate() {
                // Through a lens that bends: k1 0.05, k2 -0.08.
                let p = c.cam(*x);
                let (px, py) = (p[0] / p[2], p[1] / p[2]);
                let r2 = px * px + py * py;
                let d = 1.0 + 0.05 * r2 - 0.08 * r2 * r2;
                obs.push(Obs { cam: i, pt: k, u: c.fx * px * d + c.cx, v: c.fy * py * d + c.cy });
            }
        }
        let mut cams = truth.clone();
        for (i, c) in cams.iter_mut().enumerate().skip(1) {
            c.r = m3::mul(&exp([0.004 * i as f64, -0.006, 0.003]), &c.r);
            c.t = [c.t[0] + 0.01, c.t[1] - 0.008 * i as f64, c.t[2] + 0.005];
        }
        let slot = [None, Some(0), Some(1), Some(2)];
        // Each point's depth is known in the first camera, which pins the size of the world.
        let anchor: Vec<(usize, f64)> = pts.iter().map(|x| (0, x[2])).collect();
        let p = Problem { obs: &obs, slot: &slot, group: &[0; 4], free: 3, anchor: &anchor, held: &[[1.0, 0.0, 0.0, 1.0]; 4], fish: false, rig: &[], exact: false };
        let start = State { cams, g: vec![0.0], k: vec![[0.0; 2]], off: vec![[0.0; 2]], pts: pts.iter().map(|x| [x[0] + 0.02, x[1] - 0.01, x[2] + 0.03]).collect() };
        let before = median(p.sizes(&start));
        let end = p.solve(start);
        let after = median(p.sizes(&end));
        assert!(before > 3.0 && after < 0.05, "{before} px before, {after} after");
        assert!((end.k[0][0] - 0.05).abs() < 0.01 && (end.k[0][1] + 0.08).abs() < 0.02, "the lens: {:?}", end.k);
        for (c, t) in end.cams.iter().zip(&truth) {
            assert!(m3::angle_deg(&m3::mul(&c.r, &m3::transpose(&t.r))) < 0.05);
        }
    }

    #[test]
    fn the_six_faces_of_a_panorama_move_as_the_one_camera_they_are() {
        // Three cameras in a room of points all round them, each seen as the
        // six faces of a cube; two are disturbed.
        let turns = crate::pano::TURNS;
        let truth: Vec<Cm> = (0..3).map(|i| Cm { r: exp([0.05 * i as f64, 0.3 * i as f64, 0.0]), t: [-0.5 * i as f64, 0.1 * i as f64, 0.0], fx: 400.0, fy: 400.0, cx: 399.5, cy: 399.5 }).collect();
        let mut rng = 777u64;
        let mut rand = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        // On the walls of a box 8 across, the cameras near its middle.
        let pts: Vec<V3> = (0..600)
            .map(|k| {
                let mut x = [rand() * 8.0 - 4.0, rand() * 8.0 - 4.0, rand() * 8.0 - 4.0];
                x[k % 3] = if k % 2 == 0 { 4.0 } else { -4.0 };
                x
            })
            .collect();
        let (mut obs, mut anchor) = (Vec::new(), Vec::new());
        for (k, x) in pts.iter().enumerate() {
            for (i, c) in truth.iter().enumerate() {
                for (v, t) in turns.iter().enumerate() {
                    let p = m3::mulv(t, c.cam(*x));
                    if p[2] > 0.0 && (p[0] / p[2]).abs() < 1.0 && (p[1] / p[2]).abs() < 1.0 {
                        if anchor.len() == k {
                            anchor.push((i * 6 + v, p[2]));
                        }
                        obs.push(Obs { cam: i * 6 + v, pt: k, u: c.fx * p[0] / p[2] + c.cx, v: c.fy * p[1] / p[2] + c.cy });
                    }
                }
            }
        }
        assert!(anchor.len() == pts.len() && obs.len() > 3 * pts.len() - 60);
        let mut cams = truth.clone();
        for (i, c) in cams.iter_mut().enumerate().skip(1) {
            c.r = m3::mul(&exp([0.01 * i as f64, -0.012, 0.008]), &c.r);
            c.t = [c.t[0] + 0.03, c.t[1] - 0.02 * i as f64, c.t[2] + 0.02];
        }
        let slot = [None, Some(0), Some(1)];
        let p = Problem { obs: &obs, slot: &slot, group: &[0; 3], free: 2, anchor: &anchor, held: &[[1.0, 0.0, 0.0, 1.0]; 3], fish: false, rig: &turns, exact: true };
        let start = State { cams, g: vec![0.0], k: vec![[0.0; 2]], off: vec![[0.0; 2]], pts: pts.iter().map(|x| [x[0] + 0.03, x[1] - 0.02, x[2] + 0.04]).collect() };
        let before = median(p.sizes(&start));
        let end = p.solve(start);
        let after = median(p.sizes(&end));
        assert!(before > 2.0 && after < 0.02, "{before} px before, {after} after");
        // A lens that was drawn is not fitted.
        assert!(end.g[0].abs() < 1e-6 && end.k[0][0].abs() < 1e-6 && end.off[0][0].abs() < 1e-6, "{:?} {:?} {:?}", end.g, end.k, end.off);
        for (c, t) in end.cams.iter().zip(&truth) {
            assert!(m3::angle_deg(&m3::mul(&c.r, &m3::transpose(&t.r))) < 0.02);
            assert!(m3::norm(m3::sub(c.t, t.t)) < 2e-3, "{:?} against {:?}", c.t, t.t);
        }
    }
}
