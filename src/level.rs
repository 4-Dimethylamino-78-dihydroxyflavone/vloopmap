//! Levelling an upright guess on the ground the points stand on, and turning
//! the walls onto the axes.
//!
//! The cameras say which way is up only as well as they were held: a
//! photographer who rolls a couple of degrees one way tilts the whole scene
//! by as much, and nothing in the poses says which way the walls run. The
//! points say both. This is what Spirula Studio's "auto align" does after
//! its own camera guess (ground by plane fitting, walls folded by quarter
//! turns), and why its models stand straighter; the code here is this
//! tool's own, written from that idea.

use crate::m3::{self, M3, V3};
use crate::util::say;
use std::collections::HashSet;

/// Points the planes are counted on.
const SAMPLE: usize = 200_000;
/// Planes looked for, largest first. The walls are found on the way to the
/// floor, and a room photographed from a desk has more of them in view.
const PLANES: usize = 16;
/// Guesses per plane.
const GUESSES: usize = 1500;
/// Half the thickness of a plane, as a fraction of the scene's size.
const THICK: f64 = 0.01;
/// The least share of the sample a plane holds.
const SHARE: f64 = 0.02;
/// Ground is at least this `thin` (see Flat). Over some forty finished runs the
/// best plane was either 0.55 and up or 0.52 and down, and with the latter
/// another plane often came out best when other points were sampled.
const THIN: f64 = 0.5;
/// The side of the squares a plane's area is counted in, in half thicknesses.
const SQUARE: f64 = 5.0;
/// The ground lies within this many degrees of the cameras' up. Further off
/// it is more likely a roof, a ramp or a hillside than a camera held badly.
const TILT: f64 = 25.0;
/// A wall's normal is this close to horizontal.
const WALL: f64 = 0.25;
/// Walls hold at least this share of the sample, and agree this well on a heading.
const WALLS: (f64, f64) = (0.05, 0.5);
/// Only this many planes, each with this share of the sample, have a say in the
/// heading. The small ones after them tip the vote from one sampling to the next.
const VOTERS: (usize, f64) = (6, 0.03);

const UP: V3 = [0.0, 1.0, 0.0];

/// n . x + d = 0, n of unit length.
#[derive(Clone, Copy)]
struct Plane {
    n: V3,
    d: f64,
    count: usize,
}

impl Plane {
    fn height(&self, p: V3) -> f64 {
        m3::dot(self.n, p) + self.d
    }
}

/// What tells the ground from the other flat things that face up.
struct Flat {
    /// Squares of the plane with points on them. Points are pixels, and a desk
    /// near the camera has more of those than the floor across the room; this
    /// is how much ground it covers, however near it was.
    area: usize,
    /// Of the points clear of the plane, the share above it: 1 for the floor
    /// of a room, 0 for its ceiling.
    on_top: f64,
    /// Of the points within three half thicknesses of the plane, the share
    /// within one. A surface has nearly all of them; a plane that only cuts
    /// through a heap of things has a third.
    thin: f64,
}

impl Flat {
    /// `p` with its normal up.
    fn of(p: &Plane, sample: &[V3], tol: f64) -> Flat {
        // Two directions along the plane, whichever axis it faces.
        let aside = if p.n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let e = m3::cross(p.n, aside);
        let e = m3::scale(e, 1.0 / m3::norm(e));
        let f = m3::cross(p.n, e);
        let square = |q: V3, along: V3| (m3::dot(q, along) / (SQUARE * tol)).floor() as i64;
        let (mut above, mut below, mut on, mut near) = (0usize, 0usize, 0usize, 0usize);
        let mut squares: HashSet<(i64, i64)> = HashSet::new();
        for q in sample {
            let h = p.height(*q);
            above += (h > 2.0 * tol) as usize;
            below += (h < -2.0 * tol) as usize;
            near += (h.abs() < 3.0 * tol) as usize;
            if h.abs() < tol {
                on += 1;
                squares.insert((square(*q, e), square(*q, f)));
            }
        }
        Flat {
            area: squares.len(),
            on_top: above as f64 / (above + below).max(1) as f64,
            thin: on as f64 / near.max(1) as f64,
        }
    }
}

/// How good a ground `f` makes; the best one is levelled on. None: not the
/// ground at all. When every plane is None the cameras' up stands.
fn as_ground(f: &Flat) -> Option<f64> {
    (f.on_top >= 0.5 && f.thin >= THIN).then_some(f.area as f64 * f.on_top * f.thin)
}

fn p64(p: [f32; 3]) -> V3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

fn median(v: &mut [f64]) -> f64 {
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// The same input gives the same answer: a fixed seed, stepped by splitmix64.
fn mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Twice the median distance from the per-axis median: a size that a few far
/// points do not inflate.
fn extent(pts: &[V3]) -> f64 {
    let mut mid = [0.0; 3];
    for (k, m) in mid.iter_mut().enumerate() {
        *m = median(&mut pts.iter().map(|p| p[k]).collect::<Vec<_>>());
    }
    2.0 * median(&mut pts.iter().map(|p| m3::norm(m3::sub(*p, mid))).collect::<Vec<_>>())
}

/// The plane through the points of `pts` within `tol` of `guess`, by least squares.
fn refit(pts: &[V3], guess: &Plane, tol: f64) -> Option<Plane> {
    let on: Vec<V3> = pts.iter().copied().filter(|p| guess.height(*p).abs() < tol).collect();
    if on.len() < 3 {
        return None;
    }
    let mut c = [0.0; 3];
    for p in &on {
        c = [c[0] + p[0], c[1] + p[1], c[2] + p[2]];
    }
    let c = m3::scale(c, 1.0 / on.len() as f64);
    let n = m3::eig_sym(m3::gram(on.iter().map(|p| m3::sub(*p, c)))).1[0];
    let mut plane = Plane { n, d: -m3::dot(n, c), count: 0 };
    plane.count = pts.iter().filter(|p| plane.height(**p).abs() < tol).count();
    Some(plane)
}

/// The flat surfaces of the scene, largest first. `xyz` is in the order the
/// pixels were read, so points a little apart in it are a little apart on
/// one photo and mostly on one surface: three such points make a guess, and
/// a guess is counted on `sample`.
fn planes(xyz: &[[f32; 3]], sample: &[V3], tol: f64) -> Vec<Plane> {
    let n = xyz.len();
    // A fifth of a photo's width along its row, and a tenth of its height down.
    let (a, b) = (101.min(n / 60).max(1), 20011.min(n / 30).max(2));
    let mut rest: Vec<V3> = sample.to_vec();
    let mut found: Vec<Plane> = Vec::new();
    let mut rng = 42u64;
    while found.len() < PLANES && rest.len() >= 3 {
        let mut best: Option<Plane> = None;
        for _ in 0..GUESSES {
            let i = (mix(&mut rng) % (n - b) as u64) as usize;
            let (p0, p1, p2) = (p64(xyz[i]), p64(xyz[i + a]), p64(xyz[i + b]));
            if found.iter().any(|f| f.height(p0).abs() < tol) {
                continue; // on a surface already found
            }
            let nrm = m3::cross(m3::sub(p1, p0), m3::sub(p2, p0));
            let len = m3::norm(nrm);
            if len < 1e-12 {
                continue;
            }
            let nrm = m3::scale(nrm, 1.0 / len);
            let mut g = Plane { n: nrm, d: -m3::dot(nrm, p0), count: 0 };
            g.count = rest.iter().filter(|p| g.height(**p).abs() < tol).count();
            if best.map_or(true, |b| g.count > b.count) {
                best = Some(g);
            }
        }
        // Three near points give a rough normal: settle it on what it gathers.
        let Some(mut plane) = best else { break };
        for wide in [2.0, 1.0, 1.0] {
            match refit(&rest, &plane, tol * wide) {
                Some(p) => plane = p,
                None => break,
            }
        }
        if (plane.count as f64) < SHARE * sample.len() as f64 {
            break;
        }
        rest.retain(|p| plane.height(*p).abs() >= tol);
        found.push(plane);
    }
    found
}

/// `r` turns the scene so that the cameras' idea of up is +Y. The answer
/// does the same with the ground's idea of up where there is ground to see,
/// and then turns about +Y until the walls face the axes. `measured`: `r`
/// is no guess (a drone's flight plane), so the ground has no say in it.
pub fn level(xyz: &[[f32; 3]], r: M3, measured: bool) -> M3 {
    if xyz.len() < 100 {
        return r;
    }
    let stride = xyz.len().div_ceil(SAMPLE);
    let sample: Vec<V3> = xyz.iter().step_by(stride).map(|p| p64(*p)).collect();
    let tol = THICK * extent(&sample);
    if !(tol > 0.0) {
        return r;
    }
    let found = planes(xyz, &sample, tol);
    let prior = m3::mulv(&m3::transpose(&r), UP);

    // The ground: flat, facing up, large, and with the scene on top of it
    // rather than under it, which is what tells a floor from a ceiling.
    let mut ground: Option<(usize, Plane, f64)> = None;
    if !measured {
        for (i, f) in found.iter().enumerate() {
            let mut p = *f;
            if m3::dot(p.n, prior) < 0.0 {
                p = Plane { n: m3::scale(p.n, -1.0), d: -p.d, count: p.count };
            }
            if m3::dot(p.n, prior) < TILT.to_radians().cos() {
                continue;
            }
            let Some(score) = as_ground(&Flat::of(&p, &sample, tol)) else { continue };
            if ground.map_or(true, |g| score > g.2) {
                ground = Some((i, p, score));
            }
        }
    }
    let (skip, up) = match ground {
        Some((i, p, _)) => {
            let tilt = m3::dot(p.n, prior).clamp(-1.0, 1.0).acos().to_degrees();
            say(&format!(
                "  levelled on the ground: {tilt:.1} deg from the cameras' up ({:.0} percent of the points lie on it)",
                100.0 * p.count as f64 / sample.len() as f64
            ));
            (Some(i), p.n)
        }
        None => {
            if !measured {
                say(&format!("  no ground to level on within {TILT:.0} deg of the cameras' up: theirs stands"));
            }
            (None, prior)
        }
    };
    let turned = if skip.is_some() { m3::rodrigues(up, UP) } else { r };

    // The walls: whatever stands upright, folded by quarter turns so that the
    // four sides of a room or a building vote for one heading.
    let (mut sx, mut sy, mut weight) = (0.0, 0.0, 0.0);
    let least = VOTERS.1 * sample.len() as f64;
    for (i, f) in found.iter().enumerate().take(VOTERS.0).take_while(|(_, f)| f.count as f64 >= least) {
        let v = m3::mulv(&turned, f.n);
        if Some(i) == skip || v[1].abs() > WALL {
            continue;
        }
        let a = 4.0 * v[2].atan2(v[0]);
        let w = f.count as f64;
        (sx, sy, weight) = (sx + w * a.cos(), sy + w * a.sin(), weight + w);
    }
    let agree = if weight > 0.0 { sx.hypot(sy) / weight } else { 0.0 };
    if weight < WALLS.0 * sample.len() as f64 || agree < WALLS.1 {
        return turned;
    }
    let h = sy.atan2(sx) / 4.0;
    say(&format!("  turned {:.1} deg about up so the walls face the axes", h.to_degrees()));
    let (s, c) = h.sin_cos();
    m3::mul(&[[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], &turned)
}

/// `vloopmap up <output folder> [cloud.ply]`: find up again for a finished
/// run, from its scene.ply and poses.json, and say how. With a second path
/// the upright cloud goes there; the folder itself is not touched.
pub fn again(dir: &std::path::Path, to: Option<&std::path::Path>) -> Result<(), String> {
    use crate::util::Json;
    let read = |name: &str| std::fs::read(dir.join(name)).map_err(|e| format!("cannot read {}: {e}", dir.join(name).display()));
    let poses = crate::util::json(&read("poses.json")?)?;
    let Some(Json::Arr(frames)) = poses.get("frames") else { return Err("poses.json has no frames".into()) };
    let floats = |j: Option<&Json>| match j {
        Some(Json::Arr(a)) => a.iter().map(|v| if let Json::Num(n) = v { *n } else { f64::NAN }).collect::<Vec<f64>>(),
        _ => Vec::new(),
    };
    let mut cams = Vec::new();
    for f in frames {
        let (m, k) = (floats(f.get("extrinsics_c2w")), floats(f.get("intrinsics")));
        if m.len() != 16 || k.len() != 9 {
            return Err("poses.json: a frame without a 4x4 pose and 3x3 intrinsics".into());
        }
        let d = floats(f.get("distortion"));
        let dist = if d.len() == 2 { [d[0], d[1]] } else { [0.0; 2] };
        cams.push(crate::out::Camera { c2w: m.try_into().unwrap(), k: k.try_into().unwrap(), dist });
    }
    let ply = read("scene.ply")?;
    let end = ply.windows(11).position(|w| w == b"end_header\n").ok_or("scene.ply has no header")? + 11;
    let head = String::from_utf8_lossy(&ply[..end]);
    let count: usize = head.lines().find_map(|l| l.strip_prefix("element vertex ")).and_then(|n| n.trim().parse().ok()).ok_or("scene.ply does not say how many points it has")?;
    let rows = ply[end..].chunks_exact(15);
    if rows.len() != count {
        return Err(format!("scene.ply says {count} points and holds {}", rows.len()));
    }
    let f = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let (mut xyz, mut rgb) = (Vec::with_capacity(count), Vec::with_capacity(count));
    for r in rows {
        xyz.push([f(&r[0..4]), f(&r[4..8]), f(&r[8..12])]);
        rgb.push([r[12], r[13], r[14]]);
    }
    drop(ply);
    say(&format!("{count} points, {} cameras", cams.len()));
    let (r, measured) = crate::post::upright_rotation(&xyz, &cams)?;
    let r = level(&xyz, r, measured);
    let up = m3::mulv(&m3::transpose(&r), UP);
    say(&format!("up is [{:.3}, {:.3}, {:.3}] in the scene's own axes", up[0], up[1], up[2]));
    if let Some(to) = to {
        crate::export::ply(to, &crate::export::Pts { xyz: &xyz, rgb: &rgb, r })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s(p: V3) -> [f32; 3] {
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }

    /// A room: a floor, and two walls at right angles, with the floor tilted
    /// `tilt` degrees from +Y about the x axis and the walls turned `yaw`.
    fn room(tilt: f64, yaw: f64) -> Vec<[f32; 3]> {
        let (st, ct) = tilt.to_radians().sin_cos();
        let (sy, cy) = yaw.to_radians().sin_cos();
        // First about +Y by yaw, then about +X by tilt.
        let place = |p: V3| {
            let q = [cy * p[0] + sy * p[2], p[1], -sy * p[0] + cy * p[2]];
            f32s([q[0], ct * q[1] - st * q[2], st * q[1] + ct * q[2]])
        };
        let mut pts = Vec::new();
        for i in 0..60 {
            for j in 0..60 {
                let (u, v) = (i as f64 / 30.0 - 1.0, j as f64 / 30.0 - 1.0);
                pts.push(place([u, 0.0, v])); // floor
            }
        }
        for wall in 0..2 {
            for i in 0..60 {
                for j in 0..25 {
                    let (u, h) = (i as f64 / 30.0 - 1.0, j as f64 / 25.0);
                    pts.push(place(if wall == 0 { [u, h, 1.0] } else { [1.0, h, u] }));
                }
            }
        }
        pts
    }

    #[test]
    fn a_tilted_floor_is_levelled_and_its_walls_squared() {
        let pts = room(6.0, 20.0);
        let r = level(&pts, m3::IDENT, false);
        // The floor's normal in the scene, and where the answer puts it.
        let (st, ct) = 6.0f64.to_radians().sin_cos();
        let up = m3::mulv(&r, [0.0, ct, st]);
        assert!(up[1] > 0.99999, "floor normal lands on {up:?}");
        // A wall's normal lands on an axis.
        let (sy, cy) = 20.0f64.to_radians().sin_cos();
        let wall = m3::mulv(&r, [sy, -st * cy, ct * cy]);
        let on_axis = wall[0].abs().max(wall[2].abs());
        assert!(on_axis > 0.9999 && wall[1].abs() < 1e-3, "wall normal lands on {wall:?}");
    }

    #[test]
    fn a_slope_too_steep_to_be_the_ground_is_left_alone() {
        let pts = room(40.0, 0.0);
        let r = level(&pts, m3::IDENT, false);
        // Not levelled: what was +Y is still +Y (the walls may have turned it about +Y only).
        assert!(m3::mulv(&r, UP)[1] > 0.99999);
    }

    #[test]
    fn a_measured_up_is_kept_and_only_the_heading_changes() {
        let pts = room(6.0, 20.0);
        let r = level(&pts, m3::IDENT, true);
        assert!(m3::mulv(&r, UP)[1] > 0.99999);
    }

    #[test]
    fn a_ceiling_is_not_a_floor() {
        // The same room upside down: the flat surface faces up but the scene hangs under it.
        let pts: Vec<[f32; 3]> = room(0.0, 0.0).iter().map(|p| [p[0], -p[1], p[2]]).collect();
        // Tilt the guess a little so that levelling would show.
        let guess = m3::rodrigues(m3::scale([0.0, 1.0, 0.1], 1.0 / m3::norm([0.0, 1.0, 0.1])), UP);
        let r = level(&pts, guess, false);
        assert!(m3::angle_deg(&m3::mul(&r, &m3::transpose(&guess))) < 46.0);
        assert!((m3::mulv(&r, m3::mulv(&m3::transpose(&guess), UP))[1] - 1.0).abs() < 1e-9, "the guess's up stands");
    }

    /// Even noise in -1..1.
    fn noise(rng: &mut u64) -> f64 {
        mix(rng) as f64 / u64::MAX as f64 * 2.0 - 1.0
    }

    /// A room as photographed from its desk: the floor far off and in few
    /// pixels, the desk near, in more of them, strewn with paper and `lean`
    /// degrees off level for it, and more walls, shelves' backs and cupboard
    /// sides than floor. `shake` moves every point a little, as another
    /// card's arithmetic does. The floor is level.
    fn study(lean: f64, shake: u64) -> Vec<[f32; 3]> {
        let mut rng = shake;
        let mut pts: Vec<V3> = Vec::new();
        let mut sheet = |w: usize, h: usize, at: &mut dyn FnMut(f64, f64) -> V3| {
            for j in 0..h {
                for i in 0..w {
                    pts.push(at(i as f64 / w as f64, j as f64 / h as f64));
                }
            }
        };
        sheet(50, 50, &mut |u, v| [2.0 * u - 1.0, -1.0, 2.0 * v - 1.0]);
        let slope = lean.to_radians().tan();
        let mut paper = 7u64;
        sheet(80, 80, &mut |u, v| {
            let x = 0.9 * u - 0.9;
            [x, -0.2 + slope * x + 0.02 * noise(&mut paper), 0.45 + 0.5 * v]
        });
        // Walls all round, and uprights between them, each with more points than the floor.
        for k in 0..4 {
            let z = 1.0 - 0.17 * k as f64;
            sheet(64, 50, &mut |u, v| [2.0 * u - 1.0, 3.0 * v - 1.0, z]);
            sheet(64, 50, &mut |u, v| [1.0 - 0.23 * k as f64, 3.0 * v - 1.0, 2.0 * u - 1.0]);
        }
        pts.iter().map(|p| f32s([0, 1, 2].map(|k| p[k] + 0.002 * noise(&mut rng)))).collect()
    }

    #[test]
    fn a_small_floor_wins_over_a_desk_with_more_points_on_it() {
        for shake in 1..=6 {
            let up = m3::mulv(&m3::transpose(&level(&study(5.0, shake), m3::IDENT, false)), UP);
            let off = up[1].clamp(-1.0, 1.0).acos().to_degrees();
            assert!(off < 0.3, "shaken {shake}: up is {off:.2} deg from the floor's, {up:?}");
        }
    }

    #[test]
    fn a_heap_with_no_floor_in_sight_leaves_up_to_the_cameras() {
        // Points all through a box: any plane through it has its share of them, and none is a surface.
        for shake in 1..=6 {
            let mut rng = shake;
            let heap: Vec<[f32; 3]> = (0..40_000).map(|_| f32s([noise(&mut rng), 0.5 * noise(&mut rng), noise(&mut rng)])).collect();
            let up = m3::mulv(&level(&heap, m3::IDENT, false), UP);
            assert!(up[1] > 0.99999, "shaken {shake}: up went to {up:?}");
        }
    }

    #[test]
    fn a_plane_is_measured_by_the_ground_it_covers() {
        let flat = Plane { n: UP, d: 0.0, count: 0 };
        let sheet = |n: usize, thick: f64| -> Vec<V3> {
            let mut rng = 3u64;
            (0..n * n).map(|i| [(i % n) as f64 / n as f64, thick * noise(&mut rng), (i / n) as f64 / n as f64]).collect()
        };
        // The same square metre near the camera and far from it: 16 times the points, one area.
        let (near, far) = (Flat::of(&flat, &sheet(200, 0.0), 0.02), Flat::of(&flat, &sheet(50, 0.0), 0.02));
        assert!((100..=125).contains(&near.area) && near.area.abs_diff(far.area) <= 5, "{} and {} squares", near.area, far.area);
        // A surface is thin. A plane through the middle of a heap holds a third of what is near it.
        let heap = Flat::of(&flat, &sheet(200, 0.5), 0.02);
        assert!(near.thin > 0.99 && (heap.thin - 1.0 / 3.0).abs() < 0.05, "{} {}", near.thin, heap.thin);
        assert!((heap.on_top - 0.5).abs() < 0.02, "{}", heap.on_top);
    }
}
