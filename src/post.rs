//! After the model: find which way is up, then write the exports.
//! From vdvlt (src/post.rs), fed from memory instead of from scene.ply and
//! poses.json. poses_upright.json is written whenever any export is.

use crate::exif;
use crate::export::{self, Cam, Pts};
use crate::img::Crop;
use crate::fsx;
use crate::m3::{self, M3, V3};
use crate::out::Camera;
use crate::util::{reserve, say};
use std::path::{Path, PathBuf};

/// What the tools around this one read: ply for point-cloud tools, glb to
/// look at, las for GIS, colmap for trainers and COLMAP itself, transforms
/// for camera-aware tools.
pub const FORMATS: [&str; 5] = ["ply", "glb", "las", "colmap", "transforms"];

/// A comma list to the formats it names; "all" is every one, "none" is none.
pub fn parse_formats(list: &str) -> Result<Vec<&'static str>, String> {
    let mut want = Vec::new();
    for f in list.split(',').map(|f| f.trim().to_ascii_lowercase()).filter(|f| !f.is_empty() && f != "none") {
        if f == "all" {
            return Ok(FORMATS.to_vec());
        }
        match FORMATS.iter().find(|k| **k == f) {
            Some(k) if !want.contains(k) => want.push(*k),
            Some(_) => {}
            None => return Err(format!("unknown format: {f} (choose from {}, all, none)", FORMATS.join(", "))),
        }
    }
    Ok(want)
}

pub struct Job<'a> {
    pub out: &'a Path,
    /// The photos the reconstruction ran on, in order.
    pub images: &'a [PathBuf],
    pub formats: &'a [&'static str],
    /// The size the model worked each photo at, width then height: what its
    /// camera's intrinsics refer to.
    pub work: &'a [(u32, u32)],
    /// The part of each photo (upright, full size) the model was shown.
    pub crops: &'a [Crop],
    pub poses: &'a [Camera],
    pub xyz: &'a [[f32; 3]],
    pub rgb: &'a [[u8; 3]],
}

fn col(p: &Camera, c: usize) -> V3 {
    [p.c2w[c], p.c2w[4 + c], p.c2w[8 + c]]
}

fn p64(p: [f32; 3]) -> V3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

fn mean(v: impl Iterator<Item = V3>) -> V3 {
    let (mut s, mut n) = ([0.0; 3], 0usize);
    for x in v {
        s = [s[0] + x[0], s[1] + x[1], s[2] + x[2]];
        n += 1;
    }
    m3::scale(s, 1.0 / n.max(1) as f64)
}

/// numpy's default percentile: linear interpolation between order statistics.
fn percentile(sorted: &[f32], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] as f64 + (sorted[hi] as f64 - sorted[lo] as f64) * (pos - lo as f64)
}

/// Median of the projections of every point onto `u`.
fn median_along(xyz: &[[f32; 3]], u: V3) -> Result<f64, String> {
    let mut v: Vec<f32> = Vec::new();
    reserve(&mut v, xyz.len(), "the up-direction estimate")?;
    v.extend(xyz.iter().map(|p| m3::dot(p64(*p), u) as f32));
    let mid = v.len() / 2;
    let (below, m, _) = v.select_nth_unstable_by(mid, f32::total_cmp);
    let m = *m as f64;
    Ok(if xyz.len() % 2 == 0 { (m + below.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64) / 2.0 } else { m })
}

/// The rotation that puts the scene upright (+Y up) as the cameras tell it,
/// and whether that is a measurement (a flight plane) rather than a guess
/// from how the camera was held. level.rs refines a guess on the ground.
///
/// 0. Aerial grid looking straight down: camera positions lie in a plane
///    whose normal agrees with a steady optical axis; that normal is gravity.
/// 1. Otherwise gravity is the direction most orthogonal to every camera's
///    image-right axis, which stays horizontal under any pitch. Its sign
///    comes from the photographer's up (nobody shoots upside down), or, when
///    that goes flat, from where the points lie relative to the cameras.
///    When every right axis is the same (one photo, or a camera that never
///    turned), that direction is not unique and the photographer's up is it.
/// 2. When the right axes are not horizontal (roll-heavy capture): fit a
///    ground plane to the lowest points.
pub fn upright_rotation(xyz: &[[f32; 3]], poses: &[Camera]) -> Result<(M3, bool), String> {
    const UP: V3 = [0.0, 1.0, 0.0];
    let cam_pos: Vec<V3> = poses.iter().map(|p| col(p, 3)).collect();

    // 0. Nadir grid.
    let centre = mean(cam_pos.iter().copied());
    let (vals, vecs) = m3::eig_sym(m3::gram(cam_pos.iter().map(|p| m3::sub(*p, centre))));
    let sv = [vals[2].max(0.0).sqrt(), vals[1].max(0.0).sqrt(), vals[0].max(0.0).sqrt()];
    let mut normal = vecs[0];
    let mz = mean(poses.iter().map(|p| col(p, 2)));
    let mzn = m3::norm(mz);
    if sv[1] > 0.5 * sv[0] && sv[2] < 0.25 * sv[1] && mzn > 0.6 && m3::dot(normal, m3::scale(mz, 1.0 / mzn)).abs() > 0.8 {
        let cams = cam_pos.iter().map(|p| m3::dot(*p, normal)).sum::<f64>() / cam_pos.len() as f64;
        if cams < median_along(xyz, normal)? {
            normal = m3::scale(normal, -1.0); // cameras sit above the scene
        }
        let r = m3::rodrigues(normal, UP);
        say(&format!("  aerial grid: up is the camera-plane normal, {:.1} deg (planarity {:.2}/{:.2}, mean optical axis {:.2})", m3::angle_deg(&r), sv[1] / sv[0], sv[2] / sv[1], mzn));
        return Ok((r, true));
    }

    // 1. Null space of the image-right axes.
    let ph_up = m3::scale(mean(poses.iter().map(|p| col(p, 1))), -1.0); // camera Y points down
    let (vals, vecs) = m3::eig_sym(m3::gram(poses.iter().map(|p| col(p, 0))));
    if vals[1] < 1e-9 * vals[2] && m3::norm(ph_up) > 0.5 {
        let r = m3::rodrigues(m3::scale(ph_up, 1.0 / m3::norm(ph_up)), UP);
        say(&format!("  the camera never turned: up is the photos' own up, {:.1} deg", m3::angle_deg(&r)));
        return Ok((r, false));
    }
    let mut up = vecs[0];
    let resid = poses.iter().map(|p| m3::dot(col(p, 0), up).abs()).sum::<f64>() / poses.len() as f64;
    if resid < 0.25 {
        let frac_above = |u: V3| {
            let cams = cam_pos.iter().map(|p| m3::dot(*p, u)).sum::<f64>() / cam_pos.len() as f64;
            xyz.iter().filter(|p| m3::dot(p64(**p), u) > cams).count() as f64 / xyz.len() as f64
        };
        let d = m3::dot(up, ph_up);
        if d.abs() > 0.2 {
            if d < 0.0 {
                up = m3::scale(up, -1.0);
            }
        } else if frac_above(up) > 0.5 {
            up = m3::scale(up, -1.0);
        }
        let r = m3::rodrigues(up, UP);
        say(&format!("  up from the camera right-axes: {:.1} deg, residual {resid:.2}, points above cameras {:.2}, up=[{:.2},{:.2},{:.2}]", m3::angle_deg(&r), frac_above(up), up[0], up[1], up[2]));
        return Ok((r, false));
    }

    // 2. Ground plane.
    say(&format!("  camera right-axes are not horizontal (residual {resid:.2}): fitting a ground plane"));
    let mut ys: Vec<f32> = Vec::new();
    reserve(&mut ys, xyz.len(), "the ground-plane fit")?;
    ys.extend(xyz.iter().map(|p| p[1]));
    ys.sort_unstable_by(f32::total_cmp);
    let thresh = percentile(&ys, 15.0);
    drop(ys);
    let ground: Vec<V3> = xyz.iter().filter(|p| (p[1] as f64) < thresh).map(|p| p64(*p)).collect();
    if ground.len() < 100 {
        say("  warning: too few ground points; the scene is left as it is");
        return Ok((m3::IDENT, false));
    }
    let g_mean = mean(ground.iter().copied());
    let mut dev: Vec<f32> = ground.iter().map(|p| (p[1] - g_mean[1]).abs() as f32).collect();
    dev.sort_unstable_by(f32::total_cmp);
    let tol = (percentile(&dev, 75.0) * 0.4).max(0.005);
    drop(dev);

    // Scoring every candidate against every low point is quadratic for no
    // gain: a plane that wins on an even 200,000-point sample wins on all.
    let stride = ground.len().div_ceil(200_000);
    let mut rng = 42u64; // fixed seed: the same input gives the same answer
    let mut next = |n: usize| {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    };
    let (mut best, mut best_n) = (None, 0usize);
    for _ in 0..500 {
        let (p0, p1, p2) = (ground[next(ground.len())], ground[next(ground.len())], ground[next(ground.len())]);
        let n = m3::cross(m3::sub(p1, p0), m3::sub(p2, p0));
        let len = m3::norm(n);
        if len < 1e-9 {
            continue;
        }
        let n = m3::scale(n, 1.0 / len);
        let inliers = ground.iter().step_by(stride).filter(|g| m3::dot(m3::sub(**g, p0), n).abs() < tol).count();
        if inliers > best_n {
            (best, best_n) = (Some(n), inliers);
        }
    }
    let Some(mut normal) = best else {
        return Ok((m3::IDENT, false));
    };
    let inliers: Vec<V3> = ground.iter().filter(|g| m3::dot(m3::sub(**g, g_mean), normal).abs() < tol).copied().collect();
    if inliers.len() >= 3 {
        let c = mean(inliers.iter().copied());
        normal = m3::eig_sym(m3::gram(inliers.iter().map(|p| m3::sub(*p, c)))).1[0];
    }
    if normal[1] < 0.0 {
        normal = m3::scale(normal, -1.0);
    }
    let mut r = m3::rodrigues(normal, UP);
    // Cameras belong above the ground.
    if cam_pos.iter().map(|p| m3::mulv(&r, *p)[1]).sum::<f64>() < 0.0 {
        r = m3::mul(&[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], &r);
    }
    say(&format!("  ground plane: {:.1} deg ({} of {} sampled low points agree)", m3::angle_deg(&r), best_n, ground.len().div_ceil(stride)));
    Ok((r, false))
}

fn rotate_pose(p: &Camera, r: &M3) -> Camera {
    let mut c2w = p.c2w;
    for c in 0..4 {
        let v = m3::mulv(r, [p.c2w[c], p.c2w[4 + c], p.c2w[8 + c]]);
        (c2w[c], c2w[4 + c], c2w[8 + c]) = (v[0], v[1], v[2]);
    }
    Camera { c2w, k: p.k, dist: p.dist }
}

/// A camera for a trainer, in the pixel frame of the file as stored.
///
/// A photo stored rotated (EXIF orientation 3, 6 or 8) was reconstructed
/// upright. Rather than re-encode its pixels, the camera is rolled about its
/// optical axis to match the stored pixels: the same camera, exactly, with
/// no generation loss. `up` is the photo's upright size and `part` the piece
/// of it the model was shown at the working size `work`, which is what the
/// pose's intrinsics refer to.
fn cam(name: String, p: &Camera, orientation: u8, up: (u32, u32), part: Crop, work: (u32, u32)) -> Cam {
    let (sx, sy) = (part.w as f64 / work.0 as f64, part.h as f64 / work.1 as f64);
    let (fx, fy, cx, cy) = (p.k[0] * sx, p.k[4] * sy, p.k[2] * sx + part.x0 as f64, p.k[5] * sy + part.y0 as f64);
    let (w, h) = (up.0 as f64, up.1 as f64);
    let (x, y) = (col(p, 0), col(p, 1));
    let neg = |v: V3| m3::scale(v, -1.0);
    // (new X axis, new Y axis, fx, fy, cx, cy, width, height)
    let (nx, ny, fx, fy, cx, cy, w, h) = match orientation {
        3 => (neg(x), neg(y), fx, fy, w - cx, h - cy, w, h),
        6 => (y, neg(x), fy, fx, cy, w - cx, h, w),
        8 => (neg(y), x, fy, fx, h - cy, cx, h, w),
        _ => (x, y, fx, fy, cx, cy, w, h),
    };
    let mut c2w = p.c2w;
    for r in 0..3 {
        c2w[r * 4] = nx[r];
        c2w[r * 4 + 1] = ny[r];
    }
    // Radial distortion is the same whichever way the photo is held.
    Cam { name, c2w, fx, fy, cx, cy, w: w as u32, h: h as u32, k1: p.dist[0], k2: p.dist[1] }
}

fn mtime_secs(m: &std::fs::Metadata) -> Option<u64> {
    m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_secs())
}

/// Fill colmap/images with the photos under their positional names.
fn copy_images(dir: &Path, images: &[PathBuf], infos: &[exif::Info], cams: &[Cam]) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let (mut copied, mut rolled) = (0, 0);
    for ((src, info), cam) in images.iter().zip(infos).zip(cams) {
        let dst = dir.join(&cam.name);
        let sm = std::fs::metadata(src).map_err(|e| format!("{}: {e}", src.display()))?;
        // rsync's quick check. A rerun whose photos changed must not keep
        // old pixels under new poses.
        let same = info.orientation == 1
            && std::fs::metadata(&dst).map(|dm| dm.len() == sm.len() && mtime_secs(&dm) == mtime_secs(&sm)).unwrap_or(false);
        if same {
            continue;
        }
        std::fs::copy(src, &dst).map_err(|e| format!("cannot copy {} to {}: {}", src.display(), dst.display(), fsx::explain(&e)))?;
        copied += 1;
        if info.orientation != 1 {
            exif::clear_orientation(&dst)?;
            rolled += 1;
        } else if let (Ok(f), Ok(t)) = (std::fs::File::options().write(true).open(&dst), sm.modified()) {
            let _ = f.set_modified(t); // so the quick check holds next time
        }
    }
    // A smaller set leaves the previous run's tail behind.
    let mut stale = 0;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with("frame_") && !cams.iter().any(|c| c.name == name) && std::fs::remove_file(e.path()).is_ok() {
                stale += 1;
            }
        }
    }
    say(&format!("         copied {copied} photos to colmap/images ({rolled} stored rotated: camera rolled to match, {stale} stale removed)"));
    Ok(())
}

/// Days since 1970-01-01 to a calendar date (proleptic Gregorian).
fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn year_and_day() -> (u16, u16) {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() / 86_400).unwrap_or(0) as i64;
    let (y, m, d) = civil(days);
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    let before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334][(m - 1) as usize] + i64::from(leap && m > 2);
    (y as u16, (before + d) as u16)
}

fn write_poses_upright(path: &Path, poses: &[Camera], r: &M3) -> Result<(), String> {
    let list = |v: &[f64]| v.iter().map(|x| export::num(*x)).collect::<Vec<_>>().join(", ");
    let mut s = String::from("{\n  \"frames\": [\n");
    for (i, p) in poses.iter().enumerate() {
        s.push_str(&format!(
            "    {{\n      \"extrinsics_c2w\": [{}],\n      \"intrinsics\": [{}]{}\n    }}{}\n",
            list(&p.c2w),
            list(&p.k),
            crate::out::dist_json(p),
            if i + 1 < poses.len() { "," } else { "" }
        ));
    }
    s.push_str(&format!("  ],\n  \"upright_rotation_3x3\": [[{}], [{}], [{}]]\n}}\n", list(&r[0]), list(&r[1]), list(&r[2])));
    fsx::write_text(path, &s)
}

/// Write what `job.formats` names into `job.out`. An error after the files
/// are written means the camera exports could not be: the rest is there.
pub fn run(job: &Job) -> Result<(), String> {
    let out = job.out;
    let mut want = job.formats.to_vec();
    let poses = job.poses;
    let name = |i: usize, ext: &str| format!("frame_{i:05}{ext}");
    let cameras = want.contains(&"colmap") || want.contains(&"transforms");
    // Set when the camera exports cannot be written. The rest still is: a
    // reconstruction is not thrown away over one odd photo.
    let mut no_cameras: Option<String> = None;
    let mut infos: Vec<exif::Info> = Vec::new();
    if cameras {
        for p in job.images {
            infos.push(exif::info(p)?);
        }
        if let Some(i) = infos.iter().position(|i| matches!(i.orientation, 2 | 4 | 5 | 7)) {
            no_cameras = Some(format!(
                "colmap and transforms were not written: {} is stored mirrored (EXIF orientation {}), which no camera pose can describe. Re-save it upright and run again. Everything else was written",
                job.images[i].display(),
                infos[i].orientation
            ));
            want.retain(|f| *f != "colmap" && *f != "transforms");
        }
    }

    let has = |f: &str| want.contains(&f);
    say("finding up");
    let (r_fix, measured) = upright_rotation(job.xyz, poses)?;
    let r_fix = crate::level::level(job.xyz, r_fix, measured);
    let poses_up: Vec<Camera> = poses.iter().map(|p| rotate_pose(p, &r_fix)).collect();
    let mut cams: Vec<Cam> = Vec::new();
    if cameras && no_cameras.is_none() {
        for (i, p) in poses_up.iter().enumerate() {
            let ext = job.images[i].extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            let ext = if ext == "jpeg" { "jpg".to_string() } else { ext };
            cams.push(cam(name(i, &format!(".{ext}")), p, infos[i].orientation, infos[i].upright(), job.crops[i], job.work[i]));
        }
    }

    let raw = Pts { xyz: job.xyz, rgb: job.rgb, r: m3::IDENT };
    let up = Pts { xyz: job.xyz, rgb: job.rgb, r: r_fix };
    let mut written: Vec<(&str, String)> = Vec::new();
    if has("ply") {
        export::ply(&out.join("scene_upright.ply"), &up)?;
        written.push(("scene_upright.ply", "upright point cloud".into()));
    }
    if has("glb") {
        export::glb(&out.join("scene.glb"), &raw)?;
        export::glb(&out.join("scene_upright.glb"), &up)?;
        written.push(("scene.glb", "viewer file, original axes".into()));
        written.push(("scene_upright.glb", "viewer file, Y up".into()));
    }
    if has("las") {
        export::las(&out.join("scene_upright.las"), &up, year_and_day())?;
        written.push(("scene_upright.las", "LAS 1.2, Z up (QGIS, CloudCompare, PDAL)".into()));
    }
    if has("colmap") {
        let sparse = out.join("colmap").join("sparse").join("0");
        std::fs::create_dir_all(&sparse).map_err(|e| format!("cannot create {}: {e}", sparse.display()))?;
        let kept = export::colmap(&sparse, &cams, &up)?;
        written.push(("colmap/sparse/0/", format!("COLMAP text model, {kept} starting points")));
        copy_images(&out.join("colmap").join("images"), job.images, &infos, &cams)?;
        written.push(("colmap/images/", format!("{} source photos", job.images.len())));
    }
    if has("transforms") {
        export::transforms(&out.join("transforms.json"), &cams)?;
        written.push(("transforms.json", "Nerfstudio, instant-ngp, gsplat".into()));
    }
    write_poses_upright(&out.join("poses_upright.json"), &poses_up, &r_fix)?;
    written.push(("poses_upright.json", "upright camera poses".into()));

    for (name, note) in &written {
        say(&format!("  {name:<22} {note}"));
    }
    no_cameras.map_or(Ok(()), Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pose(r: M3, t: V3) -> Camera {
        let mut c2w = [0.0; 16];
        for i in 0..3 {
            for j in 0..3 {
                c2w[i * 4 + j] = r[i][j];
            }
            c2w[i * 4 + 3] = t[i];
        }
        c2w[15] = 1.0;
        Camera { c2w, k: [400.0, 0.0, 256.0, 0.0, 400.0, 168.0, 0.0, 0.0, 1.0], dist: [0.0; 2] }
    }

    /// A camera at `t` looking at `target`, image-right horizontal with
    /// respect to world up `up` (OpenCV axes: Y down, Z forward).
    fn look(t: V3, target: V3, up: V3) -> Camera {
        let z = m3::sub(target, t);
        let z = m3::scale(z, 1.0 / m3::norm(z));
        let x = m3::cross(z, up);
        let x = m3::scale(x, 1.0 / m3::norm(x));
        let y = m3::cross(z, x);
        pose([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]], t)
    }

    fn up_of(r: &M3) -> V3 {
        m3::mulv(&m3::transpose(r), [0.0, 1.0, 0.0])
    }

    /// A basis with `g` as its third direction, and points in it.
    fn frame(g: V3) -> impl Fn(f64, f64, f64) -> V3 {
        let g = m3::scale(g, 1.0 / m3::norm(g));
        let a = m3::cross(g, [1.0, 0.0, 0.0]);
        let a = m3::scale(a, 1.0 / m3::norm(a));
        let c = m3::cross(g, a);
        move |u, v, h| [a[0] * u + c[0] * v + g[0] * h, a[1] * u + c[1] * v + g[1] * h, a[2] * u + c[2] * v + g[2] * h]
    }

    fn f32s(p: V3) -> [f32; 3] {
        [p[0] as f32, p[1] as f32, p[2] as f32]
    }

    #[test]
    fn formats_parse() {
        assert_eq!(parse_formats("glb, PLY,glb").unwrap(), vec!["glb", "ply"]);
        assert_eq!(parse_formats("las,all").unwrap().len(), FORMATS.len());
        assert!(parse_formats("glb,obj").unwrap_err().contains("obj"));
        assert!(parse_formats("").unwrap().is_empty());
        assert!(parse_formats("none").unwrap().is_empty());
    }

    #[test]
    fn an_orbit_in_a_tilted_world_is_set_upright() {
        // The true up is tilted away from +Y; cameras orbit above a ground patch.
        let g = m3::scale([0.3, 0.9, -0.2], 1.0 / m3::norm([0.3, 0.9, -0.2]));
        let on = frame(g);
        let poses: Vec<Camera> = (0..12).map(|i| (i as f64 * 0.5236).sin_cos()).map(|(s, co)| look(on(3.0 * co, 3.0 * s, 1.5), on(0.0, 0.0, 0.0), g)).collect();
        let xyz: Vec<[f32; 3]> = (0..400).map(|i| f32s(on((i % 20) as f64 * 0.1 - 1.0, (i / 20) as f64 * 0.1 - 1.0, 0.0))).collect();
        let r = upright_rotation(&xyz, &poses).unwrap().0;
        assert!(m3::dot(up_of(&r), g) > 0.9999, "up {:?} vs {g:?}", up_of(&r));
    }

    #[test]
    fn an_aerial_grid_uses_the_camera_plane() {
        let g = m3::scale([0.1, 1.0, 0.2], 1.0 / m3::norm([0.1, 1.0, 0.2]));
        let on = frame(g);
        let a = on(1.0, 0.0, 0.0);
        // 4 x 4 grid at height 10, every camera looking straight down.
        let poses: Vec<Camera> = (0..16).map(|i| look(on((i % 4) as f64, (i / 4) as f64, 10.0), on((i % 4) as f64, (i / 4) as f64, 0.0), a)).collect();
        let xyz: Vec<[f32; 3]> = (0..100).map(|i| f32s(on((i % 10) as f64 * 0.4, (i / 10) as f64 * 0.4, 0.0))).collect();
        let r = upright_rotation(&xyz, &poses).unwrap().0;
        assert!(m3::dot(up_of(&r), g) > 0.9999);
    }

    #[test]
    fn one_photo_stands_the_way_it_was_taken() {
        // A single level camera in a tilted world: no second view to compare
        // right axes with, so the photo's own up is the answer.
        let g = m3::scale([0.2, 0.9, 0.4], 1.0 / m3::norm([0.2, 0.9, 0.4]));
        let on = frame(g);
        let poses = vec![look(on(0.0, 0.0, 1.0), on(5.0, 0.0, 1.0), g)];
        let xyz: Vec<[f32; 3]> = (0..100).map(|i| f32s(on(3.0 + (i % 10) as f64 * 0.2, (i / 10) as f64 * 0.2 - 1.0, 0.0))).collect();
        let r = upright_rotation(&xyz, &poses).unwrap().0;
        assert!(m3::dot(up_of(&r), g) > 0.9999, "up {:?} vs {g:?}", up_of(&r));
    }

    #[test]
    fn a_rolled_camera_sees_the_same_world_point_at_the_stored_pixel() {
        // Upright image 300 wide x 400 high; a world point projects to (u, v).
        let p = look([0.0, 0.0, -5.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0]);
        let p = Camera { k: [500.0, 0.0, 150.0, 0.0, 500.0, 200.0, 0.0, 0.0, 1.0], ..p };
        let world = [0.4, -0.7, 0.3];
        let project = |c: &Cam| {
            let m = &c.c2w;
            let d = m3::sub(world, [m[3], m[7], m[11]]);
            let (x, y, z) = (m3::dot([m[0], m[4], m[8]], d), m3::dot([m[1], m[5], m[9]], d), m3::dot([m[2], m[6], m[10]], d));
            (c.fx * x / z + c.cx, c.fy * y / z + c.cy)
        };
        let whole = Crop { x0: 0, y0: 0, w: 300, h: 400 };
        let (u, v) = project(&cam("a".into(), &p, 1, (300, 400), whole, (300, 400)));
        // Where the stored (unrotated) file holds upright pixel (u, v):
        // orientation 6 shows the stored image turned 90 degrees clockwise,
        // 8 anticlockwise, 3 upside down.
        for (o, want, size) in [(6, (v, 300.0 - u), (400, 300)), (8, (400.0 - v, u), (400, 300)), (3, (300.0 - u, 400.0 - v), (300, 400))] {
            let c = cam("a".into(), &p, o, (300, 400), whole, (300, 400));
            let got = project(&c);
            assert!((got.0 - want.0).abs() < 1e-9 && (got.1 - want.1).abs() < 1e-9, "orientation {o}: {got:?} vs {want:?}");
            assert_eq!((c.w, c.h), size);
            // Still a right-handed camera.
            let m = &c.c2w;
            let det = m3::dot(m3::cross([m[0], m[4], m[8]], [m[1], m[5], m[9]]), [m[2], m[6], m[10]]);
            assert!((det - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn intrinsics_scale_from_the_working_size_to_the_photo() {
        // Worked at 512x336, photo is 4000x2625: a pixel at the working
        // centre is a pixel at the photo's centre, focal lengths scale per axis.
        let p = Camera { k: [400.0, 0.0, 256.0, 0.0, 410.0, 168.0, 0.0, 0.0, 1.0], ..pose(m3::IDENT, [0.0; 3]) };
        let c = cam("a".into(), &p, 1, (4000, 2625), Crop { x0: 0, y0: 0, w: 4000, h: 2625 }, (512, 336));
        assert_eq!((c.w, c.h, c.cx, c.cy), (4000, 2625, 2000.0, 1312.5));
        assert!((c.fx - 3125.0).abs() < 1e-9 && (c.fy - 410.0 * 2625.0 / 336.0).abs() < 1e-9);
        // A photo taken upright in that set gave its middle: 2625 x 1723 of 2625 x 4000,
        // starting 1138 rows down. The camera is the whole photo's, its centre where the piece's was.
        let c = cam("a".into(), &p, 1, (2625, 4000), Crop { x0: 0, y0: 1138, w: 2625, h: 1723 }, (512, 336));
        assert_eq!((c.w, c.h, c.cx, c.cy), (2625, 4000, 1312.5, 1138.0 + 861.5));
        assert!((c.fx - 400.0 * 2625.0 / 512.0).abs() < 1e-9);
    }

    #[test]
    fn percentile_and_day_of_year() {
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 50.0), 2.5);
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 15.0), 1.0 + 0.45);
        assert_eq!(percentile(&[7.0], 75.0), 7.0);
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(20_795), (2026, 12, 8));
        let (y, d) = year_and_day();
        assert!(y >= 2026 && (1..=366).contains(&d));
        assert_eq!(median_along(&[[1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [3.0, 0.0, 0.0], [9.0, 0.0, 0.0]], [1.0, 0.0, 0.0]).unwrap(), 4.0);
        assert_eq!(median_along(&[[1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [3.0, 0.0, 0.0]], [1.0, 0.0, 0.0]).unwrap(), 3.0);
    }
}
