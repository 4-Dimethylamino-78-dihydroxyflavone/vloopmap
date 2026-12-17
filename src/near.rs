//! The sibling tools a run uses when they are there. vfold picks the views
//! of a folder too large to work whole, vsky finds the sky, vppisp evens out
//! exposure and colour. None is needed: without them a run is the model
//! alone. Each is looked for as vdvlt looks: where its environment variable
//! says (VFOLD, VSKY, VPPISP), beside vloopmap and up to four folders above
//! it (the file itself, or a checkout's target/release), then on PATH.

use crate::img::Survey;
use crate::out::Camera;
use crate::util::say;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub fn find(name: &str) -> Result<Option<PathBuf>, String> {
    let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    let var = name.to_ascii_uppercase();
    if let Some(v) = std::env::var_os(&var).filter(|v| !v.is_empty()) {
        let p = PathBuf::from(v);
        // A path that was given and is not there is an error, never quietly replaced.
        return if p.is_file() { Ok(Some(p)) } else { Err(format!("{var} is set to {}, which does not exist", p.display())) };
    }
    let exe = std::env::current_exe().ok();
    for r in exe.as_deref().and_then(Path::parent).into_iter().flat_map(|d| d.ancestors().take(5)) {
        for c in [r.join(&file), r.join(name).join(&file), r.join(name).join("target").join("release").join(&file)] {
            if c.is_file() {
                return Ok(Some(c));
            }
        }
    }
    Ok(std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(&file)).find(|p| p.is_file())))
}

/// What `--sky` and its like ask for: Some(true) needs the tool, Some(false)
/// leaves it out, None takes it when it is there.
pub fn want(name: &str, asked: Option<bool>) -> Result<Option<PathBuf>, String> {
    if asked == Some(false) {
        return Ok(None);
    }
    let found = find(name)?;
    if found.is_none() && asked == Some(true) {
        return Err(format!("{name} was asked for and is not beside vloopmap, in a checkout next to it, or on PATH ({} names it)", name.to_ascii_uppercase()));
    }
    Ok(found)
}

/// Run a sibling to its end and say how long it took. What it prints goes
/// to our stderr: stdout carries the answer of this run and nothing else.
pub fn run(what: &str, program: &Path, args: &[OsString]) -> Result<(), String> {
    let quote = |a: &std::ffi::OsStr| {
        let s = a.to_string_lossy();
        // Quote anything a shell could read as more than one plain word.
        if !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "_-./:\\=,+".contains(c)) {
            s.into_owned()
        } else {
            format!("\"{s}\"")
        }
    };
    let line = std::iter::once(program.as_os_str()).chain(args.iter().map(OsString::as_os_str)).map(quote).collect::<Vec<_>>().join(" ");
    say(what);
    say(&format!("$ {line}"));
    let t0 = std::time::Instant::now();
    let status = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(std::io::stderr())
        .status()
        .map_err(|e| format!("could not start {}: {e}", program.display()))?;
    // A progress line may have left the cursor mid-line.
    eprintln!();
    if !status.success() {
        return Err(format!("exit code {}", status.code().map_or("none (killed)".into(), |c| c.to_string())));
    }
    say(&format!("{} s", t0.elapsed().as_secs()));
    Ok(())
}

/// The file a sibling wrote for the photo `p` into `dir`: same stem, its own extension.
pub fn twin(dir: &Path, p: &Path, ext: &str) -> PathBuf {
    dir.join(p.file_stem().unwrap_or_default()).with_extension(ext)
}

/// Whether every photo has a file stem of its own, which is how the siblings name what they write.
pub fn stems_differ(paths: &[PathBuf]) -> bool {
    let mut seen = std::collections::HashSet::new();
    paths.iter().all(|p| seen.insert(p.file_stem().map(|s| s.to_string_lossy().to_lowercase())))
}

fn lines(paths: &[PathBuf]) -> String {
    paths.iter().map(|p| format!("{}\n", p.display())).collect()
}

fn os(a: impl Into<OsString>) -> OsString {
    a.into()
}

/// The `keep` views of the folder `dir` that cover it best, as vfold picks them.
pub fn fold(vfold: &Path, dir: &Path, all: &[PathBuf], keep: usize, most: Option<usize>, work: &Path) -> Result<Vec<PathBuf>, String> {
    let list = work.join("fold.txt");
    // vfold decodes every photo it chooses from, and reads folders only. Past
    // `most`, it is shown every n-th photo under a numbered link: an even
    // thinning loses little that a pick of `keep` from thousands would keep.
    let thin = work.join("thin");
    let step = most.map_or(1, |m| all.len().div_ceil(m.max(keep)));
    let mut from = dir;
    if step > 1 {
        let _ = std::fs::remove_dir_all(&thin);
        std::fs::create_dir_all(&thin).map_err(|e| format!("cannot make {}: {e}", thin.display()))?;
        let link = |(i, p): (usize, &PathBuf)| {
            let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            std::fs::hard_link(p, thin.join(format!("{i:06}.{ext}")))
        };
        match all.iter().enumerate().step_by(step).try_for_each(link) {
            Ok(()) => {
                say(&format!("{} photos are more than vfold reads inside the time: it chooses from every {step}. of them (--minutes 0 shows it all)", all.len()));
                from = &thin;
            }
            // Links do not cross drives. Copying thousands of photos would cost more than it saves.
            Err(_) => say(&format!("{} photos: vfold reads them all, which takes a while (the output folder is on another drive, so they could not be thinned by links)", all.len())),
        }
    }
    run(&format!("choosing the {keep} views that cover the set (vfold)"), vfold, &[os(from), os("-k"), os(keep.to_string()), os("--out"), os(&list)])?;
    let mut picked = crate::frames::from_list(&list)?;
    if from == thin.as_path() {
        // Back from the links to the photos they stand for.
        let index = |p: &PathBuf| p.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse::<usize>().ok()).and_then(|i| all.get(i));
        picked = picked.iter().map(|p| index(p).cloned().ok_or_else(|| format!("it named {}, which it was not given", p.display()))).collect::<Result<_, _>>()?;
        let _ = std::fs::remove_dir_all(&thin);
    }
    if picked.len() < 2 {
        return Err(format!("it kept {} photo(s)", picked.len()));
    }
    Ok(picked)
}

/// Which pixels of every working frame are sky, by vsky's masks; None when
/// the photos have no sky to speak of. A mask is the photo's size, upright,
/// white where there is something: it comes in through the loader the photo
/// comes in through, so the two cannot disagree about a crop or a turn.
pub fn sky(vsky: &Path, paths: &[PathBuf], sv: &Survey, long: usize, work: &Path) -> Result<Option<Vec<Vec<bool>>>, String> {
    if !stems_differ(paths) {
        return Err("two photos have the same file name, and it names its masks by them".into());
    }
    let (list, dir) = (work.join("frames.txt"), work.join("masks"));
    crate::fsx::write_text(&list, &lines(paths))?;
    run("finding the sky (vsky)", vsky, &[os(&list), os("--masks"), os(&dir)])?;
    let masks: Vec<PathBuf> = paths.iter().map(|p| twin(&dir, p, "png")).collect();
    if crate::img::survey(&masks, false)?.sizes != sv.sizes {
        return Err("its masks are not the size of the photos".into());
    }
    let (_, _, frames) = crate::img::load_all(&masks, sv, long)?;
    let sky: Vec<Vec<bool>> = frames.iter().map(|f| f.chunks_exact(3).map(|p| p[0] < 128).collect()).collect();
    let (n, all) = (sky.iter().flatten().filter(|s| **s).count(), sky.iter().map(Vec::len).sum::<usize>());
    // Under half a percent is a window or a puddle taken for sky as often as it is sky.
    if n * 200 < all {
        say("no sky to speak of in these photos");
        return Ok(None);
    }
    say(&format!("{:.0} percent of the photos is sky: it stays out of the points", 100.0 * n as f64 / all as f64));
    Ok(Some(sky))
}

/// The cameras as vppisp reads them. vppisp places a point in a photo the way
/// DVLT lays its frames out: the long side scaled to `size`, cut to a multiple
/// of 14, centred in a frame as large as the largest of the set. vloopmap's
/// cameras are each for the photo's own working frame, which may be a cut or
/// a quarter-turned one. The intrinsics here make vppisp's arithmetic land on
/// the pixel vloopmap's lands on.
pub fn for_vppisp(cams: &[Camera], sv: &Survey, dims: &[(usize, usize)], size: usize) -> Vec<Camera> {
    const PATCH: u32 = 14;
    let laid: Vec<[u32; 4]> = sv
        .sizes
        .iter()
        .map(|&(w, h)| {
            let s = size as f32 / w.max(h) as f32;
            let (nw, nh) = ((w as f32 * s).round() as u32, (h as f32 * s).round() as u32);
            [nw, nh, nw / PATCH * PATCH, nh / PATCH * PATCH]
        })
        .collect();
    let (bw, bh) = (laid.iter().map(|g| g[2]).max().unwrap_or(0), laid.iter().map(|g| g[3]).max().unwrap_or(0));
    let mut out = cams.to_vec();
    for (i, c) in out.iter_mut().enumerate() {
        let ([nw, nh, cw, ch], (sw, sh), cut, (h, w)) = (laid[i], sv.sizes[i], sv.crops[i], dims[i]);
        // vppisp: source pixel / source size = (frame pixel + off) / (nw, nh).
        let off = [((nw - cw) / 2) as f64 - ((bw - cw) / 2) as f64, ((nh - ch) / 2) as f64 - ((bh - ch) / 2) as f64];
        // vloopmap: source pixel / source size = a * working pixel + b.
        let (ax, bx) = (cut.w as f64 / (w as f64 * sw as f64), cut.x0 as f64 / sw as f64);
        let (ay, by) = (cut.h as f64 / (h as f64 * sh as f64), cut.y0 as f64 / sh as f64);
        let k = c.k;
        c.k[0] = k[0] * ax * nw as f64;
        c.k[2] = (k[2] * ax + bx) * nw as f64 - off[0];
        c.k[4] = k[4] * ay * nh as f64;
        c.k[5] = (k[5] * ay + by) * nh as f64 - off[1];
    }
    out
}

/// What `even` needs to know of a run.
pub struct Run<'a> {
    pub paths: &'a [PathBuf],
    pub sv: &'a Survey,
    pub cams: &'a [Camera],
    /// Each frame's working height and width.
    pub dims: &'a [(usize, usize)],
    /// The long side of the working frame.
    pub long: usize,
    /// The output folder, scene.ply in it.
    pub out: &'a Path,
    pub work: &'a Path,
}

/// The photos with exposure and colour evened out by vppisp, fitted on this
/// run's cameras and points; None when the photos were all exposed alike and
/// `insist` does not ask for it regardless.
pub fn even(vppisp: &Path, r: &Run, insist: bool) -> Result<Option<Vec<PathBuf>>, String> {
    if !stems_differ(r.paths) {
        return Err("two photos have the same file name, and it names its photos by them".into());
    }
    let ev: Vec<Option<f32>> = r.paths.iter().map(|p| crate::exif::exposure(p)).collect();
    let (lo, hi) = ev.iter().flatten().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
    if !insist && ev.iter().all(Option::is_some) && hi - lo < 0.05 {
        say("every photo was exposed alike: nothing for vppisp to even out (--ppisp does it anyway)");
        return Ok(None);
    }
    // vppisp reads poses.json and scene.ply from one folder: the cameras its way, the cloud as it is.
    let (recon, list, dir) = (r.work.join("recon"), r.work.join("frames.txt"), r.work.join("ppisp"));
    std::fs::create_dir_all(&recon).map_err(|e| format!("cannot make {}: {e}", recon.display()))?;
    crate::fsx::write_text(&list, &lines(r.paths))?;
    crate::out::write_poses(&recon.join("poses.json"), &for_vppisp(r.cams, r.sv, r.dims, r.long))?;
    let (cloud, linked) = (r.out.join("scene.ply"), recon.join("scene.ply"));
    let _ = std::fs::remove_file(&linked);
    if std::fs::hard_link(&cloud, &linked).is_err() {
        std::fs::copy(&cloud, &linked).map_err(|e| format!("cannot copy the cloud to {}: {e}", linked.display()))?;
    }
    run("evening out exposure and colour (vppisp)", vppisp, &[os(&list), os("--recon"), os(&recon), os("--size"), os(r.long.to_string()), os("--out"), os(&dir)])?;
    let fixed: Vec<PathBuf> = r.paths.iter().map(|p| twin(&dir, p, "jpg")).collect();
    match fixed.iter().find(|p| !p.is_file()) {
        Some(p) => Err(format!("it did not write {}", p.display())),
        None => Ok(Some(fixed)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sibling_that_is_not_there_is_an_error_only_when_asked_for() {
        assert_eq!(want("vnosuchtool", Some(false)).unwrap(), None);
        assert_eq!(want("vnosuchtool", None).unwrap(), None);
        assert!(want("vnosuchtool", Some(true)).unwrap_err().contains("asked for"));
    }

    /// vppisp's own arithmetic (its io::geometry and projection), for a set of upright sizes.
    fn vppisp_places(k: &[f64; 9], x: f64, y: f64, sizes: &[(u32, u32)], i: usize, size: usize) -> (f64, f64) {
        let laid: Vec<[u32; 4]> = sizes
            .iter()
            .map(|&(w, h)| {
                let s = size as f32 / w.max(h) as f32;
                let (nw, nh) = ((w as f32 * s).round() as u32, (h as f32 * s).round() as u32);
                [nw, nh, nw / 14 * 14, nh / 14 * 14]
            })
            .collect();
        let (bw, bh) = (laid.iter().map(|g| g[2]).max().unwrap(), laid.iter().map(|g| g[3]).max().unwrap());
        let [nw, nh, cw, ch] = laid[i];
        let off = [((nw - cw) / 2) as f64 - ((bw - cw) / 2) as f64, ((nh - ch) / 2) as f64 - ((bh - ch) / 2) as f64];
        ((k[0] * x + k[2] + off[0]) / nw as f64, (k[4] * y + k[5] + off[1]) / nh as f64)
    }

    #[test]
    fn vppisp_finds_a_point_where_vloopmap_put_it_in_wide_upright_and_cut_photos() {
        use crate::img::Crop;
        // A wide photo, one held upright (worked on the turned grid), and a 16:9 one cut to 3:2.
        let sizes = vec![(6048, 4032), (4032, 6048), (4000, 2250)];
        let crops = vec![Crop { x0: 0, y0: 0, w: 6048, h: 4032 }, Crop { x0: 0, y0: 0, w: 4032, h: 6048 }, Crop { x0: 312, y0: 0, w: 3375, h: 2250 }];
        let sv = Survey { shape: (6048, 4032), sizes: sizes.clone(), crops: crops.clone(), turned: vec![false, true, false], odd: 1 };
        let dims = [(336, 512), (512, 336), (336, 512)];
        let cam = |h: usize, w: usize| Camera { c2w: [0.0; 16], k: [300.0, 0.0, w as f64 / 2.0, 0.0, 310.0, h as f64 / 2.0, 0.0, 0.0, 1.0], dist: [0.0; 2] };
        let cams: Vec<Camera> = dims.iter().map(|d| cam(d.0, d.1)).collect();
        let theirs = for_vppisp(&cams, &sv, &dims, 512);
        for i in 0..3 {
            for (x, y) in [(0.0, 0.0), (0.3, -0.2), (-0.5, 0.4)] {
                // Where vloopmap's camera puts the ray, as a fraction of the upright photo.
                let (h, w) = dims[i];
                let (u, v) = (cams[i].k[0] * x + cams[i].k[2], cams[i].k[4] * y + cams[i].k[5]);
                let mine = ((crops[i].x0 as f64 + u / w as f64 * crops[i].w as f64) / sizes[i].0 as f64, (crops[i].y0 as f64 + v / h as f64 * crops[i].h as f64) / sizes[i].1 as f64);
                let got = vppisp_places(&theirs[i].k, x, y, &sizes, i, 512);
                assert!((got.0 - mine.0).abs() < 1e-9 && (got.1 - mine.1).abs() < 1e-9, "photo {i}: {got:?} against {mine:?}");
            }
        }
        // Left as they were, the wide photo would be read 82 pixels of 341 too high.
        let raw = vppisp_places(&cams[0].k, 0.0, 0.0, &sizes, 0, 512);
        assert!((raw.1 - 0.5).abs() > 0.2, "{raw:?}");
    }

    #[test]
    fn what_a_sibling_writes_is_named_by_stem() {
        let p = [PathBuf::from("a/IMG_1.JPG"), PathBuf::from("b/img_1.png")];
        assert_eq!(twin(Path::new("m"), &p[0], "png"), PathBuf::from("m/IMG_1.png"));
        assert!(!stems_differ(&p));
        assert!(stems_differ(&p[..1]));
    }
}
