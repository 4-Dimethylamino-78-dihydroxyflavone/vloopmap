//! The sibling tools a run uses when they can be had. vfold picks the views
//! of a folder too large to work whole, vsky finds the sky, vppisp evens out
//! exposure and colour, and vmask, only when asked for, finds the people.
//! None is needed: without them a run is the model alone. Each is looked for
//! as vdvlt looks: where its environment variable says (VFOLD, VSKY, VPPISP,
//! VMASK), beside vloopmap and up to four folders above
//! it (the file itself, or a checkout's target/release), then on PATH, then
//! where an earlier run put it. One that is in none of those is fetched from
//! its release when a run would use it (siblings.rs).

use crate::img::Survey;
use crate::out::Camera;
use crate::siblings;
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
    Ok(std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(&file)).find(|p| p.is_file())).or_else(|| siblings::kept(name)))
}

/// What `--sky` and its like ask for: Some(true) needs the tool, Some(false)
/// leaves it out, None takes it when it can be had. One that is nowhere is
/// fetched; a `plan` only says that it would be, and gives the place it would have.
pub fn want(name: &str, asked: Option<bool>, plan: bool) -> Result<Option<PathBuf>, String> {
    if asked == Some(false) {
        return Ok(None);
    }
    if let Some(p) = find(name)? {
        return Ok(Some(p));
    }
    let got = if plan {
        siblings::would(name).map(|(p, what)| {
            say(&format!("a run would first download {what}"));
            p
        })
    } else {
        siblings::fetch(name, false)
    };
    match got {
        Ok(p) => Ok(Some(p)),
        Err(e) if asked == Some(true) => Err(format!("{name} was asked for and is not beside vloopmap, in a checkout next to it, or on PATH ({} names it); {e}", name.to_ascii_uppercase())),
        Err(e) => {
            say(&format!("going on without {name}: {}", e.lines().next().unwrap_or_default()));
            Ok(None)
        }
    }
}

/// Whether the photos' tags say they were all exposed alike, which leaves
/// vppisp nothing to do.
pub fn alike(paths: &[PathBuf]) -> bool {
    let ev: Vec<Option<f32>> = paths.iter().map(|p| crate::exif::exposure(p)).collect();
    let (lo, hi) = ev.iter().flatten().fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(*v), h.max(*v)));
    ev.iter().all(Option::is_some) && hi - lo < 0.05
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
    // The stem whole: one with a dot of its own (a clip cut at 45.785 s)
    // would lose what follows the dot to `with_extension`.
    let mut name = p.file_stem().unwrap_or_default().to_os_string();
    name.push(".");
    name.push(ext);
    dir.join(name)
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

/// The `keep` views of the photos `all` that cover them best, as vfold picks
/// them. `dir` is the folder they are all of, when the input was one folder.
pub fn fold(vfold: &Path, dir: Option<&Path>, all: &[PathBuf], keep: usize, most: Option<usize>, work: &Path) -> Result<Vec<PathBuf>, String> {
    let list = work.join("fold.txt");
    // vfold decodes every photo it chooses from, and reads folders only. Past
    // `most`, it is shown every n-th photo under a numbered link: an even
    // thinning loses little that a pick of `keep` from thousands would keep.
    // Photos that are not one folder's (several inputs, a video's frames
    // among them) are shown to it the same way, every one of them.
    let thin = work.join("thin");
    let step = most.map_or(1, |m| all.len().div_ceil(m.max(keep)));
    let mut from = dir.unwrap_or(&thin);
    if step > 1 || dir.is_none() {
        let _ = std::fs::remove_dir_all(&thin);
        std::fs::create_dir_all(&thin).map_err(|e| format!("cannot make {}: {e}", thin.display()))?;
        let link = |(i, p): (usize, &PathBuf)| {
            let ext = p.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            std::fs::hard_link(p, thin.join(format!("{i:06}.{ext}")))
        };
        match all.iter().enumerate().step_by(step).try_for_each(link) {
            Ok(()) => {
                if step > 1 {
                    say(&format!("{} photos are more than vfold reads inside the time: it chooses from every {step}. of them (--minutes 0 shows it all)", all.len()));
                }
                from = &thin;
            }
            // Links do not cross drives. Copying thousands of photos would cost more than it saves.
            Err(_) if dir.is_some() => say(&format!("{} photos: vfold reads them all, which takes a while (the output folder is on another drive, so they could not be thinned by links)", all.len())),
            Err(_) => return Err("the photos are on another drive than the output folder, so they could not be gathered into one folder for it by links".into()),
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

/// A yes or no for every pixel of every working frame.
pub type Pixels = Vec<Vec<bool>>;

/// The photos a masking sibling is run on, and where it works.
pub struct Photos<'a> {
    pub paths: &'a [PathBuf],
    pub sv: &'a Survey,
    /// The long side of the working frame.
    pub long: usize,
    pub work: &'a Path,
}

/// Which pixels of every working frame a sibling's masks paint black. A mask
/// is the photo's size, upright, white where there is something to keep: it
/// comes in through the loader the photo comes in through, so the two cannot
/// disagree about a crop or a turn.
fn masked(what: &str, tool: &Path, more: &[&str], folder: &str, on: &Photos) -> Result<Pixels, String> {
    let Photos { paths, sv, long, work } = *on;
    // A mask is named by its photo's stem. Two cameras' photos can share
    // those: such a set is shown to the tool under numbered names.
    let numbered = if stems_differ(paths) { None } else { Some(number(paths, &work.join("numbered"))?) };
    let paths = numbered.as_deref().unwrap_or(paths);
    let (list, dir) = (work.join("frames.txt"), work.join(folder));
    crate::fsx::write_text(&list, &lines(paths))?;
    let args: Vec<OsString> = [os(&list), os("--masks"), os(&dir)].into_iter().chain(more.iter().map(os)).collect();
    run(what, tool, &args)?;
    let masks: Vec<PathBuf> = paths.iter().map(|p| twin(&dir, p, "png")).collect();
    if crate::img::survey(&masks, false)?.sizes != sv.sizes {
        return Err("its masks are not the size of the photos".into());
    }
    let (_, _, frames) = crate::img::load_all(&masks, sv, long)?;
    Ok(frames.iter().map(|f| f.chunks_exact(3).map(|p| p[0] < 128).collect()).collect())
}

/// The photos under numbered names in `dir`, in their order: links, or
/// copies where the output is on another drive.
fn number(paths: &[PathBuf], dir: &Path) -> Result<Vec<PathBuf>, String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    let put = |(i, p): (usize, &PathBuf)| {
        let to = dir.join(format!("{i:06}.{}", p.extension().unwrap_or_default().to_string_lossy().to_ascii_lowercase()));
        std::fs::hard_link(p, &to).or_else(|_| std::fs::copy(p, &to).map(|_| ())).map_err(|e| format!("cannot copy {} to {}: {e}", p.display(), to.display()))?;
        Ok(to)
    };
    paths.iter().enumerate().map(put).collect()
}

/// Mark everything within `by` pixels of what is marked, in a frame `w` wide.
fn grow(m: &mut [bool], w: usize, by: usize) {
    if by == 0 || w == 0 {
        return;
    }
    let (was, h) = (m.to_vec(), m.len() / w);
    for y in 0..h {
        for x in 0..w {
            let on = |x: usize, y: usize| was[y * w + x];
            // Only an edge pixel reaches anything that is not marked yet.
            let inside = x > 0 && y > 0 && x + 1 < w && y + 1 < h && on(x - 1, y) && on(x + 1, y) && on(x, y - 1) && on(x, y + 1);
            if !on(x, y) || inside {
                continue;
            }
            for yy in y.saturating_sub(by)..(y + by + 1).min(h) {
                let half = (by * by - yy.abs_diff(y).pow(2)).isqrt();
                m[yy * w + x.saturating_sub(half)..yy * w + (x + half + 1).min(w)].fill(true);
            }
        }
    }
}

/// How many pixels are marked, and how many there are.
fn marked(p: &Pixels) -> (usize, usize) {
    (p.iter().flatten().filter(|m| **m).count(), p.iter().map(Vec::len).sum())
}

/// The pixels that are sky, by vsky; None when the photos have no sky to speak of.
pub fn sky(vsky: &Path, on: &Photos) -> Result<Option<Pixels>, String> {
    let sky = masked("finding the sky (vsky)", vsky, &[], "masks", on)?;
    let (n, all) = marked(&sky);
    // Under half a percent is a window or a puddle taken for sky as often as it is sky.
    if n * 200 < all {
        say("no sky to speak of in these photos");
        return Ok(None);
    }
    say(&format!("{:.0} percent of the photos is sky: it stays out of the points", 100.0 * n as f64 / all as f64));
    Ok(Some(sky))
}

/// The checkpoint vmask is run with: its own default, named so that what
/// `can_mask` looked at is what the run uses.
pub const PEOPLE_MODEL: &str = "yolo26x-seg.onnx";

/// Whether vmask has its network, asked before anything is computed: it ships
/// without one, so a fresh copy of it may not be able to mask. false: it has
/// not, and can download it (`bring_network`).
pub fn can_mask(vmask: &Path) -> Result<bool, String> {
    let got = Command::new(vmask).args(["inspect", PEOPLE_MODEL]).stdin(Stdio::null()).output().map_err(|e| format!("could not start {}: {e}", vmask.display()))?;
    if got.status.success() {
        return Ok(true);
    }
    let said = String::from_utf8_lossy(&got.stderr);
    // One that names its --fetch knows it; an older one does not.
    if said.contains("vmask --fetch") && crate::fetch::allowed() {
        return Ok(false);
    }
    // Its advice ends on an option of its own, which is none of ours.
    let said = said.split(", or pass --model").next().unwrap_or_default().trim();
    Err(format!("the people are to be left out, and vmask cannot run: {}", said.strip_prefix("vmask: ").unwrap_or(said)))
}

/// Have vmask download its network, which it knows the source and the sum of.
pub fn bring_network(vmask: &Path) -> Result<(), String> {
    let failed = |e| format!("the people are to be left out, and vmask could not get its network: {e}");
    run("vmask gets the network it runs", vmask, &[os("--fetch"), os("--model"), os(PEOPLE_MODEL)]).map_err(failed)?;
    if can_mask(vmask)? { Ok(()) } else { Err(failed("it says that it is still not there".into())) }
}

/// People and what they carry. A bag on somebody's back is a class of its own
/// to the network, and is not in the person's mask.
const PEOPLE_CLASSES: &str = "person,backpack,handbag,suitcase";
/// How sure vmask has to be, when nobody says. Its own 0.25 left in a jacket
/// over an arm (0.12) and a person's reflection in a car door (0.09 to 0.18).
/// What is masked wrongly costs one view of itself; who is left in is in the cloud.
pub const PEOPLE_CONF: f32 = 0.08;
/// Percent of the long side left out around them, when nobody says.
pub const PEOPLE_MARGIN: f32 = 2.0;

/// The pixels that are people, by vmask, with `margin` percent of the long
/// side around them, and then the same without the margin; None when it finds
/// nobody. It looks at each photo four ways up (about a quarter of a second in
/// all): as shot alone it finds fewer people and leaves out more of what they
/// carry. `dims` is each frame's working height and width.
pub fn people(vmask: &Path, on: &Photos, dims: &[(usize, usize)], conf: f32, margin: f32) -> Result<Option<(Pixels, Pixels)>, String> {
    let conf = conf.to_string();
    let more = ["--turns", "4", "--model", PEOPLE_MODEL, "--classes", PEOPLE_CLASSES, "--conf", &conf];
    let mut people = masked("finding the people (vmask)", vmask, &more, "people", on)?;
    let alone = people.clone();
    let by = (margin as f64 / 100.0 * on.long as f64).round() as usize;
    people.iter_mut().zip(dims).for_each(|(m, d)| grow(m, d.1, by));
    let (n, all) = marked(&people);
    if n == 0 {
        say("no people found in these photos");
        return Ok(None);
    }
    let shown = people.iter().filter(|f| f.contains(&true)).count();
    say(&format!("people in {shown} of {} photos, {:.1} percent of the pixels: they stay out of the points", people.len(), 100.0 * n as f64 / all as f64));
    Ok(Some((people, alone)))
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
    pub xyz: &'a [[f32; 3]],
    pub rgb: &'a [[u8; 3]],
    /// Where the people stood who were left out of the cloud.
    pub people: &'a [[f32; 3]],
}

/// The photos with exposure and colour evened out by vppisp, fitted on this
/// run's cameras and points; None when the photos were all exposed alike and
/// `insist` does not ask for it regardless.
pub fn even(vppisp: &Path, r: &Run, insist: bool) -> Result<Option<Vec<PathBuf>>, String> {
    if !stems_differ(r.paths) {
        return Err("two photos have the same file name, and it names its photos by them".into());
    }
    if !insist && alike(r.paths) {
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
    if !r.people.is_empty() {
        // vppisp knows what a photo does not see by what stands in front of it
        // in the cloud. With the people gone it would read their clothes as the
        // colour of the wall behind them. It takes no colour from a point that
        // is pure black and lets it hide things all the same.
        let (xyz, rgb) = ([r.xyz, r.people].concat(), [r.rgb, &vec![[0; 3]; r.people.len()]].concat());
        crate::export::ply(&linked, &crate::export::Pts { xyz: &xyz, rgb: &rgb, r: crate::m3::IDENT })?;
    } else if std::fs::hard_link(&cloud, &linked).is_err() {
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
        for plan in [false, true] {
            assert_eq!(want("vnosuchtool", Some(false), plan).unwrap(), None);
            assert_eq!(want("vnosuchtool", None, plan).unwrap(), None);
            assert!(want("vnosuchtool", Some(true), plan).unwrap_err().contains("asked for"));
        }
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
    fn a_mask_grows_by_a_disc_and_stays_in_its_frame() {
        let mut m = vec![false; 20 * 12];
        m[6 * 20 + 10] = true;
        grow(&mut m, 20, 3);
        let on = |x: usize, y: usize| m[y * 20 + x];
        assert!(on(13, 6) && on(7, 6) && on(10, 3) && on(10, 9) && on(12, 8));
        assert!(!on(14, 6) && !on(13, 7) && !on(13, 9) && !on(10, 2));
        // At a corner it is cut by the frame, and does not come in again on the other side.
        let mut m = vec![false; 20 * 12];
        m[19] = true;
        grow(&mut m, 20, 2);
        assert_eq!(m.iter().filter(|v| **v).count(), 3 + 2 + 1);
        assert!(!m[20] && !m[40]);
        let was = m.clone();
        grow(&mut m, 20, 0);
        assert_eq!(m, was);
    }

    #[test]
    fn what_a_sibling_writes_is_named_by_stem() {
        let p = [PathBuf::from("a/IMG_1.JPG"), PathBuf::from("b/img_1.png")];
        assert_eq!(twin(Path::new("m"), &p[0], "png"), PathBuf::from("m/IMG_1.png"));
        // A stem keeps its own dots: a frame of a clip cut at 45.785 s.
        assert_eq!(twin(Path::new("m"), Path::new("f/walk-00.45.785_000003.jpg"), "png"), PathBuf::from("m/walk-00.45.785_000003.png"));
        assert!(!stems_differ(&p));
        // Two cameras' photos of one name are told apart by number, in their order.
        let dir = std::env::temp_dir().join(format!("vloopmap_number_{}", std::process::id()));
        let twins = ["a", "b"].map(|d| dir.join(d).join("IMG_1.JPG"));
        for t in &twins {
            std::fs::create_dir_all(t.parent().unwrap()).unwrap();
            std::fs::write(t, t.to_string_lossy().as_bytes()).unwrap();
        }
        let n = number(&twins, &dir.join("numbered")).unwrap();
        assert!(stems_differ(&n) && n[1].ends_with("000001.jpg"));
        assert_eq!(std::fs::read(&n[1]).unwrap(), twins[1].to_string_lossy().as_bytes());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(stems_differ(&p[..1]));
    }
}
