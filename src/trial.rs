//! Trials behind the way frames are taken from a video (video.rs). A rule
//! for taking frames is judged by the cameras it leads to, against cameras
//! from a bundle adjustment of the same clip. A development command, as
//! parity is:
//!
//!   vloopmap trial blur <clip>
//!       how well sharpness measured small finds the frame sharpest at full size
//!   vloopmap trial cams <clip> <reference sparse/0> <work dir> <rule:count[:size]>...
//!       take `count` frames by `rule`, run vloopmap on them, score the cameras
//!   vloopmap trial pairs <work dir/results.tsv>...
//!       set each `ref-move` trial beside the `ref-fold` trial of the same count
//!   vloopmap trial against <a run's output> <reference sparse/0 | another run's output> [folder=clip+N]... [tsv]
//!       score a whole run, photos and frames of video, against a reference of both,
//!       or against another run of the same photos
//!
//! `probes:K` among the rules gives every trial after it K frames of the
//! reference's own besides the frames its rule takes, and scores those K
//! alone: a camera the reference has, compared with that camera. Without
//! probes a frame is scored against a camera put between the reference's two
//! nearest, which is wrong by however the camera moved between them, and a
//! reference made by a tool that drops blurred frames has its holes where
//! the camera moved fastest. `ref:K` takes the reference's own frames only,
//! and `ref-clock:K` and `ref-move:K` space K of them by the clock and by
//! movement: every frame so taken is scored exactly, without probes.
//! `ref-fold:K` takes twice K by movement and lets vfold keep the K that
//! cover the set, as `move-fold:K` does over every frame of the clip.
//! `list:0` prints the reference's cameras, and `without:A-B` marks no run
//! against its cameras for frames A to B, for a reference that has some wrong
//! (one put two cameras on the far side of a van whose sides look alike).
//! Each trial also writes `<trial>.cameras.tsv`, camera by camera.
//! A run of the same frames in the same order gives the same cameras
//! (checked); in another order it does not. `anchor:P` lists first, in every
//! trial after it, the frame P percent of the way through the set, and
//! `reverse:1` turns the rest about. One set of 40 frames listed eleven ways
//! gave medians from 0.46 to 0.90 percent, as wide with one frame leading and
//! the rest turned about as with another frame leading. The frame that leads
//! decides whether the loop settles, and a loop that settled gave cameras no
//! better. So the same frames in another order are a repeat, and a
//! difference inside that band is none. `ref-move:K:size:P` starts P
//! reference frames in, which changes the first frame of K and no other (the
//! walk falls back into step at the reference's first hole): one more order.
//! `alike:1` takes every stretch of the clip alike in the trials after it:
//! as they come, the `move` rules take frames further apart where the picture
//! slides by as one piece (video.rs, `wider`), and the `ref-` rules never do.
//! `skip:A-B` takes no frame from A to B in the trials after it (`skip:0-0`
//! ends that): the rule's other frames stay as they were, so what one frame
//! does to the rest shows. It was made for one: a rule's own frame a quarter
//! of a second after the clip's last probe, almost the same picture, put
//! that probe 2 to 29 percent out in eight runs of eight, and left out,
//! under a quarter of a percent.
//!
//! A reference is a COLMAP binary model whose image names are the clip's
//! frame numbers in five digits, counted from 0 as ffmpeg counts them (which
//! was checked by comparing its images with the clip's frames). Rules: clock (every n-th
//! frame), clock-sharp (the sharpest of each stretch of the clock: what
//! vfold's gate does), move (a frame each time the picture has moved a
//! step), move-sharp, move-still, move-blurred (the same, taking within half
//! a step either way the sharpest frame, the stillest, the least sharp),
//! move-even (the same, a frame nearer the step winning over a little sharpness),
//! move-fold (twice the count by move-sharp, halved by vfold).

use crate::m3::{self, M3, V3};
use crate::util::{say, Json};
use crate::video::{self, Candidate, Measured};
use std::path::Path;

type R<T = ()> = Result<T, String>;

pub fn run(args: &[String]) -> R {
    match args.first().map(String::as_str) {
        Some("blur") if args.len() == 2 => blur(&args[1]),
        Some("cams") if args.len() >= 5 => cams(&args[1], Path::new(&args[2]), Path::new(&args[3]), &args[4..]),
        Some("pairs") if args.len() >= 2 => pairs(&args[1..]),
        Some("against") if args.len() >= 3 => against(Path::new(&args[1]), Path::new(&args[2]), &args[3..]),
        _ => Err("trial blur <clip>, trial cams <clip> <reference sparse/0> <work dir> <rule:count[:size]>..., or trial pairs <results.tsv>...".into()),
    }
}

/// The marks two trials are compared on, and where a row of results.tsv has them.
const MARKS: [(&str, usize); 5] = [("centre median", 8), ("centre p90", 9), ("heading median", 11), ("heading p90", 12), ("match px", 13)];

/// Each `ref-move` trial of a results table with the `ref-fold` trial of the
/// same count, size and start: what they are called after the rule, the
/// marks of movement alone, and the marks of vfold's pick. A trial marked
/// again is in the table again, and its last row is the one that counts.
fn paired(table: &str) -> Vec<(String, [f64; 5], [f64; 5])> {
    let mut rows: Vec<(&str, bool, [f64; 5])> = Vec::new();
    for line in table.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let which = f[0].strip_prefix("ref-move-").map(|k| (k, false)).or_else(|| f[0].strip_prefix("ref-fold-").map(|k| (k, true)));
        let (Some((key, fold)), true) = (which, f.len() > 13) else { continue };
        rows.retain(|r| !(r.0 == key && r.1 == fold));
        rows.push((key, fold, MARKS.map(|(_, c)| f[c].parse().unwrap_or(f64::NAN))));
    }
    rows.iter().filter(|r| !r.1).filter_map(|(key, _, alone)| rows.iter().find(|r| r.1 && r.0 == *key).map(|r| (key.to_string(), *alone, r.2))).collect()
}

/// `trial pairs <results.tsv>...`: how often, and by how much, vfold's pick
/// of twice the frames came out under the same number taken by movement alone.
fn pairs(tables: &[String]) -> R {
    let mut both = Vec::new();
    for table in tables {
        let text = std::fs::read_to_string(table).map_err(|e| format!("cannot read {table}: {e}"))?;
        let from = Path::new(table).parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        both.extend(paired(&text).into_iter().map(|(key, a, b)| (format!("{from} {key}"), a, b)));
    }
    if both.is_empty() {
        return Err("no ref-move trial has a ref-fold trial of the same count beside it".into());
    }
    say(&format!("each mark: movement alone, then vfold's pick ({})", MARKS.map(|m| m.0).join(", ")));
    for (key, a, b) in &both {
        say(&format!("  {key:<16}{}", (0..MARKS.len()).map(|i| format!("  {:>5.2} {:>5.2}", a[i], b[i])).collect::<String>()));
    }
    for (i, (name, _)) in MARKS.iter().enumerate() {
        let d: Vec<f64> = both.iter().map(|(_, a, b)| b[i] - a[i]).collect();
        let n = d.len() as f64;
        let mean = d.iter().sum::<f64>() / n;
        let error = if d.len() > 1 { (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt() } else { 0.0 };
        let ratio = (both.iter().map(|(_, a, b)| (b[i] / a[i]).ln()).sum::<f64>() / n).exp();
        say(&format!(
            "{name}: vfold's pick is lower in {} of {} pairs and higher in {}; {mean:+.2} at the mean (standard error {error:.2}), {ratio:.2} of movement alone at the geometric mean",
            d.iter().filter(|x| **x < 0.0).count(),
            d.len(),
            d.iter().filter(|x| **x > 0.0).count()
        ));
    }
    Ok(())
}

/// Puts first the frame `anchor` percent of the way through a sorted set
/// (none moved at 0), and turns the rest about when `turned`.
fn lead(frames: &mut [usize], anchor: usize, turned: bool) {
    if frames.len() < 2 {
        return;
    }
    if anchor > 0 {
        let at = (frames.len() - 1) * anchor / 100;
        frames[..=at].rotate_right(1);
    }
    if turned {
        frames[1..].reverse();
    }
}

fn median(v: &mut [f32]) -> f32 {
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
}

fn part(v: &mut [f64], share: f64) -> f64 {
    let at = ((v.len() - 1) as f64 * share).round() as usize;
    *v.select_nth_unstable_by(at, |a, b| a.total_cmp(b)).1
}

/// In stretches of the clip short enough to show one view, how much of the
/// best frame's full-size sharpness the frame a measure picks has.
fn blur(clip: &str) -> R {
    let t = video::tools(false)?;
    let c = video::probe(&t, &crate::scan::absolute(clip)?)?;
    say(&format!("{}: measuring at {} px, then sharpness alone at 960 px and at the clip's own size", c.path.display(), video::SHARP));
    let m = video::measure(&t, &c, video::SHARP)?;
    let (mid, full) = (video::sharp_at(&t, &c, Some(960))?, video::sharp_at(&t, &c, None)?);
    let n = m.len().min(full.len()).min(mid.len());
    let speed: Vec<f32> = (0..n).map(|i| -m.speed(i)).collect();
    let least: Vec<f32> = m.sharp.iter().map(|s| -s).collect();
    let fps = (n - 1) as f64 / (m.time[n - 1] - m.time[0]);
    for secs in [0.25, 0.5, 1.0] {
        let k = ((secs * fps).round() as usize).max(2);
        say(&format!("stretches of {secs} s ({k} frames): share of the best frame's full-size sharpness that the pick has [mean, worst tenth, share of picks within 5 percent of the best]"));
        let rows: [(&str, Option<&[f32]>); 7] =
            [("sharpest at 320", Some(&m.sharp_half)), ("sharpest at 640", Some(&m.sharp)), ("sharpest at 960", Some(&mid)), ("stillest", Some(&speed)), ("the middle frame", None), ("least sharp at 640", Some(&least)), ("any frame (the mean)", None)];
        for (i, (label, worth)) in rows.iter().enumerate() {
            let mut got: Vec<f64> = Vec::new();
            for a in (0..n + 1 - k).step_by(k) {
                let top = full[a..a + k].iter().copied().fold(f32::MIN, f32::max) as f64;
                got.push(match worth {
                    Some(w) => full[a + (0..k).max_by(|x, y| w[a + x].total_cmp(&w[a + y])).unwrap()] as f64 / top,
                    None if i == 4 => full[a + k / 2] as f64 / top,
                    None => full[a..a + k].iter().map(|v| *v as f64).sum::<f64>() / k as f64 / top,
                });
            }
            let mean = got.iter().sum::<f64>() / got.len() as f64;
            let near = got.iter().filter(|g| **g > 0.95).count() as f64 / got.len() as f64;
            say(&format!("  {label:<22} {mean:.3}  {:.3}  {near:.2}", part(&mut got, 0.1)));
        }
    }
    Ok(())
}

/// The frames a rule takes, and the step it took them at where it has one.
fn take(m: &Measured, rule: &str, count: usize) -> R<(Vec<usize>, f32)> {
    let n = m.len();
    let (sharp, still, blurred, flat) = (|c: &Candidate| m.sharp[c.frame], |c: &Candidate| -m.speed(c.frame), |c: &Candidate| -m.sharp[c.frame], |_: &Candidate| 0.0);
    // Sharpness against evenness: half a step off the mark costs what half the sharpest frame's sharpness would.
    let even = |c: &Candidate| c.sharp - c.off.abs();
    let (slack, worth): (f32, &dyn Fn(&Candidate) -> f32) = match rule {
        "clock" => return Ok(((0..count).map(|i| (i as f64 * (n - 1) as f64 / (count - 1).max(1) as f64).round() as usize).collect(), 0.0)),
        "clock-sharp" => return Ok((video::by_clock(m, count, &|i| m.sharp[i]), 0.0)),
        "move" => (0.0, &flat),
        "move-sharp" => (0.5, &sharp),
        "move-still" => (0.5, &still),
        "move-blurred" => (0.5, &blurred),
        "move-even" => (0.5, &even),
        other => return Err(format!("no rule {other:?}")),
    };
    let step = video::step_for(&[m], count, slack, worth, 0.005, 3.0);
    Ok((video::pick(m, step, slack, worth), step))
}

/// A camera of the reference: where it is, and its camera-to-world rotation.
type Cam = (V3, M3);

/// A spacing rule run over the reference's own frames and no others, so that
/// every frame taken has a camera to be scored against exactly: `ref-clock`
/// takes of each of `count` equal stretches of time the frame nearest its
/// middle, `ref-move` one each time the picture has moved a step. The two
/// choose from the same frames, so only the spacing differs.
fn among(m: &Measured, own: &[usize], rule: &str, count: usize) -> R<(Vec<usize>, f32)> {
    let own: Vec<usize> = own.iter().copied().filter(|n| *n < m.len()).collect();
    if own.len() < 2 {
        return Err("the reference has under two of the clip's frames".into());
    }
    // A clip made of those frames alone.
    let sub = Measured {
        time: own.iter().map(|n| m.time[*n]).collect(),
        sharp: own.iter().map(|n| m.sharp[*n]).collect(),
        sharp_half: own.iter().map(|n| m.sharp_half[*n]).collect(),
        pos: own.iter().flat_map(|n| m.pos[n * m.blocks..][..m.blocks].iter().copied()).collect(),
        blocks: m.blocks,
        plain: own.iter().map(|n| m.plain[*n]).collect(),
        // Among the reference's own frames every stretch is taken alike.
        wide: vec![1.0; own.len()],
    };
    let (picks, step) = match rule {
        "ref-clock" => {
            let (t0, t1) = (sub.time[0], sub.time[sub.len() - 1]);
            let nearest = |at: f64| (0..sub.len()).min_by(|a, b| (sub.time[*a] - at).abs().total_cmp(&(sub.time[*b] - at).abs())).unwrap_or(0);
            ((0..count).map(|k| nearest(t0 + (t1 - t0) * (k as f64 + 0.5) / count as f64)).collect(), 0.0)
        }
        "ref-move" => take(&sub, "move", count)?,
        other => return Err(format!("no rule {other:?}")),
    };
    Ok((picks.iter().map(|i| own[*i]).collect(), step))
}

fn rot(q: [f64; 4]) -> M3 {
    let [w, x, y, z] = q;
    [[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)]]
}

/// The frame a reference's image is, when its name is a frame number (from 0) of five digits.
fn frame_of(file: &str) -> Option<usize> {
    let stem = file.split('.').next().unwrap_or("");
    (stem.len() == 5 && stem.bytes().all(|c| c.is_ascii_digit())).then(|| stem.parse().ok()).flatten()
}

/// COLMAP's images.bin: frame number (from 0) and camera, sorted by frame.
fn reference(sparse: &Path) -> R<Vec<(usize, Cam)>> {
    let mut out: Vec<(usize, Cam)> = named(sparse)?.into_iter().filter_map(|(_, file, cam)| frame_of(&file).map(|n| (n, cam))).collect();
    out.sort_by_key(|c| c.0);
    Ok(out)
}

/// COLMAP's images.bin whole: each image's folder (the last one in its name,
/// or none), its file name and its camera.
fn named(sparse: &Path) -> R<Vec<(String, String, Cam)>> {
    let p = sparse.join("images.bin");
    let b = std::fs::read(&p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    let short = || format!("{} ends early", p.display());
    let mut at = 0usize;
    let mut get = |n: usize| -> R<&[u8]> {
        let s = b.get(at..at + n).ok_or_else(short)?;
        at += n;
        Ok(s)
    };
    let f64s = |s: &[u8]| s.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
    let count = u64::from_le_bytes(get(8)?.try_into().unwrap());
    let mut out = Vec::new();
    for _ in 0..count {
        get(4)?;
        let (q, t) = (f64s(get(32)?), f64s(get(24)?));
        get(4)?;
        let mut name = Vec::new();
        loop {
            let c = get(1)?[0];
            if c == 0 {
                break;
            }
            name.push(c);
        }
        let points = u64::from_le_bytes(get(8)?.try_into().unwrap()) as usize;
        get(24 * points)?;
        let name = String::from_utf8_lossy(&name).replace('\\', "/");
        let mut parts = name.rsplit('/');
        let (file, folder) = (parts.next().unwrap_or("").to_string(), parts.next().unwrap_or("").to_string());
        // World to camera as stored: the camera is at -R't and looks along R'.
        let r = m3::transpose(&rot([q[0], q[1], q[2], q[3]]));
        out.push((folder, file, (m3::scale(m3::mulv(&r, [t[0], t[1], t[2]]), -1.0), r)));
    }
    Ok(out)
}

/// The reference's cameras for the frames of `clip`, by frame: the images in
/// the folder named as the clip is, and those in each folder that `cuts`
/// says is a cut of it, numbered on from the frame the cut starts at.
fn clip_frames(all: &[(String, String, Cam)], clip: &str, cuts: &[(String, String, usize)]) -> Vec<(usize, Cam)> {
    let mut out: Vec<(usize, Cam)> = all
        .iter()
        .filter_map(|(folder, file, cam)| {
            let from = if folder == clip { 0 } else { cuts.iter().find(|c| c.0 == *folder && c.1 == clip)?.2 };
            frame_of(file).map(|n| (n + from, *cam))
        })
        .collect();
    out.sort_by_key(|c| c.0);
    out.dedup_by_key(|c| c.0);
    out
}

/// How far points lie from their middle, at the root of the mean square.
fn spread_of(p: &[V3]) -> f64 {
    let n = p.len().max(1) as f64;
    let mid = [0, 1, 2].map(|k| p.iter().map(|v| v[k]).sum::<f64>() / n);
    (p.iter().map(|v| m3::dot(m3::sub(*v, mid), m3::sub(*v, mid))).sum::<f64>() / n).sqrt()
}

/// The residual a run's refining ended on, from what run.txt says of it:
/// "... matches were X px out and are Y ...", of its last round.
fn residual(refined: &str) -> String {
    refined.rsplit("matches were ").next().and_then(|r| r.split(" px out and are ").nth(1)).and_then(|r| r.split_whitespace().next()).unwrap_or("-").to_string()
}

/// What each photo of a run is called, in the order of its poses: a frame
/// taken from a video by its clip and number, as frames.tsv has it, and any
/// other photo by the folder it lies in and its file name.
fn views_of(out: &Path) -> R<Vec<(String, String)>> {
    let read = |p: std::path::PathBuf| std::fs::read_to_string(&p).map_err(|e| format!("cannot read {}: {e}", p.display()));
    let parts = |s: &str| {
        let s = s.replace('\\', "/");
        let mut p = s.rsplit('/');
        let file = p.next().unwrap_or("").to_string();
        (p.next().unwrap_or("").to_string(), file)
    };
    let mut frame: std::collections::HashMap<String, (String, String)> = Default::default();
    for line in read(out.join("frames").join("frames.tsv")).unwrap_or_default().lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let Some(n) = f.get(2).and_then(|v| v.parse::<usize>().ok()) else { continue };
        let clip = parts(f[1]).1;
        frame.insert(parts(f[0]).1, (clip.rsplit_once('.').map_or(clip.clone(), |(stem, _)| stem.to_string()), format!("{n:05}.jpg")));
    }
    Ok(read(out.join("frames.txt"))?.lines().map(|l| parts(l)).map(|(folder, file)| frame.get(&file).cloned().unwrap_or((folder, file))).collect())
}

/// The cameras to mark a run against, each with a folder and a file name:
/// a COLMAP model's, or those of another run when `at` is a run's output.
fn marked_against(at: &Path) -> R<Vec<(String, String, Cam)>> {
    if !at.join("poses.json").is_file() {
        return named(at);
    }
    Ok(views_of(at)?.into_iter().zip(poses(at)?).map(|((folder, file), cam)| (folder, file, cam)).collect())
}

/// `trial against <run's output> <reference sparse/0> [folder=clip+N]... [cameras.tsv]`:
/// a whole run, photos and video frames together, against a reference that
/// has both. A photo is the reference's image of the same file name; a frame
/// is found by its number among the reference's images in the folder named
/// as its clip is. `folder=clip+N` says that a folder of the reference holds
/// `clip` from its frame N on, for a reference made from cuts of a clip, and
/// `frames:clip` that photos named by a number alone are that clip's frames
/// (taken from it by hand, so that no frames.tsv says so).
fn against(out: &Path, sparse: &Path, rest: &[String]) -> R {
    let got = poses(out)?;
    let read = |p: std::path::PathBuf| std::fs::read_to_string(&p).map_err(|e| format!("cannot read {}: {e}", p.display()));
    let last = |s: &str| s.replace('\\', "/").rsplit('/').next().unwrap_or("").to_string();
    let views: Vec<String> = read(out.join("frames.txt"))?.lines().map(last).collect();
    if views.len() != got.len() {
        return Err(format!("{} lists {} photos and poses.json has {}", out.join("frames.txt").display(), views.len(), got.len()));
    }
    // What frames.tsv says each frame taken from a video is: its clip, and its number in it.
    let mut frame: std::collections::HashMap<String, (String, usize)> = Default::default();
    let mut rate = 30.0;
    for line in read(out.join("frames").join("frames.tsv")).unwrap_or_default().lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        let Some(n) = f.get(2).and_then(|v| v.parse::<usize>().ok()) else { continue };
        frame.insert(last(f[0]), (last(f[1]).rsplit_once('.').map_or(last(f[1]), |(stem, _)| stem.to_string()), n));
        if let Some(s) = f.get(3).and_then(|v| v.parse::<f64>().ok()).filter(|s| *s > 1.0) {
            rate = n as f64 / s;
        }
    }
    let (mut cuts, mut table, mut numbered) = (Vec::new(), None, None);
    for a in rest {
        match a.split_once('=') {
            Some((folder, clip)) => {
                let (clip, from) = clip.rsplit_once('+').and_then(|(c, n)| n.parse().ok().map(|n| (c, n))).unwrap_or((clip, 0));
                cuts.push((folder.to_string(), clip.to_string(), from));
            }
            None if a.starts_with("frames:") => numbered = Some(a[7..].to_string()),
            None => table = Some(a),
        }
    }
    if let Some(clip) = &numbered {
        for v in &views {
            if let Some(n) = frame_of(v) {
                frame.entry(v.clone()).or_insert((clip.clone(), n));
            }
        }
    }
    let all = marked_against(sparse)?;
    let mut clips: std::collections::HashMap<&str, Vec<(usize, Cam)>> = Default::default();
    for (clip, _) in frame.values() {
        clips.entry(clip).or_insert_with(|| clip_frames(&all, clip, &cuts));
    }
    // As in `cams`: a frame between two of the reference's no further apart
    // than three quarters of a second gets the camera between theirs.
    let gap = (rate * 0.75).round().max(2.0) as usize;
    let mut pairs = Vec::new();
    let group: Vec<&str> = views.iter().map(|v| frame.get(v).map_or("photos", |f| f.0.as_str())).collect();
    for (i, v) in views.iter().enumerate() {
        let cam = match frame.get(v) {
            Some((clip, n)) => at_frame(&clips[clip.as_str()], *n, gap),
            None => all.iter().find(|r| frame_of(&r.1).is_none() && r.1.eq_ignore_ascii_case(v)).map(|r| r.2),
        };
        if let Some(r) = cam {
            pairs.push((i, got[i], r));
        }
    }
    if pairs.len() < 3 {
        return Err(format!("only {} of the {} photos are in the reference", pairs.len(), views.len()));
    }
    // Every run against this reference is measured by one yardstick: the spread of all its cameras.
    let s = marks(&pairs, spread_of(&all.iter().map(|r| r.2 .0).collect::<Vec<_>>()))?;
    say(&format!(
        "{} of {} photos are in the reference. Centres are {:.2} percent of the spread of its cameras off at the median, {:.2} at nine tenths, {:.2} at most; headings {:.2} deg, {:.2}; {} lost",
        s.scored,
        views.len(),
        s.centre[0],
        s.centre[1],
        s.centre[2],
        s.turn[0],
        s.turn[1],
        s.lost
    ));
    let mut seen: Vec<&str> = Vec::new();
    for g in &group {
        if seen.contains(g) {
            continue;
        }
        seen.push(g);
        let (mut off, mut turn): (Vec<f64>, Vec<f64>) = s.rows.iter().filter(|r| group[r.0] == *g).map(|r| (r.1, r.2)).unzip();
        let of = group.iter().filter(|x| *x == g).count();
        if off.is_empty() {
            say(&format!("  {g}: none of {of} in the reference"));
            continue;
        }
        say(&format!(
            "  {g}: {} of {of}; centres {:.2}, {:.2}, {:.2} at most; headings {:.2}, {:.2}; {} lost",
            off.len(),
            part(&mut off, 0.5),
            part(&mut off, 0.9),
            off.iter().copied().fold(0.0, f64::max),
            part(&mut turn, 0.5),
            part(&mut turn, 0.9),
            off.iter().filter(|o| **o > LOST).count()
        ));
    }
    let record = read(out.join("run.txt")).unwrap_or_default();
    let said = |k: &str| record.lines().find_map(|l| l.strip_prefix(k).and_then(|r| r.strip_prefix(" = "))).unwrap_or("").to_string();
    // One line to set beside other runs': name, photos, scored, the five marks, lost, and what the run says of itself.
    say(&format!(
        "{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}\t{}\t{}\t{}",
        out.file_name().unwrap_or_default().to_string_lossy(),
        views.len(),
        s.scored,
        s.centre[0],
        s.centre[1],
        s.centre[2],
        s.turn[0],
        s.turn[1],
        s.lost,
        said("size"),
        said("passes"),
        residual(&said("cameras_refined")),
        said("seconds")
    ));
    if let Some(table) = table {
        let mut text = String::from("photo\tfrom\tcentre_off\tturn_off\tref_x\tref_y\tref_z\trun_x\trun_y\trun_z\n");
        for (i, off, turn, at, run) in &s.rows {
            text += &format!("{}\t{}\t{off:.3}\t{turn:.3}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\n", views[*i], group[*i], at[0], at[1], at[2], run[0], run[1], run[2]);
        }
        crate::fsx::write_text(Path::new(table), &text)?;
    }
    Ok(())
}

/// The reference's camera at frame `n`: its own, or one between its two
/// neighbours when they are no more than `gap` frames apart.
fn at_frame(reference: &[(usize, Cam)], n: usize, gap: usize) -> Option<Cam> {
    let i = reference.partition_point(|c| c.0 < n);
    if reference.get(i).is_some_and(|c| c.0 == n) {
        return Some(reference[i].1);
    }
    if i == 0 || i == reference.len() {
        return None;
    }
    let ((a, ca), (b, cb)) = (reference[i - 1], reference[i]);
    if b - a > gap {
        return None;
    }
    let u = (n - a) as f64 / (b - a) as f64;
    let centre = [0, 1, 2].map(|k| ca.0[k] * (1.0 - u) + cb.0[k] * u);
    // Half a second of a hand-held camera turns little: the straight line between the two, made a rotation again.
    let (qa, mut qb) = (m3::quat(&ca.1), m3::quat(&cb.1));
    if qa.iter().zip(&qb).map(|(x, y)| x * y).sum::<f64>() < 0.0 {
        qb = qb.map(|v| -v);
    }
    let mut q = [0, 1, 2, 3].map(|k| qa[k] * (1.0 - u) + qb[k] * u);
    let len = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    q = q.map(|v| v / len);
    Some((centre, rot(q)))
}

/// The cameras of a run from its poses.json.
fn poses(out: &Path) -> R<Vec<Cam>> {
    let p = out.join("poses.json");
    let text = std::fs::read(&p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
    let j = crate::util::json(&text)?;
    let Some(Json::Arr(frames)) = j.get("frames") else { return Err(format!("{} has no frames", p.display())) };
    frames
        .iter()
        .map(|f| match f.get("extrinsics_c2w") {
            Some(Json::Arr(v)) if v.len() == 16 => {
                let m: Vec<f64> = v.iter().map(|x| if let Json::Num(n) = x { *n } else { f64::NAN }).collect();
                Ok(([m[3], m[7], m[11]], [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]]))
            }
            _ => Err(format!("{} has a frame without a camera", p.display())),
        })
        .collect()
}

/// The scale, rotation and shift that take the points `a` nearest to `b`.
fn fit(a: &[V3], b: &[V3]) -> (f64, M3, V3) {
    let n = a.len() as f64;
    let mean = |v: &[V3]| [0, 1, 2].map(|k| v.iter().map(|p| p[k]).sum::<f64>() / n);
    let (ma, mb) = (mean(a), mean(b));
    let mut h = [[0.0; 3]; 3];
    for (p, q) in a.iter().zip(b) {
        for r in 0..3 {
            for c in 0..3 {
                h[r][c] += (q[r] - mb[r]) * (p[c] - ma[c]) / n;
            }
        }
    }
    // h = U D V': V and D from h'h, U from h V. The weakest direction is made up
    // from the other two on both sides, which also keeps the rotation a proper one.
    let (vals, vecs) = m3::eig_sym(m3::mul(&m3::transpose(&h), &h));
    let unit = |v: V3| m3::scale(v, 1.0 / m3::norm(v).max(1e-300));
    let (v2, v1) = (vecs[2], vecs[1]);
    let v0 = m3::cross(v2, v1);
    let u2 = unit(m3::mulv(&h, v2));
    let u1 = unit(m3::sub(m3::mulv(&h, v1), m3::scale(u2, m3::dot(m3::mulv(&h, v1), u2))));
    let u0 = m3::cross(u2, u1);
    let mut r = [[0.0; 3]; 3];
    for (u, v) in [(u2, v2), (u1, v1), (u0, v0)] {
        for i in 0..3 {
            for k in 0..3 {
                r[i][k] += u[i] * v[k];
            }
        }
    }
    let spread = a.iter().map(|p| m3::dot(m3::sub(*p, ma), m3::sub(*p, ma))).sum::<f64>() / n;
    let third = m3::dot(u0, m3::mulv(&h, v0)).signum() * vals[0].max(0.0).sqrt();
    let s = (vals[2].max(0.0).sqrt() + vals[1].max(0.0).sqrt() + third) / spread;
    let t = m3::sub(mb, m3::scale(m3::mulv(&r, ma), s));
    (s, r, t)
}

/// A camera this far from the reference's, in percent of the spread of the
/// reference's cameras, is not a little wrong: the run has lost it.
const LOST: f64 = 10.0;

struct Score {
    scored: usize,
    /// Camera centres off the reference's, in percent of the spread of the reference's cameras.
    centre: [f64; 3],
    /// Headings off, in degrees.
    turn: [f64; 2],
    /// Cameras further off than `LOST`, and the frame of the one furthest off.
    lost: usize,
    worst_at: usize,
    /// Every camera scored: its frame, how far off its centre and its heading are,
    /// where the reference has it, and where the run has it once laid over the reference.
    rows: Vec<(usize, f64, f64, V3, V3)>,
}

/// `only`, when it names frames, are the ones scored: frames the reference
/// has a camera of its own for, so that nothing is put between two.
fn score(got: &[Cam], frames: &[usize], reference: &[(usize, Cam)], gap: usize, only: &[usize]) -> R<Score> {
    let pairs: Vec<(usize, Cam, Cam)> = got.iter().zip(frames).filter(|(_, n)| only.is_empty() || only.contains(n)).filter_map(|(g, n)| at_frame(reference, *n, if only.is_empty() { gap } else { 0 }).map(|r| (*n, *g, r))).collect();
    if pairs.len() < 3 {
        return Err(format!("only {} of the {} frames have a reference camera near them", pairs.len(), frames.len()));
    }
    let spread = spread_of(&pairs.iter().map(|p| p.2 .0).collect::<Vec<_>>());
    marks(&pairs, spread)
}

/// The marks of cameras paired with the reference's, each pair with a number
/// to know it by: the run's are laid over the reference's by the one scale,
/// turn and shift that fit best, and what is left is how far off each is, the
/// centres in percent of `spread`.
fn marks(pairs: &[(usize, Cam, Cam)], spread: f64) -> R<Score> {
    let (a, b): (Vec<V3>, Vec<V3>) = pairs.iter().map(|(_, g, r)| (g.0, r.0)).unzip();
    let off_by = |(s, r, t): &(f64, M3, V3)| -> Vec<f64> { a.iter().zip(&b).map(|(p, q)| 100.0 * m3::norm(m3::sub([0, 1, 2].map(|k| s * m3::dot(r[k], *p) + t[k]), *q)) / spread).collect() };
    // A few cameras far out pull a fit of all of them off the rest: the fit
    // is made again on the half that agreed best, and every camera scored by that.
    let mut found = fit(&a, &b);
    for _ in 0..2 {
        let off = off_by(&found);
        let limit = part(&mut off.clone(), 0.5);
        let (ka, kb): (Vec<V3>, Vec<V3>) = a.iter().zip(&b).zip(&off).filter(|(_, o)| **o <= limit).map(|((p, q), _)| (*p, *q)).unzip();
        if ka.len() >= 3 {
            found = fit(&ka, &kb);
        }
    }
    let (_, r, _) = found;
    let mut off = off_by(&found);
    let mut turn: Vec<f64> = pairs.iter().map(|(_, g, rf)| m3::angle_deg(&m3::mul(&m3::transpose(&rf.1), &m3::mul(&r, &g.1)))).collect();
    let worst = off.iter().copied().fold(0.0, f64::max);
    let worst_at = pairs.iter().zip(&off).max_by(|x, y| x.1.total_cmp(y.1)).map_or(0, |(p, _)| p.0);
    let lost = off.iter().filter(|o| **o > LOST).count();
    let (s, _, t) = found;
    let rows = pairs.iter().zip(&off).zip(&turn).map(|((p, o), tu)| (p.0, *o, *tu, p.2 .0, [0, 1, 2].map(|k| s * m3::dot(r[k], p.1 .0) + t[k]))).collect();
    Ok(Score { scored: pairs.len(), centre: [part(&mut off, 0.5), part(&mut off, 0.9), worst], turn: [part(&mut turn, 0.5), part(&mut turn, 0.9)], lost, worst_at, rows })
}

/// A measurement of a clip, kept beside the trials so that it is made once.
fn kept(t: &video::Tools, c: &video::Clip, work: &Path) -> R<Measured> {
    let p = work.join("measured.bin");
    if let Ok(b) = std::fs::read(&p) {
        let word = |i: usize| u64::from_le_bytes(b[i * 8..][..8].try_into().unwrap()) as usize;
        // One kept before the plain blocks were noted is another length, and is made again.
        if b.len() >= 16 && b.len() == 16 + word(0) * (8 + 4 + 4 + 4 + word(1) * 8) {
            let (n, blocks) = (word(0), word(1));
            let (time, rest) = b[16..].split_at(n * 8);
            let (plain, rest) = rest.split_at(n * 4);
            let f = crate::util::f32s(rest);
            let mut m = Measured {
                time: time.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
                sharp: f[..n].to_vec(),
                sharp_half: f[n..2 * n].to_vec(),
                pos: f[2 * n..].chunks_exact(2).map(|p| [p[0], p[1]]).collect(),
                blocks,
                plain: plain.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect(),
                wide: Vec::new(),
            };
            m.wide = m.widths(&video::wider);
            return Ok(m);
        }
    }
    let m = video::measure(t, c, video::SHARP)?;
    let mut b: Vec<u8> = Vec::new();
    b.extend((m.len() as u64).to_le_bytes());
    b.extend((m.blocks as u64).to_le_bytes());
    m.time.iter().for_each(|v| b.extend(v.to_le_bytes()));
    m.plain.iter().for_each(|v| b.extend(v.to_le_bytes()));
    m.sharp.iter().chain(&m.sharp_half).chain(m.pos.iter().flatten()).for_each(|v| b.extend(v.to_le_bytes()));
    std::fs::write(&p, b).map_err(|e| format!("cannot write {}: {e}", p.display()))?;
    Ok(m)
}

fn cams(clip: &str, sparse: &Path, work: &Path, specs: &[String]) -> R {
    let t = video::tools(false)?;
    let c = video::probe(&t, &crate::scan::absolute(clip)?)?;
    std::fs::create_dir_all(work.join("frames")).map_err(|e| format!("cannot make {}: {e}", work.display()))?;
    let mut m = kept(&t, &c, work)?;
    // `alike:1` takes every stretch alike in the trials after it, as all were
    // before a stretch whose picture slides by as one piece was taken thinly.
    let (thin, mut alike) = (m.wide.clone(), false);
    let reference = reference(sparse)?;
    // `without:A-B` among the rules marks no run against the reference's cameras for
    // frames A to B: ones it has wrong. The rules still choose among them, so
    // that a run made before the fault was found is marked again, not made again.
    let mut marked = reference.clone();
    for spec in specs.iter().filter_map(|s| s.strip_prefix("without:")) {
        let ends: Vec<usize> = spec.split('-').filter_map(|v| v.parse().ok()).collect();
        let [from, to] = ends[..] else { return Err(format!("without:{spec}: without:first-last, in frames")) };
        marked.retain(|r| r.0 < from || r.0 > to);
    }
    // Reference cameras this far apart, in frames, still have one put between
    // them: three quarters of a second, which a reference made from a few
    // frames a second needs. Frames in longer holes go unscored.
    let gap = (c.fps * 0.75).round().max(2.0) as usize;
    say(&format!("{} frames measured; the reference has cameras for {} of them", m.len(), reference.len()));
    let name = c.path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    // Frames of the reference's own, spread evenly through it, that every
    // trial after `probes:K` is given besides its own and is scored on.
    let mut probes: Vec<usize> = Vec::new();
    // The photo listed first is the one the scene is laid out from. `anchor:P`
    // lists first, in every trial after it, the frame P percent of the way
    // through the set, the rest as they were; `reverse:1` turns the rest
    // about, to see whether their order counts for anything.
    let (mut anchor, mut turned) = (0usize, false);
    let mut skip: Option<(usize, usize)> = None;
    let spread = |k: usize| -> Vec<usize> { (0..k).map(|i| reference[i * (reference.len() - 1) / (k - 1).max(1)].0).collect() };
    for spec in specs {
        let f: Vec<&str> = spec.split(':').collect();
        if f[0] == "without" {
            continue;
        }
        if f[0] == "skip" {
            let ends: Vec<usize> = f.get(1).unwrap_or(&"").split('-').filter_map(|v| v.parse().ok()).collect();
            let [from, to] = ends[..] else { return Err(format!("{spec}: skip:first-last, in frames")) };
            skip = (to > 0).then_some((from, to));
            continue;
        }
        let count: usize = f.get(1).and_then(|v| v.parse().ok()).ok_or_else(|| format!("{spec}: rule:count[:size]"))?;
        // `list:0` says where the reference has its cameras, for finding the ones it has wrong.
        if f[0] == "list" {
            for (n, cam) in &reference {
                say(&format!("{n}\t{:.3}\t{:.4}\t{:.4}\t{:.4}", m.time[(*n).min(m.len() - 1)], cam.0[0], cam.0[1], cam.0[2]));
            }
            continue;
        }
        if f[0] == "anchor" || f[0] == "reverse" {
            (anchor, turned) = if f[0] == "anchor" { (count.min(100), turned) } else { (anchor, count != 0) };
            continue;
        }
        if f[0] == "alike" {
            alike = count != 0;
            m.wide = if alike { vec![1.0; m.len()] } else { thin.clone() };
            continue;
        }
        if f[0] == "probes" {
            probes = if count == 0 { Vec::new() } else { spread(count.clamp(3, reference.len())) };
            continue;
        }
        // A fourth part starts the `ref-` rules that many of the reference's frames in
        // (the head of this file says what that is good for).
        let phase: usize = f.get(3).and_then(|v| v.parse().ok()).unwrap_or(0);
        let own = || reference.iter().map(|r| r.0).skip(phase).collect::<Vec<_>>();
        let (mut frames, step) = match f[0] {
            // The reference's own frames and no others: what the scoring makes of a set it has every camera for.
            "ref" => (spread(count.clamp(3, reference.len())), 0.0),
            "none" => (Vec::new(), 0.0),
            "ref-clock" | "ref-move" => among(&m, &own(), f[0], count)?,
            // Twice the frames by movement, and of those the half vfold says cover the set.
            "move-fold" | "ref-fold" => {
                let (wide, step) = if f[0] == "ref-fold" { among(&m, &own(), "ref-move", count * 2)? } else { take(&m, "move-sharp", count * 2)? };
                let paths = video::cut(&t, &c, &m, &wide, &work.join("frames"), &name)?;
                let vfold = crate::near::find("vfold")?.ok_or("vfold is not beside vloopmap or on PATH (VFOLD names it)")?;
                let picked = crate::near::fold(&vfold, None, &paths, count, None, work)?;
                (wide.iter().zip(&paths).filter(|(_, p)| picked.contains(p)).map(|(n, _)| *n).collect(), step)
            }
            rule => take(&m, rule, count)?,
        };
        frames.retain(|n| skip.is_none_or(|(from, to)| *n < from || *n > to));
        frames.extend(&probes);
        frames.sort_unstable();
        frames.dedup();
        lead(&mut frames, anchor, turned);
        let paths = video::cut(&t, &c, &m, &frames, &work.join("frames"), &name)?;
        let tag = format!(
            "{}{}{}{}{}{}",
            spec.replace(':', "-"),
            skip.map_or(String::new(), |(from, to)| format!("+s{from}-{to}")),
            if probes.is_empty() { String::new() } else { format!("+p{}", probes.len()) },
            if anchor > 0 { format!("+a{anchor}") } else { String::new() },
            if turned { "+r" } else { "" },
            if alike { "+k" } else { "" }
        );
        let (list, out) = (work.join(format!("{tag}.txt")), work.join(format!("{tag}_out")));
        let listed = paths.iter().map(|p| format!("{}\n", p.display())).collect::<String>();
        // A run already made of these very frames is scored again, not made
        // again: the scoring changes more often than the runs do.
        let made = std::fs::read_to_string(&list).is_ok_and(|old| old == listed) && out.join("poses.json").is_file() && out.join("run.txt").is_file();
        let t0 = std::time::Instant::now();
        let ok = made || {
            crate::fsx::write_text(&list, &listed)?;
            let _ = std::fs::remove_file(out.join("poses.json"));
            let log = std::fs::File::create(work.join(format!("{tag}.log"))).map_err(|e| e.to_string())?;
            let mut cmd = std::process::Command::new(&exe);
            cmd.arg(&list).arg("-o").arg(&out).args(["-f", "none", "--no-sky", "--no-people", "--no-ppisp", "--no-fold", "-b"]);
            if let Some(size) = f.get(2) {
                cmd.args(["-s", size]);
            }
            cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(log).status().map_err(|e| e.to_string())?.success()
        };
        if !ok {
            say(&format!("{tag}: the run failed (see {tag}.log)"));
            continue;
        }
        let record = std::fs::read_to_string(out.join("run.txt")).unwrap_or_default();
        let said = |k: &str| record.lines().find_map(|l| l.strip_prefix(k).and_then(|r| r.strip_prefix(" = "))).unwrap_or("").to_string();
        let s = match score(&poses(&out)?, &frames, &marked, gap, &probes) {
            Ok(s) => s,
            Err(e) => {
                say(&format!("{tag}: {e}"));
                continue;
            }
        };
        // How sharp the frames taken are, each against the frames around it.
        let mut rel: Vec<f32> = frames
            .iter()
            .map(|&i| {
                let (a, b) = (i.saturating_sub(15), (i + 16).min(m.len()));
                m.sharp[i] / (m.sharp[a..b].iter().sum::<f32>() / (b - a) as f32).max(1e-6)
            })
            .collect();
        // The first frame: how sharp it is, how far the picture is from it to the
        // others at the mean, and how far its camera stands from the middle of
        // the set's cameras, in percent of their spread (by the reference).
        let first_sharp = rel[0];
        let first_moved = frames[1..].iter().map(|&n| m.moved(frames[0], n)).sum::<f32>() / (frames.len() - 1).max(1) as f32;
        let first_out = {
            let at: Vec<V3> = frames.iter().filter_map(|&n| at_frame(&marked, n, 0)).map(|cam| cam.0).collect();
            let k = at.len().max(1) as f64;
            let mid = [0, 1, 2].map(|i| at.iter().map(|p| p[i]).sum::<f64>() / k);
            let spread = (at.iter().map(|p| m3::dot(m3::sub(*p, mid), m3::sub(*p, mid))).sum::<f64>() / k).sqrt().max(1e-12);
            at_frame(&marked, frames[0], 0).map_or("-".to_string(), |cam| format!("{:.0}", 100.0 * m3::norm(m3::sub(cam.0, mid)) / spread))
        };
        // What the refinement says of its matches: "... were X px out and are Y ...", of its last round.
        let refined = said("cameras_refined");
        let px = residual(&refined);
        let row = format!(
            "{tag}\t{}\t{}\t{step:.4}\t{}\t{}\t{:.0}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{px}\t{}\t{}\t{}\t{first_sharp:.2}\t{first_moved:.2}\t{first_out}",
            frames.len(),
            s.scored,
            said("size"),
            said("passes"),
            t0.elapsed().as_secs_f64(),
            median(&mut rel),
            s.centre[0],
            s.centre[1],
            s.centre[2],
            s.turn[0],
            s.turn[1],
            s.lost,
            s.worst_at,
            frames[0]
        );
        say(&row);
        // Camera by camera, for finding where a run went wrong.
        let mut by_frame = String::from("frame\tseconds\tcentre_off\tturn_off\tref_x\tref_y\tref_z\trun_x\trun_y\trun_z\n");
        for (n, off, turn, at, got) in &s.rows {
            by_frame.push_str(&format!("{n}\t{:.3}\t{off:.2}\t{turn:.2}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\n", m.time[(*n).min(m.len() - 1)], at[0], at[1], at[2], got[0], got[1], got[2]));
        }
        crate::fsx::write_text(&work.join(format!("{tag}.cameras.tsv")), &by_frame)?;
        let results = work.join("results.tsv");
        let old = std::fs::read_to_string(&results).unwrap_or_else(|_| "trial\tframes\tscored\tstep\tsize\tpasses\tseconds\tsharp\tcentre_median\tcentre_p90\tcentre_worst\tturn_median\tturn_p90\tmatch_px\tlost\tworst_frame\tfirst_frame\tfirst_sharp\tfirst_moved\tfirst_out\n".into());
        crate::fsx::write_text(&results, &format!("{old}{row}\n"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trial_is_paired_with_the_one_of_the_same_count_and_start() {
        let row = |name: &str, median: f64| format!("{name}\t24\t23\t0.5\t512x288\t6\t40\t1.3\t{median}\t2.0\t9.0\t0.5\t1.0\t0.4\t0\t77\n");
        let table = format!(
            "trial\tframes\n{}{}{}{}{}{}",
            row("ref-move-24-512", 0.9),
            row("ref-fold-24-512", 0.7),
            // Marked again: the later row is the one that counts.
            row("ref-move-24-512", 0.8),
            // Another start is another pair, and a trial with no partner is no pair.
            row("ref-move-24-512-3", 0.6),
            row("ref-fold-24-512-3", 0.65),
            row("ref-move-40-512", 0.4)
        );
        let both = paired(&table);
        assert_eq!(both.iter().map(|p| (p.0.as_str(), p.1[0], p.2[0])).collect::<Vec<_>>(), vec![("24-512", 0.8, 0.7), ("24-512-3", 0.6, 0.65)]);
        assert_eq!((both[0].1[1], both[0].1[4]), (2.0, 0.4));
    }

    #[test]
    fn a_clip_finds_its_frames_in_its_own_folder_and_in_its_cuts() {
        let cam = |x: f64| ([x, 0.0, 0.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let image = |folder: &str, file: &str, x: f64| (folder.to_string(), file.to_string(), cam(x));
        let all = vec![image("walk", "00010.jpg", 1.0), image("walk", "00003.jpg", 2.0), image("walk-late", "00002.jpg", 3.0), image("photos", "_DSC0001.JPG", 4.0), image("other", "00003.jpg", 5.0)];
        assert_eq!((frame_of("00017.jpg"), frame_of("_DSC0001.JPG"), frame_of("000017.jpg")), (Some(17), None, None));
        // Its own folder alone, by frame.
        let own = clip_frames(&all, "walk", &[]);
        assert_eq!(own.iter().map(|c| (c.0, c.1 .0[0])).collect::<Vec<_>>(), vec![(3, 2.0), (10, 1.0)]);
        // A cut of it counts on from the frame it starts at; a cut of another clip does not count.
        let cuts = [("walk-late".to_string(), "walk".to_string(), 100), ("other".to_string(), "run".to_string(), 0)];
        let with = clip_frames(&all, "walk", &cuts);
        assert_eq!(with.iter().map(|c| (c.0, c.1 .0[0])).collect::<Vec<_>>(), vec![(3, 2.0), (10, 1.0), (102, 3.0)]);
        // The cut worked as a clip of its own keeps its own numbers.
        assert_eq!(clip_frames(&all, "walk-late", &cuts).iter().map(|c| c.0).collect::<Vec<_>>(), vec![2]);
        assert!((spread_of(&[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]) - 1.0).abs() < 1e-12);
        assert_eq!(residual("9 sightings; matches were 1.7 px out and are 0.40 (matching size); then again, matches were 0.6 px out and are 0.39 (matching size)"), "0.39");
    }

    #[test]
    fn one_frame_is_put_first_and_the_rest_keep_their_order_or_turn_about() {
        let set = |anchor, turned| {
            let mut f = vec![10, 20, 30, 40, 50];
            lead(&mut f, anchor, turned);
            f
        };
        assert_eq!(set(0, false), [10, 20, 30, 40, 50]);
        assert_eq!(set(50, false), [30, 10, 20, 40, 50]);
        assert_eq!(set(100, false), [50, 10, 20, 30, 40]);
        assert_eq!(set(0, true), [10, 50, 40, 30, 20]);
        assert_eq!(set(50, true), [30, 50, 40, 20, 10]);
        let mut one = [7];
        lead(&mut one, 50, true);
        assert_eq!(one, [7]);
    }

    #[test]
    fn a_similarity_is_found_again_flat_or_not() {
        let turn = m3::rodrigues([0.0, 0.0, 1.0], m3::scale([1.0, 2.0, 2.0], 1.0 / 3.0));
        for flat in [false, true] {
            // Cameras on a loop: in a plane when `flat`, as a walk round a thing is.
            let a: Vec<V3> = (0..40).map(|i| (i as f64) * 0.3).map(|u| [u.cos() * 2.0, u.sin() * 3.0, if flat { 0.0 } else { (u * 1.7).sin() }]).collect();
            let b: Vec<V3> = a.iter().map(|p| [0, 1, 2].map(|k| 2.5 * m3::dot(turn[k], *p) + [4.0, -1.0, 7.0][k])).collect();
            let (s, r, t) = fit(&a, &b);
            assert!((s - 2.5).abs() < 1e-9, "{s}");
            assert!(m3::angle_deg(&m3::mul(&m3::transpose(&turn), &r)) < 1e-6);
            assert!(m3::norm(m3::sub(t, [4.0, -1.0, 7.0])) < 1e-9);
        }
    }

    #[test]
    fn a_reference_camera_is_put_between_two_only_when_they_are_near() {
        let quarter = m3::rodrigues([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        let reference = vec![(10, ([0.0, 0.0, 0.0], m3::IDENT)), (14, ([4.0, 0.0, 0.0], quarter)), (40, ([9.0, 0.0, 0.0], m3::IDENT))];
        let (c, r) = at_frame(&reference, 11, 6).unwrap();
        assert!((c[0] - 1.0).abs() < 1e-12 && (m3::angle_deg(&r) - 22.5).abs() < 1.5);
        assert_eq!(at_frame(&reference, 14, 6).unwrap().0, [4.0, 0.0, 0.0]);
        assert!(at_frame(&reference, 20, 6).is_none() && at_frame(&reference, 5, 6).is_none() && at_frame(&reference, 41, 6).is_none());
    }
}
