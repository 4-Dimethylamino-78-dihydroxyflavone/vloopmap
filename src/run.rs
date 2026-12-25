//! One run, start to finish: plan, read the photos, encode, loop, decode,
//! write.

use crate::args::{self, Opts};
use crate::gpu::Gpu;
use crate::model::{self, Geom, Loop, D};
use crate::plan::{self, Plan};
use crate::scan::{self, Input};
use crate::util::say;
use crate::weights::Weights;
use crate::frames::Source;
use crate::{exif, export, fetch, fisheye, frames, fsx, heads, img, keep, m3, near, needs, out, pano, post, refine, siblings, util, video};
use std::path::{Path, PathBuf};
use std::time::Instant;

type R<T = ()> = Result<T, String>;

const MIB: usize = 1 << 20;

fn gib(bytes: usize) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn with_suffix(p: &Path, suffix: &str) -> PathBuf {
    let mut s = p.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}

/// No output given: a sibling of the input, never inside a folder of photos
/// (a trainer pointed at that folder would take the results for photos).
pub fn default_output(input: &Input) -> PathBuf {
    // For one file, a list or a video: named for it, and in its folder unless that holds photos.
    let beside = |file: &Path| {
        let stem = file.file_stem().unwrap_or_default().to_string_lossy();
        let folder = file.parent().unwrap_or(Path::new("."));
        if scan::dir_has_images(folder) {
            with_suffix(folder, &format!("_{stem}_out_loopmap"))
        } else {
            folder.join(format!("{stem}_out_loopmap"))
        }
    };
    match input {
        Input::Dir(d) => with_suffix(d, "_out_loopmap"),
        Input::List(l) => beside(l),
        Input::Files(v) if v.len() == 1 => beside(&v[0]),
        Input::Files(v) => with_suffix(v[0].parent().unwrap_or(Path::new(".")), "_selection_out_loopmap"),
        // Several inputs: beside the first of them.
        Input::Many(v) => with_suffix(if v[0].is_dir() { &v[0] } else { v[0].parent().unwrap_or(Path::new(".")) }, "_selection_out_loopmap"),
    }
}

/// The shape this run takes: the size asked for, or, when none was asked
/// for, the largest of the ladder that fits and whose passes are quick.
/// `speed` is the card's and `limit` the seconds a pass may take.
#[allow(clippy::too_many_arguments)]
fn shape(w: &Weights, o: &Opts, count: usize, first: (usize, usize), card_free: usize, card_total: usize, speed: (f64, f64), limit: f64) -> R<Plan> {
    let budget = card_free.saturating_sub(plan::headroom(card_total));
    let ram = plan::ram_free();
    // Windows charges the card's memory to its commit limit as it does RAM: what a run
    // holds of both has to fit under it, with the same margin as the card's.
    let commit = plan::commit_free().map(|c| c.saturating_sub(plan::headroom(card_total)));
    let asked = o.size.map(plan::snap);
    let tries: Vec<usize> = match asked {
        Some(s) => vec![s],
        None => plan::SIZES.to_vec(),
    };
    let mut last = None;
    // Why the size before this one was passed over, for the line that says so.
    let mut why = String::new();
    for (i, s) in tries.iter().enumerate() {
        let (h, wd) = img::size(first.0, first.1, *s);
        let geom = Geom { f: count, h, w: wd };
        last = Some(geom);
        let room = commit.map_or(budget, |c| budget.min(c.saturating_sub(plan::ram(geom))));
        match plan::fit(w, geom, room) {
            Some(p) if ram.is_none_or(|r| p.ram <= r) => {
                // The smallest size is taken however long it takes: the line about pass time says how long.
                if asked.is_none() && i + 1 < tries.len() && p.pass_seconds(speed) > limit {
                    why = format!("would take about {:.0} s a pass (-s {s} takes the time)", p.pass_seconds(speed));
                    continue;
                }
                if i > 0 {
                    say(&format!("{count} photos at {} {why}: working at {s} instead", tries[i - 1]));
                }
                // A smaller size was the answer to too many photos: say how many the first size is quick with.
                let (h0, w0) = img::size(first.0, first.1, tries[0]);
                let n = plan::quick_count(h0, w0, speed, limit);
                if i > 0 && count > n {
                    say(&format!("at {} a pass stays under {limit:.0} s up to about {n} photos: vfold -k {n} picks the ones that cover the set", tries[0]));
                }
                return Ok(p);
            }
            Some(_) => why = "do not fit in the free RAM".into(),
            None if room < budget => why = "do not fit in the memory Windows has left to promise".into(),
            None => why = "do not fit on this card".into(),
        }
    }
    let geom = last.unwrap();
    // What to do about it, with a number: the photo count the full size is quick with.
    let (h0, w0) = img::size(first.0, first.1, tries[0]);
    let fewer = format!("Fewer photos: vfold -k {} picks the ones that cover the set", plan::quick_count(h0, w0, speed, limit));
    let need = plan::least(w, geom);
    let ram_need = geom.n() * D * 32;
    if let Some(c) = commit.filter(|&c| need <= budget && need + plan::ram(geom) > c) {
        return Err(format!(
            "out of memory: {count} photos at {}x{} need {} on the card and {} of RAM, and Windows has {} left to promise (its commit limit, which the card's memory counts against as RAM does: close programs or enlarge the page file). {fewer}",
            geom.w,
            geom.h,
            gib(need),
            gib(plan::ram(geom)),
            gib(c)
        ));
    }
    if ram.is_some_and(|r| ram_need > r) && need <= budget {
        return Err(format!(
            "not enough RAM: {count} photos at {}x{} keep {} of tapped layers in RAM and {} are free. {fewer}",
            geom.w,
            geom.h,
            gib(ram_need),
            gib(ram.unwrap())
        ));
    }
    Err(format!(
        "out of memory: {count} photos at {}x{} need {} MiB on the card and {} MiB are free to use ({} MiB free less {} MiB kept clear). {fewer}{}",
        geom.w,
        geom.h,
        need / MIB,
        budget / MIB,
        card_free / MIB,
        plan::headroom(card_total) / MIB,
        if asked.is_some() { ", or a smaller -s" } else { "" }
    ))
}

/// What the photos' headers say; of frames a plan has not written yet, what
/// their video's header said.
fn survey(paths: &[PathBuf], unwritten: Option<&[(u32, u32)]>, stretch: bool) -> R<img::Survey> {
    match unwritten {
        Some(sizes) => {
            let (shape, crops, turned, odd) = img::shapes(sizes, stretch);
            Ok(img::Survey { shape, sizes: sizes.to_vec(), crops, turned, odd })
        }
        None => img::survey(paths, stretch),
    }
}

/// About how many bytes a run writes: the points of every file that holds
/// them, and the copies of the photos a COLMAP model comes with.
fn output_bytes(points: usize, formats: &[&str], photos: &[PathBuf]) -> (u64, u64) {
    let has = |f: &str| formats.contains(&f);
    // scene.ply; the upright ply; two glb; one las (bytes a point).
    let per_point = 15 + 15 * has("ply") as u64 + 40 * has("glb") as u64 + 26 * has("las") as u64;
    // points3D.txt holds at most twice 300,000 lines of about 64 bytes.
    let text = if has("colmap") { 64 * points.min(600_000) as u64 } else { 0 };
    let copies = if has("colmap") { photos.iter().filter_map(|p| std::fs::metadata(p).ok()).map(|m| m.len()).sum() } else { 0 };
    (points as u64 * per_point + text, copies)
}

/// Before the first download of a run, the run is gone through as --plan goes
/// through it, without a word: photos that cannot be read, too little memory
/// or a full disk are said now, not after gigabytes. Once is enough (`sure`).
fn ahead(o: &Opts, g: &mut Gpu, sure: &mut bool) -> R {
    if !*sure {
        say("something has to be downloaded first: looking whether the run can go ahead");
        let _quiet = util::Hush::new();
        go(&Opts { plan: true, ..o.clone() }, Some(g))?;
        *sure = true;
    }
    Ok(())
}

/// What can be known of a run on video while there is no ffmpeg to read it:
/// the photos with it can be read, and the card has room for two frames.
fn before_ffmpeg(w: &Weights, o: &Opts, photos: &[PathBuf], room: usize) -> R {
    if !photos.is_empty() {
        img::survey(photos, o.stretch)?;
    }
    let (h, wd) = img::size(1080, 1920, o.size.map_or(plan::SIZES[plan::SIZES.len() - 1], plan::snap));
    let need = plan::least(w, Geom { f: 2, h, w: wd });
    if need > room {
        return Err(format!("out of memory: two frames of a video at {wd}x{h} need {} MiB on the card and {} MiB are free to use", need / MIB, room / MIB));
    }
    Ok(())
}

pub fn run(o: &Opts) -> R<PathBuf> {
    go(o, None)
}

/// `card`: the one open already, when this is the look ahead of another run.
fn go(o: &Opts, card: Option<&mut Gpu>) -> R<PathBuf> {
    let mut t_all = Instant::now();
    let input = scan::classify(&o.inputs)?;
    let sources = frames::resolve(&input)?;
    if sources.is_empty() {
        return Err(match &input {
            Input::Dir(d) => format!("no jpg or png photos and no videos in {}{}", d.display(), scan::empty_dir_hint(d)),
            _ => "the input names no photos and no videos".into(),
        });
    }
    let clips: Vec<PathBuf> = sources.iter().filter_map(|s| if let Source::Clip(p) = s { Some(p.clone()) } else { None }).collect();
    let mut paths: Vec<PathBuf> = sources.iter().filter_map(|s| if let Source::Photo(p) = s { Some(p.clone()) } else { None }).collect();
    if let (Input::Dir(d), true) = (&input, clips.is_empty()) {
        let beside = scan::clips_in(d).len();
        if beside > 0 {
            say(&format!("{beside} video(s) in {} are left alone: the photos there are the input (a video is worked when it is named)", d.display()));
        }
    }
    let out_dir = match &o.out {
        Some(p) => scan::absolute(p)?,
        None => default_output(&input),
    };
    // Two folders typed are input and output. A second one that holds photos
    // or videos and no run was more likely meant as input: say so, write nothing.
    if o.out_by_place && scan::looks_like_input(&out_dir) {
        return Err(format!(
            "{0} is the second path, which is where the output goes, and it holds photos or videos. To work it with the first as one set, name the output: -o <folder>. To write there all the same: -o \"{0}\"",
            out_dir.display()
        ));
    }
    // People may be what was photographed: they are left out only when that is asked for.
    let vmask = near::want("vmask", Some(o.people == Some(true)), o.plan)?;
    let networked = vmask.as_deref().map_or(Ok(true), near::can_mask)?;
    if o.plan && !networked {
        say(&format!("a run would first have vmask download its network ({})", near::PEOPLE_MODEL));
    }
    let work = out_dir.join("prep");
    let budget = match o.minutes.unwrap_or(plan::MINUTES) {
        0 => None,
        m => Some(m as f64 * 60.0),
    };
    // The card first: a machine without one it can use downloads nothing.
    let mut own;
    let g = match card {
        Some(g) => g,
        None => {
            own = Gpu::open(o.backend)?;
            &mut own
        }
    };
    let memory = |g: &Gpu| -> R<(usize, usize)> {
        let (mut total, mut free) = plan::card(g);
        if let Some(mib) = o.vram {
            free = mib * MIB;
            total = total.max(free);
        }
        if total == 0 {
            return Err(format!("{} does not say how much video memory is free: --vram <MiB> names it", g.name));
        }
        Ok((total, free.saturating_sub(g.extra())))
    };
    let (mut total, mut free) = memory(g)?;
    // What is not on this machine yet is brought now, and the clock does not count it.
    let t_fetch = Instant::now();
    let mut sure = o.plan;
    let mut weights_path = match args::find_weights(o.weights.as_deref())? {
        Some(p) => p,
        None if fetch::allowed() => PathBuf::new(),
        None => needs::weights(o.weights.as_deref(), o.yes)?, // says how to get them by hand
    };
    let absent = weights_path.as_os_str().is_empty();
    let mut w = if absent { Weights::unseen()? } else { Weights::open(&weights_path)? };
    if o.plan && absent {
        say(&format!("a run would first download {}", needs::weights_would()));
    }
    // ffmpeg before the rest: nothing can be said of a video without it.
    let tools = match &clips[..] {
        [] => None,
        _ => Some(match video::found()? {
            Some(t) => t,
            None => {
                before_ffmpeg(&w, o, &paths, free.saturating_sub(plan::headroom(total)))?;
                if o.plan {
                    return Err(match needs::ffmpeg_would() {
                        Ok(what) => format!("a run would first download {what}; a plan needs it to read the video's header (vloopmap --fetch brings it)"),
                        Err(e) => format!("a video is read through ffmpeg, which is not here: {e}"),
                    });
                }
                video::tools(o.yes)?
            }
        }),
    };
    if let (Some(v), false, false) = (&vmask, networked, o.plan) {
        ahead(o, g, &mut sure)?;
        near::bring_network(v)?;
    }
    if absent && !o.plan {
        ahead(o, g, &mut sure)?;
        weights_path = needs::weights(o.weights.as_deref(), o.yes)?;
        w = Weights::open(&weights_path)?;
    }
    // A sibling that is nowhere is fetched, by a run that can go ahead.
    let want = |name: &str, asked: Option<bool>, g: &mut Gpu, sure: &mut bool| -> R<Option<PathBuf>> {
        if asked != Some(false) && near::find(name)?.is_none() && siblings::would(name).is_ok() {
            ahead(o, g, sure)?;
        }
        near::want(name, asked, o.plan)
    };
    // The siblings, each used where the photos call for it (near.rs). What they write goes to `work`.
    // vfold, which few sets need, is fetched where that is known; a VFOLD that names nothing is said now.
    if o.fold != Some(0) {
        near::find("vfold")?;
    }
    let vsky = want("vsky", o.sky, g, &mut sure)?;
    // Photos exposed alike leave vppisp nothing to do: not worth a download.
    let idle = o.ppisp.is_none() && clips.is_empty() && near::find("vppisp")?.is_none() && near::alike(&paths);
    let vppisp = if idle { None } else { want("vppisp", o.ppisp, g, &mut sure)? };
    if sure && !o.plan {
        (total, free) = memory(g)?; // other programs did not wait for the downloads
    }
    t_all += t_fetch.elapsed();
    let limit = plan::pass_limit(budget);
    if !o.quiet {
        say(&format!("vloopmap {} - LoopMap on {}", env!("CARGO_PKG_VERSION"), g.name));
    }

    // Video: the frames that stand for it are taken before anything is
    // surveyed, as many as the card works quickly at the full size.
    let mut filmed = String::from("no");
    // A plan decodes nothing: the frames it counts have a size and no file yet.
    let mut unwritten: Option<Vec<(u32, u32)>> = None;
    if let Some(tools) = &tools {
        let heads = clips.iter().map(|c| video::probe(tools, c)).collect::<R<Vec<_>>>()?;
        let (cw, ch) = heads[0].shown();
        let (h0, w0) = img::size(ch as usize, cw as usize, plan::SIZES[0]);
        let count = o.frames.unwrap_or_else(|| plan::quick_count(h0, w0, g.speed, limit).saturating_sub(paths.len())).max(2);
        let dir = out_dir.join("frames");
        let per_clip: Vec<Vec<PathBuf>> = if o.plan {
            // About as many as a run would take, under the names it would give them.
            let each = (count / heads.len()).max(2);
            let made: Vec<Vec<PathBuf>> = heads.iter().enumerate().map(|(k, c)| (0..each.min(c.count.max(2))).map(|i| dir.join(format!("video{k}_{i:06}.jpg"))).collect()).collect();
            say(&format!(
                "{} video(s): the plan below takes {} frames from them. How many a run takes is for its look at every frame to say: about {count} at most{}",
                heads.len(),
                made.iter().map(Vec::len).sum::<usize>(),
                if o.frames.is_some() { ", as --frames asks" } else { ", which keeps a pass quick at the full size" }
            ));
            let mut sizes = Vec::new();
            let mut k = 0;
            for s in &sources {
                match s {
                    Source::Photo(p) => sizes.push(exif::info(p)?.upright()),
                    Source::Clip(_) => {
                        sizes.extend(std::iter::repeat_n(heads[k].shown(), made[k].len()));
                        k += 1;
                    }
                }
            }
            unwritten = Some(sizes);
            filmed = "planned".into();
            made
        } else {
            let taken = video::take(tools, &heads, &dir, count, o.frames.is_some(), o.step, !o.no_thin)?;
            filmed = taken.note;
            taken.frames
        };
        // A video's frames stand in the order where the video was named.
        let mut each = per_clip.into_iter();
        paths = sources
            .iter()
            .flat_map(|s| match s {
                Source::Photo(p) => vec![p.clone()],
                Source::Clip(_) => each.next().unwrap_or_default(),
            })
            .collect();
        if paths.len() < 2 {
            return Err(format!("the video gave {} frame(s): a reconstruction needs two views at least", paths.len()));
        }
    }

    // One grid for every photo, in the shape most of them have; a photo held
    // the other way gets it turned a quarter.
    let mut sv = survey(&paths, unwritten.as_deref(), o.stretch)?;
    // A set too large to work whole at a size worth having: the views that
    // cover it, at the full size. Photos named one by one or in a list are
    // the set that was asked for, and so are frames counted by --frames.
    let mut folded = String::from("no");
    let whole = (matches!(&input, Input::Dir(_) | Input::Many(_)) || !clips.is_empty()) && (o.frames.is_none() || o.fold.is_some());
    let folder = match &input {
        Input::Dir(d) if clips.is_empty() => Some(d.as_path()),
        _ => None,
    };
    if let (true, true, None) = (o.fold != Some(0), whole, o.size) {
        let (all, (sh, sw)) = (paths.len(), (sv.shape.1 as usize, sv.shape.0 as usize));
        let (h0, w0) = img::size(sh, sw, plan::SIZES[0]);
        let keep = o.fold.unwrap_or_else(|| plan::quick_count(h0, w0, g.speed, limit));
        let small = plan::quick_size(all, sh, sw, g.speed, limit);
        let t_fetch = Instant::now();
        let vfold = if all > keep && (o.fold.is_some() || small < plan::FOLD_BELOW) { want("vfold", o.fold.map(|_| true), g, &mut sure)? } else { None };
        t_all += t_fetch.elapsed();
        if let Some(vfold) = &vfold {
            say(&format!(
                "{all} photos would be worked at {small} to keep a pass under {limit:.0} s: vfold picks the {keep} that cover the set, for the full size (vloopmap --no-fold works them all)"
            ));
            if o.plan {
                say(&format!("the plan below is for the first {keep}; which {keep} is for vfold to say"));
                paths.truncate(keep);
                if let Some(sizes) = &mut unwritten {
                    sizes.truncate(keep);
                }
            } else {
                std::fs::create_dir_all(&work).map_err(|e| format!("cannot make {}: {}", work.display(), fsx::explain(&e)))?;
                match near::fold(vfold, folder, &paths, keep, budget.map(|b| plan::fold_most(b, siblings::on_cpu(vfold))), &work) {
                    Ok(picked) => paths = picked,
                    Err(e) => say(&format!("vfold did not do it ({e}): working them all")),
                }
            }
            if paths.len() != all {
                sv = survey(&paths, unwritten.as_deref(), o.stretch)?;
                folded = format!("{} of {all}", paths.len());
            }
        }
    }
    // A circular fisheye: the model sees ordinary views drawn from the photos, not the photos.
    let mut flat = String::from("no");
    // The fisheye photos as they were taken, their size, and how the flat views were drawn from them.
    let mut fish: Option<(Vec<PathBuf>, Vec<(u32, u32)>, refine::Fish)> = None;
    if o.fisheye != Some(0) {
        if let Some(d) = fisheye::find(&paths, &sv.sizes) {
            let across = o.fisheye.unwrap_or(180).clamp(120, 240) as f64;
            let (side, f) = fisheye::view(d, across);
            let dir = out_dir.join("flat");
            say(&format!(
                "fisheye: the photos are a disc of light {:.0} px across in a black frame, taken as a lens that sees {across:.0} degrees across it (--fisheye says otherwise, --no-fisheye works them as they are). They are drawn again as ordinary views 110 degrees wide, {side}x{side} at a focal length of {f:.0} px, in {}; what the lens saw further out is not used",
                2.0 * d.r,
                dir.display()
            ));
            if !o.plan {
                let t0 = Instant::now();
                fish = Some((paths.clone(), sv.sizes.clone(), refine::Fish { cx: d.cx, cy: d.cy, f, side, r: d.r }));
                paths = fisheye::flatten(&paths, d, across, &dir)?;
                say(&format!("  {} photos drawn again in {:.1} s", paths.len(), t0.elapsed().as_secs_f64()));
            }
            sv.sizes = vec![(side as u32, side as u32); paths.len()];
            if !o.plan {
                sv = img::survey(&paths, o.stretch)?;
            }
            flat = format!("{across:.0} degrees, {side}x{side}");
        }
    }
    // Panoramas: the model sees the six faces of a cube about each, and the
    // refinement holds the six together as the one camera they are.
    let mut rig: Option<refine::Rig> = None;
    if fish.is_none() && o.pano != Some(false) && pano::all(&sv.sizes) {
        if sv.sizes.iter().any(|s| *s != sv.sizes[0]) {
            return Err("the panoramas are not all one size".into());
        }
        let side = pano::side(sv.sizes[0].0);
        let dir = out_dir.join("faces");
        say(&format!(
            "panoramas: every photo is twice as wide as it is high, taken as a whole sphere (--no-pano works them as they are). Each is drawn as the six faces of a cube about the camera, {side}x{side} and 90 degrees wide, in {}; the six are held together as one camera",
            dir.display()
        ));
        if !o.plan {
            let t0 = Instant::now();
            paths = pano::faces(&paths, &sv.sizes, &dir)?;
            say(&format!("  {} faces drawn in {:.1} s", paths.len(), t0.elapsed().as_secs_f64()));
            sv = img::survey(&paths, o.stretch)?;
            rig = Some(refine::Rig { turns: pano::TURNS.to_vec(), f: side as f64 / 2.0, side });
        } else {
            sv.sizes = vec![(side as u32, side as u32); paths.len() * 6];
        }
        flat = format!("panoramas, six faces of {side}x{side}");
    }
    let p = shape(&w, o, if o.plan && flat.starts_with("panoramas") { paths.len() * 6 } else { paths.len() }, (sv.shape.1 as usize, sv.shape.0 as usize), free, total, g.speed, limit)?;
    let geom = p.geom;
    let first = paths[0].clone();
    let passes = o.passes.unwrap_or(plan::PASSES);
    let cutoff = o.cutoff.unwrap_or(0.2);
    let conf = o.conf.unwrap_or(0.03);
    let dims: Vec<(usize, usize)> = sv.turned.iter().map(|t| geom.hw(*t)).collect();
    let across = sv.turned.iter().filter(|t| **t).count();
    say(&format!(
        "{} photos, worked at {}x{}{}: {} tokens",
        geom.f,
        geom.w,
        geom.h,
        if across > 0 { format!(" ({across} held the other way, at {}x{})", geom.h, geom.w) } else { String::new() },
        geom.n()
    ));
    if sv.odd > 0 {
        say(&format!(
            "{} of them are not {}x{} in shape like the rest: {}",
            sv.odd,
            sv.shape.0,
            sv.shape.1,
            if o.stretch { "each is squeezed onto that shape, as --stretch asks" } else { "the middle of each is used, cut to that shape (--stretch squeezes the whole photo instead)" }
        ));
    }
    say(&format!(
        "card: {} of {} free; this run peaks at {} (encoder {}, loop {}, heads {}), and {} of RAM",
        gib(free),
        gib(total),
        gib(p.peak()),
        gib(p.need[0]),
        gib(p.need[1]),
        gib(p.need[2].max(p.need[3])),
        gib(p.ram)
    ));
    let est = p.pass_seconds(g.speed);
    if est > 5.0 {
        say(&format!(
            "a pass takes about {est:.0} s {} (the cost grows with the square of the photo count); {}",
            if g.speed == (1.0, 1.0) { "on an RTX 4060 Ti" } else { "on this card, by a measurement at the start" },
            if o.fixed { format!("{passes} passes, as asked") } else { format!(
                    "it stops when the result settles or the passes stop converging, usually after 4 to 8, at most {passes}{}",
                    budget.map_or(String::new(), |b| {
                        // Three passes are run whatever the clock says: what they and the steps around them come to.
                        let least = t_all.elapsed().as_secs_f64() + geom.f as f64 * (vsky.as_deref().map_or(0.05, |v| plan::sky_seconds(siblings::on_cpu(v))) + if vmask.is_some() { 0.25 } else { 0.0 }) + 3.0 * est + plan::after_passes(geom.f, vppisp.is_some());
                        if least > b {
                            format!("; three passes and the steps around them take about {:.0} minutes here, more than the {:.0} asked for (fewer photos or a smaller --size keep to it)", least / 60.0, b / 60.0)
                        } else {
                            format!("; the whole run is held inside {:.0} minutes", b / 60.0)
                        }
                    })
                ) }
        ));
    }
    for (tool, does, without) in [
        (&vsky, "with vsky: sky stays out of the points", "--no-sky leaves it in"),
        (&vmask, "with vmask: people and their bags stay out of the points", "--no-people leaves them in"),
        (&vppisp, "with vppisp: exposure and colour are evened out where they differ", "--no-ppisp leaves them as shot"),
    ] {
        if tool.is_some() {
            say(&format!("{does} ({without})"));
        }
        if tool.as_deref().is_some_and(siblings::on_cpu) {
            say(&format!("  {}", siblings::ON_CPU));
        }
    }
    // A full disk after the last pass would waste the whole run: say so now.
    let formats = post::parse_formats(o.formats.as_deref().unwrap_or("all"))?;
    let points = ((geom.f * geom.h * geom.w) as f64 * (1.0 - conf as f64)) as usize;
    let (clouds, copies) = output_bytes(points, &formats, &paths);
    // While it runs, vppisp's evened photos sit in the working folder: about the photos over again.
    // With people left out, so does a second cloud that still has them (near.rs, `even`).
    let prep = if vppisp.is_some() { output_bytes(0, &["colmap"], &paths).1 + if vmask.is_some() { 15 * (geom.f * geom.h * geom.w) as u64 } else { 0 } } else { 0 };
    let disk = plan::disk_free(&out_dir);
    // Weights a plan did not find have to fit too, and stay where they are put.
    let stay = if o.plan && absent { needs::weights_fit(&out_dir)? } else { 0 };
    say(&format!(
        "output: {} (about {}{}{}{})",
        out_dir.display(),
        gib((clouds + copies) as usize),
        if copies > 0 { format!(", {} of it copies of the photos", gib(copies as usize)) } else { String::new() },
        if prep > 0 { format!(", and up to {} more while it runs", gib(prep as usize)) } else { String::new() },
        disk.map_or(String::new(), |d| format!("; {} free there", gib(d as usize)))
    ));
    if disk.is_some_and(|d| clouds + copies + prep + stay > d) {
        let bare = output_bytes(points, &[], &paths).0;
        return Err(format!(
            "not enough disk: the output needs about {}{} and {} are free where {} would go. Another place (-o), or fewer exports (-f; -f none writes {}){}",
            gib((clouds + copies + prep) as usize),
            if stay > 0 { format!(", the weights {},", gib(stay as usize)) } else { String::new() },
            gib(disk.unwrap() as usize),
            out_dir.display(),
            gib(bare as usize),
            if prep > 0 { format!(", or --no-ppisp ({} of it are vppisp's working copies)", gib(prep as usize)) } else { String::new() }
        ));
    }
    if o.plan {
        return Ok(out_dir);
    }

    let long = geom.w.max(geom.h);
    if vsky.is_some() || vmask.is_some() || vppisp.is_some() {
        std::fs::create_dir_all(&work).map_err(|e| format!("cannot make {}: {}", work.display(), fsx::explain(&e)))?;
    }
    // A sibling that fails costs its own step, not the run.
    let photos = near::Photos { paths: &paths, sv: &sv, long, work: &work };
    let sky = vsky.as_ref().and_then(|v| {
        near::sky(v, &photos).unwrap_or_else(|e| {
            say(&format!("vsky did not do it ({e}): the sky stays in"));
            None
        })
    });
    let mut peopled = if vmask.is_some() { "none found" } else { "no" };
    let people = vmask.as_ref().and_then(|v| {
        near::people(v, &photos, &dims, o.people_conf.unwrap_or(near::PEOPLE_CONF), o.people_margin.unwrap_or(near::PEOPLE_MARGIN)).unwrap_or_else(|e| {
            say(&format!("vmask did not do it ({e}): the people stay in"));
            peopled = "failed";
            None
        })
    });
    let (people, alone) = people.unzip();
    if people.is_some() {
        peopled = "yes";
    }

    let t0 = Instant::now();
    let (h, wd, mut rgb) = img::load_all(&paths, &sv, long)?;
    if (h, wd) != (geom.h, geom.w) {
        return Err(format!("the photos came out {wd}x{h}, the plan said {}x{}", geom.w, geom.h));
    }
    say(&format!("photos read in {:.1} s", t0.elapsed().as_secs_f64()));

    let t0 = Instant::now();
    let x0 = g.alloc(geom.n() * D * 4)?;
    model::encode(g, &mut w, geom, &sv.turned, x0.ptr, p.chunk, p.cap, &mut |which| {
        let (h, wd) = dims[which[0]];
        Ok(img::planar(&rgb, which, h, wd))
    })?;
    let mut lp = Loop::new(g, &mut w, geom, &sv.turned, x0, p.cap)?;
    g.sync()?;
    say(&format!("encoder {:.1} s", t0.elapsed().as_secs_f64()));

    let t_loop = Instant::now();
    let mut signals: Vec<f32> = Vec::new();
    let mut why = format!("{passes} passes, as asked");
    for k in 1..=passes {
        let t0 = Instant::now();
        let signal = lp.pass(g)?;
        g.sync()?;
        let dt = t0.elapsed().as_secs_f64();
        match signal {
            Some(s) => {
                say(&format!("pass {k:<2} {dt:.2} s  latent moved {s:.3}"));
                if !s.is_finite() {
                    return Err("the latent is no longer a finite number: the reconstruction diverged".into());
                }
                signals.push(s);
                if !o.fixed && s < cutoff {
                    why = format!("settled after {k} passes (moved {s:.3}, under {cutoff})");
                    break;
                }
                if !o.fixed && plan::stalled(&signals) {
                    why = format!("stopped after {k} passes: they have stopped converging (moved {s:.3}, not a tenth under the pass before; --fixed runs every pass of -k)");
                    break;
                }
            }
            None => say(&format!("pass {k:<2} {dt:.2} s")),
        }
        // The clock: three passes make a reconstruction; past that, one more must fit.
        if let (Some(b), false, true) = (budget, o.fixed, k >= 3 && k < passes) {
            if t_all.elapsed().as_secs_f64() + dt + plan::after_passes(geom.f, vppisp.is_some()) > b {
                why = format!("stopped after {k} passes: another would take the run past {:.0} minutes (--minutes sets the limit)", b / 60.0);
                break;
            }
        }
        if k == passes && !o.fixed && passes > 1 {
            why = format!("stopped at the limit of {passes} passes (still moving {:.3}; -k raises the limit)", signals.last().copied().unwrap_or(0.0));
        }
    }
    let done = lp.passes;
    let loop_s = t_loop.elapsed().as_secs_f64();
    say(&why);
    let taps = lp.finish(g);

    let t0 = Instant::now();
    let enc = heads::camera(g, &mut w, geom, &taps)?;
    let mut cams = out::cameras(&enc, &dims)?;
    // Square pixels and one focal length a lens setting, in pixels of the whole photo.
    let to_full: Vec<(f64, f64)> = (0..geom.f).map(|i| (sv.crops[i].w as f64 / dims[i].1 as f64, sv.crops[i].h as f64 / dims[i].0 as f64)).collect();
    let full: Vec<(f64, f64)> = cams.iter().zip(&to_full).map(|(c, s)| (c.k[0] * s.0, c.k[4] * s.1)).collect();
    let mm: Vec<Option<f32>> = paths.iter().map(|p| exif::focal_mm(p)).collect();
    let body: Vec<Option<String>> = paths.iter().map(|p| exif::body(p)).collect();
    let (focal, lens, by_exif, by_median, found) = refine::settle(&full, &sv.sizes, &mm, &body);
    for (c, (f, s)) in cams.iter_mut().zip(focal.iter().zip(&to_full)) {
        (c.k[0], c.k[4]) = (f / s.0, f / s.1);
    }
    // A cube's faces have the lens they were drawn with, whatever the model makes of them.
    let lens = if rig.is_some() { vec![0; geom.f] } else { lens };
    if let Some(r) = &rig {
        let mid = (r.side as f64 - 1.0) / 2.0;
        for (i, c) in cams.iter_mut().enumerate() {
            let (cr, sx, sy) = (&sv.crops[i], 1.0 / to_full[i].0, 1.0 / to_full[i].1);
            (c.k[0], c.k[4]) = (r.f * sx, r.f * sy);
            (c.k[2], c.k[5]) = ((mid - cr.x0 as f64 + 0.5) * sx, (mid - cr.y0 as f64 + 0.5) * sy);
        }
        say("lenses: the faces are 90 degrees wide as drawn; nothing of them is fitted");
    } else {
    say(&format!("lenses: {} in {} cameras, by the photos' tags where the model agrees with them; square pixels; focal length of {by_exif} photos from their tag, {by_median} from photos like them, {} their own", lens.iter().max().map_or(0, |g| g + 1), found.len(), geom.f - by_exif - by_median));
    for line in &found {
        say(&format!("  {line}"));
    }
    }
    let mut depths: Vec<Vec<f32>> = Vec::with_capacity(geom.f);
    let mut doubts: Vec<Vec<u16>> = Vec::with_capacity(geom.f);
    // The doubts the cameras are refined by, when people are left out: without
    // the margin around them. What stands beside somebody can be all that ties
    // a few photos to the rest (four of 23 went twice as far off with it).
    let mut matched: Vec<Vec<u16>> = Vec::new();
    // The doubts of the people's pixels and their margin, for vppisp (near.rs, `even`).
    let mut theirs: Vec<Vec<u16>> = Vec::new();
    heads::depth(g, &mut w, geom, &sv.turned, &taps, &mut |f, d| {
        let mut q = keep::doubts(d, dims[f].0, dims[f].1);
        let sky_at = |i: usize| sky.as_ref().is_some_and(|s| s[f][i]);
        if let (Some(people), true) = (&people, vppisp.is_some()) {
            theirs.push(q.iter().enumerate().map(|(i, q)| if people[f][i] && !sky_at(i) { *q } else { u16::MAX }).collect());
        }
        if let Some(alone) = &alone {
            matched.push(q.iter().enumerate().map(|(i, q)| if sky_at(i) || alone[f][i] { u16::MAX } else { *q }).collect());
        }
        // Sky is no point, however sure its depth looks; nor is who walked through.
        for gone in [&sky, &people].into_iter().flatten() {
            q.iter_mut().zip(&gone[f]).filter(|(_, g)| **g).for_each(|(q, _)| *q = u16::MAX);
        }
        doubts.push(q);
        depths.push(d.to_vec());
        Ok(())
    })?;
    drop(taps);
    say(&format!("cameras and depth {:.1} s", t0.elapsed().as_secs_f64()));

    let pixels = geom.f * h * wd;
    let unusable = doubts.iter().flatten().filter(|v| **v == u16::MAX).count();
    if unusable == pixels {
        return Err("no pixel has a usable depth: the reconstruction diverged".into());
    }
    let (limit, count) = keep::cut(&doubts, conf);
    let mut refined = "off".to_string();
    let mut fish_lens: Vec<[f64; 6]> = Vec::new();
    if o.refine != Some(false) && geom.f >= 2 {
        let t0 = Instant::now();
        refined = match refine::run(&refine::Job { paths: &paths, crops: &sv.crops, dims: &dims, depths: &depths, doubts: if matched.is_empty() { &doubts } else { &matched }, limit, groups: &lens, fish: fish.as_ref().map(|f| f.2), taken: fish.as_ref().map_or(&[], |f| &f.0), taken_sizes: fish.as_ref().map_or(&[], |f| &f.1), rig: rig.as_ref() }, &mut cams) {
            Ok((what, fitted)) => {
                say(&format!("cameras refined in {:.1} s: {what}", t0.elapsed().as_secs_f64()));
                if let (Some(l), Some(fz)) = (fitted.first(), &fish) {
                    say(&format!(
                        "  the fisheye lens: {:.1} px a radian ({:.0} degrees across the disc), its middle {:.1}, {:.1} px from the disc's, k1 {:.4}, k2 {:.4}",
                        l[0],
                        (2.0 * fz.2.f * std::f64::consts::FRAC_PI_2 / l[0]).to_degrees(),
                        l[2] - fz.2.cx,
                        l[3] - fz.2.cy,
                        l[4],
                        l[5]
                    ));
                }
                fish_lens = fitted;
                what
            }
            Err(e) => {
                say(&format!("cameras left as the model gave them: {e}"));
                format!("no ({e})")
            }
        };
    }
    let (mut xyz, mut colours) = out::cloud(&cams, &depths, &doubts, limit, count, &rgb, &dims)?;
    let count = xyz.len();
    if count == 0 {
        return Err(format!("-c {conf} leaves no points: lower it"));
    }
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("cannot make {}: {}", out_dir.display(), fsx::explain(&e)))?;
    export::ply(&out_dir.join("scene.ply"), &export::Pts { xyz: &xyz, rgb: &colours, r: m3::IDENT })?;
    out::write_poses(&out_dir.join("poses.json"), &cams)?;
    // The photos behind poses.json, in its order: poses.json carries no names.
    let listed = out_dir.join("frames.txt");
    if !matches!(&input, Input::List(l) if *l == listed) {
        fsx::write_text(&listed, &paths.iter().map(|p| format!("{}\n", p.display())).collect::<String>())?;
    }
    let left = match (&sky, &people) {
        (Some(_), Some(_)) => "are sky or people or ",
        (Some(_), None) => "are sky or ",
        (None, Some(_)) => "are people or ",
        (None, None) => "",
    };
    say(&format!("{count} points of {pixels} pixels in scene.ply{}", if unusable > 0 { format!(" ({unusable} pixels {}had no usable depth)", left) } else { String::new() }));

    // Exposure and colour, fitted on the cameras and points just made. The
    // geometry stands; the points take their colours from the evened photos,
    // and the camera exports refer to those.
    let mut evened = "no";
    let stood = if theirs.is_empty() {
        Vec::new()
    } else {
        // Every usable one of them: an edge in doubt hides what is behind it too.
        let n = theirs.iter().flatten().filter(|q| **q != u16::MAX).count();
        out::cloud(&cams, &depths, &theirs, u16::MAX as u32, n, &rgb, &dims)?.0
    };
    drop(theirs);
    let fixed = vppisp.as_ref().and_then(|v| {
        let r = near::Run { paths: &paths, sv: &sv, cams: &cams, dims: &dims, long, out: &out_dir, work: &work, xyz: &xyz, rgb: &colours, people: &stood };
        near::even(v, &r, o.ppisp == Some(true)).unwrap_or_else(|e| {
            say(&format!("vppisp did not do it ({e}): colours stay as shot"));
            None
        })
    });
    if let Some(fixed) = fixed {
        // The evened photos are upright copies: the same sizes, so the same crops and turns.
        let sv2 = img::survey(&fixed, o.stretch)?;
        if sv2.sizes == sv.sizes {
            rgb = img::load_all(&fixed, &sv2, long)?.2;
            drop((xyz, colours));
            (xyz, colours) = out::cloud(&cams, &depths, &doubts, limit, count, &rgb, &dims)?;
            export::ply(&out_dir.join("scene.ply"), &export::Pts { xyz: &xyz, rgb: &colours, r: m3::IDENT })?;
            (paths, sv, evened) = (fixed, sv2, "yes");
        } else {
            say("vppisp's photos are not the size of the originals: colours stay as shot");
        }
    }
    drop((depths, doubts, rgb, stood));

    // The exports. A failure here is reported after run.txt is written: the
    // reconstruction itself is on disk and worth a record.
    let mut exports = Ok(());
    if !formats.is_empty() {
        let t0 = Instant::now();
        let worked: Vec<(u32, u32)> = dims.iter().map(|d| (d.1 as u32, d.0 as u32)).collect();
        exports = post::run(&post::Job { out: &out_dir, images: &paths, formats: &formats, work: &worked, crops: &sv.crops, poses: &cams, xyz: &xyz, rgb: &colours });
        say(&format!("exports {:.1} s", t0.elapsed().as_secs_f64()));
        if let (true, true, Some((photos, sizes, _))) = (exports.is_ok(), formats.contains(&"colmap") && !fish_lens.is_empty(), &fish) {
            // A photo stored turned would need its camera rolled: those sets keep the flat views only.
            if photos.iter().all(|p| exif::info(p).map_or(true, |i| i.orientation == 1)) {
                match fisheye::dataset(&out_dir, photos, sizes, &fish_lens) {
                    Ok(root) => say(&format!("  {}  the fisheye photos as taken, with the lens fitted (OPENCV_FISHEYE), for a trainer that reads one", root.display())),
                    Err(e) => say(&format!("  the fisheye dataset was not written: {e}")),
                }
            } else {
                say("  the fisheye dataset was not written: some photos are stored turned");
            }
        }
    }
    // The working folder is scaffolding: the exports hold their own copies of the photos.
    if exports.is_ok() && !o.keep_prep {
        let _ = std::fs::remove_dir_all(&work);
    }

    let total_s = t_all.elapsed().as_secs_f64();
    let record = format!(
        "vloopmap {}\ncard = {}\nweights = {}\nphotos = {}\nfrom_video = {}\npicked_by_vfold = {}\nsky_left_out = {}\npeople_left_out = {}\nexposure_evened = {}\ndrawn_again = {}\ncameras_refined = {}\nfirst = {}\nsize = {}x{}\nturned = {}\ntokens = {}\npasses = {}\nstopped = {}\nsignals = {}\nconf = {}\npoints = {}\npixels = {}\nformats = {}\nexports = {}\npeak_vram_mib = {}\nloop_seconds = {:.2}\nseconds = {:.2}\n",
        env!("CARGO_PKG_VERSION"),
        g.name,
        weights_path.display(),
        geom.f,
        filmed,
        folded,
        if sky.is_some() { "yes" } else { "no" },
        peopled,
        evened,
        flat,
        refined,
        first.display(),
        wd,
        h,
        across,
        geom.n(),
        done,
        why,
        signals.iter().map(|s| format!("{s:.4}")).collect::<Vec<_>>().join(" "),
        conf,
        count,
        pixels,
        if formats.is_empty() { "none".to_string() } else { formats.join(",") },
        exports.as_ref().err().map_or("ok", String::as_str),
        g.peak.get() / MIB,
        loop_s,
        total_s
    );
    fsx::write_text(&out_dir.join("run.txt"), &record)?;
    exports?;
    say(&format!("done in {total_s:.1} s, {} MiB at the peak", g.peak.get() / MIB));
    Ok(out_dir)
}
