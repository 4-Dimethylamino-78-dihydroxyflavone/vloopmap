//! The command line and the settings file. Hand-rolled: a dozen options do
//! not need a parser crate.

use crate::frames::is_image_name;
use crate::video::is_video_name;
use std::path::{Path, PathBuf};

pub const HELP: &str = "\
vloopmap - photos in, point cloud and camera poses out (LoopMap, natively on an NVIDIA card)

USAGE
  vloopmap <folder | list.txt | image... | video...> [output]
  vloopmap <folder | list.txt | image | video>... -o <output>   several inputs, one set
  vloopmap --fetch                                           gather all it can need beside it and exit
  vloopmap --convert <model.safetensors> [weights.loopmap]   make the weight file oneself
  vloopmap --plan <input...>                                 say what would run and exit

OPTIONS
  -o, --out <dir>         output folder (default: beside the input, <input>_out_loopmap)
  -s, --size <px>         long side the photos are worked at, a multiple of 16. Not given:
                          512, stepped down as far as 256 while the card is short or a
                          pass would take over a minute
  -k, --passes <N>        most passes through the aggregator (default 32). A run stops
                          before that when the result settles (3 to 8 passes) or when
                          the passes stop converging (many large handheld sets, 4 to 8)
      --fixed             run exactly -k passes, neither stopping rule
      --cutoff <x>        stop once the latent moves less than this between passes (default 0.2)
  -c, --conf <0-1>        leave this fraction of the least trusted points out of scene.ply
                          (default 0.03; 0 keeps every pixel)
  -f, --formats <list>    exports besides scene.ply and poses.json, comma separated:
                          ply, glb, las, colmap, transforms, all, none (default: all)
      --frames <N>        frames taken from video, in all (default: as many as keep a
                          pass under a minute at 512). A video is read through ffmpeg:
                          every frame is looked at small, and one is taken each time
                          the picture has moved a set share of the frame, the sharpest
                          of those about that moment. They are written, full size, to
                          <output>/frames, with frames.tsv saying what each one is
      --move <x>          the share of the frame the picture moves between two frames
                          taken, such as 0.15 (not given: the step that gives
                          --frames; with neither, that step held between 0.05 and
                          0.3). `vloopmap frames <video>` says what each step takes
      --no-thin           take a video's frames alike all through. As it is, where the
                          picture slides by as one piece (a flat side close up, the
                          camera turning where it stands) frames are taken further
                          apart, up to a whole frame: such a stretch shows much
                          movement and little of where the camera is
      --fold <N>          views vfold picks from a set too large to work whole
                          (default: as many as keep a pass under a minute at 512).
                          With a video it keeps N of the frames taken: --frames 400
                          --fold 200 takes twice the frames and keeps the half that
                          cover the scene
      --no-fold           work every photo, at whatever size that takes
      --minutes <N>       hold the whole run inside this (default 30; 0: no limit). The
                          passes end when another would not fit, and a folder of
                          thousands is thinned evenly before vfold reads it
      --sky / --no-sky    leave the sky out of the points (vsky finds it)
      --people            leave the people and the bags they carry out of the points (vmask
                          finds them). Only when asked for: they may be what was
                          photographed, and a statue can pass for one. --no-people
                          undoes a settings file's
      --people-margin <%> how far around them is left out too, in percent of the photo's
                          long side (default 2; 0 to 20), or of a panorama's cube
                          face, where it stops at the face's edge. Raise it when edges
                          of them stay behind. Asks for --people by itself
      --people-conf <x>   how sure vmask has to be, 0.05 to 1 (default 0.08). Lower takes
                          more: clothes over an arm, reflections, and more that is no
                          person; 0.25 is vmask's own. Asks for --people by itself
      --ppisp / --no-ppisp  even out exposure and colour across the photos (vppisp)
                          vfold, vsky and vppisp are used only where the photos call
                          for them: found beside vloopmap, in a checkout next to it or
                          on PATH, else (on Windows) their releases are downloaded
                          once. --sky and --ppisp insist on them
      --fisheye <deg>     how wide a circular fisheye sees across its disc of light (180
                          when not given). Such photos are found by their black frame
                          and drawn again as ordinary wide views before the model sees
                          them; --no-fisheye works them as they are
      --no-pano           work photos twice as wide as high as they are. Otherwise they
                          are taken as panoramas of a whole sphere (a 360 camera's)
                          and drawn as the six faces of a cube before the model sees
                          them, the six held together as one camera
      --no-refine         leave the cameras as the model gave them. Otherwise they are
                          adjusted on matches between the photos, found with the
                          model's own depth (seconds; trainers need it)
      --keep-prep         keep the working folder (<output>/prep: masks, corrected photos)
      --stretch           squeeze a photo of another shape than most onto the grid whole,
                          instead of using its middle cut to that shape (a photo held
                          the other way is no other shape: it is always used whole)
  -w, --weights <path>    weights.loopmap             (env VLOOPMAP_WEIGHTS)
      --fetch             make the folder vloopmap is in complete, and exit: the weights
                          (2.8 GB), the sibling tools and ffmpeg are put there, copied
                          or downloaded, also where this machine has them elsewhere.
                          The folder then works on a machine with no network. A run by
                          itself downloads only what it needs and finds nowhere, once
                          it knows that it can go ahead
      --no-fetch          download nothing (env V_NO_FETCH=1). V_FETCH_FROM names a
                          folder or an address that holds the files instead
      --backend <which>   auto (default), cuda, vulkan or vulkan-plain: how the card is
                          reached. CUDA is the quicker; vulkan is for cards it does not
                          run on, and is in builds made with --features vulkan.
                          vulkan-plain leaves the tensor cores alone
      --vram <MiB>        plan for this much free video memory instead of asking the card
      --vram              alone: print the card's total,free in MiB and exit
      --plan              show what would run, and be downloaded first, and exit
      --config <path>     settings file (default: vloopmap.cfg beside the executable)
      --init              write a commented vloopmap.cfg beside the executable and exit
  -y, --yes               do not ask before downloading the weights, the one thing asked
  -b                      no banner
  -h, --help              this text
  -V, --version           version
  --                      everything after this is a path, even if it starts with -

  vloopmap check [seconds]       run every GPU kernel against the CPU; with a number,
                                 then repeat the two heavy ones that long and compare
                                 every result (worth doing once on a new card or driver)
  vloopmap bench                 time the heavy kernels on this card
  vloopmap parity <dump dir>     compare each stage with Meta's code (tools/ref_dump.py)
  vloopmap up <output> [ply]     find up again for a finished run and say how; with a
                                 second path, write the upright cloud there
  vloopmap frames <video> [tsv]  look at every frame of a video and say how far the
                                 picture moves in it; with a second path, write each
                                 frame's sharpness and place there
  vloopmap trial blur|cams|pairs|against ...  the trials behind the way frames are
                                 taken from a video (src/trial.rs says how they are run)

OUTPUT
  <out>/scene.ply   binary little endian: float x y z, uchar red green blue
  <out>/poses.json  per photo: camera-to-world 4x4 and intrinsics 3x3 at the working size,
                    OpenCV axes, the first photo's camera at the origin
  <out>/frames.txt  the photos, in the order of poses.json
  <out>/run.txt     what was run and how it went
  and with -f (all of them unless told otherwise), turned so that up is up:
  <out>/scene_upright.ply, scene.glb, scene_upright.glb, scene_upright.las (Z up)
  <out>/colmap/sparse/0/ and colmap/images/   COLMAP text model at the photos' full size
  <out>/transforms.json, poses_upright.json
  stdout  the output folder, one line, on success
  stderr  everything else, prefixed [vloopmap]
  exit    0 on success, 1 on any failure

The model and its weights are Meta's, under the FAIR Noncommercial Research License:
research use only, no commercial use of the tool or of what it produces. See NOTICE.
";

pub const CFG_TEMPLATE: &str = "\
# vloopmap.cfg - defaults for vloopmap. A line is `key = value`; # starts a comment.
# What is typed on the command line wins over this file.

# weights = C:\\models\\weights.loopmap
# size    = 512     # long side in pixels, a multiple of 16; given, it is never stepped down
# passes  = 32      # most passes through the aggregator
# cutoff  = 0.2     # stop once the latent moves less than this between passes
# conf    = 0.03    # fraction of the least trusted points left out of scene.ply
# formats = ply,glb,las,colmap,transforms   # exports besides scene.ply and poses.json; none for none
# vram    = 8000    # plan for this many MiB of free video memory
# The sibling tools, used where they can be had and where the photos call for them unless told here:
# frames  = 120     # frames taken from video, in all
# move    = 0.15    # the share of the frame the picture moves between two frames taken from video
# fold    = off     # or a number: the views vfold picks from a set too large to work whole
# minutes = 30      # the whole run is held inside this; 0 for no limit
# sky     = off     # on insists on vsky, off leaves the sky in
# people  = on      # vmask finds the people and they stay out of the points; left in unless on
# people-margin = 2    # percent of the photo's long side left out around them
# people-conf = 0.08   # how sure vmask has to be of a person, 0.05 to 1
# ppisp   = off     # on insists on vppisp, off leaves exposure and colour as shot
# refine  = off     # leave the cameras as the model gave them (they are adjusted otherwise)
# fisheye = 180     # degrees across a circular fisheye's disc; off works such photos as they are
# pano    = off     # work photos twice as wide as high as they are, not as panoramas of a sphere
";

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Opts {
    /// Folders, lists, photos and videos, in the order given.
    pub inputs: Vec<String>,
    pub out: Option<String>,
    /// The output was the second path typed, with no -o before it.
    pub out_by_place: bool,
    /// Frames to take from video, in all.
    pub frames: Option<usize>,
    /// The share of the frame the picture moves between two frames taken.
    pub step: Option<f32>,
    /// Take a video's frames alike where its picture slides by as one piece too.
    pub no_thin: bool,
    pub size: Option<usize>,
    pub passes: Option<usize>,
    pub fixed: bool,
    pub cutoff: Option<f32>,
    pub conf: Option<f32>,
    pub stretch: bool,
    /// Views for vfold to pick; Some(0) is --no-fold.
    pub fold: Option<usize>,
    /// Minutes the whole run is held to; Some(0) is no limit.
    pub minutes: Option<u32>,
    /// Some(true) needs the tool, Some(false) leaves it out, None takes it when it is there.
    pub sky: Option<bool>,
    pub ppisp: Option<bool>,
    /// Some(true) leaves the people out and needs vmask; None leaves them in, unlike the two above.
    pub people: Option<bool>,
    /// Percent of the photo's long side that goes with them, all around.
    pub people_margin: Option<f32>,
    /// The lowest score that counts as a person.
    pub people_conf: Option<f32>,
    /// Degrees a circular fisheye sees across its disc; Some(0) leaves such photos as they are.
    pub fisheye: Option<u32>,
    /// Some(false) works photos twice as wide as high as they are, not as panoramas.
    pub pano: Option<bool>,
    /// Some(false) leaves the cameras as the model gave them.
    pub refine: Option<bool>,
    pub keep_prep: bool,
    pub formats: Option<String>,
    pub weights: Option<String>,
    /// Which driver reaches the card; set from --backend before the command is read.
    pub backend: crate::gpu::Backend,
    pub vram: Option<usize>,
    pub plan: bool,
    /// Bring everything a run can need and exit.
    pub fetch: bool,
    /// Download without asking.
    pub yes: bool,
    pub quiet: bool,
    pub config: Option<String>,
}

#[derive(Debug, PartialEq)]
pub enum Cmd {
    Run(Opts),
    Help,
    Version,
    Init(Option<String>),
    Convert(String, Option<String>),
    VramQuery,
    /// Seconds to repeat the two heavy kernels for, after checking each once.
    Check(f64),
    Bench,
    Parity(String, Option<String>),
    Up(String, Option<String>),
    /// A clip to measure, and where to write every frame's measurements.
    Frames(String, Option<String>),
    /// A trial of the way frames are taken from a video, and what it was given.
    Trial(Vec<String>),
}

fn num<T: std::str::FromStr>(flag: &str, v: &str, what: &str) -> Result<T, String> {
    v.parse().map_err(|_| format!("{flag} takes {what}, not {v:?}"))
}

/// `--backend <auto|cuda|vulkan>` taken out of the arguments, wherever it
/// stands: it applies to every command that opens the card.
pub fn backend(args: &[String]) -> Result<(Vec<String>, crate::gpu::Backend), String> {
    let mut rest = args.to_vec();
    let mut which = crate::gpu::Backend::Auto;
    while let Some(i) = rest.iter().position(|a| a == "--backend") {
        let v = rest.get(i + 1).ok_or("--backend needs auto, cuda or vulkan")?;
        which = crate::gpu::Backend::parse(v)?;
        rest.drain(i..i + 2);
    }
    Ok((rest, which))
}

/// `--no-fetch` taken out of the arguments, wherever it stands: it applies to
/// every command.
pub fn no_fetch(args: &[String]) -> (Vec<String>, bool) {
    let rest: Vec<String> = args.iter().filter(|a| *a != "--no-fetch").cloned().collect();
    let off = rest.len() < args.len();
    (rest, off)
}

pub fn parse(args: &[String]) -> Result<Cmd, String> {
    match args.first().map(String::as_str) {
        Some("check") if args.len() == 1 => return Ok(Cmd::Check(0.0)),
        Some("check") if args.len() == 2 => {
            return match args[1].parse::<f64>() {
                Ok(s) if (0.0..=3600.0).contains(&s) => Ok(Cmd::Check(s)),
                _ => Err(format!("check {}: expected a number of seconds", args[1])),
            };
        }
        Some("bench") if args.len() == 1 => return Ok(Cmd::Bench),
        Some("up") if (2..=3).contains(&args.len()) => return Ok(Cmd::Up(args[1].clone(), args.get(2).cloned())),
        Some("frames") if (2..=3).contains(&args.len()) && crate::video::is_video_name(&args[1]) => return Ok(Cmd::Frames(args[1].clone(), args.get(2).cloned())),
        Some("trial") if args.len() >= 3 && matches!(args[1].as_str(), "blur" | "cams" | "pairs" | "against") => return Ok(Cmd::Trial(args[1..].to_vec())),
        Some("parity") if (2..=3).contains(&args.len()) => return Ok(Cmd::Parity(args[1].clone(), args.get(2).cloned())),
        _ => {}
    }
    let mut o = Opts::default();
    let mut pos: Vec<String> = Vec::new();
    let (mut init, mut convert, mut vram_query) = (false, None, false);
    let mut i = 0;
    let mut paths_only = false;
    while i < args.len() {
        let a = args[i].as_str();
        i += 1;
        if paths_only || !a.starts_with('-') || a == "-" {
            pos.push(a.to_string());
            continue;
        }
        let mut val = |flag: &str| -> Result<String, String> {
            let v = args.get(i).cloned().ok_or_else(|| format!("{flag} needs a value"))?;
            i += 1;
            Ok(v)
        };
        match a {
            "--" => paths_only = true,
            "-h" | "--help" | "/?" => return Ok(Cmd::Help),
            "-V" | "--version" => return Ok(Cmd::Version),
            "-o" | "--out" => o.out = Some(val(a)?),
            "-s" | "--size" => o.size = Some(num(a, &val(a)?, "a number of pixels")?),
            "-k" | "--passes" | "--loop-steps" => o.passes = Some(num(a, &val(a)?, "a whole number")?),
            "--cutoff" => o.cutoff = Some(num(a, &val(a)?, "a number")?),
            "-c" | "--conf" => o.conf = Some(num(a, &val(a)?, "a number from 0 to 1")?),
            "-f" | "--formats" => o.formats = Some(val(a)?),
            "-w" | "--weights" => o.weights = Some(val(a)?),
            "--config" => o.config = Some(val(a)?),
            "--convert" => convert = Some(val(a)?),
            "--vram" => match args.get(i).and_then(|v| v.parse::<usize>().ok()) {
                Some(mib) => {
                    o.vram = Some(mib);
                    i += 1;
                }
                None => vram_query = true,
            },
            "--fixed" => o.fixed = true,
            "--stretch" => o.stretch = true,
            "--frames" => o.frames = Some(num(a, &val(a)?, "a number of frames")?),
            "--move" => o.step = Some(num(a, &val(a)?, "a share of the frame, such as 0.1")?),
            "--no-thin" => o.no_thin = true,
            "--fold" => o.fold = Some(num(a, &val(a)?, "a number of views")?),
            "--minutes" => o.minutes = Some(num(a, &val(a)?, "a whole number of minutes")?),
            "--no-fold" => o.fold = Some(0),
            "--sky" => o.sky = Some(true),
            "--no-sky" => o.sky = Some(false),
            "--people" => o.people = Some(true),
            "--no-people" => o.people = Some(false),
            "--people-margin" => (o.people, o.people_margin) = (Some(true), Some(num(a, &val(a)?, "a percentage, such as 3")?)),
            "--people-conf" => (o.people, o.people_conf) = (Some(true), Some(num(a, &val(a)?, "a number from 0.05 to 1")?)),
            "--ppisp" => o.ppisp = Some(true),
            "--no-ppisp" => o.ppisp = Some(false),
            "--fisheye" => o.fisheye = Some(num(a, &val(a)?, "a number of degrees")?),
            "--no-fisheye" => o.fisheye = Some(0),
            "--no-pano" => o.pano = Some(false),
            "--refine" => o.refine = Some(true),
            "--no-refine" => o.refine = Some(false),
            "--keep-prep" => o.keep_prep = true,
            "--plan" => o.plan = true,
            "--fetch" => o.fetch = true,
            "--init" => init = true,
            "-y" | "--yes" => o.yes = true,
            "-b" => o.quiet = true,
            _ => return Err(format!("unknown option {a} (vloopmap --help lists them)")),
        }
    }
    if init {
        return Ok(Cmd::Init(o.config));
    }
    if let Some(src) = convert {
        if pos.len() > 1 {
            return Err("--convert takes the checkpoint and at most one place to write to".into());
        }
        return Ok(Cmd::Convert(src, pos.pop()));
    }
    if vram_query && pos.is_empty() {
        return Ok(Cmd::VramQuery);
    }
    if vram_query {
        return Err("--vram takes a number of MiB when a run follows (alone, it prints the card's memory)".into());
    }
    // With the output named by -o, everything else is input. Without it,
    // photos and videos named one by one are the input, and anything else
    // is input then output.
    let named = o.out.is_some();
    for p in pos {
        if named || is_image_name(&p) || is_video_name(&p) || o.inputs.is_empty() {
            o.inputs.push(p);
        } else if o.out.is_none() {
            o.out = Some(p);
            o.out_by_place = true;
        } else {
            return Err(format!("one input and one output at most: what is {p:?}? (several inputs are one set when -o names the output)"));
        }
    }
    if o.fetch && !o.inputs.is_empty() {
        return Err("--fetch takes no input: it brings what is not here yet and exits (a run brings what it needs by itself)".into());
    }
    if o.inputs.is_empty() && !o.fetch {
        return Ok(Cmd::Help);
    }
    check(&o)?;
    Ok(Cmd::Run(o))
}

/// Values no run can use, said before anything is loaded.
pub fn check(o: &Opts) -> Result<(), String> {
    if let Some(s) = o.size {
        if !(64..=2048).contains(&s) {
            return Err(format!("-s {s}: the long side is 64 to 2048 pixels"));
        }
    }
    if o.passes == Some(0) {
        return Err("-k 0: at least one pass".into());
    }
    if let Some(c) = o.conf {
        if !(0.0..=1.0).contains(&c) {
            return Err(format!("-c {c}: a fraction from 0 to 1"));
        }
    }
    if let Some(m) = o.people_margin {
        if !(0.0..=20.0).contains(&m) {
            return Err(format!("--people-margin {m}: a percentage of the photo's long side, 0 to 20"));
        }
    }
    if let Some(c) = o.people_conf {
        if !(0.05..=1.0).contains(&c) {
            return Err(format!("--people-conf {c}: a number from 0.05 to 1"));
        }
    }
    if let Some(f) = &o.formats {
        crate::post::parse_formats(f).map_err(|e| format!("-f: {e}"))?;
    }
    if o.frames.is_some_and(|n| n < 2) {
        return Err("--frames: two frames at least".into());
    }
    if let Some(x) = o.step {
        if !(x.is_finite() && x > 0.0 && x <= 5.0) {
            return Err(format!("--move {x}: a share of the frame, such as 0.1 for a tenth of it"));
        }
    }
    if let Some(c) = o.cutoff {
        if !(c.is_finite() && c >= 0.0) {
            return Err(format!("--cutoff {c}: a number, zero or more"));
        }
    }
    Ok(())
}

/// Fill what was not typed from a settings file's text.
pub fn apply_cfg(o: &mut Opts, text: &str, path: &Path) -> Result<(), String> {
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |why: String| format!("{} line {}: {why}", path.display(), n + 1);
        let (k, v) = line.split_once('=').ok_or_else(|| bad("expected key = value".into()))?;
        let (k, v) = (k.trim(), v.trim());
        let e = |m: String| bad(m);
        match k {
            "weights" => o.weights = o.weights.take().or(Some(v.to_string())),
            "size" => o.size = o.size.or(Some(num(k, v, "a number of pixels").map_err(e)?)),
            "passes" => o.passes = o.passes.or(Some(num(k, v, "a whole number").map_err(e)?)),
            "cutoff" => o.cutoff = o.cutoff.or(Some(num(k, v, "a number").map_err(e)?)),
            "conf" => o.conf = o.conf.or(Some(num(k, v, "a number from 0 to 1").map_err(e)?)),
            "formats" => o.formats = o.formats.take().or(Some(v.to_string())),
            "vram" => o.vram = o.vram.or(Some(num(k, v, "a number of MiB").map_err(e)?)),
            "fisheye" => o.fisheye = o.fisheye.or(Some(if v == "off" { 0 } else { num(k, v, "a number of degrees, or off").map_err(e)? })),
            "people-margin" => o.people_margin = o.people_margin.or(Some(num(k, v, "a percentage, such as 3").map_err(e)?)),
            "people-conf" => o.people_conf = o.people_conf.or(Some(num(k, v, "a number from 0.05 to 1").map_err(e)?)),
            "minutes" => o.minutes = o.minutes.or(Some(num(k, v, "a whole number of minutes").map_err(e)?)),
            "fold" => o.fold = o.fold.or(Some(if v == "off" { 0 } else { num(k, v, "a number of views, or off").map_err(e)? })),
            "frames" => o.frames = o.frames.or(Some(num(k, v, "a number of frames").map_err(e)?)),
            "move" => o.step = o.step.or(Some(num(k, v, "a share of the frame, such as 0.1").map_err(e)?)),
            "sky" | "people" | "ppisp" | "refine" | "pano" => {
                let on = match v {
                    "on" => true,
                    "off" => false,
                    _ => return Err(bad(format!("{k} is on or off, not {v:?}"))),
                };
                let slot = match k {
                    "sky" => &mut o.sky,
                    "people" => &mut o.people,
                    "ppisp" => &mut o.ppisp,
                    "pano" => &mut o.pano,
                    _ => &mut o.refine,
                };
                *slot = slot.or(Some(on));
            }
            _ => return Err(bad(format!("unknown key {k:?}"))),
        }
    }
    check(o).map_err(|m| format!("{}: {m}", path.display()))
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

/// The settings file: the one named, else vloopmap.cfg beside the executable.
pub fn cfg_path(named: Option<&str>) -> Option<PathBuf> {
    named.map(PathBuf::from).or_else(|| exe_dir().map(|d| d.join("vloopmap.cfg")))
}

/// Where a new weight file goes when nobody says: model/ beside the executable.
pub fn default_weights_out() -> PathBuf {
    exe_dir().unwrap_or_default().join("model").join("weights.loopmap")
}

/// The weight file: the one named (option, then VLOOPMAP_WEIGHTS, then the
/// settings file), else the first of `weight_places` that has it. None when
/// it is nowhere; one that was named and is not there is an error.
pub fn find_weights(named: Option<&str>) -> Result<Option<PathBuf>, String> {
    if let Some(p) = named.map(PathBuf::from).or_else(|| std::env::var_os("VLOOPMAP_WEIGHTS").map(PathBuf::from)) {
        return if p.is_file() { Ok(Some(p)) } else { Err(format!("weights not found: {}", p.display())) };
    }
    Ok(weight_places().into_iter().map(|d| d.join("weights.loopmap")).find(|p| p.is_file()))
}

/// Where the weights are looked for: model/ beside the executable or up to
/// two folders above it, then the user's cache.
pub fn weight_places() -> Vec<PathBuf> {
    let mut places = Vec::new();
    let mut dir = exe_dir();
    for _ in 0..3 {
        let Some(d) = dir else { break };
        places.push(d.join("model"));
        dir = d.parent().map(Path::to_path_buf);
    }
    places.extend(crate::fetch::model_homes().into_iter().skip(1));
    places
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(s: &str) -> Result<Cmd, String> {
        parse(&s.split_whitespace().map(String::from).collect::<Vec<_>>())
    }
    fn run(s: &str) -> Opts {
        match p(s).unwrap() {
            Cmd::Run(o) => o,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn short_flags_and_a_frame_list_are_understood() {
        let o = run("-b -w model/weights.loopmap -o out -c 0.5 -s 504 -k 16 frames.txt");
        assert_eq!((o.quiet, o.weights.as_deref(), o.out.as_deref()), (true, Some("model/weights.loopmap"), Some("out")));
        assert_eq!((o.conf, o.size, o.passes, o.inputs), (Some(0.5), Some(504), Some(16), vec!["frames.txt".to_string()]));
        assert_eq!(p("-h").unwrap(), Cmd::Help);
    }

    #[test]
    fn positionals_are_input_then_output_or_a_set_of_images() {
        let o = run("scene results -y");
        assert_eq!((o.inputs, o.out.as_deref()), (vec!["scene".to_string()], Some("results")));
        let o = run("a.jpg b.PNG -o x");
        assert_eq!((o.inputs.len(), o.out.as_deref()), (2, Some("x")));
        assert!(p("a b c").unwrap_err().contains("what is"));
        let o = run("-- -odd-folder");
        assert_eq!(o.inputs, ["-odd-folder"]);
        assert_eq!(p("").unwrap(), Cmd::Help);
    }

    #[test]
    fn videos_are_inputs_and_several_inputs_need_the_output_named() {
        // A video named is input, like a photo: what follows it is the output.
        let o = run("walk.MP4 results");
        assert_eq!((o.inputs, o.out.as_deref()), (vec!["walk.MP4".to_string()], Some("results")));
        let o = run("a.mov b.mov c.jpg");
        assert_eq!((o.inputs.len(), o.out), (3, None));
        // Two folders are input and output, unless -o says where the output goes.
        let o = run("monday tuesday");
        assert_eq!((o.inputs.len(), o.out.as_deref(), o.out_by_place), (1, Some("tuesday"), true));
        let o = run("monday tuesday walk.mp4 -o both");
        assert_eq!((o.inputs.len(), o.out.as_deref(), o.out_by_place), (3, Some("both"), false));
        let o = run("walk.mp4 --frames 90 --move 0.12");
        assert_eq!((o.frames, o.step), (Some(90), Some(0.12)));
        assert!(p("walk.mp4 --frames 1").unwrap_err().contains("--frames"));
        assert!(p("walk.mp4 --move 0").unwrap_err().contains("--move"));
    }

    #[test]
    fn the_backend_is_taken_out_wherever_it_stands() {
        use crate::gpu::Backend;
        let v = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        assert_eq!(backend(&v("check --backend vulkan")).unwrap(), (v("check"), Backend::Vulkan));
        assert_eq!(backend(&v("--backend cuda scene -k 4")).unwrap(), (v("scene -k 4"), Backend::Cuda));
        assert_eq!(backend(&v("scene")).unwrap(), (v("scene"), Backend::Auto));
        assert!(backend(&v("scene --backend")).is_err() && backend(&v("scene --backend opengl")).is_err());
    }

    #[test]
    fn fetching_is_a_command_of_its_own_and_can_be_turned_off_anywhere() {
        let v = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
        assert_eq!(no_fetch(&v("frames walk.mp4 --no-fetch")), (v("frames walk.mp4"), true));
        assert_eq!(no_fetch(&v("scene --fetch")), (v("scene --fetch"), false));
        assert!(run("--fetch --no-sky").fetch && run("scene -y").yes);
        assert!(p("scene --fetch").unwrap_err().contains("no input"));
    }

    #[test]
    fn vram_is_a_question_alone_and_a_number_before_a_run() {
        assert_eq!(p("--vram").unwrap(), Cmd::VramQuery);
        assert_eq!(run("--vram 6000 scene").vram, Some(6000));
        assert!(p("scene --vram").is_err());
    }

    #[test]
    fn bad_values_are_refused_by_name() {
        assert!(p("scene -c 1.5").unwrap_err().contains("-c"));
        assert!(p("scene -s 20").unwrap_err().contains("-s"));
        assert!(p("scene -k 0").unwrap_err().contains("-k"));
        assert!(p("scene -k many").unwrap_err().contains("whole number"));
        assert!(p("scene --frobnicate").unwrap_err().contains("unknown option"));
        assert!(p("scene -o").unwrap_err().contains("needs a value"));
        assert!(p("scene -f glb,obj").unwrap_err().contains("obj"));
        assert_eq!(run("scene -f glb,las").formats.as_deref(), Some("glb,las"));
    }

    #[test]
    fn other_commands_are_recognised() {
        assert_eq!(p("--convert m.safetensors").unwrap(), Cmd::Convert("m.safetensors".into(), None));
        assert_eq!(p("--convert m.safetensors w.loopmap").unwrap(), Cmd::Convert("m.safetensors".into(), Some("w.loopmap".into())));
        assert_eq!(p("check").unwrap(), Cmd::Check(0.0));
        assert_eq!(p("check 30").unwrap(), Cmd::Check(30.0));
        assert!(p("check long").is_err());
        assert_eq!(p("parity dump").unwrap(), Cmd::Parity("dump".into(), None));
        assert_eq!(p("--init").unwrap(), Cmd::Init(None));
    }

    #[test]
    fn the_settings_file_fills_only_what_was_not_typed() {
        let mut o = run("scene -s 448");
        apply_cfg(&mut o, "# defaults\nsize = 384\npasses = 12 # fewer\nconf=0.1\n\nweights = D:\\w.loopmap\n", Path::new("x.cfg")).unwrap();
        assert_eq!((o.size, o.passes, o.conf, o.weights.as_deref()), (Some(448), Some(12), Some(0.1), Some("D:\\w.loopmap")));
        let e = apply_cfg(&mut Opts::default(), "size = big", Path::new("x.cfg")).unwrap_err();
        assert!(e.contains("x.cfg line 1"), "{e}");
        assert!(apply_cfg(&mut Opts::default(), "colour = red", Path::new("x.cfg")).unwrap_err().contains("unknown key"));
        assert!(apply_cfg(&mut Opts::default(), "conf = 7", Path::new("x.cfg")).is_err());
    }

    /// vloopmap-menu.bat writes command lines: an option renamed here has to be renamed there.
    #[test]
    fn the_menu_types_only_options_there_are() {
        let menu = include_str!("../vloopmap-menu.bat");
        let typed: Vec<&str> = menu.lines().filter(|l| l.contains("set \"ARGS=")).flat_map(|l| l.split([' ', '"', ')'])).filter(|w| w.starts_with("--")).collect();
        assert!(typed.len() > 20, "{typed:?}");
        for t in typed {
            let words: Vec<String> = ["scene", t, "1"].iter().map(|s| s.to_string()).collect();
            let e = backend(&words).and_then(|(rest, _)| parse(&rest)).err().unwrap_or_default();
            assert!(!e.contains("unknown option"), "{t}: {e}");
        }
    }

    #[test]
    fn people_are_left_out_only_when_asked_for() {
        assert_eq!((run("scene").people, run("scene --people").people), (None, Some(true)));
        let mut o = run("scene");
        apply_cfg(&mut o, "people = on", Path::new("x.cfg")).unwrap();
        assert_eq!((o.people, o.sky), (Some(true), None));
        // What is typed wins over the file.
        let mut o = run("scene --no-people");
        apply_cfg(&mut o, "people = on", Path::new("x.cfg")).unwrap();
        assert_eq!(o.people, Some(false));
        // How much of them asks for it too when typed; in the file it only says how.
        let o = run("scene --people-margin 4 --people-conf 0.2");
        assert_eq!((o.people, o.people_margin, o.people_conf), (Some(true), Some(4.0), Some(0.2)));
        let mut o = run("scene");
        apply_cfg(&mut o, "people-margin = 5", Path::new("x.cfg")).unwrap();
        assert_eq!((o.people, o.people_margin), (None, Some(5.0)));
        assert!(p("scene --people-margin 40").unwrap_err().contains("--people-margin"));
        assert!(p("scene --people-conf 0").unwrap_err().contains("--people-conf"));
    }
}
