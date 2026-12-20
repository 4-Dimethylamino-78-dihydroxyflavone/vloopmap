//! Video in: which frames of a clip become the photos of a run.
//!
//! A clip is thirty or sixty near-copies of a photo every second. A
//! reconstruction wants a view each time the picture has moved a given share
//! of the frame, and of the frames near that moment the sharpest. The clock
//! measures neither: a camera that stands still adds nothing however long it
//! stands, and one swung fast outruns any fixed rate.
//!
//! ffmpeg decodes; nothing here links it. One pass at a small size measures
//! every frame (`measure`): how sharp it is, and where the picture has got
//! to since the clip began. `pick` walks that record, and `cut` writes the
//! frames picked at the clip's full size.
//!
//! Movement is not all alike. Where a flat side fills the frame, or the camera
//! turns where it stands, the picture slides by as one piece: it moves far and
//! shows little of where the camera is, since no near thing passes a far one.
//! The same record says where that is (`Measured::apart`), and frames there
//! are taken further apart (`wider`).

use crate::util::say;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// What ffmpeg is asked to read.
pub const EXTS: [&str; 11] = ["mp4", "mov", "m4v", "avi", "mkv", "webm", "mts", "m2ts", "wmv", "mpg", "3gp"];

pub fn is_video_name(a: &str) -> bool {
    let l = a.to_ascii_lowercase();
    EXTS.iter().any(|e| l.strip_suffix(e).is_some_and(|rest| rest.ends_with('.')))
}

/// Long side, in pixels, of the frames sharpness is measured on. Movement is
/// followed at half that.
pub const SHARP: usize = 640;

pub struct Tools {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

/// ffmpeg and the ffprobe that comes with it, looked for as the siblings
/// are: where FFMPEG says, beside vloopmap, on PATH. None when either is nowhere.
pub fn found() -> Result<Option<Tools>, String> {
    let Some(ffmpeg) = crate::near::find("ffmpeg")? else {
        return Ok(crate::needs::ffmpeg_kept().map(|[ffmpeg, ffprobe]| Tools { ffmpeg, ffprobe }));
    };
    let beside = ffmpeg.with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" });
    let ffprobe = if beside.is_file() { Some(beside) } else { crate::near::find("ffprobe")?.or_else(|| crate::needs::ffmpeg_kept().map(|two| two[1].clone())) };
    Ok(ffprobe.map(|ffprobe| Tools { ffmpeg, ffprobe }))
}

/// The same, fetched when they are nowhere.
pub fn tools(asked_for: bool) -> Result<Tools, String> {
    if let Some(t) = found()? {
        return Ok(t);
    }
    let [ffmpeg, ffprobe] = crate::needs::ffmpeg(asked_for).map_err(|e| format!("a video is read through ffmpeg and its ffprobe, which are not beside vloopmap or on PATH (FFMPEG names the first); {e}"))?;
    Ok(Tools { ffmpeg, ffprobe })
}

/// What a clip's header says.
#[derive(Debug, Clone)]
pub struct Clip {
    pub path: PathBuf,
    /// The frames as stored.
    w: usize,
    h: usize,
    /// Shown a quarter turned (a phone held upright).
    quarter: bool,
    pub fps: f64,
    /// Frames, when the header says; 0 when it does not.
    pub count: usize,
    pub seconds: f64,
}

impl Clip {
    /// Width and height as the clip is shown, which is how its frames are written.
    pub fn shown(&self) -> (u32, u32) {
        if self.quarter {
            (self.h as u32, self.w as u32)
        } else {
            (self.w as u32, self.h as u32)
        }
    }
}

fn rate(s: &str) -> f64 {
    match s.split_once('/') {
        Some((n, d)) => match (n.parse::<f64>(), d.parse::<f64>()) {
            (Ok(n), Ok(d)) if d > 0.0 => n / d,
            _ => 0.0,
        },
        None => s.parse().unwrap_or(0.0),
    }
}

/// The header as ffprobe prints it, a `key=value` a line.
fn read_header(path: &Path, text: &str) -> Result<Clip, String> {
    let get = |k: &str| text.lines().filter_map(|l| l.trim().split_once('=')).find(|(key, _)| *key == k).map(|(_, v)| v.trim());
    let num = |k: &str| get(k).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite());
    let (w, h) = (num("width").unwrap_or(0.0) as usize, num("height").unwrap_or(0.0) as usize);
    if w < 16 || h < 16 {
        return Err(format!("{} has no video in it that ffprobe can read", path.display()));
    }
    // What the frames come at; the average stands in where that is not a rate at all.
    let fps = [get("r_frame_rate"), get("avg_frame_rate")].into_iter().flatten().map(rate).find(|f| (1.0..=1000.0).contains(f)).unwrap_or(30.0);
    let turn = num("rotation").or_else(|| num("TAG:rotate")).unwrap_or(0.0);
    let seconds = num("duration").unwrap_or(0.0);
    let count = num("nb_frames").map_or((seconds * fps).round(), |n| n) as usize;
    Ok(Clip { path: path.to_path_buf(), w, h, quarter: (turn.rem_euclid(180.0) - 90.0).abs() < 1.0, fps, count, seconds })
}

pub fn probe(t: &Tools, path: &Path) -> Result<Clip, String> {
    let out = Command::new(&t.ffprobe)
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:stream_tags=rotate:stream_side_data=rotation:format=duration", "-of", "default=nw=1"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("could not start {}: {e}", t.ffprobe.display()))?;
    if !out.status.success() {
        return Err(format!("{} is not a video ffprobe can read: {}", path.display(), String::from_utf8_lossy(&out.stderr).trim()));
    }
    read_header(path, &String::from_utf8_lossy(&out.stdout))
}

/// Every frame of a clip, measured.
pub struct Measured {
    /// Seconds from the clip's start.
    pub time: Vec<f64>,
    /// How sharp: the variance of the Laplacian, at the measuring size.
    pub sharp: Vec<f32>,
    /// The same on the frame at half that size, for comparing the two.
    pub sharp_half: Vec<f32>,
    /// Where each block's picture has got to since the first frame, in shares
    /// of the frame's width and height: [frame * blocks + block].
    pub(crate) pos: Vec<[f32; 2]>,
    pub(crate) blocks: usize,
    /// The blocks too plain to be followed at each frame, a bit a block: they
    /// went where the whole picture went and say nothing of their own.
    pub(crate) plain: Vec<u32>,
    /// How many times the step frames are taken apart at each frame (`widths`):
    /// 1 where the picture has depth in it, more where it slides by as one piece.
    pub(crate) wide: Vec<f32>,
}

impl Measured {
    pub fn len(&self) -> usize {
        self.sharp.len()
    }

    /// The share of the frame the picture moved between two frames: across
    /// the blocks, the median of how far each one's picture went. A camera's
    /// shake cancels, since each block's path is summed as a vector; a person
    /// walking through moves only the blocks they cross.
    pub fn moved(&self, a: usize, b: usize) -> f32 {
        let (pa, pb) = (&self.pos[a * self.blocks..][..self.blocks], &self.pos[b * self.blocks..][..self.blocks]);
        let mut d: Vec<f32> = pa.iter().zip(pb).map(|(p, q)| (q[0] - p[0]).hypot(q[1] - p[1])).collect();
        let mid = d.len() / 2;
        *d.select_nth_unstable_by(mid, |x, y| x.total_cmp(y)).1
    }

    /// How fast the picture is moving at a frame, in shares of the frame a
    /// frame: what smears it while the shutter is open.
    pub fn speed(&self, i: usize) -> f32 {
        let (a, b) = (i.saturating_sub(1), (i + 1).min(self.len() - 1));
        if a == b {
            0.0
        } else {
            self.moved(a, b) / (b - a) as f32
        }
    }

    /// Each block's place at a frame, for a record of the pass.
    pub fn places(&self, i: usize) -> &[[f32; 2]] {
        &self.pos[i * self.blocks..][..self.blocks]
    }

    /// How far the picture moved as a whole between two frames, and how far
    /// its parts moved against each other: across the blocks that could be
    /// followed all the way, the middle move, and the median of how far each
    /// block's own move is from that. None when under a third of them could be.
    fn parts(&self, a: usize, b: usize) -> Option<(f32, f32)> {
        let plain = self.plain[a + 1..=b].iter().fold(0, |m, p| m | p);
        let (pa, pb) = (self.places(a), self.places(b));
        let d: Vec<[f32; 2]> = (0..self.blocks).filter(|k| plain >> k & 1 == 0).map(|k| [pb[k][0] - pa[k][0], pb[k][1] - pa[k][1]]).collect();
        if d.len() * 3 < self.blocks {
            return None;
        }
        let mid = |mut v: Vec<f32>| {
            let at = v.len() / 2;
            *v.select_nth_unstable_by(at, |x, y| x.total_cmp(y)).1
        };
        let whole = [mid(d.iter().map(|v| v[0]).collect()), mid(d.iter().map(|v| v[1]).collect())];
        Some((whole[0].hypot(whole[1]), mid(d.iter().map(|v| (v[0] - whole[0]).hypot(v[1] - whole[1])).collect())))
    }

    /// At every frame, how far the picture's parts move against each other as
    /// a share of how far it moves as a whole, over the `HOLD` seconds either
    /// side of it. Near things passing far ones is what a camera's place is
    /// found from: a walk past things at different distances reads 0.2 to
    /// 0.7, a flat side that fills the frame under 0.15, and so does a camera
    /// turning where it stands. Hops of `HOP` seconds are added up, so that a
    /// shaking hand cancels inside each. NaN where the picture hardly moves or
    /// too few blocks can be followed to tell.
    pub fn apart(&self) -> Vec<f32> {
        let n = self.len();
        let mut ends = vec![0usize];
        while let Some(next) = (ends[ends.len() - 1] + 1..n).find(|i| self.time[*i] - self.time[ends[ends.len() - 1]] >= HOP) {
            ends.push(next);
        }
        // Each hop's middle, and the sums up to it of what it measured.
        let at: Vec<f64> = ends.windows(2).map(|e| 0.5 * (self.time[e[0]] + self.time[e[1]])).collect();
        let mut sums = vec![(0f64, 0f64)];
        for e in ends.windows(2) {
            let (whole, apart) = self.parts(e[0], e[1]).unwrap_or((0.0, 0.0));
            let last = sums[sums.len() - 1];
            sums.push((last.0 + whole as f64, last.1 + apart as f64));
        }
        let (mut lo, mut hi) = (0, 0);
        (0..n)
            .map(|i| {
                while lo < at.len() && at[lo] < self.time[i] - HOLD {
                    lo += 1;
                }
                while hi < at.len() && at[hi] <= self.time[i] + HOLD {
                    hi += 1;
                }
                let (whole, apart) = (sums[hi.max(lo)].0 - sums[lo].0, sums[hi.max(lo)].1 - sums[lo].1);
                if whole < STILL {
                    f32::NAN
                } else {
                    (apart / whole) as f32
                }
            })
            .collect()
    }

    /// How many times the step frames are taken apart at each frame, by the
    /// rule `wider`. A clip is thinned against its own best: the tenth of it
    /// with most depth in it is what counts as no thinning, so that one flat
    /// from end to end (a field from the air) is taken as it was before.
    pub fn widths(&self, wider: &dyn Fn(f32) -> f32) -> Vec<f32> {
        let raw: Vec<f32> = self.apart().iter().map(|a| if a.is_nan() { f32::NAN } else { wider(*a).max(1.0) }).collect();
        let mut known: Vec<f32> = raw.iter().copied().filter(|w| !w.is_nan()).collect();
        known.sort_by(|a, b| a.total_cmp(b));
        let best = known.get(known.len() / 10).copied().unwrap_or(1.0);
        raw.iter().map(|w| if w.is_nan() { 1.0 } else { (w / best).max(1.0) }).collect()
    }

    /// Take every stretch alike: no frame further apart than the step.
    pub fn alike(&mut self) {
        self.wide.fill(1.0);
    }
}

/// The picture's parts are compared over hops this long, in seconds, and the
/// hops within this long either side of a frame say what holds at it.
const HOP: f64 = 0.5;
const HOLD: f64 = 2.0;
/// A picture that moves under this share of the frame in those seconds is
/// standing still, and nothing is read from it.
const STILL: f64 = 0.01;

/// The measuring size for frames stored `w` x `h`: the long side `long`,
/// both sides multiples of 8 so that they halve three times.
fn small(w: usize, h: usize, long: usize) -> (usize, usize) {
    let s = long as f64 / w.max(h) as f64;
    let side = |v: usize| (((v as f64 * s / 8.0).round() as usize) * 8).max(64);
    (side(w), side(h))
}

/// `src` (w x h) with every k x k pixels averaged into one.
fn shrink(src: &[u8], w: usize, h: usize, k: usize, out: &mut Vec<u8>) {
    let (ow, oh) = (w / k, h / k);
    out.clear();
    out.resize(ow * oh, 0);
    let mut acc = vec![0u32; ow];
    for y in 0..oh {
        acc.fill(0);
        for r in 0..k {
            let row = &src[(y * k + r) * w..][..ow * k];
            for (a, c) in acc.iter_mut().zip(row.chunks_exact(k)) {
                *a += c.iter().map(|v| *v as u32).sum::<u32>();
            }
        }
        let n = (k * k) as u32;
        for (o, a) in out[y * ow..][..ow].iter_mut().zip(&acc) {
            *o = ((*a + n / 2) / n) as u8;
        }
    }
}

/// The variance of the 4-neighbour Laplacian: blur of any kind flattens it.
fn sharpness(g: &[u8], w: usize, h: usize) -> f32 {
    let (mut s, mut s2) = (0i64, 0i64);
    for y in 1..h - 1 {
        let (up, mid, down) = (&g[(y - 1) * w..][..w], &g[y * w..][..w], &g[(y + 1) * w..][..w]);
        for x in 1..w - 1 {
            let l = up[x] as i64 + down[x] as i64 + mid[x - 1] as i64 + mid[x + 1] as i64 - 4 * mid[x] as i64;
            s += l;
            s2 += l * l;
        }
    }
    let n = ((w - 2) * (h - 2)) as f64;
    (s2 as f64 / n - (s as f64 / n).powi(2)) as f32
}

/// The summed difference of a block of `a` at (ax, ay) and one of `b` at (bx, by), both `w` wide.
#[allow(clippy::too_many_arguments)]
fn sad(a: &[u8], b: &[u8], w: usize, ax: usize, ay: usize, bx: usize, by: usize, bw: usize, bh: usize) -> u32 {
    let mut t = 0u32;
    for r in 0..bh {
        let (ra, rb) = (&a[(ay + r) * w + ax..][..bw], &b[(by + r) * w + bx..][..bw]);
        t += ra.iter().zip(rb).map(|(p, q)| p.abs_diff(*q) as u32).sum::<u32>();
    }
    t
}

/// Where the picture is, block by block. A frame is held against one kept
/// from a little earlier, not against the frame before it: a camera moved
/// slowly shifts the picture a twentieth of a pixel a frame, which no match
/// of neighbours sees, and which is a quarter of the frame ten seconds on.
struct Track {
    w: usize,
    h: usize,
    /// Top left corner of every block, and the size they share.
    at: Vec<(usize, usize)>,
    size: (usize, usize),
    /// The furthest a block is looked for from where it is in the kept frame.
    reach: (i32, i32),
    kept: Vec<u8>,
    age: usize,
    /// The frame before, at a quarter of the size: where the whole picture
    /// went since then says where to look for each block.
    small: Vec<u8>,
    /// Each block's place at the kept frame, in pixels since the clip began.
    base: Vec<[f32; 2]>,
    /// Each block's shift in the frame before, against the kept frame.
    last: Vec<[i32; 2]>,
}

/// Blocks are looked for this far around where the whole picture's shift puts them.
const NEAR: i32 = 3;
/// The whole picture is looked for this far from where it was a frame ago,
/// in pixels of the quarter-size frame: 7.5 percent of the frame a frame.
const FAR: i32 = 6;
/// A kept frame is replaced once the picture has gone this many pixels from
/// it (or a block has gone as far as blocks are looked for), or after this many frames.
const GONE: f32 = 8.0;
const OLD: usize = 30;

impl Track {
    fn new(w: usize, h: usize) -> Track {
        let reach = ((w / 13).max(8) as i32, (h / 11).max(8) as i32);
        let (nx, ny) = if w >= h { (6, 4) } else { (4, 6) };
        let size = ((w - 2 * reach.0 as usize) / nx, (h - 2 * reach.1 as usize) / ny);
        let at = (0..ny).flat_map(|j| (0..nx).map(move |i| (i, j))).map(|(i, j)| (reach.0 as usize + i * size.0, reach.1 as usize + j * size.1)).collect::<Vec<_>>();
        Track { w, h, base: vec![[0.0; 2]; at.len()], last: vec![[0; 2]; at.len()], at, size, reach, kept: Vec::new(), age: 0, small: Vec::new() }
    }

    /// How far the whole picture went between two quarter-size frames, in their pixels.
    fn drift(&self, cur: &[u8]) -> (i32, i32) {
        let (w, h) = (self.w / 4, self.h / 4);
        let far = FAR.min((w.min(h) as i32 - 4) / 2).max(0);
        let (bw, bh) = (w - 2 * far as usize, h - 2 * far as usize);
        let mut best = (u32::MAX, 0, (0, 0));
        for sy in -far..=far {
            for sx in -far..=far {
                let d = sad(&self.small, cur, w, far as usize, far as usize, (far + sx) as usize, (far + sy) as usize, bw, bh);
                // Among equals, the smallest move: a blank picture has not moved.
                let key = (d, sx * sx + sy * sy, (sx, sy));
                if (key.0, key.1) < (best.0, best.1) {
                    best = key;
                }
            }
        }
        best.2
    }

    /// Take the next frame (`cur` at the tracking size, `small` at a quarter
    /// of it) and say where every block's picture now is; what comes back is
    /// the blocks too plain to be followed in it, a bit a block.
    fn step(&mut self, cur: &[u8], small: &[u8], out: &mut Vec<[f32; 2]>) -> u32 {
        if self.kept.is_empty() {
            self.kept = cur.to_vec();
            self.small = small.to_vec();
            out.extend(self.base.iter());
            return 0;
        }
        let g = self.drift(small);
        self.small.copy_from_slice(small);
        let (bw, bh) = self.size;
        let side = (2 * NEAR + 1) as usize;
        let mut table = vec![0u32; side * side];
        let mut now = vec![[0f32; 2]; self.at.len()];
        let (mut far, mut plain) = (false, 0u32);
        for (b, &(x0, y0)) in self.at.iter().enumerate() {
            let guess = [(self.last[b][0] + 4 * g.0).clamp(-self.reach.0, self.reach.0), (self.last[b][1] + 4 * g.1).clamp(-self.reach.1, self.reach.1)];
            let (mut low, mut high, mut best) = (u32::MAX, 0u32, (0, 0));
            for j in -NEAR..=NEAR {
                for i in -NEAR..=NEAR {
                    let (sx, sy) = (guess[0] + i, guess[1] + j);
                    let d = if sx.abs() > self.reach.0 || sy.abs() > self.reach.1 {
                        u32::MAX
                    } else {
                        sad(&self.kept, cur, self.w, x0, y0, (x0 as i32 + sx) as usize, (y0 as i32 + sy) as usize, bw, bh)
                    };
                    table[((j + NEAR) * side as i32 + i + NEAR) as usize] = d;
                    if d != u32::MAX {
                        high = high.max(d);
                        // Among equals, the one nearest the guess.
                        if d < low || (d == low && i * i + j * j < best.0 * best.0 + best.1 * best.1) {
                            (low, best) = (d, (i, j));
                        }
                    }
                }
            }
            // A block of bare wall matches everywhere alike and says nothing: it goes with the guess.
            let flat = high - low <= high / 10 + (bw * bh) as u32 / 2;
            plain |= (flat as u32) << b;
            let (i, j) = if flat { (0, 0) } else { best };
            let s = [guess[0] + i, guess[1] + j];
            // Between whole pixels: the low point of a parabola through the match and its two neighbours.
            let v = |i: i32, j: i32| -> Option<f32> {
                if i.abs() > NEAR || j.abs() > NEAR {
                    return None;
                }
                Some(table[((j + NEAR) * side as i32 + i + NEAR) as usize]).filter(|d| *d != u32::MAX).map(|d| d as f32)
            };
            let fine = |before: Option<f32>, at: f32, after: Option<f32>| match (before, after) {
                (Some(a), Some(c)) if !flat && a + c - 2.0 * at > 0.0 => (0.5 * (a - c) / (a + c - 2.0 * at)).clamp(-0.5, 0.5),
                _ => 0.0,
            };
            let mid = v(i, j).unwrap_or(0.0);
            let fx = fine(v(i - 1, j), mid, v(i + 1, j));
            let fy = fine(v(i, j - 1), mid, v(i, j + 1));
            now[b] = [self.base[b][0] + s[0] as f32 + fx, self.base[b][1] + s[1] as f32 + fy];
            self.last[b] = s;
            far |= s[0].abs() > self.reach.0 - NEAR - 1 || s[1].abs() > self.reach.1 - NEAR - 1;
        }
        self.age += 1;
        let mut gone: Vec<f32> = self.last.iter().map(|s| (s[0] as f32).hypot(s[1] as f32)).collect();
        let mid = gone.len() / 2;
        let gone = *gone.select_nth_unstable_by(mid, |x, y| x.total_cmp(y)).1;
        if far || gone >= GONE || self.age >= OLD {
            self.kept.copy_from_slice(cur);
            self.base.copy_from_slice(&now);
            self.last.fill([0; 2]);
            self.age = 0;
        }
        out.extend(now.iter());
        plain
    }
}

/// One frame's worth of measuring, kept apart from ffmpeg so that it can be tested.
struct Meter {
    w: usize,
    h: usize,
    track: Track,
    half: Vec<u8>,
    eighth: Vec<u8>,
    out: Measured,
}

impl Meter {
    fn new(w: usize, h: usize) -> Meter {
        let track = Track::new(w / 2, h / 2);
        let blocks = track.at.len();
        Meter { w, h, track, half: Vec::new(), eighth: Vec::new(), out: Measured { time: Vec::new(), sharp: Vec::new(), sharp_half: Vec::new(), pos: Vec::new(), blocks, plain: Vec::new(), wide: Vec::new() } }
    }

    fn frame(&mut self, grey: &[u8]) {
        let (w, h) = (self.w, self.h);
        self.out.sharp.push(sharpness(grey, w, h));
        shrink(grey, w, h, 2, &mut self.half);
        self.out.sharp_half.push(sharpness(&self.half, w / 2, h / 2));
        shrink(&self.half, w / 2, h / 2, 4, &mut self.eighth);
        let at = self.out.pos.len();
        let plain = self.track.step(&self.half, &self.eighth, &mut self.out.pos);
        self.out.plain.push(plain);
        self.out.wide.push(1.0);
        // Pixels of the tracking frame to shares of the frame.
        for p in &mut self.out.pos[at..] {
            *p = [p[0] / (w / 2) as f32, p[1] / (h / 2) as f32];
        }
    }
}

/// Read exactly a frame; Ok(false) at a clean end, an error at an end mid-frame.
fn read_frame(r: &mut impl Read, buf: &mut [u8]) -> Result<bool, String> {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) if got == 0 => return Ok(false),
            Ok(0) => return Err(format!("ffmpeg stopped in the middle of a frame ({got} of {} bytes)", buf.len())),
            Ok(n) => got += n,
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(true)
}

/// One decode of the whole clip as grey frames `w` x `h`, each handed to
/// `each`; what comes back is the frames' times. `hw` asks the graphics card
/// to decode, which is three times as quick on 4K.
fn decode(t: &Tools, clip: &Clip, w: usize, h: usize, hw: bool, each: &mut dyn FnMut(&[u8])) -> Result<Vec<f64>, String> {
    let mut cmd = Command::new(&t.ffmpeg);
    cmd.args(["-hide_banner", "-nostats", "-v", "info", "-nostdin"]);
    if hw {
        cmd.args(["-hwaccel", if cfg!(windows) { "d3d11va" } else { "auto" }]);
    }
    // Stored as it is, not turned: the measuring does not care which way is up.
    // showinfo prints each frame's time, which a clip of uneven frame rate needs.
    cmd.arg("-noautorotate").arg("-i").arg(&clip.path).args(["-map", "0:v:0", "-an", "-sn", "-dn"]);
    cmd.args(["-vf", &format!("scale={w}:{h}:flags=area,format=gray,showinfo=checksum=0"), "-fps_mode", "passthrough", "-f", "rawvideo", "-"]);
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("could not start {}: {e}", t.ffmpeg.display()))?;
    let err = child.stderr.take().ok_or("ffmpeg gave no stderr")?;
    // Read on its own thread: a full pipe nobody reads would stop ffmpeg.
    let notes = std::thread::spawn(move || {
        let (mut times, mut said) = (Vec::new(), Vec::new());
        for line in BufReader::new(err).split(b'\n').map_while(Result::ok) {
            let line = String::from_utf8_lossy(&line);
            match line.split_once("pts_time:") {
                Some((_, rest)) if line.contains("showinfo") => times.push(rest.split_whitespace().next().and_then(|v| v.parse::<f64>().ok()).unwrap_or(f64::NAN)),
                _ if line.contains("showinfo") => {}
                _ => said.push(line.trim().to_string()),
            }
        }
        (times, said)
    });
    let mut stdout = child.stdout.take().ok_or("ffmpeg gave no stdout")?;
    let mut buf = vec![0u8; w * h];
    let (t0, mut told, mut count) = (std::time::Instant::now(), 0.0, 0usize);
    let read = loop {
        match read_frame(&mut stdout, &mut buf) {
            Ok(true) => each(&buf),
            Ok(false) => break Ok(()),
            Err(e) => break Err(e),
        }
        count += 1;
        let s = t0.elapsed().as_secs_f64();
        if s - told >= 20.0 {
            told = s;
            say(&format!("  {count} of {} frames looked at", if clip.count > 0 { clip.count.to_string() } else { "its".into() }));
        }
    };
    if read.is_err() {
        let _ = child.kill();
    }
    drop(stdout);
    let status = child.wait().map_err(|e| e.to_string())?;
    let (times, said) = notes.join().map_err(|_| "the thread reading ffmpeg's notes failed")?;
    let last = || said.iter().rev().find(|l| !l.is_empty()).cloned().unwrap_or_default();
    read.map_err(|e| format!("{}: {e}: {}", clip.path.display(), last()))?;
    if !status.success() {
        return Err(format!("ffmpeg could not decode {}: {}", clip.path.display(), last()));
    }
    // The frames' own times where every one has one; else the header's rate.
    let own = times.len() == count && times.iter().all(|t| t.is_finite()) && times.windows(2).all(|p| p[1] > p[0]);
    let times: Vec<f64> = if own { times } else { (0..count).map(|i| i as f64 / clip.fps).collect() };
    // ffmpeg ends without complaint where it is given no more of the file: a
    // decode that stops well before the clip's end is no decode of the clip.
    if short(clip, &times) {
        let why = said.iter().rev().find(|l| l.to_ascii_lowercase().contains("error")).map_or(String::new(), |l| format!(" (ffmpeg: {l})"));
        return Err(format!(
            "{}: only the first {:.0} s of its {:.0} s could be read, {count} frames. The file may be damaged, or the drive or another program got in the way: run again, or cut the clip to what plays{why}",
            clip.path.display(),
            times.last().copied().unwrap_or(0.0),
            clip.seconds
        ));
    }
    Ok(times)
}

/// Whether frames read end well before the clip does: before nine tenths of
/// the length its header gives. A header that gives none says nothing.
fn short(clip: &Clip, times: &[f64]) -> bool {
    clip.seconds > 0.0 && times.last().is_some_and(|last| *last < 0.9 * clip.seconds)
}

/// The same, on the card first and without it when the card will not decode
/// this clip, or stops part of the way through it.
fn decoded(t: &Tools, clip: &Clip, w: usize, h: usize, each: &mut dyn FnMut(&[u8]), reset: &mut dyn FnMut()) -> Result<Vec<f64>, String> {
    match decode(t, clip, w, h, true, each) {
        Ok(times) if !times.is_empty() => Ok(times),
        _ => {
            reset();
            decode(t, clip, w, h, false, each)
        }
    }
}

/// Measure every frame of a clip, at `long` pixels on the long side.
pub fn measure(t: &Tools, clip: &Clip, long: usize) -> Result<Measured, String> {
    let (w, h) = small(clip.w, clip.h, long);
    let meter = std::cell::RefCell::new(Meter::new(w, h));
    let times = decoded(t, clip, w, h, &mut |g| meter.borrow_mut().frame(g), &mut || *meter.borrow_mut() = Meter::new(w, h))?;
    let mut m = meter.into_inner().out;
    if m.len() < 2 {
        return Err(format!("{} has {} frame(s) in it", clip.path.display(), m.len()));
    }
    m.time = times;
    m.wide = m.widths(&wider);
    Ok(m)
}

/// Every frame's sharpness alone, at `long` pixels on the long side or, with
/// none given, at the clip's own size: what the measuring size is judged against.
pub fn sharp_at(t: &Tools, clip: &Clip, long: Option<usize>) -> Result<Vec<f32>, String> {
    let (w, h) = long.map_or((clip.w, clip.h), |l| small(clip.w, clip.h, l));
    let out = std::cell::RefCell::new(Vec::new());
    decoded(t, clip, w, h, &mut |g| out.borrow_mut().push(sharpness(g, w, h)), &mut || out.borrow_mut().clear())?;
    Ok(out.into_inner())
}

/// The least and the most the picture may move between two frames taken, in
/// shares of the frame, when no count was asked for.
///
/// The least: at a twentieth of the frame the quick stretches of a hand-held
/// clip already take every frame the camera recorded, so a smaller step
/// cannot be kept where it matters, and elsewhere only adds frames that show
/// what their neighbours do.
///
/// The most: a frame may fall half a step past the mark, so with three
/// tenths no two neighbours are over 0.45 of the frame apart (where the
/// picture has depth in it: `wider` says what holds where it has not). Cameras came
/// out within half a percent at a step of 0.4 and within one percent at two
/// thirds, on a clip walked round a parked van; nothing wider was tried
/// (README, Video).
pub const LEAST: f32 = 0.05;
pub const MOST: f32 = 0.30;
/// The give and take about a step, as a share of it: within that the frame
/// rated highest is the one taken.
pub const SLACK: f32 = 0.5;
/// A clip that gives fewer frames than this by movement is one in which
/// nothing moves, and is taken by the clock instead, this many frames a second at most.
const FEW: usize = 8;
const STILL_RATE: f64 = 2.0;

/// A frame that could be the next one taken, as the rule that chooses sees it.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    /// Which frame of the clip.
    pub frame: usize,
    /// How sharp it is, as a share of the sharpest frame in reach: 1 for that one.
    pub sharp: f32,
    /// How far it is from the step asked for, in steps: 0 exactly a step on
    /// from the frame before, -0.5 half a step short of that, 0.5 half a step past it.
    pub off: f32,
}

/// What a frame is worth as the next photo, against the others in reach of
/// the same step: the highest is taken. This is where movement is weighed
/// against blur. As it stands sharpness alone decides, so two photos may be
/// half a step or a step and a half apart.
///
/// What was measured (README, Video): sharpness at 640 pixels finds the frame
/// sharpest at full size, within 3 percent of it at the mean on a hand-held
/// 1080p clip, while how still the camera was says next to nothing about that.
pub fn worth(c: &Candidate) -> f32 {
    c.sharp
}

/// Under this the picture is sliding by as one piece: its parts move against
/// each other less than this share of how far the whole of it moves (`apart`).
pub const FLAT: f32 = 0.25;
/// However flat the picture, two frames are not asked to be further apart
/// than this, in frames: each still begins about where the one before ended.
pub const WIDEST: f32 = 1.0;

/// How many times the step frames are taken apart where the picture's parts
/// move `apart` of how far the whole of it moves: 1 takes them as anywhere
/// else. This is where a close pass is weighed against the walk. As it stands
/// a stretch half as deep as `FLAT` is taken eight times as far apart.
///
/// What was measured (README, Video): on a clip that walks round a parked van
/// and then goes over it close up, the walk read 0.2 to 0.5 and the close
/// passes 0.08 to 0.18, while their picture moved four times as fast: taken
/// alike they had three quarters of the frames. The walk with a seventh of its
/// frames from the close passes, a whole frame apart, came out as the walk
/// alone, and the close frames in the same places as when they were most.
///
/// It is flatness alone that widens the step, however fast or slow the flat
/// stretch runs. Widening it only where a flat stretch also runs faster than
/// the rest of the clip, so that it is taken by the clock, was tried: on
/// another walk round the van, two fifths of it sliding along its flat side
/// at the pace of the rest, 100 frames in four orders left the cameras 0.65
/// percent out on average as it stands, 0.93 by the clock and 1.10 with every
/// stretch alike. A frame moved from a flat stretch to a deep one is a gain
/// wherever the flat one is.
pub fn wider(apart: f32) -> f32 {
    (FLAT / apart.max(1e-3)).max(1.0).powi(3)
}

/// The frames to take from a measured clip: one each time the picture has
/// moved `step` of the frame, give or take `slack` of that, and among the
/// frames inside that give and take the one `worth` rates highest. Where the
/// picture slides by as one piece the step is as many times wider as the
/// clip's `wide` says, up to `WIDEST`.
pub fn pick(m: &Measured, step: f32, slack: f32, worth: &dyn Fn(&Candidate) -> f32) -> Vec<usize> {
    let n = m.len();
    // The best of the frames `from..to`, each `off(frame)` steps from where a step would put it.
    let best = |from: usize, to: usize, off: &dyn Fn(usize) -> f32| {
        let top = m.sharp[from..to].iter().copied().fold(f32::MIN_POSITIVE, f32::max);
        let rate = |i: usize| worth(&Candidate { frame: i, sharp: m.sharp[i] / top, off: off(i) });
        (from..to).max_by(|a, b| rate(*a).total_cmp(&rate(*b))).unwrap_or(from)
    };
    let local = |wide: f32| (step * wide).min(step.max(WIDEST));
    // The first: the best of the clip's opening, before the picture has gone anywhere.
    let open = (1..n).find(|i| m.moved(0, *i) >= local(m.wide[0]) * slack).unwrap_or(n);
    let mut picks = vec![best(0, open.max(1), &|_| 0.0)];
    loop {
        let at = *picks.last().unwrap();
        // The step in force at each frame from here on is the narrowest met on
        // the way to it: a stretch taken thinly is left the moment the picture
        // has depth in it again, and none is entered a step late.
        let (mut wide, mut near, mut far, mut steps) = (m.wide[at], None, n, Vec::new());
        for i in at + 1..n {
            wide = wide.min(m.wide[i]);
            let (s, gone) = (local(wide), m.moved(at, i));
            if near.is_none() && gone >= s * (1.0 - slack) {
                near = Some(i);
            }
            if let Some(first) = near {
                // The give and take does not carry a widened step past `WIDEST`.
                if i > first && gone >= (s * (1.0 + slack)).min(WIDEST.max(step * (1.0 + slack))) {
                    far = i;
                    break;
                }
                steps.push(s);
            }
        }
        let Some(near) = near else { break };
        picks.push(best(near, far.max(near + 1), &|i| m.moved(at, i) / steps[i - near] - 1.0));
    }
    picks
}

/// The step that takes about `count` frames from the clips, between `least`
/// and `most` of the frame: found by halving, since a longer step never
/// takes more frames to speak of.
pub fn step_for(clips: &[&Measured], count: usize, slack: f32, worth: &dyn Fn(&Candidate) -> f32, least: f32, most: f32) -> f32 {
    let taken = |step: f32| clips.iter().map(|m| pick(m, step, slack, worth).len()).sum::<usize>();
    if taken(least) <= count {
        return least;
    }
    if taken(most) > count {
        return most;
    }
    let (mut lo, mut hi) = (least, most);
    for _ in 0..24 {
        let mid = (lo * hi).sqrt();
        if taken(mid) > count {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Write the frames `picks` of a clip, at its full size and upright, as
/// `<dir>/<name>_<frame>.jpg`; frames are counted from 0. A frame already
/// there from an earlier run is kept.
pub fn cut(t: &Tools, clip: &Clip, m: &Measured, picks: &[usize], dir: &Path, name: &str) -> Result<Vec<PathBuf>, String> {
    let paths: Vec<PathBuf> = picks.iter().map(|n| dir.join(format!("{name}_{n:06}.jpg"))).collect();
    let there = |p: &Path| std::fs::metadata(p).map(|m| m.len() > 0).unwrap_or(false);
    let next = std::sync::Mutex::new(0usize);
    let failed = std::sync::Mutex::new(Vec::new());
    let workers = (std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) / 2).clamp(1, 6).min(picks.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let i = {
                    let mut at = next.lock().unwrap();
                    *at += 1;
                    *at - 1
                };
                if i >= picks.len() {
                    break;
                }
                if there(&paths[i]) {
                    continue;
                }
                let n = picks[i];
                // ffmpeg writes under another name and the rename is the last
                // step: a run that was stopped leaves no half-written frame.
                let part = paths[i].with_extension("part");
                let mut cmd = Command::new(&t.ffmpeg);
                cmd.args(["-hide_banner", "-nostats", "-v", "error", "-nostdin", "-y"]);
                // Seeking takes the first frame at or after the time asked
                // for: half way from the frame before is this frame, whatever the rate.
                if n > 0 {
                    cmd.args(["-ss", &format!("{:.6}", (m.time[n - 1] + m.time[n]) / 2.0)]);
                }
                cmd.arg("-i").arg(&clip.path).args(["-map", "0:v:0", "-an", "-frames:v", "1", "-q:v", "2", "-f", "image2", "-update", "1"]).arg(&part);
                cmd.stdin(Stdio::null());
                // Tried twice: one frame a busy drive would not give up is not the end of a run.
                let mut why = None;
                for _ in 0..2 {
                    why = match cmd.output() {
                        Err(e) => Some(format!("could not start ffmpeg: {e}")),
                        Ok(o) if !o.status.success() || !there(&part) => Some(String::from_utf8_lossy(&o.stderr).trim().lines().last().unwrap_or("it wrote nothing").to_string()),
                        Ok(_) => std::fs::rename(&part, &paths[i]).err().map(|e| e.to_string()),
                    };
                    if why.is_none() {
                        break;
                    }
                }
                if let Some(why) = why {
                    let _ = std::fs::remove_file(&part);
                    failed.lock().unwrap().push(format!("frame {n}: {why}"));
                }
            });
        }
    });
    match failed.into_inner().unwrap().first() {
        Some(e) => Err(format!("{}: {e}", clip.path.display())),
        None => Ok(paths),
    }
}

/// Frames by the clock: `count` stretches of equal length, and of each the
/// frame `worth` rates highest. What a clip in which nothing moves is taken by.
pub fn by_clock(m: &Measured, count: usize, worth: &dyn Fn(usize) -> f32) -> Vec<usize> {
    let n = m.len();
    let count = count.clamp(1, n);
    (0..count).map(|k| (k * n / count..(k + 1) * n / count).max_by(|a, b| worth(*a).total_cmp(&worth(*b))).unwrap_or(k * n / count)).collect()
}

/// A name of its own for every clip, to name its frames by: the file's stem,
/// numbered where two clips share one.
fn names(clips: &[PathBuf]) -> Vec<String> {
    let stems: Vec<String> = clips.iter().map(|c| c.file_stem().unwrap_or_default().to_string_lossy().into_owned()).collect();
    let shared = |s: &String| stems.iter().filter(|o| o.eq_ignore_ascii_case(s)).count() > 1;
    stems.iter().enumerate().map(|(i, s)| if shared(s) { format!("{:02}_{s}", i + 1) } else { s.clone() }).collect()
}

/// The frames of the clips `names` already in `dir` that this run did not
/// take: left by a run with other settings, and gone before a trainer
/// pointed at the folder takes them for photos of this one.
fn clear_stale(dir: &Path, names: &[String], taken: &[PathBuf]) {
    let ours = |file: &str| {
        names.iter().any(|n| file.strip_prefix(n.as_str()).and_then(|r| r.strip_prefix('_')).and_then(|r| r.strip_suffix(".jpg").or(r.strip_suffix(".part"))).is_some_and(|r| r.len() == 6 && r.bytes().all(|c| c.is_ascii_digit())))
    };
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if ours(&e.file_name().to_string_lossy()) && !taken.contains(&e.path()) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// What `take` took.
pub struct Taken {
    /// The frames of every clip, in the clip's order, as photos.
    pub frames: Vec<Vec<PathBuf>>,
    /// The same in a few words, for the run's record.
    pub note: String,
}

/// The photos of a run out of its clips: about `count` frames in all, or one
/// each time the picture has moved `step` of the frame when a step is given.
/// A count that was `asked` for is met whatever step it takes; one that was
/// not is kept between the least and the most a step may be, so that a short
/// clip gives few frames and a long one more than `count`.
/// Without `thin` every stretch is taken alike, flat or not.
/// They are written to `dir`, with a table of what each one is.
pub fn take(t: &Tools, clips: &[Clip], dir: &Path, count: usize, asked: bool, step: Option<f32>, thin: bool) -> Result<Taken, String> {
    let names = names(&clips.iter().map(|c| c.path.clone()).collect::<Vec<_>>());
    let mut seen: Vec<(&Clip, Measured)> = Vec::new();
    for c in clips {
        let (w, h) = c.shown();
        say(&format!("{}: a video, {w}x{h}, {:.0} s at {:.2} frames a second. Every frame is looked at, small, for how sharp it is and how far the picture has moved", c.path.display(), c.seconds, c.fps));
        let t0 = std::time::Instant::now();
        let mut m = measure(t, c, SHARP)?;
        if !thin {
            m.alike();
        }
        say(&format!("  {} frames in {:.0} s", m.len(), t0.elapsed().as_secs_f64()));
        seen.push((c, m));
    }
    let measured: Vec<&Measured> = seen.iter().map(|(_, m)| m).collect();
    let (least, most) = if asked { (LEAST / 10.0, MOST * 10.0) } else { (LEAST, MOST) };
    let step = step.unwrap_or_else(|| step_for(&measured, count, SLACK, &worth, least, most));
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot make {}: {}", dir.display(), crate::fsx::explain(&e)))?;
    let mut table = String::from("photo\tvideo\tframe\tseconds\tsharp\tmoved\tapart\twide\n");
    let (mut frames, mut all, mut still) = (Vec::new(), Vec::new(), 0);
    for (k, (c, m)) in seen.iter().enumerate() {
        let mut picks = pick(m, step, SLACK, &worth);
        // A camera on a tripod, a thing on a turntable: the picture goes
        // nowhere whatever step was asked for, and there is nothing to go by but the clock.
        let by_the_clock = pick(m, LEAST, SLACK, &worth).len() < FEW;
        if by_the_clock {
            let most = ((m.time[m.len() - 1] - m.time[0]) * STILL_RATE).ceil() as usize;
            picks = by_clock(m, most.min(count / clips.len()).max(2), &|i| m.sharp[i]);
            still += 1;
        }
        say(&format!(
            "  {} frames are taken from {}: {}",
            picks.len(),
            c.path.file_name().unwrap_or_default().to_string_lossy(),
            if by_the_clock {
                format!("the picture hardly moves in it, so by the clock, the sharpest of every {:.1} s", (m.time[m.len() - 1] - m.time[0]) / picks.len() as f64)
            } else {
                // The rate that comes to, where the camera dawdles and where it hurries: a tenth of the gaps are longer, a tenth shorter.
                let mut gaps: Vec<f64> = picks.windows(2).map(|p| m.time[p[1]] - m.time[p[0]]).filter(|g| *g > 0.0).collect();
                gaps.sort_by(|a, b| a.total_cmp(b));
                let rate = |share: f64| gaps.get(((gaps.len().max(1) - 1) as f64 * share).round() as usize).map_or(0.0, |g| 1.0 / g);
                format!(
                    "one each time the picture has moved {:.0} percent of the frame, the sharpest within half of that either way: {:.1} to {:.1} frames a second as the camera slows and quickens",
                    step * 100.0,
                    rate(0.9),
                    rate(0.1)
                )
            }
        ));
        // Said only where it changed something: how much of the clip slid by as one piece, and what that got.
        let flat = |i: usize| m.wide[i] > 1.5;
        let seconds: f64 = (1..m.len()).filter(|i| flat(*i)).map(|i| m.time[i] - m.time[i - 1]).sum();
        if !by_the_clock && seconds > 0.0 {
            say(&format!(
                "  for {seconds:.0} of its {:.0} s the picture slides by as one piece (a flat side close up, or the camera turning where it stands): frames there are up to {:.0} times as far apart, {} of the {} (--no-thin takes every stretch alike)",
                m.time[m.len() - 1] - m.time[0],
                m.wide.iter().copied().fold(1.0, f32::max).min((step.max(WIDEST) / step).max(1.0)),
                picks.iter().filter(|i| flat(**i)).count(),
                picks.len()
            ));
        }
        let t0 = std::time::Instant::now();
        let paths = cut(t, c, m, &picks, dir, &names[k])?;
        say(&format!("  written to {} in {:.0} s", dir.display(), t0.elapsed().as_secs_f64()));
        let apart = m.apart();
        for (j, (n, p)) in picks.iter().zip(&paths).enumerate() {
            let moved = if j == 0 { 0.0 } else { m.moved(picks[j - 1], *n) };
            let share = if apart[*n].is_nan() { String::new() } else { format!("{:.3}", apart[*n]) };
            table.push_str(&format!("{}\t{}\t{n}\t{:.4}\t{:.1}\t{moved:.4}\t{share}\t{:.2}\n", p.file_name().unwrap_or_default().to_string_lossy(), c.path.display(), m.time[*n], m.sharp[*n], m.wide[*n]));
        }
        all.extend(paths.iter().cloned());
        frames.push(paths);
    }
    clear_stale(dir, &names, &all);
    crate::fsx::write_text(&dir.join("frames.tsv"), &table)?;
    let note = format!(
        "{} frames of {} video(s), {}",
        all.len(),
        clips.len(),
        if still == clips.len() { "by the clock".to_string() } else { format!("one each {:.3} of the frame moved{}", step, if still > 0 { format!(" ({still} by the clock)") } else { String::new() }) }
    );
    Ok(Taken { frames, note })
}

/// `vloopmap frames <clip> [table]`: measure a clip and say what there is
/// in it; with a second path, write every frame's measurements there.
pub fn look(clip: &str, table: Option<&str>, long: usize) -> Result<(), String> {
    let t = tools(false)?;
    let c = probe(&t, &crate::scan::absolute(clip)?)?;
    let (w, h) = c.shown();
    say(&format!("{}: {w}x{h}, {:.2} frames a second, {:.1} s", c.path.display(), c.fps, c.seconds));
    let t0 = std::time::Instant::now();
    let mut m = measure(&t, &c, long)?;
    let n = m.len();
    say(&format!("{n} frames looked at in {:.1} s; the picture moves {:.2} of the frame from first to last and {:.4} a frame at the median", t0.elapsed().as_secs_f64(), m.moved(0, n - 1), {
        let mut v: Vec<f32> = (0..n).map(|i| m.speed(i)).collect();
        *v.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b)).1
    }));
    // What a run would take at one step and another, for choosing --move or --frames by.
    let seconds = (m.time[n - 1] - m.time[0]).max(1e-9);
    for step in [0.05, 0.1, 0.15, 0.2, 0.3, 0.45] {
        let picks = pick(&m, step, SLACK, &worth);
        let mut gaps: Vec<f64> = picks.windows(2).map(|p| m.time[p[1]] - m.time[p[0]]).filter(|g| *g > 0.0).collect();
        gaps.sort_by(|a, b| a.total_cmp(b));
        let rate = |share: f64| gaps.get(((gaps.len().max(1) - 1) as f64 * share).round() as usize).map_or(0.0, |g| 1.0 / g);
        say(&format!(
            "  --move {step:<4} takes {:>4} frames: {:.1} a second over the clip, {:.1} where the camera is slow and {:.1} where it is quick",
            picks.len(),
            picks.len() as f64 / seconds,
            rate(0.9),
            rate(0.1)
        ));
    }
    // The same number of frames by the clock, for what a frame rate would have left between them.
    let picks = pick(&m, 0.2, SLACK, &worth);
    if picks.len() > 2 {
        let by_clock: Vec<usize> = (0..picks.len()).map(|i| i * (n - 1) / (picks.len() - 1)).collect();
        // A gap is a thinned one when the step was wider where it began: the narrowest step met on the way is the one in force.
        let thinned = |w: &[usize]| m.wide[w[0]] > 1.01;
        let gaps = |p: &[usize], thin: bool| {
            let mut d: Vec<f32> = p.windows(2).filter(|w| thinned(w) == thin).map(|w| m.moved(w[0], w[1])).collect();
            d.sort_by(|a, b| a.total_cmp(b));
            d
        };
        let marks = |d: &[f32]| if d.is_empty() { (0.0, 0.0) } else { (d[(d.len() - 1) * 9 / 10], d[d.len() - 1]) };
        let ((moved_90, moved_most), flat) = (marks(&gaps(&picks, false)), gaps(&picks, true));
        let mut clock: Vec<f32> = by_clock.windows(2).map(|w| m.moved(w[0], w[1])).collect();
        clock.sort_by(|a, b| a.total_cmp(b));
        let (clock_90, clock_most) = marks(&clock);
        say(&format!(
            "  the {} frames of --move 0.2 are at most {moved_most:.2} of the frame apart (a tenth of them over {moved_90:.2}){}; as many at a fixed {:.1} a second would be up to {clock_most:.2} apart (a tenth over {clock_90:.2})",
            picks.len(),
            if flat.is_empty() { String::new() } else { format!(", and {} of them up to {:.2} where the picture slides by as one piece", flat.len(), marks(&flat).1) },
            picks.len() as f64 / seconds
        ));
    }
    // Where the clip is one thing and where another: by tenths of it, how far
    // the picture moves, how far its parts move against each other as a share
    // of that, and what a run takes there with the thinning and without.
    let apart = m.apart();
    let about = 200;
    let step = step_for(&[&m], about, SLACK, &worth, LEAST, MOST);
    let thin = pick(&m, step, SLACK, &worth);
    let wide = std::mem::replace(&mut m.wide, vec![1.0; n]);
    let step_alike = step_for(&[&m], about, SLACK, &worth, LEAST, MOST);
    let alike = pick(&m, step_alike, SLACK, &worth);
    m.wide = wide;
    say(&format!(
        "  by tenths of the clip, for the {about} frames or so a run takes of it: how far the picture moves, how far its parts move against each other as a share of that (under {FLAT} it slides by as one piece and frames are taken further apart), and the frames taken (a step of {step:.3}; with every stretch alike, {step_alike:.3})"
    ));
    for k in 0..10 {
        let (from, to) = (m.time[0] + seconds * k as f64 / 10.0, m.time[0] + seconds * (k + 1) as f64 / 10.0);
        let inside = |i: usize| m.time[i] >= from && (m.time[i] < to || k == 9);
        let moves: f32 = (0..n).filter(|i| inside(*i)).map(|i| m.speed(i)).sum();
        let mut shares: Vec<f32> = (0..n).filter(|i| inside(*i) && !apart[*i].is_nan()).map(|i| apart[i]).collect();
        shares.sort_by(|a, b| a.total_cmp(b));
        say(&format!(
            "    {from:>6.1} to {to:>6.1} s: moves {moves:>5.2}, parts {}: {:>3} frames ({} alike)",
            shares.get(shares.len() / 2).map_or("  - ".to_string(), |s| format!("{s:.2}")),
            thin.iter().filter(|i| inside(**i)).count(),
            alike.iter().filter(|i| inside(**i)).count()
        ));
    }
    if let Some(p) = table {
        let mut text = String::from("frame\tseconds\tsharp\tsharp_half\tspeed\tapart\twide\tplaces\n");
        for i in 0..n {
            let places: Vec<String> = m.places(i).iter().map(|p| format!("{:.5},{:.5}", p[0], p[1])).collect();
            let share = if apart[i].is_nan() { String::new() } else { format!("{:.4}", apart[i]) };
            text.push_str(&format!("{i}\t{:.6}\t{:.2}\t{:.2}\t{:.6}\t{share}\t{:.3}\t{}\n", m.time[i], m.sharp[i], m.sharp_half[i], m.speed(i), m.wide[i], places.join(" ")));
        }
        crate::fsx::write_text(Path::new(p), &text)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_video_is_known_by_its_name() {
        assert!(is_video_name("a.MOV") && is_video_name("walk.round.mp4") && is_video_name("x.m2ts"));
        assert!(!is_video_name("mov") && !is_video_name("a.jpg") && !is_video_name("amov") && !is_video_name("x.insv"));
    }

    #[test]
    fn the_header_is_read_whatever_way_the_clip_is_held() {
        let p = Path::new("a.mp4");
        let c = read_header(p, "width=1920\nheight=1080\nr_frame_rate=30/1\navg_frame_rate=87300000/2918597\nduration=64.857711\nnb_frames=1940\nrotation=-90\n").unwrap();
        assert_eq!((c.shown(), c.count, c.fps), ((1080, 1920), 1940, 30.0));
        let c = read_header(p, "width=3840\nheight=2160\nr_frame_rate=30000/1001\navg_frame_rate=30000/1001\nduration=10.01\nnb_frames=N/A\n").unwrap();
        assert_eq!((c.shown(), c.count), ((3840, 2160), 300));
        // An older ffprobe says it in a tag; a rate of 1000 a second is a time base, not a rate.
        let c = read_header(p, "width=640\nheight=360\nr_frame_rate=90000/1\navg_frame_rate=25/1\nTAG:rotate=270\n").unwrap();
        assert_eq!((c.shown(), c.fps), ((360, 640), 25.0));
        assert!(read_header(p, "codec_type=audio\n").is_err());
    }

    /// A picture with something to follow everywhere, and a frame of it at any offset.
    struct Scene {
        w: usize,
        px: Vec<f32>,
    }
    impl Scene {
        fn new() -> Scene {
            let (w, h) = (1100, 700);
            let mut seed = 7u32;
            let mut noise: Vec<f32> = (0..w * h)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as f32
                })
                .collect();
            // Smoothed twice: detail of a few pixels, as a real frame has at this size.
            for _ in 0..2 {
                let old = noise.clone();
                for y in 1..h - 1 {
                    for x in 1..w - 1 {
                        noise[y * w + x] = (old[y * w + x] * 4.0 + old[y * w + x - 1] + old[y * w + x + 1] + old[(y - 1) * w + x] + old[(y + 1) * w + x]) / 8.0;
                    }
                }
            }
            Scene { w, px: noise }
        }
        /// A 640x360 frame whose top left is at (x, y) of the picture, between pixels too.
        fn frame(&self, x: f32, y: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(640 * 360);
            for r in 0..360 {
                for c in 0..640 {
                    let (fx, fy) = (x + c as f32, y + r as f32);
                    let (ix, iy) = (fx.floor() as usize, fy.floor() as usize);
                    let (ax, ay) = (fx - ix as f32, fy - iy as f32);
                    let at = |i: usize, j: usize| self.px[j * self.w + i];
                    let v = at(ix, iy) * (1.0 - ax) * (1.0 - ay) + at(ix + 1, iy) * ax * (1.0 - ay) + at(ix, iy + 1) * (1.0 - ax) * ay + at(ix + 1, iy + 1) * ax * ay;
                    out.push((v * 2.0 - 127.0).clamp(0.0, 255.0) as u8);
                }
            }
            out
        }
    }

    fn measured(scene: &Scene, path: impl Fn(usize) -> (f32, f32), frames: usize) -> Measured {
        let mut meter = Meter::new(640, 360);
        for i in 0..frames {
            let (x, y) = path(i);
            meter.frame(&scene.frame(x, y));
        }
        let mut m = meter.out;
        m.time = (0..frames).map(|i| i as f64 / 30.0).collect();
        m
    }

    #[test]
    fn movement_is_measured_slow_or_fast_and_shake_cancels() {
        let s = Scene::new();
        // Slow: a tenth of a pixel a frame, 30 pixels in all, 4.7 percent of the width.
        let m = measured(&s, |i| (20.0 + 0.1 * i as f32, 20.0), 300);
        let got = m.moved(0, 299);
        assert!((got - 29.9 / 640.0).abs() < 0.004, "slow: {got}");
        // Fast, and down as well as across: 9 and 4 pixels a frame.
        let m = measured(&s, |i| (20.0 + 9.0 * i as f32, 20.0 + 4.0 * i as f32), 40);
        let (want, got) = ((39.0f32 * 9.0 / 640.0).hypot(39.0 * 4.0 / 360.0), m.moved(0, 39));
        assert!((got - want).abs() < 0.03 * want, "fast: {got} against {want}");
        assert!((m.speed(20) - want / 39.0).abs() < 0.1 * want / 39.0);
        // A camera that shakes and goes nowhere has moved only as far as it is
        // from where it began, however far it travelled on the way (some 400 pixels here).
        let shake = |i: usize| (200.0 + 5.0 * (i as f32 * 1.3).sin(), 100.0 + 4.0 * (i as f32 * 0.9).cos());
        let m = measured(&s, shake, 120);
        for to in [60, 119] {
            let (a, b) = (shake(0), shake(to));
            let want = ((b.0 - a.0) / 640.0).hypot((b.1 - a.1) / 360.0);
            assert!((m.moved(0, to) - want).abs() < 0.003, "shake to {to}: {} against {want}", m.moved(0, to));
        }
        // And a still one has not either.
        let m = measured(&s, |_| (50.0, 50.0), 40);
        assert!(m.moved(0, 39) < 0.001);
    }

    #[test]
    fn frames_are_taken_by_movement_not_by_the_clock() {
        let s = Scene::new();
        // The camera stands for 60 frames, crosses 240 pixels in 60, and stands again.
        let m = measured(&s, |i| (20.0 + 4.0 * (i.clamp(60, 120) - 60) as f32, 30.0), 180);
        let picks = pick(&m, 0.05, 0.0, &|_| 0.0);
        // 240 of 640 pixels is 0.375 of the frame: a frame every 0.05 is seven or eight, all from the crossing.
        assert!((7..=9).contains(&picks.len()), "{picks:?}");
        assert!(picks[1..].iter().all(|p| (60..=121).contains(p)), "{picks:?}");
        // With room to choose, the frame rated highest in reach is the one taken.
        let picks = pick(&m, 0.05, 0.5, &|c| if c.frame % 5 == 0 { 1.0 } else { 0.0 });
        assert!(picks[1..].iter().all(|p| p % 5 == 0), "{picks:?}");
        // The step for a count: asked for four frames, four or so come.
        let flat = |_: &Candidate| 0.0;
        let step = step_for(&[&m], 4, 0.0, &flat, 0.01, 0.5);
        assert!((3..=4).contains(&pick(&m, step, 0.0, &flat).len()), "{step}");
    }

    #[test]
    fn the_rule_that_chooses_sees_sharpness_and_how_far_off_the_step() {
        let s = Scene::new();
        // A steady crossing, 2 pixels a frame: a step of 0.05 of 640 pixels is 16 frames.
        let m = measured(&s, |i| (20.0 + 2.0 * i as f32, 30.0), 120);
        let seen = std::sync::Mutex::new(Vec::new());
        let picks = pick(&m, 0.05, 0.5, &|c| {
            seen.lock().unwrap().push(*c);
            -c.off.abs()
        });
        // Sharpness comes as a share of the sharpest in reach, and reach is half a step either way.
        let seen = seen.into_inner().unwrap();
        assert!(seen.iter().all(|c| c.sharp > 0.0 && c.sharp <= 1.0 && c.off.abs() < 0.56), "{seen:?}");
        assert!(seen.iter().any(|c| c.sharp == 1.0) && seen.iter().any(|c| c.off < -0.4) && seen.iter().any(|c| c.off > 0.4));
        // A rule that wants the step and nothing else gets it: a frame every 16, give or take one.
        assert!(picks.len() > 5 && picks.windows(2).all(|p| (15..=17).contains(&(p[1] - p[0]))), "{picks:?}");
    }

    #[test]
    fn a_blurred_frame_is_less_sharp() {
        let s = Scene::new();
        let sharp = s.frame(10.0, 10.0);
        // Smeared 6 pixels along x, as a camera moving while the shutter is open smears it.
        let mut blurred = sharp.clone();
        for r in 0..360 {
            for c in 0..634 {
                blurred[r * 640 + c] = (sharp[r * 640 + c..][..6].iter().map(|v| *v as u32).sum::<u32>() / 6) as u8;
            }
        }
        assert!(sharpness(&blurred, 640, 360) < 0.5 * sharpness(&sharp, 640, 360));
    }

    #[test]
    fn the_tracker_says_which_blocks_it_could_not_follow() {
        let s = Scene::new();
        // The right of every frame is bare: nothing there to follow.
        let mut meter = Meter::new(640, 360);
        for i in 0..12 {
            let mut f = s.frame(20.0 + 2.0 * i as f32, 20.0);
            for r in 0..360 {
                f[r * 640 + 300..(r + 1) * 640].fill(128);
            }
            meter.frame(&f);
        }
        let m = meter.out;
        assert_eq!(m.plain[0], 0);
        // Blocks stand six across: the two columns on the right are plain in
        // every frame after the first, the two on the left in none.
        for p in &m.plain[1..] {
            for row in 0..4 {
                assert!(p >> (row * 6 + 4) & 3 == 3 && p >> (row * 6) & 3 == 0, "{p:024b}");
            }
        }
        // A picture crossing as one piece, followed in real frames, has parts that hardly move against each other.
        let m = measured(&s, |i| (20.0 + 2.5 * i as f32, 20.0), 150);
        assert!(m.apart()[30..120].iter().all(|a| *a < 0.05), "{:?}", &m.apart()[30..34]);
    }

    /// A clip of 24 blocks made by hand: `moves(frame, block)` is how far that block's picture goes in that frame.
    fn made(frames: usize, moves: impl Fn(usize, usize) -> f32) -> Measured {
        let (mut at, mut pos) = (vec![[0f32; 2]; 24], Vec::new());
        for i in 0..frames {
            for (k, p) in at.iter_mut().enumerate().filter(|_| i > 0) {
                p[0] += moves(i, k);
            }
            pos.extend(at.iter().copied());
        }
        let mut m = Measured { time: (0..frames).map(|i| i as f64 / 30.0).collect(), sharp: vec![1.0; frames], sharp_half: vec![1.0; frames], pos, blocks: 24, plain: vec![0; frames], wide: Vec::new() };
        m.wide = m.widths(&wider);
        m
    }

    #[test]
    fn a_picture_that_slides_by_as_one_piece_is_taken_further_apart() {
        // Near things pass far ones for ten seconds (the blocks go at six
        // speeds); then a flat side fills the frame for ten more, every block
        // moving alike and twice as fast.
        let deep = |k: usize| 0.004 * (1.0 + 1.5 * (k % 6) as f32 / 5.0);
        let walk_then_close = |i: usize, k: usize| if i < 300 { deep(k) } else { 0.016 };
        let m = made(600, walk_then_close);
        let apart = m.apart();
        assert!(apart[..200].iter().all(|a| *a > FLAT) && apart[400..].iter().all(|a| *a < 0.01), "{} {}", apart[100], apart[500]);
        assert!(m.wide[..200].iter().all(|w| *w == 1.0) && m.wide[400..].iter().all(|w| *w > 100.0));
        let mut same = made(600, walk_then_close);
        same.alike();
        let none = |_: &Candidate| 0.0;
        let (thin, alike) = (pick(&m, 0.1, 0.0, &none), pick(&same, 0.1, 0.0, &none));
        let within = |p: &[usize], from: usize, to: usize| p.iter().filter(|i| (from..to).contains(*i)).count();
        // The walk is taken as it was, frame for frame; the close pass gives a tenth of what it did
        // (a frame every seventh, 0.112 of the frame, against one every 63rd).
        assert_eq!(thin.iter().take_while(|i| **i < 200).collect::<Vec<_>>(), alike.iter().take_while(|i| **i < 200).collect::<Vec<_>>());
        assert!(within(&alike, 400, 600) >= 25 && (2..=5).contains(&within(&thin, 400, 600)), "{thin:?}");
        // And no two frames are over a whole frame apart, however flat the picture, with give and take as without.
        for slack in [0.0, SLACK] {
            let thin = pick(&m, 0.1, slack, &none);
            assert!(thin.windows(2).all(|p| m.moved(p[0], p[1]) <= WIDEST + 0.02), "{thin:?}");
        }
        // A count asked for is still met: the walk gives what the close pass no longer does.
        let step = step_for(&[&m], 30, 0.0, &none, LEAST, MOST);
        assert!((27..=31).contains(&pick(&m, step, 0.0, &none).len()) && step < 0.1, "{step}");

        // A clip that is one piece from end to end is thinned against itself, which is not at all;
        // and one whose camera stands still says nothing either way.
        assert!(made(300, |_, _| 0.01).wide.iter().all(|w| *w == 1.0));
        let still = made(300, |_, _| 0.0);
        assert!(still.apart().iter().all(|a| a.is_nan()) && still.wide.iter().all(|w| *w == 1.0));
    }

    #[test]
    fn a_decode_that_stops_part_way_is_not_the_clip() {
        let clip = |seconds: f64| Clip { path: PathBuf::from("walk.mov"), w: 640, h: 360, quarter: false, fps: 30.0, count: 0, seconds };
        let to = |end: f64| (0..=(end * 30.0) as usize).map(|i| i as f64 / 30.0).collect::<Vec<_>>();
        // 38 s read of 83: what a drive that stopped answering left, and ffmpeg called a success.
        assert!(short(&clip(83.5), &to(38.5)));
        // Read to the end, or to a frame or two short of what the header says.
        assert!(!short(&clip(83.5), &to(83.4)) && !short(&clip(83.5), &to(80.0)));
        // A header with no length in it, and a clip with nothing read, are other errors' business.
        assert!(!short(&clip(0.0), &to(5.0)) && !short(&clip(83.5), &[]));
    }

    #[test]
    fn a_still_clip_is_taken_by_the_clock_at_its_sharpest() {
        let s = Scene::new();
        let m = measured(&s, |_| (40.0, 40.0), 90);
        // Nothing moves: movement gives the one frame, whatever the step.
        assert_eq!(pick(&m, LEAST, SLACK, &|_| 0.0).len(), 1);
        // The clock gives one of each stretch, the one rated highest.
        let picks = by_clock(&m, 9, &|i| if i % 10 == 7 { 1.0 } else { 0.0 });
        assert_eq!(picks, (0..9).map(|k| k * 10 + 7).collect::<Vec<_>>());
        // No more can be asked for than there are frames.
        assert_eq!(by_clock(&m, 500, &|_| 0.0).len(), 90);
    }

    #[test]
    fn frames_are_named_for_their_clip_and_old_ones_cleared() {
        let d = crate::fsx::test_dir("video-frames");
        let clips = [d.join("a").join("walk.MOV"), d.join("b").join("walk.mov"), d.join("b").join("yard.mp4")];
        // Two clips of one name are told apart; one of its own keeps it.
        let named = names(&clips);
        assert_eq!(named, ["01_walk", "02_walk", "yard"]);
        // A run with other settings left frames behind: this run's stay, the rest of these clips' go.
        let kept = d.join("yard_000010.jpg");
        for n in ["yard_000010.jpg", "yard_000020.jpg", "01_walk_000003.part", "yard_notes.jpg", "yard_12.jpg", "other_000001.jpg", "frames.tsv"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        clear_stale(&d, &named, std::slice::from_ref(&kept));
        let mut left: Vec<String> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, ["frames.tsv", "other_000001.jpg", "yard_000010.jpg", "yard_12.jpg", "yard_notes.jpg"]);
        let _ = std::fs::remove_dir_all(d);
    }
}
