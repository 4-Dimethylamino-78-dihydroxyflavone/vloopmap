//! Before anything is loaded: will this run fit, and in what shape.
//!
//! The card's memory is spent in four stages that never overlap (encoder,
//! loop, camera head, depth head), so the run needs the largest of the
//! four, not their sum. Two things can be turned down without changing the
//! result: how many rows the wide temporaries cover at once, and how many
//! frames the encoder takes at a time. When that is not enough the working
//! size goes down a step, which does change the result and is said out loud.

use crate::gpu::Gpu;
use crate::heads;
use crate::model::{self, Geom, Loop, D};
use crate::weights::{self, Weights};
use std::process::Command;

const MIB: usize = 1 << 20;

/// Working sizes tried in turn, long side in pixels.
pub const SIZES: [usize; 5] = [512, 448, 384, 320, 256];

/// LoopMap is the quick way to cameras and points, and the default plan
/// keeps it so. A pass that would take longer than this many seconds (by
/// `Plan::pass_seconds`) sends a run that named no size down the ladder: a
/// pass costs the fourth power of the working size.
pub const QUICK_PASS: f64 = 60.0;

/// Seconds a pass may take in a run held to `budget` seconds: three passes
/// make a reconstruction, and they get a third of the time at most.
pub fn pass_limit(budget: Option<f64>) -> f64 {
    budget.map_or(QUICK_PASS, |b| QUICK_PASS.min(b / 9.0))
}
/// A folder that would have to be worked under this size to keep its passes
/// quick is given to vfold instead, when vfold is there: the views that
/// cover the set, at the full size, tell the model more than every view small.
pub const FOLD_BELOW: usize = 384;

/// The size a set of `count` photos of shape `h` x `w` is worked at when
/// only the time of a pass decides: the first whose pass is quick, else the
/// smallest. `speed` is the card's (`Gpu::speed`), `limit` the seconds a pass may take.
pub fn quick_size(count: usize, h: usize, w: usize, speed: (f64, f64), limit: f64) -> usize {
    let quick = |s: &&usize| {
        let (h, w) = crate::img::size(h, w, **s);
        pass_seconds(Geom { f: count, h, w }, speed) <= limit
    };
    *SIZES.iter().find(quick).unwrap_or(SIZES.last().unwrap())
}

/// Whether the passes have stopped converging: the latest did not move the
/// result at least a tenth less than the calmest one before it. `signals`
/// are the movements of pass 2 onward. A set that settles halves its
/// movement pass after pass and is never caught by this. One that does not
/// falls for 3 to 7 passes and then creeps, hovers or swings; at a tenth a
/// pass, settling from there is some twenty passes away, and the cameras
/// have stopped moving long before (53 handheld photos: after 4 passes they
/// are within half a percent and 0.15 degrees of where 8 passes put them).
pub fn stalled(signals: &[f32]) -> bool {
    let Some((last, before)) = signals.split_last() else { return false };
    before.iter().copied().fold(f32::INFINITY, f32::min) * GAIN < *last
}
/// What a pass must shave off the movement to be worth the next one.
const GAIN: f32 = 0.9;

/// Minutes a whole run is held to when --minutes names none.
pub const MINUTES: u32 = 30;

/// The most photos vfold is given to choose from. It decodes every one: a
/// quarter of a second each for 24 megapixels on a hard disk, embedding
/// included (1707 photos: 7 to 8 minutes). A third of the run is its share.
/// Without the card (`cpu`) half a second: 60 photos of 0.7 megapixels, on 12
/// threads that had other work too. Larger photos add their decoding to that.
pub fn fold_most(budget_s: f64, cpu: bool) -> usize {
    (budget_s / 3.0 / if cpu { 0.48 } else { 0.28 }) as usize
}

/// Seconds vsky takes for a photo, on the card and without it (measured as above).
pub fn sky_seconds(cpu: bool) -> f64 {
    if cpu { 0.67 } else { 0.3 }
}

/// Seconds of work left when the passes end: the heads and the exports, and
/// vppisp where it runs (173 photos: 15, 7 and 80 s).
pub fn after_passes(photos: usize, ppisp: bool) -> f64 {
    10.0 + photos as f64 * if ppisp { 0.6 } else { 0.15 }
}

/// Most passes when -k names none: the reference's limit. Scenes that
/// settle do so in 3 to 8 (a dozen photos of one thing; 172 drone photos in
/// a grid); one that does not (handheld sets of 50 to 240 photos around
/// buildings) is stopped by `stalled`, so the limit is reached only under
/// --fixed or by a run that keeps converging slowly all the way.
pub const PASSES: usize = 32;

/// The nearest size the model can take: a multiple of the 16-pixel patch.
pub fn snap(size: usize) -> usize {
    ((size + 8) / 16 * 16).max(64)
}

/// (total, free) bytes of the card the driver opened. `nvidia-smi` is asked
/// first: on Windows the driver's own count ignores what other programs
/// hold, and memory taken past the real free amount is not refused there
/// but served from system RAM, at a tenth of the speed.
pub fn card(g: &Gpu) -> (usize, usize) {
    let (free, total) = g.mem();
    // A driver that will not say (0, 0): --vram has to.
    if total == 0 {
        return (0, 0);
    }
    let smi = Command::new("nvidia-smi").args(["--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"]).output();
    if let Ok(o) = smi {
        for line in String::from_utf8_lossy(&o.stdout).lines() {
            let v: Vec<usize> = line.split(',').filter_map(|s| s.trim().parse().ok()).collect();
            // The same card: its total agrees with the driver's to 2%.
            if v.len() == 2 && (v[0] * MIB).abs_diff(total) < total / 50 {
                return (total, (v[1] * MIB).min(free));
            }
        }
    }
    (total, free)
}

/// (free RAM, free commit) on Windows.
#[cfg(windows)]
fn status() -> Option<(usize, usize)> {
    #[repr(C)]
    struct Status {
        len: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_commit: u64,
        avail_commit: u64,
        rest: [u64; 3],
    }
    extern "system" {
        fn GlobalMemoryStatusEx(s: *mut Status) -> i32;
    }
    let mut s = Status { len: std::mem::size_of::<Status>() as u32, load: 0, total_phys: 0, avail_phys: 0, total_commit: 0, avail_commit: 0, rest: [0; 3] };
    // Safety: the struct is the documented MEMORYSTATUSEX, its length field set.
    (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some((s.avail_phys as usize, s.avail_commit as usize))
}

/// Bytes Windows will still promise to programs (RAM and page file together,
/// less what is promised already). Memory on the card is charged to it like
/// RAM is, so a card with room to spare still refuses when this runs out.
/// None where there is no such limit to ask about.
pub fn commit_free() -> Option<usize> {
    #[cfg(windows)]
    {
        status().map(|s| s.1)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Bytes of RAM free for the taking, when the system will say.
pub fn ram_free() -> Option<usize> {
    #[cfg(windows)]
    {
        status().map(|s| s.0)
    }
    #[cfg(not(windows))]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
        line.split_whitespace().nth(1)?.parse::<usize>().ok().map(|kb| kb * 1024)
    }
}

/// Bytes this user may still write on the disk that holds `path` (or its
/// nearest existing parent), when the system will say.
pub fn disk_free(path: &std::path::Path) -> Option<u64> {
    let mut dir = path;
    while !dir.is_dir() {
        dir = dir.parent()?;
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        extern "system" {
            fn GetDiskFreeSpaceExW(dir: *const u16, avail: *mut u64, total: *mut u64, free: *mut u64) -> i32;
        }
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
        let mut avail = 0u64;
        // Safety: a NUL-terminated path, one u64 to fill, the two optional outputs left out.
        (unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, std::ptr::null_mut(), std::ptr::null_mut()) } != 0).then_some(avail)
    }
    #[cfg(not(windows))]
    {
        // df is POSIX; the layout of statvfs is not the same everywhere.
        let out = std::process::Command::new("df").arg("-Pk").arg(dir).output().ok()?;
        String::from_utf8_lossy(&out.stdout).lines().nth(1)?.split_whitespace().nth(3)?.parse::<u64>().ok().map(|kb| kb * 1024)
    }
}

/// Part of the free memory that is left alone: the desktop and other
/// programs move while a run is under way.
pub fn headroom(total: usize) -> usize {
    (total / 32).max(256 * MIB)
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub geom: Geom,
    /// Rows the wide temporaries cover at once.
    pub cap: usize,
    /// Frames the encoder takes at a time.
    pub chunk: usize,
    /// Bytes on the card at the height of each stage: encoder, loop, camera, depth.
    pub need: [usize; 4],
    /// Bytes of RAM for the tapped layers, the frames and the depth maps.
    pub ram: usize,
}
impl Plan {
    pub fn peak(&self) -> usize {
        *self.need.iter().max().unwrap()
    }
    /// Seconds one pass takes on a card of this `speed`.
    pub fn pass_seconds(&self, speed: (f64, f64)) -> f64 {
        pass_seconds(self.geom, speed)
    }
}

/// Seconds one pass takes, by the multiply-adds in it and the rate measured
/// with CUDA on an RTX 4060 Ti. `speed` is the share of that rate the
/// matrix products and the attention run at (`Gpu::speed`: 1 for CUDA, a
/// guide to order of magnitude on another card; measured at the start for
/// the Vulkan backend).
pub fn pass_seconds(geom: Geom, speed: (f64, f64)) -> f64 {
    let (f, t, n) = (geom.f as f64, geom.t() as f64, geom.n() as f64);
    let linear = n * 12.0 * (D * D) as f64 * 48.0;
    let attention = 2048.0 * (19.0 * n * n + 24.0 * f * t * t);
    linear / (1.05e13 * speed.0) + attention / (1.05e13 * speed.1)
}

/// The most photos of this working size whose pass is still quick: what to
/// ask vfold for when a set is too large for the full size.
pub fn quick_count(h: usize, w: usize, speed: (f64, f64), limit: f64) -> usize {
    let quick = |f: usize| pass_seconds(Geom { f, h, w }, speed) <= limit;
    let (mut most, mut over) = (1, 1 << 20);
    while most + 1 < over {
        let mid = (most + over) / 2;
        if quick(mid) {
            most = mid;
        } else {
            over = mid;
        }
    }
    most
}

/// Bytes of RAM a run holds: the tapped layers, the frames and the depth maps.
pub fn ram(geom: Geom) -> usize {
    geom.n() * D * 4 * 8 + geom.f * geom.h * geom.w * (3 + 4 + 2)
}

/// The plan for `geom` within `budget` bytes of card memory, turning down
/// only what does not change the result. None when even that does not fit.
pub fn fit(w: &Weights, geom: Geom, budget: usize) -> Option<Plan> {
    let ram = ram(geom);
    let fixed = [w.stage_bytes(weights::CAMERA) + heads::camera_bytes(geom), w.stage_bytes(weights::DEPTH) + heads::depth_bytes(geom)];
    for cap in [8192, 4096, 2048, 1024, 512] {
        let looped = Loop::bytes(w, geom, cap);
        if looped > budget {
            continue;
        }
        for chunk in [16, 8, 4, 2, 1] {
            let chunk = chunk.min(geom.f);
            let enc = w.stage_bytes(weights::ENCODER) + geom.n() * D * 4 + model::encoder_bytes(geom, chunk, cap);
            if enc <= budget && fixed[0] <= budget && fixed[1] <= budget {
                return Some(Plan { geom, cap, chunk, need: [enc, looped, fixed[0], fixed[1]], ram });
            }
        }
    }
    None
}

/// What the smallest shape of this run would need: for the sentence that
/// says why it does not fit.
pub fn least(w: &Weights, geom: Geom) -> usize {
    let enc = w.stage_bytes(weights::ENCODER) + geom.n() * D * 4 + model::encoder_bytes(geom, 1, 512);
    let heads = (w.stage_bytes(weights::CAMERA) + heads::camera_bytes(geom)).max(w.stage_bytes(weights::DEPTH) + heads::depth_bytes(geom));
    Loop::bytes(w, geom, 512).max(enc).max(heads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_disk_under_a_folder_not_yet_made_is_its_parents() {
        let here = std::env::temp_dir();
        let free = disk_free(&here).expect("the temp folder is on a disk");
        assert!(free > 0);
        // A folder that does not exist yet is on the disk of the folder it will be made in.
        let deep = disk_free(&here.join("vloopmap-no-such").join("deeper")).unwrap();
        assert!(deep.abs_diff(free) < (1 << 30), "{deep} vs {free}");
        assert_eq!(disk_free(std::path::Path::new("")), None);
    }

    #[test]
    fn sizes_snap_to_the_patch() {
        assert_eq!([504, 448, 392, 336, 512, 500, 10].map(snap), [512, 448, 400, 336, 512, 496, 64]);
    }

    const ONE: (f64, f64) = (1.0, 1.0);

    #[test]
    fn a_short_limit_asks_for_quicker_passes_and_a_slow_card_for_fewer_photos() {
        assert_eq!(pass_limit(None), QUICK_PASS);
        assert_eq!(pass_limit(Some(1800.0)), QUICK_PASS);
        assert_eq!(pass_limit(Some(360.0)), 40.0);
        let (whole, tenth) = (quick_count(336, 512, ONE, QUICK_PASS), quick_count(336, 512, (0.1, 0.1), QUICK_PASS));
        assert!(tenth * 2 < whole && tenth * 4 > whole, "{tenth} of {whole}");
    }

    #[test]
    fn siblings_without_the_card_get_more_time() {
        // Half an hour: vfold has 600 s of it.
        assert_eq!((fold_most(1800.0, false), fold_most(1800.0, true)), (2142, 1250));
        assert!(sky_seconds(true) > 2.0 * sky_seconds(false));
    }

    #[test]
    fn headroom_is_a_floor_then_a_share() {
        assert_eq!(headroom(4096 * MIB), 256 * MIB);
        assert_eq!(headroom(16384 * MIB), 512 * MIB);
        assert_eq!(headroom(24576 * MIB), 768 * MIB);
    }

    #[test]
    fn passes_stop_when_they_stop_converging_and_never_on_the_way_to_settling() {
        // Movements of real runs, pass 2 onward. The index found is the pass before it.
        let first = |s: &[f32]| (1..=s.len()).find(|n| stalled(&s[..*n]));
        // 159 and 213 handheld photos, 170 of a room, 170 of 882 still creeping down.
        assert_eq!(first(&[2.1969, 1.7588, 1.7589, 1.4427, 1.2680, 1.1492, 1.1594]), Some(3));
        assert_eq!(first(&[3.3213, 2.7932, 1.9731, 1.4886, 1.2826, 1.2042, 1.3675]), Some(6));
        assert_eq!(first(&[1.62, 0.86, 0.89, 1.09]), Some(3));
        assert_eq!(first(&[1.71, 0.77, 0.53, 0.44, 0.39, 0.35, 0.34]), Some(7));
        // Sets that settled (under 0.2 at the last entry): 11, 14 and 172 photos.
        for settling in [&[0.870, 0.278, 0.155][..], &[1.24, 0.51, 0.29, 0.18], &[1.70, 0.70, 0.34, 0.19]] {
            assert_eq!(first(settling), None);
        }
        assert!(!stalled(&[]) && !stalled(&[0.9]));
    }

    #[test]
    fn a_set_too_large_to_work_whole_is_one_whose_quick_size_is_small() {
        assert_eq!(quick_size(100, 336, 512, ONE, QUICK_PASS), 512);
        assert_eq!(quick_size(239, 336, 512, ONE, QUICK_PASS), 384);
        assert!(quick_size(416, 336, 512, ONE, QUICK_PASS) < FOLD_BELOW);
        assert_eq!(quick_size(5000, 336, 512, ONE, QUICK_PASS), 256);
    }

    #[test]
    fn the_quick_count_is_the_last_under_the_limit() {
        let secs = |f: usize| pass_seconds(Geom { f, h: 336, w: 512 }, ONE);
        let n = quick_count(336, 512, ONE, QUICK_PASS);
        assert!(secs(n) <= QUICK_PASS && secs(n + 1) > QUICK_PASS, "{n}");
        assert!((150..200).contains(&n), "{n}");
    }

    #[test]
    fn a_pass_costs_what_was_measured() {
        // Six frames of 512 x 336 took 0.29 s a pass on the card the rate comes from.
        let s = pass_seconds(Geom { f: 6, h: 336, w: 512 }, ONE);
        assert!((s - 0.29).abs() < 0.05, "{s}");
    }
}
