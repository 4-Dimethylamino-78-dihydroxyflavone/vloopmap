//! What a bare copy of the executable lacks and a run cannot do without: the
//! weights, and for a video ffmpeg. Both are downloaded once when they are
//! nowhere (src/fetch.rs); the siblings a run can do without are near.rs's.

use crate::args::{self, Opts};
use crate::fetch::{self, Item};
use crate::util::say;
use crate::{near, plan, sha256, siblings};
use std::fs::File;
use std::path::{Path, PathBuf};

const WEIGHTS: &str = "weights.loopmap";
const WEIGHTS_BYTES: u64 = 2_770_232_576;
const WEIGHTS_SHA256: &str = "cb11e963a1842ca470e5fb02fda9a5764e3f67dd718d069c715a84190001b4d5";
/// The file whole, to know a copy by. It is not published in one piece.
const WHOLE: Item = Item { what: "the LoopMap weights", name: WEIGHTS, url: "", bytes: WEIGHTS_BYTES, sha256: WEIGHTS_SHA256, licence: TERMS };
const TERMS: &str = "Meta's FAIR Noncommercial Research License: noncommercial research use only";

/// The release carries the weight file in two halves: GitHub takes none over 2 GiB.
const HALVES: [Item; 2] = [
    Item {
        what: "the LoopMap weights, first half",
        name: "weights.loopmap.part1",
        url: "https://github.com/4-Dimethylamino-78-dihydroxyflavone/vloopmap/releases/download/v0.1.0/weights.loopmap.part1",
        bytes: 1_385_116_288,
        sha256: "e2d2bb6741d02d3698775c53db7dde537f7b28b504dcd86dc88145046821a3e0",
        licence: TERMS,
    },
    Item {
        what: "the LoopMap weights, second half",
        name: "weights.loopmap.part2",
        url: "https://github.com/4-Dimethylamino-78-dihydroxyflavone/vloopmap/releases/download/v0.1.0/weights.loopmap.part2",
        bytes: 1_385_116_288,
        sha256: "07f4d0cad4c4de2e460193bc6b04a8d9f26390da05f694639431e9fc9d4a16a4",
        licence: TERMS,
    },
];

const LICENCE: Item = Item {
    what: "the licence the weights come under",
    name: "WEIGHTS-LICENSE.txt",
    url: "https://github.com/4-Dimethylamino-78-dihydroxyflavone/vloopmap/releases/download/v0.1.0/WEIGHTS-LICENSE.txt",
    bytes: 13_782,
    sha256: "82ea3216d36bb4cf855b09e7a027edd09145d15f3ee3670721fd2a5ef3c0ee4f",
    licence: TERMS,
};

const FFMPEG: Item = Item {
    what: "ffmpeg 8.1, which reads video",
    name: "ffmpeg-8.1-essentials_build.zip",
    url: "https://github.com/GyanD/codexffmpeg/releases/download/8.1/ffmpeg-8.1-essentials_build.zip",
    bytes: 108_771_139,
    sha256: "8748283d821613d930b0e7be685aaa9df4ca6f0ad4d0c42fd02622b3623463c6",
    licence: "GPLv3, a program of its own that is only started",
};
const FFMPEG_DIR: &str = "ffmpeg-8.1";

fn held(p: &Path) -> u64 {
    std::fs::metadata(p).map_or(0, |m| m.len())
}

/// Whether a run was cut off with the halves joined and the name not given yet.
fn joined(dir: &Path) -> bool {
    held(&dir.join(HALVES[0].name)) == WEIGHTS_BYTES
}

/// Bytes of disk still needed to make the weight file in `dir`. The second
/// half is there twice for a moment, while it is put behind the first.
fn room(dir: &Path) -> u64 {
    if joined(dir) {
        return 0;
    }
    let left = |i: &Item| i.bytes.saturating_sub(held(&dir.join(i.name)).max(held(&dir.join(format!("{}.part", i.name)))));
    HALVES.iter().map(left).sum::<u64>() + HALVES[1].bytes
}

/// What a plan says of weights that are not here yet.
pub fn weights_would() -> String {
    format!("the LoopMap weights ({:.1} GB; {TERMS})", WEIGHTS_BYTES as f64 / 1e9)
}

/// The weight file: the one named, the one found, or the released one fetched.
pub fn weights(named: Option<&str>, asked_for: bool) -> Result<PathBuf, String> {
    if let Some(p) = args::find_weights(named)? {
        return Ok(p);
    }
    made(asked_for)
}

/// Whether the disk has room to put the weights together, or why not. Returns
/// what they will have taken for good from the disk `out` is on.
pub fn weights_fit(out: &Path) -> Result<u64, String> {
    // Asked of the folder above, which is there already: a plan leaves no new one behind.
    let can = |d: &PathBuf| d.ancestors().find(|a| a.is_dir()).is_some_and(|a| fetch::writable(&[a.to_path_buf()]).is_ok());
    let dir = fetch::model_homes().into_iter().find(can).ok_or("the weights can be kept neither beside vloopmap nor in the user's cache")?;
    let free = plan::disk_free(&dir);
    if let Some(free) = free.filter(|f| *f < room(&dir)) {
        return Err(no_room(&dir, free));
    }
    // Two folders are on one disk when their paths start with the same drive;
    // where paths have no drives that cannot be told, and is not guessed.
    let drive = |p: &Path| p.components().next().filter(|c| matches!(c, std::path::Component::Prefix(_))).map(|c| c.as_os_str().to_ascii_lowercase());
    Ok(if drive(&dir).is_some() && drive(&dir) == drive(out) { room(&dir).saturating_sub(HALVES[1].bytes) } else { 0 })
}

fn no_room(dir: &Path, free: u64) -> String {
    format!(
        "not enough disk for the weights: putting them together takes {:.1} GB, {:.1} GB of which stay, and {:.1} GB are free where {} is. Make room, or copy vloopmap to a disk that has it",
        room(dir) as f64 / 1e9,
        WEIGHTS_BYTES as f64 / 1e9,
        free as f64 / 1e9,
        dir.display()
    )
}

/// The released weight file, downloaded into the first folder that can hold it.
fn made(asked_for: bool) -> Result<PathBuf, String> {
    if !fetch::allowed() {
        return Err(format!(
            "no {WEIGHTS} (looked in {}), and downloading is turned off (--no-fetch or V_NO_FETCH). By hand: get {} and its .part2, join the two into {WEIGHTS} and name it with -w or put it in one of those folders; or get model.safetensors from https://huggingface.co/facebook/loopmap and run vloopmap --convert model.safetensors. {TERMS}",
            fetch::list(&args::weight_places()),
            HALVES[0].url
        ));
    }
    let dir = fetch::writable(&fetch::model_homes())?;
    if let Some(free) = plan::disk_free(&dir).filter(|f| *f < room(&dir)) {
        return Err(no_room(&dir, free));
    }
    let lacking: Vec<Item> = [HALVES[0], HALVES[1], LICENCE].into_iter().filter(|i| !joined(&dir) && held(&dir.join(i.name)) < i.bytes).collect();
    if !lacking.is_empty() {
        fetch::consent(&lacking, &dir, asked_for)?;
    }
    // Two runs at once: one makes the file, the other waits and finds it.
    // The system lets go of the lock however a run ends.
    let path = dir.join(format!(".{WEIGHTS}.lock"));
    let lock = File::options().create(true).truncate(false).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if lock.try_lock().is_err() {
        say("another run is fetching the weights: waiting for it");
        lock.lock().map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let made = if held(&dir.join(WEIGHTS)) == WEIGHTS_BYTES { Ok(dir.join(WEIGHTS)) } else { fetch::get(&LICENCE, &dir).and_then(|_| join(&dir, &HALVES, WEIGHTS, (WEIGHTS_BYTES, WEIGHTS_SHA256))) };
    drop(lock);
    let _ = std::fs::remove_file(&path);
    made
}

/// What --fetch does with the weights: they end up beside the executable when
/// that folder can be written to, copied from where this machine has them.
fn gathered(named: Option<&str>) -> Result<PathBuf, String> {
    let found = args::find_weights(named)?;
    let homes = fetch::model_homes();
    let to = fetch::writable(&homes)?;
    if held(&to.join(WEIGHTS)) == WEIGHTS_BYTES {
        return Ok(to.join(WEIGHTS));
    }
    for from in found.iter().filter_map(|p| p.parent()).map(Path::to_path_buf).chain(homes).filter(|d| *d != to) {
        if held(&from.join(WEIGHTS)) != WEIGHTS_BYTES {
            continue;
        }
        if let Some(free) = plan::disk_free(&to).filter(|f| *f < WEIGHTS_BYTES) {
            return Err(format!("not enough disk to copy the weights from {}: they are {:.1} GB, and {:.1} GB are free where {} is", from.display(), WEIGHTS_BYTES as f64 / 1e9, free as f64 / 1e9, to.display()));
        }
        if fetch::good(&WHOLE, &from.join(WEIGHTS)) {
            let homes = [to, from];
            // The licence goes wherever they go; without it they still work.
            if let Err(e) = fetch::gather(&LICENCE, &homes) {
                say(&format!("{} is not beside the weights: {}", LICENCE.name, e.lines().next().unwrap_or_default()));
            }
            return fetch::gather(&WHOLE, &homes);
        }
    }
    made(true)
}

/// `<dir>/<name>` from its two halves, the second put behind the first and the
/// name given last, to a file whose size and SHA-256 are `whole`'s. Cut off
/// anywhere, the next call goes on from what is there.
fn join(dir: &Path, halves: &[Item; 2], name: &str, whole: (u64, &str)) -> Result<PathBuf, String> {
    let (a, b, dst) = (dir.join(halves[0].name), dir.join(halves[1].name), dir.join(name));
    let good = || -> Result<bool, String> { Ok(held(&a) == whole.0 && sha256::of_file(&a)? == whole.1) };
    // Cut off between the joining and the naming: nothing is left to fetch.
    if !good()? {
        fetch::get(&halves[0], dir)?;
        fetch::get(&halves[1], dir)?;
        say("joining the two halves and checking the whole");
        // A first half that is longer has a piece of the second behind it, from a run cut off here.
        let append = || -> std::io::Result<()> {
            let mut to = File::options().write(true).open(&a)?;
            to.set_len(halves[0].bytes)?;
            std::io::Seek::seek(&mut to, std::io::SeekFrom::End(0))?;
            std::io::copy(&mut File::open(&b)?, &mut to)?;
            to.sync_all()
        };
        append().map_err(|e| format!("cannot join the halves of {name} in {}: {}; run again to go on from there", dir.display(), crate::fsx::explain(&e)))?;
        if !good()? {
            let _ = (std::fs::remove_file(&a), std::fs::remove_file(&b));
            return Err(format!("the halves of {name} in {} did not make the file this version reads, so they were removed: run again to fetch them anew", dir.display()));
        }
    }
    let _ = std::fs::remove_file(&b);
    crate::fsx::replace(&a, &dst).map_err(|e| format!("cannot rename {} to {}: {}", a.display(), dst.display(), crate::fsx::explain(&e)))?;
    Ok(dst)
}

/// ffmpeg.exe and ffprobe.exe as an earlier run fetched them.
pub fn ffmpeg_kept() -> Option<[PathBuf; 2]> {
    fetch::runtime_homes().iter().map(|h| ["ffmpeg.exe", "ffprobe.exe"].map(|f| h.join(FFMPEG_DIR).join("bin").join(f))).find(|two| two.iter().all(|p| p.is_file()))
}

/// Whether ffmpeg can be fetched here; an error says why not.
fn ffmpeg_published() -> Result<(), String> {
    if !cfg!(windows) {
        return Err("install ffmpeg with the system's package manager".into());
    }
    if !fetch::allowed() {
        return Err(format!("downloading is turned off (--no-fetch or V_NO_FETCH). By hand: {}, ffmpeg.exe and ffprobe.exe of which go beside vloopmap", FFMPEG.url));
    }
    Ok(())
}

/// What a plan says of an ffmpeg that is not here yet.
pub fn ffmpeg_would() -> Result<String, String> {
    ffmpeg_published().map(|_| format!("{} ({:.0} MB; {})", FFMPEG.what, FFMPEG.bytes as f64 / 1e6, FFMPEG.licence))
}

/// Fetch ffmpeg and ffprobe, unless they are where they would be put.
pub fn ffmpeg(asked_for: bool) -> Result<[PathBuf; 2], String> {
    let home = fetch::runtime_homes().into_iter().next().unwrap_or_default();
    if let Some(two) = ffmpeg_kept().filter(|two| two[0].starts_with(home)) {
        return Ok(two);
    }
    ffmpeg_published()?;
    let home = fetch::writable(&fetch::runtime_homes())?;
    if home.join(FFMPEG_DIR).join("bin").join("ffprobe.exe").is_file() {
        return ffmpeg_kept().ok_or_else(|| format!("{} is there without its ffmpeg.exe: remove it and run again", home.join(FFMPEG_DIR).display()));
    }
    fetch::consent(&[FFMPEG], &home, asked_for)?;
    let top = "ffmpeg-8.1-essentials_build";
    let members = ["bin/ffmpeg.exe", "bin/ffprobe.exe", "LICENSE"].map(|m| format!("{top}/{m}"));
    fetch::unpack(&FFMPEG, &home, FFMPEG_DIR, &members.each_ref().map(String::as_str), 1, "bin/ffprobe.exe")?;
    ffmpeg_kept().ok_or_else(|| format!("{} did not hold ffmpeg.exe and ffprobe.exe", FFMPEG.name))
}

/// `vloopmap --fetch`: everything a run can come to need, unless an option or
/// the settings file leaves it out, in the folder of the executable when that
/// can be written to: also what this machine has elsewhere, so that the folder
/// can be copied to one with no network. Returns the weights.
pub fn all(o: &Opts) -> Result<PathBuf, String> {
    let w = gathered(o.weights.as_deref())?;
    say(&format!("weights: {}", w.display()));
    if !cfg!(windows) {
        say("the sibling tools and ffmpeg are fetched on Windows only");
        return Ok(w);
    }
    for (name, off) in [("vsky", o.sky == Some(false)), ("vppisp", o.ppisp == Some(false)), ("vfold", o.fold == Some(0))] {
        if !off {
            say(&format!("{name}: {}", siblings::gather(name, near::find(name)?)?.display()));
        }
    }
    let inside = |p: &Path| fetch::exe_dir().is_some_and(|d| p.starts_with(d));
    let ffmpeg = match crate::video::found()?.filter(|t| inside(&t.ffmpeg) && inside(&t.ffprobe)) {
        Some(t) => t.ffmpeg,
        None => ffmpeg(true)?[0].clone(),
    };
    say(&format!("ffmpeg: {}", ffmpeg.display()));
    if let Some(v) = near::want("vmask", Some(o.people == Some(true)), false)? {
        // One that knows no --fetch is asked whether it has its network.
        if let Err(e) = near::bring_network(&v) {
            if !near::can_mask(&v)? {
                return Err(e);
            }
        }
        say(&format!("vmask: {}{}", v.display(), if inside(&v) { "" } else { " (not in this folder, and it has no public release: copy it there for a machine without it)" }));
    }
    if inside(&w) {
        say("this folder can be copied as it is to a machine with no network");
    } else {
        say("this folder cannot be written to, so all of it is in the user's cache and not in the folder");
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small halves that are there already, so that nothing is transferred:
    /// "abc" and "def".
    const SMALL: [Item; 2] = [
        Item { name: "w.part1", bytes: 3, sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", ..HALVES[0] },
        Item { name: "w.part2", bytes: 3, sha256: "cb8379ac2098aa165029e3938a51da0bcecfc008fd6795f401178647f96c5b34", ..HALVES[1] },
    ];
    const ABCDEF: (u64, &str) = (6, "bef57ec7f53a6d40beb640a780a639c83bc29ac8a9816f1fc6c5c6dcd93c4721");

    #[test]
    fn halves_are_joined_from_wherever_a_run_was_cut_off() {
        let d = crate::fsx::test_dir("halves");
        // As fetched; cut off inside the joining; before the second half was
        // removed; before the whole was named.
        for (first, second) in [("abc", Some("def")), ("abcd", Some("def")), ("abcdef", Some("def")), ("abcdef", None)] {
            std::fs::write(d.join("w.part1"), first).unwrap();
            if let Some(s) = second {
                std::fs::write(d.join("w.part2"), s).unwrap();
            }
            let w = join(&d, &SMALL, "w", ABCDEF).unwrap();
            assert_eq!(std::fs::read(&w).unwrap(), b"abcdef", "{first} {second:?}");
            assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1, "nothing is left beside it");
            std::fs::remove_file(w).unwrap();
        }
        // Halves of something else never get the name.
        std::fs::write(d.join("w.part1"), "abc").unwrap();
        std::fs::write(d.join("w.part2"), "deX").unwrap();
        assert!(join(&d, &SMALL, "w", ABCDEF).unwrap_err().contains("removed"));
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn the_disk_asked_for_shrinks_as_the_halves_arrive() {
        let d = crate::fsx::test_dir("room");
        assert_eq!(HALVES[0].bytes + HALVES[1].bytes, WEIGHTS_BYTES);
        assert_eq!(room(&d), WEIGHTS_BYTES + HALVES[1].bytes);
        std::fs::write(d.join("weights.loopmap.part1.part"), [0; 1000]).unwrap();
        assert_eq!(room(&d), WEIGHTS_BYTES + HALVES[1].bytes - 1000);
        let _ = std::fs::remove_dir_all(d);
    }
}
