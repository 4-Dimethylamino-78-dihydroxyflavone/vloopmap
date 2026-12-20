//! What the input is: a folder, a list, photos and videos named one by one,
//! or several of those together.

use crate::frames::is_image_name;
use crate::video::is_video_name;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub enum Input {
    Dir(PathBuf),
    List(PathBuf),
    /// Photos and videos named one by one.
    Files(Vec<PathBuf>),
    /// Folders, lists, photos and videos together, in the order given: one set.
    Many(Vec<PathBuf>),
}

/// What one path of an input names.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Dir,
    List,
    Photo,
    Clip,
}

pub fn absolute(p: &str) -> Result<PathBuf, String> {
    // cmd.exe reads the last backslash of "C:\dir\" as escaping the quote:
    // the path then arrives with a stray quote at its end.
    let p = p.strip_suffix('"').unwrap_or(p);
    if p.contains('"') {
        return Err(format!(
            "the path {p:?} has a quote inside it: a quoted folder typed with a backslash at its end swallows what follows; drop that last backslash"
        ));
    }
    if p.is_empty() {
        return Err("an empty path was given".into());
    }
    let abs = std::path::absolute(p).map_err(|e| format!("bad path {p}: {e}"))?;
    // Re-collecting drops a trailing separator: "scene\" must not put the
    // default output inside the input.
    Ok(abs.components().collect())
}

/// What a path names, or why it cannot be an input.
pub fn kind(p: &Path) -> Result<Kind, String> {
    let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if p.is_dir() {
        Ok(Kind::Dir)
    } else if p.is_file() && has_ext(p, "txt") {
        Ok(Kind::List)
    } else if p.is_file() && is_image_name(&name) {
        Ok(Kind::Photo)
    } else if p.is_file() && is_video_name(&name) {
        Ok(Kind::Clip)
    } else if p.is_file() && has_ext(p, "insv") {
        Err(format!(
            "{} is a 360 camera's own file, two fisheye views side by side or one after the other: export it as an ordinary (equirectangular) mp4 with the camera's program and give vloopmap that",
            p.display()
        ))
    } else if is_one_of(p, &OTHER_PHOTOS) {
        Err(format!("{} is not a jpg or png, the two kinds vloopmap reads: convert the photos first", p.display()))
    } else if p.exists() {
        Err(format!("not a folder, a .txt list, a photo or a video: {}", p.display()))
    } else if is_image_name(&name) {
        Err(format!("image not found: {}", p.display()))
    } else {
        Err(format!("input not found: {}", p.display()))
    }
}

pub fn classify(inputs: &[String]) -> Result<Input, String> {
    let mut paths = Vec::new();
    let mut kinds = Vec::new();
    for i in inputs {
        let p = absolute(i)?;
        kinds.push(kind(&p)?);
        paths.push(p);
    }
    match kinds.as_slice() {
        [] => Err("no input given (run vloopmap --help)".into()),
        [Kind::Dir] => Ok(Input::Dir(paths.remove(0))),
        [Kind::List] => Ok(Input::List(paths.remove(0))),
        [Kind::Photo] => Err("one image is not enough: give a folder, a list, a video, or at least two images".into()),
        k if k.iter().all(|k| matches!(k, Kind::Photo | Kind::Clip)) => Ok(Input::Files(paths)),
        _ => Ok(Input::Many(paths)),
    }
}

/// Photo formats people have and the engine does not read.
const OTHER_PHOTOS: [&str; 17] =
    ["heic", "heif", "tif", "tiff", "webp", "bmp", "gif", "avif", "jxl", "dng", "cr2", "cr3", "nef", "arw", "raf", "orf", "rw2"];

fn has_ext(p: &Path, ext: &str) -> bool {
    p.extension().map(|e| e.eq_ignore_ascii_case(ext)).unwrap_or(false)
}

fn is_one_of(p: &Path, exts: &[&str]) -> bool {
    p.is_file() && exts.iter().any(|e| has_ext(p, e))
}

/// The videos directly inside a folder, sorted by name bytes as its photos are.
pub fn clips_in(dir: &Path) -> Vec<PathBuf> {
    let mut names: Vec<_> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| std::fs::metadata(e.path()).map(|m| m.is_file()).unwrap_or(false) && is_video_name(&e.file_name().to_string_lossy()))
        .map(|e| e.file_name())
        .collect();
    names.sort_by(|a, b| a.as_encoded_bytes().cmp(b.as_encoded_bytes()));
    names.into_iter().map(|n| dir.join(n)).collect()
}

/// Why a folder that holds neither photos nor videos might have been given:
/// what is in it instead. Empty when nothing in it explains the mistake.
pub fn empty_dir_hint(dir: &Path) -> String {
    let (mut other, mut sub) = (0, None);
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if is_one_of(&p, &OTHER_PHOTOS) {
            other += 1;
        } else if sub.is_none() && p.is_dir() && dir_has_images(&p) {
            sub = Some(p);
        }
    }
    if let Some(s) = sub {
        format!("; its sub-folder {} holds photos: give that one", s.display())
    } else if other > 0 {
        format!("; it holds {other} photos of other kinds (heic, tif, raw...): convert them to jpg or png first")
    } else {
        String::new()
    }
}

pub fn dir_has_images(dir: &Path) -> bool {
    crate::frames::from_dir(dir).map(|v| !v.is_empty()).unwrap_or(false)
}

/// A folder typed second, where the output goes, that was more likely meant
/// as input: it holds photos or videos, and no run has been written there.
pub fn looks_like_input(dir: &Path) -> bool {
    !dir.join("run.txt").exists() && (dir_has_images(dir) || !clips_in(dir).is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_survive_the_shell() {
        let a = absolute("some dir/scene/").unwrap();
        assert!(a.is_absolute() && a.ends_with("some dir/scene"));
        // The stray quote cmd.exe leaves behind is dropped; one in the middle is refused.
        assert_eq!(absolute("some dir\"").unwrap(), absolute("some dir").unwrap());
        assert!(absolute("some dir\" -y").unwrap_err().contains("quote"));
        assert!(absolute("").is_err());
    }

    #[test]
    fn wrong_inputs_are_named_for_what_they_are() {
        let d = crate::fsx::test_dir("scan");
        let sub = d.join("day 1");
        std::fs::create_dir_all(&sub).unwrap();
        for n in ["a.heic", "b.HEIC", "notes.docx", "walk.insv"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let at = |n: &str| d.join(n).to_str().unwrap().to_string();
        let input = |n: &str| classify(&[at(n)]).unwrap_err();
        assert!(input("a.heic").contains("not a jpg or png"));
        assert!(input("notes.docx").starts_with("not a folder"));
        assert!(input("walk.insv").contains("360 camera"));
        assert!(input("gone").starts_with("input not found"));
        assert!(input("gone.jpg").starts_with("image not found"));
        assert!(empty_dir_hint(&d).contains("2 photos of other kinds"));
        // Photos one level down are the likeliest mistake, so they are named first.
        std::fs::write(sub.join("a.jpg"), b"x").unwrap();
        assert!(empty_dir_hint(&d).contains("day 1"));
        assert_eq!(empty_dir_hint(&sub), "");
        // One photo is not a reconstruction.
        assert!(classify(&[sub.join("a.jpg").to_str().unwrap().to_string()]).unwrap_err().contains("not enough"));
        assert!(classify(&[]).unwrap_err().contains("no input"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_video_is_an_input_and_several_inputs_are_one_set() {
        let d = crate::fsx::test_dir("scan-many");
        let sub = d.join("stills");
        std::fs::create_dir_all(&sub).unwrap();
        for n in ["b.MP4", "a.mov", "x.jpg", "y.jpg", "list.txt"] {
            std::fs::write(d.join(n), b"x").unwrap();
        }
        let at = |n: &str| d.join(n).to_str().unwrap().to_string();
        // One video is enough, where one photo is not.
        assert_eq!(classify(&[at("b.MP4")]).unwrap(), Input::Files(vec![d.join("b.MP4")]));
        assert_eq!(classify(&[at("x.jpg"), at("a.mov")]).unwrap(), Input::Files(vec![d.join("x.jpg"), d.join("a.mov")]));
        assert_eq!(classify(&[at("stills"), at("a.mov"), at("list.txt")]).unwrap(), Input::Many(vec![sub.clone(), d.join("a.mov"), d.join("list.txt")]));
        // One that is wrong is named, wherever it stands.
        assert!(classify(&[at("stills"), at("gone.mp4")]).unwrap_err().starts_with("input not found"));
        assert_eq!(clips_in(&d), vec![d.join("a.mov"), d.join("b.MP4")]);
        // A folder of photos or of videos is not where output was meant to go; an empty one, or one a run wrote, is.
        assert!(looks_like_input(&d) && !looks_like_input(&sub) && !looks_like_input(&d.join("new")));
        std::fs::write(sub.join("clip.mkv"), b"x").unwrap();
        assert!(looks_like_input(&sub));
        std::fs::write(sub.join("run.txt"), b"x").unwrap();
        assert!(!looks_like_input(&sub));
        let _ = std::fs::remove_dir_all(d);
    }
}
