//! File writing that cannot leave a half-written result looking finished.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

fn partial(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".partial");
    PathBuf::from(s)
}

/// Write to `<path>.partial`, then rename over `path`. A full disk, a crash
/// or Ctrl+C leaves the old file (or none) and a `.partial`, never a
/// truncated file under the real name.
pub fn write_atomic(path: &Path, body: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>) -> Result<(), String> {
    let tmp = partial(path);
    let run = || -> io::Result<()> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
        body(&mut w)?;
        w.flush()?;
        drop(w);
        replace(&tmp, path)
    };
    run().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot write {}: {}", path.display(), explain(&e))
    })
}

/// Rename, retrying briefly: on Windows a viewer or a virus scanner that has
/// the old file open makes the first attempt fail.
pub fn replace(from: &Path, to: &Path) -> io::Result<()> {
    let mut last = None;
    for attempt in 0..5 {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) => last = Some(e),
        }
        std::thread::sleep(std::time::Duration::from_millis(200 << attempt));
    }
    Err(last.unwrap())
}

/// The two failures people actually meet, in plain words.
pub fn explain(e: &io::Error) -> String {
    match e.kind() {
        io::ErrorKind::StorageFull => "the disk is full".into(),
        io::ErrorKind::PermissionDenied => format!("{e} (open in another program, or read-only?)"),
        _ => e.to_string(),
    }
}

pub fn write_text(path: &Path, text: &str) -> Result<(), String> {
    write_atomic(path, |w| w.write_all(text.as_bytes()))
}

/// A fresh folder for one test.
#[cfg(test)]
pub fn test_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vloopmap-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_write_keeps_the_old_file() {
        let dir = test_dir("fsx");
        let p = dir.join("out.bin");
        write_text(&p, "old").unwrap();
        let r = write_atomic(&p, |w| {
            w.write_all(b"half")?;
            Err(io::Error::new(io::ErrorKind::StorageFull, "x"))
        });
        assert!(r.unwrap_err().contains("disk is full"));
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "old");
        assert!(!partial(&p).exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
