//! vloopmap: photos in, point cloud and camera poses out.
//!
//! Meta's LoopMap, run natively: the host is this Rust program, the model is
//! the CUDA kernels of kernels/loopmap.cu carried inside it (or, in a build
//! with the Vulkan backend, the same kernels as shaders). See README.md.

mod args;
mod check;
mod cuda;
mod exif;
mod export;
mod fetch;
mod fisheye;
mod frames;
mod fsx;
mod gpu;
mod heads;
mod img;
mod keep;
mod level;
mod m3;
mod model;
mod near;
mod needs;
mod ops;
mod out;
mod pano;
mod parity;
mod plan;
mod post;
mod refine;
mod run;
mod scan;
mod sha256;
mod siblings;
mod trial;
mod util;
mod video;
#[cfg(feature = "vulkan")]
mod vk;
mod weights;
#[cfg(feature = "vulkan")]
mod wgsl;

use args::Cmd;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

fn go(argv: &[String]) -> Result<Option<String>, String> {
    let (argv, backend) = args::backend(argv)?;
    let (argv, no_fetch) = args::no_fetch(&argv);
    if no_fetch {
        fetch::turn_off();
        // The siblings a run starts may download too.
        std::env::set_var("V_NO_FETCH", "1");
    }
    match args::parse(&argv)? {
        Cmd::Help => {
            print!("{}", args::HELP);
            Ok(None)
        }
        Cmd::Version => Ok(Some(format!("vloopmap {}", env!("CARGO_PKG_VERSION")))),
        Cmd::Check(secs) => check::run(backend, secs).map(|_| None),
        Cmd::Bench => check::bench(backend).map(|_| None),
        Cmd::Parity(dir, weights) => {
            let w = needs::weights(weights.as_deref(), false)?;
            parity::run(Path::new(&dir), &w, 8192, backend).map(|_| None)
        }
        Cmd::Up(dir, to) => level::again(Path::new(&dir), to.as_deref().map(Path::new)).map(|_| None),
        Cmd::Frames(clip, table) => video::look(&clip, table.as_deref(), video::SHARP).map(|_| None),
        Cmd::Trial(args) => trial::run(&args).map(|_| None),
        Cmd::Init(path) => {
            let p = args::cfg_path(path.as_deref()).ok_or("cannot tell where the executable is")?;
            if p.exists() {
                return Err(format!("{} is already there; it was left alone", p.display()));
            }
            fsx::write_text(&p, args::CFG_TEMPLATE)?;
            Ok(Some(p.display().to_string()))
        }
        Cmd::Convert(src, dst) => {
            let dst = dst.map(PathBuf::from).unwrap_or_else(args::default_weights_out);
            if let Some(d) = dst.parent() {
                std::fs::create_dir_all(d).map_err(|e| format!("cannot make {}: {e}", d.display()))?;
            }
            eprintln!("[vloopmap] converting {src} (4.6 GB in, 2.8 GB out)");
            weights::convert(Path::new(&src), &dst)?;
            Ok(Some(dst.display().to_string()))
        }
        Cmd::VramQuery => {
            let g = gpu::Gpu::open(backend)?;
            let (total, free) = plan::card(&g);
            Ok(Some(format!("{},{}", total >> 20, free >> 20)))
        }
        Cmd::Run(mut o) => {
            o.backend = backend;
            // A settings file that was named must exist; the default one may not.
            if let Some(p) = args::cfg_path(o.config.as_deref()) {
                match std::fs::read_to_string(&p) {
                    Ok(text) => args::apply_cfg(&mut o, &text, &p)?,
                    Err(e) if o.config.is_some() => return Err(format!("cannot read {}: {e}", p.display())),
                    // The default one is put there, every line a comment, to be
                    // edited rather than retyped. A folder that cannot be written is no error.
                    Err(_) => {
                        if !p.exists() && fsx::write_text(&p, args::CFG_TEMPLATE).is_ok() {
                            eprintln!("[vloopmap] wrote {} (every setting commented out: edit it to change the defaults)", p.display());
                        }
                    }
                }
            }
            if o.fetch { needs::all(&o) } else { run::run(&o) }.map(|d| Some(d.display().to_string()))
        }
    }
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match go(&argv) {
        Ok(answer) => {
            if let Some(a) = answer {
                println!("{a}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("[vloopmap] error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    /// Paths, logs and other tools' parsers are simpler when nothing here
    /// can be mis-encoded.
    #[test]
    fn every_source_file_is_ascii() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files: Vec<std::path::PathBuf> = ["src", "kernels", "tools"]
            .iter()
            .flat_map(|d| std::fs::read_dir(root.join(d)).into_iter().flatten().flatten().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| ["rs", "cu", "py"].iter().any(|x| e == *x)))
            .collect();
        files.extend(["build.bat", "vloopmap-menu.bat", "Cargo.toml", "README.md", "NOTICE"].iter().map(|f| root.join(f)).filter(|p| p.exists()));
        assert!(files.len() > 15);
        for f in files {
            let bytes = std::fs::read(&f).unwrap();
            let at = bytes.iter().position(|b| !b.is_ascii());
            assert!(at.is_none(), "{} has a non-ASCII byte at offset {}", f.display(), at.unwrap());
        }
    }
}
