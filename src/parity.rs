//! `vloopmap parity <dir>`: run the model on the images of a reference dump
//! (tools/ref_dump.py, made with Meta's code) and say how far each stage is
//! from it. bf16 arithmetic in a different order of addition lands within a
//! few parts in a thousand; anything more is a bug.

use crate::gpu::{Backend, Gpu};
use crate::heads;
use crate::model::{self, Geom, Loop, D, TAPS};
use crate::util;
use crate::weights::Weights;
use std::path::Path;
use std::time::Instant;

type R<T = ()> = Result<T, String>;

/// (difference / reference) in root-mean-square, and the largest difference.
fn diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64 - *y as f64).abs();
        num += d * d;
        den += (*y as f64) * (*y as f64);
        mx = mx.max(d);
    }
    ((num / den.max(1e-30)).sqrt(), mx)
}

fn report(what: &str, a: &[f32], b: &[f32], tol: f64) -> bool {
    let (rel, mx) = diff(a, b);
    let ok = rel <= tol;
    eprintln!("[vloopmap] {:<22} off by {:.2e} of its size, at most {:.3e}  {}", what, rel, mx, if ok { "ok" } else { "FAILED" });
    ok
}

pub fn run(dir: &Path, weights: &Path, cap: usize, backend: Backend) -> R {
    let (shape, images) = util::npy(&dir.join("images.npy"))?;
    if shape.len() != 4 || shape[1] != 3 {
        return Err(format!("{}: expected [frames][3][h][w]", dir.join("images.npy").display()));
    }
    let geom = Geom { f: shape[0], h: shape[2], w: shape[3] };
    let mut ok = true;
    // The photo loader against Pillow's, when the dump says where the photos are.
    let list = dir.join("frames.txt");
    if list.exists() {
        let paths = crate::frames::from_list(&list)?;
        let (h, w, rgb) = crate::img::load_all(&paths, &crate::img::survey(&paths, false)?, geom.w.max(geom.h))?;
        if (h, w, rgb.len()) != (geom.h, geom.w, geom.f) {
            return Err(format!("the loader made {} frames of {w}x{h}", rgb.len()));
        }
        let mine = crate::img::planar(&rgb, &(0..geom.f).collect::<Vec<_>>(), h, w);
        // Two JPEG decoders differ by a level or two here and there; a wrong resize would not hide in that.
        ok &= report("photos as loaded", &mine, &images, 0.01);
    }
    ok &= stages(dir, weights, cap, geom, &images, false, backend)?;
    // Once more with the grid declared to lie the other way and every frame
    // turned on it: the same frames on the same grids, by the path a photo
    // held the other way takes. The reference has no such path to compare
    // with, so it is held to the same numbers.
    if geom.h != geom.w {
        eprintln!("[vloopmap] again, every frame as one held the other way");
        ok &= stages(dir, weights, cap, Geom { f: geom.f, h: geom.w, w: geom.h }, &images, true, backend)?;
    }
    if ok {
        Ok(())
    } else {
        Err("parity: a stage is further from the reference than rounding explains".into())
    }
}

/// Every stage against the dump. `images` are [f][3][h][w] of the frames'
/// own grid, which is `geom`'s turned when `turn` says so.
fn stages(dir: &Path, weights: &Path, cap: usize, geom: Geom, images: &[f32], turn: bool, backend: Backend) -> R<bool> {
    let mut ok = true;
    let mut g = Gpu::open(backend)?;
    let mut w = Weights::open(weights)?;
    eprintln!("[vloopmap] {}: {} frames of {}x{}, {} tokens", g.name, geom.f, geom.hw(turn).1, geom.hw(turn).0, geom.n());

    let t0 = Instant::now();
    let x0 = g.alloc(geom.n() * D * 4)?;
    let per = 3 * geom.h * geom.w;
    let turned = vec![turn; geom.f];
    model::encode(&mut g, &mut w, geom, &turned, x0.ptr, 8, cap, &mut |which| Ok(which.iter().flat_map(|f| &images[f * per..(f + 1) * per]).copied().collect()))?;
    let mut lp = Loop::new(&mut g, &mut w, geom, &turned, x0, cap)?;
    g.sync()?;
    eprintln!("[vloopmap] encoder {:.2} s (with reading its weights)", t0.elapsed().as_secs_f64());
    let mut host = vec![0f32; geom.n() * D];
    g.read(lp.x0(), &mut host)?;
    ok &= report("x0", &host, &util::npy(&dir.join("x0.npy"))?.1, 0.02);

    let mut before: Option<(Vec<f32>, Vec<f32>)> = None;
    for k in 1..=32 {
        let t0 = Instant::now();
        let signal = lp.pass(&mut g)?;
        g.sync()?;
        eprintln!("[vloopmap] pass {k}: {:.3} s, signal {}", t0.elapsed().as_secs_f64(), signal.map_or("-".into(), |s| format!("{s:.4} (camera {:.4} + patch {:.4})", lp.terms.0, lp.terms.1)));
        let name = dir.join(format!("latent_{k}.npy"));
        if name.exists() {
            g.read(lp.latent(), &mut host)?;
            let want = util::npy(&name)?.1;
            ok &= report(&format!("latent after pass {k}"), &host, &want, 0.05);
            // By kind of token: the stopping rule only reads cameras and patches.
            let t = geom.t();
            for (kind, a, b) in [("camera", 0, 1), ("register", 1, 17), ("patch", 17, t)] {
                let (mut e, mut z) = (0f64, 0f64);
                for f in 0..geom.f {
                    for i in (f * t + a) * D..(f * t + b) * D {
                        e += (host[i] as f64 - want[i] as f64).powi(2);
                        z += (want[i] as f64).powi(2);
                    }
                }
                let n = (geom.f * (b - a) * D) as f64;
                eprintln!("[vloopmap]   {kind:<9} tokens: size {:.3}, off by {:.4}", (z / n).sqrt(), (e / n).sqrt());
                // This pass's update against the reference's: how long, and how much of it is the same move.
                if let Some((mine, theirs)) = &before {
                    let (mut mm, mut rr, mut mr) = (0f64, 0f64, 0f64);
                    for f in 0..geom.f {
                        for i in (f * t + a) * D..(f * t + b) * D {
                            let (dm, dr) = ((host[i] - mine[i]) as f64, (want[i] - theirs[i]) as f64);
                            mm += dm * dm;
                            rr += dr * dr;
                            mr += dm * dr;
                        }
                    }
                    eprintln!("[vloopmap]             update: {:.4} here, {:.4} there, gain {:.4}, cosine {:.4}", (mm / n).sqrt(), (rr / n).sqrt(), mr / rr, mr / (mm * rr).sqrt());
                }
            }
            before = Some((host.clone(), want));
        }
        if signal.is_some_and(|s| s < 0.2) {
            break;
        }
    }
    eprintln!("[vloopmap] stopped after {} passes; peak {} MiB on the card", lp.passes, g.peak.get() >> 20);
    let taps = lp.finish(&g);
    for (j, layer) in TAPS.iter().enumerate() {
        let (_, r) = util::npy(&dir.join(format!("tap_{layer}.npy")))?;
        let (mut fr, mut inter) = (Vec::with_capacity(r.len() / 2), Vec::with_capacity(r.len() / 2));
        for row in r.chunks(2 * D) {
            fr.extend_from_slice(&row[..D]);
            inter.extend_from_slice(&row[D..]);
        }
        ok &= report(&format!("layer {layer} frame half"), &taps[2 * j], &fr, 0.08);
        ok &= report(&format!("layer {layer} inter half"), &taps[2 * j + 1], &inter, 0.08);
    }
    let t0 = Instant::now();
    let poses = heads::camera(&mut g, &mut w, geom, &taps)?;
    eprintln!("[vloopmap] camera head {:.2} s", t0.elapsed().as_secs_f64());
    let flat: Vec<f32> = poses.iter().flatten().copied().collect();
    ok &= report("camera encodings", &flat, &util::npy(&dir.join("pose_enc.npy"))?.1, 0.02);
    let t0 = Instant::now();
    let mut depth = Vec::with_capacity(geom.f * geom.h * geom.w);
    heads::depth(&mut g, &mut w, geom, &turned, &taps, &mut |_, d| {
        depth.extend_from_slice(d);
        Ok(())
    })?;
    eprintln!("[vloopmap] depth head {:.2} s; peak {} MiB on the card", t0.elapsed().as_secs_f64(), g.peak.get() >> 20);
    ok &= report("depth", &depth, &util::npy(&dir.join("depth.npy"))?.1, 0.02);
    Ok(ok)
}
