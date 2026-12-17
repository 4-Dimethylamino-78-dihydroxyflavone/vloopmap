//! From the tapped layers to cameras and depth. Both heads are fp32, as in
//! the reference, and neither is on the card while the loop runs.
//!
//! The camera head sees only the 17 special tokens of every frame. The depth
//! head is a DPT decoder and works one frame at a time, so what it needs on
//! the card does not grow with the number of frames.

use crate::gpu::{Buf, Gpu};
use crate::model::{free, Geom, D, SPECIAL};
use crate::ops;
use crate::weights::{self, Stage, Weights};

type R<T = ()> = Result<T, String>;

const C: usize = 2 * D;

/// Rows [token][2D] = [after the frame block || after the inter-frame block]
/// of tokens `t0 .. t0 + nt` of frames `f0 .. f0 + nf`.
fn rows(frame: &[f32], inter: &[f32], geom: Geom, f0: usize, nf: usize, t0: usize, nt: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(nf * nt * C);
    for f in f0..f0 + nf {
        for t in t0..t0 + nt {
            let at = (f * geom.t() + t) * D;
            v.extend_from_slice(&frame[at..at + D]);
            v.extend_from_slice(&inter[at..at + D]);
        }
    }
    v
}

/// Bytes the camera head holds besides its weights.
pub fn camera_bytes(geom: Geom) -> usize {
    geom.f * SPECIAL * C * 4 * 7 + geom.f * (C + D + 9) * 4
}

/// Per frame: translation (3), rotation as a quaternion xyzw (4), vertical
/// and horizontal field of view in radians (2). Camera from world.
pub fn camera(g: &mut Gpu, w: &mut Weights, geom: Geom, taps: &[Vec<f32>]) -> R<Vec<[f32; 9]>> {
    let st = w.load(g, weights::CAMERA)?;
    let p = |n: &str| st.p(&format!("camera_head.{n}"));
    let (f, n) = (geom.f, geom.f * SPECIAL);
    let x = g.upload(&rows(&taps[6], &taps[7], geom, 0, f, 0, SPECIAL))?;
    let ln = g.alloc(n * C * 4)?;
    let wide = g.alloc(n * C * 16)?;
    let att = g.alloc(n * C * 4)?;
    ops::layernorm(g, x.ptr, p("token_norm.weight"), p("token_norm.bias"), x.ptr, n, C, true)?;
    for i in 0..4 {
        let p = |n: &str| st.p(&format!("camera_head.trunk.{i}.{n}"));
        ops::layernorm(g, x.ptr, p("norm1.weight"), p("norm1.bias"), ln.ptr, n, C, true)?;
        ops::gemm_f32(g, ln.ptr, p("attn.qkv.weight"), p("attn.qkv.bias"), 0, wide.ptr, n, 3 * C, C, 0)?;
        ops::attn_f32(g, wide.ptr, att.ptr, n, 16, C / 16)?;
        ops::gemm_f32(g, att.ptr, p("attn.proj.weight"), p("attn.proj.bias"), p("ls1.gamma"), x.ptr, n, C, C, 2)?;
        ops::layernorm(g, x.ptr, p("norm2.weight"), p("norm2.bias"), ln.ptr, n, C, true)?;
        ops::gemm_f32(g, ln.ptr, p("mlp.fc1.weight"), p("mlp.fc1.bias"), 0, wide.ptr, n, 4 * C, C, 1)?;
        ops::gemm_f32(g, wide.ptr, p("mlp.fc2.weight"), p("mlp.fc2.bias"), p("ls2.gamma"), x.ptr, n, C, 4 * C, 2)?;
    }
    ops::layernorm(g, x.ptr, p("trunk_norm.weight"), p("trunk_norm.bias"), ln.ptr, n, C, true)?;
    let cam = g.alloc(f * C * 4)?;
    let hid = g.alloc(f * D * 4)?;
    let out = g.alloc(f * 9 * 4)?;
    ops::tok_copy(g, ln.ptr, cam.ptr, f, 1, C, SPECIAL, 0, 1, 0, C, 0)?;
    ops::gemm_f32(g, cam.ptr, p("camera_branch.0.weight"), p("camera_branch.0.bias"), 0, hid.ptr, f, D, C, 1)?;
    ops::gemm_f32(g, hid.ptr, p("camera_branch.2.weight"), p("camera_branch.2.bias"), 0, out.ptr, f, 9, D, 0)?;
    let mut raw = vec![0f32; f * 9];
    g.read(out.ptr, &mut raw)?;
    free(g, [x, ln, wide, att, cam, hid, out, st.buf]);
    Ok(raw
        .chunks(9)
        .map(|r| {
            let mut e: [f32; 9] = r.try_into().unwrap();
            e[7] = e[7].max(0.0) + 0.01;
            e[8] = e[8].max(0.0) + 0.01;
            e
        })
        .collect())
}

/// The sinusoidal position signal the depth head adds to a [gh][gw][c] map
/// of an image with the given width / height, already times 0.1.
fn pos_embed(c: usize, gh: usize, gw: usize, aspect: f64) -> Vec<f32> {
    let diag = (aspect * aspect + 1.0).sqrt();
    let (sx, sy) = (aspect / diag, 1.0 / diag);
    // linspace(-span * (n - 1) / n, +span * (n - 1) / n, n), as fp32 numbers.
    let line = |span: f64, n: usize| -> Vec<f64> {
        let (a, b) = ((-span * (n as f64 - 1.0) / n as f64) as f32, (span * (n as f64 - 1.0) / n as f64) as f32);
        let step = if n > 1 { (b - a) / (n as f32 - 1.0) } else { 0.0 };
        (0..n).map(|i| (if i < n / 2 { a + step * i as f32 } else { b - step * (n - 1 - i) as f32 }) as f64).collect()
    };
    let (xs, ys) = (line(sx, gw), line(sy, gh));
    let q = c / 4;
    let omega: Vec<f64> = (0..q).map(|i| 1.0 / 100f64.powf(i as f64 / q as f64)).collect();
    let mut e = vec![0f32; gh * gw * c];
    for y in 0..gh {
        for x in 0..gw {
            let at = (y * gw + x) * c;
            for (axis, pos) in [xs[x], ys[y]].iter().enumerate() {
                for (i, o) in omega.iter().enumerate() {
                    let a = pos * o;
                    e[at + axis * 2 * q + i] = (a.sin() as f32) * 0.1;
                    e[at + axis * 2 * q + q + i] = (a.cos() as f32) * 0.1;
                }
            }
        }
    }
    e
}

/// 3x3 convolution, padding 1, of a [h][w][cin] map: dst = (or +=) conv(relu?(src)).
#[allow(clippy::too_many_arguments)]
fn conv3(g: &mut Gpu, src: u64, h: usize, w: usize, cin: usize, stride: usize, relu: bool, wt: u64, bias: u64, dst: u64, cout: usize, add: bool, cols: u64) -> R {
    ops::im2col3(g, src, cols, h, w, cin, stride, relu)?;
    let n = ((h - 1) / stride + 1) * ((w - 1) / stride + 1);
    ops::gemm_f32(g, cols, wt, bias, 0, dst, n, cout, 9 * cin, if add { 2 } else { 0 })
}

/// x += conv2(relu(conv1(relu(x)))), 256 channels.
#[allow(clippy::too_many_arguments)]
fn rcu(g: &mut Gpu, st: &Stage, pre: &str, x: u64, h: usize, w: usize, tmp: u64, cols: u64) -> R {
    let p = |n: &str| st.p(&format!("dense_head.scratch.{pre}.{n}"));
    conv3(g, x, h, w, 256, 1, true, p("conv1.weight"), p("conv1.bias"), tmp, 256, false, cols)?;
    conv3(g, tmp, h, w, 256, 1, true, p("conv2.weight"), p("conv2.bias"), x, 256, true, cols)
}

/// Bytes the depth head holds besides its weights; the frame count plays no part.
pub fn depth_bytes(geom: Geom) -> usize {
    let p = geom.patches();
    // tokens, projections, the four maps, their 256-wide versions, two work
    // maps, the position tables (for the grid as it is and turned), and the
    // 3x3 neighbourhoods of the largest map.
    p * 4 * (2048 + 1024 + 4096 + 4096 + 2048 + 1024 + 1024 + 256 * (16 + 4 + 1 + 1) + 2 * 16 * 256 + 2 * (256 + 512 + 1024 + 16 * 256) + 16 * 16 + 256 + 16 * 2304)
}

/// What the depth head needs to know about one way the grid lies.
struct Grid {
    ph: usize,
    pw: usize,
    /// The four scales, rows then columns: 4x, 2x, 1x and half the patch grid.
    sizes: [(usize, usize); 4],
    pe: Vec<Buf>,
    pe_fused: Buf,
}

impl Grid {
    fn new(g: &mut Gpu, h: usize, w: usize) -> R<Grid> {
        let (ph, pw, aspect) = (h / 16, w / 16, w as f64 / h as f64);
        let pe = [256, 512, 1024].iter().map(|c| g.upload(&pos_embed(*c, ph, pw, aspect))).collect::<R<_>>()?;
        let pe_fused = g.upload(&pos_embed(256, 4 * ph, 4 * pw, aspect))?;
        Ok(Grid { ph, pw, sizes: [(4 * ph, 4 * pw), (2 * ph, 2 * pw), (ph, pw), ((ph - 1) / 2 + 1, (pw - 1) / 2 + 1)], pe, pe_fused })
    }
}

/// Depth of every frame, [h][w] of its own grid, metres-like units along the
/// camera's z, handed to `each(frame, depth)` one frame at a time.
pub fn depth(g: &mut Gpu, w: &mut Weights, geom: Geom, turned: &[bool], taps: &[Vec<f32>], each: &mut dyn FnMut(usize, &[f32]) -> R) -> R {
    let st = w.load(g, weights::DEPTH)?;
    let p = |n: &str| st.p(&format!("dense_head.{n}"));
    let np = geom.patches();
    // One per way the grid lies; a turned grid has the same number of cells at every scale.
    let mut grids: [Option<Grid>; 2] = [None, None];
    for tn in [false, true] {
        if turned.contains(&tn) {
            let (h, wd) = geom.hw(tn);
            grids[tn as usize] = Some(Grid::new(g, h, wd)?);
        }
    }
    let n = grids.iter().flatten().next().ok_or("no frames")?.sizes.map(|(a, b)| a * b);
    let ch = [256usize, 512, 1024, 1024];

    let tok = g.alloc(np * C * 4)?;
    let prj = g.alloc(np * 1024 * 4)?;
    let wide = g.alloc(np * 4096 * 4)?;
    let feat: Vec<Buf> = (0..4).map(|i| g.alloc(n[i] * ch[i] * 4)).collect::<R<_>>()?;
    let l: Vec<Buf> = (0..4).map(|i| g.alloc(n[i] * 256 * 4)).collect::<R<_>>()?;
    let a = g.alloc(n[0] * 256 * 4)?;
    let b = g.alloc(n[0] * 256 * 4)?;
    let cols = g.alloc((0..4).map(|i| n[i] * 9 * ch[i]).max().unwrap().max(n[0] * 9 * 256) * 4)?;
    let logits = g.alloc(n[0] * 16 * 4)?;
    let dep = g.alloc(geom.h * geom.w * 4)?;
    let mut host = vec![0f32; geom.h * geom.w];

    for f in 0..geom.f {
        let Grid { ph, pw, sizes, pe, pe_fused } = grids[turned[f] as usize].as_ref().unwrap();
        let (ph, pw) = (*ph, *pw);
        // Four layers, each to its own scale: 4x and 2x up, as is, 2x down.
        for i in 0..4 {
            g.write(tok.ptr, &rows(&taps[2 * i], &taps[2 * i + 1], geom, f, 1, SPECIAL, np))?;
            ops::layernorm(g, tok.ptr, p("norm.weight"), p("norm.bias"), tok.ptr, np, C, true)?;
            let dst = if i == 2 { feat[2].ptr } else { prj.ptr };
            ops::gemm_f32(g, tok.ptr, p(&format!("projects.{i}.weight")), p(&format!("projects.{i}.bias")), 0, dst, np, ch[i], C, 0)?;
            ops::axpy(g, pe[i.min(2)].ptr, dst, 1.0, np * ch[i], np * ch[i])?;
            let (rw, rb) = (format!("resize_layers.{i}.weight"), format!("resize_layers.{i}.bias"));
            match i {
                0 | 1 => {
                    let s = 4 >> i;
                    ops::gemm_f32(g, prj.ptr, p(&rw), p(&rb), 0, wide.ptr, np, s * s * ch[i], ch[i], 0)?;
                    ops::depth_to_space(g, wide.ptr, feat[i].ptr, ph, pw, s, ch[i])?;
                }
                3 => conv3(g, prj.ptr, ph, pw, 1024, 2, false, p(&rw), p(&rb), feat[3].ptr, 1024, false, cols.ptr)?,
                _ => {}
            }
            conv3(g, feat[i].ptr, sizes[i].0, sizes[i].1, ch[i], 1, false, p(&format!("scratch.layer{}_rn.weight", i + 1)), 0, l[i].ptr, 256, false, cols.ptr)?;
        }
        // Coarse to fine: refine, grow to the next scale, take that scale's map in.
        for i in (0..4).rev() {
            let (h, wd) = sizes[i];
            let rn = format!("refinenet{}", i + 1);
            if i < 3 {
                rcu(g, &st, &format!("{rn}.resConfUnit1"), l[i].ptr, h, wd, b.ptr, cols.ptr)?;
                ops::axpy(g, l[i].ptr, a.ptr, 1.0, n[i] * 256, n[i] * 256)?;
            } else {
                g.copy(a.ptr, l[3].ptr, n[3] * 256 * 4)?;
            }
            rcu(g, &st, &format!("{rn}.resConfUnit2"), a.ptr, h, wd, b.ptr, cols.ptr)?;
            let (oh, ow) = sizes[i.saturating_sub(1)];
            if (oh, ow) == (h, wd) {
                g.copy(b.ptr, a.ptr, n[i] * 256 * 4)?;
            } else {
                ops::bilinear_ac(g, a.ptr, b.ptr, h, wd, oh, ow, 256)?;
            }
            ops::gemm_f32(g, b.ptr, p(&format!("scratch.{rn}.out_conv.weight")), p(&format!("scratch.{rn}.out_conv.bias")), 0, a.ptr, oh * ow, 256, 256, 0)?;
        }
        ops::axpy(g, pe_fused.ptr, a.ptr, 1.0, n[0] * 256, n[0] * 256)?;
        ops::gemm_f32(g, a.ptr, p("proj.weight"), p("proj.bias"), 0, logits.ptr, n[0], 16, 256, 0)?;
        ops::shuffle_exp(g, logits.ptr, dep.ptr, sizes[0].0, sizes[0].1, 4)?;
        g.read(dep.ptr, &mut host)?;
        each(f, &host)?;
    }
    for gr in grids.into_iter().flatten() {
        free(g, gr.pe.into_iter().chain([gr.pe_fused]));
    }
    free(g, feat.into_iter().chain(l).chain([tok, prj, wide, a, b, cols, logits, dep, st.buf]));
    Ok(())
}
