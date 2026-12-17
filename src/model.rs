//! The model up to its latent: the image encoder, the looped aggregator and
//! the rule that says when to stop looping.
//!
//! Every transformer block here is the same routine. What changes from one
//! kind of block to the next is how the rows of the residual stream are
//! grouped into sequences: frames by themselves, all frames as one sequence,
//! or only the camera and register tokens of all frames.
//!
//! Memory: per token the card holds the stream (4 KB), x0 (4 KB), the last
//! latent (4 KB), q k v (6 KB) and the attention output (2 KB). Anything
//! wider (14 KB a row) exists for `cap` rows at a time. The layers the heads
//! read (32 KB a token) go to RAM after every pass, since any pass may be the
//! last. Keeping them on the card instead was tried: 1 percent of a pass.

use crate::gpu::{Buf, Gpu};
use crate::ops::{self, Qkv};
use crate::weights::{self, Stage, Weights};

type R<T = ()> = Result<T, String>;

pub const D: usize = 1024;
const HEADS: usize = 16;
/// Camera token + 16 register tokens lead every frame.
pub const SPECIAL: usize = 17;
/// Class token + 4 storage tokens lead every frame inside the encoder.
const ENC_PREFIX: usize = 5;
const LAYERS: usize = 24;
/// Layers whose inter-frame block only joins the special tokens.
const REGISTER_LAYERS: [usize; 5] = [2, 6, 9, 14, 20];
/// Layers the heads read.
pub const TAPS: [usize; 4] = [4, 11, 17, 23];

/// Frames and their working size in pixels (multiples of 16).
///
/// A photo held the other way than most (upright among wide ones) is worked
/// on the same grid turned a quarter: as many tokens, in other rows. Which
/// frames those are is a `turned: &[bool]` beside the Geom, and `h` and `w`
/// here are the unturned grid's.
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    pub f: usize,
    pub h: usize,
    pub w: usize,
}
impl Geom {
    pub fn ph(&self) -> usize {
        self.h / 16
    }
    pub fn pw(&self) -> usize {
        self.w / 16
    }
    pub fn patches(&self) -> usize {
        self.ph() * self.pw()
    }
    /// Tokens of one frame in the aggregator.
    pub fn t(&self) -> usize {
        SPECIAL + self.patches()
    }
    pub fn n(&self) -> usize {
        self.f * self.t()
    }
    /// Height and width in pixels of a frame, turned or not.
    pub fn hw(&self, turned: bool) -> (usize, usize) {
        if turned {
            (self.w, self.h)
        } else {
            (self.h, self.w)
        }
    }
}

/// Neighbouring frames on the same grid, as (first, count, turned).
pub fn runs(turned: &[bool]) -> Vec<(usize, usize, bool)> {
    let mut v: Vec<(usize, usize, bool)> = Vec::new();
    for (f, t) in turned.iter().enumerate() {
        match v.last_mut() {
            Some(r) if r.2 == *t => r.1 += 1,
            _ => v.push((f, 1, *t)),
        }
    }
    v
}

pub fn free(g: &Gpu, bufs: impl IntoIterator<Item = Buf>) {
    for b in bufs {
        g.free(b);
    }
}

/// sin and cos of the 2-D rotary embedding, [patch][64] each.
pub fn rope(periods: &[f32], ph: usize, pw: usize) -> (Vec<f32>, Vec<f32>) {
    let mx = ph.max(pw) as f32;
    let tau = std::f32::consts::TAU;
    let (mut sin, mut cos) = (vec![0f32; ph * pw * 64], vec![0f32; ph * pw * 64]);
    for y in 0..ph {
        for x in 0..pw {
            let c = [2.0 * ((y as f32 + 0.5) / mx) - 1.0, 2.0 * ((x as f32 + 0.5) / mx) - 1.0];
            let at = (y * pw + x) * 64;
            for (axis, coord) in c.iter().enumerate() {
                for (i, p) in periods.iter().enumerate().take(16) {
                    let a = tau * coord / p;
                    for rep in 0..2 {
                        sin[at + rep * 32 + axis * 16 + i] = a.sin();
                        cos[at + rep * 32 + axis * 16 + i] = a.cos();
                    }
                }
            }
        }
    }
    (sin, cos)
}

/// What a block needs besides the stream.
pub struct Scratch {
    q: Buf,
    k: Buf,
    vt: Buf,
    att: Buf,
    ln: Buf,
    wide: Buf,
    cap: usize,
}
impl Scratch {
    pub fn cap(m: usize, cap: usize) -> usize {
        ops::up(cap.max(64), 64).min(ops::up(m, 64))
    }
    /// Bytes for `nb` sequences of `t` tokens, or any regrouping of them into fewer.
    pub fn bytes(nb: usize, t: usize, cap: usize) -> usize {
        let m = nb * t;
        let (qk, vt) = Qkv::bytes(nb, t, HEADS);
        2 * qk + vt + m * D * 2 + Self::cap(m, cap) * D * 14
    }
    pub fn new(g: &Gpu, nb: usize, t: usize, cap: usize) -> R<Scratch> {
        let m = nb * t;
        let cap = Self::cap(m, cap);
        let (qk, vt) = Qkv::bytes(nb, t, HEADS);
        Ok(Scratch { q: g.alloc(qk)?, k: g.alloc(qk)?, vt: g.alloc(vt)?, att: g.alloc(m * D * 2)?, ln: g.alloc(cap * D * 2)?, wide: g.alloc(cap * D * 12)?, cap })
    }
    pub fn free(self, g: &Gpu) {
        free(g, [self.q, self.k, self.vt, self.att, self.ln, self.wide]);
    }
}

/// One pre-norm transformer block on the fp32 stream `x`, read as `nb`
/// sequences of `t` tokens. `pre` is the block's name in the weight file.
#[allow(clippy::too_many_arguments)]
fn block(g: &mut Gpu, st: &Stage, pre: &str, x: u64, nb: usize, t: usize, s: &Scratch, qk_norm: bool, rope: Option<(u64, u64, usize)>) -> R {
    let p = |n: &str| st.p(&format!("{pre}{n}"));
    let m = nb * t;
    let q = Qkv { q: s.q.ptr, k: s.k.ptr, vt: s.vt.ptr, t, tp: Qkv::tp(t), h: HEADS };
    let norm = qk_norm.then(|| [p("attn.q_norm.weight"), p("attn.q_norm.bias"), p("attn.k_norm.weight"), p("attn.k_norm.bias")]);

    // x += gamma1 * proj(attention(norm1(x)))
    let mut row = 0;
    while row < m {
        let (b0, t0) = (row / t, row % t);
        // Whole sequences when they fit under the cap, else a piece of one.
        let whole = t0 == 0 && s.cap >= t;
        let n = if whole { (s.cap / t).min(nb - b0) * t } else { s.cap.min(t - t0) };
        ops::layernorm(g, x + (row * D * 4) as u64, p("norm1.weight"), p("norm1.bias"), s.ln.ptr, n, D, false)?;
        ops::gemm_bf16(g, s.ln.ptr, p("attn.qkv.weight"), p("attn.qkv.bias"), 0, s.wide.ptr, n, 3 * D, D, 3)?;
        if whole {
            ops::split_qkv(g, s.wide.ptr, &q, norm, rope, b0, n / t, 0, t)?;
        } else {
            ops::split_qkv(g, s.wide.ptr, &q, norm, rope, b0, 1, t0, n)?;
        }
        row += n;
    }
    ops::attn_bf16(g, &q, s.att.ptr, nb)?;
    ops::gemm_bf16(g, s.att.ptr, p("attn.proj.weight"), p("attn.proj.bias"), p("ls1.gamma"), x, m, D, D, 2)?;

    // x += gamma2 * fc2(gelu(fc1(norm2(x))))
    let mut row = 0;
    while row < m {
        let n = s.cap.min(m - row);
        let xr = x + (row * D * 4) as u64;
        ops::layernorm(g, xr, p("norm2.weight"), p("norm2.bias"), s.ln.ptr, n, D, false)?;
        ops::gemm_bf16(g, s.ln.ptr, p("mlp.fc1.weight"), p("mlp.fc1.bias"), 0, s.wide.ptr, n, 4 * D, D, 1)?;
        ops::gemm_bf16(g, s.wide.ptr, p("mlp.fc2.weight"), p("mlp.fc2.bias"), p("ls2.gamma"), xr, n, D, 4 * D, 2)?;
        row += n;
    }
    Ok(())
}

/// Bytes the encoder holds while it works on `chunk` frames, weights aside.
pub fn encoder_bytes(geom: Geom, chunk: usize, cap: usize) -> usize {
    let (p, te) = (geom.patches(), geom.patches() + ENC_PREFIX);
    chunk * (3 * geom.h * geom.w * 4 + p * 768 * 2 + p * D * 2 + te * D * 4) + Scratch::bytes(chunk, te, cap)
}

/// Encode every frame into the patch tokens of `x0` ([frame][token][D] fp32
/// on the card). `frames(which)` hands over those frames, all on one grid,
/// as [count][3][h][w] in 0..1. Frames are taken a grid at a time, so a
/// chunk is always of one shape. The encoder's weights are on the card only
/// while this runs.
#[allow(clippy::too_many_arguments)]
pub fn encode(g: &mut Gpu, w: &mut Weights, geom: Geom, turned: &[bool], x0: u64, chunk: usize, cap: usize, frames: &mut dyn FnMut(&[usize]) -> R<Vec<f32>>) -> R {
    let pre = "image_encoder.patch_embed.";
    let st = w.load(g, weights::ENCODER)?;
    let (p, te, t) = (geom.patches(), geom.patches() + ENC_PREFIX, geom.t());
    let mut lead = w.host(&format!("{pre}cls_token"))?;
    lead.extend(w.host(&format!("{pre}storage_tokens"))?);
    let lead = g.upload(&lead)?;
    let periods = w.host(&format!("{pre}rope_embed.periods"))?;
    let chunk = chunk.clamp(1, geom.f);
    let img = g.alloc(chunk * 3 * geom.h * geom.w * 4)?;
    let cols = g.alloc(chunk * p * 768 * 2)?;
    let emb = g.alloc(chunk * p * D * 2)?;
    let x = g.alloc(chunk * te * D * 4)?;
    let s = Scratch::new(g, chunk, te, cap)?;

    for tn in [false, true] {
        let which: Vec<usize> = (0..geom.f).filter(|f| turned[*f] == tn).collect();
        if which.is_empty() {
            continue;
        }
        let (h, wd) = geom.hw(tn);
        let (sin, cos) = rope(&periods, h / 16, wd / 16);
        let (sin, cos) = (g.upload(&sin)?, g.upload(&cos)?);
        for part in which.chunks(chunk) {
            let n = part.len();
            let data = frames(part)?;
            if data.len() != n * 3 * h * wd {
                return Err(format!("frames {}..={}: {} values, expected {}", part[0], part[n - 1], data.len(), n * 3 * h * wd));
            }
            g.write(img.ptr, &data)?;
            ops::unfold16(g, img.ptr, cols.ptr, n, h, wd)?;
            ops::gemm_bf16(g, cols.ptr, st.p(&format!("{pre}patch_embed.proj.weight")), st.p(&format!("{pre}patch_embed.proj.bias")), 0, emb.ptr, n * p, D, 768, 0)?;
            ops::enc_tokens(g, emb.ptr, lead.ptr, x.ptr, n, p, ENC_PREFIX, D)?;
            for i in 0..LAYERS {
                block(g, &st, &format!("{pre}blocks.{i}."), x.ptr, n, te, &s, false, Some((sin.ptr, cos.ptr, ENC_PREFIX)))?;
            }
            ops::layernorm(g, x.ptr, st.p(&format!("{pre}norm.weight")), st.p(&format!("{pre}norm.bias")), x.ptr, n * te, D, true)?;
            // Each frame to its own place: the frames of a chunk need not be neighbours.
            for (i, f) in part.iter().enumerate() {
                ops::tok_copy(g, x.ptr + (i * te * D * 4) as u64, x0 + (f * t * D * 4) as u64, 1, p, D, te, ENC_PREFIX, t, SPECIAL, D, 0)?;
            }
        }
        g.sync()?;
        free(g, [sin, cos]);
    }
    s.free(g);
    free(g, [img, cols, emb, x, lead, st.buf]);
    Ok(())
}

/// The looped aggregator and its state.
pub struct Loop {
    pub geom: Geom,
    st: Stage,
    s: Scratch,
    /// sin and cos of the frame blocks' positions: the grid as it is, and turned.
    rope: [(Buf, Buf); 2],
    runs: Vec<(usize, usize, bool)>,
    x0: Buf,
    x: Buf,
    prev: Buf,
    small: Buf,
    cat: Buf,
    rm: Buf,
    /// Two per tapped layer, [token][D] each: after the frame block, after
    /// the inter-frame block. Always those of the last pass run.
    pub taps: Vec<Vec<f32>>,
    pub passes: usize,
    /// The two terms of the last stopping signal: camera tokens, patch tokens.
    pub terms: (f32, f32),
}

impl Loop {
    /// Bytes on the card while looping: weights, state and scratch.
    pub fn bytes(w: &Weights, geom: Geom, cap: usize) -> usize {
        let n = geom.n();
        let cap = Scratch::cap(n, cap);
        w.stage_bytes(weights::LOOP) + 3 * n * D * 4 + Scratch::bytes(geom.f, geom.t(), cap) + geom.f * SPECIAL * D * 4 + cap * D * 8 + n * 4 + 4 * geom.patches() * 64 * 4
    }

    /// Takes over `x0`, whose patch tokens the encoder has written, and puts
    /// the camera and register tokens in front of them.
    pub fn new(g: &mut Gpu, w: &mut Weights, geom: Geom, turned: &[bool], x0: Buf, cap: usize) -> R<Loop> {
        let (f, t, n) = (geom.f, geom.t(), geom.n());
        let cam = w.host("camera_token")?;
        let reg = w.host("register_token")?;
        let mut lead = Vec::with_capacity(f * SPECIAL * D);
        for i in 0..f {
            // The first view has its own camera and register tokens.
            let v = (i > 0) as usize;
            lead.extend_from_slice(&cam[v * D..(v + 1) * D]);
            lead.extend_from_slice(&reg[v * 16 * D..(v + 1) * 16 * D]);
        }
        let small = g.upload(&lead)?;
        ops::tok_copy(g, small.ptr, x0.ptr, f, SPECIAL, D, SPECIAL, 0, t, 0, D, 0)?;

        let st = w.load(g, weights::LOOP)?;
        let periods = w.host("aggregator.rope_embed.periods")?;
        let table = |tn: bool| -> R<(Buf, Buf)> {
            let (h, wd) = geom.hw(tn);
            let (sin, cos) = rope(&periods, h / 16, wd / 16);
            Ok((g.upload(&sin)?, g.upload(&cos)?))
        };
        let rope = [table(false)?, table(true)?];
        let s = Scratch::new(g, f, t, cap)?;
        Ok(Loop {
            geom,
            rope,
            runs: runs(turned),
            x: g.alloc(n * D * 4)?,
            prev: g.alloc(n * D * 4)?,
            cat: g.alloc(s.cap * D * 8)?,
            rm: g.alloc(n * 4)?,
            taps: Vec::new(),
            passes: 0,
            terms: (0.0, 0.0),
            st,
            s,
            x0,
            small,
        })
    }

    /// The latent of the last pass, [token][D] fp32 on the card.
    pub fn latent(&self) -> u64 {
        self.prev.ptr
    }
    pub fn x0(&self) -> u64 {
        self.x0.ptr
    }

    /// One pass through the aggregator. Returns the stopping signal: how far
    /// the latent moved since the pass before (none for the first pass).
    pub fn pass(&mut self, g: &mut Gpu) -> R<Option<f32>> {
        let (f, t, n) = (self.geom.f, self.geom.t(), self.geom.n());
        let x = self.x.ptr;
        if self.passes == 0 {
            g.copy(x, self.x0.ptr, n * D * 4)?;
            self.taps = (0..2 * TAPS.len()).map(|_| vec![0f32; n * D]).collect();
        } else {
            // x = fusion([x0 || latent]), fp32, a slice of rows at a time.
            let mut row = 0;
            while row < n {
                let c = self.s.cap.min(n - row);
                let at = (row * D * 4) as u64;
                ops::tok_copy(g, self.x0.ptr + at, self.cat.ptr, 1, c, D, c, 0, c, 0, 2 * D, 0)?;
                ops::tok_copy(g, self.prev.ptr + at, self.cat.ptr, 1, c, D, c, 0, c, 0, 2 * D, D)?;
                ops::gemm_f32(g, self.cat.ptr, self.st.p("token_fusion.weight"), self.st.p("token_fusion.bias"), 0, x + at, c, D, 2 * D, 0)?;
                row += c;
            }
        }
        for i in 0..LAYERS {
            let tap = TAPS.iter().position(|l| *l == i);
            // Frames by themselves, each run of them with the positions of its own grid.
            let pre = format!("aggregator.frame_blocks.{i}.");
            for &(f0, nf, tn) in &self.runs {
                let (sin, cos) = &self.rope[tn as usize];
                block(g, &self.st, &pre, x + (f0 * t * D * 4) as u64, nf, t, &self.s, true, Some((sin.ptr, cos.ptr, SPECIAL)))?;
            }
            if let Some(j) = tap {
                g.read(x, &mut self.taps[2 * j])?;
            }
            let pre = format!("aggregator.inter_frame_blocks.{i}.");
            if REGISTER_LAYERS.contains(&i) {
                ops::tok_copy(g, x, self.small.ptr, f, SPECIAL, D, t, 0, SPECIAL, 0, D, 0)?;
                block(g, &self.st, &pre, self.small.ptr, 1, f * SPECIAL, &self.s, true, None)?;
                ops::tok_copy(g, self.small.ptr, x, f, SPECIAL, D, SPECIAL, 0, t, 0, D, 0)?;
            } else {
                block(g, &self.st, &pre, x, 1, n, &self.s, true, None)?;
            }
            if let Some(j) = tap {
                g.read(x, &mut self.taps[2 * j + 1])?;
            }
        }
        let signal = if self.passes > 0 {
            ops::tok_rmse(g, x, self.prev.ptr, self.rm.ptr, n, D)?;
            let mut r = vec![0f32; n];
            g.read(self.rm.ptr, &mut r)?;
            // Camera tokens' mean change plus patch tokens' mean change; the
            // registers have no say.
            let (mut cam, mut pat) = (0f64, 0f64);
            for fr in r.chunks(t) {
                cam += fr[0] as f64;
                pat += fr[SPECIAL..].iter().map(|v| *v as f64).sum::<f64>();
            }
            self.terms = ((cam / f as f64) as f32, (pat / (f * (t - SPECIAL)) as f64) as f32);
            Some(self.terms.0 + self.terms.1)
        } else {
            g.sync()?;
            None
        };
        std::mem::swap(&mut self.x, &mut self.prev);
        self.passes += 1;
        Ok(signal)
    }

    /// Leave the card. The taps stay.
    pub fn finish(self, g: &Gpu) -> Vec<Vec<f32>> {
        self.s.free(g);
        let [(a, b), (c, d)] = self.rope;
        free(g, [a, b, c, d, self.x0, self.x, self.prev, self.small, self.cat, self.rm, self.st.buf]);
        self.taps
    }
}
