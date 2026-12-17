//! One function per kernel: the shapes, the grid, and how a long job is cut
//! so that no single launch holds the card for more than a fraction of a
//! second (a display card that stops answering for two seconds is reset by
//! Windows). How much one launch may ask for is the card's to say: `Gpu::slice`.

use crate::gpu::{Gpu, A};

type R = Result<(), String>;


pub fn up(a: usize, b: usize) -> usize {
    a.div_ceil(b) * b
}

/// Round to nearest even, as a cast to bfloat16 does.
pub fn f2bf(f: f32) -> u16 {
    let mut u = f.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    u = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (u >> 16) as u16
}
pub fn bf2f(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn elem(g: &mut Gpu, name: &'static str, n: usize, args: &[A]) -> R {
    g.run(name, (n.div_ceil(256), 1), 256, args)
}

/// `n` 16-bit numbers at `at`, uploaded as bf16, into the form this card's
/// kernels read: nothing on CUDA; IEEE halves where the Vulkan backend has
/// tensor cores (every bf16 value of the model's size is one exactly).
pub fn halves(g: &mut Gpu, at: u64, n: usize) -> R {
    if !g.ieee_halves() {
        return Ok(());
    }
    elem(g, "halves", n.div_ceil(2), &[A::P(at), A::I(n as i32)])
}

/// out = x w^T + bias on tensor cores; see the kernel for `mode`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_bf16(g: &mut Gpu, x: u64, w: u64, bias: u64, gamma: u64, out: u64, m: usize, n: usize, k: usize, mode: i32) -> R {
    assert!(n % 128 == 0 && k % 32 == 0, "gemm_bf16: n {n} k {k}");
    let rows = (((g.slice.0 / (n as f64 * k as f64)) as usize) / 64 * 64).max(64);
    let ow = if mode >= 2 { 4 } else { 2 };
    let mut m0 = 0;
    while m0 < m {
        let mm = rows.min(m - m0);
        g.run(
            "gemm_bf16",
            (n / 128, mm.div_ceil(64)),
            128,
            &[A::P(x + (m0 * k * 2) as u64), A::P(w), A::P(bias), A::P(gamma), A::P(out + (m0 * n * ow) as u64), A::I(mm as i32), A::I(n as i32), A::I(k as i32), A::I(mode)],
        )?;
        m0 += mm;
    }
    Ok(())
}

/// out = x w^T + bias in plain fp32; see the kernel for `mode`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(g: &mut Gpu, x: u64, w: u64, bias: u64, gamma: u64, out: u64, m: usize, n: usize, k: usize, mode: i32) -> R {
    let rows = (((g.slice.1 / (n as f64 * k as f64)) as usize) / 64 * 64).max(64);
    let mut m0 = 0;
    while m0 < m {
        let mm = rows.min(m - m0);
        g.run(
            "gemm_f32",
            (n.div_ceil(64), mm.div_ceil(64)),
            256,
            &[A::P(x + (m0 * k * 4) as u64), A::P(w), A::P(bias), A::P(gamma), A::P(out + (m0 * n * 4) as u64), A::I(mm as i32), A::I(n as i32), A::I(k as i32), A::I(mode)],
        )?;
        m0 += mm;
    }
    Ok(())
}

pub fn layernorm(g: &mut Gpu, x: u64, w: u64, b: u64, y: u64, m: usize, d: usize, out_f32: bool) -> R {
    g.run("layernorm", (m.div_ceil(4), 1), 128, &[A::P(x), A::P(w), A::P(b), A::P(y), A::I(m as i32), A::I(d as i32), A::I(out_f32 as i32)])
}

/// Where the split q, k and v of a set of sequences live: `ny` rows of `t`
/// tokens, 64 wide. `vt` is v transposed with its key axis padded to `tp`.
#[derive(Clone, Copy)]
pub struct Qkv {
    pub q: u64,
    pub k: u64,
    pub vt: u64,
    pub t: usize,
    pub tp: usize,
    pub h: usize,
}
impl Qkv {
    pub fn tp(t: usize) -> usize {
        up(t, 64)
    }
    /// Bytes of q (or k), and of vt, for `nb` sequences.
    pub fn bytes(nb: usize, t: usize, h: usize) -> (usize, usize) {
        (nb * h * t * 64 * 2, nb * h * 64 * Self::tp(t) * 2)
    }
}

/// Split the fp32 qkv of `nb` sequences (first one is sequence `b0` of the set),
/// tokens `t0 .. t0 + tl` of each. `norm` = (q weight, q bias, k weight,
/// k bias); `rope` = (sin, cos, prefix tokens left unrotated).
#[allow(clippy::too_many_arguments)]
pub fn split_qkv(g: &mut Gpu, qkv: u64, dst: &Qkv, norm: Option<[u64; 4]>, rope: Option<(u64, u64, usize)>, b0: usize, nb: usize, t0: usize, tl: usize) -> R {
    let n = norm.unwrap_or([0; 4]);
    let (rs, rc, prefix) = rope.unwrap_or((0, 0, 0));
    let y0 = b0 * dst.h;
    elem(
        g,
        "split_qkv",
        nb * tl * dst.h,
        &[
            A::P(qkv),
            A::P(dst.q + (y0 * dst.t * 128) as u64),
            A::P(dst.k + (y0 * dst.t * 128) as u64),
            A::P(dst.vt + (y0 * 64 * dst.tp * 2) as u64),
            A::P(n[0]),
            A::P(n[1]),
            A::P(n[2]),
            A::P(n[3]),
            A::P(rs),
            A::P(rc),
            A::I(nb as i32),
            A::I(tl as i32),
            A::I(dst.t as i32),
            A::I(dst.tp as i32),
            A::I(dst.h as i32),
            A::I(prefix as i32),
            A::I(t0 as i32),
        ],
    )
}

/// Attention of `nb` sequences: out bf16 [nb * t][h * 64].
pub fn attn_bf16(g: &mut Gpu, s: &Qkv, out: u64, nb: usize) -> R {
    let ny = nb * s.h;
    let per_query = ny as f64 * s.t as f64 * 128.0;
    let nq = (((g.slice.0 / per_query) as usize) / 64 * 64).max(64);
    let mut q0 = 0;
    while q0 < s.t {
        let n = nq.min(s.t - q0);
        g.run(
            "attn_bf16",
            (n.div_ceil(64), ny),
            128,
            &[A::P(s.q), A::P(s.k), A::P(s.vt), A::P(out), A::I(s.t as i32), A::I(s.t as i32), A::I(s.tp as i32), A::I(s.h as i32), A::I(q0 as i32), A::I(n as i32)],
        )?;
        q0 += n;
    }
    Ok(())
}

/// Copy `nt` tokens of `nb` frames between two [frame][token][width] layouts.
#[allow(clippy::too_many_arguments)]
pub fn tok_copy(g: &mut Gpu, src: u64, dst: u64, nb: usize, nt: usize, d: usize, ts: usize, os: usize, td: usize, od: usize, dd: usize, d0: usize) -> R {
    let a = |v: usize| A::I(v as i32);
    elem(g, "tok_copy", nb * nt * d, &[A::P(src), A::P(dst), a(nb), a(nt), a(d), a(ts), a(os), a(td), a(od), a(dd), a(d0)])
}

pub fn unfold16(g: &mut Gpu, img: u64, out: u64, f: usize, h: usize, w: usize) -> R {
    elem(g, "unfold16", f * (h / 16) * (w / 16) * 768, &[A::P(img), A::P(out), A::I(f as i32), A::I(h as i32), A::I(w as i32)])
}

pub fn enc_tokens(g: &mut Gpu, patches: u64, prefix: u64, out: u64, f: usize, p: usize, np: usize, d: usize) -> R {
    elem(g, "enc_tokens", f * (np + p) * d, &[A::P(patches), A::P(prefix), A::P(out), A::I(f as i32), A::I(p as i32), A::I(np as i32), A::I(d as i32)])
}

pub fn tok_rmse(g: &mut Gpu, a: u64, b: u64, out: u64, m: usize, d: usize) -> R {
    g.run("tok_rmse", (m.div_ceil(4), 1), 128, &[A::P(a), A::P(b), A::P(out), A::I(m as i32), A::I(d as i32)])
}

/// fp32 attention of one sequence of `n` tokens: qkv [n][3][h][dh] -> out [n][h*dh].
pub fn attn_f32(g: &mut Gpu, qkv: u64, out: u64, n: usize, h: usize, dh: usize) -> R {
    assert!(dh <= 128);
    // One launch per slice of queries: the kernel takes its query from the block index.
    let per_query = h as f64 * n as f64 * dh as f64 * 2.0;
    let nq = ((g.slice.1 / per_query) as usize).max(1);
    let mut q0 = 0;
    while q0 < n {
        let c = nq.min(n - q0);
        g.run("attn_f32", (c, h), 128, &[A::P(qkv), A::P(out), A::I(n as i32), A::I(h as i32), A::I(dh as i32), A::I(q0 as i32)])?;
        q0 += c;
    }
    Ok(())
}

/// y += a * x over `n` floats; `x` of `nx` floats repeats.
pub fn axpy(g: &mut Gpu, x: u64, y: u64, a: f32, n: usize, nx: usize) -> R {
    elem(g, "axpy", n, &[A::P(x), A::P(y), A::F(a), A::I(n as i32), A::I(nx as i32)])
}

pub fn im2col3(g: &mut Gpu, src: u64, dst: u64, h: usize, w: usize, c: usize, stride: usize, relu: bool) -> R {
    let (oh, ow) = ((h - 1) / stride + 1, (w - 1) / stride + 1);
    elem(g, "im2col3", oh * ow * 9 * c, &[A::P(src), A::P(dst), A::I(h as i32), A::I(w as i32), A::I(c as i32), A::I(stride as i32), A::I(relu as i32)])
}

pub fn depth_to_space(g: &mut Gpu, src: u64, dst: u64, h: usize, w: usize, s: usize, c: usize) -> R {
    elem(g, "depth_to_space", h * w * s * s * c, &[A::P(src), A::P(dst), A::I(h as i32), A::I(w as i32), A::I(s as i32), A::I(c as i32)])
}

pub fn bilinear_ac(g: &mut Gpu, src: u64, dst: u64, h: usize, w: usize, oh: usize, ow: usize, c: usize) -> R {
    elem(g, "bilinear_ac", oh * ow * c, &[A::P(src), A::P(dst), A::I(h as i32), A::I(w as i32), A::I(oh as i32), A::I(ow as i32), A::I(c as i32)])
}

pub fn shuffle_exp(g: &mut Gpu, src: u64, dst: u64, h: usize, w: usize, s: usize) -> R {
    elem(g, "shuffle_exp", h * s * w * s, &[A::P(src), A::P(dst), A::I(h as i32), A::I(w as i32), A::I(s as i32)])
}
