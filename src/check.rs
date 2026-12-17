//! `vloopmap check`: every tensor-core kernel against the same sum done on
//! the CPU in double precision, and with a number of seconds the two heavy
//! ones repeated that long. Nothing here needs the weights.

use crate::gpu::{Backend, Gpu};
use crate::ops::{self, bf2f, f2bf, Qkv};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn bf(&mut self, n: usize, scale: f32) -> Vec<u16> {
        (0..n).map(|_| f2bf(self.f() * scale)).collect()
    }
    fn fl(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
}

/// Relative RMS difference, and the share of values further from the truth
/// than `tol` times the typical size of a value.
fn diff(got: &[f32], want: &[f64], tol: f64) -> (f64, f64) {
    let den: f64 = want.iter().map(|w| w * w).sum::<f64>().max(1e-30);
    let typical = (den / want.len() as f64).sqrt();
    let (mut num, mut bad) = (0.0f64, 0usize);
    for (g, w) in got.iter().zip(want) {
        let d = *g as f64 - w;
        num += d * d;
        if d.abs() > tol * typical {
            bad += 1;
        }
    }
    ((num / den).sqrt(), bad as f64 / got.len() as f64)
}

fn gelu(x: f64) -> f64 {
    // erf by its series is enough here: |x| stays small in this test.
    let z = x / std::f64::consts::SQRT_2;
    let (mut term, mut sum) = (z, z);
    for n in 1..60 {
        term *= -z * z / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    0.5 * x * (1.0 + 2.0 / std::f64::consts::PI.sqrt() * sum)
}

fn gemm(g: &mut Gpu, rng: &mut Rng) -> Result<bool, String> {
    let (m, n, k) = (150usize, 256usize, 96usize);
    let x = rng.bf(m * k, 1.0);
    let w = rng.bf(n * k, 0.2);
    let bias: Vec<f32> = rng.fl(n, 0.5).iter().map(|v| bf2f(f2bf(*v))).collect();
    let gamma = rng.fl(n, 1.0);
    let base = rng.fl(m * n, 1.0);
    let acc: Vec<f64> = (0..m * n)
        .map(|i| {
            let (r, c) = (i / n, i % n);
            (0..k).map(|j| bf2f(x[r * k + j]) as f64 * bf2f(w[c * k + j]) as f64).sum::<f64>() + bias[c] as f64
        })
        .collect();
    let (dx, dw, db, dg) = (g.upload(&x)?, g.upload(&w)?, g.upload(&bias)?, g.upload(&gamma)?);
    ops::halves(g, dx.ptr, m * k)?;
    ops::halves(g, dw.ptr, n * k)?;
    let mut ok = true;
    for mode in 0..4 {
        let want: Vec<f64> = match mode {
            0 => acc.clone(),
            1 => acc.iter().map(|v| gelu(*v)).collect(),
            3 => acc.clone(),
            _ => (0..m * n).map(|i| base[i] as f64 + gamma[i % n] as f64 * acc[i]).collect(),
        };
        let got: Vec<f32> = if mode >= 2 {
            let out = g.upload(&base)?;
            ops::gemm_bf16(g, dx.ptr, dw.ptr, db.ptr, dg.ptr, out.ptr, m, n, k, mode)?;
            let mut v = vec![0f32; m * n];
            g.read(out.ptr, &mut v)?;
            v
        } else {
            let out = g.zeros(m * n * 2)?;
            ops::gemm_bf16(g, dx.ptr, dw.ptr, db.ptr, 0, out.ptr, m, n, k, mode)?;
            let mut v = vec![0u16; m * n];
            g.read(out.ptr, &mut v)?;
            v.iter().map(|h| g.half(*h)).collect()
        };
        // A bf16 result is rounded to 8 bits, so its largest values are off by more than 1% of a typical one.
        let (rms, bad) = diff(&got, &want, if mode == 1 { 0.03 } else { 0.01 });
        let pass = rms < if mode >= 2 { 1e-5 } else { 4e-3 } && bad < 0.01;
        ok &= pass;
        eprintln!("[vloopmap] check gemm_bf16 mode {mode}: rms {:.2e}  far off: {:.2}%  {}", rms, bad * 100.0, if pass { "ok" } else { "FAILED" });
    }
    Ok(ok)
}

fn gemm32(g: &mut Gpu, rng: &mut Rng) -> Result<bool, String> {
    let (m, n, k) = (70usize, 37usize, 53usize);
    let (x, w, bias) = (rng.fl(m * k, 1.0), rng.fl(n * k, 1.0), rng.fl(n, 1.0));
    let want: Vec<f64> = (0..m * n)
        .map(|i| (0..k).map(|j| x[(i / n) * k + j] as f64 * w[(i % n) * k + j] as f64).sum::<f64>() + bias[i % n] as f64)
        .collect();
    let (dx, dw, db) = (g.upload(&x)?, g.upload(&w)?, g.upload(&bias)?);
    let out = g.zeros(m * n * 4)?;
    ops::gemm_f32(g, dx.ptr, dw.ptr, db.ptr, 0, out.ptr, m, n, k, 0)?;
    let mut got = vec![0f32; m * n];
    g.read(out.ptr, &mut got)?;
    let (rms, _) = diff(&got, &want, 1e-3);
    let pass = rms < 1e-5;
    eprintln!("[vloopmap] check gemm_f32: rms {:.2e}  {}", rms, if pass { "ok" } else { "FAILED" });
    Ok(pass)
}

fn attention(g: &mut Gpu, rng: &mut Rng) -> Result<bool, String> {
    let (nb, h, t) = (2usize, 3usize, 150usize);
    let d = h * 64;
    // qkv as a linear layer leaves it: [nb*t][3][h][64]
    let qkv: Vec<f32> = rng.bf(nb * t * 3 * d, 2.0).iter().map(|v| bf2f(*v)).collect();
    let dq = g.upload(&qkv)?;
    let (bq, bv) = Qkv::bytes(nb, t, h);
    let (q, k, vt) = (g.zeros(bq)?, g.zeros(bq)?, g.zeros(bv)?);
    let s = Qkv { q: q.ptr, k: k.ptr, vt: vt.ptr, t, tp: Qkv::tp(t), h };
    // split in two token ranges, to exercise the offsets
    for b in 0..nb {
        let row = |tok: usize| dq.ptr + (((b * t + tok) * 3 * d) * 4) as u64;
        ops::split_qkv(g, row(0), &s, None, None, b, 1, 0, 100)?;
        ops::split_qkv(g, row(100), &s, None, None, b, 1, 100, t - 100)?;
    }
    let out = g.zeros(nb * t * d * 2)?;
    ops::attn_bf16(g, &s, out.ptr, nb)?;
    let mut raw = vec![0u16; nb * t * d];
    g.read(out.ptr, &mut raw)?;
    let got: Vec<f32> = raw.iter().map(|x| g.half(*x)).collect();
    let at = |b: usize, tok: usize, part: usize, hh: usize, e: usize| qkv[((b * t + tok) * 3 + part) * d + hh * 64 + e] as f64;
    let mut want = vec![0f64; nb * t * d];
    for b in 0..nb {
        for hh in 0..h {
            for i in 0..t {
                let sc: Vec<f64> = (0..t).map(|j| (0..64).map(|e| at(b, i, 0, hh, e) * at(b, j, 1, hh, e)).sum::<f64>() * 0.125).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let p: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
                let l: f64 = p.iter().sum();
                for e in 0..64 {
                    want[(b * t + i) * d + hh * 64 + e] = (0..t).map(|j| p[j] * at(b, j, 2, hh, e)).sum::<f64>() / l;
                }
            }
        }
    }
    let (rms, bad) = diff(&got, &want, 0.03);
    let pass = rms < 1e-2 && bad < 0.02;
    eprintln!("[vloopmap] check attn_bf16: rms {:.2e}  beyond 3% of typical: {:.2}%  {}", rms, bad * 100.0, if pass { "ok" } else { "FAILED" });
    Ok(pass)
}

/// How fast this card runs the shaders, measured: what one launch may ask
/// for, and what the plan should expect of a pass. The Vulkan backend runs
/// on anything from a laptop's graphics to a card with tensor cores, so it
/// asks rather than assumes. The first round compiles the shaders.
#[cfg(feature = "vulkan")]
pub fn pace(g: &mut Gpu) -> Result<(), String> {
    use std::time::Instant;
    let (d, h) = (1024usize, 16usize);
    // Each kernel on more and more work until a launch lasts long enough to
    // time: a card with tensor cores needs a hundred times what a laptop's does.
    let long_enough = 0.03;
    let mut rate = [0.0f64; 2];
    let w = g.zeros(d * d * 2)?;
    let sizes = [2048usize, 8192, 32768];
    for (i, m) in sizes.into_iter().enumerate() {
        let (x, y) = (g.zeros(m * d * 2)?, g.zeros(m * d * 4)?);
        // The very first launch compiles the shader; the largest size is
        // repeated rather than grown, to keep the probe's memory small.
        let last = i + 1 == sizes.len();
        let mut reps = 1;
        for round in 0..3 {
            let t0 = Instant::now();
            for _ in 0..reps {
                ops::gemm_bf16(g, x.ptr, w.ptr, 0, 0, y.ptr, m, d, d, 3)?;
            }
            g.sync()?;
            let dt = t0.elapsed().as_secs_f64();
            if i > 0 || round > 0 {
                rate[0] = rate[0].max((reps * m * d * d) as f64 / dt);
            }
            if last {
                reps = ((long_enough / (dt / reps as f64)).ceil() as usize).clamp(1, 16);
            }
        }
        g.slice.0 = rate[0] * 0.2;
        if (m * d * d) as f64 / rate[0] >= long_enough {
            break;
        }
    }
    for (i, t) in [1536usize, 3072, 6144, 12288].into_iter().enumerate() {
        let (bq, bv) = Qkv::bytes(1, t, h);
        let (q, k, vt, y) = (g.zeros(bq)?, g.zeros(bq)?, g.zeros(bv)?, g.zeros(t * d * 2)?);
        let s = Qkv { q: q.ptr, k: k.ptr, vt: vt.ptr, t, tp: Qkv::tp(t), h };
        for round in 0..2 {
            let t0 = Instant::now();
            ops::attn_bf16(g, &s, y.ptr, 1)?;
            g.sync()?;
            if i > 0 || round > 0 {
                rate[1] = rate[1].max((h * t * t * 128) as f64 / t0.elapsed().as_secs_f64());
            }
        }
        g.slice.0 = rate[0].min(rate[1]) * 0.2;
        if (h * t * t * 128) as f64 / rate[1] >= long_enough {
            break;
        }
    }
    g.speed = (rate[0] / 1.05e13, rate[1] / 1.05e13);
    // Everything the probe held is dropped by now: the run's own count starts here.
    g.held.set(0);
    g.peak.set(0);
    // The fp32 kernels are the plain ones on every card: a tenth of the tensor cores' rate at most.
    g.slice = (rate[0].min(rate[1]) * 0.2, rate[0].min(1.0e12) * 0.2);
    Ok(())
}

/// The two heavy kernels again and again for `secs` seconds each, every
/// result against the first. A driver can compute right at first and wrong
/// a few seconds later (NVIDIA's did, with sums carried round a loop of
/// tile operations: see src/wgsl.rs), and one check of a kernel never meets
/// that.
fn soak(g: &mut Gpu, rng: &mut Rng, secs: f64) -> Result<bool, String> {
    use std::time::Instant;
    // Returns how many repeats there were and how many of them differed.
    fn again(g: &mut Gpu, secs: f64, out: u64, len: usize, run: &mut dyn FnMut(&mut Gpu) -> Result<(), String>) -> Result<(usize, usize), String> {
        let (mut first, mut got) = (Vec::new(), vec![0u16; len]);
        let (mut n, mut wrong) = (0, 0);
        let t0 = Instant::now();
        while n < 2 || t0.elapsed().as_secs_f64() < secs {
            run(g)?;
            g.read(out, &mut got)?;
            if n == 0 {
                first = got.clone();
            } else if got != first {
                wrong += 1;
            }
            n += 1;
        }
        Ok((n - 1, wrong))
    }
    let (m, n, k) = (2048usize, 4096usize, 1024usize);
    let (x, w, bias) = (g.upload(&rng.bf(m * k, 1.0))?, g.upload(&rng.bf(n * k, 0.05))?, g.upload(&rng.fl(n, 0.5))?);
    ops::halves(g, x.ptr, m * k)?;
    ops::halves(g, w.ptr, n * k)?;
    let out = g.zeros(m * n * 2)?;
    let (reps, bad) = again(g, secs, out.ptr, m * n, &mut |g| ops::gemm_bf16(g, x.ptr, w.ptr, bias.ptr, 0, out.ptr, m, n, k, 0))?;
    let mut ok = bad == 0;
    eprintln!("[vloopmap] check gemm_bf16 for {secs:.0} s: {bad} of {reps} repeats differ from the first  {}", if bad == 0 { "ok" } else { "FAILED" });
    for b in [x, w, bias, out] {
        g.free(b);
    }
    let (h, t) = (16usize, 4000usize);
    let qkv = g.upload(&rng.fl(t * 3 * h * 64, 2.0))?;
    let (bq, bv) = Qkv::bytes(1, t, h);
    let (q, kk, vt) = (g.zeros(bq)?, g.zeros(bq)?, g.zeros(bv)?);
    let s = Qkv { q: q.ptr, k: kk.ptr, vt: vt.ptr, t, tp: Qkv::tp(t), h };
    ops::split_qkv(g, qkv.ptr, &s, None, None, 0, 1, 0, t)?;
    let out = g.zeros(t * h * 64 * 2)?;
    let (reps, bad) = again(g, secs, out.ptr, t * h * 64, &mut |g| ops::attn_bf16(g, &s, out.ptr, 1))?;
    ok &= bad == 0;
    eprintln!("[vloopmap] check attn_bf16 for {secs:.0} s: {bad} of {reps} repeats differ from the first  {}", if bad == 0 { "ok" } else { "FAILED" });
    Ok(ok)
}

/// `secs`: after the kernels are checked once, how long to repeat the two
/// heavy ones.
pub fn run(backend: Backend, secs: f64) -> Result<(), String> {
    let mut g = Gpu::open(backend)?;
    let (free, total) = g.mem();
    eprintln!("[vloopmap] check on {}: {} of {} MiB free", g.name, free >> 20, total >> 20);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut ok = gemm(&mut g, &mut rng)?;
    ok &= gemm32(&mut g, &mut rng)?;
    ok &= attention(&mut g, &mut rng)?;
    if secs > 0.0 {
        ok &= soak(&mut g, &mut rng, secs)?;
    }
    g.sync()?;
    if ok {
        Ok(())
    } else {
        Err("a kernel does not agree with the CPU".into())
    }
}

/// `vloopmap bench`: what each heavy kernel does per second on this card, at
/// the sizes a run of a few dozen photos uses.
pub fn bench(backend: Backend) -> Result<(), String> {
    use std::time::Instant;
    let mut g = Gpu::open(backend)?;
    let g = &mut g;
    let time = |g: &mut Gpu, what: &str, mac: f64, f: &mut dyn FnMut(&mut Gpu) -> Result<(), String>| -> Result<(), String> {
        f(g)?;
        g.sync()?;
        let t0 = Instant::now();
        let mut n = 0;
        while t0.elapsed().as_secs_f64() < 1.0 {
            f(g)?;
            g.sync()?;
            n += 1;
        }
        let dt = t0.elapsed().as_secs_f64() / n as f64;
        eprintln!("[vloopmap] bench {what:<34} {:>8.1} ms  {:>6.2}e12 multiply-adds a second", dt * 1e3, mac / dt / 1e12);
        Ok(())
    };
    let (m, d) = (16384usize, 1024usize);
    let x = g.zeros(m * 4 * d * 4)?;
    let w = g.zeros(4 * d * 4 * d * 4)?;
    let y = g.zeros(m * 4 * d * 4)?;
    let gamma = g.zeros(4 * d * 4)?;
    time(g, "gemm_bf16 16384 x 3072 x 1024", (m * 3 * d * d) as f64, &mut |g| ops::gemm_bf16(g, x.ptr, w.ptr, 0, 0, y.ptr, m, 3 * d, d, 3))?;
    time(g, "gemm_bf16 16384 x 4096 x 1024 gelu", (m * 4 * d * d) as f64, &mut |g| ops::gemm_bf16(g, x.ptr, w.ptr, 0, 0, y.ptr, m, 4 * d, d, 1))?;
    time(g, "gemm_bf16 16384 x 1024 x 4096", (m * 4 * d * d) as f64, &mut |g| ops::gemm_bf16(g, x.ptr, w.ptr, 0, gamma.ptr, y.ptr, m, d, 4 * d, 2))?;
    time(g, "gemm_f32  4096 x 1024 x 2048", (4096usize * d * 2 * d) as f64, &mut |g| ops::gemm_f32(g, x.ptr, w.ptr, 0, 0, y.ptr, 4096, d, 2 * d, 0))?;
    time(g, "gemm_f32  8192 x 256 x 2304", (8192usize * 256 * 2304) as f64, &mut |g| ops::gemm_f32(g, x.ptr, w.ptr, 0, 0, y.ptr, 8192, 256, 2304, 0))?;
    for (nb, t) in [(1usize, 16384usize), (24, 689)] {
        let (bq, bv) = Qkv::bytes(nb, t, 16);
        let (q, k, vt) = (g.zeros(bq)?, g.zeros(bq)?, g.zeros(bv)?);
        let s = Qkv { q: q.ptr, k: k.ptr, vt: vt.ptr, t, tp: Qkv::tp(t), h: 16 };
        time(g, &format!("attn_bf16 {nb} x {t} tokens"), (nb * 16 * t * t * 128) as f64, &mut |g| ops::attn_bf16(g, &s, y.ptr, nb))?;
    }
    Ok(())
}
