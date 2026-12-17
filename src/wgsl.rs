//! The kernels of kernels/loopmap.cu again, as compute shaders (WGSL).
//!
//! Same names, same arguments, same layouts and the same arithmetic: bf16
//! operands, fp32 sums, one rounding where the CUDA kernel rounds. What
//! differs is the order a product's terms are added in, which is each
//! card's own on either side.
//!
//! A shader cannot take an address. So every buffer is bound as an array of
//! 32-bit words and each pointer argument `p` becomes a set of accessors
//! written by `header`: `p_u(i)` the word `i` words past the pointer,
//! `p_f(i)` the same as a float, `p_h(i)` the 16-bit number `i` halves past
//! it, and `p_su` / `p_sf` to store. 16-bit numbers sit two to a word, so a
//! thread that writes them owns whole words: where the CUDA kernel has one
//! thread per bf16 written, the shader has one per pair.

/// One kernel: its pointer arguments (name, written to), its numbers in the
/// order the launch gives them (`name` an integer, `name:f` a float), and
/// the dispatches that make it up. A pointer named `p:h` or `p:f` is bound
/// as an array of halves or of floats instead of words, for the tensor-core
/// kernels, whose tiles are loaded straight from the buffer: the shader
/// names its binding `@p@` and indexes it itself.
pub struct Kernel {
    pub name: &'static str,
    pub ptrs: &'static [(&'static str, bool)],
    pub vals: &'static [&'static str],
    pub stages: &'static [Stage],
}

/// One dispatch: the shader after its header, and the grid of workgroups
/// from the kernel's numbers and the CUDA launch's (x, y) block counts.
pub struct Stage {
    pub src: fn() -> String,
    pub grid: fn(&[u32], (u32, u32)) -> (u32, u32),
}

/// A pointer's name and how it is bound: 'u' words, 'h' halves, 'f' floats.
pub fn ptr(spec: &str) -> (&str, char) {
    match spec.split_once(':') {
        Some((name, kind)) => (name, kind.chars().next().unwrap_or('u')),
        None => (spec, 'u'),
    }
}

/// Workgroups along x before a long row of them is folded into a second line.
const FOLD: u32 = 32768;

/// `blocks` workgroups of 256 threads, as a grid no wider than the driver allows.
fn fold(blocks: u32) -> (u32, u32) {
    (blocks.min(FOLD), blocks.div_ceil(FOLD))
}
fn elem(_: &[u32], cuda: (u32, u32)) -> (u32, u32) {
    fold(cuda.0)
}
fn rows(v: &[u32], _: (u32, u32)) -> (u32, u32) {
    fold(v[0].div_ceil(256))
}
fn tile(v: &[u32], _: (u32, u32)) -> (u32, u32) {
    (v[1].div_ceil(32), v[0].div_ceil(32))
}

/// What every shader starts with. `ieee`: the 16-bit numbers are IEEE halves
/// holding bf16 values (what tensor cores take from a shader), not bf16.
pub fn prelude(ieee: bool) -> String {
    let halves = if ieee {
        r#"
// A bf16 value as an IEEE half: exact from 2^-14 up to 65504 (bf16 keeps 8
// bits, a half 11); smaller ones go to the half's 2^-24 steps, larger ones
// to its largest.
fn h2f(h: u32) -> f32 {
    let e = (h >> 10u) & 31u;
    let m = h & 1023u;
    var v = f32(m) * 5.9604644775390625e-8;
    if e != 0u { v = bitcast<f32>(((e + 112u) << 23u) | (m << 13u)); }
    if (h & 0x8000u) != 0u { v = -v; }
    return v;
}
fn f2h(x: f32) -> u32 {
    let r = bitcast<f32>(bf_bits(x) << 16u);
    let neg = (bitcast<u32>(r) >> 16u) & 0x8000u;
    let a = min(abs(r), 65504.0);
    if !(a >= 6.103515625e-5) { return neg | u32(round(a * 16777216.0)); }
    let u = bitcast<u32>(a);
    return neg | ((((u >> 23u) & 255u) - 112u) << 10u) | ((u >> 13u) & 1023u);
}
"#
    } else {
        r#"
fn h2f(h: u32) -> f32 { return bitcast<f32>(h << 16u); }
fn f2h(x: f32) -> u32 { return bf_bits(x); }
"#
    };
    format!("{BASE}{halves}{REST}")
}

const BASE: &str = r#"
// The 16 high bits of the nearest bf16, ties to even: what a cast to bfloat16 does.
fn bf_bits(x: f32) -> u32 {
    let u = bitcast<u32>(x);
    if (u & 0x7fffffffu) > 0x7f800000u { return (u >> 16u) | 0x40u; }
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}
"#;

const REST: &str = r#"
fn rbf(x: f32) -> f32 { return bitcast<f32>(bf_bits(x) << 16u); }
fn pack2(a: f32, b: f32) -> u32 { return f2h(a) | (f2h(b) << 16u); }
// Abramowitz and Stegun 7.1.26, error below 1.5e-7 (WGSL has no erf).
fn erf(v: f32) -> f32 {
    let a = abs(v);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sign(v) * (1.0 - p * exp(-a * a));
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf(x * 0.70710678118654752440)); }
// 32 strided partial sums folded pairwise: the order a CUDA warp adds in.
fn fold32(a: array<vec4<f32>, 8>) -> f32 {
    let b0 = a[0] + a[4];
    let b1 = a[1] + a[5];
    let b2 = a[2] + a[6];
    let b3 = a[3] + a[7];
    let e = (b0 + b2) + (b1 + b3);
    let f = e.xy + e.zw;
    return f.x + f.y;
}
"#;

/// The parameter block, the bindings and the accessors of one variant of a
/// kernel. `slots[i]` is the binding pointer `i` reads and writes through
/// (255: a null pointer); `rw[s]` whether binding `s` is written.
pub fn header(k: &Kernel, slots: &[u8], rw: &[bool]) -> String {
    let mut s = String::from("struct Params {");
    for (p, _) in k.ptrs {
        s += &format!(" o_{}: u32,", ptr(p).0);
    }
    for v in k.vals {
        s += &match v.strip_suffix(":f") {
            Some(name) => format!(" {name}: f32,"),
            None => format!(" {v}: u32,"),
        };
    }
    s += " cx: u32, cy: u32, wx: u32 }\n@group(0) @binding(0) var<uniform> U: Params;\n";
    for (i, w) in rw.iter().enumerate() {
        // A binding has the form of the first pointer that goes through it.
        let kind = k.ptrs.iter().zip(slots).find(|(_, b)| **b as usize == i).map_or('u', |(p, _)| ptr(p.0).1);
        let of = match kind {
            'h' => "f16",
            'f' => "f32",
            _ => "u32",
        };
        s += &format!("@group(0) @binding({}) var<storage, {}> s{i}: array<{of}>;\n", i + 1, if *w { "read_write" } else { "read" });
    }
    // A thread's number in a folded row of 256-thread workgroups.
    s += "fn index(g: vec3<u32>) -> u32 { return g.y * U.wx * 256u + g.x; }\n";
    for (i, (p, written)) in k.ptrs.iter().enumerate() {
        let b = slots[i];
        let (p, kind) = ptr(p);
        if kind != 'u' {
            continue;
        }
        if b == 255 {
            s += &format!("const {p}_on = false;\nfn {p}_u(i: u32) -> u32 {{ return 0u; }}\nfn {p}_f(i: u32) -> f32 {{ return 0.0; }}\nfn {p}_f4(i: u32) -> vec4<f32> {{ return vec4<f32>(0.0); }}\n");
            continue;
        }
        s += &format!(
            r#"const {p}_on = true;
fn {p}_u(i: u32) -> u32 {{ return s{b}[U.o_{p} + i]; }}
fn {p}_f(i: u32) -> f32 {{ return bitcast<f32>(s{b}[U.o_{p} + i]); }}
fn {p}_f4(i: u32) -> vec4<f32> {{ return vec4<f32>({p}_f(i), {p}_f(i + 1u), {p}_f(i + 2u), {p}_f(i + 3u)); }}
fn {p}_h(i: u32) -> f32 {{ return h2f(({p}_u(i >> 1u) >> ((i & 1u) * 16u)) & 0xffffu); }}
fn {p}_h4(i: u32) -> vec4<f32> {{
    let a = {p}_u(i);
    let b = {p}_u(i + 1u);
    return vec4<f32>(h2f(a & 0xffffu), h2f(a >> 16u), h2f(b & 0xffffu), h2f(b >> 16u));
}}
"#
        );
        if *written {
            s += &format!("fn {p}_su(i: u32, v: u32) {{ s{b}[U.o_{p} + i] = v; }}\nfn {p}_sf(i: u32, v: f32) {{ s{b}[U.o_{p} + i] = bitcast<u32>(v); }}\n");
        }
    }
    s
}

fn each(n: usize, f: impl Fn(usize) -> String) -> String {
    (0..n).map(f).collect()
}
fn grid4(f: impl Fn(usize, usize) -> String) -> String {
    each(4, |r| each(4, |c| f(r, c)))
}
fn lanes(r: usize, c: usize) -> String {
    format!("(acc_{r}_{c}.x + acc_{r}_{c}.y + acc_{r}_{c}.z + acc_{r}_{c}.w)")
}

/// y = x w^T + bias: a thread owns 4 rows by 4 columns, so a loaded row of x
/// is used four times and a loaded row of w four times (the shape of
/// dvlt-vk's fast linear kernel). `halves`: x and w are 16-bit, and the
/// modes are gemm_bf16's; else fp32 and gemm_f32's.
fn gemm(halves: bool) -> String {
    let (load, row, step) = if halves { ("h4", "U.K / 2u", "2u") } else { ("f4", "U.K", "4u") };
    let mut s = String::from(if halves {
        r#"
fn emit(m: u32, n: u32, acc: vec4<f32>) {
    if m >= U.M { return; }
    let v = acc + bias_f4(n);
    let at = m * U.N + n;
    if U.mode == 0u {
        y_su(at / 2u, pack2(v.x, v.y));
        y_su(at / 2u + 1u, pack2(v.z, v.w));
    } else if U.mode == 1u {
        y_su(at / 2u, pack2(gelu(v.x), gelu(v.y)));
        y_su(at / 2u + 1u, pack2(gelu(v.z), gelu(v.w)));
    } else {
        var o = v;
        if U.mode == 2u { o = y_f4(at) + gamma_f4(n) * v; }
        y_sf(at, o.x);
        y_sf(at + 1u, o.y);
        y_sf(at + 2u, o.z);
        y_sf(at + 3u, o.w);
    }
}
"#
    } else {
        r#"
fn put(m: u32, n: u32, acc: f32) {
    if m >= U.M || n >= U.N { return; }
    let v = acc + bias_f(n);
    let at = m * U.N + n;
    if U.mode == 0u {
        y_sf(at, v);
    } else if U.mode == 1u {
        y_sf(at, gelu(v));
    } else {
        var gm = 1.0;
        if gamma_on { gm = gamma_f(n); }
        y_sf(at, y_f(at) + gm * v);
    }
}
"#
    });
    s += "@compute @workgroup_size(8, 8, 1)\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {\n  let n = g.x * 4u;\n  let m = g.y * 4u;\n  if n >= U.N || m >= U.M { return; }\n";
    s += &format!("  let row = {row};\n");
    // Rows past the end are read from the last one and never stored.
    s += &each(4, |r| format!("  let ao{r} = min(m + {r}u, U.M - 1u) * row;\n"));
    s += &each(4, |c| format!("  let wo{c} = min(n + {c}u, U.N - 1u) * row;\n"));
    s += &grid4(|r, c| format!("  var acc_{r}_{c} = vec4<f32>(0.0);\n"));
    s += &format!("  var k = 0u;\n  for (; k + {step} <= row; k += {step}) {{\n");
    s += &each(4, |r| format!("    let a{r} = x_{load}(ao{r} + k);\n"));
    s += &each(4, |c| format!("    let w{c} = w_{load}(wo{c} + k);\n"));
    s += &grid4(|r, c| format!("    acc_{r}_{c} += a{r} * w{c};\n"));
    s += "  }\n";
    if halves {
        s += &each(4, |r| format!("  emit(m + {r}u, n, vec4<f32>({}, {}, {}, {}));\n", lanes(r, 0), lanes(r, 1), lanes(r, 2), lanes(r, 3)));
    } else {
        // A width that is not a multiple of 4: the last columns one by one.
        s += "  for (; k < row; k += 1u) {\n";
        s += &each(4, |r| format!("    let a{r} = x_f(ao{r} + k);\n"));
        s += &each(4, |c| format!("    let w{c} = w_f(wo{c} + k);\n"));
        s += &grid4(|r, c| format!("    acc_{r}_{c}.x += a{r} * w{c};\n"));
        s += "  }\n";
        s += &grid4(|r, c| format!("  put(m + {r}u, n + {c}u, {});\n", lanes(r, c)));
    }
    s + "}\n"
}

/// Attention, flash style, one thread per (query, sequence and head): keys
/// 64 at a time with a running maximum, weights rounded to bf16 before the
/// sum and the product, as the CUDA kernel has it.
const ATTN: &str = r#"
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= U.nq { return; }
    let i = U.q0 + g.x;
    let y = g.y;
    var q: array<vec4<f32>, 16>;
    var o: array<vec4<f32>, 16>;
    var s: array<f32, 64>;
    let qb = (y * U.Tq + i) * 32u;
    for (var d = 0u; d < 16u; d += 1u) { q[d] = Q_h4(qb + 2u * d); }
    var mx = -1e30;
    var ls = 0.0;
    for (var j0 = 0u; j0 < U.Tk; j0 += 64u) {
        let n = min(64u, U.Tk - j0);
        var bm = -1e30;
        for (var j = 0u; j < n; j += 1u) {
            let kb = (y * U.Tk + j0 + j) * 32u;
            var a = vec4<f32>(0.0);
            for (var d = 0u; d < 16u; d += 1u) { a += q[d] * Kk_h4(kb + 2u * d); }
            let v = (a.x + a.y + a.z + a.w) * 0.125;
            s[j] = v;
            bm = max(bm, v);
        }
        let mnew = max(mx, bm);
        let alpha = exp(mx - mnew);
        mx = mnew;
        var bs = 0.0;
        for (var j = 0u; j < 64u; j += 1u) {
            var p = 0.0;
            if j < n { p = rbf(exp(s[j] - mnew)); }
            s[j] = p;
            bs += p;
        }
        ls = ls * alpha + bs;
        let lim = vec4<u32>(n);
        for (var dq = 0u; dq < 16u; dq += 1u) {
            let vb = ((y * 64u + dq * 4u) * U.Tkp + j0) / 2u;
            let stride = U.Tkp / 2u;
            var a0 = vec4<f32>(0.0);
            var a1 = vec4<f32>(0.0);
            var a2 = vec4<f32>(0.0);
            var a3 = vec4<f32>(0.0);
            for (var j = 0u; j < n; j += 4u) {
                // Past the last key the row of Vt holds whatever was there.
                let keep = vec4<u32>(j, j + 1u, j + 2u, j + 3u) < lim;
                let p = vec4<f32>(s[j], s[j + 1u], s[j + 2u], s[j + 3u]);
                let w = j / 2u;
                a0 += p * select(vec4<f32>(0.0), Vt_h4(vb + w), keep);
                a1 += p * select(vec4<f32>(0.0), Vt_h4(vb + stride + w), keep);
                a2 += p * select(vec4<f32>(0.0), Vt_h4(vb + 2u * stride + w), keep);
                a3 += p * select(vec4<f32>(0.0), Vt_h4(vb + 3u * stride + w), keep);
            }
            o[dq] = o[dq] * alpha + vec4<f32>(a0.x + a0.y + a0.z + a0.w, a1.x + a1.y + a1.z + a1.w, a2.x + a2.y + a2.z + a2.w, a3.x + a3.y + a3.z + a3.w);
        }
    }
    let ob = ((y / U.H * U.Tq + i) * (U.H * 64u) + (y % U.H) * 64u) / 2u;
    let inv = 1.0 / ls;
    for (var d = 0u; d < 16u; d += 1u) {
        let v = o[d] * inv;
        y_su(ob + 2u * d, pack2(v.x, v.y));
        y_su(ob + 2u * d + 1u, pack2(v.z, v.w));
    }
}
"#;

/// q and k of one (token, head): optional 64-wide LayerNorm, optional rotary
/// embedding, one rounding.
const SPLIT_QK: &str = r#"
fn ln64(v: ptr<function, array<f32, 64>>, key: bool) {
    var mean = 0.0;
    for (var d = 0u; d < 64u; d += 1u) { mean += (*v)[d]; }
    mean *= (1.0 / 64.0);
    var sq = 0.0;
    for (var d = 0u; d < 64u; d += 1u) {
        let c = (*v)[d] - mean;
        sq += c * c;
    }
    let inv = 1.0 / sqrt(sq * (1.0 / 64.0) + 1e-5);
    for (var d = 0u; d < 64u; d += 1u) {
        var gain = qw_f(d);
        var bias = qb_f(d);
        if key {
            gain = kw_f(d);
            bias = kb_f(d);
        }
        (*v)[d] = ((*v)[d] - mean) * inv * gain + bias;
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = index(g);
    if idx >= U.nb * U.Tl * U.H { return; }
    let h = idx % U.H;
    let m = idx / U.H;
    let tok = U.t0 + m % U.Tl;
    let y = (m / U.Tl) * U.H + h;
    let src = m * (3u * U.H * 64u) + h * 64u;
    var q: array<f32, 64>;
    var k: array<f32, 64>;
    for (var d = 0u; d < 64u; d += 1u) {
        q[d] = qkv_f(src + d);
        k[d] = qkv_f(src + U.H * 64u + d);
    }
    if qw_on {
        ln64(&q, false);
        ln64(&k, true);
    }
    if rsin_on && tok >= U.prefix {
        let r = (tok - U.prefix) * 64u;
        for (var d = 0u; d < 32u; d += 1u) {
            let q0 = q[d];
            let q1 = q[d + 32u];
            let k0 = k[d];
            let k1 = k[d + 32u];
            q[d] = q0 * rcos_f(r + d) - q1 * rsin_f(r + d);
            q[d + 32u] = q1 * rcos_f(r + d + 32u) + q0 * rsin_f(r + d + 32u);
            k[d] = k0 * rcos_f(r + d) - k1 * rsin_f(r + d);
            k[d + 32u] = k1 * rcos_f(r + d + 32u) + k0 * rsin_f(r + d + 32u);
        }
    }
    let ob = (y * U.T + tok) * 32u;
    for (var d = 0u; d < 32u; d += 1u) {
        Q_su(ob + d, pack2(q[2u * d], q[2u * d + 1u]));
        Kk_su(ob + d, pack2(k[2u * d], k[2u * d + 1u]));
    }
}
"#;

/// v, transposed: one thread per (sequence and head, pair of tokens), since
/// two neighbouring tokens share every word of Vt. The half of a word that
/// belongs to a token outside this launch is kept as it was.
const SPLIT_V: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let w0 = U.t0 / 2u;
    let np = (U.t0 + U.Tl - 1u) / 2u - w0 + 1u;
    let idx = index(g);
    if idx >= U.nb * U.H * np { return; }
    let pw = idx % np;
    let h = (idx / np) % U.H;
    let b = idx / np / U.H;
    let y = b * U.H + h;
    let ta = 2u * (w0 + pw);
    let first = ta >= U.t0;
    let second = ta + 1u < U.t0 + U.Tl;
    let stride = 3u * U.H * 64u;
    let va = (b * U.Tl + (ta - min(ta, U.t0))) * stride + (2u * U.H + h) * 64u;
    let vb = (b * U.Tl + (ta + 1u - U.t0)) * stride + (2u * U.H + h) * 64u;
    for (var d = 0u; d < 64u; d += 1u) {
        let at = ((y * 64u + d) * U.Tp) / 2u + w0 + pw;
        var word = 0u;
        if !(first && second) { word = Vt_u(at); }
        if first { word = (word & 0xffff0000u) | f2h(qkv_f(va + d)); }
        if second { word = (word & 0x0000ffffu) | (f2h(qkv_f(vb + d)) << 16u); }
        Vt_su(at, word);
    }
}
"#;

fn split_v_grid(v: &[u32], _: (u32, u32)) -> (u32, u32) {
    // nb, Tl, T, Tp, H, prefix, t0
    let pairs = (v[6] + v[1] - 1) / 2 - v[6] / 2 + 1;
    fold((v[0] * v[4] * pairs).div_ceil(256))
}

/// One thread per row; the sums in a CUDA warp's order.
const LAYERNORM: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let row = index(g);
    if row >= U.M { return; }
    let xb = row * U.D;
    var acc: array<vec4<f32>, 8>;
    for (var d = 0u; d < U.D; d += 32u) {
        for (var j = 0u; j < 8u; j += 1u) { acc[j] += x_f4(xb + d + 4u * j); }
    }
    let mean = fold32(acc) / f32(U.D);
    let mv = vec4<f32>(mean);
    for (var j = 0u; j < 8u; j += 1u) { acc[j] = vec4<f32>(0.0); }
    for (var d = 0u; d < U.D; d += 32u) {
        for (var j = 0u; j < 8u; j += 1u) {
            let c = x_f4(xb + d + 4u * j) - mv;
            acc[j] += c * c;
        }
    }
    let inv = 1.0 / sqrt(fold32(acc) / f32(U.D) + 1e-5);
    for (var d = 0u; d < U.D; d += 4u) {
        let r = (x_f4(xb + d) - mv) * inv * w_f4(d) + b_f4(d);
        if U.wide != 0u {
            y_sf(xb + d, r.x);
            y_sf(xb + d + 1u, r.y);
            y_sf(xb + d + 2u, r.z);
            y_sf(xb + d + 3u, r.w);
        } else {
            y_su((xb + d) / 2u, pack2(r.x, r.y));
            y_su((xb + d) / 2u + 1u, pack2(r.z, r.w));
        }
    }
}
"#;

const TOK_COPY: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = index(g);
    if idx >= U.nb * U.nt * U.D { return; }
    let d = idx % U.D;
    let r = idx / U.D;
    let tk = r % U.nt;
    let b = r / U.nt;
    y_su((b * U.Td + U.od + tk) * U.Dd + U.d0 + d, x_u((b * U.Ts + U.os + tk) * U.D + d));
}
"#;

/// One thread per pair of numbers written: a pair never leaves its patch.
const UNFOLD16: &str = r#"
fn pixel(e: u32, p: u32) -> f32 {
    let ph = U.Hh / 16u;
    let pw = U.Ww / 16u;
    let px = p % pw;
    let py = (p / pw) % ph;
    let f = p / (ph * pw);
    let c = e / 256u;
    let ky = (e / 16u) % 16u;
    let kx = e % 16u;
    let v = x_f(((f * 3u + c) * U.Hh + py * 16u + ky) * U.Ww + px * 16u + kx);
    let mean = vec3<f32>(0.485, 0.456, 0.406);
    let sd = vec3<f32>(0.229, 0.224, 0.225);
    return (v - mean[c]) / sd[c];
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let word = index(g);
    if word >= U.F * (U.Hh / 16u) * (U.Ww / 16u) * 384u { return; }
    let e = (word % 384u) * 2u;
    let p = word / 384u;
    y_su(word, pack2(pixel(e, p), pixel(e + 1u, p)));
}
"#;

const ENC_TOKENS: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = index(g);
    let t = U.np + U.P;
    if idx >= U.F * t * U.D { return; }
    let d = idx % U.D;
    let r = idx / U.D;
    let tk = r % t;
    let f = r / t;
    if tk < U.np {
        y_su(idx, prefix_u(tk * U.D + d));
    } else {
        y_sf(idx, patches_h((f * U.P + (tk - U.np)) * U.D + d));
    }
}
"#;

const TOK_RMSE: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let row = index(g);
    if row >= U.M { return; }
    let xb = row * U.D;
    var acc: array<vec4<f32>, 8>;
    for (var d = 0u; d < U.D; d += 32u) {
        for (var j = 0u; j < 8u; j += 1u) {
            let c = a_f4(xb + d + 4u * j) - b_f4(xb + d + 4u * j);
            acc[j] += c * c;
        }
    }
    y_sf(row, sqrt(fold32(acc) / f32(U.D)));
}
"#;

/// fp32 attention of the camera head: one thread per (query, head), keys 128
/// at a time with a running softmax.
const ATTN_F32: &str = r#"
@compute @workgroup_size(16, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if g.x >= U.cx { return; }
    let i = U.q0 + g.x;
    let h = g.y;
    let stride = 3u * U.H * U.dh;
    let scale = inverseSqrt(f32(U.dh));
    var q: array<f32, 128>;
    var p: array<f32, 128>;
    var o: array<f32, 128>;
    for (var d = 0u; d < U.dh; d += 1u) { q[d] = x_f(i * stride + h * U.dh + d); }
    var mx = -1e30;
    var ls = 0.0;
    for (var j0 = 0u; j0 < U.N; j0 += 128u) {
        let je = min(128u, U.N - j0);
        var m = mx;
        for (var e = 0u; e < je; e += 1u) {
            let kb = (j0 + e) * stride + (U.H + h) * U.dh;
            var a = 0.0;
            for (var d = 0u; d < U.dh; d += 1u) { a += q[d] * x_f(kb + d); }
            p[e] = a * scale;
            m = max(m, p[e]);
        }
        var sum = 0.0;
        for (var e = 0u; e < je; e += 1u) {
            p[e] = exp(p[e] - m);
            sum += p[e];
        }
        let alpha = exp(mx - m);
        mx = m;
        ls = ls * alpha + sum;
        for (var d = 0u; d < U.dh; d += 1u) {
            var a = o[d] * alpha;
            for (var e = 0u; e < je; e += 1u) { a += p[e] * x_f((j0 + e) * stride + (2u * U.H + h) * U.dh + d); }
            o[d] = a;
        }
    }
    for (var d = 0u; d < U.dh; d += 1u) { y_sf(i * U.H * U.dh + h * U.dh + d, o[d] / ls); }
}
"#;

fn attn_f32_grid(_: &[u32], cuda: (u32, u32)) -> (u32, u32) {
    (cuda.0.div_ceil(16), cuda.1)
}
fn attn_grid(v: &[u32], cuda: (u32, u32)) -> (u32, u32) {
    // Tq, Tk, Tkp, H, q0, nq
    (v[5].div_ceil(64), cuda.1)
}

const AXPY: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = index(g);
    if idx >= U.n { return; }
    y_sf(idx, y_f(idx) + U.a * x_f(idx % U.nx));
}
"#;

const IM2COL3: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let oh = (U.h - 1u) / U.stride + 1u;
    let ow = (U.w - 1u) / U.stride + 1u;
    let idx = index(g);
    if idx >= oh * ow * 9u * U.C { return; }
    let c = idx % U.C;
    let r = idx / U.C;
    let kk = r % 9u;
    let p = r / 9u;
    let iy = i32((p / ow) * U.stride + kk / 3u) - 1;
    let ix = i32((p % ow) * U.stride + kk % 3u) - 1;
    var v = 0.0;
    if iy >= 0 && iy < i32(U.h) && ix >= 0 && ix < i32(U.w) { v = x_f((u32(iy) * U.w + u32(ix)) * U.C + c); }
    if U.relu != 0u { v = max(v, 0.0); }
    y_sf(idx, v);
}
"#;

const DEPTH_TO_SPACE: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = index(g);
    if idx >= U.h * U.w * U.s * U.s * U.C { return; }
    let c = idx % U.C;
    let r = idx / U.C;
    let ox = r % (U.w * U.s);
    let oy = r / (U.w * U.s);
    y_su(idx, x_u(((((oy / U.s) * U.w + ox / U.s) * U.s + oy % U.s) * U.s + ox % U.s) * U.C + c));
}
"#;

const BILINEAR_AC: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = index(g);
    if idx >= U.oh * U.ow * U.C { return; }
    let c = idx % U.C;
    let r = idx / U.C;
    let ox = r % U.ow;
    let oy = r / U.ow;
    var sy = 0.0;
    var sx = 0.0;
    if U.oh > 1u { sy = f32(U.h - 1u) / f32(U.oh - 1u); }
    if U.ow > 1u { sx = f32(U.w - 1u) / f32(U.ow - 1u); }
    let fy = sy * f32(oy);
    let fx = sx * f32(ox);
    let y0 = u32(fy);
    let x0 = u32(fx);
    let y1 = min(y0 + 1u, U.h - 1u);
    let x1 = min(x0 + 1u, U.w - 1u);
    let wy = fy - f32(y0);
    let wx = fx - f32(x0);
    let a = x_f((y0 * U.w + x0) * U.C + c);
    let b = x_f((y0 * U.w + x1) * U.C + c);
    let cc = x_f((y1 * U.w + x0) * U.C + c);
    let d = x_f((y1 * U.w + x1) * U.C + c);
    y_sf(idx, (1.0 - wy) * ((1.0 - wx) * a + wx * b) + wy * ((1.0 - wx) * cc + wx * d));
}
"#;

const SHUFFLE_EXP: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let idx = index(g);
    if idx >= U.h * U.s * U.w * U.s { return; }
    let ox = idx % (U.w * U.s);
    let oy = idx / (U.w * U.s);
    y_sf(idx, exp(x_f(((oy / U.s) * U.w + ox / U.s) * (U.s * U.s) + (oy % U.s) * U.s + ox % U.s)));
}
"#;

/// Tensor cores, as dvlt-vk reaches them: a subgroup of threads holds a
/// 16 x 16 tile between them (wgpu's cooperative matrices), halves in and
/// fp32 sums out. Every address depends on the workgroup alone, and a tile
/// operation may not follow a conditional return: so no bounds guards, the
/// grids are exact, and what a tile reads past the end is never stored.
/// (naga 30 also wants each tile's index bound to a `let` first.)
///
/// A sum carried from round to round of a loop in a local tile variable is
/// at risk on NVIDIA's driver (617.14, RTX 4060 Ti): 3 to 18 s into a run,
/// in most runs but not all, the sums held by the first 16 of a subgroup's
/// 32 threads came out as zeros for about 0.65 s, and right before and after.
/// A single check never meets that; `vloopmap check 60` can. What ends it
/// is measured, not understood. For the matrix product a barrier in every
/// round did (200 s of repeats without one wrong result, where every run
/// before failed within twelve), at no cost that can be measured. It is no
/// general cure: dvlt-vk's 3x3 convolution kept failing with barriers
/// placed every way, and stopped only when its sums lived in shared memory
/// between rounds. The attention kernel's sums have always passed through
/// shared memory in every round, and it never failed. A new tile kernel
/// should hold its sums that way, and be soaked.
const AM: &str = "coop_mat16x16<f16, A>";
const BM: &str = "coop_mat16x16<f16, B>";
const CM: &str = "coop_mat16x16<f32, C>";

/// c[M up to 64][N] = x w^T: a workgroup owns 4 x 4 tiles. x is read row by
/// row; w read column by column with stride K is already the right operand.
fn gemm_tiles() -> String {
    let mut s = String::from(
        r#"
@compute @workgroup_size(SG, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>) {
  let n0 = wg.x * 64u;
  let m0 = wg.y * 64u;
  let kk = U.K;
  let nn = U.N;
  let xb = U.o_x * 2u;
  let wb = U.o_w * 2u;
"#,
    );
    s += &grid4(|r, c| format!("  var acc_{r}_{c}: {CM};\n"));
    s += "  for (var k = 0u; k < kk; k += 16u) {\n";
    s += &each(4, |r| format!("    let ia{r} = xb + (m0 + {}u) * kk + k;\n    let a{r} = coopLoadT<{AM}>(&@x@[ia{r}], kk);\n", 16 * r));
    s += &each(4, |c| format!("    let ib{c} = wb + (n0 + {}u) * kk + k;\n    let b{c} = coopLoad<{BM}>(&@w@[ib{c}], kk);\n", 16 * c));
    s += &grid4(|r, c| format!("    acc_{r}_{c} = coopMultiplyAdd(a{r}, b{c}, acc_{r}_{c});\n"));
    s += "    workgroupBarrier();\n  }\n";
    s += &grid4(|r, c| format!("  let io_{r}_{c} = U.o_c + (m0 + {}u) * nn + n0 + {}u;\n  coopStoreT(acc_{r}_{c}, &@c@[io_{r}_{c}], nn);\n", 16 * r, 16 * c));
    s + "}\n"
}
fn gemm_tiles_grid(v: &[u32], _: (u32, u32)) -> (u32, u32) {
    (v[1] / 64, v[0].div_ceil(64))
}

/// What gemm_bf16 does with a finished product, two columns to a thread.
const GEMM_END: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let pair = index(g);
    if pair * 2u >= U.M * U.N { return; }
    let at = pair * 2u;
    let n = at % U.N;
    let v = vec2<f32>(c_f(at) + bias_f(n), c_f(at + 1u) + bias_f(n + 1u));
    if U.mode == 0u {
        y_su(pair, pack2(v.x, v.y));
    } else if U.mode == 1u {
        y_su(pair, pack2(gelu(v.x), gelu(v.y)));
    } else if U.mode == 2u {
        y_sf(at, y_f(at) + gamma_f(n) * v.x);
        y_sf(at + 1u, y_f(at + 1u) + gamma_f(n + 1u) * v.y);
    } else {
        y_sf(at, v.x);
        y_sf(at + 1u, v.y);
    }
}
"#;
fn gemm_end_grid(v: &[u32], _: (u32, u32)) -> (u32, u32) {
    fold((v[0] * v[1] / 2).div_ceil(256))
}

/// Attention on tensor cores, 16 queries to a workgroup, keys 64 at a time:
///   scores = Q K^T on tensor cores, stored to shared memory;
///   each query's two threads turn their half of its 64 scores into weights
///   (rounded to bf16, as the CUDA kernel has them) and keep its running
///   maximum and sum;
///   the output so far goes through the same shared memory, where a query's
///   row is rescaled when its maximum rose;
///   output += weights V on tensor cores.
/// How fast it runs is set by how much shared memory a workgroup holds
/// (dvlt-vk measured: twice the memory, twice the time), hence 16 queries
/// and one array doing two jobs.
fn attn_tiles() -> String {
    let mut s = String::from(
        r#"
var<workgroup> wa: array<vec4<f32>, 256>;    // 16 queries x 64: scores, then the output so far
var<workgroup> wpb: array<vec4<f16>, 256>;   // 16 queries x 64 keys: weights
var<workgroup> wmax: array<f32, 32>;         // each thread's half of a maximum
var<workgroup> wsum: array<f32, 32>;         // and of a sum

fn bf4(x: vec4<f32>) -> vec4<f32> {
    let v = bitcast<vec4<u32>>(x);
    return bitcast<vec4<f32>>((v + vec4<u32>(0x7fffu) + ((v >> vec4<u32>(16u)) & vec4<u32>(1u))) & vec4<u32>(0xffff0000u));
}

@compute @workgroup_size(SG, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let y = wg.y;
  let i0 = U.q0 + wg.x * 16u;
  let qb = U.o_Q * 2u + (y * U.Tq + i0) * 64u;
  let kb = U.o_Kk * 2u + y * U.Tk * 64u;
  let vb = U.o_Vt * 2u + y * 64u * U.Tkp;
  let tkp = U.Tkp;
  let mine = li < 32u;
  let qi = li & 15u;                                        // this thread's query,
  let half = (li >> 4u) & 1u;                               // and which half of its row
  let row = qi * 16u + half * 8u;                           // in vec4s
  let j0 = half * 32u;
  let lane = vec4<u32>(0u, 1u, 2u, 3u);
  var top = -1e30;
  var sum = 0.0;
"#,
    );
    s += &each(4, |c| format!("  var o_{c}: {CM};\n  let at_{c} = {}u;\n", 4 * c));
    s += "  for (var k0 = 0u; k0 < U.Tk; k0 += 64u) {\n    let kt = min(64u, U.Tk - k0);\n";
    s += &each(4, |c| format!("    var s_{c}: {CM};\n"));
    // The 64 numbers of a head and the 64 keys of a block are four tiles
    // each way, written out: no loop of tile operations without a barrier.
    s += &each(4, |d| {
        format!("    let ia{d} = qb + {}u;\n    let a{d} = coopLoadT<{AM}>(&@Q@[ia{d}], 64u);\n", 16 * d)
            + &each(4, |c| format!("    let ib{c}_{d} = kb + (k0 + {}u) * 64u + {}u;\n    let b{c}_{d} = coopLoad<{BM}>(&@Kk@[ib{c}_{d}], 64u);\n    s_{c} = coopMultiplyAdd(a{d}, b{c}_{d}, s_{c});\n", 16 * c, 16 * d))
    });
    s += &each(4, |c| format!("    coopStoreT(s_{c}, &wa[at_{c}], 16u);\n"));
    s += "    workgroupBarrier();\n";
    // This thread's 32 scores, read once. A key past the end of the sequence
    // scores as low as a number goes: it never wins the maximum and its
    // weight comes out as exactly zero.
    s += &each(8, |j| format!("    let x{j} = select(vec4<f32>(-1e30), wa[row + {j}u] * 0.125, vec4<u32>(j0 + {}u) + lane < vec4<u32>(kt));\n", 4 * j));
    s += "    if mine {\n      var m4 = x0;\n";
    s += &each(7, |j| format!("      m4 = max(m4, x{});\n", j + 1));
    s += r#"      wmax[li] = max(max(m4.x, m4.y), max(m4.z, m4.w));
    }
    workgroupBarrier();
    var f = 1.0;
    if mine {
      let best = max(wmax[qi], wmax[qi + 16u]);
      if top < best {
        f = exp(top - best);
        sum *= f;
        top = best;
      }
      var part = 0.0;
"#;
    // Below 2^-14 a half moves in steps of 2^-24: round to one here, so the
    // conversion never has to choose.
    s += &each(8, |j| {
        format!(
            "      let r{j} = bf4(exp(x{j} - vec4<f32>(top)));\n      part += r{j}.x + r{j}.y + r{j}.z + r{j}.w;\n      wpb[row + {j}u] = vec4<f16>(select(r{j}, round(r{j} * 16777216.0) * 5.9604644775390625e-8, r{j} < vec4<f32>(6.103515625e-5)));\n"
        )
    });
    s += "      wsum[li] = part;\n    }\n    workgroupBarrier();\n";
    s += &each(4, |c| format!("    coopStoreT(o_{c}, &wa[at_{c}], 16u);\n"));
    s += r#"    workgroupBarrier();
    if mine {
      sum += wsum[qi] + wsum[qi + 16u];
      if f != 1.0 {
        for (var d = 0u; d < 8u; d += 1u) { wa[row + d] *= f; }
      }
    }
    workgroupBarrier();
"#;
    s += &each(4, |c| format!("    o_{c} = coopLoadT<{CM}>(&wa[at_{c}], 16u);\n"));
    s += &each(4, |j| {
        format!("    let ip{j} = {}u;\n    let p{j} = coopLoadT<{AM}>(&wpb[ip{j}], 16u);\n", 4 * j)
            + &each(4, |c| format!("    let iv{c}_{j} = vb + {}u * tkp + k0 + {}u;\n    let v{c}_{j} = coopLoad<{BM}>(&@Vt@[iv{c}_{j}], tkp);\n    o_{c} = coopMultiplyAdd(p{j}, v{c}_{j}, o_{c});\n", 16 * c, 16 * j))
    });
    s += "    workgroupBarrier();\n  }\n";
    s += &each(4, |c| format!("  coopStoreT(o_{c}, &wa[at_{c}], 16u);\n"));
    s += r#"  workgroupBarrier();
  if mine && i0 + qi < U.q0 + U.nq {
    let ob = ((y / U.H * U.Tq + i0 + qi) * (U.H * 64u) + (y % U.H) * 64u + half * 32u) / 2u;
    for (var d = 0u; d < 8u; d += 1u) {
      let v = wa[row + d] / sum;
      y_su(ob + 2u * d, pack2(v.x, v.y));
      y_su(ob + 2u * d + 1u, pack2(v.z, v.w));
    }
  }
}
"#;
    s
}
fn attn_tiles_grid(v: &[u32], cuda: (u32, u32)) -> (u32, u32) {
    (v[5].div_ceil(16), cuda.1)
}

/// 16-bit numbers on the card from bf16 to the card's own form, in place.
/// Only the tensor-core build of the shaders has another form.
const HALVES: &str = r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let word = index(g);
    if word * 2u >= U.n { return; }
    let w = y_u(word);
    var hi = w & 0xffff0000u;
    if word * 2u + 1u < U.n { hi = f2h(bitcast<f32>(hi)) << 16u; }
    y_su(word, f2h(bitcast<f32>(w << 16u)) | hi);
}
"#;

pub static KERNELS: &[Kernel] = &[
    Kernel {
        name: "gemm_bf16",
        ptrs: &[("x", false), ("w", false), ("bias", false), ("gamma", false), ("y", true)],
        vals: &["M", "N", "K", "mode"],
        stages: &[Stage { src: || gemm(true), grid: tile }],
    },
    Kernel {
        name: "gemm_f32",
        ptrs: &[("x", false), ("w", false), ("bias", false), ("gamma", false), ("y", true)],
        vals: &["M", "N", "K", "mode"],
        stages: &[Stage { src: || gemm(false), grid: tile }],
    },
    Kernel {
        name: "attn_bf16",
        ptrs: &[("Q", false), ("Kk", false), ("Vt", false), ("y", true)],
        vals: &["Tq", "Tk", "Tkp", "H", "q0", "nq"],
        stages: &[Stage { src: || ATTN.into(), grid: attn_grid }],
    },
    Kernel {
        name: "split_qkv",
        ptrs: &[("qkv", false), ("Q", true), ("Kk", true), ("Vt", true), ("qw", false), ("qb", false), ("kw", false), ("kb", false), ("rsin", false), ("rcos", false)],
        vals: &["nb", "Tl", "T", "Tp", "H", "prefix", "t0"],
        stages: &[Stage { src: || SPLIT_QK.into(), grid: elem }, Stage { src: || SPLIT_V.into(), grid: split_v_grid }],
    },
    Kernel {
        name: "layernorm",
        ptrs: &[("x", false), ("w", false), ("b", false), ("y", true)],
        vals: &["M", "D", "wide"],
        stages: &[Stage { src: || LAYERNORM.into(), grid: rows }],
    },
    Kernel {
        name: "tok_copy",
        ptrs: &[("x", false), ("y", true)],
        vals: &["nb", "nt", "D", "Ts", "os", "Td", "od", "Dd", "d0"],
        stages: &[Stage { src: || TOK_COPY.into(), grid: elem }],
    },
    Kernel { name: "unfold16", ptrs: &[("x", false), ("y", true)], vals: &["F", "Hh", "Ww"], stages: &[Stage { src: || UNFOLD16.into(), grid: elem }] },
    Kernel {
        name: "enc_tokens",
        ptrs: &[("patches", false), ("prefix", false), ("y", true)],
        vals: &["F", "P", "np", "D"],
        stages: &[Stage { src: || ENC_TOKENS.into(), grid: elem }],
    },
    Kernel { name: "tok_rmse", ptrs: &[("a", false), ("b", false), ("y", true)], vals: &["M", "D"], stages: &[Stage { src: || TOK_RMSE.into(), grid: rows }] },
    Kernel { name: "attn_f32", ptrs: &[("x", false), ("y", true)], vals: &["N", "H", "dh", "q0"], stages: &[Stage { src: || ATTN_F32.into(), grid: attn_f32_grid }] },
    Kernel { name: "axpy", ptrs: &[("x", false), ("y", true)], vals: &["a:f", "n", "nx"], stages: &[Stage { src: || AXPY.into(), grid: elem }] },
    Kernel { name: "im2col3", ptrs: &[("x", false), ("y", true)], vals: &["h", "w", "C", "stride", "relu"], stages: &[Stage { src: || IM2COL3.into(), grid: elem }] },
    Kernel { name: "depth_to_space", ptrs: &[("x", false), ("y", true)], vals: &["h", "w", "s", "C"], stages: &[Stage { src: || DEPTH_TO_SPACE.into(), grid: elem }] },
    Kernel { name: "bilinear_ac", ptrs: &[("x", false), ("y", true)], vals: &["h", "w", "oh", "ow", "C"], stages: &[Stage { src: || BILINEAR_AC.into(), grid: elem }] },
    Kernel { name: "shuffle_exp", ptrs: &[("x", false), ("y", true)], vals: &["h", "w", "s"], stages: &[Stage { src: || SHUFFLE_EXP.into(), grid: elem }] },
    Kernel { name: "halves", ptrs: &[("y", true)], vals: &["n"], stages: &[Stage { src: || HALVES.into(), grid: elem }] },
    Kernel { name: "gemm_tiles", ptrs: &[("x:h", false), ("w:h", false), ("c:f", true)], vals: &["M", "N", "K"], stages: &[Stage { src: gemm_tiles, grid: gemm_tiles_grid }] },
    Kernel {
        name: "gemm_end",
        ptrs: &[("c", false), ("bias", false), ("gamma", false), ("y", true)],
        vals: &["M", "N", "mode"],
        stages: &[Stage { src: || GEMM_END.into(), grid: gemm_end_grid }],
    },
    Kernel {
        name: "attn_tiles",
        ptrs: &[("Q:h", false), ("Kk:h", false), ("Vt:h", false), ("y", true)],
        vals: &["Tq", "Tk", "Tkp", "H", "q0", "nq"],
        stages: &[Stage { src: attn_tiles, grid: attn_tiles_grid }],
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(name: &str) -> &'static Kernel {
        KERNELS.iter().find(|k| k.name == name).unwrap()
    }

    #[test]
    fn pointers_into_one_buffer_share_one_binding_and_it_is_writable_if_any_writes() {
        // layernorm in place: x and y the same buffer, w and b another.
        let h = header(kernel("layernorm"), &[0, 1, 1, 0, 255, 255, 255, 255, 255, 255], &[true, false]);
        assert!(h.contains("@binding(1) var<storage, read_write> s0: array<u32>;") && h.contains("@binding(2) var<storage, read> s1: array<u32>;"));
        assert!(!h.contains("@binding(3)"));
        assert!(h.contains("fn x_f(i: u32) -> f32 { return bitcast<f32>(s0[U.o_x + i]); }") && h.contains("fn y_sf(i: u32, v: f32) { s0[U.o_y + i] = bitcast<u32>(v); }"));
        assert!(h.contains("struct Params { o_x: u32, o_w: u32, o_b: u32, o_y: u32, M: u32, D: u32, wide: u32, cx: u32, cy: u32, wx: u32 }"));
    }

    #[test]
    fn a_null_pointer_reads_as_zeros_and_takes_no_binding() {
        let h = header(kernel("gemm_f32"), &[0, 1, 255, 255, 2, 255, 255, 255, 255, 255], &[false, false, true]);
        assert!(h.contains("const gamma_on = false;") && h.contains("fn bias_f(i: u32) -> f32 { return 0.0; }") && h.contains("const x_on = true;"));
        assert!(h.contains("@binding(3) var<storage, read_write> s2") && !h.contains("@binding(4)"));
    }

    #[test]
    fn every_kernel_fits_the_parameter_block_and_names_each_pointer_once() {
        for k in KERNELS {
            // 24 words: the offsets, the numbers, and the three the header adds.
            assert!(k.ptrs.len() <= 10 && k.ptrs.len() + k.vals.len() + 3 <= 24, "{}", k.name);
            let mut names: Vec<&str> = k.ptrs.iter().map(|p| ptr(p.0).0).chain(k.vals.iter().map(|v| v.trim_end_matches(":f"))).collect();
            names.sort_unstable();
            let n = names.len();
            names.dedup();
            assert_eq!(names.len(), n, "{}: a name is used twice", k.name);
        }
    }

    #[test]
    fn long_rows_of_workgroups_fold_under_the_dispatch_limit() {
        assert_eq!(fold(10), (10, 1));
        assert_eq!(fold(FOLD), (FOLD, 1));
        assert_eq!(fold(FOLD + 1), (FOLD, 2));
        // 173 photos of 512 x 336 into patches: 349,000 blocks of 256.
        let (x, y) = fold(349_056);
        assert!(x <= 65535 && y <= 65535 && x * y >= 349_056);
    }
}
