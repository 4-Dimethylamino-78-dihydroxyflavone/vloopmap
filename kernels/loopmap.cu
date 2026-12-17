// Every GPU kernel of vloopmap, in one file. nvcc compiles it to a fatbin that
// the executable embeds and loads through the CUDA driver API (src/cuda.rs).
// No cuBLAS, no CUTLASS, no CUDA runtime: only the tensor-core instruction
// (mma.sync) and plain CUDA C.
//
// Numerics: the two transformers multiply bf16 operands on tensor cores and
// add up in fp32, as the reference does under bf16 autocast. Where the
// reference rounds a result to bf16 that nothing needs as a bf16 operand
// (what goes back into the fp32 stream, what a LayerNorm or the rotary
// embedding takes next), this file keeps the fp32 sum: the same operands,
// fewer roundings, closer to the model in exact arithmetic.
// The heads are fp32 throughout.
// Layouts are row-major. "bf16" is the 16 high bits of an IEEE float.

#include <stdint.h>

typedef uint16_t bf16;
typedef uint32_t u32;

__device__ __forceinline__ float bf2f(bf16 h) { return __uint_as_float(((u32)h) << 16); }

// Round to nearest, ties to even: what a cast to bfloat16 does.
__device__ __forceinline__ bf16 f2bf(float f) {
    u32 u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (bf16)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (bf16)(u >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ u32 pack2(float a, float b) { return (u32)f2bf(a) | ((u32)f2bf(b) << 16); }
__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

// One tensor-core step: C[16x8] += A[16x16] * B[16x8], bf16 operands, fp32 sums.
// Lane l = 4*g + t holds: A: rows g and g+8, columns 2t,2t+1 and 2t+8,2t+9;
// B: column g, rows 2t,2t+1 and 2t+8,2t+9; C: rows g and g+8, columns 2t,2t+1.
__device__ __forceinline__ void mma(float* c, const u32* a, const u32* b) {
    float d0, d1, d2, d3;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    c[0] = d0; c[1] = d1; c[2] = d2; c[3] = d3;
}

// ---------------------------------------------------------------------------
// Y = X W^T + bias on tensor cores. X [M,K] bf16, W [N,K] bf16, bias fp32 or
// null. N must be a multiple of 128, K of 32; M is free.
//   mode 0: out bf16 [M,N] = round(acc + bias)
//   mode 1: out bf16 [M,N] = round(gelu(acc + bias))
//   mode 2: out fp32 [M,N] += gamma[n] * (acc + bias)
//   mode 3: out fp32 [M,N] = acc + bias
// A block of 4 warps owns a 64 x 128 tile; each warp a 32 x 64 quarter.
// ---------------------------------------------------------------------------
#define GBM 64
#define GBN 128
#define GKS 32
extern "C" __global__ void gemm_bf16(const bf16* X, const bf16* W, const float* bias, const float* gamma,
                                     void* out, int M, int N, int K, int mode) {
    __shared__ uint4 sx[GBM * GKS / 8];
    __shared__ uint4 sw[GBN * GKS / 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.y * GBM, n0 = blockIdx.x * GBN;
    const int wm = (warp & 1) * 32, wn = (warp >> 1) * 64;
    float acc[2][8][4];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 8; j++) for (int e = 0; e < 4; e++) acc[i][j][e] = 0.0f;
    const u32* sx32 = (const u32*)sx;
    const u32* sw32 = (const u32*)sw;

    for (int k0 = 0; k0 < K; k0 += GKS) {
        for (int i = tid; i < GBM * 4; i += 128) {
            int r = i >> 2, c = i & 3, m = m0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m < M) v = ((const uint4*)(X + (size_t)m * K + k0))[c];
            sx[i] = v;
        }
        for (int i = tid; i < GBN * 4; i += 128) {
            int r = i >> 2, c = i & 3;
            sw[i] = ((const uint4*)(W + (size_t)(n0 + r) * K + k0))[c];
        }
        __syncthreads();
        for (int kc = 0; kc < 2; kc++) {
            u32 a[2][4], b[8][2];
            for (int mt = 0; mt < 2; mt++) {
                int r = wm + mt * 16 + g;
                a[mt][0] = sx32[r * 16 + kc * 8 + t];
                a[mt][1] = sx32[(r + 8) * 16 + kc * 8 + t];
                a[mt][2] = sx32[r * 16 + kc * 8 + 4 + t];
                a[mt][3] = sx32[(r + 8) * 16 + kc * 8 + 4 + t];
            }
            for (int nt = 0; nt < 8; nt++) {
                int r = wn + nt * 8 + g;
                b[nt][0] = sw32[r * 16 + kc * 8 + t];
                b[nt][1] = sw32[r * 16 + kc * 8 + 4 + t];
            }
            for (int mt = 0; mt < 2; mt++)
                for (int nt = 0; nt < 8; nt++) mma(acc[mt][nt], a[mt], b[nt]);
        }
        __syncthreads();
    }

    for (int mt = 0; mt < 2; mt++) {
        for (int half = 0; half < 2; half++) {
            int m = m0 + wm + mt * 16 + g + half * 8;
            if (m >= M) continue;
            for (int nt = 0; nt < 8; nt++) {
                int n = n0 + wn + nt * 8 + 2 * t;
                float v0 = acc[mt][nt][half * 2], v1 = acc[mt][nt][half * 2 + 1];
                if (bias) { v0 += bias[n]; v1 += bias[n + 1]; }
                size_t at = (size_t)m * N + n;
                if (mode == 0) {
                    ((u32*)out)[at >> 1] = pack2(v0, v1);
                } else if (mode == 1) {
                    ((u32*)out)[at >> 1] = pack2(gelu(v0), gelu(v1));
                } else if (mode == 2) {
                    float* o = (float*)out + at;
                    o[0] += gamma[n] * v0;
                    o[1] += gamma[n + 1] * v1;
                } else {
                    float* o = (float*)out + at;
                    o[0] = v0;
                    o[1] = v1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Attention with 64-wide heads, flash style: nothing of size queries x keys
// is ever written. Per (batch, head) row y of the grid:
//   Q  [y][Tq][64], K [y][Tk][64], Vt [y][64][Tkp] (V transposed, Tkp = Tk
//   rounded up to 64), out bf16 [batch*Tq][H*64].
// Queries q0 .. q0+nq of every row are done by this launch. A block of 4
// warps takes 64 queries; each warp keeps 16 of them in registers and walks
// the keys 64 at a time.
// ---------------------------------------------------------------------------
extern "C" __global__ void attn_bf16(const bf16* Q, const bf16* Kk, const bf16* Vt, bf16* out,
                                     int Tq, int Tk, int Tkp, int H, int q0, int nq) {
    __shared__ uint4 sk[64 * 8];   // [key][dim]
    __shared__ uint4 sv[64 * 8];   // [dim][key]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int y = blockIdx.y;
    const int i0 = q0 + blockIdx.x * 64 + warp * 16;
    const int iend = q0 + nq;
    const u32* sk32 = (const u32*)sk;
    const u32* sv32 = (const u32*)sv;
    const u32* Q32 = (const u32*)Q;

    u32 qa[4][4];
    for (int kc = 0; kc < 4; kc++) {
        for (int e = 0; e < 4; e++) {
            int i = i0 + g + (e & 1) * 8;
            int col = kc * 8 + (e >> 1) * 4 + t;
            qa[kc][e] = (i < iend) ? Q32[((size_t)y * Tq + i) * 32 + col] : 0u;
        }
    }
    float o[8][4];
    for (int j = 0; j < 8; j++) for (int e = 0; e < 4; e++) o[j][e] = 0.0f;
    float mx[2] = {-1e30f, -1e30f}, ls[2] = {0.0f, 0.0f};

    for (int j0 = 0; j0 < Tk; j0 += 64) {
        for (int i = tid; i < 64 * 8; i += 128) {
            int r = i >> 3, c = i & 7, j = j0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j < Tk) v = ((const uint4*)(Kk + ((size_t)y * Tk + j) * 64))[c];
            sk[i] = v;
            sv[i] = ((const uint4*)(Vt + ((size_t)y * 64 + r) * Tkp + j0))[c];
        }
        __syncthreads();
        if (j0 + 64 > Tk) {   // the padding of Vt is not ours: zero it
            bf16* sv16 = (bf16*)sv;
            for (int i = tid; i < 64 * 64; i += 128)
                if (j0 + (i & 63) >= Tk) sv16[i] = 0;
            __syncthreads();
        }

        float s[8][4];
        for (int nt = 0; nt < 8; nt++) {
            for (int e = 0; e < 4; e++) s[nt][e] = 0.0f;
            int r = nt * 8 + g;
            for (int kc = 0; kc < 4; kc++) {
                u32 b[2] = { sk32[r * 32 + kc * 8 + t], sk32[r * 32 + kc * 8 + 4 + t] };
                mma(s[nt], qa[kc], b);
            }
        }
        float bm[2] = {-1e30f, -1e30f};
        for (int nt = 0; nt < 8; nt++) {
            for (int e = 0; e < 4; e++) {
                int j = j0 + nt * 8 + 2 * t + (e & 1);
                float v = (j < Tk) ? s[nt][e] * 0.125f : -1e30f;
                s[nt][e] = v;
                bm[e >> 1] = fmaxf(bm[e >> 1], v);
            }
        }
        for (int h = 0; h < 2; h++) {
            bm[h] = fmaxf(bm[h], __shfl_xor_sync(0xffffffffu, bm[h], 1));
            bm[h] = fmaxf(bm[h], __shfl_xor_sync(0xffffffffu, bm[h], 2));
        }
        float bs[2] = {0.0f, 0.0f};
        for (int h = 0; h < 2; h++) {
            float mnew = fmaxf(mx[h], bm[h]);
            float alpha = expf(mx[h] - mnew);
            mx[h] = mnew;
            ls[h] *= alpha;
            for (int dt = 0; dt < 8; dt++) { o[dt][h * 2] *= alpha; o[dt][h * 2 + 1] *= alpha; }
            for (int nt = 0; nt < 8; nt++) {
                for (int e = 0; e < 2; e++) {
                    // round the weight here so the sum and the product see the same value
                    float p = rbf(expf(s[nt][h * 2 + e] - mnew));
                    s[nt][h * 2 + e] = p;
                    bs[h] += p;
                }
            }
        }
        for (int h = 0; h < 2; h++) {
            bs[h] += __shfl_xor_sync(0xffffffffu, bs[h], 1);
            bs[h] += __shfl_xor_sync(0xffffffffu, bs[h], 2);
            ls[h] += bs[h];
        }
        // The sums of two neighbouring key tiles are, lane for lane, one A operand.
        for (int kc = 0; kc < 4; kc++) {
            u32 a[4] = { pack2(s[2 * kc][0], s[2 * kc][1]), pack2(s[2 * kc][2], s[2 * kc][3]),
                         pack2(s[2 * kc + 1][0], s[2 * kc + 1][1]), pack2(s[2 * kc + 1][2], s[2 * kc + 1][3]) };
            for (int dt = 0; dt < 8; dt++) {
                int r = dt * 8 + g;
                u32 b[2] = { sv32[r * 32 + kc * 8 + t], sv32[r * 32 + kc * 8 + 4 + t] };
                mma(o[dt], a, b);
            }
        }
        __syncthreads();
    }

    const int bidx = y / H, h = y % H;
    for (int half = 0; half < 2; half++) {
        int i = i0 + g + half * 8;
        if (i >= iend) continue;
        float inv = 1.0f / ls[half];
        u32* row = (u32*)(out + ((size_t)bidx * Tq + i) * (size_t)(H * 64) + h * 64);
        for (int dt = 0; dt < 8; dt++)
            row[dt * 4 + t] = pack2(o[dt][half * 2] * inv, o[dt][half * 2 + 1] * inv);
    }
}

// ---------------------------------------------------------------------------
// qkv fp32 [nb*Tl][3][H][64] -> bf16 Q, K [nb*H][T][64] and Vt [nb*H][64][Tp],
// written at tokens t0 .. t0+Tl of each sequence.
// Optional 64-wide LayerNorm on q and k (qw null = none) and optional 2-D
// rotary embedding of tokens >= prefix (rsin null = none), both in fp32, then
// one rounding to bf16. One thread per (token, head).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ln64(float* x, const float* w, const float* b) {
    float mean = 0.0f;
    for (int d = 0; d < 64; d++) mean += x[d];
    mean *= (1.0f / 64.0f);
    float var = 0.0f;
    for (int d = 0; d < 64; d++) { float c = x[d] - mean; var += c * c; }
    float inv = 1.0f / sqrtf(var * (1.0f / 64.0f) + 1e-5f);
    for (int d = 0; d < 64; d++) x[d] = (x[d] - mean) * inv * w[d] + b[d];
}
extern "C" __global__ void split_qkv(const float* qkv, bf16* Q, bf16* Kk, bf16* Vt,
                                     const float* qw, const float* qb, const float* kw, const float* kb,
                                     const float* rsin, const float* rcos,
                                     int nb, int Tl, int T, int Tp, int H, int prefix, int t0) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)nb * Tl * H) return;
    int h = (int)(idx % H);
    size_t m = idx / H;
    int tok = t0 + (int)(m % Tl);
    size_t y = (m / Tl) * H + h;
    const float* src = qkv + m * (size_t)(3 * H * 64) + h * 64;
    float q[64], k[64];
    for (int d = 0; d < 64; d++) { q[d] = src[d]; k[d] = src[H * 64 + d]; }
    if (qw) { ln64(q, qw, qb); ln64(k, kw, kb); }
    bf16* qo = Q + (y * T + tok) * 64;
    bf16* ko = Kk + (y * T + tok) * 64;
    if (rsin && tok >= prefix) {
        const float* sn = rsin + (size_t)(tok - prefix) * 64;
        const float* cs = rcos + (size_t)(tok - prefix) * 64;
        for (int d = 0; d < 32; d++) {
            float q0 = q[d], q1 = q[d + 32], k0 = k[d], k1 = k[d + 32];
            qo[d] = f2bf(q0 * cs[d] - q1 * sn[d]);
            qo[d + 32] = f2bf(q1 * cs[d + 32] + q0 * sn[d + 32]);
            ko[d] = f2bf(k0 * cs[d] - k1 * sn[d]);
            ko[d + 32] = f2bf(k1 * cs[d + 32] + k0 * sn[d + 32]);
        }
    } else {
        for (int d = 0; d < 64; d++) { qo[d] = f2bf(q[d]); ko[d] = f2bf(k[d]); }
    }
    for (int d = 0; d < 64; d++) Vt[(y * 64 + d) * Tp + tok] = f2bf(src[2 * H * 64 + d]);
}

// LayerNorm over rows of D fp32 (eps 1e-5), written as bf16 or as fp32. One warp per row.
extern "C" __global__ void layernorm(const float* x, const float* w, const float* b, void* y,
                                     int M, int D, int out_f32) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= M) return;
    const float* xr = x + (size_t)row * D;
    float s = 0.0f;
    for (int d = lane; d < D; d += 32) s += xr[d];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    float mean = s / (float)D;
    float v = 0.0f;
    for (int d = lane; d < D; d += 32) { float c = xr[d] - mean; v += c * c; }
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    float inv = 1.0f / sqrtf(v / (float)D + 1e-5f);
    for (int d = lane; d < D; d += 32) {
        float r = (xr[d] - mean) * inv * w[d] + b[d];
        if (out_f32) ((float*)y)[(size_t)row * D + d] = r;
        else ((bf16*)y)[(size_t)row * D + d] = f2bf(r);
    }
}

// ---------------------------------------------------------------------------
// Token plumbing. Copies nt tokens of nb frames between two [frame][token][D]
// layouts: src tokens os.., frame stride Ts, width D; dst tokens od.., frame
// stride Td, width Dd, written at column d0.
// ---------------------------------------------------------------------------
extern "C" __global__ void tok_copy(const float* src, float* dst, int nb, int nt, int D,
                                    int Ts, int os, int Td, int od, int Dd, int d0) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)nb * nt * D) return;
    int d = (int)(idx % D);
    size_t r = idx / D;
    int tk = (int)(r % nt);
    size_t b = r / nt;
    dst[(b * Td + od + tk) * (size_t)Dd + d0 + d] = src[(b * Ts + os + tk) * (size_t)D + d];
}

// Images [F][3][H][W] in 0..1 -> normalised 16x16 patches, bf16 [F*ph*pw][768].
extern "C" __global__ void unfold16(const float* img, bf16* out, int F, int Hh, int Ww) {
    const float mean[3] = {0.485f, 0.456f, 0.406f}, sd[3] = {0.229f, 0.224f, 0.225f};
    int ph = Hh / 16, pw = Ww / 16;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)F * ph * pw * 768) return;
    int e = (int)(idx % 768);
    size_t p = idx / 768;
    int px = (int)(p % pw), py = (int)((p / pw) % ph);
    size_t f = p / ((size_t)ph * pw);
    int c = e / 256, ky = (e / 16) % 16, kx = e % 16;
    float v = img[((f * 3 + c) * Hh + py * 16 + ky) * (size_t)Ww + px * 16 + kx];
    out[idx] = f2bf((v - mean[c]) / sd[c]);
}

// Encoder input: [F][np + P][D] fp32 = np prefix tokens (the same for every frame), then the patch embeddings.
extern "C" __global__ void enc_tokens(const bf16* patches, const float* prefix, float* out, int F, int P, int np, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int T = np + P;
    if (idx >= (size_t)F * T * D) return;
    int d = (int)(idx % D);
    size_t r = idx / D;
    int tk = (int)(r % T);
    size_t f = r / T;
    out[idx] = tk < np ? prefix[(size_t)tk * D + d] : bf2f(patches[(f * P + (tk - np)) * (size_t)D + d]);
}

// Per token: sqrt(mean over D of (a - b)^2). The stopping rule's raw material.
extern "C" __global__ void tok_rmse(const float* a, const float* b, float* out, int M, int D) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= M) return;
    const float* ar = a + (size_t)row * D;
    const float* br = b + (size_t)row * D;
    float s = 0.0f;
    for (int d = lane; d < D; d += 32) { float c = ar[d] - br[d]; s += c * c; }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) out[row] = sqrtf(s / (float)D);
}

// ---------------------------------------------------------------------------
// The fp32 side (token fusion, camera head, depth head).
// Y = X W^T + bias, plain fp32. X [M,K], W [N,K]; any sizes.
//   mode 0: out = acc + bias      mode 1: out = gelu(acc + bias)
//   mode 2: out += gamma[n] * (acc + bias)   (gamma null = 1)
// 256 threads own a 64 x 64 tile, 4 x 4 outputs each.
// ---------------------------------------------------------------------------
extern "C" __global__ void gemm_f32(const float* X, const float* W, const float* bias, const float* gamma,
                                    float* out, int M, int N, int K, int mode) {
    __shared__ float sa[64][16];
    __shared__ float sb[64][16];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = tid; i < 64 * 16; i += 256) {
            int r = i >> 4, c = i & 15, k = k0 + c;
            sa[r][c] = (m0 + r < M && k < K) ? X[(size_t)(m0 + r) * K + k] : 0.0f;
            sb[r][c] = (n0 + r < N && k < K) ? W[(size_t)(n0 + r) * K + k] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < 16; k++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++) { a[i] = sa[ty * 4 + i][k]; b[i] = sb[tx * 4 + i][k]; }
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++) {
        int m = m0 + ty * 4 + i;
        if (m >= M) continue;
        for (int j = 0; j < 4; j++) {
            int n = n0 + tx * 4 + j;
            if (n >= N) continue;
            float v = acc[i][j] + (bias ? bias[n] : 0.0f);
            float* o = out + (size_t)m * N + n;
            if (mode == 0) *o = v;
            else if (mode == 1) *o = gelu(v);
            else *o += (gamma ? gamma[n] : 1.0f) * v;
        }
    }
}

// fp32 attention for the camera head: qkv [N][3][H][dh], out [N][H*dh], dh <= 128.
// One block per (query, head); keys walked 128 at a time with a running softmax.
extern "C" __global__ void attn_f32(const float* qkv, float* out, int N, int H, int dh, int q0) {
    __shared__ float sq[128];
    __shared__ float sp[128];
    __shared__ float red[2];
    const int tid = threadIdx.x;
    const int i = q0 + blockIdx.x, h = blockIdx.y;
    const size_t stride = (size_t)3 * H * dh;
    const float scale = rsqrtf((float)dh);
    if (tid < dh) sq[tid] = qkv[(size_t)i * stride + h * dh + tid];
    __syncthreads();
    float o = 0.0f, mx = -1e30f, ls = 0.0f;
    for (int j0 = 0; j0 < N; j0 += 128) {
        int j = j0 + tid;
        float s = -1e30f;
        if (j < N) {
            const float* k = qkv + (size_t)j * stride + (size_t)(H + h) * dh;
            float a = 0.0f;
            for (int d = 0; d < dh; d++) a += sq[d] * k[d];
            s = a * scale;
        }
        sp[tid] = s;
        __syncthreads();
        if (tid == 0) {
            float m = mx;
            for (int e = 0; e < 128; e++) m = fmaxf(m, sp[e]);
            red[0] = m;
        }
        __syncthreads();
        float mnew = red[0];
        sp[tid] = expf(s - mnew);
        __syncthreads();
        if (tid == 0) {
            float a = 0.0f;
            for (int e = 0; e < 128; e++) a += sp[e];
            red[1] = a;
        }
        __syncthreads();
        float alpha = expf(mx - mnew);
        mx = mnew;
        ls = ls * alpha + red[1];
        o *= alpha;
        if (tid < dh) {
            int je = N - j0 < 128 ? N - j0 : 128;
            for (int e = 0; e < je; e++)
                o += sp[e] * qkv[(size_t)(j0 + e) * stride + (size_t)(2 * H + h) * dh + tid];
        }
        __syncthreads();
    }
    if (tid < dh) out[(size_t)i * H * dh + h * dh + tid] = o / ls;
}

// y += a * x, over n fp32; with nx < n, x repeats (a row added to every row).
extern "C" __global__ void axpy(const float* x, float* y, float a, int n, int nx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] += a * x[idx % nx];
}

// 3x3 patches of an image [h][w][C] (zero padding 1, given stride) as rows
// [oh*ow][9*C], column order (ky, kx, c); relu applied to the input on request.
extern "C" __global__ void im2col3(const float* src, float* dst, int h, int w, int C, int stride, int relu) {
    int oh = (h - 1) / stride + 1, ow = (w - 1) / stride + 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)oh * ow * 9 * C) return;
    int c = (int)(idx % C);
    size_t r = idx / C;
    int kk = (int)(r % 9);
    size_t p = r / 9;
    int ox = (int)(p % ow), oy = (int)(p / ow);
    int iy = oy * stride + kk / 3 - 1, ix = ox * stride + kk % 3 - 1;
    float v = 0.0f;
    if (iy >= 0 && iy < h && ix >= 0 && ix < w) v = src[((size_t)iy * w + ix) * C + c];
    dst[idx] = (relu && v < 0.0f) ? 0.0f : v;
}

// [h][w][s][s][C] -> [h*s][w*s][C]: the scatter half of a stride-s transposed convolution.
extern "C" __global__ void depth_to_space(const float* src, float* dst, int h, int w, int s, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)h * w * s * s * C) return;
    int c = (int)(idx % C);
    size_t r = idx / C;
    int ox = (int)(r % (w * s)), oy = (int)(r / (w * s));
    int x = ox / s, kx = ox % s, y = oy / s, ky = oy % s;
    dst[idx] = src[((((size_t)y * w + x) * s + ky) * s + kx) * C + c];
}

// Bilinear resize [h][w][C] -> [oh][ow][C], corners aligned.
extern "C" __global__ void bilinear_ac(const float* src, float* dst, int h, int w, int oh, int ow, int C) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)oh * ow * C) return;
    int c = (int)(idx % C);
    size_t r = idx / C;
    int ox = (int)(r % ow), oy = (int)(r / ow);
    float sy = oh > 1 ? (float)(h - 1) / (float)(oh - 1) : 0.0f;
    float sx = ow > 1 ? (float)(w - 1) / (float)(ow - 1) : 0.0f;
    float fy = sy * oy, fx = sx * ox;
    int y0 = (int)fy, x0 = (int)fx;
    int y1 = y0 + 1 < h ? y0 + 1 : h - 1, x1 = x0 + 1 < w ? x0 + 1 : w - 1;
    float wy = fy - y0, wx = fx - x0;
    const float* a = src + ((size_t)y0 * w + x0) * C + c;
    const float* b = src + ((size_t)y0 * w + x1) * C + c;
    const float* cc = src + ((size_t)y1 * w + x0) * C + c;
    const float* d = src + ((size_t)y1 * w + x1) * C + c;
    dst[idx] = (1.0f - wy) * ((1.0f - wx) * *a + wx * *b) + wy * ((1.0f - wx) * *cc + wx * *d);
}

// [h][w][s*s] logits -> depth [h*s][w*s] = exp(pixel shuffle).
extern "C" __global__ void shuffle_exp(const float* src, float* dst, int h, int w, int s) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= h * s * w * s) return;
    int ox = idx % (w * s), oy = idx / (w * s);
    dst[idx] = expf(src[((size_t)(oy / s) * w + ox / s) * (s * s) + (oy % s) * s + ox % s]);
}
