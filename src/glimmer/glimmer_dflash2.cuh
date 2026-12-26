#pragma once
// Ember Muse-Glimmer-1.5-30B EXL3 DFlash-2 Block-16 Speculative Drafter.
// Loads Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-*bpw directly (~1.35 GiB VRAM + 206 MiB pinned host RAM):
//   - 5 sliding-window GQA layers (H=6656, I=19968, 32Q/8KV, head_dim=128, window=2048, theta=500000)
//   - EXL3 weights (fc, q/k/v/o, gate/up/down) run through Ember's zero-SMEM EXL3 Tensor Core MMA
//   - Dynamic 2-tap grouped convolutions (kernel_size=2, group_size=16) + rank-256 selector projection
//     are quantized on load from F16/BF16 to tiled INT8 (DfQ8) for 2x lower VRAM & 2x faster MMA
//   - Rank-256 predecessor & successor codebooks stay in CUDA-mapped pinned host RAM (206 MiB, 0 VRAM)
//   - Raw un-normed target embed_tokens + shared target lm_head (with output_multiplier + softcap)

#include "../exl3/exl3_format.hpp"
#include "glimmer_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace ember::glimmer {

constexpr int   kDfB         = 16;
constexpr int   kDfLayers    = 5;
constexpr int   kDfH         = 6656;
constexpr int   kDfI         = 19968;
constexpr int   kDfHeads     = 32;
constexpr int   kDfKv        = 8;
constexpr int   kDfD         = 128;
constexpr int   kDfQDim      = kDfHeads * kDfD; // 4096
constexpr int   kDfKvDim     = kDfKv * kDfD;    // 1024
constexpr int   kDfTapDim    = 5 * kDfH;        // 33280
constexpr int   kDfGroups    = kDfH / 16;       // 416
constexpr int   kDfCoef      = 4 * kDfGroups;   // 1664
constexpr int   kDfWindow    = 2048;
constexpr int   kDfRing      = kDfWindow + 2 * kDfB; // window + a rejected block + slack (slot = pos % kDfRing)
constexpr int   kDfRank      = 256;
constexpr int   kDfTop       = 16;
constexpr int   kDfMask      = 201818;
constexpr int   kDfAttnSplit = 2;    // one wave of 128 CTAs
constexpr float kDfEps       = 1e-5f;
constexpr float kDfTheta     = 500000.0f;

// Tiled per-row INT8 matrix for the small F16/BF16 conv & selector projections
struct DfQ8 {
    const int8_t* w  = nullptr;
    const float*  sc = nullptr;
    int           N  = 0;
    int           K  = 0;
};

// Two int8 (low 16 bits) -> half2, exact: 1024 + (v ^ 0x80) is written straight into the mantissa, then -1152.
__device__ __forceinline__ uint32_t gl_df_i8x2_half2(uint32_t v, uint32_t sel) {
    const uint32_t u = __byte_perm(v ^ 0x80808080u, 0x64646464u, sel);
    constexpr uint32_t bias = 0xE480E480u; // -1152
    const half2 h = __hadd2(*reinterpret_cast<const half2*>(&u), *reinterpret_cast<const half2*>(&bias));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// y[16, N] = W_q8[N, K] @ x[16, K], x in gl_store_xrot layout. Weights are read once for all 16 rows.
// Grid: N / 16, 512 threads; each of the 16 warps owns 1/16 of the K-tile pairs.
__global__ __launch_bounds__(512)
void gl_df_q8_mma_kernel(DfQ8 W, const half* __restrict__ xh, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int pairs = W.K >> 5, per = (pairs + 15) / 16;
    const int p0 = warp * per, p1 = min(p0 + per, pairs);
    const uint2* w = reinterpret_cast<const uint2*>(W.w + ((size_t)blockIdx.x * pairs + p0) * 512) + lane;
    const uint4* x = reinterpret_cast<const uint4*>(xh + (size_t)group * W.K + p0 * 32) + tid4;
    const size_t x_hi = (size_t)W.K;  // 8 rows of K halves, in uint4
    float d[2][4] = {};
    #pragma unroll 4
    for (int p = p0; p < p1; ++p, w += 64, x += 4) {
        const uint2 wt[2] = {__ldg(w), __ldg(w + 32)};
        const uint4 xt[2] = {__ldg(x), __ldg(x + x_hi)};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t a0 = gl_df_i8x2_half2(wt[t].x, 0x4140u), a1 = gl_df_i8x2_half2(wt[t].x, 0x4342u);
            const uint32_t a2 = gl_df_i8x2_half2(wt[t].y, 0x4140u), a3 = gl_df_i8x2_half2(wt[t].y, 0x4342u);
            #pragma unroll
            for (int q = 0; q < 2; ++q)
                gl_mma_m16n8k16_f16(d[q][0], d[q][1], d[q][2], d[q][3], a0, a1, a2, a3,
                                    t ? xt[q].z : xt[q].x, t ? xt[q].w : xt[q].y);
        }
    }
    __shared__ float4 part[2][16][32];
    #pragma unroll
    for (int q = 0; q < 2; ++q) part[q][warp][lane] = make_float4(d[q][0], d[q][1], d[q][2], d[q][3]);
    __syncthreads();
    if (warp < 2) {
        float4 a = part[warp][0][lane];
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            const float4 b = part[warp][i][lane];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        const int r0 = blockIdx.x * 16 + group, r1 = r0 + 8, m = warp * 8 + tid4 * 2;
        const float s0 = W.sc[r0], s1 = W.sc[r1];
        y[(size_t)m       * W.N + r0] = a.x * s0;
        y[(size_t)(m + 1) * W.N + r0] = a.y * s0;
        y[(size_t)m       * W.N + r1] = a.z * s1;
        y[(size_t)(m + 1) * W.N + r1] = a.w * s1;
    }
}

// Raw un-normed target embedding for the anchor (row 0, host-mapped) + mask token (rows 1..15, VRAM copy).
// Matches MuseGlimmerTextNormedEmbedding comment: DFlash embeds WITHOUT weightless embed_norm!
// Grid: dim3(26, kDfB), 256 threads.
__global__ void gl_df_embed_kernel(
    const uint16_t* __restrict__ embd_mapped, const uint16_t* __restrict__ mask_emb,
    const int32_t* __restrict__ anchor, float* __restrict__ h) {
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    h[(size_t)r * kDfH + c] = gl_bf16(r ? mask_emb[c] : embd_mapped[(size_t)(*anchor) * kDfH + c]);
}

// Dynamic 2-tap grouped conv (kernel=2, group=16) on 4 columns of one row: cur = x[r], prev = x[r - 1] (0 for r = 0).
__device__ __forceinline__ float4 gl_df_conv4(
    const float4& cur, const float4& prev, const float* coef, const float* base, int r, int col, int side) {
    const float* d  = coef + (size_t)r * kDfCoef + side * 2 * kDfGroups + (col >> 4);
    const float4 b0 = *reinterpret_cast<const float4*>(base + (size_t)side * 2 * kDfH + col);
    const float4 b1 = *reinterpret_cast<const float4*>(base + (size_t)(side * 2 + 1) * kDfH + col);
    const float d0 = d[0], d1 = d[kDfGroups];
    return make_float4((b0.x + d0) * cur.x + (b1.x + d1) * prev.x, (b0.y + d0) * cur.y + (b1.y + d1) * prev.y,
                       (b0.z + d0) * cur.z + (b1.z + d1) * prev.z, (b0.w + d0) * cur.w + (b1.w + d1) * prev.w);
}

// Sum over 416 threads (13 warps), then the RMSNorm factor of a 6656-wide row.
__device__ __forceinline__ float gl_df_inv_rms(float ss) {
    __shared__ float sw[13];
    ss = gl_wsum(ss);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) tot += sw[w];
    return rsqrtf(tot * (1.0f / (float)kDfH) + kDfEps);
}

// Everything between o/down partials and the next conv projection, one row per block:
//   h += conv(H_128(sum(part)) * svh, side 1)       (skipped when !HAS_SUB, i.e. right after embed)
//   x = xh = RMSNorm(h) * w                         (x: FP32 rows, xh: FP16 MMA layout)
//   head_rot[r - 1] = H_128(x * head_suh), r >= 1   (final norm only: row 0 of the block is never selected)
// Grid: kDfB, 416 threads.
struct GlDfStep {
    const float *part = nullptr, *coef = nullptr, *base = nullptr;
    const half  *svh  = nullptr;
    int          split = 1;
    float       *h = nullptr, *x = nullptr;
    const float *w = nullptr;
    half        *xh = nullptr;
    const half  *head_suh = nullptr;
    half        *head_rot = nullptr;
};

template <bool HAS_SUB>
__global__ __launch_bounds__(kResThreads)
void gl_df_step_kernel(GlDfStep a) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    auto col = [&](int g) { return (warp * 4 + g) * 128 + lane * 4; };
    float4 h[4];
    float ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float4* hp = reinterpret_cast<float4*>(a.h + (size_t)r * kDfH + col(g));
        h[g] = *hp;
        if constexpr (HAS_SUB) {
            float v[4], u[4] = {};
            gl_reduce_rot_out(a.part, a.svh, a.split, kDfB, kDfH, r, col(g), v);
            if (r > 0) gl_reduce_rot_out(a.part, a.svh, a.split, kDfB, kDfH, r - 1, col(g), u);
            const float4 y = gl_df_conv4(make_float4(v[0], v[1], v[2], v[3]), make_float4(u[0], u[1], u[2], u[3]),
                                         a.coef, a.base, r, col(g), 1);
            h[g].x += y.x; h[g].y += y.y; h[g].z += y.z; h[g].w += y.w;
            *hp = h[g];
        }
        ss += h[g].x * h[g].x + h[g].y * h[g].y + h[g].z * h[g].z + h[g].w * h[g].w;
    }
    const float s = gl_df_inv_rms(ss);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 w = *reinterpret_cast<const float4*>(a.w + col(g));
        float v[4] = {h[g].x * s * w.x, h[g].y * s * w.y, h[g].z * s * w.z, h[g].w * s * w.w};
        *reinterpret_cast<float4*>(a.x + (size_t)r * kDfH + col(g)) = make_float4(v[0], v[1], v[2], v[3]);
        gl_store_xrot(a.xh + (size_t)r * kDfH, col(g), v);
        if (a.head_rot && r > 0) {
            const float4 su = gl_load_h4(a.head_suh + col(g));
            v[0] *= su.x; v[1] *= su.y; v[2] *= su.z; v[3] *= su.w;
            ember::exl3::warp_hadamard_128(v);
            gl_store_xrot(a.head_rot + (size_t)(r - 1) * kDfH, col(g), v);
        }
    }
}

// rot[i][r] = H_128(conv(x, side 0)[r] * suh[i]). Grid: dim3(kDfH / 128, kDfB), 32 threads.
template <int N_ROT>
struct GlDfConvRot {
    const float *x, *coef, *base;
    const half  *suh[N_ROT];
    half        *rot[N_ROT];
};
template <int N_ROT>
__global__ __launch_bounds__(32)
void gl_df_conv_rot_kernel(GlDfConvRot<N_ROT> a) {
    const int r = blockIdx.y, col = blockIdx.x * 128 + (threadIdx.x & 31) * 4;
    const float4* xr = reinterpret_cast<const float4*>(a.x + (size_t)r * kDfH + col);
    const float4 prev = r ? *(xr - kDfH / 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 y = gl_df_conv4(*xr, prev, a.coef, a.base, r, col, 0);
    #pragma unroll
    for (int i = 0; i < N_ROT; ++i) {
        const float4 su = gl_load_h4(a.suh[i] + col);
        float v[4] = {y.x * su.x, y.y * su.y, y.z * su.z, y.w * su.w};
        ember::exl3::warp_hadamard_128(v);
        gl_store_xrot(a.rot[i] + (size_t)r * kDfH, col, v);
    }
}

// One head per warp: RMSNorm * w, then half-split RoPE (dim i pairs with i + 64 = the same slot 16 lanes away).
__device__ __forceinline__ void gl_df_norm_rope(float (&v)[4], const float* __restrict__ w, int pos) {
    const int lane = threadIdx.x & 31;
    const float ss = gl_wsum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    const float s  = rsqrtf(ss * (1.0f / (float)kDfD) + kDfEps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s * w[lane * 4 + j];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float peer = __shfl_xor_sync(0xffffffffu, v[j], 16);
        float sn, cs;
        sincosf((float)pos * powf(kDfTheta, -(float)((lane & 15) * 4 + j) / 64.0f), &sn, &cs);
        v[j] = v[j] * cs + (lane >= 16 ? peer : -peer) * sn;
    }
}

__device__ __forceinline__ void gl_df_store_h4(half* dst, const float (&v)[4]) {
    const half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(dst) = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// K/V partials of one row and KV head -> norm + RoPE (K only) -> FP16 ring [kDfRing, 8, 128].
struct GlDfKv {
    const float *pk, *pv;       // [split, rows, 1024]
    const half  *svk, *svv;
    const float *kn;
    half        *kc, *vc;
};
__device__ __forceinline__ void gl_df_put_kv(const GlDfKv& a, int split, int rows, int r, int head, int pos) {
    const int off = (threadIdx.x & 31) * 4;
    float v[4];
    half* at = a.kc + ((size_t)(pos % kDfRing) * kDfKv + head) * kDfD + off;
    gl_reduce_rot_out(a.pk, a.svk, split, rows, kDfKvDim, r, head * kDfD + off, v);
    gl_df_norm_rope(v, a.kn, pos);
    gl_df_store_h4(at, v);
    gl_reduce_rot_out(a.pv, a.svv, split, rows, kDfKvDim, r, head * kDfD + off, v);
    gl_df_store_h4(a.vc + (at - a.kc), v);
}

// Block q/k/v partials -> Q rows + KV ring. Grid: dim3(kDfHeads + kDfKv, kDfB), 32 threads.
__global__ __launch_bounds__(32)
void gl_df_qkv_prep_kernel(
    const float* __restrict__ pq, const half* __restrict__ svq, const float* __restrict__ qn, float* __restrict__ q_out,
    GlDfKv kv, int split, const int32_t* __restrict__ d_pos) {
    const int r = blockIdx.y, head = blockIdx.x, pos = *d_pos + r;
    if (head >= kDfHeads) { gl_df_put_kv(kv, split, kDfB, r, head - kDfHeads, pos); return; }
    const int col = head * kDfD + (threadIdx.x & 31) * 4;
    float v[4];
    gl_reduce_rot_out(pq, svq, split, kDfB, kDfQDim, r, col, v);
    gl_df_norm_rope(v, qn, pos);
    *reinterpret_cast<float4*>(q_out + (size_t)r * kDfQDim + col) = make_float4(v[0], v[1], v[2], v[3]);
}

// Context: fc partials -> RMSNorm * hidden_norm -> rotated k/v inputs of all 5 layers, rot[2 * layer + is_v][M, kDfH].
// Grid: M, 416 threads.
struct GlDfCtxRot {
    const float *part;
    const half  *svh;
    int          split, rows;
    const float *w;
    const half  *suh[2 * kDfLayers];
    half        *rot;
    const int   *valid_rows;
};
__global__ __launch_bounds__(kResThreads)
void gl_df_ctx_rot_kernel(GlDfCtxRot a) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (r >= *a.valid_rows) return;
    auto col = [&](int g) { return (warp * 4 + g) * 128 + lane * 4; };
    float y[4][4], ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        gl_reduce_rot_out(a.part, a.svh, a.split, a.rows, kDfH, r, col(g), y[g]);
        ss += y[g][0] * y[g][0] + y[g][1] * y[g][1] + y[g][2] * y[g][2] + y[g][3] * y[g][3];
    }
    const float s = gl_df_inv_rms(ss);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 w = *reinterpret_cast<const float4*>(a.w + col(g));
        y[g][0] *= s * w.x; y[g][1] *= s * w.y; y[g][2] *= s * w.z; y[g][3] *= s * w.w;
    }
    for (int i = 0; i < 2 * kDfLayers; ++i) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 su = gl_load_h4(a.suh[i] + col(g));
            float v[4] = {y[g][0] * su.x, y[g][1] * su.y, y[g][2] * su.z, y[g][3] * su.w};
            ember::exl3::warp_hadamard_128(v);
            gl_store_xrot(a.rot + ((size_t)i * a.rows + r) * kDfH, col(g), v);
        }
    }
}

// Wide-prefill version of gl_df_ctx_rot_kernel: the K or the V inputs of all 5 layers as INT8. Grid: kWideM, 416 threads.
struct GlDfCtxRotQ8 {
    const float *part;            // [kWideM, kDfH]
    const half  *svh;
    const float *w;
    const half  *suh[kDfLayers];
    int8_t      *xq[kDfLayers];
    float       *xs[kDfLayers];
    const int   *valid_rows;
};
__global__ __launch_bounds__(kResThreads)
void gl_df_ctx_rot_q8_kernel(GlDfCtxRotQ8 a) {
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (r >= *a.valid_rows) return;
    auto col = [&](int g) { return (warp * 4 + g) * 128 + lane * 4; };
    float y[4][4], ss = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        gl_reduce_rot_out(a.part, a.svh, 1, kWideM, kDfH, r, col(g), y[g]);
        ss += y[g][0] * y[g][0] + y[g][1] * y[g][1] + y[g][2] * y[g][2] + y[g][3] * y[g][3];
    }
    const float s = gl_df_inv_rms(ss);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 w = *reinterpret_cast<const float4*>(a.w + col(g));
        y[g][0] *= s * w.x; y[g][1] *= s * w.y; y[g][2] *= s * w.z; y[g][3] *= s * w.w;
    }
    __shared__ float sm[kDfLayers][13];
    #pragma unroll 1
    for (int i = 0; i < kDfLayers; ++i) {
        float v[4][4], mx = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 su = gl_load_h4(a.suh[i] + col(g));
            v[g][0] = y[g][0] * su.x; v[g][1] = y[g][1] * su.y; v[g][2] = y[g][2] * su.z; v[g][3] = y[g][3] * su.w;
            ember::exl3::warp_hadamard_128(v[g]);
            mx = fmaxf(mx, gl_amax4(v[g]));
        }
        mx = gl_wmax(mx);
        if (lane == 0) sm[i][warp] = mx;
        __syncthreads();
        float rm = 0.0f;
        #pragma unroll
        for (int k = 0; k < 13; ++k) rm = fmaxf(rm, sm[i][k]);
        const float iq = 1.0f / gl_q8_scale(mx, rm);
        if (lane == 0) gl_put_q8_scales(a.xs[i], 13, r, warp, sm[i], rm);
        #pragma unroll
        for (int g = 0; g < 4; ++g) gl_put_q8(a.xq[i] + (size_t)r * kDfH, col(g), v[g], iq);
    }
}

// Context K/V of all 5 layers -> KV rings. Grid: dim3(kDfKv, M, kDfLayers), 32 threads.
struct GlDfCtxKv { GlDfKv l[kDfLayers]; };
__global__ __launch_bounds__(32)
void gl_df_ctx_store_kernel(GlDfCtxKv a, int split, int rows, const int32_t* __restrict__ d_pos, const int* __restrict__ valid_rows) {
    const int r = blockIdx.y;
    if (r < *valid_rows) gl_df_put_kv(a.l[blockIdx.z], split, rows, r, blockIdx.x, *d_pos + r);
}

// Sliding-window attention, 8 block rows per CTA (both halves of the block in one launch). Supports both
// non-causal (bidirectional block, default) and causal. Grid: dim3(kDfHeads * kDfAttnSplit, 2), 256 threads.
__global__ void gl_df_attn8_kernel(
    const float* __restrict__   q,
    const half* __restrict__    kc,
    const half* __restrict__    vc,
    float* __restrict__         part_o,
    float* __restrict__         part_ml,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_min_pos,
    bool                        is_causal) {
    const int row_off = blockIdx.y * 8;
    const int split = blockIdx.x % kDfAttnSplit;
    const int h     = blockIdx.x / kDfAttnSplit;
    const int kh    = h / (kDfHeads / kDfKv);
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    const int pos  = *d_pos;
    const int last = pos + kDfB - 1;
    const int lo   = max(max(*d_min_pos, pos - (kDfWindow - 1)), 0);
    constexpr float kScale = 0.08838834764831845f;

    float4 qr[8], acc[8];
    float  mx[8], ls[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        qr[r]  = reinterpret_cast<const float4*>(q + (size_t)(row_off + r) * kDfQDim + h * kDfD)[lane];
        acc[r] = make_float4(0, 0, 0, 0);
        mx[r]  = -1e30f;
        ls[r]  = 0.0f;
    }

    for (int p = lo + split * 8 + warp; p <= last; p += 8 * kDfAttnSplit) {
        const size_t at = ((size_t)(p % kDfRing) * kDfKv + kh) * kDfD;
        const uint2 kw = reinterpret_cast<const uint2*>(kc + at)[lane];
        const uint2 vw = reinterpret_cast<const uint2*>(vc + at)[lane];
        const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kw.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kw.y));
        const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vw.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vw.y));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qp = pos + row_off + r;
            if (is_causal && p > qp) continue;
            if (p <= qp - kDfWindow) continue;
            const float s = gl_wsum(qr[r].x * k0.x + qr[r].y * k0.y + qr[r].z * k1.x + qr[r].w * k1.y) * kScale;
            float w = 1.0f;
            if (s > mx[r]) {
                const float f = expf(mx[r] - s);
                acc[r].x *= f; acc[r].y *= f; acc[r].z *= f; acc[r].w *= f;
                ls[r] *= f; mx[r] = s;
            } else {
                w = expf(s - mx[r]);
            }
            ls[r] += w;
            acc[r].x += w * v0.x; acc[r].y += w * v0.y; acc[r].z += w * v1.x; acc[r].w += w * v1.y;
        }
    }

    __shared__ float  sm[8][8], sl[8][8];
    __shared__ float4 sa[8][32];
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) { sm[warp][r] = mx[r]; sl[warp][r] = ls[r]; }
    }
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        sa[warp][lane] = acc[r];
        __syncthreads();
        if (warp == 0) {
            float m = -1e30f, l = 0.0f;
            float4 a = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (sl[w][r] > 0.0f) m = fmaxf(m, sm[w][r]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sl[w][r] > 0.0f) {
                    const float f = expf(sm[w][r] - m);
                    const float4 sv = sa[w][lane];
                    l += f * sl[w][r];
                    a.x += f * sv.x; a.y += f * sv.y; a.z += f * sv.z; a.w += f * sv.w;
                }
            }
            const size_t at = ((size_t)(row_off + r) * kDfHeads + h) * kDfAttnSplit + split;
            reinterpret_cast<float4*>(part_o + at * kDfD)[lane] = a;
            if (lane == 0) { part_ml[at * 2] = m; part_ml[at * 2 + 1] = l; }
        }
        __syncthreads();
    }
}

// Merge attention splits and rotate for o_proj: x_rot[r] = H_128(softmax_merge(part_o) * o_suh).
// Grid: dim3(kDfHeads, kDfB), 32 threads.
__global__ __launch_bounds__(32)
void gl_df_attn_merge_rot_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const half* __restrict__ o_suh, half* __restrict__ x_rot) {
    const int r = blockIdx.y, lane = threadIdx.x & 31, col = blockIdx.x * kDfD + lane * 4;
    const size_t at = ((size_t)r * kDfHeads + blockIdx.x) * kDfAttnSplit;
    float m = -1e30f, l = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDfAttnSplit; ++s)
        if (part_ml[(at + s) * 2 + 1] > 0.0f) m = fmaxf(m, part_ml[(at + s) * 2]);
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int s = 0; s < kDfAttnSplit; ++s) {
        const float ls = part_ml[(at + s) * 2 + 1];
        if (ls > 0.0f) {
            const float  f = expf(part_ml[(at + s) * 2] - m);
            const float4 p = reinterpret_cast<const float4*>(part_o + (at + s) * kDfD)[lane];
            l += f * ls;
            o.x += f * p.x; o.y += f * p.y; o.z += f * p.z; o.w += f * p.w;
        }
    }
    const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float4 su = gl_load_h4(o_suh + col);
    float v[4] = {o.x * il * su.x, o.y * il * su.y, o.z * il * su.z, o.w * il * su.w};
    ember::exl3::warp_hadamard_128(v);
    gl_store_xrot(x_rot + (size_t)r * kDfQDim, col, v);
}

constexpr int kDfSlots = kDfB - 1; // drafted slots 1..15, stored as rows 0..14 of logits / candidates

// Greedy walk over top-16 candidates of slots 1..15 using rank-256 host-mapped codebooks.
// cand/val come from gl_topk_merge_kernel (stride kTopKMax per row, row = slot - 1) and hold RAW lm_head outputs:
// output_multiplier (and the pre-selector softcap, if configured) are monotonic, so they are applied here.
// Grid: 1, 512 threads (16 warps = 16 candidates evaluated in parallel!).
__global__ void gl_df_select_kernel(
    const int32_t* __restrict__  cand,
    const float* __restrict__    val,
    const float* __restrict__    hproj,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    int32_t* __restrict__        toks,
    float* __restrict__          prob,
    bool                         softcap_post) {
    __shared__ float key[kDfRank], score[kDfTop];
    __shared__ int32_t prev;
    const int c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) prev = toks[0];
    __syncthreads();
    for (int s = 1; s < kDfB; ++s) {
        const uint16_t* pr = pred + (size_t)prev * kDfRank;
        const uint4 w = reinterpret_cast<const uint4*>(succ + (size_t)cand[(s - 1) * kTopKMax + c] * kDfRank)[lane];
        if (threadIdx.x < kDfRank)
            key[threadIdx.x] = gl_bf16(pr[threadIdx.x]) * hproj[(size_t)s * kDfRank + threadIdx.x];
        __syncthreads();
        const uint32_t* wp = &w.x;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot += gl_bf16((uint16_t)(wp[i] & 0xFFFFu)) * key[lane * 8 + 2 * i] +
                   gl_bf16((uint16_t)(wp[i] >> 16))     * key[lane * 8 + 2 * i + 1];
        }
        dot = gl_wsum(dot);
        if (lane == 0) {
            const float u = val[(s - 1) * kTopKMax + c] * kOutMult;
            score[c] = softcap_post ? kSoftcap * tanhf((u + dot) / kSoftcap) : kSoftcap * tanhf(u / kSoftcap) + dot;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 0;
            for (int i = 1; i < kDfTop; ++i) if (score[i] > score[b]) b = i;
            float sum = 0.0f;
            for (int i = 0; i < kDfTop; ++i) sum += expf(score[i] - score[b]);
            prev    = cand[(s - 1) * kTopKMax + b];
            toks[s] = prev;
            prob[s] = 1.0f / sum;
        }
        __syncthreads();
    }
}

struct GlimmerDFlash2 {
    struct Layer {
        Exl3Linear q, k, v, o, gate, up, down;
        DfQ8 acoef, mcoef;
        float *n1 = nullptr, *n2 = nullptr, *qn = nullptr, *kn = nullptr;
        float *abase = nullptr, *mbase = nullptr;
        half  *kc = nullptr, *vc = nullptr;
    } L[kDfLayers];

    Exl3Linear fc;
    DfQ8 hp;
    float *hidden_norm = nullptr, *norm = nullptr;

    void*  exl3_arena       = nullptr;
    size_t exl3_arena_bytes = 0;
    std::vector<void*> aux_allocs;

    uint16_t *h_pred = nullptr, *h_succ = nullptr;
    const uint16_t *d_pred = nullptr, *d_succ = nullptr;

    // Scratch (borrowed from the target's overlay arena, see bind_scratch; nothing here outlives one graph)
    float *h = nullptr, *x = nullptr, *coef = nullptr, *q = nullptr;
    float *po = nullptr, *pml = nullptr, *hproj = nullptr;
    float *part  = nullptr;     // split-K partials of one stage
    half  *xh    = nullptr;     // x in FP16 MMA layout
    half  *x_rot = nullptr;     // [2 * kDfLayers * kDfB, kDfH]: ctx k/v inputs of all layers; also fc / qkv / down inputs
    uint16_t *mask_emb = nullptr; // [kDfH] VRAM copy of the mask token embedding (owned)
    float    *prob  = nullptr;  // [kDfB] (owned)
    int32_t  *d_min = nullptr;  // (owned)
    int       sm_count = 70;

    int  min_pos      = 0;
    bool is_causal    = false;
    bool softcap_post = true;
    bool ready        = false;
    size_t vram       = 0;

    template <typename T> bool dev_alloc(T*& p, size_t n) {
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return false;
        cudaMemset(p, 0, n * sizeof(T));
        aux_allocs.push_back(p);
        vram += n * sizeof(T);
        return true;
    }

    void free_all() {
        if (exl3_arena) { cudaFree(exl3_arena); exl3_arena = nullptr; }
        for (void* p : aux_allocs) cudaFree(p);
        aux_allocs.clear();
        if (h_pred) { cudaFreeHost(h_pred); h_pred = nullptr; d_pred = nullptr; }
        if (h_succ) { cudaFreeHost(h_succ); h_succ = nullptr; d_succ = nullptr; }
        ready = false;
        vram = 0;
    }

    bool load(const std::string& path_or_dir) {
        using namespace ember::exl3;
        const char* c_env = std::getenv("EMBER_DFLASH2_CAUSAL");
        is_causal = (c_env && c_env[0] == '1');
        const char* sp_env = std::getenv("EMBER_DFLASH2_SOFTCAP_POST");
        softcap_post = !(sp_env && sp_env[0] == '0'); // default true for Muse-Glimmer-1.5!

        std::string sf_path = path_or_dir;
        if (std::filesystem::is_directory(path_or_dir)) {
            if (std::filesystem::exists(path_or_dir + "/model.safetensors"))
                sf_path = path_or_dir + "/model.safetensors";
            else {
                for (const auto& de : std::filesystem::directory_iterator(path_or_dir)) {
                    const std::string fn = de.path().filename().string();
                    if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
                        sf_path = de.path().string();
                        break;
                    }
                }
            }
        }
        if (!std::filesystem::exists(sf_path)) {
            std::fprintf(stderr, "[glimmer-df2] file not found: %s\n", sf_path.c_str());
            return false;
        }

        SafetensorsFile sf = parse_safetensors_header(sf_path);
        if (sf.tensors.find("fc.trellis") == sf.tensors.end()) {
            std::fprintf(stderr, "[glimmer-df2] expected EXL3 assistant checkpoint (fc.trellis missing in %s)\n", sf_path.c_str());
            return false;
        }

        std::ifstream f(sf_path, std::ios::binary);
        if (!f) return false;

        auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };

        // 1. Allocate single contiguous VRAM arena for all EXL3 tensors (.trellis, .suh, .svh)
        struct ExlItem { std::string name; uint64_t off, bytes; size_t dst; std::vector<int64_t> shape; };
        std::vector<ExlItem> exl_items;
        size_t cursor = 0;
        for (const auto& kv : sf.tensors) {
            const auto& k = kv.first;
            const auto& e = kv.second;
            if ((k.size() >= 8 && k.substr(k.size() - 8) == ".trellis") ||
                (k.size() >= 4 && (k.substr(k.size() - 4) == ".suh" || k.substr(k.size() - 4) == ".svh"))) {
                const uint64_t sz = e.offset_end - e.offset_begin;
                exl_items.push_back({k, e.file_data_base + e.offset_begin, sz, cursor, e.shape});
                cursor = align256(cursor + sz);
            }
        }
        exl3_arena_bytes = cursor;
        if (cudaMalloc(&exl3_arena, exl3_arena_bytes) != cudaSuccess) {
            std::fprintf(stderr, "[glimmer-df2] cudaMalloc(%.2f GiB EXL3 arena) failed\n", exl3_arena_bytes / (double)(1ULL << 30));
            return false;
        }
        vram += exl3_arena_bytes;
        std::sort(exl_items.begin(), exl_items.end(), [](const ExlItem& a, const ExlItem& b) { return a.off < b.off; });
        std::unordered_map<std::string, std::pair<void*, std::vector<int64_t>>> exl_map;
        std::vector<uint8_t> stage;
        for (const auto& it : exl_items) {
            stage.resize(it.bytes);
            f.seekg((std::streamoff)it.off, std::ios::beg);
            f.read(reinterpret_cast<char*>(stage.data()), (std::streamsize)it.bytes);
            uint8_t* dst = static_cast<uint8_t*>(exl3_arena) + it.dst;
            cudaMemcpy(dst, stage.data(), it.bytes, cudaMemcpyHostToDevice);
            exl_map[it.name] = {dst, it.shape};
        }

        auto bind_exl3 = [&](Exl3Linear& lin, const std::string& pfx) -> bool {
            auto it_t = exl_map.find(pfx + ".trellis");
            auto it_u = exl_map.find(pfx + ".suh");
            auto it_v = exl_map.find(pfx + ".svh");
            if (it_t == exl_map.end() || it_u == exl_map.end() || it_v == exl_map.end()) {
                std::fprintf(stderr, "[glimmer-df2] missing EXL3 %s\n", pfx.c_str());
                return false;
            }
            lin.trellis = static_cast<const uint32_t*>(it_t->second.first);
            lin.suh     = static_cast<const half*>(it_u->second.first);
            lin.svh     = static_cast<const half*>(it_v->second.first);
            lin.w16     = (int)it_t->second.second.back();
            return true;
        };

        auto read_f32_vec = [&](const std::string& name, std::vector<float>& out_f) -> bool {
            auto it = sf.tensors.find(name);
            if (it == sf.tensors.end()) {
                std::fprintf(stderr, "[glimmer-df2] missing tensor %s\n", name.c_str());
                return false;
            }
            const auto& e = it->second;
            const uint64_t nb = e.offset_end - e.offset_begin;
            std::vector<uint16_t> raw(nb / 2);
            f.seekg((std::streamoff)(e.file_data_base + e.offset_begin), std::ios::beg);
            f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)nb);
            out_f.resize(raw.size());
            if (e.dtype == "F16") {
                for (size_t i = 0; i < raw.size(); ++i) out_f[i] = fp16_bits_to_f32(raw[i]);
            } else {
                for (size_t i = 0; i < raw.size(); ++i) {
                    const uint32_t u = (uint32_t)raw[i] << 16;
                    std::memcpy(&out_f[i], &u, 4);
                }
            }
            return true;
        };

        auto load_vec = [&](float*& p, const std::string& name, size_t elems) -> bool {
            std::vector<float> v;
            if (!read_f32_vec(name, v) || v.size() != elems) return false;
            return dev_alloc(p, elems) && cudaMemcpy(p, v.data(), elems * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        };

        auto load_q8 = [&](DfQ8& q, const std::string& name, int N, int K) -> bool {
            std::vector<float> r;
            if (!read_f32_vec(name, r) || r.size() != (size_t)N * K) return false;
            const int tk = K / 16;
            std::vector<int8_t> w(r.size());
            std::vector<float> sc(N);
            for (int n = 0; n < N; ++n) {
                float mx = 1e-9f;
                for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(r[(size_t)n * K + k]));
                sc[n] = mx / 127.0f;
                const int half_row = (n & 15) >> 3, group = n & 7;
                for (int k = 0; k < K; ++k) {
                    const int c = k & 15, lane = group * 4 + ((c & 7) >> 1);
                    const int slot = ((c >> 3) * 2 + half_row) * 2 + (c & 1);
                    w[((size_t)(n >> 4) * tk + (k >> 4)) * 256 + lane * 8 + slot] =
                        (int8_t)std::lrintf(r[(size_t)n * K + k] / sc[n]);
                }
            }
            int8_t* dw = nullptr; float* ds = nullptr;
            if (!dev_alloc(dw, w.size()) || !dev_alloc(ds, N)) return false;
            cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(ds, sc.data(), N * 4, cudaMemcpyHostToDevice);
            q.w = dw; q.sc = ds; q.N = N; q.K = K;
            return true;
        };

        auto load_host_codebook = [&](uint16_t*& hp_ptr, const uint16_t*& dp_ptr, const std::string& name) -> bool {
            auto it = sf.tensors.find(name);
            if (it == sf.tensors.end()) return false;
            const auto& e = it->second;
            const size_t expected = (size_t)kVocab * kDfRank * 2;
            if (e.offset_end - e.offset_begin != expected) return false;
            if (cudaHostAlloc((void**)&hp_ptr, expected, cudaHostAllocMapped) != cudaSuccess) return false;
            f.seekg((std::streamoff)(e.file_data_base + e.offset_begin), std::ios::beg);
            f.read(reinterpret_cast<char*>(hp_ptr), (std::streamsize)expected);
            void* devp = nullptr;
            cudaHostGetDevicePointer(&devp, hp_ptr, 0);
            dp_ptr = static_cast<const uint16_t*>(devp);
            return true;
        };

        if (!bind_exl3(fc, "fc") ||
            !load_vec(hidden_norm, "hidden_norm.weight", kDfH) ||
            !load_vec(norm, "norm.weight", kDfH) ||
            !load_q8(hp, "candidate_selector.hidden_projection.weight", kDfRank, kDfH) ||
            !load_host_codebook(h_pred, d_pred, "candidate_selector.predecessor_codebook") ||
            !load_host_codebook(h_succ, d_succ, "candidate_selector.successor_codebook")) {
            free_all();
            return false;
        }

        for (int i = 0; i < kDfLayers; ++i) {
            const std::string p = "layers." + std::to_string(i) + ".";
            const std::string a = p + "self_attn.", m = p + "mlp.";
            Layer& l = L[i];
            if (!bind_exl3(l.q, a + "q_proj") || !bind_exl3(l.k, a + "k_proj") ||
                !bind_exl3(l.v, a + "v_proj") || !bind_exl3(l.o, a + "o_proj") ||
                !bind_exl3(l.gate, m + "gate_proj") || !bind_exl3(l.up, m + "up_proj") ||
                !bind_exl3(l.down, m + "down_proj") ||
                !load_q8(l.acoef, p + "attention_conv.kernel_projection.weight", kDfCoef, kDfH) ||
                !load_q8(l.mcoef, p + "mlp_conv.kernel_projection.weight", kDfCoef, kDfH) ||
                !load_vec(l.abase, p + "attention_conv.base_kernel", 4 * kDfH) ||
                !load_vec(l.mbase, p + "mlp_conv.base_kernel", 4 * kDfH) ||
                !load_vec(l.n1, p + "input_layernorm.weight", kDfH) ||
                !load_vec(l.n2, p + "post_attention_layernorm.weight", kDfH) ||
                !load_vec(l.qn, a + "q_norm.weight", kDfD) ||
                !load_vec(l.kn, a + "k_norm.weight", kDfD) ||
                !dev_alloc(l.kc, (size_t)kDfRing * kDfKvDim) ||
                !dev_alloc(l.vc, (size_t)kDfRing * kDfKvDim)) {
                free_all();
                return false;
            }
        }

        ready = dev_alloc(prob, kDfB) && dev_alloc(d_min, 1) && dev_alloc(mask_emb, kDfH);

        std::fprintf(stderr,
                     "[glimmer-df2] %s: %.2f GiB VRAM (EXL3=%.2f GiB + conv/KV=%.3f GiB, scratch in target overlay) + 197 MiB host codebooks (causal=%d softcap_post=%d)\n",
                     ready ? "READY" : "FAILED",
                     vram / (double)(1ULL << 30),
                     exl3_arena_bytes / (double)(1ULL << 30),
                     (vram - exl3_arena_bytes) / (double)(1ULL << 30),
                     (int)is_causal, (int)softcap_post);
        return ready;
    }

    // The drafter only has to be fast, not bit-stable across widths: exactly one resident wave per launch.
    static int df_split(int n_cols, int sms, int max_split = kMaxSplit) { return gl_pick_split(n_cols, sms, max_split, kMmaOcc); }

    static constexpr size_t kDfPart = (size_t)kDfB * std::max({kMaxSplit * (kDfQDim + 2 * kDfKvDim), kMaxSplit * kDfH, 2 * 2 * kDfI,
                                                               kMaxSplit * 2 * kDfLayers * kDfKvDim});

    static constexpr size_t scratch_floats() { // upper bound of what bind_scratch() takes, including alignment
        constexpr size_t B = kDfB;
        return B * (3 * kDfH + kDfCoef + kDfQDim + kDfHeads * kDfAttnSplit * (kDfD + 2) + kDfRank) + kDfLayers * B * kDfH + kDfPart + 10 * 64;
    }

    // Carve scratch out of `base` (must stay valid and unused by others while a DFlash2 graph runs).
    bool bind_scratch(float* base, size_t floats, const uint16_t* embd_host, int sms) {
        sm_count = sms;
        constexpr size_t B = kDfB;
        size_t at = 0;
        auto take = [&](auto*& p, size_t elems) {
            p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base + at);
            at += ((elems * sizeof(*p) + 255) & ~(size_t)255) / sizeof(float);
        };
        take(h, B * kDfH); take(x, B * kDfH); take(xh, B * kDfH); take(coef, B * kDfCoef); take(q, B * kDfQDim);
        take(po, B * kDfHeads * kDfAttnSplit * kDfD); take(pml, B * kDfHeads * kDfAttnSplit * 2);
        take(hproj, B * kDfRank);
        take(x_rot, 2 * kDfLayers * B * kDfH); take(part, kDfPart);
        return at <= floats &&
               cudaMemcpy(mask_emb, embd_host + (size_t)kDfMask * kDfH, kDfH * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    // Single-matrix stage: x_rot -> split-K partials
    void sub_mul(cudaStream_t st, const Exl3Linear& W, int K) {
        GlExl3Batch<> b;
        b.add(W, x_rot, part, K, kDfH, df_split(kDfH, sm_count));
        launch_gl_exl3_batch<kDfB>(st, b, sm_count);
    }

    void q8_mul(cudaStream_t st, const DfQ8& W, float* out) {
        gl_df_q8_mma_kernel<<<W.N / 16, 512, 0, st>>>(W, xh, out);
    }

    // Inject up to M committed context tokens from target taps [rows, 5 * 6656] into all 5 layers' KV rings.
    template <int M>
    void record_context(cudaStream_t st, const float* taps, const int32_t* d_pos, const int* valid_rows) {
        gl_exl3_rot_in_f16_kernel<<<dim3(kDfTapDim / 128, M), 32, 0, st>>>(taps, fc.suh, x_rot, kDfTapDim, valid_rows);
        GlDfCtxRot c;
        c.split = df_split(kDfH, sm_count);
        GlExl3Batch<> bf;
        bf.add(fc, x_rot, part, kDfTapDim, kDfH, c.split);
        launch_gl_exl3_batch<M>(st, bf, sm_count);

        const int sp = df_split(2 * kDfLayers * kDfKvDim, sm_count);
        const size_t n = (size_t)sp * M * kDfKvDim, xn = (size_t)M * kDfH;
        c.part = part; c.svh = fc.svh; c.rows = M; c.w = hidden_norm; c.rot = x_rot; c.valid_rows = valid_rows;
        GlExl3Batch<2 * kDfLayers> b;
        GlDfCtxKv kv;
        for (int i = 0; i < kDfLayers; ++i) {
            const Layer& l = L[i];
            c.suh[2 * i] = l.k.suh; c.suh[2 * i + 1] = l.v.suh;
            GlDfKv& o = kv.l[i];
            o.pk = part + 2 * i * n; o.pv = part + (2 * i + 1) * n;
            o.svk = l.k.svh; o.svv = l.v.svh; o.kn = l.kn; o.kc = l.kc; o.vc = l.vc;
            b.add(l.k, x_rot + 2 * i * xn,       part + 2 * i * n,       kDfH, kDfKvDim, sp);
            b.add(l.v, x_rot + (2 * i + 1) * xn, part + (2 * i + 1) * n, kDfH, kDfKvDim, sp);
        }
        gl_df_ctx_rot_kernel<<<M, kResThreads, 0, st>>>(c);
        launch_gl_exl3_batch<M>(st, b, sm_count);
        gl_df_ctx_store_kernel<<<dim3(kDfKv, M, kDfLayers), 32, 0, st>>>(kv, sp, M, d_pos, valid_rows);
    }

    // Wide prefill: fc reads the five taps one after another, so its output accumulates in fc_acc [kWideM, kDfH] while the
    // target runs and no [rows, 5 * kDfH] tap buffer is needed. xq: [kWideM, kDfH].
    void record_tap_wide(cudaStream_t st, const float* target_h, int slot, int8_t* xq, float* xs, float* fc_acc, const int* valid_rows) {
        gl_tap_rot_q8_kernel<<<kWideM, kResThreads, 0, st>>>(target_h, fc.suh + (size_t)slot * kDfH, xq, xs, valid_rows);
        Exl3Linear w = fc;
        w.trellis += (size_t)slot * (kDfH / 16) * (kDfH / 16) * (fc.w16 / 2);
        GlWideBatch<1> b;
        b.valid_rows = valid_rows;
        b.add(w, xq, xs, fc_acc, kDfH, kDfH, 1);
        b.job[0].add = slot > 0;
        launch_gl_wide_batch(st, b);
    }
    // fc_acc -> K/V of all layers -> rings at *d_pos. `scratch` holds kWideCtxFloats, `xs` 5 scale tables.
    static constexpr size_t kWideCtxFloats = (size_t)kWideM * (kDfLayers * kDfH / 4 + 2 * kDfLayers * kDfKvDim);
    void record_context_wide(cudaStream_t st, const float* fc_acc, float* scratch, float* xs, const int32_t* d_pos, const int* valid_rows) {
        float* pkv = scratch + (size_t)kWideM * kDfLayers * kDfH / 4;
        constexpr size_t n = (size_t)kWideM * kDfKvDim;
        GlDfCtxKv kv;
        for (int side = 0; side < 2; ++side) { // K, then V
            GlDfCtxRotQ8 c;
            c.part = fc_acc; c.svh = fc.svh; c.w = hidden_norm; c.valid_rows = valid_rows;
            GlWideBatch<kDfLayers> b;
            b.valid_rows = valid_rows;
            for (int i = 0; i < kDfLayers; ++i) {
                const Exl3Linear& W = side ? L[i].v : L[i].k;
                float* part = pkv + (size_t)(2 * i + side) * n;
                c.suh[i] = W.suh;
                c.xq[i]  = reinterpret_cast<int8_t*>(scratch) + (size_t)i * kWideM * kDfH;
                c.xs[i]  = xs + (size_t)i * kWideM * (2 * kDfH / kQSeg + 1);
                b.add(W, c.xq[i], c.xs[i], part, kDfH, kDfKvDim, 1);
                GlDfKv& o = kv.l[i];
                if (side) { o.pv = part; o.svv = W.svh; o.vc = L[i].vc; }
                else      { o.pk = part; o.svk = W.svh; o.kc = L[i].kc; o.kn = L[i].kn; }
            }
            gl_df_ctx_rot_q8_kernel<<<kWideM, kResThreads, 0, st>>>(c);
            launch_gl_wide_batch(st, b);
        }
        gl_df_ctx_store_kernel<<<dim3(kDfKv, kWideM, kDfLayers), 32, 0, st>>>(kv, 1, kWideM, d_pos, valid_rows);
    }

    // Residual update from `sub`'s partials through conv side 1 (nullptr right after embedding), then norm into x / xh.
    void step(cudaStream_t st, const Exl3Linear* sub, const float* base, const float* w,
              const half* head_suh = nullptr, half* head_rot = nullptr) {
        GlDfStep a;
        a.h = h; a.x = x; a.xh = xh; a.w = w; a.head_suh = head_suh; a.head_rot = head_rot;
        if (sub) {
            a.part = part; a.svh = sub->svh; a.coef = coef; a.base = base; a.split = df_split(kDfH, sm_count);
            gl_df_step_kernel<true><<<kDfB, kResThreads, 0, st>>>(a);
        } else {
            gl_df_step_kernel<false><<<kDfB, kResThreads, 0, st>>>(a);
        }
    }

    // Run 5-layer block-16 diffusion forward; leaves the lm_head input of slots 1..15 (rotated by head_suh) in
    // head_rot [15, 6656] and the selector projection in hproj [16, 256].
    void record_block(cudaStream_t st, const uint16_t* embd_mapped, const int32_t* toks, const int32_t* d_pos,
                      const half* head_suh, half* head_rot) {
        constexpr int B = kDfB;
        const size_t xn = (size_t)B * kDfH;
        const int sq = df_split(kDfQDim + 2 * kDfKvDim, sm_count), sg = df_split(2 * kDfI, sm_count, 2);
        float* pk = part + (size_t)sq * B * kDfQDim;
        float* pv = pk + (size_t)sq * B * kDfKvDim;
        float* pu = part + (size_t)sg * B * kDfI;

        gl_df_embed_kernel<<<dim3(kDfH / 256, B), 256, 0, st>>>(embd_mapped, mask_emb, toks, h);
        const Exl3Linear* prev = nullptr;
        const float* prev_base = nullptr;
        for (int i = 0; i < kDfLayers; ++i) {
            const Layer& l = L[i];
            step(st, prev, prev_base, l.n1);
            q8_mul(st, l.acoef, coef);
            gl_df_conv_rot_kernel<3><<<dim3(kDfH / 128, B), 32, 0, st>>>(
                GlDfConvRot<3>{x, coef, l.abase, {l.q.suh, l.k.suh, l.v.suh}, {x_rot, x_rot + xn, x_rot + 2 * xn}});
            GlExl3Batch<> bq;
            bq.add(l.q, x_rot,          part, kDfH, kDfQDim,  sq);
            bq.add(l.k, x_rot + xn,     pk,   kDfH, kDfKvDim, sq);
            bq.add(l.v, x_rot + 2 * xn, pv,   kDfH, kDfKvDim, sq);
            launch_gl_exl3_batch<B>(st, bq, sm_count);
            gl_df_qkv_prep_kernel<<<dim3(kDfHeads + kDfKv, B), 32, 0, st>>>(
                part, l.q.svh, l.qn, q, GlDfKv{pk, pv, l.k.svh, l.v.svh, l.kn, l.kc, l.vc}, sq, d_pos);
            gl_df_attn8_kernel<<<dim3(kDfHeads * kDfAttnSplit, 2), 256, 0, st>>>(q, l.kc, l.vc, po, pml, d_pos, d_min, is_causal);
            gl_df_attn_merge_rot_kernel<<<dim3(kDfHeads, B), 32, 0, st>>>(po, pml, l.o.suh, x_rot);
            sub_mul(st, l.o, kDfQDim);

            step(st, &l.o, l.abase, l.n2);
            q8_mul(st, l.mcoef, coef);
            gl_df_conv_rot_kernel<2><<<dim3(kDfH / 128, B), 32, 0, st>>>(
                GlDfConvRot<2>{x, coef, l.mbase, {l.gate.suh, l.up.suh}, {x_rot, x_rot + xn}});
            GlExl3Batch<> bm;
            bm.add(l.gate, x_rot,      part, kDfH, kDfI, sg);
            bm.add(l.up,   x_rot + xn, pu,   kDfH, kDfI, sg);
            launch_gl_exl3_batch<B>(st, bm, sm_count);
            gl_swiglu_part_rot_kernel<<<dim3(kDfI / 128, B), 32, 0, st>>>(
                part, pu, l.gate.svh, l.up.svh, l.down.suh, x_rot, sg, B);
            sub_mul(st, l.down, kDfI);
            prev = &l.down;
            prev_base = l.mbase;
        }
        step(st, prev, prev_base, norm, head_suh, head_rot);
        q8_mul(st, hp, hproj);
    }

    // cand/val: raw top-16 of slots 1..15 (rows 0..14)
    void record_select(cudaStream_t st, const int32_t* cand, const float* val, int32_t* toks) {
        gl_df_select_kernel<<<1, 512, 0, st>>>(cand, val, hproj, d_pred, d_succ, toks, prob, softcap_post);
    }

    void set_min_pos(int p, cudaStream_t st) {
        min_pos = p;
        cudaMemcpyAsync(d_min, &min_pos, sizeof(int), cudaMemcpyHostToDevice, st);
    }
};

} // namespace ember::glimmer
