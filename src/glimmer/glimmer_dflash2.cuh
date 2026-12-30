#pragma once
// Ember Muse-Glimmer-1.5-30B EXL3 DFlash-2 Block-16 Speculative Drafter.
// Loads Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-*bpw directly (0.91 GiB VRAM at 2.8 bpw + 197 MiB pinned host RAM):
//   - 5 sliding-window GQA layers (H=6656, I=19968, 32Q/8KV, head_dim=128, window=2048, theta=500000)
//   - EXL3 weights of the 5 layers + the shared lm_head run with INT8 activations (m16n8k32), fc with FP16. Drafts only have
//     to be likely: every token is verified by the FP16 target
//   - K/V rings in Q8_0 (one FP16 scale per 32 dims)
//   - The 15 slots are predicted in parallel; the rank-256 selector then grows a best-first tree of candidates (GlTree)
//   - The projections of the dynamic 2-tap grouped convolutions (kernel_size=2, group_size=16) are quantized on load from
//     F16/BF16 to tiled INT4, the rank-256 selector projection to INT8 (DfQ8)
//   - Rank-256 predecessor & successor codebooks stay in CUDA-mapped pinned host RAM (197 MiB, 0 VRAM)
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
constexpr int   kDfMask      = 201818;
constexpr int   kDfAttnSplit = 8;    // 8 KV heads x 8 splits = 64 CTAs (1 wave on 70 SMs!)
constexpr float kDfEps       = 1e-5f;
constexpr float kDfTheta     = 500000.0f;

// Tiled matrix for the small F16/BF16 conv & selector projections, one scale per row. INT8, or INT4 for the ten conv
// projections: -53 MiB, and the acceptance rate does not change.
struct DfQ8 {
    const void*   w  = nullptr;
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

// Nibbles 0 and 1 of v (value + 8) -> half2, exact: 1024 + n, then -1032
__device__ __forceinline__ uint32_t gl_df_i4x2_half2(uint32_t v) {
    const uint32_t u = 0x64006400u | (v & 0xFu) | ((v & 0xF0u) << 12);
    constexpr uint32_t bias = 0xE408E408u; // -1032
    const half2 h = __hadd2(*reinterpret_cast<const half2*>(&u), *reinterpret_cast<const half2*>(&bias));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// y[16, N] = W[N, K] @ x[16, K], x in gl_store_xrot layout. Weights are read once for all 16 rows.
// Grid: N / 16, 512 threads; each of the 16 warps owns 1/16 of the K-tile pairs.
template <bool Q4, int WARPS = 16>
__global__ __launch_bounds__(WARPS * 32, Q4 ? (512 / (WARPS * 32) > 3 ? 3 : 512 / (WARPS * 32)) : 1)
void gl_df_q8_mma_kernel(DfQ8 W, const half* __restrict__ xh, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int pairs = W.K >> 5, per = (pairs + WARPS - 1) / WARPS;
    const int p0 = warp * per, p1 = min(p0 + per, pairs);
    constexpr int kStep = Q4 ? 32 : 64;
    const uint2* w = static_cast<const uint2*>(W.w) + ((size_t)blockIdx.x * pairs + p0) * kStep + lane;
    const uint4* x = reinterpret_cast<const uint4*>(xh + (size_t)group * W.K + p0 * 32) + tid4;
    const size_t x_hi = (size_t)W.K;
    float d[2][4] = {};
    if (p0 < p1) {
        uint2 wt_cur[2], wt_nxt[2];
        uint4 xt_cur[2], xt_nxt[2];
        wt_cur[0] = gl_ldg_ef_u2(reinterpret_cast<const uint32_t*>(w));
        if constexpr (!Q4) wt_cur[1] = gl_ldg_ef_u2(reinterpret_cast<const uint32_t*>(w + 32));
        xt_cur[0] = __ldg(x); xt_cur[1] = __ldg(x + x_hi);
        #pragma unroll 1
        for (int p = p0; p < p1; ++p) {
            if (p + 1 < p1) {
                w += kStep; x += 4;
                wt_nxt[0] = gl_ldg_ef_u2(reinterpret_cast<const uint32_t*>(w));
                if constexpr (!Q4) wt_nxt[1] = gl_ldg_ef_u2(reinterpret_cast<const uint32_t*>(w + 32));
                xt_nxt[0] = __ldg(x); xt_nxt[1] = __ldg(x + x_hi);
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t a0, a1, a2, a3;
                if constexpr (Q4) {
                    const uint32_t n = t ? wt_cur[0].y : wt_cur[0].x;
                    a0 = gl_df_i4x2_half2(n);       a1 = gl_df_i4x2_half2(n >> 8);
                    a2 = gl_df_i4x2_half2(n >> 16); a3 = gl_df_i4x2_half2(n >> 24);
                } else {
                    a0 = gl_df_i8x2_half2(wt_cur[t].x, 0x4140u); a1 = gl_df_i8x2_half2(wt_cur[t].x, 0x4342u);
                    a2 = gl_df_i8x2_half2(wt_cur[t].y, 0x4140u); a3 = gl_df_i8x2_half2(wt_cur[t].y, 0x4342u);
                }
                #pragma unroll
                for (int q = 0; q < 2; ++q)
                    gl_mma_m16n8k16_f16(d[q][0], d[q][1], d[q][2], d[q][3], a0, a1, a2, a3,
                                        t ? xt_cur[q].z : xt_cur[q].x, t ? xt_cur[q].w : xt_cur[q].y);
            }
            wt_cur[0] = wt_nxt[0]; if constexpr (!Q4) wt_cur[1] = wt_nxt[1];
            xt_cur[0] = xt_nxt[0]; xt_cur[1] = xt_nxt[1];
        }
    }
    __shared__ float4 part[2][WARPS][32];
    #pragma unroll
    for (int q = 0; q < 2; ++q) part[q][warp][lane] = make_float4(d[q][0], d[q][1], d[q][2], d[q][3]);
    __syncthreads();
    if (warp < 2) {
        float4 a = part[warp][0][lane];
        #pragma unroll
        for (int i = 1; i < WARPS; ++i) {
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
//   head_xq[r - 1] = INT8 H_128(x * head_suh), r >= 1   (final norm only: row 0 of the block is never selected)
// Grid: kDfB, 416 threads.
struct GlDfStep {
    const float *part = nullptr, *coef = nullptr, *base = nullptr;
    const half  *svh  = nullptr;
    int          split = 1;
    float       *h = nullptr, *x = nullptr;
    const float *w = nullptr;
    half        *xh = nullptr;
    const half  *head_suh = nullptr;
    int8_t      *head_xq = nullptr;
    float       *head_xs = nullptr;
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
    float v[4][4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float4 w = *reinterpret_cast<const float4*>(a.w + col(g));
        v[g][0] = h[g].x * s * w.x; v[g][1] = h[g].y * s * w.y; v[g][2] = h[g].z * s * w.z; v[g][3] = h[g].w * s * w.w;
        *reinterpret_cast<float4*>(a.x + (size_t)r * kDfH + col(g)) = make_float4(v[g][0], v[g][1], v[g][2], v[g][3]);
        gl_store_xrot(a.xh + (size_t)r * kDfH, col(g), v[g]);
    }
    if (a.head_xq && r > 0) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 su = gl_load_h4(a.head_suh + col(g));
            v[g][0] *= su.x; v[g][1] *= su.y; v[g][2] *= su.z; v[g][3] *= su.w;
            ember::exl3::warp_hadamard_128(v[g]);
        }
        __shared__ float cm[kDfH / 128];
        gl_put_row_q8<kDfH / 128, 4>(v, warp * 4, cm, a.head_xq, a.head_xs, r - 1);
    }
}

// xq[i][r] = INT8 H_128(conv(x, side 0)[r] * suh[i]). Grid: dim3(split * N_ROT, kDfB), 256 threads.
constexpr int kDfRotBuf = kDfH / 128; // chunks; also holds one of >= 3 splits of the wider down_proj input
template <int N_ROT>
struct GlDfConvRot {
    const float *x, *coef, *base;
    const half  *suh[N_ROT];
    int8_t      *xq[N_ROT];
    float       *xs[N_ROT];
    int          split;
};
template <int N_ROT>
__global__ __launch_bounds__(256)
void gl_df_conv_rot_kernel(GlDfConvRot<N_ROT> a) {
    __shared__ __align__(16) float buf[kDfRotBuf * 128];
    const int r = blockIdx.y, i = blockIdx.x / a.split, lane = threadIdx.x & 31;
    // Select pointer via constant branches so nvcc never spills the param struct arrays to local memory.
    const half* suh = a.suh[0];
    int8_t*     xq  = a.xq[0];
    float*      xs  = a.xs[0];
    if constexpr (N_ROT > 1) { if (i == 1) { suh = a.suh[1]; xq = a.xq[1]; xs = a.xs[1]; } }
    if constexpr (N_ROT > 2) { if (i == 2) { suh = a.suh[2]; xq = a.xq[2]; xs = a.xs[2]; } }
    gl_put_split_q8([&](int c, float (&v)[4]) {
        const int col = c * 128 + lane * 4;
        const float4* xr = reinterpret_cast<const float4*>(a.x + (size_t)r * kDfH + col);
        const float4 cur = *xr, prev = r ? *(xr - kDfH / 4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f), su = gl_load_h4(suh + col);
        const float4 y = gl_df_conv4(cur, prev, a.coef, a.base, r, col, 0);
        v[0] = y.x * su.x; v[1] = y.y * su.y; v[2] = y.z * su.z; v[3] = y.w * su.w;
        ember::exl3::warp_hadamard_128(v);
    }, kDfH / 128, blockIdx.x % a.split, a.split, buf, xq, xs, kDfB, r);
}

// silu(gate) * up -> INT8 down_proj input. Grid: dim3(split_out, kDfB), 256 threads.
__global__ __launch_bounds__(256)
void gl_df_swiglu_rot_kernel(
    const float* __restrict__ gate_part, const float* __restrict__ up_part, const half* __restrict__ gate_svh,
    const half* __restrict__ up_svh, const half* __restrict__ down_suh, int8_t* __restrict__ xq, float* __restrict__ xs,
    int split_in, int split_out) {
    __shared__ __align__(16) float buf[kDfRotBuf * 128];
    const int r = blockIdx.y, lane = threadIdx.x & 31;
    gl_put_split_q8([&](int c, float (&v)[4]) {
        const int col = c * 128 + lane * 4;
        float g[4];
        gl_reduce_rot_out(gate_part, gate_svh, split_in, kDfB, kDfI, r, col, g);
        gl_reduce_rot_out(up_part,   up_svh,   split_in, kDfB, kDfI, r, col, v);
        const float4 su = gl_load_h4(down_suh + col);
        v[0] *= g[0] / (1.0f + expf(-g[0])) * su.x;
        v[1] *= g[1] / (1.0f + expf(-g[1])) * su.y;
        v[2] *= g[2] / (1.0f + expf(-g[2])) * su.z;
        v[3] *= g[3] / (1.0f + expf(-g[3])) * su.w;
        ember::exl3::warp_hadamard_128(v);
    }, kDfI / 128, blockIdx.x, split_out, buf, xq, xs, kDfB, r);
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

// K/V ring of one layer in Q8_0, one block: [2 (K, V), kDfRing, 8, 128] int8, then [2, kDfRing, 8, 4] half scales
constexpr size_t kDfKvQ     = (size_t)kDfRing * kDfKvDim;                         // int8 per K or V
constexpr size_t kDfKvBytes = 2 * kDfKvQ + 2 * (size_t)kDfRing * kDfKv * 4 * 2;
struct GlDfRing {
    int8_t* b;
    __device__ __forceinline__ int8_t* q(int v, int slot, int head) const { return b + v * kDfKvQ + ((size_t)slot * kDfKv + head) * kDfD; }
    __device__ __forceinline__ half*  sc(int v, int slot, int head) const {
        return reinterpret_cast<half*>(b + 2 * kDfKvQ) + ((size_t)(v * kDfRing + slot) * kDfKv + head) * 4;
    }
};

// K/V partials of one row and KV head -> norm + RoPE (K only) -> ring.
struct GlDfKv {
    const float *pk, *pv;       // [split, rows, 1024]
    const half  *svk, *svv;
    const float *kn;
    GlDfRing     ring;
};
__device__ __forceinline__ void gl_df_store_q8(const GlDfRing& ring, int side, int slot, int head, const float (&v)[4]) {
    const int lane = threadIdx.x & 31;
    float mx = gl_amax4(v);
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const half  hs  = __float2half_rn(mx * (1.0f / 127.0f));
    const float sc  = __half2float(hs), inv = sc > 0.0f ? 1.0f / sc : 0.0f; // the rounded scale: +-128 is clamped below
    if ((lane & 7) == 0) ring.sc(side, slot, head)[lane >> 3] = hs;
    uint32_t w = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) w |= (uint32_t)(max(-127, min(127, __float2int_rn(v[j] * inv))) & 255) << (j * 8);
    reinterpret_cast<uint32_t*>(ring.q(side, slot, head))[lane] = w;
}
__device__ __forceinline__ void gl_df_put_kv(const GlDfKv& a, int split, int rows, int r, int head, int pos) {
    const int col = head * kDfD + (threadIdx.x & 31) * 4, slot = pos % kDfRing;
    float v[4];
    gl_reduce_rot_out(a.pk, a.svk, split, rows, kDfKvDim, r, col, v);
    gl_df_norm_rope(v, a.kn, pos);
    gl_df_store_q8(a.ring, 0, slot, head, v);
    gl_reduce_rot_out(a.pv, a.svv, split, rows, kDfKvDim, r, col, v);
    gl_df_store_q8(a.ring, 1, slot, head, v);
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
    #pragma unroll
    for (int i = 0; i < 2 * kDfLayers; ++i) {
        const half* suh_i = a.suh[i];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 su = gl_load_h4(suh_i + col(g));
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

// Tensor Core sliding-window attention for DFlash-2 Q8_0 KV rings:
//   8 KV heads x 4 Q heads x 16 block rows. Each warp owns 4 rows x 4 Q heads = 16 queries (one full m16n8k32 A tile),
//   so 4 warps (128 threads) read each 16-key tile ONCE. Q*K^T uses INT8 m16n8k32, P*V uses FP16 m16n8k16.
//   Grid: dim3(kDfKv * kDfAttnSplit, 1), 128 threads.
__global__ __launch_bounds__(128, 4)
void gl_df_attn8_kernel(
    const float* __restrict__   q,
    GlDfRing                    ring,
    float* __restrict__         part_o,
    float* __restrict__         part_ml,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_min_pos,
    bool                        is_causal) {
    const int split = blockIdx.x % kDfAttnSplit;
    const int kh    = blockIdx.x / kDfAttnSplit;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int grp   = lane >> 2, t4 = lane & 3;

    const int pos  = *d_pos;
    const int last = pos + kDfB - 1;
    const int lo   = max(max(*d_min_pos, pos - (kDfWindow - 1)), 0);
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float kLogP  = 6.931471805599453f;   // 1024x keeps P clear of FP16 subnormals

    const int r0 = warp * 4 + (grp >> 2), r1 = r0 + 2;
    const int h0 = kh * 4 + (grp & 3);
    const int qp0 = pos + r0, qp1 = pos + r1;

    // Quantize Q fragment [16 queries, 128 dims] into INT8 per 32-dim group for m16n8k32
    uint32_t qf[8][2];
    float    qs[4][2];
    {
        const float* qa0 = q + (size_t)r0 * kDfQDim + h0 * kDfD + t4 * 4;
        const float* qa1 = q + (size_t)r1 * kDfQDim + h0 * kDfD + t4 * 4;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            #pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const float* qp = ri ? qa1 : qa0;
                const float4 x = *reinterpret_cast<const float4*>(qp + g * 32);
                const float4 y = *reinterpret_cast<const float4*>(qp + g * 32 + 16);
                const float u[4] = {x.x, x.y, x.z, x.w}, w[4] = {y.x, y.y, y.z, y.w};
                float mx = fmaxf(gl_amax4(u), gl_amax4(w));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2)), 1e-12f);
                qs[g][ri] = mx * (kScale / 127.0f);
                const float iq = 127.0f / mx;
                uint32_t pu = 0u, pw = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    pu |= (uint32_t)(__float2int_rn(u[i] * iq) & 255) << (i * 8);
                    pw |= (uint32_t)(__float2int_rn(w[i] * iq) & 255) << (i * 8);
                }
                qf[g * 2][ri] = pu; qf[g * 2 + 1][ri] = pw;
            }
        }
    }

    __shared__ __align__(8) uint32_t s_k[16][34];    // [key][dim/4] int8x4
    __shared__ __align__(8) uint32_t s_v[128][9];    // [dim][key/2] half2
    __shared__ __align__(16) float   s_ks[16][4];    // K scales per key, 32-dim group

    float o[16][4] = {};
    float mx0 = -1e30f, mx1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    // 128 threads load 16 keys x 128 bytes in ONE coalesced uint4 per thread!
    const int ki = warp * 4 + (lane >> 3); // 0..15
    const int wg = lane & 7;               // 0..7 (16 bytes each)
    const int tile_end = last >> 4;
    int t0 = lo >> 4;
    t0 += (split - t0 % kDfAttnSplit + kDfAttnSplit) % kDfAttnSplit;

    for (int tile = t0; tile <= tile_end; tile += kDfAttnSplit) {
        const int p = tile * 16 + ki;
        uint4 rk = make_uint4(0, 0, 0, 0), rv = make_uint4(0, 0, 0, 0);
        float ksc = 0.0f, vsc = 0.0f;
        if (p >= lo && p <= last) {
            const int slot = p % kDfRing;
            rk = __ldg(reinterpret_cast<const uint4*>(ring.q(0, slot, kh) + wg * 16));
            rv = __ldg(reinterpret_cast<const uint4*>(ring.q(1, slot, kh) + wg * 16));
            ksc = __half2float(__ldg(ring.sc(0, slot, kh) + (wg >> 1)));
            vsc = __half2float(__ldg(ring.sc(1, slot, kh) + (wg >> 1)));
        }
        s_k[ki][wg * 4 + 0] = rk.x; s_k[ki][wg * 4 + 1] = rk.y;
        s_k[ki][wg * 4 + 2] = rk.z; s_k[ki][wg * 4 + 3] = rk.w;
        if ((wg & 1) == 0) s_ks[ki][wg >> 1] = ksc;

        // Pack V into s_v[dim][ki/2] half2: lane xor 8 holds the other key of the pair!
        const uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
        const bool odd = (ki & 1) != 0;
        const int pair = ki >> 1;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const float fv = (float)(int)(int8_t)((rw[wi] >> (bi * 8)) & 255u) * vsc;
                const float peer = __shfl_xor_sync(0xffffffffu, fv, 8);
                if (!odd) {
                    const half2 h = __floats2half2_rn(fv, peer);
                    s_v[wg * 16 + wi * 4 + bi][pair] = *reinterpret_cast<const uint32_t*>(&h);
                }
            }
        }
        __syncthreads();

        float s[2][4] = {};
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int k0 = n * 8 + t4 * 2, k1 = k0 + 1;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t bx = s_k[n * 8 + grp][g * 8 + t4];
                const uint32_t by = s_k[n * 8 + grp][g * 8 + 4 + t4];
                int d[4] = {};
                gl_mma_m16n8k32_s8(d, qf[g * 2][0], qf[g * 2][1], qf[g * 2 + 1][0], qf[g * 2 + 1][1], bx, by);
                const float ks0 = s_ks[k0][g], ks1 = s_ks[k1][g];
                s[n][0] += (float)d[0] * qs[g][0] * ks0;
                s[n][1] += (float)d[1] * qs[g][0] * ks1;
                s[n][2] += (float)d[2] * qs[g][1] * ks0;
                s[n][3] += (float)d[3] * qs[g][1] * ks1;
            }
        }
        const int p0 = tile * 16;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int pk = p0 + n * 8 + t4 * 2 + i;
                if (pk < lo || pk > last || (is_causal && pk > qp0) || pk <= qp0 - kDfWindow) s[n][i] = -3e30f;
                if (pk < lo || pk > last || (is_causal && pk > qp1) || pk <= qp1 - kDfWindow) s[n][i + 2] = -3e30f;
            }
        }
        float m0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
        float m1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
        #pragma unroll
        for (int x = 1; x <= 2; x <<= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, x));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, x));
        }
        if (__any_sync(0xffffffffu, m0 > mx0 || m1 > mx1)) {
            const float f0 = m0 > mx0 ? expf(mx0 - m0) : 1.0f, f1 = m1 > mx1 ? expf(mx1 - m1) : 1.0f;
            #pragma unroll
            for (int n = 0; n < 16; ++n) { o[n][0] *= f0; o[n][1] *= f0; o[n][2] *= f1; o[n][3] *= f1; }
            l0 *= f0; l1 *= f1;
            mx0 = fmaxf(mx0, m0); mx1 = fmaxf(mx1, m1);
        }
        uint32_t pa[4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const float e0 = expf(s[n][0] - mx0 + kLogP), e1 = expf(s[n][1] - mx0 + kLogP);
            const float e2 = expf(s[n][2] - mx1 + kLogP), e3 = expf(s[n][3] - mx1 + kLogP);
            l0 += e0 + e1; l1 += e2 + e3;
            pa[n * 2]     = gl_h2(e0, e1);
            pa[n * 2 + 1] = gl_h2(e2, e3);
        }
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int dcol = n * 8 + grp;
            const uint32_t bx = s_v[dcol][t4];
            const uint32_t by = s_v[dcol][t4 + 4];
            gl_mma_m16n8k16_f16(o[n][0], o[n][1], o[n][2], o[n][3], pa[0], pa[1], pa[2], pa[3], bx, by);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    const size_t at0 = ((size_t)r0 * kDfHeads + h0) * kDfAttnSplit + split;
    const size_t at1 = ((size_t)r1 * kDfHeads + h0) * kDfAttnSplit + split;
    float2* p0 = reinterpret_cast<float2*>(part_o + at0 * kDfD) + t4;
    float2* p1 = reinterpret_cast<float2*>(part_o + at1 * kDfD) + t4;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        p0[n * 4] = make_float2(o[n][0], o[n][1]);
        p1[n * 4] = make_float2(o[n][2], o[n][3]);
    }
    if (t4 == 0) {
        *reinterpret_cast<float2*>(part_ml + at0 * 2) = make_float2(mx0, l0);
        *reinterpret_cast<float2*>(part_ml + at1 * 2) = make_float2(mx1, l1);
    }
}

// Merge attention splits and rotate for o_proj: xq[r] = INT8 H_128(softmax_merge(part_o) * o_suh).
// Grid: dim3(split, kDfB), 256 threads.
__global__ __launch_bounds__(256)
void gl_df_attn_merge_rot_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const half* __restrict__ o_suh,
    int8_t* __restrict__ xq, float* __restrict__ xs, int split) {
    __shared__ __align__(16) float buf[kDfRotBuf * 128];
    const int r = blockIdx.y, lane = threadIdx.x & 31;
    gl_put_split_q8([&](int h, float (&v)[4]) {
        const float4 o  = gl_merge_attn(part_o, part_ml, ((size_t)r * kDfHeads + h) * kDfAttnSplit, kDfAttnSplit);
        const float4 su = gl_load_h4(o_suh + h * kDfD + lane * 4);
        v[0] = o.x * su.x; v[1] = o.y * su.y; v[2] = o.z * su.z; v[3] = o.w * su.w;
        ember::exl3::warp_hadamard_128(v);
    }, kDfHeads, blockIdx.x, split, buf, xq, xs, kDfB, r);
}

constexpr int kDfSlots = kDfB - 1; // drafted slots 1..15, stored as rows 0..14 of logits / candidates

// Codebook rows of all 15 x 16 candidates, host -> VRAM: rows[0 = successor, 1 = predecessor][slot - 1][c][256].
// One parallel gather, so that the tree walk below never waits for PCIe. Grid: 2 * kDfSlots, 512 threads.
__global__ void gl_df_gather_kernel(
    const int32_t* __restrict__ cand, const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, uint16_t* __restrict__ rows) {
    const int side = blockIdx.x & 1, s = blockIdx.x >> 1, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint16_t* src = (side ? pred : succ) + (size_t)cand[s * kDfTop + c] * kDfRank;
    reinterpret_cast<uint4*>(rows + (size_t)((side * kDfSlots + s) * kDfTop + c) * kDfRank)[lane] = reinterpret_cast<const uint4*>(src)[lane];
}

// Parameters of the next draft
struct GlDraftCtl {
    float    beta;       // selector score -> probability that the target continues with this candidate = softmax(beta * score)
    float    beta_slope; // optional per-depth linear shift: beta(d) = max(0.1, beta + beta_slope * d)
    float    q_beta;     // > 0: children are sampled from softmax(q_beta * score); 0: the best ones are taken (greedy target)
    uint64_t seed;
};
// What the host needs to know about a draft, read back in one copy
struct GlDraft {
    int32_t toks[kMaxVer];
    float   prob[kMaxVer];               // expected probability that the walk reaches node m
    GlTree  tree;
    // Sampled trees: the proposal distribution of every node's children, for exact rejection sampling on the host
    int32_t cand[kDfSlots][kDfTop];      // candidates at depth d + 1
    float   q[kMaxVer][kDfTop];          // weights of cand[depth[n]] as children of node n
    uint8_t pick[kMaxVer];               // node m is candidate pick[m] of its parent
};

// Uniform in [0, 1): splitmix64 of (seed, i)
__device__ __forceinline__ float gl_df_uniform(uint64_t seed, int i) {
    uint64_t z = seed + (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (float)(uint32_t)((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
}

// Best-first speculative tree over the top-16 candidates of slots 1..15.
// A node at depth d scores the 16 candidates of slot d + 1 with the rank-256 selector (its own token is the predecessor);
// softmax(beta * score) is taken as the probability that the target continues with that candidate. Every step adds the
// candidate with the highest cumulative probability over all nodes, so the first W nodes are the W-node tree with the
// largest expected acceptance, for every W at once. `linear` keeps only the best child: the plain greedy chain.
// cand/val come from gl_topk_merge_kernel (stride kDfTop per row, row = slot - 1) and hold RAW lm_head outputs.
// Sampled trees (ctl->q_beta > 0): a node has one open option, its next child, which is worth the expected probability of a
// child drawn from q without replacement. The token is drawn AFTER the option has been chosen, and prob[m] is that expectation:
// neither the shape of the tree nor prob[m] knows the token of node m, which is what makes rejection sampling exact.
// Out: d->toks, prob, tree, cand, q, pick; toks (again, input of the verify pass). Grid: 1, 512 threads (16 warps = 16 candidates).
__global__ __launch_bounds__(512)
void gl_df_tree_kernel(
    const int32_t* __restrict__ cand, const float* __restrict__ val, const float* __restrict__ hproj,
    const uint16_t* __restrict__ pred, const uint16_t* __restrict__ rows, const GlDraftCtl* __restrict__ ctl,
    int32_t* __restrict__ toks, GlTree* __restrict__ tree, GlDraft* __restrict__ out, bool softcap_post, bool linear) {
    constexpr int N = kDraftRows;
    __shared__ float   key[kDfRank], score[kDfTop], front[N * kDfTop], bv[N * kDfTop / 32], np[N];
    __shared__ int     bi[N * kDfTop / 32], depth[N], row_of[N];
    __shared__ float   qw[N][kDfTop], opt[N]; // sampled trees: weights of the children not drawn yet, value of the next one
    __shared__ uint8_t anc[N][kTreeDepth];
    const int tid = threadIdx.x, c = tid >> 5, lane = tid & 31;
    const float beta = ctl->beta, beta_slope = ctl->beta_slope, q_beta = ctl->q_beta;
    const bool  sampled = q_beta > 0.0f;
    if (tid == 0) { depth[0] = 0; row_of[0] = -1; np[0] = 1.0f; out->toks[0] = toks[0]; out->prob[0] = 1.0f; out->pick[0] = 0; }
    if (tid < kDfSlots * kDfTop) out->cand[tid / kDfTop][tid % kDfTop] = cand[tid];
    // Sampled trees keep P(target takes candidate k behind node n) in front[n][k]. Expectation for the next child of n:
    auto option = [&](int n) {
        float w = 0.0f, e = 0.0f;
        #pragma unroll
        for (int k = 0; k < kDfTop; ++k) { w += qw[n][k]; e += qw[n][k] * front[n * kDfTop + k]; }
        return w > 0.0f ? np[n] * e / w : -1.0f;
    };
    if (tid < kTreeDepth) anc[0][tid] = 0;
    __syncthreads();
    #pragma unroll 1
    for (int n = 0;; ++n) {
        const int d = depth[n];
        if (tid < kTreeDepth) tree->anc[n][tid] = anc[n][tid];
        if (tid < kTreeDepth) out->tree.anc[n][tid] = anc[n][tid];
        if (tid == 0) { tree->depth[n] = d; out->tree.depth[n] = d; }
        if (n == N - 1) break;
        if (d < kDfSlots) { // children of node n: candidates of slot d + 1
            const uint16_t* pr = row_of[n] < 0 ? pred + (size_t)toks[0] * kDfRank : rows + (size_t)(kDfSlots * kDfTop + row_of[n]) * kDfRank;
            if (tid < kDfRank) key[tid] = gl_bf16(pr[tid]) * hproj[(size_t)(d + 1) * kDfRank + tid];
            const uint4 w = reinterpret_cast<const uint4*>(rows + (size_t)(d * kDfTop + c) * kDfRank)[lane];
            __syncthreads();
            const uint32_t wp[4] = {w.x, w.y, w.z, w.w};
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                dot += gl_bf16((uint16_t)(wp[i] & 0xFFFFu)) * key[lane * 8 + 2 * i] + gl_bf16((uint16_t)(wp[i] >> 16)) * key[lane * 8 + 2 * i + 1];
            dot = gl_wsum(dot);
            if (lane == 0) {
                // The pairwise term lives in raw logit space: output_multiplier scales the sum, not just the lm_head part
                const float u = val[d * kDfTop + c];
                score[c] = softcap_post ? kSoftcap * tanhf((u + dot) * (kOutMult / kSoftcap))
                                        : kSoftcap * tanhf(u * (kOutMult / kSoftcap)) + dot * kOutMult;
            }
            __syncthreads();
            if (tid < kDfTop) {
                const float bd = fmaxf(0.1f, beta + beta_slope * (float)d);
                int b = 0;
                #pragma unroll
                for (int i = 1; i < kDfTop; ++i) if (score[i] > score[b]) b = i;
                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < kDfTop; ++i) sum += expf(bd * (score[i] - score[b]));
                const float pc = expf(bd * (score[tid] - score[b])) / sum;
                front[n * kDfTop + tid] = sampled ? pc : (linear && tid != b) ? -1.0f : np[n] * pc;
                if (sampled) out->q[n][tid] = qw[n][tid] = expf(q_beta * (score[tid] - score[b]));
            }
        } else if (tid < kDfTop) {
            front[n * kDfTop + tid] = -1.0f;
            qw[n][tid] = 0.0f;
        }
        __syncthreads();
        if (sampled) {
            if (tid == 0) {
                opt[n] = option(n);
                int u = 0;
                for (int i = 1; i <= n; ++i) if (opt[i] > opt[u]) u = i;
                float w = 0.0f;
                #pragma unroll
                for (int k = 0; k < kDfTop; ++k) w += qw[u][k];
                float r = gl_df_uniform(ctl->seed, n) * w;
                int k = -1;
                for (int i = 0; i < kDfTop; ++i) {
                    if (qw[u][i] <= 0.0f) continue;
                    k = i;
                    if (r < qw[u][i]) break;
                    r -= qw[u][i];
                }
                const int du = depth[u], tok = cand[du * kDfTop + k];
                out->prob[n + 1] = opt[u];
                out->pick[n + 1] = (uint8_t)k;
                out->toks[n + 1] = toks[n + 1] = tok;
                depth[n + 1]  = du + 1;
                row_of[n + 1] = du * kDfTop + k;
                np[n + 1]     = np[u] * front[u * kDfTop + k];
                for (int j = 0; j < kTreeDepth; ++j) anc[n + 1][j] = j <= du ? anc[u][j] : (uint8_t)(n + 1);
                qw[u][k] = 0.0f;
                opt[u] = linear ? -1.0f : option(u);
            }
            __syncthreads();
            continue;
        }
        // Best open candidate; ties go to the lower index
        if (tid < N * kDfTop) {
            float v = tid < (n + 1) * kDfTop ? front[tid] : -2.0f;
            int   i = tid;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float pv = __shfl_xor_sync(0xffffffffu, v, o);
                const int   pi = __shfl_xor_sync(0xffffffffu, i, o);
                if (pv > v || (pv == v && pi < i)) { v = pv; i = pi; }
            }
            if (lane == 0) { bv[c] = v; bi[c] = i; }
        }
        __syncthreads();
        if (tid == 0) {
            int b = 0;
            #pragma unroll
            for (int i = 1; i < N * kDfTop / 32; ++i) if (bv[i] > bv[b]) b = i;
            const int at = bi[b], u = at / kDfTop, k = at % kDfTop, du = depth[u];
            front[at]     = -1.0f;
            depth[n + 1]  = du + 1;
            row_of[n + 1] = du * kDfTop + k;
            np[n + 1]     = bv[b];
            out->prob[n + 1] = bv[b];
            out->toks[n + 1] = toks[n + 1] = cand[du * kDfTop + k];
            for (int j = 0; j < kTreeDepth; ++j) anc[n + 1][j] = j <= du ? anc[u][j] : (uint8_t)(n + 1);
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
        int8_t *kv = nullptr; // [kDfKvBytes], see GlDfRing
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
    half  *x_rot = nullptr;     // [2 * kDfLayers * kDfB, kDfH]: ctx k/v inputs of all layers; also fc input and INT8 block inputs
    float *xs    = nullptr;     // [3, kMaxSplit, kDfB] scales of the INT8 inputs
    uint16_t *cand_rows = nullptr; // [2, 15, 16, 256] codebook rows of the candidates
    uint16_t *mask_emb = nullptr; // [kDfH] VRAM copy of the mask token embedding (owned)
    GlDraftCtl *d_ctl = nullptr; // (owned)
    int32_t  *d_min = nullptr;  // (owned)
    int       sm_count = 70;

    int  min_pos      = 0;
    int  df_split_gu  = 4; // EMBER_DF_SPLIT_GU: 1..4 (4 = 624 CTAs on 70 SMs, -0.14 ms on 5L_block!)
    int  df_q8_warps  = 8; // EMBER_DF_Q8_WARPS: 4, 8, or 16 (8 = 256t, -0.056ms @ 2K)
    bool is_causal    = false;
    bool softcap_post = true;
    bool linear       = false; // EMBER_DFLASH2_TREE=0: verify the greedy chain instead of the tree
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
        const char* tr_env = std::getenv("EMBER_DFLASH2_TREE");
        linear = tr_env && tr_env[0] == '0';
        if (const char* sg = std::getenv("EMBER_DF_SPLIT_GU")) df_split_gu = std::max(1, std::min(4, std::atoi(sg)));
        if (const char* qw = std::getenv("EMBER_DF_Q8_WARPS")) df_q8_warps = std::atoi(qw);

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

        auto load_q8 = [&](DfQ8& q, const std::string& name, int N, int K, bool q4) -> bool {
            std::vector<float> r;
            if (!read_f32_vec(name, r) || r.size() != (size_t)N * K) return false;
            const int tk = K / 16;
            std::vector<int8_t> w(r.size());
            std::vector<float> sc(N);
            for (int n = 0; n < N; ++n) {
                const float* row = r.data() + (size_t)n * K;
                float mx = 1e-9f;
                for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(row[k]));
                auto quant = [&](float v, float s) { return q4 ? std::min(7.0f, std::max(-7.0f, std::nearbyint(v / s))) : std::nearbyint(v / s); };
                sc[n] = mx / 127.0f;
                if (q4) { // clipping outliers pays off with 15 levels: take the scale with the least squared error
                    float best = 1e30f;
                    for (int c = 0; c < 12; ++c) {
                        const float s = mx / (7.0f + 0.35f * c);
                        float e2 = 0.0f;
                        for (int k = 0; k < K; ++k) { const float e = quant(row[k], s) * s - row[k]; e2 += e * e; }
                        if (e2 < best) { best = e2; sc[n] = s; }
                    }
                }
                const int half_row = (n & 15) >> 3, group = n & 7;
                for (int k = 0; k < K; ++k) {
                    const int c = k & 15, lane = group * 4 + ((c & 7) >> 1);
                    const int slot = ((c >> 3) * 2 + half_row) * 2 + (c & 1);
                    w[((size_t)(n >> 4) * tk + (k >> 4)) * 256 + lane * 8 + slot] = (int8_t)quant(row[k], sc[n]);
                }
            }
            if (q4) { // K tiles 2p and 2p + 1 become the two words of a uint2 per lane
                std::vector<int8_t> p(w.size() / 2, 0);
                for (size_t i = 0; i < w.size(); ++i) {
                    const size_t tile = i >> 8, lane = (i >> 3) & 31, slot = i & 7;
                    p[(tile >> 1) * 256 + lane * 8 + (tile & 1) * 4 + (slot >> 1)] |= (int8_t)((w[i] + 8) << ((slot & 1) * 4));
                }
                w.swap(p);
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
            !load_q8(hp, "candidate_selector.hidden_projection.weight", kDfRank, kDfH, false) ||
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
                !load_q8(l.acoef, p + "attention_conv.kernel_projection.weight", kDfCoef, kDfH, true) ||
                !load_q8(l.mcoef, p + "mlp_conv.kernel_projection.weight", kDfCoef, kDfH, true) ||
                !load_vec(l.abase, p + "attention_conv.base_kernel", 4 * kDfH) ||
                !load_vec(l.mbase, p + "mlp_conv.base_kernel", 4 * kDfH) ||
                !load_vec(l.n1, p + "input_layernorm.weight", kDfH) ||
                !load_vec(l.n2, p + "post_attention_layernorm.weight", kDfH) ||
                !load_vec(l.qn, a + "q_norm.weight", kDfD) ||
                !load_vec(l.kn, a + "k_norm.weight", kDfD) ||
                !dev_alloc(l.kv, kDfKvBytes)) {
                free_all();
                return false;
            }
        }

        ready = dev_alloc(d_ctl, 1) && dev_alloc(d_min, 1) && dev_alloc(mask_emb, kDfH);

        std::fprintf(stderr,
                     "[glimmer-df2] %s: %.2f GiB VRAM (EXL3=%.2f GiB + conv/KV=%.3f GiB, scratch in target overlay) + 197 MiB host codebooks (causal=%d softcap_post=%d)\n",
                     ready ? "READY" : "FAILED",
                     vram / (double)(1ULL << 30),
                     exl3_arena_bytes / (double)(1ULL << 30),
                     (vram - exl3_arena_bytes) / (double)(1ULL << 30),
                     (int)is_causal, (int)softcap_post);
        return ready;
    }

    static constexpr size_t kDfPart = (size_t)kDfB * std::max({kMaxSplit * (kDfQDim + 2 * kDfKvDim), kMaxSplit * kDfH, 4 * 2 * kDfI,
                                                               kMaxSplit * 2 * kDfLayers * kDfKvDim});

    static constexpr size_t scratch_floats() { // upper bound of what bind_scratch() takes, including alignment
        constexpr size_t B = kDfB;
        return B * (3 * kDfH + kDfCoef + kDfQDim + kDfHeads * kDfAttnSplit * (kDfD + 2) + kDfRank) + kDfLayers * B * kDfH + kDfPart +
               3 * kMaxSplit * B + 2 * kDfSlots * kDfTop * kDfRank / 2 + 12 * 64;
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
        take(xs, 3 * kMaxSplit * B); take(cand_rows, (size_t)2 * kDfSlots * kDfTop * kDfRank);
        return at <= floats &&
               cudaMemcpy(mask_emb, embd_host + (size_t)kDfMask * kDfH, kDfH * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
    }

    // INT8 inputs of the current stage: up to 3 matrices side by side
    int8_t* xq(int i) const { return reinterpret_cast<int8_t*>(x_rot) + (size_t)i * kDfB * kDfH; }
    float*  xsc(int i) const { return xs + (size_t)i * kMaxSplit * kDfB; }

    // Single-matrix stage: xq(0) -> split-K partials
    void sub_mul(cudaStream_t st, const Exl3Linear& W, int K, int split) {
        GlExl3Batch<> b;
        b.add(W, xq(0), part, K, kDfH, split, xsc(0));
        launch_gl_exl3_batch<kDfB, true>(st, b);
    }

    template <bool Q4>
    void q8_mul(cudaStream_t st, const DfQ8& W, float* out) {
        if constexpr (Q4) {
            if (df_q8_warps == 4)      gl_df_q8_mma_kernel<true, 4><<<W.N / 16, 128, 0, st>>>(W, xh, out);
            else if (df_q8_warps == 8) gl_df_q8_mma_kernel<true, 8><<<W.N / 16, 256, 0, st>>>(W, xh, out);
            else                       gl_df_q8_mma_kernel<true, 16><<<W.N / 16, 512, 0, st>>>(W, xh, out);
        } else {
            gl_df_q8_mma_kernel<false, 16><<<W.N / 16, 512, 0, st>>>(W, xh, out);
        }
    }

    // Inject up to M committed context tokens into all 5 layers' KV rings; token m has the target taps [row_map[m], 5 * 6656].
    template <int M>
    void record_context(cudaStream_t st, const float* taps, const int32_t* d_pos, const int* valid_rows, const int* row_map) {
        gl_exl3_rot_in_f16_kernel<<<dim3(kDfTapDim / 128, M), 32, 0, st>>>(taps, fc.suh, x_rot, kDfTapDim, valid_rows, row_map);
        GlDfCtxRot c;
        c.split = gl_pick_split(kDfH, sm_count);
        GlExl3Batch<> bf;
        bf.add(fc, x_rot, part, kDfTapDim, kDfH, c.split);
        launch_gl_exl3_batch<M>(st, bf);

        const int sp = gl_pick_split(2 * kDfLayers * kDfKvDim, sm_count);
        const size_t n = (size_t)sp * M * kDfKvDim, xn = (size_t)M * kDfH;
        c.part = part; c.svh = fc.svh; c.rows = M; c.w = hidden_norm; c.rot = x_rot; c.valid_rows = valid_rows;
        GlExl3Batch<2 * kDfLayers> b;
        GlDfCtxKv kv;
        for (int i = 0; i < kDfLayers; ++i) {
            const Layer& l = L[i];
            c.suh[2 * i] = l.k.suh; c.suh[2 * i + 1] = l.v.suh;
            GlDfKv& o = kv.l[i];
            o.pk = part + 2 * i * n; o.pv = part + (2 * i + 1) * n;
            o.svk = l.k.svh; o.svv = l.v.svh; o.kn = l.kn; o.ring = {l.kv};
            b.add(l.k, x_rot + 2 * i * xn,       part + 2 * i * n,       kDfH, kDfKvDim, sp);
            b.add(l.v, x_rot + (2 * i + 1) * xn, part + (2 * i + 1) * n, kDfH, kDfKvDim, sp);
        }
        gl_df_ctx_rot_kernel<<<M, kResThreads, 0, st>>>(c);
        launch_gl_exl3_batch<M>(st, b);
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
                if (side) { o.pv = part; o.svv = W.svh; }
                else      { o.pk = part; o.svk = W.svh; o.kn = L[i].kn; o.ring = {L[i].kv}; }
            }
            gl_df_ctx_rot_q8_kernel<<<kWideM, kResThreads, 0, st>>>(c);
            launch_gl_wide_batch(st, b);
        }
        gl_df_ctx_store_kernel<<<dim3(kDfKv, kWideM, kDfLayers), 32, 0, st>>>(kv, 1, kWideM, d_pos, valid_rows);
    }

    // Residual update from `sub`'s partials through conv side 1 (nullptr right after embedding), then norm into x / xh.
    void step(cudaStream_t st, const Exl3Linear* sub, const float* base, const float* w,
              const half* head_suh = nullptr, int8_t* head_xq = nullptr, float* head_xs = nullptr, int split = 0) {
        GlDfStep a;
        a.h = h; a.x = x; a.xh = xh; a.w = w; a.head_suh = head_suh; a.head_xq = head_xq; a.head_xs = head_xs;
        if (sub) {
            a.part = part; a.svh = sub->svh; a.coef = coef; a.base = base; a.split = split;
            gl_df_step_kernel<true><<<kDfB, kResThreads, 0, st>>>(a);
        } else {
            gl_df_step_kernel<false><<<kDfB, kResThreads, 0, st>>>(a);
        }
    }

    // Run 5-layer block-16 diffusion forward; leaves the lm_head input of slots 1..15 (rotated by head_suh, INT8) in
    // head_xq [15, 6656] / head_xs [15] and the selector projection in hproj [16, 256].
    void record_block(cudaStream_t st, const uint16_t* embd_mapped, const int32_t* toks, const int32_t* d_pos,
                      const half* head_suh, int8_t* head_xq, float* head_xs) {
        constexpr int B = kDfB;
        const int sq = gl_pick_split(kDfQDim + 2 * kDfKvDim, sm_count), sg = df_split_gu > 0 ? df_split_gu : gl_pick_split(2 * kDfI, sm_count, 2),
                  sh = gl_pick_split(kDfH, sm_count), sd = std::max(sh, 3); // 3 splits of down_proj's K fit kDfRotBuf
        float* pk = part + (size_t)sq * B * kDfQDim;
        float* pv = pk + (size_t)sq * B * kDfKvDim;
        float* pu = part + (size_t)sg * B * kDfI;

        gl_df_embed_kernel<<<dim3(kDfH / 256, B), 256, 0, st>>>(embd_mapped, mask_emb, toks, h);
        const Exl3Linear* prev = nullptr;
        const float* prev_base = nullptr;
        for (int i = 0; i < kDfLayers; ++i) {
            const Layer& l = L[i];
            step(st, prev, prev_base, l.n1, nullptr, nullptr, nullptr, sd);
            q8_mul<true>(st, l.acoef, coef);
            gl_df_conv_rot_kernel<3><<<dim3(3 * sq, B), 256, 0, st>>>(
                GlDfConvRot<3>{x, coef, l.abase, {l.q.suh, l.k.suh, l.v.suh}, {xq(0), xq(1), xq(2)}, {xsc(0), xsc(1), xsc(2)}, sq});
            GlExl3Batch<> bq;
            bq.add(l.q, xq(0), part, kDfH, kDfQDim,  sq, xsc(0));
            bq.add(l.k, xq(1), pk,   kDfH, kDfKvDim, sq, xsc(1));
            bq.add(l.v, xq(2), pv,   kDfH, kDfKvDim, sq, xsc(2));
            launch_gl_exl3_batch<B, true>(st, bq);
            gl_df_qkv_prep_kernel<<<dim3(kDfHeads + kDfKv, B), 32, 0, st>>>(
                part, l.q.svh, l.qn, q, GlDfKv{pk, pv, l.k.svh, l.v.svh, l.kn, {l.kv}}, sq, d_pos);
            gl_df_attn8_kernel<<<kDfKv * kDfAttnSplit, 128, 0, st>>>(q, GlDfRing{l.kv}, po, pml, d_pos, d_min, is_causal);
            gl_df_attn_merge_rot_kernel<<<dim3(sh, B), 256, 0, st>>>(po, pml, l.o.suh, xq(0), xsc(0), sh);
            sub_mul(st, l.o, kDfQDim, sh);

            step(st, &l.o, l.abase, l.n2, nullptr, nullptr, nullptr, sh);
            q8_mul<true>(st, l.mcoef, coef);
            gl_df_conv_rot_kernel<2><<<dim3(2 * sg, B), 256, 0, st>>>(
                GlDfConvRot<2>{x, coef, l.mbase, {l.gate.suh, l.up.suh}, {xq(0), xq(1)}, {xsc(0), xsc(1)}, sg});
            GlExl3Batch<> bm;
            bm.add(l.gate, xq(0), part, kDfH, kDfI, sg, xsc(0));
            bm.add(l.up,   xq(1), pu,   kDfH, kDfI, sg, xsc(1));
            launch_gl_exl3_batch<B, true>(st, bm);
            gl_df_swiglu_rot_kernel<<<dim3(sd, B), 256, 0, st>>>(part, pu, l.gate.svh, l.up.svh, l.down.suh, xq(0), xsc(0), sg, sd);
            sub_mul(st, l.down, kDfI, sd);
            prev = &l.down;
            prev_base = l.mbase;
        }
        step(st, prev, prev_base, norm, head_suh, head_xq, head_xs, sd);
        q8_mul<false>(st, hp, hproj);
    }

    // cand/val: raw top-16 of slots 1..15 (rows 0..14). toks[0] = anchor.
    void record_tree(cudaStream_t st, const int32_t* cand, const float* val, int32_t* toks, GlTree* tree, GlDraft* out) {
        gl_df_gather_kernel<<<2 * kDfSlots, 512, 0, st>>>(cand, d_pred, d_succ, cand_rows);
        gl_df_tree_kernel<<<1, 512, 0, st>>>(cand, val, hproj, d_pred, cand_rows, d_ctl, toks, tree, out, softcap_post, linear);
    }

    void set_min_pos(int p, cudaStream_t st) {
        min_pos = p;
        cudaMemcpyAsync(d_min, &min_pos, sizeof(int), cudaMemcpyHostToDevice, st);
    }
};

} // namespace ember::glimmer
