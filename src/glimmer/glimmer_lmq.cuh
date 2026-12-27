#pragma once
// Optional draft-only Lloyd-Max 2-bit / 3-bit quantized copy of target lm_head for DFlash-2 lm_head15.
// 100% LOSSLESS: only proposes draft top-16 candidates; target verifies every token with full 6.0 bpw lm_head!
// Zero extra disk bytes (quantized directly on GPU from lm_head.trellis in ~0.15s at startup).
// Zero shared memory & zero __syncwarp() in GEMM: stores codes directly in m16n8k32 A-fragment order,
// decoded via 1 PTX prmt.b32 per 4 weights against optimal Gaussian Lloyd-Max 4- or 8-entry int8 LUTs.
//
// VRAM:
//   1-bit: 202112 * 6656 * 1/8 = 160.4 MiB + 0.8 MiB row scales (mean(|w|) scale, cos ~ 0.806, ~0.21 ms screen!)
//   2-bit: 202112 * 6656 * 2/8 = 320.5 MiB + 0.8 MiB row scales (cos ~ 0.941, ~0.38 ms on RTX 5070 Ti)
//   3-bit: 202112 * 6656 * 3/8 = 480.7 MiB + 0.8 MiB row scales (cos ~ 0.983, ~0.57 ms on RTX 5070 Ti)

#include "glimmer_kernels.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace ember::glimmer {

struct GlDraftLmQ {
    int       bits   = 0;        // 0 = disabled, 1 = 1-bit sign (packed K=64), 2 = 2-bit, 3 = 3-bit
    int       K      = kH;
    int       N      = 0;
    uint32_t* d_lo2  = nullptr;  // 1b: [K/64, N/16, 32] (2 K-pairs per u32); 2b/3b: [K/32, N/16, 32]
    uint16_t* d_hi1  = nullptr;  // [K/32, N/16, 32] (3-bit only: 1 uint16_t per lane = 16x MSB bits)
    float*    d_scl  = nullptr;  // [N] per-row dequant scale (converts int8 LUT -> float weight before H_128)
    size_t    vram   = 0;

    void free_all() {
        if (d_lo2) cudaFree(d_lo2);
        if (d_hi1) cudaFree(d_hi1);
        if (d_scl) cudaFree(d_scl);
        d_lo2 = nullptr; d_hi1 = nullptr; d_scl = nullptr; vram = 0; bits = 0;
    }
};

// Signed int8 Gaussian Lloyd-Max codebooks:
//   2-bit (cos=0.9410): {-1.5104, -0.4528, +0.4528, +1.5104} * 70.86 => {-107, -32, +32, +107}
//   3-bit (cos=0.9826): {-2.1519, -1.3439, -0.7560, -0.2451, +0.2451, +0.7560, +1.3439, +2.1519} * 55.76
//                       => {-120, -75, -42, -14, +14, +42, +75, +120}
__device__ __forceinline__ uint32_t lmq_quant2_16(const float (&w)[16], float inv_rms, uint16_t& hi_unused) {
    (void)hi_unused;
    uint32_t out = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float z = w[i] * inv_rms;
        const uint32_t c = (z >= 0.0f) ? ((z >= 0.9816f) ? 3u : 2u)
                                       : ((z <= -0.9816f) ? 0u : 1u);
        out |= (c << (2 * i));
    }
    return out;
}

__device__ __forceinline__ uint32_t lmq_quant3_16(const float (&w)[16], float inv_rms, uint16_t& hi_out) {
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float z = w[i] * inv_rms;
        uint32_t c;
        if (z < 0.0f) {
            c = (z < -1.0500f) ? ((z < -1.7479f) ? 0u : 1u) : ((z < -0.5005f) ? 2u : 3u);
        } else {
            c = (z >  1.0500f) ? ((z >  1.7479f) ? 7u : 6u) : ((z >  0.5005f) ? 5u : 4u);
        }
        lo |= ((c & 3u) << (2 * i));
        hi |= ((c >> 2) << i);
    }
    hi_out = (uint16_t)hi;
    return lo;
}

__device__ __forceinline__ void lmq_unpack_f16_pair(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, float (&out)[8]) {
    // Same order as Q4wWindow::decode_s8: lo = {a0.lo, a0.hi, a2.lo, a2.hi}, hi = {a1.lo, a1.hi, a3.lo, a3.hi}
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a0));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&a2));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&a1));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&a3));
    out[0] = f0.x; out[1] = f0.y; out[2] = f2.x; out[3] = f2.y;
    out[4] = f1.x; out[5] = f1.y; out[6] = f3.x; out[7] = f3.y;
}

// Pass 1: accumulate per-row sum of squares from EXL3 lm_head (all 10 bit-widths supported, typically w16=96).
// Grid: dim3(N/16, K/32), 32 threads (1 warp per 16x32 tile pair).
template <int K_BITS, bool HALF>
__global__ __launch_bounds__(32)
void gl_lmq_row_ss_kernel(const uint32_t* __restrict__ trellis, float* __restrict__ row_ss, int K, int N) {
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32, NW = Win::NW;
    const int tn = blockIdx.x, tkp = blockIdx.y, lane = threadIdx.x;
    const int group = lane >> 2, tiles_n = N >> 4;
    const Win win(lane);
    float ss_lo = 0.0f, ss_hi = 0.0f;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t* g = trellis + ((size_t)(tkp * 2 + t) * tiles_n + tn) * T;
        uint32_t w[NW];
        #pragma unroll
        for (int i = 0; i < NW; ++i) w[i] = __ldg(g + win.at[i]);
        uint32_t a0, a1, a2, a3;
        win.decode_f16(w, a0, a1, a2, a3);
        float f[8];
        lmq_unpack_f16_pair(a0, a1, a2, a3, f);
        ss_lo += f[0]*f[0] + f[1]*f[1] + f[2]*f[2] + f[3]*f[3];
        ss_hi += f[4]*f[4] + f[5]*f[5] + f[6]*f[6] + f[7]*f[7];
    }
    // 4 lanes share each row inside the tile (group = row % 8)
    ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 1); ss_lo += __shfl_xor_sync(0xffffffffu, ss_lo, 2);
    ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 1); ss_hi += __shfl_xor_sync(0xffffffffu, ss_hi, 2);
    if ((lane & 3) == 0) {
        atomicAdd(row_ss + tn * 16 + group,     ss_lo);
        atomicAdd(row_ss + tn * 16 + group + 8, ss_hi);
    }
}

__global__ __launch_bounds__(256)
void gl_lmq_finalize_rms_kernel(float* __restrict__ rms, float* __restrict__ scl, int K, int N, float q_gain) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    const float r = sqrtf(rms[n] * (1.0f / (float)K) + 1e-12f);
    rms[n] = r;
    scl[n] = r / q_gain;
}

// Pass 2: quantize lm_head into m16n8k32 A-fragment order.
template <int K_BITS, bool HALF, int Q_BITS>
__global__ __launch_bounds__(32)
void gl_lmq_pack_kernel(
    const uint32_t* __restrict__ trellis, const float* __restrict__ row_rms,
    uint32_t* __restrict__ lo2_out, uint16_t* __restrict__ hi1_out, int K, int N) {
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32, NW = Win::NW;
    const int tn = blockIdx.x, tkp = blockIdx.y, lane = threadIdx.x;
    const int group = lane >> 2, tiles_n = N >> 4;
    const Win win(lane);
    float w16[16];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t* g = trellis + ((size_t)(tkp * 2 + t) * tiles_n + tn) * T;
        uint32_t w[NW];
        #pragma unroll
        for (int i = 0; i < NW; ++i) w[i] = __ldg(g + win.at[i]);
        uint32_t a0, a1, a2, a3;
        win.decode_f16(w, a0, a1, a2, a3);
        float f[8];
        lmq_unpack_f16_pair(a0, a1, a2, a3, f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) w16[t * 8 + j] = f[j];
    }
    const float inv_lo = 1.0f / row_rms[tn * 16 + group];
    const float inv_hi = 1.0f / row_rms[tn * 16 + group + 8];
    // Pack lo=0..3, hi=4..7, t=1 lo=8..11, hi=12..15 with per-row RMS
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const bool is_hi_row = ((i & 7) >= 4);
        const float z = w16[i] * (is_hi_row ? inv_hi : inv_lo);
        uint32_t c;
        if constexpr (Q_BITS == 2) {
            c = (z >= 0.0f) ? ((z >= 0.9816f) ? 3u : 2u) : ((z <= -0.9816f) ? 0u : 1u);
        } else {
            if (z < 0.0f) c = (z < -1.0500f) ? ((z < -1.7479f) ? 0u : 1u) : ((z < -0.5005f) ? 2u : 3u);
            else          c = (z >  1.0500f) ? ((z >  1.7479f) ? 7u : 6u) : ((z >  0.5005f) ? 5u : 4u);
            hi |= ((c >> 2) << i);
        }
        lo |= ((c & 3u) << (2 * i));
    }
    const size_t idx = ((size_t)tkp * tiles_n + tn) * 32 + lane;
    lo2_out[idx] = lo;
    if constexpr (Q_BITS == 3) hi1_out[idx] = (uint16_t)hi;
}

// 1-bit row stats: accumulate exact sum(|w|) per row (minimizes ||w - a * sign(w)||_2^2).
template <int K_BITS, bool HALF>
__global__ __launch_bounds__(32)
void gl_lmq_row_mad_kernel(const uint32_t* __restrict__ trellis, float* __restrict__ row_abs, int K, int N) {
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32, NW = Win::NW;
    const int tn = blockIdx.x, tkp = blockIdx.y, lane = threadIdx.x;
    const int group = lane >> 2, tiles_n = N >> 4;
    const Win win(lane);
    float s_lo = 0.0f, s_hi = 0.0f;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t* g = trellis + ((size_t)(tkp * 2 + t) * tiles_n + tn) * T;
        uint32_t w[NW];
        #pragma unroll
        for (int i = 0; i < NW; ++i) w[i] = __ldg(g + win.at[i]);
        uint32_t a0, a1, a2, a3;
        win.decode_f16(w, a0, a1, a2, a3);
        float f[8];
        lmq_unpack_f16_pair(a0, a1, a2, a3, f);
        s_lo += fabsf(f[0]) + fabsf(f[1]) + fabsf(f[2]) + fabsf(f[3]);
        s_hi += fabsf(f[4]) + fabsf(f[5]) + fabsf(f[6]) + fabsf(f[7]);
    }
    s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 1); s_lo += __shfl_xor_sync(0xffffffffu, s_lo, 2);
    s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 1); s_hi += __shfl_xor_sync(0xffffffffu, s_hi, 2);
    if ((lane & 3) == 0) {
        atomicAdd(row_abs + tn * 16 + group,     s_lo);
        atomicAdd(row_abs + tn * 16 + group + 8, s_hi);
    }
}

__global__ __launch_bounds__(256)
void gl_lmq_finalize_mad_kernel(const float* __restrict__ row_abs, float* __restrict__ scl, int K, int N, float q_gain) {
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    scl[n] = (row_abs[n] * (1.0f / (float)K)) / q_gain;
}

// 1-bit pack: 2 consecutive K-pairs (K=64) into one uint32_t per lane (100% coalesced 128B warp loads!).
template <int K_BITS, bool HALF>
__global__ __launch_bounds__(32)
void gl_lmq_pack1_kernel(const uint32_t* __restrict__ trellis, uint32_t* __restrict__ lo1_out, int K, int N) {
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32, NW = Win::NW;
    const int tn = blockIdx.x, tk2 = blockIdx.y, lane = threadIdx.x;
    const int tiles_n = N >> 4;
    const Win win(lane);
    uint32_t out = 0u;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t* g = trellis + ((size_t)(tk2 * 4 + t) * tiles_n + tn) * T;
        uint32_t w[NW];
        #pragma unroll
        for (int i = 0; i < NW; ++i) w[i] = __ldg(g + win.at[i]);
        uint32_t a0, a1, a2, a3;
        win.decode_f16(w, a0, a1, a2, a3);
        float f[8];
        lmq_unpack_f16_pair(a0, a1, a2, a3, f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (f[j] >= 0.0f) out |= (1u << (t * 8 + j));
    }
    lo1_out[((size_t)tk2 * tiles_n + tn) * 32 + lane] = out;
}

inline bool build_draft_lmq(GlDraftLmQ& q, const Exl3Linear& lm_head, int K, int N, int bits, cudaStream_t st = 0) {
    q.free_all();
    if (bits != 1 && bits != 2 && bits != 3) return false;
    q.bits = bits; q.K = K; q.N = N;
    const size_t n_words = (bits == 1) ? ((size_t)(K >> 6) * (N >> 4) * 32) : ((size_t)(K >> 5) * (N >> 4) * 32);
    float* d_rms = nullptr;
    if (cudaMalloc(&q.d_lo2, n_words * 4) != cudaSuccess ||
        (bits == 3 && cudaMalloc(&q.d_hi1, n_words * 2) != cudaSuccess) ||
        cudaMalloc(&q.d_scl, (size_t)N * 4) != cudaSuccess ||
        cudaMalloc(&d_rms, (size_t)N * 4) != cudaSuccess) {
        if (d_rms) cudaFree(d_rms);
        q.free_all();
        return false;
    }
    cudaMemsetAsync(d_rms, 0, (size_t)N * 4, st);
    const dim3 grid(N >> 4, K >> 5);
    const dim3 grid1(N >> 4, K >> 6);
    bool ok = true;
    #define LMQ_CASE(W16, KB, HLF) case W16: \
        if (bits == 1) { \
            gl_lmq_row_mad_kernel<KB, HLF><<<grid, 32, 0, st>>>(lm_head.trellis, d_rms, K, N); \
            gl_lmq_finalize_mad_kernel<<<(N + 255) / 256, 256, 0, st>>>(d_rms, q.d_scl, K, N, 100.0f); \
            gl_lmq_pack1_kernel<KB, HLF><<<grid1, 32, 0, st>>>(lm_head.trellis, q.d_lo2, K, N); \
        } else { \
            gl_lmq_row_ss_kernel<KB, HLF><<<grid, 32, 0, st>>>(lm_head.trellis, d_rms, K, N); \
            gl_lmq_finalize_rms_kernel<<<(N + 255) / 256, 256, 0, st>>>(d_rms, q.d_scl, K, N, bits == 2 ? 70.86f : 55.76f); \
            if (bits == 2) gl_lmq_pack_kernel<KB, HLF, 2><<<grid, 32, 0, st>>>(lm_head.trellis, d_rms, q.d_lo2, nullptr, K, N); \
            else           gl_lmq_pack_kernel<KB, HLF, 3><<<grid, 32, 0, st>>>(lm_head.trellis, d_rms, q.d_lo2, q.d_hi1, K, N); \
        } \
        break;
    switch (lm_head.w16) {
        LMQ_CASE(64, 4, false) LMQ_CASE(72, 4, true)
        LMQ_CASE(80, 5, false) LMQ_CASE(96, 6, false)
        LMQ_CASE(112, 7, false) LMQ_CASE(128, 8, false)
        default: ok = false; break;
    }
    #undef LMQ_CASE
    cudaStreamSynchronize(st);
    cudaFree(d_rms);
    if (!ok) { q.free_all(); return false; }
    q.vram = n_words * (bits == 3 ? 6 : 4) + (size_t)N * 4;
    std::fprintf(stderr, "[GLIMMER] Draft lm_head%d-bit READY: %.1f MiB VRAM (100%% lossless verify)\n",
                 bits, q.vram / 1048576.0);
    return true;
}

__device__ __forceinline__ uint32_t lmq_prmt4_1b(uint32_t b4) {
    // LUT: 0=-100(0x9C), 1=+100(0x64)
    const uint32_t sel = (b4 & 1u) | (((b4 >> 1) & 1u) << 4) | (((b4 >> 2) & 1u) << 8) | (((b4 >> 3) & 1u) << 12);
    return __byte_perm(0x0000649Cu, 0u, sel);
}

__device__ __forceinline__ uint32_t lmq_prmt4_2b(uint32_t lo_nib) {
    // LUT: 0=-107(0x95), 1=-32(0xE0), 2=+32(0x20), 3=+107(0x6B)
    constexpr uint32_t kLut = 0x6B20E095u;
    const uint32_t sel = (lo_nib & 3u) | (((lo_nib >> 2) & 3u) << 4)
                       | (((lo_nib >> 4) & 3u) << 8) | (((lo_nib >> 6) & 3u) << 12);
    return __byte_perm(kLut, 0u, sel);
}

__device__ __forceinline__ uint32_t lmq_prmt4_3b(uint32_t lo_nib, uint32_t hi_nib) {
    // LUT: 0=-120(0x88), 1=-75(0xB5), 2=-42(0xD6), 3=-14(0xF2), 4=+14(0x0E), 5=+42(0x2A), 6=+75(0x4B), 7=+120(0x78)
    constexpr uint32_t kLutLo = 0xF2D6B588u, kLutHi = 0x784B2A0Eu;
    const uint32_t sel = ((lo_nib & 3u)        | ((hi_nib & 1u) << 2))
                       | ((((lo_nib >> 2) & 3u) | (((hi_nib >> 1) & 1u) << 2)) << 4)
                       | ((((lo_nib >> 4) & 3u) | (((hi_nib >> 2) & 1u) << 2)) << 8)
                       | ((((lo_nib >> 6) & 3u) | (((hi_nib >> 3) & 1u) << 2)) << 12);
    return __byte_perm(kLutLo, kLutHi, sel);
}

// Draft-only INT2/INT3 m16n8k32 lm_head15 GEMM + fused H_128 + svh (no softcap, raw logits for selector).
// Zero SMEM in K loop, zero __syncwarp(), 1 or 2 coalesced evict_first loads per lane per K=32 pair!
// When BLK_MAX=true: skips writing the 12 MB full logits tensor and writes only per-128-col-block maxes (94 KB in L2)
// for fast exact 6-bit block-union rescoring.
template <int Q_BITS, int M_ROWS, bool BLK_MAX = false>
__global__ __launch_bounds__(256, 4)
void gl_lmq_mma_kernel(
    const int8_t* __restrict__   x_rot,
    const float* __restrict__    xs,
    const uint32_t* __restrict__ w_lo2,
    const uint16_t* __restrict__ w_hi1,
    const float* __restrict__    row_scl,
    const half* __restrict__     svh,
    float* __restrict__          y_out,
    int K_dim, int N_dim) {
    constexpr int PASSES = (M_ROWS + 7) / 8, C = kMmaCols;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int tn = (blockIdx.x * 8 + warp) * C;
    const int tiles_n = N_dim >> 4, n_kp = K_dim >> 5;
    int d[C][PASSES][4] = {};

    if (tn * 16 < N_dim) {
        const size_t stride = (size_t)tiles_n * 32;
        const uint32_t* gp = w_lo2 + (size_t)tn * 32 + lane;
        const uint16_t* hp = (Q_BITS == 3) ? (w_hi1 + (size_t)tn * 32 + lane) : nullptr;
        const uint2* xp = reinterpret_cast<const uint2*>(x_rot + (size_t)group * K_dim) + tid4;
        const uint32_t x_hi = (uint32_t)K_dim;
        if constexpr (Q_BITS == 1) {
            const int n_kp2 = K_dim >> 6;
            #pragma unroll 1
            for (int kp2 = 0; kp2 < n_kp2; ++kp2) {
                uint2 xv0[PASSES], xv1[PASSES];
                #pragma unroll
                for (int q = 0; q < PASSES; ++q) {
                    xv0[q] = make_uint2(0u, 0u); xv1[q] = make_uint2(0u, 0u);
                    if (q * 8 + group < M_ROWS) {
                        xv0[q] = __ldg(xp + q * x_hi);
                        xv1[q] = __ldg(xp + q * x_hi + 4);
                    }
                }
                xp += 8;
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    const uint32_t bits = gl_ldg_ef_u32(gp + c * 32);
                    const uint32_t a0 = lmq_prmt4_1b(bits),       a1 = lmq_prmt4_1b(bits >> 4);
                    const uint32_t a2 = lmq_prmt4_1b(bits >> 8),  a3 = lmq_prmt4_1b(bits >> 12);
                    const uint32_t b0 = lmq_prmt4_1b(bits >> 16), b1 = lmq_prmt4_1b(bits >> 20);
                    const uint32_t b2 = lmq_prmt4_1b(bits >> 24), b3 = lmq_prmt4_1b(bits >> 28);
                    #pragma unroll
                    for (int q = 0; q < PASSES; ++q) {
                        gl_mma_m16n8k32_s8(d[c][q], a0, a1, a2, a3, xv0[q].x, xv0[q].y);
                        gl_mma_m16n8k32_s8(d[c][q], b0, b1, b2, b3, xv1[q].x, xv1[q].y);
                    }
                }
                gp += stride;
            }
        } else {
            #pragma unroll 1
            for (int kp = 0; kp < n_kp; ++kp) {
                uint2 xv[PASSES];
                #pragma unroll
                for (int q = 0; q < PASSES; ++q) {
                    xv[q] = make_uint2(0u, 0u);
                    if (q * 8 + group < M_ROWS) xv[q] = __ldg(xp + q * x_hi);
                }
                xp += 4;
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    const uint32_t lo = gl_ldg_ef_u32(gp + c * 32);
                    uint32_t s8[4];
                    if constexpr (Q_BITS == 2) {
                        s8[0] = lmq_prmt4_2b(lo);
                        s8[1] = lmq_prmt4_2b(lo >> 8);
                        s8[2] = lmq_prmt4_2b(lo >> 16);
                        s8[3] = lmq_prmt4_2b(lo >> 24);
                    } else {
                        const uint32_t hi = (uint32_t)__ldg(hp + c * 32);
                        s8[0] = lmq_prmt4_3b(lo,       hi);
                        s8[1] = lmq_prmt4_3b(lo >> 8,  hi >> 4);
                        s8[2] = lmq_prmt4_3b(lo >> 16, hi >> 8);
                        s8[3] = lmq_prmt4_3b(lo >> 24, hi >> 12);
                    }
                    #pragma unroll
                    for (int q = 0; q < PASSES; ++q) gl_mma_m16n8k32_s8(d[c][q], s8[0], s8[1], s8[2], s8[3], xv[q].x, xv[q].y);
                }
                gp += stride;
                if constexpr (Q_BITS == 3) hp += stride;
            }
        }
    }

    __shared__ float s_out[8 * kMmaBlockN];
    const int m0 = tid4 * 2;
    const int col_base = blockIdx.x * kMmaBlockN;
    const int n_blks = N_dim >> 7;
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const int cn = (warp * C + c) * 16 + group;
            const float r0 = (col_base + cn < N_dim)     ? row_scl[col_base + cn]     : 0.0f;
            const float r8 = (col_base + cn + 8 < N_dim) ? row_scl[col_base + cn + 8] : 0.0f;
            float* o = s_out + m0 * kMmaBlockN + cn;
            o[0]              = (float)d[c][q][0] * r0;
            o[8]              = (float)d[c][q][2] * r8;
            o[kMmaBlockN]     = (float)d[c][q][1] * r0;
            o[kMmaBlockN + 8] = (float)d[c][q][3] * r8;
        }
        __syncthreads();
        const int m = q * 8 + warp;
        if (m < M_ROWS) {
            const float unit = xs[m];
            #pragma unroll
            for (int h = 0; h < kMmaBlockN / 128; ++h) {
                const int col = col_base + h * 128 + lane * 4;
                if (col >= N_dim) break;
                const float4 sc = gl_load_h4(svh + col);
                const float* so = s_out + warp * kMmaBlockN + h * 128 + lane * 4;
                float v[4] = {so[0], so[1], so[2], so[3]};
                ember::exl3::warp_hadamard_128(v);
                const float y0 = v[0] * sc.x * unit, y1 = v[1] * sc.y * unit;
                const float y2 = v[2] * sc.z * unit, y3 = v[3] * sc.w * unit;
                if constexpr (BLK_MAX) {
                    float bm = -1e30f;
                    if (col + 0 < kVocab) bm = fmaxf(bm, y0);
                    if (col + 1 < kVocab) bm = fmaxf(bm, y1);
                    if (col + 2 < kVocab) bm = fmaxf(bm, y2);
                    if (col + 3 < kVocab) bm = fmaxf(bm, y3);
                    bm = gl_wmax(bm);
                    if (lane == 0) y_out[(size_t)m * n_blks + (col >> 7)] = bm;
                } else {
                    *reinterpret_cast<float4*>(y_out + (size_t)m * N_dim + col) = make_float4(y0, y1, y2, y3);
                }
            }
        }
        if constexpr (PASSES > 1) __syncthreads();
    }
}

constexpr int kLmqMaxResBlks = 512;

// Pick top_b 128-column Hadamard blocks per drafted slot from blk_max[15, n_blks] and emit their deduplicated union.
// Grid: 1, 512 threads (warps 0..14 own slots 0..14).
__global__ __launch_bounds__(512)
void gl_lmq_pick_blks_kernel(
    const float* __restrict__ blk_max, int n_blks, int top_b,
    uint16_t* __restrict__ blk_list, int* __restrict__ blk_cnt) {
    __shared__ uint32_t s_flag[64]; // covers up to 2048 blocks (1579 used)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid < 64) s_flag[tid] = 0u;
    __syncthreads();

    if (warp < kDfSlots) {
        const float* row = blk_max + (size_t)warp * n_blks;
        uint32_t used0 = 0u, used1 = 0u; // bitmask of this lane's chosen blocks (j = 0..49 -> 1600 blocks)
        const int lim = min(top_b, 32);
        for (int k = 0; k < lim; ++k) {
            float bv = -1e30f;
            int bi = -1, bj = -1;
            #pragma unroll 4
            for (int j = 0; j < 50; ++j) {
                const int blk = j * 32 + lane;
                if (blk >= n_blks) break;
                const bool u = (j < 32) ? ((used0 >> j) & 1u) : ((used1 >> (j - 32)) & 1u);
                if (!u) {
                    const float v = __ldg(row + blk);
                    if (v > bv) { bv = v; bi = blk; bj = j; }
                }
            }
            float wv = bv; int wi = bi;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float pv = __shfl_xor_sync(0xffffffffu, wv, o);
                const int   pi = __shfl_xor_sync(0xffffffffu, wi, o);
                if (pv > wv || (pv == wv && pi < wi)) { wv = pv; wi = pi; }
            }
            if (wi >= 0 && bi == wi) {
                if (bj < 32) used0 |= (1u << bj);
                else         used1 |= (1u << (bj - 32));
                atomicOr(&s_flag[wi >> 5], 1u << (wi & 31));
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = 0;
        const int nw = (n_blks + 31) >> 5;
        for (int w = 0; w < nw && cnt < kLmqMaxResBlks; ++w) {
            uint32_t m = s_flag[w];
            while (m && cnt < kLmqMaxResBlks) {
                const int b = __ffs(m) - 1;
                blk_list[cnt++] = (uint16_t)(w * 32 + b);
                m &= (m - 1u);
            }
        }
        *blk_cnt = cnt;
    }
}

// Persistent grid-stride exact EXL3 INT8 TC rescore over ONLY the selected 128-column Hadamard blocks.
// 8 warps = 1 warp per 16-column tile (exact 128 columns = 1 Hadamard block!).
template <int K_BITS, bool HALF, int M_ROWS>
__global__ __launch_bounds__(256, 3)
void gl_lmq_rescore_exl3_kernel(
    const int8_t* __restrict__   x_rot,
    const float* __restrict__    xs,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh,
    const uint16_t* __restrict__ blk_list,
    const int* __restrict__      blk_cnt,
    float* __restrict__          res_vals, // [M_ROWS, kLmqMaxResBlks * 128]
    int K_dim, int N_dim) {
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32, NW = Win::NW, PASSES = (M_ROWS + 7) / 8;
    __shared__ __align__(8) uint32_t smem[8 * 128]; // 1 warp x 2 K-tiles x 64 u32 = 4 KB
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const Win win(lane);
    uint32_t* ws = smem + warp * 128;
    const int cnt = *blk_cnt;
    const int tiles_n = N_dim >> 4;
    const int len = K_dim >> 5;
    const uint32_t stride = (uint32_t)tiles_n * T;
    const uint32_t x_hi = (uint32_t)K_dim;
    const int m0 = tid4 * 2;
    const int out_stride = kLmqMaxResBlks * 128;

    for (int idx = blockIdx.x; idx < cnt; idx += gridDim.x) {
        const int blk = (int)blk_list[idx];
        const int tn = blk * 8 + warp;
        int d[PASSES][4] = {};
        const uint32_t* g = trellis + (size_t)tn * T;
        const uint2* xp = reinterpret_cast<const uint2*>(x_rot + (size_t)group * K_dim) + tid4;

        uint2 cw[2], nw[2];
        uint2 cx[PASSES], nx[PASSES];
        auto ld_pair = [&](uint2 (&pw)[2], uint2 (&px)[PASSES]) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t* gt = g + t * stride;
                pw[t] = make_uint2(0u, 0u);
                if constexpr (T <= 32) { if (lane < T)     pw[t].x = gl_ldg_ef_u32(gt + lane); }
                else                   { if (lane < T / 2) pw[t]   = gl_ldg_ef_u2(gt + lane * 2); }
            }
            g += 2 * stride;
            #pragma unroll
            for (int q = 0; q < PASSES; ++q) {
                px[q] = make_uint2(0u, 0u);
                if (q * 8 + group < M_ROWS) px[q] = __ldg(xp + q * x_hi);
            }
            xp += 4;
        };

        ld_pair(cw, cx);
        #pragma unroll 1
        for (int k = 1; k <= len; ++k) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                if constexpr (T <= 32) { if (lane < T)     ws[t * 64 + lane] = cw[t].x; }
                else                   { if (lane < T / 2) reinterpret_cast<uint2*>(ws + t * 64)[lane] = cw[t]; }
            }
            if (k < len) ld_pair(nw, nx);
            __syncwarp();
            uint32_t s8[4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t w[NW];
                #pragma unroll
                for (int n = 0; n < NW; ++n) w[n] = ws[t * 64 + win.at[n]];
                win.decode_s8(w, s8[2 * t], s8[2 * t + 1]);
            }
            #pragma unroll
            for (int q = 0; q < PASSES; ++q) gl_mma_m16n8k32_s8(d[q], s8[0], s8[1], s8[2], s8[3], cx[q].x, cx[q].y);
            __syncwarp();
            cw[0] = nw[0]; cw[1] = nw[1];
            #pragma unroll
            for (int q = 0; q < PASSES; ++q) cx[q] = nx[q];
        }

        float* s_out = reinterpret_cast<float*>(smem); // [8][128] = 1024 floats = smem size
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < PASSES; ++q) {
            float* o = s_out + m0 * 128 + warp * 16 + group;
            o[0]   = (float)d[q][0]; o[8]   = (float)d[q][2];
            o[128] = (float)d[q][1]; o[136] = (float)d[q][3];
            __syncthreads();
            const int m = q * 8 + warp;
            if (m < M_ROWS) {
                const float unit = xs[m] * ember::exl3::kCb8Scale;
                const int col = blk * 128 + lane * 4;
                const float4 sc = gl_load_h4(svh + col);
                const float* so = s_out + warp * 128 + lane * 4;
                float v[4] = {so[0], so[1], so[2], so[3]};
                ember::exl3::warp_hadamard_128(v);
                *reinterpret_cast<float4*>(res_vals + (size_t)m * out_stride + idx * 128 + lane * 4) =
                    make_float4(v[0] * sc.x * unit, v[1] * sc.y * unit, v[2] * sc.z * unit, v[3] * sc.w * unit);
            }
            if constexpr (PASSES > 1) __syncthreads();
        }
    }
}

// Exact sorted top-16 per drafted slot over ONLY the rescored blocks (fits in L1/L2, ~0.02 ms!).
// Grid: kDfSlots, 256 threads. Mutates res_vals in place to mark picked winners.
__global__ __launch_bounds__(256)
void gl_lmq_exact_topk_kernel(
    float* __restrict__          res_vals,
    const uint16_t* __restrict__ blk_list,
    const int* __restrict__      blk_cnt,
    float* __restrict__          out_v,
    int32_t* __restrict__        out_i) {
    const int m = blockIdx.x, tid = threadIdx.x;
    const int cnt = *blk_cnt, n_vals = cnt * 128;
    float* row = res_vals + (size_t)m * (kLmqMaxResBlks * 128);
    __shared__ float wv[8];
    __shared__ int   wi[8];
    for (int k = 0; k < kDfTop; ++k) {
        float bv = -1e30f;
        int   bl = 0;
        for (int i = tid; i < n_vals; i += 256) {
            const int tok = (int)blk_list[i >> 7] * 128 + (i & 127);
            if (tok >= kVocab) continue;
            const float v = row[i];
            if (v > bv) { bv = v; bl = i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int   pl = __shfl_xor_sync(0xffffffffu, bl, o);
            if (pv > bv || (pv == bv && pl < bl)) { bv = pv; bl = pl; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bl; }
        __syncthreads();
        if (tid == 0) {
            float mv = wv[0]; int ml = wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > mv || (wv[w] == mv && wi[w] < ml)) { mv = wv[w]; ml = wi[w]; }
            }
            row[ml] = -1e30f;
            out_v[m * kDfTop + k] = mv;
            out_i[m * kDfTop + k] = (int)blk_list[ml >> 7] * 128 + (ml & 127);
        }
        __syncthreads();
    }
}

inline void launch_gl_lmq_mma(cudaStream_t st, const GlDraftLmQ& q, const int8_t* x_rot, const float* xs,
                              const half* svh, float* y_out, int K, int N) {
    const int grid = (N + kMmaBlockN - 1) / kMmaBlockN;
    if (q.bits == 1)      gl_lmq_mma_kernel<1, kDfSlots, false><<<grid, 256, 0, st>>>(x_rot, xs, q.d_lo2, nullptr, q.d_scl, svh, y_out, K, N);
    else if (q.bits == 2) gl_lmq_mma_kernel<2, kDfSlots, false><<<grid, 256, 0, st>>>(x_rot, xs, q.d_lo2, nullptr, q.d_scl, svh, y_out, K, N);
    else                  gl_lmq_mma_kernel<3, kDfSlots, false><<<grid, 256, 0, st>>>(x_rot, xs, q.d_lo2, q.d_hi1, q.d_scl, svh, y_out, K, N);
}

// Reuses d_logits_m ([16, N] >= 3M floats) as workspace: zero extra VRAM!
inline void launch_gl_lmq_screen_rescore(
    cudaStream_t st, const GlDraftLmQ& q, const Exl3Linear& lm_head,
    const int8_t* x_rot, const float* xs, float* d_logits_m,
    float* tk_v, int32_t* tk_i, int K, int N, int top_b) {
    const int n_blks = N >> 7;
    float*    res_vals = d_logits_m;
    float*    blk_max  = res_vals + (size_t)kDfSlots * kLmqMaxResBlks * 128;
    uint16_t* blk_list = reinterpret_cast<uint16_t*>(blk_max + (size_t)kDfSlots * n_blks);
    int*      blk_cnt  = reinterpret_cast<int*>(blk_list + kLmqMaxResBlks);
    const int grid = (N + kMmaBlockN - 1) / kMmaBlockN;
    if (q.bits == 1)      gl_lmq_mma_kernel<1, kDfSlots, true><<<grid, 256, 0, st>>>(x_rot, xs, q.d_lo2, nullptr, q.d_scl, lm_head.svh, blk_max, K, N);
    else if (q.bits == 2) gl_lmq_mma_kernel<2, kDfSlots, true><<<grid, 256, 0, st>>>(x_rot, xs, q.d_lo2, nullptr, q.d_scl, lm_head.svh, blk_max, K, N);
    else                  gl_lmq_mma_kernel<3, kDfSlots, true><<<grid, 256, 0, st>>>(x_rot, xs, q.d_lo2, q.d_hi1, q.d_scl, lm_head.svh, blk_max, K, N);
    gl_lmq_pick_blks_kernel<<<1, 512, 0, st>>>(blk_max, n_blks, top_b, blk_list, blk_cnt);
    #define LMQ_RES_CASE(W16, KB, HLF) case W16: \
        gl_lmq_rescore_exl3_kernel<KB, HLF, kDfSlots><<<210, 256, 0, st>>>( \
            x_rot, xs, lm_head.trellis, lm_head.svh, blk_list, blk_cnt, res_vals, K, N); break;
    switch (lm_head.w16) {
        LMQ_RES_CASE(64, 4, false) LMQ_RES_CASE(72, 4, true)
        LMQ_RES_CASE(80, 5, false) LMQ_RES_CASE(96, 6, false)
        LMQ_RES_CASE(112, 7, false) LMQ_RES_CASE(128, 8, false)
        default: break;
    }
    #undef LMQ_RES_CASE
    gl_lmq_exact_topk_kernel<<<kDfSlots, 256, 0, st>>>(res_vals, blk_list, blk_cnt, tk_v, tk_i);
}

} // namespace ember::glimmer
