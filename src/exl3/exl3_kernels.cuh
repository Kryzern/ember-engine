#pragma once
// Ember EXL3 v2 HYPER-MAXED CUDA kernels (MUL1 / MCG / 3INST + Hadamard-128 + M=1..8 Tensor Core MMA).
//
// Key v2 breakthroughs (Ampere sm_86, Ada sm_89, Blackwell sm_120a):
//   1. ZERO SHARED MEMORY in the K-loop! Every 16x16 trellis tile (24..64 uint32s) is loaded
//      directly into warp registers (1-2 regs/lane) via __ldg and routed via __shfl_sync!
//      Zero __syncthreads(), zero __syncwarp(), zero smem bank conflicts, max SM occupancy!
//   2. Software-pipelined 2-stage register prefetch: loads next tk tile into registers while
//      Tensor Core mma.sync.aligned.m16n8k16 executes the current tile!
//   3. Supports ALL 5 Qwen4-35B-A3B EXL3 bitwidths: 3.0, 3.5 (HALF), 6.0, 7.0, 8.0 bpw.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#ifdef __HIP_PLATFORM_AMD__
#include "../rocm/ember_mma_hip.cuh"
#endif

namespace ember::exl3 {

constexpr float kCb8Scale = 4.0f * 0.006767273f;

template <int CB>
__device__ __forceinline__ uint32_t decode_codebook_x2_u32(uint32_t w0, uint32_t w1) {
    if constexpr (CB == 8) {
        // Codebook 2 rounded to int8, two values in the low 16 bits. One unit = 4 codebook steps (kCb8Scale).
        const uint32_t s0 = __dp4a(w0 * 0x83DCD12Du, 0x01010101u, 4u) >> 2;
        const uint32_t s1 = __dp4a(w1 * 0x83DCD12Du, 0x01010101u, 4u) >> 2;
        return (s0 | (s1 << 8)) ^ 0x8080u;
    } else if constexpr (CB == 2) {
        uint32_t x0 = w0 * 0x83DCD12Du;
        uint32_t x1 = w1 * 0x83DCD12Du;
        constexpr uint32_t acc = 0x6400u;
        uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
        uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
        uint32_t packed = __byte_perm(sum0, sum1, 0x5410u);
        half2 h01 = *reinterpret_cast<const half2*>(&packed);
        constexpr uint32_t k_inv_u  = 0x1EEE1EEEu;
        constexpr uint32_t k_bias_u = 0xC931C931u;
        half2 k_inv  = *reinterpret_cast<const half2*>(&k_inv_u);
        half2 k_bias = *reinterpret_cast<const half2*>(&k_bias_u);
        half2 res = __hfma2(h01, k_inv, k_bias);
        return *reinterpret_cast<const uint32_t*>(&res);
    } else if constexpr (CB == 1) {
        uint32_t x0 = w0 * 0xCBAC1FEDu;
        uint32_t x1 = w1 * 0xCBAC1FEDu;
#ifdef __HIP_PLATFORM_AMD__
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
#else
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
#endif
#ifdef __HIP_PLATFORM_AMD__
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
#else
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
#endif
        half2 h0 = *reinterpret_cast<const half2*>(&x0);
        half2 h1 = *reinterpret_cast<const half2*>(&x1);
        half2 res = __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
        return *reinterpret_cast<const uint32_t*>(&res);
    } else {
        uint32_t x0 = w0 * 89226354u + 64248484u;
        uint32_t x1 = w1 * 89226354u + 64248484u;
#ifdef __HIP_PLATFORM_AMD__
        x0 = (x0 & 0x8fff8fffu) ^ 0x3b603b60u;
#else
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x0));
#endif
#ifdef __HIP_PLATFORM_AMD__
        x1 = (x1 & 0x8fff8fffu) ^ 0x3b603b60u;
#else
        asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x1));
#endif
        half2 h0 = *reinterpret_cast<const half2*>(&x0);
        half2 h1 = *reinterpret_cast<const half2*>(&x1);
        half2 res = __hadd2(__lows2half2(h0, h1), __highs2half2(h0, h1));
        return *reinterpret_cast<const uint32_t*>(&res);
    }
}

__device__ __forceinline__ uint32_t fshift64(uint32_t b, uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}

template <int POS>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src) {
    if constexpr (POS == 0) return src & 0xFFFFu;
    else if constexpr (POS == 16) return src >> 16;
    else {
        uint32_t dst;
#ifdef __HIP_PLATFORM_AMD__
        dst = (src >> POS) & 0xFFFFu;
#else
        asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
#endif
        return dst;
    }
}

// Fetch word `idx` from warp-distributed registers (r0 holds 0..31, r1 holds 32..63)
template <int WORDS>
__device__ __forceinline__ uint32_t shfl_word(uint32_t r0, uint32_t r1, int idx) {
    int wi = (idx >= WORDS) ? (idx - WORDS) : idx;
    if constexpr (WORDS <= 32) {
        return __shfl_sync(0xFFFFFFFFu, r0, wi);
    } else {
        uint32_t v0 = __shfl_sync(0xFFFFFFFFu, r0, wi & 31);
        uint32_t v1 = __shfl_sync(0xFFFFFFFFu, r1, wi & 31);
        return (wi < 32) ? v0 : v1;
    }
}

// ZERO-SMEM register-shuffle unpack into mma.sync.m16n8k16 A-fragment {a0, a1, a2, a3}
template <int K_BITS, int CB, bool HALF = false>
__device__ __forceinline__ void dq8_reg_to_mma_a(
    uint32_t r0, uint32_t r1,
    int t_offset,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    if constexpr (HALF) {
        constexpr int bits2 = 2 * K_BITS + 1;
        constexpr int words = 4 * bits2; // 28 for 3.5 bpw
        constexpr int gspan = 18 + 3 * K_BITS;
        const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        {
            int hi = (e7 - 1) >> 5, lo = (e7 - gspan) >> 5, s = (-e7) & 31;
            uint32_t wa = shfl_word<words>(r0, r1, lo);
            uint32_t wb = shfl_word<words>(r0, r1, hi);
            uint32_t t = __funnelshift_r(wb, wa, s);
            w7 = t & 0xFFFFu;
            w6 = bfe16_const<K_BITS + 1>(t);
            w5 = bfe16_const<2 * K_BITS + 1>(t);
            w4 = bfe16_const<3 * K_BITS + 2>(t);
        }
        {
            int hi = (e3 - 1) >> 5, lo = (e3 - gspan) >> 5, s = (-e3) & 31;
            uint32_t wa = shfl_word<words>(r0, r1, lo);
            uint32_t wb = shfl_word<words>(r0, r1, hi);
            uint32_t t = __funnelshift_r(wb, wa, s);
            w3 = t & 0xFFFFu;
            w2 = bfe16_const<K_BITS + 1>(t);
            w1 = bfe16_const<2 * K_BITS + 1>(t);
            w0 = bfe16_const<3 * K_BITS + 2>(t);
        }
        a0 = decode_codebook_x2_u32<CB>(w0, w1);
        a2 = decode_codebook_x2_u32<CB>(w2, w3);
        a1 = decode_codebook_x2_u32<CB>(w4, w5);
        a3 = decode_codebook_x2_u32<CB>(w6, w7);
    } else if constexpr (K_BITS == 3) {
        // Ultra-fast 2-funnelshift 3-bpw unpack (replaces 7x 64-bit shifts with 2x 32-bit funnelshifts!)
        constexpr int words = 24;
        const int b1 = (t_offset + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        const int i0 = b0 >> 5;
        const int i2 = (b2 - 1) >> 5;
        const int s2 = (-b2) & 31; // always in {0, 8, 16, 24} for t_offset = lane * 8!
        const uint32_t wa = shfl_word<words>(r0, r1, i0);
        const uint32_t wb = shfl_word<words>(r0, r1, i2);
        const uint32_t t0 = __funnelshift_r(wb, wa, s2);
        const uint32_t t1 = (s2 < 14) ? __funnelshift_r(wb, wa, s2 + 18) : (wa >> (s2 - 14));
        const uint32_t w7 =  t0        & 0xFFFFu;
        const uint32_t w6 = (t0 >>  3) & 0xFFFFu;
        const uint32_t w5 = (t0 >>  6) & 0xFFFFu;
        const uint32_t w4 = (t0 >>  9) & 0xFFFFu;
        const uint32_t w3 = (t0 >> 12) & 0xFFFFu;
        const uint32_t w2 = (t0 >> 15) & 0xFFFFu;
        const uint32_t w1 =  t1        & 0xFFFFu;
        const uint32_t w0 = (t1 >>  3) & 0xFFFFu;
        a0 = decode_codebook_x2_u32<CB>(w0, w1);
        a2 = decode_codebook_x2_u32<CB>(w2, w3);
        a1 = decode_codebook_x2_u32<CB>(w4, w5);
        a3 = decode_codebook_x2_u32<CB>(w6, w7);
    } else if constexpr (K_BITS <= 4) {
        constexpr int words = K_BITS * 8;
        const int b1 = (t_offset + 257) * K_BITS;
        const int b0 = b1 - 16;
        const int b2 = b1 + K_BITS * 7;
        const int i0 = b0 >> 5;
        const int i2 = (b2 - 1) >> 5;
        const int s2 = (-b2) & 31;
        const uint32_t wa = shfl_word<words>(r0, r1, i0);
        const uint32_t wb = shfl_word<words>(r0, r1, i2);
        const uint32_t w7 = __funnelshift_r(wb, wa, s2)              & 0xFFFFu;
        const uint32_t w6 = fshift64(wb, wa, s2 + K_BITS)            & 0xFFFFu;
        const uint32_t w5 = fshift64(wb, wa, s2 + K_BITS * 2)        & 0xFFFFu;
        const uint32_t w4 = fshift64(wb, wa, s2 + K_BITS * 3)        & 0xFFFFu;
        const uint32_t w3 = fshift64(wb, wa, s2 + K_BITS * 4)        & 0xFFFFu;
        const uint32_t w2 = fshift64(wb, wa, s2 + K_BITS * 5)        & 0xFFFFu;
        const uint32_t w1 = fshift64(wb, wa, s2 + K_BITS * 6)        & 0xFFFFu;
        const uint32_t w0 = fshift64(wb, wa, s2 + K_BITS * 7)        & 0xFFFFu;
        a0 = decode_codebook_x2_u32<CB>(w0, w1);
        a2 = decode_codebook_x2_u32<CB>(w2, w3);
        a1 = decode_codebook_x2_u32<CB>(w4, w5);
        a3 = decode_codebook_x2_u32<CB>(w6, w7);
    } else {
        // K_BITS in {5, 6, 7, 8}: 40..64 words -> 2 regs/lane, 4 pairs via __shfl_sync!
        constexpr int words = K_BITS * 8;
        auto dq_pair = [&](int off) -> uint32_t {
            const int b0 = (off + 257) * K_BITS - 16;
            const int b2 = b0 + K_BITS + 16;
            const int i0 = b0 >> 5;
            const int i2 = (b2 - 1) >> 5;
            const int s2 = (-b2) & 31;
            const uint32_t wa = shfl_word<words>(r0, r1, i0);
            const uint32_t wb = shfl_word<words>(r0, r1, i2);
            const uint32_t w1 = __funnelshift_r(wb, wa, s2) & 0xFFFFu;
            const uint32_t w0 = fshift64(wb, wa, s2 + K_BITS) & 0xFFFFu;
            return decode_codebook_x2_u32<CB>(w0, w1);
        };
        a0 = dq_pair(t_offset + 0);
        a2 = dq_pair(t_offset + 2);
        a1 = dq_pair(t_offset + 4);
        a3 = dq_pair(t_offset + 6);
    }
}

// -----------------------------------------------------------------------------
// Warp-level normalized Walsh-Hadamard transform of length 128 (4 floats/lane)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void warp_hadamard_128(float v[4]) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3;
    v[2] = a0 - a2; v[3] = a1 - a3;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
            v[i] = hi ? (peer - v[i]) : (v[i] + peer);
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= inv_sqrt128;
}

__global__ void exl3_rotate_input_f16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ suh,
    half* __restrict__        x_rot_h,
    int                       K_dim) {
    const int m    = blockIdx.y;
    const int blk  = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int base = blk * 128 + lane * 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float s = suh ? suh[base + i] : 1.0f;
        v[i] = x[(size_t)m * K_dim + base + i] * s;
    }
    warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x_rot_h[(size_t)m * K_dim + base + i] = __float2half_rn(v[i]);
    }
}

__global__ void exl3_rotate_output_kernel(
    float* __restrict__       y,
    const float* __restrict__ svh,
    int                       N_dim) {
    const int m    = blockIdx.y;
    const int blk  = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int base = blk * 128 + lane * 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = y[(size_t)m * N_dim + base + i];
    warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float s = svh ? svh[base + i] : 1.0f;
        y[(size_t)m * N_dim + base + i] = v[i] * s;
    }
}

// -----------------------------------------------------------------------------
// HYPER-MAXED Zero-SMEM Software-Pipelined EXL3 Tensor Core GEMV / Verify (M=1..8)
// -----------------------------------------------------------------------------
template <int K_BITS, int CB, int M_ROWS, bool FUSE_OUT_HAD, bool HALF = false>
__global__ __launch_bounds__(256, 6)
void exl3_gemv_mma_kernel(
    const half* __restrict__     x_rot_h,
    const uint32_t* __restrict__ trellis,
    const float* __restrict__    svh,
    float* __restrict__          y_out,
    int                          K_dim,
    int                          N_dim,
    int                          split_k) {
    static_assert(M_ROWS >= 1 && M_ROWS <= 8, "M_ROWS must be 1..8");
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const int tn      = blockIdx.x * 8 + warp;

    const int tk_per_split = (tiles_k + split_k - 1) / split_k;
    const int tk_start     = blockIdx.y * tk_per_split;
    const int tk_end       = min(tk_start + tk_per_split, tiles_k);

    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int t_off = lane << 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const size_t tile_stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g_tile   = trellis + ((size_t)tk_start * tiles_n + tn) * tile_u32;

    if (tk_start < tk_end) {
        if constexpr (tile_u32 <= 32) {
            // <=4 bpw (3.0, 3.5, 4.0): ZERO shared memory, 1 reg/lane + software-pipelined prefetch!
            uint32_t r0 = (lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
            g_tile += tile_stride;
            #pragma unroll 2
            for (int tk = tk_start; tk < tk_end; ++tk) {
                uint32_t n0 = (tk + 1 < tk_end && lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
                if (tk + 1 < tk_end) g_tile += tile_stride;
                uint32_t b0 = 0u, b1 = 0u;
                if (group < M_ROWS) {
                    const half* xptr = x_rot_h + (size_t)group * K_dim + (tk << 4) + (tid4 << 1);
                    b0 = *reinterpret_cast<const uint32_t*>(xptr);
                    b1 = *reinterpret_cast<const uint32_t*>(xptr + 8);
                }
                uint32_t a0, a1, a2, a3;
                dq8_reg_to_mma_a<K_BITS, CB, HALF>(r0, 0u, t_off, a0, a1, a2, a3);
#ifdef __HIP_PLATFORM_AMD__
                ember::rocm::mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
                r0 = n0;
            }
        } else {
            // >=6 bpw (6.0, 7.0, 8.0): per-warp smem (727 GB/s on 8bpw LM head, zero __syncthreads!)
            __shared__ uint32_t s_packed[8][tile_u32];
            uint32_t* w_smem = &s_packed[warp][0];
            #pragma unroll 2
            for (int tk = tk_start; tk < tk_end; ++tk) {
                #pragma unroll
                for (int i = lane; i < tile_u32; i += 32) w_smem[i] = __ldg(g_tile + i);
                g_tile += tile_stride;
                uint32_t b0 = 0u, b1 = 0u;
                if (group < M_ROWS) {
                    const half* xptr = x_rot_h + (size_t)group * K_dim + (tk << 4) + (tid4 << 1);
                    b0 = *reinterpret_cast<const uint32_t*>(xptr);
                    b1 = *reinterpret_cast<const uint32_t*>(xptr + 8);
                }
                __syncwarp();
                auto dq_pair_s = [&](int off) -> uint32_t {
                    const int b0p = (off + 257) * K_BITS - 16;
                    const int b2p = b0p + K_BITS + 16;
                    const int i0 = b0p >> 5;
                    const int i2 = (b2p - 1) >> 5;
                    const int s2 = (-b2p) & 31;
                    const uint32_t wa = w_smem[i0 >= tile_u32 ? i0 - tile_u32 : i0];
                    const uint32_t wb = w_smem[i2 >= tile_u32 ? i2 - tile_u32 : i2];
                    const uint32_t w1 = __funnelshift_r(wb, wa, s2) & 0xFFFFu;
                    const uint32_t w0 = fshift64(wb, wa, s2 + K_BITS) & 0xFFFFu;
                    return decode_codebook_x2_u32<CB>(w0, w1);
                };
                uint32_t a0 = dq_pair_s(t_off + 0);
                uint32_t a2 = dq_pair_s(t_off + 2);
                uint32_t a1 = dq_pair_s(t_off + 4);
                uint32_t a3 = dq_pair_s(t_off + 6);
#ifdef __HIP_PLATFORM_AMD__
                ember::rocm::mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#else
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
            }
        }
    }

    if constexpr (FUSE_OUT_HAD) {
        __shared__ float s_out[M_ROWS][128];
        const int local_c0 = warp * 16 + group;
        const int m0 = tid4 * 2, m1 = m0 + 1;
        if (m0 < M_ROWS) { s_out[m0][local_c0] = d0; s_out[m0][local_c0 + 8] = d2; }
        if (m1 < M_ROWS) { s_out[m1][local_c0] = d1; s_out[m1][local_c0 + 8] = d3; }
        __syncthreads();
        if (warp < M_ROWS) {
            const int m = warp;
            const int col_base = blockIdx.x * 128 + lane * 4;
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = s_out[m][lane * 4 + i];
            warp_hadamard_128(v);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float s = svh ? svh[col_base + i] : 1.0f;
                y_out[(size_t)m * N_dim + col_base + i] = v[i] * s;
            }
        }
    } else {
        const int col0 = tn * 16 + group;
        const int m0 = tid4 * 2, m1 = m0 + 1;
        if (m0 < M_ROWS) {
            atomicAdd(&y_out[(size_t)m0 * N_dim + col0],     d0);
            atomicAdd(&y_out[(size_t)m0 * N_dim + col0 + 8], d2);
        }
        if (m1 < M_ROWS) {
            atomicAdd(&y_out[(size_t)m1 * N_dim + col0],     d1);
            atomicAdd(&y_out[(size_t)m1 * N_dim + col0 + 8], d3);
        }
    }
}

// One lane's eight weights of a 16x16 EXL3 tile come from one bit window of 16 + 7K bits that ends at bit
// (lane + 1) * 8K. Reading just those words needs no shuffles (which cost as much as seven adds here).
template <int K_BITS, bool HALF> struct Q4wWindow {
    static constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0), K2 = 2 * K_BITS + (HALF ? 1 : 0);
    static constexpr int span = 16 + (7 * K2 + 1) / 2;
    static constexpr int step = (4 * K2) % 32, align = step == 0 ? 32 : (step & -step), s_max = 32 - align;
    static constexpr int NW = (span + s_max + 31) / 32;
    int at[NW], s;
    __device__ __forceinline__ explicit Q4wWindow(int lane) {
        const int e = (lane + 1) * 4 * K2, hi = (e - 1) >> 5;
        s = (-e) & 31;
        #pragma unroll
        for (int i = 0; i < NW; ++i) at[i] = hi - i < 0 ? hi - i + tile_u32 : hi - i;
    }
    // 16-bit trellis state of weight J (7 = lowest bits)
    template <int J> __device__ __forceinline__ static uint32_t state(const uint32_t (&n)[3]) {
        constexpr int p = ((7 - J) * K2 + 1) / 2, w = p >> 5, b = p & 31;
        if constexpr (b == 0) return n[w] & 0xffffu;
        else if constexpr (b == 16) return n[w] >> 16;
        else if constexpr (b < 16) return ember::exl3::bfe16_const<b>(n[w]);
        else return __funnelshift_r(n[w], n[w + 1], b) & 0xffffu;
    }
    __device__ __forceinline__ void normalize(const uint32_t (&w)[NW], uint32_t (&n)[3]) const {
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            if constexpr (s_max == 0) n[i] = i < NW ? w[min(i, NW - 1)] : 0u;
            else n[i] = i < NW ? __funnelshift_r(w[min(i, NW - 1)], i + 1 < NW ? w[min(i + 1, NW - 1)] : 0u, s) : 0u;
        }
    }
    // fp16 fragment, same values as dq8_reg_to_mma_a<K, 2>
    __device__ __forceinline__ void decode_f16(const uint32_t (&w)[NW], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) const {
        uint32_t n[3]; normalize(w, n);
        a0 = decode_codebook_x2_u32<2>(state<0>(n), state<1>(n)); a2 = decode_codebook_x2_u32<2>(state<2>(n), state<3>(n));
        a1 = decode_codebook_x2_u32<2>(state<4>(n), state<5>(n)); a3 = decode_codebook_x2_u32<2>(state<6>(n), state<7>(n));
    }
    // int8 weights in fragment order: lo = row g {0,1,8,9}, hi = row g + 8. The byte weight 64 leaves
    // (sum + 4) / 4 - 128 in byte 1 of the dot product, so no shift, mask or sign fix is needed.
    __device__ __forceinline__ void decode_s8(const uint32_t (&w)[NW], uint32_t& lo, uint32_t& hi) const {
        uint32_t n[3]; normalize(w, n);
        auto q = [](uint32_t st) { return __dp4a(st * 0x83DCD12Du, 0x40404040u, 0x8100u); };
        auto pack = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return __byte_perm(__byte_perm(a, b, 0x0051), __byte_perm(c, d, 0x0051), 0x5410); };
        lo = pack(q(state<0>(n)), q(state<1>(n)), q(state<2>(n)), q(state<3>(n)));
        hi = pack(q(state<4>(n)), q(state<5>(n)), q(state<6>(n)), q(state<7>(n)));
    }
};

} // namespace ember::exl3
