#pragma once
// Ember Qwen4-35B-A3B Ultra-Fast M=64 Tensor-Core Batched Prefill Kernels (Target: 2,000+ tok/s on RTX 5070 Ti!):
//   1. exl3_gemm_mma_m64_f16svh_kernel: SMEM-cached x_rot[64,16] + 8x m16n8k16 MMA (1x weight load for ALL 64 tokens!)
//      + deterministic Split-K for N<=4096 (saturates all 70 SMs with ZERO weight re-reads!)
//   2. exl3_pair_splitk_mma_m64_kernel: Pair-fused Split-K (sh_g+sh_u, qsa_k+qsa_v) at 1x weight load for 64 tokens!
//   3. q4_hc8_down_silu_tc_m64_kernel & q4_hc8_up_mix_tc_m64_kernel: INT8 Tensor Core mma.sync.m16n8k32 (352 TOPS!)
//   4. q4_f16_gemm_mma_m64_kernel: FP16 Tensor Core GEMM for Layer-1 PLE & 40x mlp_gate!
//   5. q4_router_topk_dedup_m64_kernel + SMEM-cached MoE Gate+Up & Down MMA (2-funnelshift 3bpw + 1.3x unique experts for 2x tokens!)
//   6. q4_gather_sparse_kv_stage_kernel + q4_qsa_attn_q4_tc_prefill64_kernel: 0.56 MiB VRAM Sparse KV Stage (1x PCIe gather overlapped w/ qsa_q!) + Tensor Core QSA!

#include "qwen4_128k_kv.cuh"

namespace ember::qwen4 {

constexpr int kPrefillM        = 64;
constexpr int kPrefillKvSplits = 8;   // dim3(2 * 8, 8) = 128 blocks, 8.0 MiB d_part_o (0 extra VRAM!)
constexpr int kMaxMoeChunks    = 320; // >= 256 + (512 - 256)/8 for 64 tokens x 8 experts

__device__ __forceinline__ void p32_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void p32_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    int z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z));
}

template <int K_BITS, int CB = 2>
__device__ __forceinline__ uint32_t p32_dq_pair_smem(const uint32_t* w_smem, int off, int tile_u32) {
    const int b0p = (off + 257) * K_BITS - 16;
    const int b2p = b0p + K_BITS + 16;
    const int i0 = b0p >> 5;
    const int i2 = (b2p - 1) >> 5;
    const int s2 = (-b2p) & 31;
    const uint32_t wa = w_smem[i0 >= tile_u32 ? i0 - tile_u32 : i0];
    const uint32_t wb = w_smem[i2 >= tile_u32 ? i2 - tile_u32 : i2];
    const uint32_t w1 = __funnelshift_r(wb, wa, s2) & 0xFFFFu;
    const uint32_t s1 = (uint32_t)(s2 + K_BITS);
    const uint32_t w0 = ((s1 < 32u) ? __funnelshift_r(wb, wa, s1) : (wa >> (s1 - 32u))) & 0xFFFFu;
    return ember::exl3::decode_codebook_x2_u32<CB>(w0, w1);
}

// 1. SMEM-Cached M=64 EXL3 Tensor Core GEMM (1x weight load for ALL 64 tokens + optional Split-K!)
// Grid: dim3(N_dim / 128, split_k), Block: 256 threads
template <int K_BITS, int CB, bool FUSE_OUT_HAD, bool HALF = false>
__global__ __launch_bounds__(256, 3)
void exl3_gemm_mma_m64_f16svh_kernel(
    const half* __restrict__     x_rot_h,     // [64, K_dim]
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh_f16,     // [N_dim] (nullptr if !FUSE_OUT_HAD)
    float* __restrict__          y_out,       // [64, N_dim] if FUSE_OUT_HAD else [split_k, 64, N_dim]
    int K_dim, int N_dim, int split_k,
    float* __restrict__          fuse_X = nullptr,    // [64, 4, 2048]
    const float* __restrict__    fuse_post = nullptr, // [64, 4]
    const int* __restrict__      valid_rows = nullptr) // wide graph: grid z = 64-token group, split_k == 1
{
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int tok0 = blockIdx.z * 64;
    if (valid_rows && tok0 >= *valid_rows) return;
    x_rot_h += (size_t)tok0 * K_dim;
    if (y_out) y_out += (size_t)tok0 * N_dim;
    if (fuse_X) { fuse_X += (size_t)tok0 * 8192; fuse_post += (size_t)tok0 * 4; }

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int tk_per_split = (tiles_k + split_k - 1) / split_k;
    const int tk_start     = blockIdx.y * tk_per_split;
    const int tk_end       = min(tk_start + tk_per_split, tiles_k);
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int t_off   = lane << 3;

    // Double-buffered cooperative 2-load/thread SMEM cache for x_rot_h[64, 16] (1 __syncthreads() per K-tile!)
    __shared__ uint32_t sx[2][64][8];
    const int xm0 = tid >> 3;        // 0..31
    const int xm1 = xm0 + 32;        // 32..63
    const int xk  = tid & 7;         // 0..7
    const uint32_t* x_row0 = reinterpret_cast<const uint32_t*>(x_rot_h + (size_t)xm0 * K_dim);
    const uint32_t* x_row1 = reinterpret_cast<const uint32_t*>(x_rot_h + (size_t)xm1 * K_dim);

    float d0[8] = {0}, d1[8] = {0}, d2[8] = {0}, d3[8] = {0};
    const size_t tile_stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g_tile   = trellis + ((size_t)tk_start * tiles_n + tn) * tile_u32;

    if (tk_start < tk_end) {
        sx[0][xm0][xk] = __ldg(x_row0 + (tk_start << 3) + xk);
        sx[0][xm1][xk] = __ldg(x_row1 + (tk_start << 3) + xk);
        // Inputs wait in registers for one tile, so a store never waits for its own load.
        uint32_t px0 = 0u, px1 = 0u;
        if (tk_start + 1 < tk_end) { px0 = __ldg(x_row0 + ((tk_start + 1) << 3) + xk); px1 = __ldg(x_row1 + ((tk_start + 1) << 3) + xk); }
        if constexpr (tile_u32 <= 32) {
            uint32_t r0 = (lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
            g_tile += tile_stride;
            __syncthreads();
            for (int tk = tk_start; tk < tk_end; ++tk) {
                const int cur = (tk - tk_start) & 1;
                const int nxt = cur ^ 1;
                if (tk + 1 < tk_end) {
                    sx[nxt][xm0][xk] = px0;
                    sx[nxt][xm1][xk] = px1;
                    if (tk + 2 < tk_end) { px0 = __ldg(x_row0 + ((tk + 2) << 3) + xk); px1 = __ldg(x_row1 + ((tk + 2) << 3) + xk); }
                }
                uint32_t n0 = (tk + 1 < tk_end && lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
                if (tk + 1 < tk_end) g_tile += tile_stride;
                uint32_t a0, a1, a2, a3;
                dq8_reg_to_mma_a<K_BITS, CB, HALF>(r0, 0u, t_off, a0, a1, a2, a3);
                r0 = n0;
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const uint32_t* xp = &sx[cur][t * 8 + group][tid4];
                    p32_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, xp[0], xp[4]);
                }
                __syncthreads();
            }
        } else {
            __shared__ uint32_t smem_t[8][tile_u32];
            uint32_t* w_smem = &smem_t[warp][0];
            uint32_t p0 = __ldg(g_tile + lane);
            uint32_t p1 = (lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
            g_tile += tile_stride;
            __syncthreads();
            for (int tk = tk_start; tk < tk_end; ++tk) {
                const int cur = (tk - tk_start) & 1;
                const int nxt = cur ^ 1;
                if (tk + 1 < tk_end) {
                    sx[nxt][xm0][xk] = px0;
                    sx[nxt][xm1][xk] = px1;
                    if (tk + 2 < tk_end) { px0 = __ldg(x_row0 + ((tk + 2) << 3) + xk); px1 = __ldg(x_row1 + ((tk + 2) << 3) + xk); }
                }
                w_smem[lane] = p0;
                if (lane + 32 < tile_u32) w_smem[lane + 32] = p1;
                if (tk + 1 < tk_end) {
                    p0 = __ldg(g_tile + lane);
                    p1 = (lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
                    g_tile += tile_stride;
                }
                __syncwarp();
                uint32_t a0 = p32_dq_pair_smem<K_BITS>(w_smem, t_off + 0, tile_u32);
                uint32_t a2 = p32_dq_pair_smem<K_BITS>(w_smem, t_off + 2, tile_u32);
                uint32_t a1 = p32_dq_pair_smem<K_BITS>(w_smem, t_off + 4, tile_u32);
                uint32_t a3 = p32_dq_pair_smem<K_BITS>(w_smem, t_off + 6, tile_u32);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const uint32_t* xp = &sx[cur][t * 8 + group][tid4];
                    p32_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, xp[0], xp[4]);
                }
                __syncthreads();
            }
        }
    }

    if constexpr (FUSE_OUT_HAD) {
        __shared__ float sy[8][128];
        const int col_base = blockIdx.x * 128;
        const int c0 = warp * 16 + group;
        const int m0 = tid4 * 2, m1 = m0 + 1;
        for (int t = 0; t < 8; ++t) {
            sy[m0][c0]     = d0[t];
            sy[m0][c0 + 8] = d2[t];
            sy[m1][c0]     = d1[t];
            sy[m1][c0 + 8] = d3[t];
            __syncthreads();
            int m = t * 8 + warp;
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sy[warp][lane * 4 + i];
            warp_hadamard_128(v);
            const half* sv = svh_f16 + col_base + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= __half2float(sv[i]);
            if (fuse_X != nullptr) {
                const float p0 = fuse_post[m * 4 + 0];
                const float p1 = fuse_post[m * 4 + 1];
                const float p2 = fuse_post[m * 4 + 2];
                const float p3 = fuse_post[m * 4 + 3];
                float* Xm = fuse_X + (size_t)m * 8192 + col_base + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    Xm[0 * 2048 + i] += p0 * v[i];
                    Xm[1 * 2048 + i] += p1 * v[i];
                    Xm[2 * 2048 + i] += p2 * v[i];
                    Xm[3 * 2048 + i] += p3 * v[i];
                }
            } else {
                float* dst = y_out + (size_t)m * N_dim + col_base + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) dst[i] = v[i];
            }
            __syncthreads();
        }
    } else {
        const int col0 = tn * 16 + group;
        const int m0 = tid4 * 2, m1 = m0 + 1;
        float* base_sk = y_out + (size_t)blockIdx.y * 64 * N_dim;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            base_sk[(size_t)(t * 8 + m0) * N_dim + col0]     = d0[t];
            base_sk[(size_t)(t * 8 + m0) * N_dim + col0 + 8] = d2[t];
            base_sk[(size_t)(t * 8 + m1) * N_dim + col0]     = d1[t];
            base_sk[(size_t)(t * 8 + m1) * N_dim + col0 + 8] = d3[t];
        }
    }
}

// 1b. Pair-Fused Split-K M=64 EXL3 MMA (sh_g+sh_u, qsa_k+qsa_v -> 64 blocks on 70 SMs, 1x weight load!)
// Grid: dim3(N_dim / 128, split_k, 2), Block: 256 threads
template <int K_BITS, int CB>
__global__ __launch_bounds__(256, 3)
void exl3_pair_splitk_mma_m64_kernel(
    const half* __restrict__     x_rot0_m,
    const uint32_t* __restrict__ tr0,
    const half* __restrict__     x_rot1_m,
    const uint32_t* __restrict__ tr1,
    float* __restrict__          part0, // [split_k, 64, N_dim]
    float* __restrict__          part1, // [split_k, 64, N_dim]
    int K_dim, int N_dim, int split_k)
{
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8;
    const half*     x_rot_h = (blockIdx.z == 0) ? x_rot0_m : x_rot1_m;
    const uint32_t* trellis = (blockIdx.z == 0) ? tr0      : tr1;
    float*          y_out   = (blockIdx.z == 0) ? part0    : part1;

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int tk_per_split = (tiles_k + split_k - 1) / split_k;
    const int tk_start     = blockIdx.y * tk_per_split;
    const int tk_end       = min(tk_start + tk_per_split, tiles_k);
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int t_off   = lane << 3;

    __shared__ uint32_t sx[64][8];
    __shared__ uint32_t smem_t[8][tile_u32];
    const int xm0 = tid >> 3;
    const int xm1 = xm0 + 32;
    const int xk  = tid & 7;
    const uint32_t* x_row0 = reinterpret_cast<const uint32_t*>(x_rot_h + (size_t)xm0 * K_dim);
    const uint32_t* x_row1 = reinterpret_cast<const uint32_t*>(x_rot_h + (size_t)xm1 * K_dim);
    uint32_t* w_smem = &smem_t[warp][0];

    float d0[8] = {0}, d1[8] = {0}, d2[8] = {0}, d3[8] = {0};
    const size_t tile_stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g_tile   = trellis + ((size_t)tk_start * tiles_n + tn) * tile_u32;

    if (tk_start < tk_end) {
        uint32_t p0 = __ldg(g_tile + lane);
        uint32_t p1 = (lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
        g_tile += tile_stride;
        for (int tk = tk_start; tk < tk_end; ++tk) {
            sx[xm0][xk] = __ldg(x_row0 + (tk << 3) + xk);
            sx[xm1][xk] = __ldg(x_row1 + (tk << 3) + xk);
            w_smem[lane] = p0;
            if (lane + 32 < tile_u32) w_smem[lane + 32] = p1;
            if (tk + 1 < tk_end) {
                p0 = __ldg(g_tile + lane);
                p1 = (lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
                g_tile += tile_stride;
            }
            __syncthreads();
            uint32_t a0 = p32_dq_pair_smem<K_BITS>(w_smem, t_off + 0, tile_u32);
            uint32_t a2 = p32_dq_pair_smem<K_BITS>(w_smem, t_off + 2, tile_u32);
            uint32_t a1 = p32_dq_pair_smem<K_BITS>(w_smem, t_off + 4, tile_u32);
            uint32_t a3 = p32_dq_pair_smem<K_BITS>(w_smem, t_off + 6, tile_u32);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const uint32_t* xp = &sx[t * 8 + group][tid4];
                p32_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, xp[0], xp[4]);
            }
            __syncthreads();
        }
    }

    const int col0 = tn * 16 + group;
    const int m0 = tid4 * 2, m1 = m0 + 1;
    float* base_sk = y_out + (size_t)blockIdx.y * 64 * N_dim;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        base_sk[(size_t)(t * 8 + m0) * N_dim + col0]     = d0[t];
        base_sk[(size_t)(t * 8 + m0) * N_dim + col0 + 8] = d2[t];
        base_sk[(size_t)(t * 8 + m1) * N_dim + col0]     = d1[t];
        base_sk[(size_t)(t * 8 + m1) * N_dim + col0 + 8] = d3[t];
    }
}

// 2. INT8 Tensor Core mma.sync.m16n8k32 HC8 DOWN for M=64 (2 tiles of 8 tokens/block -> 2x fewer W_q reads!)
// Grid: dim3(has_inject ? 17 : 16, 4), Block: 128 threads (4 warps)
__global__ __launch_bounds__(128, 4)
void q4_hc8_down_silu_tc_m64_kernel(
    const int8_t* __restrict__ W_q,      // [256, 8192]
    const half* __restrict__   W_scales, // [256, 256]
    const half* __restrict__   W_inject, // [4, 8192] or nullptr
    const float* __restrict__  x_f_m,    // [64, 8192]
    const int8_t* __restrict__ x_q_m,    // [64, 8192]
    const float* __restrict__  x_sc_m,   // [64, 256]
    float* __restrict__        y_m,      // [64, 256]
    float* __restrict__        post_m)   // [64, 4]
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_base = blockIdx.y * 16; // 0, 16, 32, 48

    if (blockIdx.x == 16) {
        if (!W_inject) return;
        const int4* wrow = reinterpret_cast<const int4*>(W_inject + (size_t)warp * 8192);
        for (int sub = 0; sub < 2; ++sub) {
            const int mb = m_base + sub * 8;
            float acc[8] = {0,0,0,0,0,0,0,0};
            for (int i = lane; i < 1024; i += 32) {
                int4 v = __ldg(wrow + i);
                const half2* h2 = reinterpret_cast<const half2*>(&v);
                float2 w0 = __half22float2(h2[0]), w1 = __half22float2(h2[1]);
                float2 w2 = __half22float2(h2[2]), w3 = __half22float2(h2[3]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float4* xf = reinterpret_cast<const float4*>(x_f_m + (size_t)(mb + k) * 8192 + (i << 3));
                    float4 x0 = xf[0], x1 = xf[1];
                    acc[k] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[k]))));
                    acc[k] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[k]))));
                }
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc[k] += __shfl_xor_sync(0xFFFFFFFFu, acc[k], off);
                if (lane == 0) post_m[(mb + k) * 4 + warp] = 2.0f / (1.0f + expf(-acc[k] * 0.25f));
            }
        }
        return;
    }

    const int row_base = blockIdx.x * 16;
    const int group    = lane >> 2;
    const int tid4     = lane & 3;
    const int r0 = row_base + group;
    const int r1 = r0 + 8;

    float f0[2] = {0, 0}, f1[2] = {0, 0}, f2[2] = {0, 0}, f3[2] = {0, 0};
    const int g_start = warp * 64;
    const int g_end   = g_start + 64;
    const int8_t* wr0 = W_q + (size_t)r0 * 8192 + tid4 * 4;
    const int8_t* wr1 = W_q + (size_t)r1 * 8192 + tid4 * 4;
    const int8_t* xb0 = x_q_m + (size_t)(m_base + group) * 8192 + tid4 * 4;
    const int8_t* xb1 = x_q_m + (size_t)(m_base + 8 + group) * 8192 + tid4 * 4;
    const half*   ws0_p = W_scales + (size_t)r0 * 256;
    const half*   ws1_p = W_scales + (size_t)r1 * 256;

    #pragma unroll 4
    for (int g = g_start; g < g_end; ++g) {
        const int off = g * 32;
        uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(wr0 + off));
        uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(wr1 + off));
        uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(wr0 + off + 16));
        uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(wr1 + off + 16));
        float ws0 = __half2float(__ldg(ws0_p + g));
        float ws1 = __half2float(__ldg(ws1_p + g));

        {
            uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xb0 + off));
            uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xb0 + off + 16));
            int c0, c1, c2, c3;
            p32_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            float xs0 = x_sc_m[(m_base + tid4 * 2) * 256 + g];
            float xs1 = x_sc_m[(m_base + tid4 * 2 + 1) * 256 + g];
            f0[0] = fmaf((float)c0, ws0 * xs0, f0[0]); f1[0] = fmaf((float)c1, ws0 * xs1, f1[0]);
            f2[0] = fmaf((float)c2, ws1 * xs0, f2[0]); f3[0] = fmaf((float)c3, ws1 * xs1, f3[0]);
        }
        {
            uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(xb1 + off));
            uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(xb1 + off + 16));
            int c0, c1, c2, c3;
            p32_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            float xs0 = x_sc_m[(m_base + 8 + tid4 * 2) * 256 + g];
            float xs1 = x_sc_m[(m_base + 8 + tid4 * 2 + 1) * 256 + g];
            f0[1] = fmaf((float)c0, ws0 * xs0, f0[1]); f1[1] = fmaf((float)c1, ws0 * xs1, f1[1]);
            f2[1] = fmaf((float)c2, ws1 * xs0, f2[1]); f3[1] = fmaf((float)c3, ws1 * xs1, f3[1]);
        }
    }

    __shared__ float s_red[4][16][16];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        s_red[warp][t * 8 + tid4 * 2][group]         = f0[t];
        s_red[warp][t * 8 + tid4 * 2][group + 8]     = f2[t];
        s_red[warp][t * 8 + tid4 * 2 + 1][group]     = f1[t];
        s_red[warp][t * 8 + tid4 * 2 + 1][group + 8] = f3[t];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < 256; idx += 128) {
        int k = idx >> 4;
        int r = idx & 15;
        float s = (s_red[0][k][r] + s_red[1][k][r] + s_red[2][k][r] + s_red[3][k][r]) * 0.25f;
        y_m[(m_base + k) * 256 + row_base + r] = s / (1.0f + expf(-s));
    }
}

// 3. INT8 Tensor Core mma.sync.m16n8k32 HC8 UP + Fused 4-Stream Mix for M=64 (1x W_q load for ALL 64 tokens!)
// Grid: 128 blocks (16 output dims d/block), Block: 128 threads (4 warps = 4 streams s=0..3!)
__global__ __launch_bounds__(128, 3)
void q4_hc8_up_mix_tc_m64_kernel(
    const int8_t* __restrict__ W_q,      // [8192, 256]
    const half* __restrict__   W_scales, // [8192, 8]
    const float* __restrict__  t_m,      // [64, 256]
    const float* __restrict__  Xn_m,     // [64, 4, 2048]
    float* __restrict__        h_m)      // [64, 2048]
{
    const int tok0 = blockIdx.y * 64;
    t_m += (size_t)tok0 * 256; Xn_m += (size_t)tok0 * 8192; h_m += (size_t)tok0 * 2048;
    union {
        int8_t st_q[64][256];      // 16 KB
        float  s_mix[4][64][16];   // 16 KB
    } __shared__ sm;
    __shared__ float st_sc[64][8]; // 2 KB

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int m = warp; m < 64; m += 4) {
        const float* trow = t_m + m * 256;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            float tv = trow[g * 32 + lane];
            float amax = fabsf(tv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
            float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            if (lane == 0) st_sc[m][g] = sc;
            sm.st_q[m][g * 32 + lane] = (int8_t)max(-127, min(127, __float2int_rn(tv * inv_s)));
        }
    }
    __syncthreads();

    const int d_base = blockIdx.x * 16;
    const int s      = warp;
    const int group  = lane >> 2;
    const int tid4   = lane & 3;
    const int r0     = s * 2048 + d_base + group;
    const int r1     = r0 + 8;

    float f0[8] = {0}, f1[8] = {0}, f2[8] = {0}, f3[8] = {0};
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int off = g * 32 + tid4 * 4;
        uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(W_q + (size_t)r0 * 256 + off));
        uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(W_q + (size_t)r1 * 256 + off));
        uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(W_q + (size_t)r0 * 256 + off + 16));
        uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(W_q + (size_t)r1 * 256 + off + 16));
        float ws0 = __half2float(__ldg(W_scales + (size_t)r0 * 8 + g));
        float ws1 = __half2float(__ldg(W_scales + (size_t)r1 * 8 + g));
        #pragma unroll
        for (int tm = 0; tm < 8; ++tm) {
            int tok_b = tm * 8 + group;
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.st_q[tok_b][off]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.st_q[tok_b][off + 16]);
            int c0, c1, c2, c3;
            p32_mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            float xs0 = st_sc[tm * 8 + tid4 * 2][g];
            float xs1 = st_sc[tm * 8 + tid4 * 2 + 1][g];
            f0[tm] = fmaf((float)c0, ws0 * xs0, f0[tm]);
            f1[tm] = fmaf((float)c1, ws0 * xs1, f1[tm]);
            f2[tm] = fmaf((float)c2, ws1 * xs0, f2[tm]);
            f3[tm] = fmaf((float)c3, ws1 * xs1, f3[tm]);
        }
    }
    __syncthreads();

    const int d0 = d_base + group;
    const int d1 = d0 + 8;
    #pragma unroll
    for (int tm = 0; tm < 8; ++tm) {
        int m0 = tm * 8 + tid4 * 2;
        int m1 = m0 + 1;
        sm.s_mix[s][m0][group]     = (1.0f / (1.0f + expf(-f0[tm]))) * Xn_m[(size_t)m0 * 8192 + s * 2048 + d0];
        sm.s_mix[s][m1][group]     = (1.0f / (1.0f + expf(-f1[tm]))) * Xn_m[(size_t)m1 * 8192 + s * 2048 + d0];
        sm.s_mix[s][m0][group + 8] = (1.0f / (1.0f + expf(-f2[tm]))) * Xn_m[(size_t)m0 * 8192 + s * 2048 + d1];
        sm.s_mix[s][m1][group + 8] = (1.0f / (1.0f + expf(-f3[tm]))) * Xn_m[(size_t)m1 * 8192 + s * 2048 + d1];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < 1024; idx += 128) {
        int m = idx >> 4;
        int r = idx & 15;
        h_m[(size_t)m * 2048 + d_base + r] = 0.25f * (sm.s_mix[0][m][r] + sm.s_mix[1][m][r] +
                                                      sm.s_mix[2][m][r] + sm.s_mix[3][m][r]);
    }
}

// 4. FP16 Tensor Core GEMM for M=64: y[64, N] = W_f16[N, K] @ x_f32[64, K]^T
template <int WARPS_N, int TM_PER_BLK>
__global__ __launch_bounds__(WARPS_N * 32, 3)
void q4_f16_gemm_mma_m64_kernel(
    const half* __restrict__  W,   // [N, K]
    const float* __restrict__ x_m, // [64, K]
    float* __restrict__       y_m, // [64, N]
    int N, int K)
{
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int r0      = (blockIdx.x * WARPS_N + warp) * 16 + group;
    const int r1      = r0 + 8;
    const int tm_base = blockIdx.y * TM_PER_BLK;

    __shared__ uint32_t sx[TM_PER_BLK * 8][8];
    float d0[TM_PER_BLK], d1[TM_PER_BLK], d2[TM_PER_BLK], d3[TM_PER_BLK];
    #pragma unroll
    for (int t = 0; t < TM_PER_BLK; ++t) { d0[t] = d1[t] = d2[t] = d3[t] = 0.0f; }

    const int n_tiles = K >> 4;
    const int total_h2 = TM_PER_BLK * 8 * 8;
    for (int tk = 0; tk < n_tiles; ++tk) {
        const int k_base = tk << 4;
        for (int idx = tid; idx < total_h2; idx += WARPS_N * 32) {
            int lm = idx >> 3;
            int lk = idx & 7;
            const float* xp = x_m + (size_t)(tm_base * 8 + lm) * K + k_base + (lk << 1);
            half2 h = __floats2half2_rn(xp[0], xp[1]);
            sx[lm][lk] = *reinterpret_cast<uint32_t*>(&h);
        }
        __syncthreads();
        uint32_t a0 = __ldg(reinterpret_cast<const uint32_t*>(W + (size_t)r0 * K + k_base + tid4 * 2));
        uint32_t a1 = __ldg(reinterpret_cast<const uint32_t*>(W + (size_t)r1 * K + k_base + tid4 * 2));
        uint32_t a2 = __ldg(reinterpret_cast<const uint32_t*>(W + (size_t)r0 * K + k_base + 8 + tid4 * 2));
        uint32_t a3 = __ldg(reinterpret_cast<const uint32_t*>(W + (size_t)r1 * K + k_base + 8 + tid4 * 2));
        #pragma unroll
        for (int t = 0; t < TM_PER_BLK; ++t) {
            const uint32_t* xp = &sx[t * 8 + group][tid4];
            p32_mma_m16n8k16(d0[t], d1[t], d2[t], d3[t], a0, a1, a2, a3, xp[0], xp[4]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < TM_PER_BLK; ++t) {
        int m0 = (tm_base + t) * 8 + tid4 * 2;
        int m1 = m0 + 1;
        y_m[(size_t)m0 * N + r0] = d0[t];
        y_m[(size_t)m1 * N + r0] = d1[t];
        y_m[(size_t)m0 * N + r1] = d2[t];
        y_m[(size_t)m1 * N + r1] = d3[t];
    }
}

// 4b. Batched Layer-1 PLE Gate (in-place safe)
template <int M>
__global__ void q4_ple_gate_m_kernel(
    const float* __restrict__ q_normed_m,
    const float* __restrict__ k_normed_m,
    const float* __restrict__ value_m,
    float* __restrict__       gated_m)
{
    int s   = blockIdx.x;
    int m   = blockIdx.y;
    int tid = threadIdx.x;
    const float* qn = q_normed_m + ((size_t)m * 4 + s) * 2048;
    const float* kn = k_normed_m + ((size_t)m * 4 + s) * 2048;
    const float* vl = value_m    + (size_t)m * 2048;
    float*       gd = gated_m    + ((size_t)m * 4 + s) * 2048;

    float dot = 0.0f;
    for (int d = tid; d < 2048; d += blockDim.x) dot = fmaf(qn[d], kn[d], dot);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float total = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
        float scaled = total * 0.022097086912f;
        float ssqrt  = copysignf(sqrtf(fabsf(scaled) + 1e-6f), scaled);
        sw[0] = 1.0f / (1.0f + expf(-ssqrt));
    }
    __syncthreads();
    float g = sw[0];
    for (int d = tid; d < 2048; d += blockDim.x) gd[d] = g * vl[d];
}

// 4c. Batched Layer-1 PLE Dilated Conv1D + Add
template <int M>
__global__ void q4_ple_dilated_conv_add_m_kernel(
    float* __restrict__       X_m,
    const float* __restrict__ gated_m,
    const float* __restrict__ normed_m,
    float* __restrict__       conv_state,
    const half* __restrict__  conv_w, const int* valid_rows = nullptr)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float* st = conv_state + c * 10;
    float s[10];
    #pragma unroll
    for (int i = 0; i < 10; ++i) s[i] = st[i];
    const half* w = conv_w + c * 4;
    float w0 = __half2float(w[0]), w1 = __half2float(w[1]);
    float w2 = __half2float(w[2]), w3 = __half2float(w[3]);

    const int rows = valid_rows ? *valid_rows : M;
    for (int m = 0; m < rows; ++m) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) s[i] = s[i + 1];
        s[9] = normed_m[(size_t)m * 8192 + c];
        float co = s[0] * w0 + s[3] * w1 + s[6] * w2 + s[9] * w3;
        co = co / (1.0f + expf(-co));
        X_m[(size_t)m * 8192 + c] += gated_m[(size_t)m * 8192 + c] + co;
    }
    #pragma unroll
    for (int i = 0; i < 10; ++i) st[i] = s[i];
}

// 4d. Non-unrolled M=64 GDN recurrent step (loads/stores 2 MB S ONCE for ALL 64 tokens, zero I-cache bloat!)
__global__ __launch_bounds__(128)
void q4_gdn_step_m64_strided_kernel(
    float* __restrict__       S,     // [32, 128, 128]
    const float* __restrict__ qkv_m, // [64, 8192]
    const float* __restrict__ g_log, // [64, 32]
    const float* __restrict__ beta,  // [64, 32]
    float* __restrict__       y_m, const int* valid_rows = nullptr) { // [64, 32, 128]
    const int hv     = blockIdx.y;
    const int hk     = hv >> 1;
    const int dv_blk = blockIdx.x * 8;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int dv0 = dv_blk + warp * 2 + 0;
    const int dv1 = dv_blk + warp * 2 + 1;
    const int dk0 = lane * 4;
    float* s_row0 = S + ((size_t)hv * 128 + dv0) * 128 + dk0;
    float* s_row1 = S + ((size_t)hv * 128 + dv1) * 128 + dk0;
    float4 sr0 = *reinterpret_cast<const float4*>(s_row0);
    float4 sr1 = *reinterpret_cast<const float4*>(s_row1);
    constexpr float inv_sqrt_dk = 0.08838834764831845f;

    const int rows = valid_rows ? *valid_rows : 64;
    #pragma unroll 2
    for (int m = 0; m < rows; ++m) {
        const float* base_qkv = qkv_m + (size_t)m * 8192;
        float4 qv = *reinterpret_cast<const float4*>(base_qkv + hk * 128 + dk0);
        float4 kv = *reinterpret_cast<const float4*>(base_qkv + 2048 + hk * 128 + dk0);
        float q_sq = qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w;
        float k_sq = kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, off);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, off);
        }
        float q_inv = rsqrtf(q_sq + 1e-6f) * inv_sqrt_dk;
        float k_inv = rsqrtf(k_sq + 1e-6f);
        qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        const float decay = expf(g_log[m * 32 + hv]);
        const float bval  = beta[m * 32 + hv];
        const float v0    = base_qkv[4096 + hv * 128 + dv0];
        const float v1    = base_qkv[4096 + hv * 128 + dv1];

        sr0.x *= decay; sr0.y *= decay; sr0.z *= decay; sr0.w *= decay;
        sr1.x *= decay; sr1.y *= decay; sr1.z *= decay; sr1.w *= decay;

        float vp0 = sr0.x*kv.x + sr0.y*kv.y + sr0.z*kv.z + sr0.w*kv.w;
        float vp1 = sr1.x*kv.x + sr1.y*kv.y + sr1.z*kv.z + sr1.w*kv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vp0 += __shfl_xor_sync(0xFFFFFFFFu, vp0, off);
            vp1 += __shfl_xor_sync(0xFFFFFFFFu, vp1, off);
        }
        const float d0 = bval * (v0 - vp0);
        const float d1 = bval * (v1 - vp1);
        sr0.x = fmaf(d0, kv.x, sr0.x); sr0.y = fmaf(d0, kv.y, sr0.y);
        sr0.z = fmaf(d0, kv.z, sr0.z); sr0.w = fmaf(d0, kv.w, sr0.w);
        sr1.x = fmaf(d1, kv.x, sr1.x); sr1.y = fmaf(d1, kv.y, sr1.y);
        sr1.z = fmaf(d1, kv.z, sr1.z); sr1.w = fmaf(d1, kv.w, sr1.w);

        float yo0 = sr0.x*qv.x + sr0.y*qv.y + sr0.z*qv.z + sr0.w*qv.w;
        float yo1 = sr1.x*qv.x + sr1.y*qv.y + sr1.z*qv.z + sr1.w*qv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            yo0 += __shfl_xor_sync(0xFFFFFFFFu, yo0, off);
            yo1 += __shfl_xor_sync(0xFFFFFFFFu, yo1, off);
        }
        if (lane == 0) {
            y_m[((size_t)m * 32 + hv) * 128 + dv0] = yo0;
            y_m[((size_t)m * 32 + hv) * 128 + dv1] = yo1;
        }
    }
    *reinterpret_cast<float4*>(s_row0) = sr0;
    *reinterpret_cast<float4*>(s_row1) = sr1;
}

// 5. M=64 Parallel Router Top-8 + SMEM-Resident Expert Deduplication (up to kMaxMoeChunks = 320 chunks!)
// Grid: 1 block, Block: 1024 threads (32 warps x 2 passes = 64 tokens!)
__global__ void q4_router_topk_dedup_m64_kernel(
    const float* __restrict__ logits_m,   // [64, 256]
    int32_t* __restrict__     topk_ids_m, // [64, 8]
    float* __restrict__       topk_w_m,   // [64, 8]
    int32_t* __restrict__     u_eid,      // [kMaxMoeChunks]
    int32_t* __restrict__     u_cnt,      // [kMaxMoeChunks]
    int32_t* __restrict__     u_flat,     // [kMaxMoeChunks * 8]
    int32_t* __restrict__     n_unique) { // [1]
    const int warp = threadIdx.x >> 5; // 0..31
    const int lane = threadIdx.x & 31;
    __shared__ int32_t s_ids[512];
    __shared__ unsigned int members[2][256];
    __shared__ int offsets[256], totals[8];
    const int tid = threadIdx.x;
    if (tid < 512) members[tid >> 8][tid & 255] = 0;

    for (int pass = 0; pass < 2; ++pass) {
        const int m = pass * 32 + warp;
        const float* row = logits_m + (size_t)m * 256;
        float v[8];
        float local_max = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = row[lane * 8 + i]; local_max = fmaxf(local_max, v[i]); }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));

        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = expf(v[i] - local_max); local_sum += v[i]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);

        const float inv_sum = 1.0f / local_sum;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

        float w_sum = 0.0f, sel_w[8];
        int32_t sel_id[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = -1.0f; int best_i = -1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) if (v[i] > best_v) { best_v = v[i]; best_i = lane * 8 + i; }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float pv = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                int   pi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
                if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
            }
            sel_w[k] = best_v; sel_id[k] = best_i; w_sum += best_v;
            if ((best_i >> 3) == lane) v[best_i & 7] = -2.0f;
        }
        if (lane == 0) {
            const float inv_w = 1.0f / (w_sum + 1e-12f);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                s_ids[m * 8 + k]      = sel_id[k];
                topk_ids_m[m * 8 + k] = sel_id[k];
                topk_w_m[m * 8 + k]   = sel_w[k] * inv_w;
            }
        }
    }
    // An expert occurs at most once per token. Two masks therefore encode
    // all 512 routes, and popcount gives a stable rank without a serial loop.
    __syncthreads();
    int eid = tid < 512 ? s_ids[tid] : 0;
    int row = tid / 8;
    if (tid < 512) atomicOr(&members[row / 32][eid], 1u << (row & 31));
    __syncthreads();
    if (tid < 256) {
        int count = __popc(members[0][tid]) + __popc(members[1][tid]);
        int chunks = (count + 7) / 8, scan = chunks;
        for (int d = 1; d < 32; d <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, scan, d);
            if (lane >= d) scan += x;
        }
        if (lane == 31) totals[warp] = scan;
        offsets[tid] = scan - chunks;
    }
    __syncthreads();
    if (tid < 256) {
        int prefix = 0;
        for (int w = 0; w < warp; ++w) prefix += totals[w];
        offsets[tid] += prefix;
        if (tid == 255) *n_unique = prefix + totals[7];
    }
    __syncthreads();
    if (tid < 512) {
        int rank = __popc(members[row / 32][eid] & ((1u << (row & 31)) - 1));
        if (row >= 32) rank += __popc(members[0][eid]);
        int slot = offsets[eid] + rank / 8;
        u_flat[slot * 8 + (rank & 7)] = tid;
        if ((rank & 7) == 0) {
            u_eid[slot] = eid;
            u_cnt[slot] = min(8, __popc(members[0][eid]) + __popc(members[1][eid]) - rank);
        }
    }
}

// 6. M=64 Deduplicated MoE Gate+Up MMA with SMEM-cached x_rot[8][16] (1x global load per K-tile!)
// Grid: dim3(512/128, 1, 2 * kMaxMoeChunks), Block: 256 threads
template <int K_BITS, bool HALF>
__device__ __forceinline__ void q4_moe16_gu_dedup_mma_m64_kernel_kb(
    const half* __restrict__            x_rot_m, // [64*16, 2048]
    const uint32_t* const* __restrict__ eg_tr,
    const half* const* __restrict__     eg_svh,
    const uint32_t* const* __restrict__ eu_tr,
    const half* const* __restrict__     eu_svh,
    const int32_t* __restrict__         u_eid,
    const int32_t* __restrict__         u_cnt,
    const int32_t* __restrict__         u_flat,  // [kMaxMoeChunks * 8]
    const int32_t* __restrict__         n_unique,
    float* __restrict__                 g_out_m, // [512, 512]
    float* __restrict__                 u_out_m,
    uint32_t (&sx)[2][8][8],
    float (&sy)[8][128]) {
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int z     = blockIdx.z;
    const int is_up = (z >= kMaxMoeChunks) ? 1 : 0;
    const int u     = is_up ? (z - kMaxMoeChunks) : z;
    if (u >= *n_unique) return;

    const int cnt = u_cnt[u];
    const int eid = u_eid[u];
    const uint32_t* trellis = is_up ? eu_tr[eid]  : eg_tr[eid];
    const half*     svh     = is_up ? eu_svh[eid] : eg_svh[eid];

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int t_off = lane << 3;
    const int tn    = blockIdx.x * 8 + warp;

    // Double-buffered SMEM x_rot[2][8][8] -> 1 __syncthreads() per K-tile instead of 2!
    const int xm = tid >> 3;
    const int xk = tid & 7;
    const uint32_t* xrow_ld = nullptr;
    if (tid < 64 && xm < cnt) {
        int f = u_flat[u * 8 + xm];
        xrow_ld = reinterpret_cast<const uint32_t*>(x_rot_m + (size_t)((f >> 3) * 16 + is_up * 8 + (f & 7)) * 2048);
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const size_t tile_stride = 32ull * tile_u32;
    const uint32_t* g_tile = trellis + (size_t)tn * tile_u32;

    if (tid < 64) sx[0][xm][xk] = xrow_ld ? __ldg(xrow_ld + xk) : 0u;
    uint32_t r0 = (lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
    uint32_t r1 = (tile_u32 > 32 && lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
    g_tile += tile_stride;
    __syncthreads();
    #pragma unroll 2
    for (int tk = 0; tk < 128; ++tk) {
        const int cur = tk & 1;
        const int nxt = cur ^ 1;
        if (tk + 1 < 128 && tid < 64) sx[nxt][xm][xk] = xrow_ld ? __ldg(xrow_ld + ((tk + 1) << 3) + xk) : 0u;
        uint32_t n0 = (tk + 1 < 128 && lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
        uint32_t n1 = (tk + 1 < 128 && tile_u32 > 32 && lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
        if (tk + 1 < 128) g_tile += tile_stride;
        uint32_t a0, a1, a2, a3;
        dq8_reg_to_mma_a<K_BITS, 2, HALF>(r0, r1, t_off, a0, a1, a2, a3);
        r0 = n0; r1 = n1;
        const uint32_t* xp = &sx[cur][group][tid4];
        p32_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, xp[0], xp[4]);
        __syncthreads();
    }
    const int c0 = warp * 16 + group;
    const int m0 = tid4 * 2, m1 = m0 + 1;
    if (m0 < cnt) { sy[m0][c0] = d0; sy[m0][c0 + 8] = d2; }
    if (m1 < cnt) { sy[m1][c0] = d1; sy[m1][c0 + 8] = d3; }
    __syncthreads();
    if (warp < cnt) {
        int f = u_flat[u * 8 + warp];
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sy[warp][lane * 4 + i];
        warp_hadamard_128(v);
        const half* sv = svh + blockIdx.x * 128 + lane * 4;
        float* dst = (is_up ? u_out_m : g_out_m) + (size_t)f * 512 + blockIdx.x * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = v[i] * __half2float(sv[i]);
    }
}

// Per-expert bit width (mixed-precision experts): k_tbl[proj * 256 + eid], proj 0=gate 1=up 2=down.
template <int K_BITS, bool HALF>
__global__ __launch_bounds__(256, 6)
void q4_moe16_gu_dedup_mma_m64_kernel(
    const half* __restrict__            x_rot_m, // [64*16, 2048]
    const uint32_t* const* __restrict__ eg_tr,
    const half* const* __restrict__     eg_svh,
    const uint32_t* const* __restrict__ eu_tr,
    const half* const* __restrict__     eu_svh,
    const int32_t* __restrict__         u_eid,
    const int32_t* __restrict__         u_cnt,
    const int32_t* __restrict__         u_flat,  // [kMaxMoeChunks * 8]
    const int32_t* __restrict__         n_unique,
    float* __restrict__                 g_out_m, // [512, 512]
    float* __restrict__                 u_out_m,
    const uint8_t* __restrict__ k_tbl) {
    __shared__ uint32_t sx[2][8][8];
    __shared__ float sy[8][128];
    if (k_tbl == nullptr) { q4_moe16_gu_dedup_mma_m64_kernel_kb<K_BITS, HALF>(x_rot_m, eg_tr, eg_svh, eu_tr, eu_svh, u_eid, u_cnt, u_flat, n_unique, g_out_m, u_out_m, sx, sy); return; }
    const int up_ = (blockIdx.z >= kMaxMoeChunks) ? 1 : 0; const int u_ = up_ ? (blockIdx.z - kMaxMoeChunks) : blockIdx.z; if (u_ >= *n_unique) return; const int eid_ = u_eid[u_]; const int proj_ = up_;
    switch (k_tbl[proj_ * 256 + eid_]) {
        case 4:  q4_moe16_gu_dedup_mma_m64_kernel_kb<2, false>(x_rot_m, eg_tr, eg_svh, eu_tr, eu_svh, u_eid, u_cnt, u_flat, n_unique, g_out_m, u_out_m, sx, sy); break;
        case 5:  q4_moe16_gu_dedup_mma_m64_kernel_kb<2, true >(x_rot_m, eg_tr, eg_svh, eu_tr, eu_svh, u_eid, u_cnt, u_flat, n_unique, g_out_m, u_out_m, sx, sy); break;
        case 6:  q4_moe16_gu_dedup_mma_m64_kernel_kb<3, false>(x_rot_m, eg_tr, eg_svh, eu_tr, eu_svh, u_eid, u_cnt, u_flat, n_unique, g_out_m, u_out_m, sx, sy); break;
        case 7:  q4_moe16_gu_dedup_mma_m64_kernel_kb<3, true >(x_rot_m, eg_tr, eg_svh, eu_tr, eu_svh, u_eid, u_cnt, u_flat, n_unique, g_out_m, u_out_m, sx, sy); break;
        case 8:  q4_moe16_gu_dedup_mma_m64_kernel_kb<4, false>(x_rot_m, eg_tr, eg_svh, eu_tr, eu_svh, u_eid, u_cnt, u_flat, n_unique, g_out_m, u_out_m, sx, sy); break;
        case 10: q4_moe16_gu_dedup_mma_m64_kernel_kb<5, false>(x_rot_m, eg_tr, eg_svh, eu_tr, eu_svh, u_eid, u_cnt, u_flat, n_unique, g_out_m, u_out_m, sx, sy); break;
        case 12: q4_moe16_gu_dedup_mma_m64_kernel_kb<6, false>(x_rot_m, eg_tr, eg_svh, eu_tr, eu_svh, u_eid, u_cnt, u_flat, n_unique, g_out_m, u_out_m, sx, sy); break;
        default: break;
    }
}

// 7. M=64 Deduplicated MoE Down MMA with SMEM-cached x_rot[8][16]!
// Grid: dim3(2048/128, 1, kMaxMoeChunks), Block: 256 threads
template <int K_BITS, bool HALF>
__device__ __forceinline__ void q4_moe8_down_dedup_mma_m64_kernel_kb(
    const half* __restrict__            x_rot_m, // [512, 512]
    const uint32_t* const* __restrict__ ed_tr,
    const half* const* __restrict__     ed_svh,
    const int32_t* __restrict__         u_eid,
    const int32_t* __restrict__         u_cnt,
    const int32_t* __restrict__         u_flat,  // [kMaxMoeChunks * 8]
    const int32_t* __restrict__         n_unique,
    float* __restrict__                 y_out_m,
    uint32_t (&sx)[2][8][8],
    float (&sy)[8][128]) {
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int u = blockIdx.z;
    if (u >= *n_unique) return;

    const int cnt = u_cnt[u];
    const int eid = u_eid[u];
    const uint32_t* trellis = ed_tr[eid];
    const half*     svh     = ed_svh[eid];

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int t_off = lane << 3;
    const int tn    = blockIdx.x * 8 + warp;
    const int xm = tid >> 3;
    const int xk = tid & 7;
    const uint32_t* xrow_ld = nullptr;
    if (tid < 64 && xm < cnt) {
        int f = u_flat[u * 8 + xm];
        xrow_ld = reinterpret_cast<const uint32_t*>(x_rot_m + (size_t)f * 512);
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const size_t tile_stride = 128ull * tile_u32;
    const uint32_t* g_tile = trellis + (size_t)tn * tile_u32;

    if (tid < 64) sx[0][xm][xk] = xrow_ld ? __ldg(xrow_ld + xk) : 0u;
    uint32_t r0 = (lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
    uint32_t r1 = (tile_u32 > 32 && lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
    g_tile += tile_stride;
    __syncthreads();
    #pragma unroll 2
    for (int tk = 0; tk < 32; ++tk) {
        const int cur = tk & 1;
        const int nxt = cur ^ 1;
        if (tk + 1 < 32 && tid < 64) sx[nxt][xm][xk] = xrow_ld ? __ldg(xrow_ld + ((tk + 1) << 3) + xk) : 0u;
        uint32_t n0 = (tk + 1 < 32 && lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
        uint32_t n1 = (tk + 1 < 32 && tile_u32 > 32 && lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
        if (tk + 1 < 32) g_tile += tile_stride;
        uint32_t a0, a1, a2, a3;
        dq8_reg_to_mma_a<K_BITS, 2, HALF>(r0, r1, t_off, a0, a1, a2, a3);
        r0 = n0; r1 = n1;
        const uint32_t* xp = &sx[cur][group][tid4];
        p32_mma_m16n8k16(d0, d1, d2, d3, a0, a1, a2, a3, xp[0], xp[4]);
        __syncthreads();
    }
    const int c0 = warp * 16 + group;
    const int m0 = tid4 * 2, m1 = m0 + 1;
    if (m0 < cnt) { sy[m0][c0] = d0; sy[m0][c0 + 8] = d2; }
    if (m1 < cnt) { sy[m1][c0] = d1; sy[m1][c0 + 8] = d3; }
    __syncthreads();
    if (warp < cnt) {
        int f = u_flat[u * 8 + warp];
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sy[warp][lane * 4 + i];
        warp_hadamard_128(v);
        const half* sv = svh + blockIdx.x * 128 + lane * 4;
        float* dst = y_out_m + (size_t)f * 2048 + blockIdx.x * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = v[i] * __half2float(sv[i]);
    }
}

// Per-expert bit width (mixed-precision experts): k_tbl[proj * 256 + eid], proj 0=gate 1=up 2=down.
template <int K_BITS, bool HALF>
__global__ __launch_bounds__(256, 6)
void q4_moe8_down_dedup_mma_m64_kernel(
    const half* __restrict__            x_rot_m, // [512, 512]
    const uint32_t* const* __restrict__ ed_tr,
    const half* const* __restrict__     ed_svh,
    const int32_t* __restrict__         u_eid,
    const int32_t* __restrict__         u_cnt,
    const int32_t* __restrict__         u_flat,  // [kMaxMoeChunks * 8]
    const int32_t* __restrict__         n_unique,
    float* __restrict__                 y_out_m,
    const uint8_t* __restrict__ k_tbl) {
    __shared__ uint32_t sx[2][8][8];
    __shared__ float sy[8][128];
    if (k_tbl == nullptr) { q4_moe8_down_dedup_mma_m64_kernel_kb<K_BITS, HALF>(x_rot_m, ed_tr, ed_svh, u_eid, u_cnt, u_flat, n_unique, y_out_m, sx, sy); return; }
    const int u_ = blockIdx.z; if (u_ >= *n_unique) return; const int eid_ = u_eid[u_]; const int proj_ = 2;
    switch (k_tbl[proj_ * 256 + eid_]) {
        case 4:  q4_moe8_down_dedup_mma_m64_kernel_kb<2, false>(x_rot_m, ed_tr, ed_svh, u_eid, u_cnt, u_flat, n_unique, y_out_m, sx, sy); break;
        case 5:  q4_moe8_down_dedup_mma_m64_kernel_kb<2, true >(x_rot_m, ed_tr, ed_svh, u_eid, u_cnt, u_flat, n_unique, y_out_m, sx, sy); break;
        case 6:  q4_moe8_down_dedup_mma_m64_kernel_kb<3, false>(x_rot_m, ed_tr, ed_svh, u_eid, u_cnt, u_flat, n_unique, y_out_m, sx, sy); break;
        case 7:  q4_moe8_down_dedup_mma_m64_kernel_kb<3, true >(x_rot_m, ed_tr, ed_svh, u_eid, u_cnt, u_flat, n_unique, y_out_m, sx, sy); break;
        case 8:  q4_moe8_down_dedup_mma_m64_kernel_kb<4, false>(x_rot_m, ed_tr, ed_svh, u_eid, u_cnt, u_flat, n_unique, y_out_m, sx, sy); break;
        case 10: q4_moe8_down_dedup_mma_m64_kernel_kb<5, false>(x_rot_m, ed_tr, ed_svh, u_eid, u_cnt, u_flat, n_unique, y_out_m, sx, sy); break;
        case 12: q4_moe8_down_dedup_mma_m64_kernel_kb<6, false>(x_rot_m, ed_tr, ed_svh, u_eid, u_cnt, u_flat, n_unique, y_out_m, sx, sy); break;
        default: break;
    }
}

// 8a. Stage the 1,024 selected sparse KV tokens ONCE from RAM/Hot into 0.56 MiB VRAM (overlapped w/ qsa_q!)
// Grid: dim3(kIdxTopBlocks, 2), Block: 128 threads (4 tokens x 32 u32 words -> 1 load/thread!)
template <int M_BATCH, int HOT_LEN, int HOT_MASK>
__global__ void q4_gather_sparse_kv_stage_kernel(
    const uint32_t* __restrict__ hot_kq,
    const half* __restrict__     hot_ks,
    const uint32_t* __restrict__ hot_vq,
    const half* __restrict__     hot_vs,
    const uint32_t* __restrict__ ram_kq,
    const half* __restrict__     ram_ks,
    const uint32_t* __restrict__ ram_vq,
    const half* __restrict__     ram_vs,
    const int32_t* __restrict__  sel_blk0,
    uint32_t* __restrict__       st_kq,   // [1024, 2, 32]
    half* __restrict__           st_ks,   // [1024, 2, 8]
    uint32_t* __restrict__       st_vq,   // [1024, 2, 32]
    half* __restrict__           st_vs,   // [1024, 2, 8]
    int32_t* __restrict__        st_tok,  // [1024]
    const int32_t* __restrict__  d_pos)
{
    const int pos_cur = *d_pos;
    const int route = blockIdx.z;
    const int max_seq_all = pos_cur + route * kRouteSpan + 1;
    if (pos_cur + M_BATCH <= HOT_LEN) return; // Direct VRAM path needs no staging.
    // Note: runs BEFORE prep_qkv writes the new M_BATCH tokens, so hot_kq/vq has [max(0, pos_cur - HOT_LEN) .. pos_cur - 1]!
    const int vram_start_pre = (pos_cur > HOT_LEN) ? (pos_cur - HOT_LEN) : 0;
    const int hot_start_all  = max_seq_all - kLocalAttnLen;

    const int bi  = route * kIdxTopBlocks + blockIdx.x;
    const int hkv = blockIdx.y; // 0..1
    const int b   = threadIdx.x >> 5; // 0..3
    const int w   = threadIdx.x & 31; // 0..31
    const int blk_id = sel_blk0[bi];
    const int tok_t  = (blk_id >= 0) ? ((blk_id << 2) + b) : -1;
    const bool valid = (tok_t >= 0 && tok_t < hot_start_all);
    const int out_idx = bi * 4 + b;
    if (hkv == 0 && w == 0) st_tok[out_idx] = valid ? tok_t : -1;
    if (!valid) return;

    const size_t dst_slot = (size_t)out_idx * 2 + hkv;
    if (tok_t >= vram_start_pre) {
        const size_t sslot = (size_t)(tok_t & HOT_MASK) * 2 + hkv;
        st_kq[dst_slot * 32 + w] = __ldg(hot_kq + sslot * 32 + w);
        st_vq[dst_slot * 32 + w] = __ldg(hot_vq + sslot * 32 + w);
        if (w < 8) {
            st_ks[dst_slot * 8 + w] = __ldg(hot_ks + sslot * 8 + w);
            st_vs[dst_slot * 8 + w] = __ldg(hot_vs + sslot * 8 + w);
        }
    } else if (ram_kq != nullptr) {
        const size_t rslot = (size_t)tok_t * 2 + hkv;
        st_kq[dst_slot * 32 + w] = ram_kq[rslot * 32 + w];
        st_vq[dst_slot * 32 + w] = ram_vq[rslot * 32 + w];
        if (w < 8) {
            st_ks[dst_slot * 8 + w] = ram_ks[rslot * 8 + w];
            st_vs[dst_slot * 8 + w] = ram_vs[rslot * 8 + w];
        }
    }
}

// 8b. Tensor Core m16n8k16 FlashDecoding Q4_0 QSA Prefill for M=64 (ZERO PCIe reads — reads VRAM stage!)
// Grid: dim3(2 * kPrefillKvSplits, 8), Block: 512 threads
// MIRROR: st_* hold this layer's archive at its original positions (only the selected blocks are filled in).
template <int HOT_LEN, int HOT_MASK, int M_BATCH = kPrefillM, int SPLITS = kPrefillKvSplits, bool MIRROR = false>
__global__ __launch_bounds__(512, 1)
void q4_qsa_attn_q4_tc_prefill64_kernel(
    const float* __restrict__    q_m,       // [64, 4096]
    const uint32_t* __restrict__ hot_kq,
    const half* __restrict__     hot_ks,
    const uint32_t* __restrict__ hot_vq,
    const half* __restrict__     hot_vs,
    const uint32_t* __restrict__ st_kq,     // [1024, 2, 32] in VRAM!
    const half* __restrict__     st_ks,     // [1024, 2, 8]
    const uint32_t* __restrict__ st_vq,
    const half* __restrict__     st_vs,
    const int32_t* __restrict__  st_tok,    // [1024]
    float* __restrict__          part_o,    // [64, 16, kPrefillKvSplits, 256]
    float* __restrict__          part_ml,   // [64, 16, kPrefillKvSplits, 2]
    const int32_t* __restrict__  d_pos,
    const int32_t* __restrict__  sel_blk,
    const int* valid_rows = nullptr)
{
    const int hkv     = blockIdx.x / SPLITS;
    const int sp      = blockIdx.x % SPLITS;
    const int m_base  = blockIdx.y * 8; // 0, 8, ..., 56
    const int pos0    = (*d_pos) + m_base;
    const int rows = valid_rows ? *valid_rows : M_BATCH;
    if (m_base >= rows) return;
    const int max_seq_len = *d_pos + min(m_base + 8, rows);

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int q_tile = warp >> 2;
    const int d_warp = warp & 3;
    const int group  = lane >> 2;
    const int tid4   = lane & 3;

    const int route = m_base / kRouteSpan;
    const int route_len = *d_pos + route * kRouteSpan + 1;
    const int hot_start = max(0, route_len - kLocalAttnLen);
    const bool has_hot    = (hot_start + sp * 16) < max_seq_len;
    const bool has_sparse = hot_start > 0;

    const int tok0 = m_base + q_tile * 2;
    const int tok1 = tok0 + 1;
    const int hq_g = hkv * 8 + group;

    if (!has_hot && !has_sparse) {
        if (d_warp == 0 && tid4 == 0) {
            size_t o0 = ((size_t)(tok0 * 16 + hq_g) * SPLITS + sp) * 2;
            size_t o1 = ((size_t)(tok1 * 16 + hq_g) * SPLITS + sp) * 2;
            part_ml[o0] = -1e30f; part_ml[o0 + 1] = 0.0f;
            part_ml[o1] = -1e30f; part_ml[o1 + 1] = 0.0f;
        }
        return;
    }

    constexpr float inv_sqrt_dh = 0.0625f;
    uint32_t q_a0[4], q_a1[4], q_a2[4], q_a3[4];
    const float* qp0 = q_m + (size_t)tok0 * 4096 + hq_g * 256 + d_warp * 64;
    const float* qp1 = q_m + (size_t)tok1 * 4096 + hq_g * 256 + d_warp * 64;
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        int off0 = kd * 16 + tid4 * 2;
        int off1 = off0 + 8;
        half2 h0 = __floats2half2_rn(qp0[off0] * inv_sqrt_dh, qp0[off0 + 1] * inv_sqrt_dh);
        half2 h1 = __floats2half2_rn(qp1[off0] * inv_sqrt_dh, qp1[off0 + 1] * inv_sqrt_dh);
        half2 h2 = __floats2half2_rn(qp0[off1] * inv_sqrt_dh, qp0[off1 + 1] * inv_sqrt_dh);
        half2 h3 = __floats2half2_rn(qp1[off1] * inv_sqrt_dh, qp1[off1 + 1] * inv_sqrt_dh);
        q_a0[kd] = *reinterpret_cast<uint32_t*>(&h0);
        q_a1[kd] = *reinterpret_cast<uint32_t*>(&h1);
        q_a2[kd] = *reinterpret_cast<uint32_t*>(&h2);
        q_a3[kd] = *reinterpret_cast<uint32_t*>(&h3);
    }

    float o_d0[8] = {0}, o_d1[8] = {0}, o_d2[8] = {0}, o_d3[8] = {0};
    float m_row0 = -1e30f, l_row0 = 0.0f;
    float m_row1 = -1e30f, l_row1 = 0.0f;

    alignas(16) __shared__ half  s_K[16][264];
    alignas(16) __shared__ half  s_V[16][264];
    __shared__ float s_S[4][4][16][16];
    __shared__ int   s_tok_t[16];

    const int ld_b  = tid >> 5;
    const int ld_w  = tid & 31;
    const int ld_g  = ld_w >> 2;

    auto run_tile_16 = [&](bool check_causal) {
        __syncthreads();
        #pragma unroll
        for (int kn = 0; kn < 2; ++kn) {
            const int b_off = kn * 8;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int kd = 0; kd < 4; ++kd) {
                const half* kp = &s_K[b_off + group][d_warp * 64 + kd * 16 + tid4 * 2];
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(kp);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(kp + 8);
                p32_mma_m16n8k16(s0, s1, s2, s3, q_a0[kd], q_a1[kd], q_a2[kd], q_a3[kd], b0, b1);
            }
            s_S[q_tile][d_warp][group][b_off + tid4 * 2]     = s0;
            s_S[q_tile][d_warp][group][b_off + tid4 * 2 + 1] = s1;
            s_S[q_tile][d_warp][group + 8][b_off + tid4 * 2]     = s2;
            s_S[q_tile][d_warp][group + 8][b_off + tid4 * 2 + 1] = s3;
        }
        __syncthreads();

        const int t_qt = tid & 127;
        const int rr   = t_qt >> 3;
        const int cc0  = (t_qt & 7) * 2;
        const int cc1  = cc0 + 1;
        const int rpos = (*d_pos) + m_base + q_tile * 2 + (rr >> 3);
        int t0 = s_tok_t[cc0];
        int t1 = s_tok_t[cc1];
        float v0 = (t0 < 0 || (check_causal && t0 > rpos))
                   ? -1e30f
                   : (s_S[q_tile][0][rr][cc0] + s_S[q_tile][1][rr][cc0] + s_S[q_tile][2][rr][cc0] + s_S[q_tile][3][rr][cc0]);
        float v1 = (t1 < 0 || (check_causal && t1 > rpos))
                   ? -1e30f
                   : (s_S[q_tile][0][rr][cc1] + s_S[q_tile][1][rr][cc1] + s_S[q_tile][2][rr][cc1] + s_S[q_tile][3][rr][cc1]);
        s_S[q_tile][0][rr][cc0] = v0;
        s_S[q_tile][0][rr][cc1] = v1;
        __syncthreads();

        const int c_lo = tid4 * 2;
        const int c_hi = c_lo + 8;

        float r0_0 = s_S[q_tile][0][group][c_lo];
        float r0_1 = s_S[q_tile][0][group][c_lo + 1];
        float r0_2 = s_S[q_tile][0][group][c_hi];
        float r0_3 = s_S[q_tile][0][group][c_hi + 1];
        float r0_max = fmaxf(fmaxf(r0_0, r0_1), fmaxf(r0_2, r0_3));
        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xFFFFFFFFu, r0_max, 1));
        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xFFFFFFFFu, r0_max, 2));
        uint32_t p_a0 = 0u, p_a2 = 0u;
        if (r0_max > -1e20f) {
            float nm = fmaxf(m_row0, r0_max);
            float eo = (m_row0 > -1e20f) ? expf(m_row0 - nm) : 0.0f;
            float p0 = (r0_0 > -1e20f) ? expf(r0_0 - nm) : 0.0f;
            float p1 = (r0_1 > -1e20f) ? expf(r0_1 - nm) : 0.0f;
            float p2 = (r0_2 > -1e20f) ? expf(r0_2 - nm) : 0.0f;
            float p3 = (r0_3 > -1e20f) ? expf(r0_3 - nm) : 0.0f;
            float rsum = p0 + p1 + p2 + p3;
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            l_row0 = l_row0 * eo + rsum;
            m_row0 = nm;
            #pragma unroll
            for (int n = 0; n < 8; ++n) { o_d0[n] *= eo; o_d1[n] *= eo; }
            half2 hp0 = __floats2half2_rn(p0, p1);
            half2 hp2 = __floats2half2_rn(p2, p3);
            p_a0 = *reinterpret_cast<uint32_t*>(&hp0);
            p_a2 = *reinterpret_cast<uint32_t*>(&hp2);
        }

        float r1_0 = s_S[q_tile][0][group + 8][c_lo];
        float r1_1 = s_S[q_tile][0][group + 8][c_lo + 1];
        float r1_2 = s_S[q_tile][0][group + 8][c_hi];
        float r1_3 = s_S[q_tile][0][group + 8][c_hi + 1];
        float r1_max = fmaxf(fmaxf(r1_0, r1_1), fmaxf(r1_2, r1_3));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xFFFFFFFFu, r1_max, 1));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xFFFFFFFFu, r1_max, 2));
        uint32_t p_a1 = 0u, p_a3 = 0u;
        if (r1_max > -1e20f) {
            float nm = fmaxf(m_row1, r1_max);
            float eo = (m_row1 > -1e20f) ? expf(m_row1 - nm) : 0.0f;
            float p0 = (r1_0 > -1e20f) ? expf(r1_0 - nm) : 0.0f;
            float p1 = (r1_1 > -1e20f) ? expf(r1_1 - nm) : 0.0f;
            float p2 = (r1_2 > -1e20f) ? expf(r1_2 - nm) : 0.0f;
            float p3 = (r1_3 > -1e20f) ? expf(r1_3 - nm) : 0.0f;
            float rsum = p0 + p1 + p2 + p3;
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
            l_row1 = l_row1 * eo + rsum;
            m_row1 = nm;
            #pragma unroll
            for (int n = 0; n < 8; ++n) { o_d2[n] *= eo; o_d3[n] *= eo; }
            half2 hp1 = __floats2half2_rn(p0, p1);
            half2 hp3 = __floats2half2_rn(p2, p3);
            p_a1 = *reinterpret_cast<uint32_t*>(&hp1);
            p_a3 = *reinterpret_cast<uint32_t*>(&hp3);
        }

        const int v_k0 = tid4 * 2;
        const int v_k1 = v_k0 + 8;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int dim = d_warp * 64 + n * 8 + group;
            half2 hv0 = make_half2(s_V[v_k0][dim], s_V[v_k0 + 1][dim]);
            half2 hv1 = make_half2(s_V[v_k1][dim], s_V[v_k1 + 1][dim]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&hv0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&hv1);
            p32_mma_m16n8k16(o_d0[n], o_d1[n], o_d2[n], o_d3[n], p_a0, p_a1, p_a2, p_a3, b0, b1);
        }
        __syncthreads();
    };

    auto unpack_q4_to_smem = [&](uint32_t kw, float ksc, uint32_t vw, float vsc) {
        half kh[8], vh[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            kh[i] = __float2half_rn((float)((int)((kw >> (i * 4)) & 0xFu) - 8) * ksc);
            vh[i] = __float2half_rn((float)((int)((vw >> (i * 4)) & 0xFu) - 8) * vsc);
        }
        *reinterpret_cast<int4*>(&s_K[ld_b][ld_w * 8]) = *reinterpret_cast<const int4*>(kh);
        *reinterpret_cast<int4*>(&s_V[ld_b][ld_w * 8]) = *reinterpret_cast<const int4*>(vh);
    };

    // Part A: Hot local window (100% VRAM!)
    for (int t0 = hot_start + sp * 16; t0 < max_seq_len; t0 += SPLITS * 16) {
        int tok_t = t0 + ld_b;
        bool valid = (tok_t < max_seq_len);
        if (ld_w == 0) s_tok_t[ld_b] = valid ? tok_t : -1;
        if (valid) {
            int slot = (MIRROR || st_tok ? (tok_t & HOT_MASK) : tok_t) * 2 + hkv;
            uint32_t kw = __ldg(hot_kq + (size_t)slot * 32 + ld_w);
            float ksc   = __half2float(__ldg(hot_ks + (size_t)slot * 8 + ld_g));
            uint32_t vw = __ldg(hot_vq + (size_t)slot * 32 + ld_w);
            float vsc   = __half2float(__ldg(hot_vs + (size_t)slot * 8 + ld_g));
            unpack_q4_to_smem(kw, ksc, vw, vsc);
        } else {
            *reinterpret_cast<int4*>(&s_K[ld_b][ld_w * 8]) = make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(&s_V[ld_b][ld_w * 8]) = make_int4(0, 0, 0, 0);
        }
        bool need_mask = (t0 + 16 > pos0 + 1);
        run_tile_16(need_mask);
    }

    // Up to ring capacity, read selected blocks directly. Beyond it, the gather
    // ran before the ring was overwritten and staged both hot and cold slots.
    if (has_sparse) {
        const bool listed = !MIRROR && st_tok && *d_pos + M_BATCH > HOT_LEN;
        const int cold_end = MIRROR ? *d_pos + rows - HOT_LEN : 0;
        const int kGroups = min(kIdxTopBlocks / 4, (hot_start + 15) / 16);
        for (int bi_grp = sp; bi_grp < kGroups; bi_grp += SPLITS) {
            int st_idx = route * kIdxTopBlocks * 4 + bi_grp * 16 + ld_b;
            int tok_t = listed ? st_tok[st_idx] : sel_blk[st_idx >> 2] * 4 + (ld_b & 3);
            bool valid = (tok_t >= 0 && tok_t < hot_start);
            if (ld_w == 0) s_tok_t[ld_b] = valid ? tok_t : -1;
            if (valid) {
                const bool staged = MIRROR ? tok_t < cold_end : listed;
                size_t slot = (size_t)(listed ? st_idx : MIRROR && !staged ? (tok_t & HOT_MASK) : tok_t) * 2 + hkv;
                uint32_t kw = __ldg((staged ? st_kq : hot_kq) + slot * 32 + ld_w);
                float ksc   = __half2float(__ldg((staged ? st_ks : hot_ks) + slot * 8 + ld_g));
                uint32_t vw = __ldg((staged ? st_vq : hot_vq) + slot * 32 + ld_w);
                float vsc   = __half2float(__ldg((staged ? st_vs : hot_vs) + slot * 8 + ld_g));
                unpack_q4_to_smem(kw, ksc, vw, vsc);
            } else {
                *reinterpret_cast<int4*>(&s_K[ld_b][ld_w * 8]) = make_int4(0, 0, 0, 0);
                *reinterpret_cast<int4*>(&s_V[ld_b][ld_w * 8]) = make_int4(0, 0, 0, 0);
            }
            run_tile_16(false);
        }
    }

    size_t base0 = (size_t)(tok0 * 16 + hq_g) * SPLITS + sp;
    size_t base1 = (size_t)(tok1 * 16 + hq_g) * SPLITS + sp;
    float* po0 = part_o + base0 * 256 + d_warp * 64;
    float* po1 = part_o + base1 * 256 + d_warp * 64;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int col = n * 8 + tid4 * 2;
        po0[col]     = o_d0[n]; po0[col + 1] = o_d1[n];
        po1[col]     = o_d2[n]; po1[col + 1] = o_d3[n];
    }
    if (d_warp == 0 && tid4 == 0) {
        part_ml[base0 * 2] = m_row0; part_ml[base0 * 2 + 1] = l_row0;
        part_ml[base1 * 2] = m_row1; part_ml[base1 * 2 + 1] = l_row1;
    }
}

// 9. In-graph position & PLE history advance for zero-sync pipelined GPU prefill!
template <int M>
__global__ void q4_advance_prefill_state_kernel(
    int32_t* __restrict__          d_pos,
    int64_t* __restrict__          d_ple_hist,
    const int32_t* __restrict__    d_toks,
    const PleGpuMeta* __restrict__ meta)
{
    if (threadIdx.x != 0) return;
    *d_pos += M;
    int64_t t2 = d_ple_hist[0], t1 = d_ple_hist[1];
    int64_t eos = meta->eos_token_id;
    for (int m = 0; m < M; ++m) {
        int64_t t0 = (int64_t)d_toks[m];
        if (t0 == eos) { t2 = t1 = eos; }
        else { t2 = t1; t1 = t0; }
    }
    d_ple_hist[0] = t2;
    d_ple_hist[1] = t1;
}

} // namespace ember::qwen4
