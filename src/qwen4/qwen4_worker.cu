// Ember Qwen4-35B-A3B v3 CUDA-GRAPHED + VECTORIZED REAL-WEIGHT STREAMING WORKER
//
// Upgrades over v1 (29 tok/s -> target 100-150+ tok/s raw real weights!):
//   1. Vectorized int4 (8x FP16) GatedResidual GEMV (~17 ms -> ~1.0 ms!)
//   2. Fused F16 svh inside EXL3 Tensor Core MMA (eliminates 320 launches/tok!)
//   3. 70-SM split-K on GDN O (sk=4), QSA O (sk=4), QSA K/V (sk=8), Shared Expert (sk=8/4)
//   4. Full 40-layer static CUDA Graph capture (1 single cudaGraphLaunch per token!)

#include "qwen4_fast_ops.cuh"
#include "qwen4_mtp_spec.cuh"
#include "qwen4_128k_kv.cuh"
#include "qwen4_prefill32.cuh"
#include "qwen4_vision.cuh"
#include "qwen4_expert_stats.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ember::qwen4 {

struct Exl3LinearPtrs {
    const uint32_t* trellis = nullptr;
    const half*     suh     = nullptr;
    const half*     svh     = nullptr;
    int             w16     = 48;
};

struct GrPtrs {
    const half*   hc_norm  = nullptr;
    const int8_t* down_q   = nullptr;
    const half*   down_sc  = nullptr;
    const int8_t* up_q     = nullptr;
    const half*   up_sc    = nullptr;
    const half*   inject   = nullptr;
};

struct LayerPtrs {
    bool is_qsa = false;
    int  gdn_i  = -1;
    int  qsa_i  = -1;
    GrPtrs attn_hc;
    GrPtrs mlp_hc;

    Exl3LinearPtrs gdn_qkv, gdn_z, gdn_o;
    const half*     gdn_a       = nullptr;
    const half*     gdn_b       = nullptr;
    const uint16_t* gdn_conv    = nullptr;
    const uint16_t* gdn_A_log   = nullptr;
    const uint16_t* gdn_dt_bias = nullptr;
    const uint16_t* gdn_norm    = nullptr;

    Exl3LinearPtrs  qsa_q, qsa_k, qsa_v, qsa_o, qsa_idx_qk;
    const uint16_t* qsa_q_norm = nullptr;
    const uint16_t* qsa_k_norm = nullptr;
    const uint16_t* qsa_idx_qln = nullptr;
    const uint16_t* qsa_idx_kln = nullptr;

    bool has_ple = false;
    const half*     ple_key_proj   = nullptr;
    const half*     ple_val_proj   = nullptr;
    const uint16_t* ple_norm_q     = nullptr;
    const uint16_t* ple_norm_k     = nullptr;
    const uint16_t* ple_norm_conv  = nullptr;
    const half*     ple_conv1d     = nullptr;

    const half*     mlp_gate = nullptr;
    const half*     sh_gate  = nullptr;
    Exl3LinearPtrs  sh_g, sh_u, sh_d;
    int             exp_w16  = 48;
    const uint32_t** d_eg_tr  = nullptr;
    const half**     d_eg_suh = nullptr;
    const half**     d_eg_svh = nullptr;
    const uint32_t** d_eu_tr  = nullptr;
    const half**     d_eu_suh = nullptr;
    const half**     d_eu_svh = nullptr;
    const uint32_t** d_ed_tr  = nullptr;
    const half**     d_ed_suh = nullptr;
    const half**     d_ed_svh = nullptr;
    const uint8_t*   d_ek     = nullptr;   // [3][256] per-expert bit width (gate, up, down); nullptr = uniform
};

// Fused 16-slice (8 gate + 8 up) rotation: gridDim.y = 16 (0..7 gate, 8..15 up) -> 1 launch!
__global__ void q4_moe16_gu_rot_in_kernel(
    const float* __restrict__       x,         // [2048]
    const half* const* __restrict__ g_suh_tbl, // [256]
    const half* const* __restrict__ u_suh_tbl, // [256]
    const int32_t* __restrict__     topk_ids,  // [8]
    half* __restrict__              x_rot_16   // [16, 2048]
) {
    int slot = blockIdx.y; // 0..7 gate, 8..15 up
    int blk  = blockIdx.x; // 0..15
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    int eid  = topk_ids[slot & 7] & 255;
    const half* suh = (slot < 8) ? g_suh_tbl[eid] : u_suh_tbl[eid];
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x[base + i] * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_16 + (size_t)slot * 2048 + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

// Fused 16-slice (8 gate + 8 up) ZERO-SMEM EXL3 MMA: gridDim = (4, 1, 16) = 64 blocks (91% of 70 SMs!)
template <int K_BITS, bool HALF>
__device__ __forceinline__ void q4_moe16_gu_ptr_mma_kernel_kb(
    const half* __restrict__            x_rot_16,
    const uint32_t* const* __restrict__ g_tr_tbl,
    const half* const* __restrict__     g_svh_tbl,
    const uint32_t* const* __restrict__ u_tr_tbl,
    const half* const* __restrict__     u_svh_tbl,
    const int32_t* __restrict__         topk_ids,
    float* __restrict__                 y_g8, // [8, 512]
    float* __restrict__                 y_u8  // [8, 512]
,
    float (&s_out)[128]) {
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int slot = blockIdx.z; // 0..7 gate, 8..15 up
    const int eid  = topk_ids[slot & 7] & 255;
    const uint32_t* trellis = (slot < 8) ? g_tr_tbl[eid]  : u_tr_tbl[eid];
    const half*     svh     = (slot < 8) ? g_svh_tbl[eid] : u_svh_tbl[eid];
    const half*     x_ptr   = x_rot_16 + (size_t)slot * 2048;
    float*          y_ptr   = ((slot < 8) ? y_g8 : y_u8) + (size_t)(slot & 7) * 512;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_k = 2048 >> 4;
    const int tiles_n = 512  >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int t_off   = lane << 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const size_t tile_stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g_tile   = trellis + (size_t)tn * tile_u32;

    uint32_t r0 = (lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
    uint32_t r1 = (tile_u32 > 32 && lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
    g_tile += tile_stride;
    #pragma unroll 2
    for (int tk = 0; tk < tiles_k; ++tk) {
        uint32_t n0 = (tk + 1 < tiles_k && lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
        uint32_t n1 = (tk + 1 < tiles_k && tile_u32 > 32 && lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
        if (tk + 1 < tiles_k) g_tile += tile_stride;
        uint32_t b0 = 0u, b1 = 0u;
        if (group == 0) {
            const half* xr = x_ptr + (tk << 4) + (tid4 << 1);
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
        uint32_t a0, a1, a2, a3;
        dq8_reg_to_mma_a<K_BITS, 2, HALF>(r0, r1, t_off, a0, a1, a2, a3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        r0 = n0; r1 = n1;
    }
    if (tid4 == 0) {
        int c0 = warp * 16 + group;
        s_out[c0]     = d0;
        s_out[c0 + 8] = d2;
    }
    __syncthreads();
    if (warp == 0) {
        int col_base = blockIdx.x * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s_out[lane * 4 + i];
        warp_hadamard_128(v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) y_ptr[col_base + i] = v[i] * __half2float(svh[col_base + i]);
    }
}

// Per-expert bit width (mixed-precision experts): k_tbl[proj * 256 + eid], proj 0=gate 1=up 2=down.
template <int K_BITS, bool HALF>
__global__ __launch_bounds__(256, 4)
void q4_moe16_gu_ptr_mma_kernel(
    const half* __restrict__            x_rot_16,
    const uint32_t* const* __restrict__ g_tr_tbl,
    const half* const* __restrict__     g_svh_tbl,
    const uint32_t* const* __restrict__ u_tr_tbl,
    const half* const* __restrict__     u_svh_tbl,
    const int32_t* __restrict__         topk_ids,
    float* __restrict__                 y_g8, // [8, 512]
    float* __restrict__                 y_u8  // [8, 512]
,
    const uint8_t* __restrict__ k_tbl) {
    __shared__ float s_out[128];
    if (k_tbl == nullptr) { q4_moe16_gu_ptr_mma_kernel_kb<K_BITS, HALF>(x_rot_16, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, topk_ids, y_g8, y_u8, s_out); return; }
    const int slot_ = blockIdx.z; const int eid_ = topk_ids[slot_ & 7] & 255; const int proj_ = (slot_ < 8) ? 0 : 1;
    switch (k_tbl[proj_ * 256 + eid_]) {
        case 4:  q4_moe16_gu_ptr_mma_kernel_kb<2, false>(x_rot_16, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, topk_ids, y_g8, y_u8, s_out); break;
        case 5:  q4_moe16_gu_ptr_mma_kernel_kb<2, true >(x_rot_16, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, topk_ids, y_g8, y_u8, s_out); break;
        case 6:  q4_moe16_gu_ptr_mma_kernel_kb<3, false>(x_rot_16, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, topk_ids, y_g8, y_u8, s_out); break;
        case 7:  q4_moe16_gu_ptr_mma_kernel_kb<3, true >(x_rot_16, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, topk_ids, y_g8, y_u8, s_out); break;
        case 8:  q4_moe16_gu_ptr_mma_kernel_kb<4, false>(x_rot_16, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, topk_ids, y_g8, y_u8, s_out); break;
        case 10: q4_moe16_gu_ptr_mma_kernel_kb<5, false>(x_rot_16, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, topk_ids, y_g8, y_u8, s_out); break;
        case 12: q4_moe16_gu_ptr_mma_kernel_kb<6, false>(x_rot_16, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, topk_ids, y_g8, y_u8, s_out); break;
        default: break;
    }
}

// FUSED SwiGLU + MoE8 input rotation (eliminates 40 swiglu launches + 40x 16KB round-trip!)
__global__ void q4_moe8_swiglu_rot_in_kernel(
    const float* __restrict__       g_8,     // [8, 512]
    const float* __restrict__       u_8,     // [8, 512]
    const half* const* __restrict__ suh_tbl, // [256]
    const int32_t* __restrict__     topk_ids,// [8]
    half* __restrict__              x_rot_8  // [8, 512]
) {
    int e_slot = blockIdx.y;
    int blk    = blockIdx.x; // 0..3
    int lane   = threadIdx.x & 31;
    int base   = blk * 128 + lane * 4;
    int eid    = topk_ids[e_slot] & 255;
    const half*  suh = suh_tbl[eid];
    const float* gp  = g_8 + (size_t)e_slot * 512 + base;
    const float* up  = u_8 + (size_t)e_slot * 512 + base;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float gv = gp[i];
        float sg = (gv / (1.0f + expf(-gv))) * up[i];
        v[i] = sg * __half2float(suh[base + i]);
    }
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_8 + (size_t)e_slot * 512 + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

__global__ void q4_moe8_rot_in_kernel(
    const float* __restrict__       x,
    const half* const* __restrict__ suh_tbl,
    const int32_t* __restrict__     topk_ids,
    half* __restrict__              x_rot_8,
    int K_dim, bool per_exp) {
    int e_slot = blockIdx.y;
    int blk    = blockIdx.x;
    int lane   = threadIdx.x & 31;
    int base   = blk * 128 + lane * 4;
    int eid    = topk_ids[e_slot] & 255;
    const half* suh = suh_tbl[eid];
    const float* xp = per_exp ? (x + (size_t)e_slot * K_dim) : x;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = xp[base + i] * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_8 + (size_t)e_slot * K_dim + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

template <int K_BITS, bool HALF>
__device__ __forceinline__ void q4_moe8_ptr_mma_kernel_kb(
    const half* __restrict__            x_rot_8,
    const uint32_t* const* __restrict__ tr_tbl,
    const half* const* __restrict__     svh_tbl,
    const int32_t* __restrict__         topk_ids,
    float* __restrict__                 y_8,
    int K_dim, int N_dim,
    float (&s_out)[128]) {
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int e_slot = blockIdx.z;
    const int eid    = topk_ids[e_slot] & 255;
    const uint32_t* trellis = tr_tbl[eid];
    const half*     svh     = svh_tbl[eid];
    const half*     x_ptr   = x_rot_8 + (size_t)e_slot * K_dim;
    float*          y_ptr   = y_8 + (size_t)e_slot * N_dim;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int t_off   = lane << 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const size_t tile_stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g_tile   = trellis + (size_t)tn * tile_u32;

    uint32_t r0 = (lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
    uint32_t r1 = (tile_u32 > 32 && lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
    g_tile += tile_stride;
    #pragma unroll 2
    for (int tk = 0; tk < tiles_k; ++tk) {
        uint32_t n0 = (tk + 1 < tiles_k && lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
        uint32_t n1 = (tk + 1 < tiles_k && tile_u32 > 32 && lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
        if (tk + 1 < tiles_k) g_tile += tile_stride;
        uint32_t b0 = 0u, b1 = 0u;
        if (group == 0) {
            const half* xr = x_ptr + (tk << 4) + (tid4 << 1);
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
        uint32_t a0, a1, a2, a3;
        dq8_reg_to_mma_a<K_BITS, 2, HALF>(r0, r1, t_off, a0, a1, a2, a3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        r0 = n0; r1 = n1;
    }
    if (tid4 == 0) {
        int c0 = warp * 16 + group;
        s_out[c0]     = d0;
        s_out[c0 + 8] = d2;
    }
    __syncthreads();
    if (warp == 0) {
        int col_base = blockIdx.x * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s_out[lane * 4 + i];
        warp_hadamard_128(v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) y_ptr[col_base + i] = v[i] * __half2float(svh[col_base + i]);
    }
}

// Per-expert bit width (mixed-precision experts): k_tbl[proj * 256 + eid], proj 0=gate 1=up 2=down.
template <int K_BITS, bool HALF>
__global__ __launch_bounds__(256, 4)
void q4_moe8_ptr_mma_kernel(
    const half* __restrict__            x_rot_8,
    const uint32_t* const* __restrict__ tr_tbl,
    const half* const* __restrict__     svh_tbl,
    const int32_t* __restrict__         topk_ids,
    float* __restrict__                 y_8,
    int K_dim, int N_dim,
    const uint8_t* __restrict__ k_tbl) {
    __shared__ float s_out[128];
    if (k_tbl == nullptr) { q4_moe8_ptr_mma_kernel_kb<K_BITS, HALF>(x_rot_8, tr_tbl, svh_tbl, topk_ids, y_8, K_dim, N_dim, s_out); return; }
    const int eid_ = topk_ids[blockIdx.z] & 255; const int proj_ = 2;
    switch (k_tbl[proj_ * 256 + eid_]) {
        case 4:  q4_moe8_ptr_mma_kernel_kb<2, false>(x_rot_8, tr_tbl, svh_tbl, topk_ids, y_8, K_dim, N_dim, s_out); break;
        case 5:  q4_moe8_ptr_mma_kernel_kb<2, true >(x_rot_8, tr_tbl, svh_tbl, topk_ids, y_8, K_dim, N_dim, s_out); break;
        case 6:  q4_moe8_ptr_mma_kernel_kb<3, false>(x_rot_8, tr_tbl, svh_tbl, topk_ids, y_8, K_dim, N_dim, s_out); break;
        case 7:  q4_moe8_ptr_mma_kernel_kb<3, true >(x_rot_8, tr_tbl, svh_tbl, topk_ids, y_8, K_dim, N_dim, s_out); break;
        case 8:  q4_moe8_ptr_mma_kernel_kb<4, false>(x_rot_8, tr_tbl, svh_tbl, topk_ids, y_8, K_dim, N_dim, s_out); break;
        case 10: q4_moe8_ptr_mma_kernel_kb<5, false>(x_rot_8, tr_tbl, svh_tbl, topk_ids, y_8, K_dim, N_dim, s_out); break;
        case 12: q4_moe8_ptr_mma_kernel_kb<6, false>(x_rot_8, tr_tbl, svh_tbl, topk_ids, y_8, K_dim, N_dim, s_out); break;
        default: break;
    }
}

__global__ void q4_moe_reduce_add_shared_kernel(
    const float* __restrict__ y_8,
    const float* __restrict__ topk_w,
    const float* __restrict__ sh_d,
    const float* __restrict__ sh_gate,
    float* __restrict__       y_out) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < 2048) {
        float s = (*sh_gate) * sh_d[d];
        #pragma unroll
        for (int e = 0; e < 8; ++e) s = fmaf(topk_w[e], y_8[e * 2048 + d], s);
        y_out[d] = s;
    }
}

__global__ void q4_argmax_block_kernel(const float* __restrict__ logits, float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, int N) {
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;
    float bv = -1e30f; int32_t bi = 0;
    for (int idx = i; idx < N; idx += gridDim.x * blockDim.x) {
        float v = logits[idx];
        if (v > bv) { bv = v; bi = idx; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t pi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (pv > bv) { bv = pv; bi = pi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0]; int32_t mi = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > mv) { mv = sv[w]; mi = si[w]; }
        blk_val[blockIdx.x] = mv; blk_idx[blockIdx.x] = mi;
    }
}

__global__ void q4_argmax_final_kernel(const float* __restrict__ bv, const int32_t* __restrict__ bi, int32_t* __restrict__ out_id, int B) {
    float mv = bv[0]; int32_t mi = bi[0];
    for (int i = 1; i < B; ++i) if (bv[i] > mv) { mv = bv[i]; mi = bi[i]; }
    *out_id = mi;
}

struct GraphedQwen4Runner {
    Qwen4Engine        base;
    Qwen4Kv128K        kv128;
    Qwen4VisionEncoder vision;
    std::string        model_dir_str;
    std::vector<uint16_t> pending_img_embs; // [N_img, 2048] BF16 for next GEN/GENS!
    std::vector<std::pair<int,int>> pending_img_grids; // merged (rows, cols) per pending image (mRoPE)
    std::string    estats_path;                       // EMBER_EXPERT_STATS
    unsigned int*  d_ecnt = nullptr;                  // [40*256] routed-token counts
    float*         d_ewsum = nullptr;                 // [40*256] summed routing weights
    void estats_dump() {
        if (!d_ecnt) return;
        std::vector<unsigned int> c(40 * 256); std::vector<float> w(40 * 256);
        cudaMemcpy(c.data(), d_ecnt, c.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), d_ewsum, w.size() * 4, cudaMemcpyDeviceToHost);
        FILE* f = std::fopen(estats_path.c_str(), "w");
        if (!f) return;
        std::fprintf(f, "layer,expert,count,wsum\n");
        for (int l = 0; l < 40; ++l) for (int e = 0; e < 256; ++e)
            std::fprintf(f, "%d,%d,%u,%.4f\n", l, e, c[l * 256 + e], w[l * 256 + e]);
        std::fclose(f);
    }
    std::vector<uint64_t> pending_img_hashes;           // content hash per pending image (prefix-cache key)
    std::vector<size_t>   pending_img_ntoks;            // merged tokens per pending image
    std::vector<std::pair<uint64_t, std::vector<uint16_t>>> img_cache; // recent encodes (LRU-ish, max 8)
    // Hashes of the images whose pad tokens all lie inside toks[0..n) (images are consumed in order).
    std::vector<uint64_t> img_hashes_in_prefix(const std::vector<int32_t>& toks) const {
        size_t pads = 0; for (int32_t t : toks) pads += (t == 248056);
        std::vector<uint64_t> out; size_t acc = 0;
        for (size_t k = 0; k < pending_img_ntoks.size() && acc + pending_img_ntoks[k] <= pads; ++k) {
            acc += pending_img_ntoks[k]; out.push_back(pending_img_hashes[k]);
        }
        return out;
    }
    int32_t* d_mrope_tab = nullptr;                     // [max_seq][3] (t,h,w) rope positions
    // Build + install interleaved-mRoPE table for this prompt (HF Qwen3-VL get_rope_index), or clear it.
    void setup_mrope(const std::vector<int32_t>& prompt, int max_seq) {
        int32_t* nullp = nullptr;
        if (pending_img_grids.empty()) { cudaMemcpyToSymbol(g_qwen4_mrope_tab, &nullp, sizeof(nullp)); return; }
        std::vector<int32_t> tab((size_t)max_seq * 3);
        int st = 0; size_t gi = 0; size_t i = 0; size_t n = prompt.size();
        while (i < n) {
            if (prompt[i] == 248056 && gi < pending_img_grids.size()) {
                int R = pending_img_grids[gi].first, C = pending_img_grids[gi].second; ++gi;
                for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) {
                    if (i >= n || prompt[i] != 248056) break;
                    tab[i*3+0] = st; tab[i*3+1] = st + r; tab[i*3+2] = st + c; ++i;
                }
                st += std::max(R, C);
            } else {
                tab[i*3+0] = tab[i*3+1] = tab[i*3+2] = st; ++st; ++i;
            }
        }
        for (size_t j = n; j < (size_t)max_seq; ++j) { tab[j*3+0] = tab[j*3+1] = tab[j*3+2] = st; ++st; }
        if (!d_mrope_tab) cudaMalloc(&d_mrope_tab, tab.size() * sizeof(int32_t));
        cudaMemcpy(d_mrope_tab, tab.data(), tab.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpyToSymbol(g_qwen4_mrope_tab, &d_mrope_tab, sizeof(d_mrope_tab));
    }
    LayerPtrs          L[40];
    GrPtrs         final_hc;
    Exl3LinearPtrs lm_head;
    const uint16_t* embd_host   = nullptr;
    const uint16_t* d_embd_mapped = nullptr;

    cudaStream_t    stream = nullptr, stream2 = nullptr, stream_bak = nullptr;
    cudaEvent_t     ev_fork = nullptr, ev_join = nullptr, ev_bak_fork = nullptr, ev_bak_join = nullptr;
    cudaGraph_t     g_prefill = nullptr, g_decode = nullptr;
    cudaGraphExec_t ex_prefill = nullptr, ex_decode = nullptr;

    int32_t* d_pos       = nullptr;
    half*    d_moe_xrot8 = nullptr;
    float*   d_moe_g8    = nullptr;
    float*   d_moe_u8    = nullptr;
    float*   d_moe_y8    = nullptr;
    float*   d_am_val    = nullptr;
    int32_t *d_am_idx    = nullptr, *d_best_id = nullptr;
    float*   d_splitk_buf = nullptr; // [8, 4096] FP32 (128 KB) — zero-memset deterministic split-K!
    float*   h_ple_pinned = nullptr;

    // In-file MTP Block 40 (mtp_blk40) state & weights (fits in VRAM after hc8 + INT4 MTP experts!)
    bool            has_mtp = false;
    const uint16_t* mtp_pre_emb_norm = nullptr;
    const half*     mtp_pre_hid_norm = nullptr;
    Exl3LinearPtrs  mtp_fc_emb, mtp_fc_hid;
    LayerPtrs       mtp_L;
    GrPtrs          mtp_final_hc;
    uint32_t       *d_mtp_i4_q_arena  = nullptr; // 0.375 GiB VRAM for 256x3 INT4 MTP experts!
    half           *d_mtp_i4_sc_arena = nullptr; // 0.006 GiB VRAM for per-tile scales!
    const uint32_t **d_mtp_eg_q4 = nullptr, **d_mtp_eu_q4 = nullptr, **d_mtp_ed_q4 = nullptr;
    const half     **d_mtp_eg_sc = nullptr, **d_mtp_eu_sc = nullptr, **d_mtp_ed_sc = nullptr;
    half           *d_mtp_k = nullptr, *d_mtp_v = nullptr;
    float          *d_mtp_X = nullptr, *d_mtp_e = nullptr, *d_mtp_ep = nullptr;
    half           *d_mtp_xrot4 = nullptr; // [4, 2048]
    int32_t        *d_mtp_pos = nullptr;
    int             mtp_pos   = 0;
    cudaGraph_t     g_mtp_step = nullptr, g_mtp2 = nullptr;
    cudaGraphExec_t ex_mtp_step = nullptr, ex_mtp2 = nullptr;
    cudaGraphExec_t ex_mtp_kv = nullptr, ex_tail = nullptr;
    int* d_tail_rows = nullptr;
    int32_t        *d_draft_ids = nullptr; // [2] (draft1, draft2)
    int32_t        *h_draft_ids_pin = nullptr;

    // M_VER = 3 (1 confirmed + 2 MTP drafts -> verified optimal vs M_VER=4!)
    // M_PRE = 64 (64-token m16n8k16 MMA batched prefill CUDA Graph)
    static constexpr int M_VER = 3;
    static constexpr int M_PRE = kPrefillM;
    cudaGraph_t     g_verify5 = nullptr, g_prefill8 = nullptr, g_prefill32_gpu = nullptr, g_round3 = nullptr, g_rb1 = nullptr, g_rb2 = nullptr;
    cudaGraphExec_t ex_verify5 = nullptr, ex_prefill8 = nullptr, ex_prefill32_gpu = nullptr, ex_round3 = nullptr, ex_rb1 = nullptr, ex_rb2 = nullptr;
    int32_t        *d_pre_toks = nullptr;
    int32_t        *d_mtp_min_pos = nullptr;
    int             mtp_min_pos = 0;

    // Host-RAM Prefix Cache (0 VRAM! Restores GDN + PLE + hot KV ring in ~7 ms between Pi turns!)
    struct PrefixSnapshot {
        std::vector<int32_t> tokens;
        int     pos         = 0;
        int     mtp_pos     = 0;
        int     mtp_min_pos = 0;
        int64_t hist_t2     = 0;
        int64_t hist_t1     = 0;
        std::vector<float> gdn_S;
        std::vector<float> gdn_conv;
        std::vector<float> ple_conv;
        std::vector<float> X;
        std::vector<uint64_t> img_hashes;   // images baked into this prefix (must match to restore)
        bool valid() const { return !tokens.empty() && !gdn_S.empty(); }
    };
    PrefixSnapshot snap_prefill, snap_postgen;
    int            peak_pos_since_reset = 0;
    PleGpuMeta     *d_ple_meta = nullptr;
    int64_t        *d_ple_hist = nullptr; // [2]
    int32_t        *d_round_toks = nullptr; // [3]
    float          *d_top_val_m = nullptr;  // [3, 32]
    int32_t        *d_top_idx_m = nullptr;  // [3, 32]
    int32_t        *h_round_toks_pin = nullptr;
    float          *h_top_val_pin = nullptr;
    int32_t        *h_top_idx_pin = nullptr;
    float          *d_tile_val = nullptr;
    int            *d_tile_id = nullptr, *d_last = nullptr;
    std::vector<float> wide_logits;
    std::vector<int> wide_order;
    std::mt19937    rng{1337};
    float          *d_gdn_S_bak = nullptr, *d_gdn_conv_bak = nullptr, *d_ple_conv_bak = nullptr;
    float          *d_rep_raw_qkv = nullptr, *d_rep_qkv = nullptr;
    float          *d_rep_gl = nullptr, *d_rep_bt = nullptr, *d_ple_nc_m = nullptr;
    uint16_t       *d_emb_m = nullptr;
    float          *d_ple_m = nullptr, *d_X_m = nullptr, *d_Xn_m = nullptr;
    float          *d_gr_t_m = nullptr, *d_post_m = nullptr, *d_h_m = nullptr;
    half           *d_xrot_m = nullptr, *d_xrot_m2 = nullptr;
    float          *d_qkv_m = nullptr, *d_z_m = nullptr, *d_glog_m = nullptr, *d_beta_m = nullptr;
    float          *d_attn_y_m = nullptr, *d_q_qsa_m = nullptr, *d_gate_qsa_m = nullptr;
    float          *d_rtr_m = nullptr, *d_topk_w_m = nullptr, *d_sh_gate_m = nullptr;
    int32_t        *d_topk_ids_m = nullptr;
    half           *d_moe_xrot_m = nullptr;
    float          *d_moe_g_m = nullptr, *d_moe_u_m = nullptr, *d_moe_y_m = nullptr;
    float          *d_splitk_m = nullptr, *d_splitk_m2 = nullptr, *d_logits_m = nullptr, *d_am_val_m = nullptr;
    int32_t        *d_am_idx_m = nullptr, *d_best_ids_m = nullptr;
    int8_t         *d_Xn_q_m = nullptr;
    float          *d_Xn_sc_m = nullptr;
    int32_t        *d_u_eid = nullptr, *d_u_cnt = nullptr, *d_u_flat = nullptr, *d_n_unique = nullptr;
    uint16_t       *h_emb_m_pin = nullptr;
    float          *h_ple_m_pin = nullptr;
    int32_t        *h_best_m_pin = nullptr;

    Exl3LinearPtrs resolve_exl3(const std::string& pfx) {
        Exl3LinearPtrs p;
        const auto* t = base.model.get(pfx + ".trellis");
        p.trellis = static_cast<const uint32_t*>(t->ptr);
        p.suh     = static_cast<const half*>(base.model.get(pfx + ".suh")->ptr);
        p.svh     = static_cast<const half*>(base.model.get(pfx + ".svh")->ptr);
        p.w16     = (int)t->shape[2];
        return p;
    }

    GrPtrs resolve_gr(const std::string& pfx, bool has_inj) {
        GrPtrs g;
        g.hc_norm = static_cast<const half*>(base.model.get(pfx + ".hc_norm.weight")->ptr);
        const auto* td = base.model.get(pfx + ".input_mix_weight_down.weight");
        const auto* tu = base.model.get(pfx + ".input_mix_weight_up.weight");
        const size_t q_bytes = (256ull * 8192ull + 255ull) & ~255ull;
        g.down_q  = static_cast<const int8_t*>(td->ptr);
        g.down_sc = reinterpret_cast<const half*>(static_cast<const uint8_t*>(td->ptr) + q_bytes);
        g.up_q    = static_cast<const int8_t*>(tu->ptr);
        g.up_sc   = reinterpret_cast<const half*>(static_cast<const uint8_t*>(tu->ptr) + q_bytes);
        if (has_inj) g.inject = static_cast<const half*>(base.model.get(pfx + ".block_inject_weight.weight")->ptr);
        return g;
    }

    inline void run_exl3(const Exl3LinearPtrs& p, const float* d_in, float* d_out, int K_dim, int N_dim, int split_k,
                         float* fuse_gr_X = nullptr, const float* fuse_gr_post = nullptr) {
        q4_exl3_rot_in_f16suh_kernel<<<K_dim / 128, 32, 0, stream>>>(d_in, p.suh, base.d_xrot, K_dim);
        int bn = N_dim / 128;
        if (split_k == 1) {
            if      (p.w16 == 48)  exl3_gemv_mma_f16svh_kernel<3, 2, true, false><<<dim3(bn, 1), 256, 0, stream>>>(base.d_xrot, p.trellis, p.svh, d_out, K_dim, N_dim, 1);
            else if (p.w16 == 56)  exl3_gemv_mma_f16svh_kernel<3, 2, true, true ><<<dim3(bn, 1), 256, 0, stream>>>(base.d_xrot, p.trellis, p.svh, d_out, K_dim, N_dim, 1);
            else if (p.w16 == 64)  exl3_gemv_mma_f16svh_kernel<4, 2, true, false><<<dim3(bn, 1), 256, 0, stream>>>(base.d_xrot, p.trellis, p.svh, d_out, K_dim, N_dim, 1);
            else if (p.w16 == 80)  exl3_gemv_mma_f16svh_kernel<5, 2, true, false><<<dim3(bn, 1), 256, 0, stream>>>(base.d_xrot, p.trellis, p.svh, d_out, K_dim, N_dim, 1);
            else if (p.w16 == 96)  exl3_gemv_mma_f16svh_kernel<6, 2, true, false><<<dim3(bn, 1), 256, 0, stream>>>(base.d_xrot, p.trellis, p.svh, d_out, K_dim, N_dim, 1);
            else if (p.w16 == 112) exl3_gemv_mma_f16svh_kernel<7, 2, true, false><<<dim3(bn, 1), 256, 0, stream>>>(base.d_xrot, p.trellis, p.svh, d_out, K_dim, N_dim, 1);
            else if (p.w16 == 128) exl3_gemv_mma_f16svh_kernel<8, 2, true, false><<<dim3(bn, 1), 256, 0, stream>>>(base.d_xrot, p.trellis, p.svh, d_out, K_dim, N_dim, 1);
        } else {
            // ZERO-MEMSET, ZERO-ATOMIC deterministic split-K (+ optional fused gr_apply!)
            if      (p.w16 == 48)  exl3_gemv_mma_f16svh_kernel<3, 2, false, false><<<dim3(bn, split_k), 256, 0, stream>>>(base.d_xrot, p.trellis, nullptr, d_splitk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 56)  exl3_gemv_mma_f16svh_kernel<3, 2, false, true ><<<dim3(bn, split_k), 256, 0, stream>>>(base.d_xrot, p.trellis, nullptr, d_splitk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 64)  exl3_gemv_mma_f16svh_kernel<4, 2, false, false><<<dim3(bn, split_k), 256, 0, stream>>>(base.d_xrot, p.trellis, nullptr, d_splitk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 80)  exl3_gemv_mma_f16svh_kernel<5, 2, false, false><<<dim3(bn, split_k), 256, 0, stream>>>(base.d_xrot, p.trellis, nullptr, d_splitk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 96)  exl3_gemv_mma_f16svh_kernel<6, 2, false, false><<<dim3(bn, split_k), 256, 0, stream>>>(base.d_xrot, p.trellis, nullptr, d_splitk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 112) exl3_gemv_mma_f16svh_kernel<7, 2, false, false><<<dim3(bn, split_k), 256, 0, stream>>>(base.d_xrot, p.trellis, nullptr, d_splitk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 128) exl3_gemv_mma_f16svh_kernel<8, 2, false, false><<<dim3(bn, split_k), 256, 0, stream>>>(base.d_xrot, p.trellis, nullptr, d_splitk_buf, K_dim, N_dim, split_k);
            q4_splitk_reduce_rot_out_f16svh_kernel<<<bn, 32, 0, stream>>>(d_splitk_buf, p.svh, d_out, N_dim, split_k, fuse_gr_X, fuse_gr_post);
        }
    }

    // HYPER-FAST HC8 INT8 GatedResidual (halves bandwidth 680->360 MB/tok + fuses down+inject & up+mix!)
    inline void run_gr(const GrPtrs& g) {
        q4_grouped_rmsnorm_kernel<true, true><<<4, 256, 0, stream>>>(base.d_X, g.hc_norm, base.d_Xn, 4, 2048, 1e-6f);
        q4_hc8_down_silu_kernel<<<g.inject ? 65 : 64, 128, 0, stream>>>(g.down_q, g.down_sc, g.inject, base.d_Xn, base.d_gr_t, base.d_post);
        q4_hc8_up_mix_fused_kernel<<<2048 / 8, 256, 0, stream>>>(g.up_q, g.up_sc, base.d_gr_t, base.d_Xn, base.d_h);
    }

    void record_40_layers(bool include_head) {
        q4_expand_streams_kernel<<<2048 / 256, 256, 0, stream>>>(base.d_emb_bf16, base.d_X);

        for (int i = 0; i < 40; ++i) {
            const auto& ly = L[i];
            if (ly.has_ple) {
                q4_f16_matvec_vec8_kernel<0><<<8192 / 8, 256, 0, stream>>>(ly.ple_key_proj, base.d_ple_emb, base.d_ple_k, 8192, 2048, 1.0f);
                q4_f16_matvec_vec8_kernel<0><<<2048 / 8, 256, 0, stream>>>(ly.ple_val_proj, base.d_ple_emb, base.d_ple_v, 2048, 2048, 1.0f);
                q4_grouped_rmsnorm_kernel<false, true><<<4, 256, 0, stream>>>(base.d_X, ly.ple_norm_q, base.d_ple_qn, 4, 2048, 1e-6f);
                q4_grouped_rmsnorm_kernel<false, true><<<4, 256, 0, stream>>>(base.d_ple_k, ly.ple_norm_k, base.d_ple_kn, 4, 2048, 1e-6f);
                q4_ple_gate_kernel<<<4, 256, 0, stream>>>(base.d_ple_qn, base.d_ple_kn, base.d_ple_v, base.d_ple_gated);
                q4_grouped_rmsnorm_kernel<false, true><<<4, 256, 0, stream>>>(base.d_ple_gated, ly.ple_norm_conv, base.d_ple_nc, 4, 2048, 1e-6f);
                q4_ple_dilated_conv_add_kernel<<<8192 / 256, 256, 0, stream>>>(base.d_X, base.d_ple_gated, base.d_ple_nc, base.d_ple_conv, ly.ple_conv1d);
            }

            run_gr(ly.attn_hc);
            if (!ly.is_qsa) {
                run_exl3(ly.gdn_qkv, base.d_h, base.d_qkv, 2048, 8192, 1);
                run_exl3(ly.gdn_z,   base.d_h, base.d_z,   2048, 4096, 2);
                q4_gdn_ab_gates_fused_kernel<<<32, 128, 0, stream>>>(ly.gdn_a, ly.gdn_b, base.d_h, ly.gdn_A_log, ly.gdn_dt_bias, base.d_glog, base.d_beta);
                q4_gdn_conv1d_silu_kernel<<<8192 / 256, 256, 0, stream>>>(base.d_gdn_conv + (size_t)ly.gdn_i * 8192 * 4, ly.gdn_conv, base.d_qkv);
                qwen4_gdn_step_kernel<1><<<dim3(16, 32), 128, 0, stream>>>(base.d_gdn_S + (size_t)ly.gdn_i * 32 * 128 * 128,
                    base.d_qkv, base.d_qkv + 2048, base.d_qkv + 4096, base.d_glog, base.d_beta, base.d_attn_y, true);
                q4_gdn_gated_rmsnorm_kernel<<<32, 32, 0, stream>>>(base.d_attn_y, base.d_z, ly.gdn_norm, 1e-6f);
                run_exl3(ly.gdn_o, base.d_attn_y, nullptr, 4096, 2048, 4, base.d_X, base.d_post);
            } else {
                run_exl3(ly.qsa_q, base.d_h, base.d_qkv, 2048, 8192, 1);
                q4_pair_rot_in_opt_gate_kernel<<<dim3(2048 / 128, 2), 32, 0, stream>>>(base.d_h, ly.qsa_k.suh, ly.qsa_v.suh, base.d_xrot, base.d_xrot + 2048, 2048);
                if      (ly.qsa_k.w16 == 64)  exl3_pair_splitk_mma_kernel<4, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.qsa_k.trellis, base.d_xrot + 2048, ly.qsa_v.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
                else if (ly.qsa_k.w16 == 80)  exl3_pair_splitk_mma_kernel<5, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.qsa_k.trellis, base.d_xrot + 2048, ly.qsa_v.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
                else if (ly.qsa_k.w16 == 96)  exl3_pair_splitk_mma_kernel<6, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.qsa_k.trellis, base.d_xrot + 2048, ly.qsa_v.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
                else if (ly.qsa_k.w16 == 112) exl3_pair_splitk_mma_kernel<7, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.qsa_k.trellis, base.d_xrot + 2048, ly.qsa_v.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
                else                          exl3_pair_splitk_mma_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.qsa_k.trellis, base.d_xrot + 2048, ly.qsa_v.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
                q4_pair_splitk_reduce_kernel<<<dim3(4, 2), 32, 0, stream>>>(d_splitk_buf, ly.qsa_k.svh, base.d_z, d_splitk_buf + 4096, ly.qsa_v.svh, base.d_z + 512, 512, 8);
                run_exl3(ly.qsa_idx_qk, base.d_h, kv128.d_idx_qk_m, 2048, 640, 8);
                size_t qi = (size_t)ly.qsa_i;
                int max_blks = (kv128.max_seq + kIdxCompRatio - 1) / kIdxCompRatio;
                uint32_t* hkq = kv128.d_hot_kq + qi * kv128.hot_len * 2 * 32;
                half*     hks = kv128.d_hot_ks + qi * kv128.hot_len * 2 * 8;
                uint32_t* hvq = kv128.d_hot_vq + qi * kv128.hot_len * 2 * 32;
                half*     hvs = kv128.d_hot_vs + qi * kv128.hot_len * 2 * 8;
                uint32_t* rkq = kv128.d_ram_kq ? (kv128.d_ram_kq + qi * kv128.max_seq * 2 * 32) : nullptr;
                half*     rks = kv128.d_ram_ks ? (kv128.d_ram_ks + qi * kv128.max_seq * 2 * 8) : nullptr;
                uint32_t* rvq = kv128.d_ram_vq ? (kv128.d_ram_vq + qi * kv128.max_seq * 2 * 32) : nullptr;
                half*     rvs = kv128.d_ram_vs ? (kv128.d_ram_vs + qi * kv128.max_seq * 2 * 8) : nullptr;
                int8_t*   ikq = kv128.d_idx_kq + qi * max_blks * 128;
                half*     iks = kv128.d_idx_ks + qi * max_blks;
                q4_qsa_prep_qkv_q4_m_kernel<1, kHotKvMask><<<dim3(18, 1), 32, 0, stream>>>(
                    base.d_qkv, base.d_z, base.d_z + 512, ly.qsa_q_norm, ly.qsa_k_norm,
                    base.d_q_qsa, base.d_gate_qsa, hkq, hks, hvq, hvs, rkq, rks, rvq, rvs, d_pos, 1e-6f);
                q4_qsa_idx_prep_m_kernel<1><<<dim3(5, 1), 32, 0, stream>>>(
                    kv128.d_idx_qk_m, ly.qsa_idx_qln, ly.qsa_idx_kln, ikq, iks, d_pos, 1e-6f);
                q4_qsa_idx_score_m_kernel<1><<<dim3(70, 1), 256, 0, stream>>>(
                    kv128.d_idx_qk_m, ikq, iks, kv128.d_blk_sc, d_pos, max_blks);
                q4_qsa_idx_select_top_m_kernel<1><<<1, 256, 0, stream>>>(
                    kv128.d_blk_sc, kv128.d_sel_blk, d_pos, max_blks);
                q4_qsa_attn_q4_128k_split_m_kernel<1, 1, kHotKvLen, kHotKvMask><<<dim3(2 * kKvSplits, 1), 256, 0, stream>>>(
                    base.d_q_qsa, hkq, hks, hvq, hvs, rkq, rks, rvq, rvs,
                    kv128.d_sel_blk, kv128.d_part_o, kv128.d_part_ml, d_pos);
                q4_qsa_attn_q8_128k_reduce_m_kernel<1><<<dim3(16, 1), 32, 0, stream>>>(
                    kv128.d_part_o, kv128.d_part_ml, base.d_gate_qsa, nullptr, nullptr, base.d_attn_y);
                run_exl3(ly.qsa_o, base.d_attn_y, nullptr, 4096, 2048, 4, base.d_X, base.d_post);
            }

            run_gr(ly.mlp_hc);
            q4_f16_matvec_vec8_kernel<0><<<256 / 8, 256, 0, stream>>>(ly.mlp_gate, base.d_h, base.d_rtr_logits, 256, 2048, 1.0f);
            qwen4_router_topk_256_8_kernel<<<1, 32, 0, stream>>>(base.d_rtr_logits, base.d_topk_ids, base.d_topk_w);
            if (d_ecnt) q4_expert_count_kernel<<<1, 8, 0, stream>>>(base.d_topk_ids, base.d_topk_w, 1, i, d_ecnt, d_ewsum);

            // Fused 16-slice (8 gate + 8 up) -> 64 blocks saturating 70 SMs in 1 launch!
            q4_moe16_gu_rot_in_kernel<<<dim3(2048 / 128, 16), 32, 0, stream>>>(base.d_h, ly.d_eg_suh, ly.d_eu_suh, base.d_topk_ids, d_moe_xrot8);
            if (ly.exp_w16 == 56) q4_moe16_gu_ptr_mma_kernel<3, true ><<<dim3(512/128, 1, 16), 256, 0, stream>>>(d_moe_xrot8, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, base.d_topk_ids, d_moe_g8, d_moe_u8, ly.d_ek);
            else                  q4_moe16_gu_ptr_mma_kernel<3, false><<<dim3(512/128, 1, 16), 256, 0, stream>>>(d_moe_xrot8, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, base.d_topk_ids, d_moe_g8, d_moe_u8, ly.d_ek);

            // Fused SwiGLU + MoE8 input rotation (saves 40 launches!)
            q4_moe8_swiglu_rot_in_kernel<<<dim3(512 / 128, 8), 32, 0, stream>>>(d_moe_g8, d_moe_u8, ly.d_ed_suh, base.d_topk_ids, d_moe_xrot8);
            if (ly.exp_w16 == 56) q4_moe8_ptr_mma_kernel<3, true ><<<dim3(2048/128, 1, 8), 256, 0, stream>>>(d_moe_xrot8, ly.d_ed_tr, ly.d_ed_svh, base.d_topk_ids, d_moe_y8, 512, 2048, ly.d_ek);
            else                  q4_moe8_ptr_mma_kernel<3, false><<<dim3(2048/128, 1, 8), 256, 0, stream>>>(d_moe_xrot8, ly.d_ed_tr, ly.d_ed_svh, base.d_topk_ids, d_moe_y8, 512, 2048, ly.d_ek);

            // ULTRA-FUSED Shared Expert + MoE8 reduce + gr_apply (13 kernels -> 5 kernels, saves 320 launches!)
            q4_pair_rot_in_opt_gate_kernel<<<dim3(2048 / 128, 3), 32, 0, stream>>>(base.d_h, ly.sh_g.suh, ly.sh_u.suh, base.d_xrot, base.d_xrot + 2048, 2048, ly.sh_gate, base.d_sh_gate);
            if      (ly.sh_g.w16 == 64)  exl3_pair_splitk_mma_kernel<4, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.sh_g.trellis, base.d_xrot + 2048, ly.sh_u.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
            else if (ly.sh_g.w16 == 80)  exl3_pair_splitk_mma_kernel<5, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.sh_g.trellis, base.d_xrot + 2048, ly.sh_u.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
            else if (ly.sh_g.w16 == 96)  exl3_pair_splitk_mma_kernel<6, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.sh_g.trellis, base.d_xrot + 2048, ly.sh_u.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
            else if (ly.sh_g.w16 == 112) exl3_pair_splitk_mma_kernel<7, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.sh_g.trellis, base.d_xrot + 2048, ly.sh_u.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
            else                         exl3_pair_splitk_mma_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.sh_g.trellis, base.d_xrot + 2048, ly.sh_u.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
            q4_sh_reduce_swiglu_rot_in_kernel<<<4, 32, 0, stream>>>(d_splitk_buf, ly.sh_g.svh, d_splitk_buf + 4096, ly.sh_u.svh, ly.sh_d.suh, base.d_xrot, 8);
            if      (ly.sh_d.w16 == 64)  exl3_gemv_mma_f16svh_kernel<4, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(base.d_xrot, ly.sh_d.trellis, nullptr, d_splitk_buf, 512, 2048, 4);
            else if (ly.sh_d.w16 == 80)  exl3_gemv_mma_f16svh_kernel<5, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(base.d_xrot, ly.sh_d.trellis, nullptr, d_splitk_buf, 512, 2048, 4);
            else if (ly.sh_d.w16 == 96)  exl3_gemv_mma_f16svh_kernel<6, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(base.d_xrot, ly.sh_d.trellis, nullptr, d_splitk_buf, 512, 2048, 4);
            else if (ly.sh_d.w16 == 112) exl3_gemv_mma_f16svh_kernel<7, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(base.d_xrot, ly.sh_d.trellis, nullptr, d_splitk_buf, 512, 2048, 4);
            else                         exl3_gemv_mma_f16svh_kernel<8, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(base.d_xrot, ly.sh_d.trellis, nullptr, d_splitk_buf, 512, 2048, 4);
            q4_sh_d_moe_reduce_gr_apply_kernel<<<16, 32, 0, stream>>>(d_splitk_buf, ly.sh_d.svh, base.d_sh_gate, d_moe_y8, base.d_topk_w, base.d_post, base.d_X, 4);
        }

        q4_inc_pos_kernel<<<1, 1, 0, stream>>>(d_pos);

        if (include_head) {
            run_gr(final_hc);
            run_exl3(lm_head, base.d_h, base.d_logits, 2048, 248320, 1);
            q4_argmax_block_kernel<<<256, 256, 0, stream>>>(base.d_logits, d_am_val, d_am_idx, 248320);
            q4_argmax_final_kernel<<<1, 1, 0, stream>>>(d_am_val, d_am_idx, d_best_id, 256);
        }
    }

    void record_mtp_step(bool kv_only = false) {
        // Inputs: d_mtp_X[4, 2048] (previous layer-39 or previous mtp_X), base.d_emb_bf16[2048] (next tok emb)
        // Output: updated d_mtp_X[4, 2048], next draft token in *d_best_id!
        // Parallelize fc_embedding (stream2) & fc_hidden (stream)!
        fork_s2();
        q4_bf16_emb_rmsnorm_kernel<<<1, 256, 0, stream2>>>(base.d_emb_bf16, mtp_pre_emb_norm, d_mtp_e, 1e-6f);
        q4_exl3_rot_in_f16suh_kernel<<<2048 / 128, 32, 0, stream2>>>(d_mtp_e, mtp_fc_emb.suh, d_xrot_m2, 2048);
        exl3_gemv_mma_f16svh_kernel<8, 2, false, false><<<dim3(2048 / 128, 4), 256, 0, stream2>>>(d_xrot_m2, mtp_fc_emb.trellis, nullptr, d_splitk_m2, 2048, 2048, 4);
        q4_splitk_reduce_rot_out_f16svh_kernel<<<2048 / 128, 32, 0, stream2>>>(d_splitk_m2, mtp_fc_emb.svh, d_mtp_ep, 2048, 4);

        q4_grouped_rmsnorm_kernel<true, true><<<4, 256, 0, stream>>>(d_mtp_X, mtp_pre_hid_norm, base.d_Xn, 4, 2048, 1e-6f);
        q4_exl3_rot_in_m_f16suh_kernel<<<dim3(2048 / 128, 4), 32, 0, stream>>>(base.d_Xn, mtp_fc_hid.suh, d_mtp_xrot4, 2048);
        exl3_gemv_mma_m_f16svh_kernel<8, 2, true, 4, false><<<dim3(2048 / 128, 1), 256, 0, stream>>>(
            d_mtp_xrot4, mtp_fc_hid.trellis, mtp_fc_hid.svh, d_mtp_X, 2048, 2048, 1);
        join_s2();
        q4_add_bcast4_kernel<<<2048 / 256, 256, 0, stream>>>(d_mtp_X, d_mtp_ep);

        // MTP Layer 0: QSA (qsa_q || qsa_k+v) + 256-expert INT4 MoE || 8bpw Shared Expert
        const auto& ly = mtp_L;
        q4_grouped_rmsnorm_kernel<true, true><<<4, 256, 0, stream>>>(d_mtp_X, ly.attn_hc.hc_norm, base.d_Xn, 4, 2048, 1e-6f);
        q4_hc8_down_silu_kernel<<<65, 128, 0, stream>>>(ly.attn_hc.down_q, ly.attn_hc.down_sc, ly.attn_hc.inject, base.d_Xn, base.d_gr_t, base.d_post);
        q4_hc8_up_mix_fused_kernel<<<2048 / 8, 256, 0, stream>>>(ly.attn_hc.up_q, ly.attn_hc.up_sc, base.d_gr_t, base.d_Xn, base.d_h);

        fork_s2();
        if (!kv_only) run_exl3(ly.qsa_q, base.d_h, base.d_qkv, 2048, 8192, 1);
        q4_pair_rot_in_opt_gate_kernel<<<dim3(2048 / 128, 2), 32, 0, stream2>>>(base.d_h, ly.qsa_k.suh, ly.qsa_v.suh, d_xrot_m2, d_xrot_m2 + 2048, 2048);
        exl3_pair_splitk_mma_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 4096, 2048, 512, 8);
        q4_pair_splitk_reduce_kernel<<<dim3(4, 2), 32, 0, stream2>>>(d_splitk_m2, ly.qsa_k.svh, base.d_z, d_splitk_m2 + 4096, ly.qsa_v.svh, base.d_z + 512, 512, 8);
        join_s2();
        q4_qsa_prep_qkv_q4_m_kernel<1, kMtpKvMask><<<dim3(18, 1), 32, 0, stream>>>(
            kv_only ? nullptr : base.d_qkv, base.d_z, base.d_z + 512, ly.qsa_q_norm, ly.qsa_k_norm,
            base.d_q_qsa, base.d_gate_qsa,
            kv128.d_mtp_kq, kv128.d_mtp_ks, kv128.d_mtp_vq, kv128.d_mtp_vs,
            nullptr, nullptr, nullptr, nullptr, d_mtp_pos, 1e-6f);
        if (kv_only) {
            q4_inc_pos_kernel<<<1, 1, 0, stream>>>(d_mtp_pos);
            return;
        }
        q4_qsa_attn_q4_128k_split_m_kernel<1, 1, kMtpKvLen, kMtpKvMask><<<dim3(2 * kKvSplits, 1), 256, 0, stream>>>(
            base.d_q_qsa,
            kv128.d_mtp_kq, kv128.d_mtp_ks, kv128.d_mtp_vq, kv128.d_mtp_vs,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            kv128.d_part_o, kv128.d_part_ml, d_mtp_pos, d_mtp_min_pos);
        q4_qsa_attn_q8_128k_reduce_m_kernel<1><<<dim3(16, 1), 32, 0, stream>>>(
            kv128.d_part_o, kv128.d_part_ml, base.d_gate_qsa, nullptr, nullptr, base.d_attn_y);
        run_exl3(ly.qsa_o, base.d_attn_y, nullptr, 4096, 2048, 4, d_mtp_X, base.d_post);

        q4_grouped_rmsnorm_kernel<true, true><<<4, 256, 0, stream>>>(d_mtp_X, ly.mlp_hc.hc_norm, base.d_Xn, 4, 2048, 1e-6f);
        q4_hc8_down_silu_kernel<<<65, 128, 0, stream>>>(ly.mlp_hc.down_q, ly.mlp_hc.down_sc, ly.mlp_hc.inject, base.d_Xn, base.d_gr_t, base.d_post);
        q4_hc8_up_mix_fused_kernel<<<2048 / 8, 256, 0, stream>>>(ly.mlp_hc.up_q, ly.mlp_hc.up_sc, base.d_gr_t, base.d_Xn, base.d_h);

        fork_s2();
        q4_f16_matvec_vec8_kernel<0><<<256 / 8, 256, 0, stream>>>(ly.mlp_gate, base.d_h, base.d_rtr_logits, 256, 2048, 1.0f);
        qwen4_router_topk_256_8_kernel<<<1, 32, 0, stream>>>(base.d_rtr_logits, base.d_topk_ids, base.d_topk_w);

        q4_moe16_gu_rot_in_kernel<<<dim3(2048 / 128, 16), 32, 0, stream>>>(base.d_h, ly.d_eg_suh, ly.d_eu_suh, base.d_topk_ids, d_moe_xrot8);
        q4_moe16_gu_ptr_mma_i4_kernel<<<dim3(512 / 128, 1, 16), 256, 0, stream>>>(d_moe_xrot8, d_mtp_eg_q4, d_mtp_eg_sc, ly.d_eg_svh, d_mtp_eu_q4, d_mtp_eu_sc, ly.d_eu_svh, base.d_topk_ids, d_moe_g8, d_moe_u8);
        q4_moe8_swiglu_rot_in_kernel<<<dim3(512 / 128, 8), 32, 0, stream>>>(d_moe_g8, d_moe_u8, ly.d_ed_suh, base.d_topk_ids, d_moe_xrot8);
        q4_moe8_ptr_mma_i4_kernel<<<dim3(2048 / 128, 1, 8), 256, 0, stream>>>(d_moe_xrot8, d_mtp_ed_q4, d_mtp_ed_sc, ly.d_ed_svh, base.d_topk_ids, d_moe_y8, 512, 2048);

        q4_pair_rot_in_opt_gate_kernel<<<dim3(2048 / 128, 3), 32, 0, stream2>>>(base.d_h, ly.sh_g.suh, ly.sh_u.suh, base.d_xrot, base.d_xrot + 2048, 2048, ly.sh_gate, base.d_sh_gate);
        exl3_pair_splitk_mma_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(base.d_xrot, ly.sh_g.trellis, base.d_xrot + 2048, ly.sh_u.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
        q4_sh_reduce_swiglu_rot_in_kernel<<<4, 32, 0, stream2>>>(d_splitk_buf, ly.sh_g.svh, d_splitk_buf + 4096, ly.sh_u.svh, ly.sh_d.suh, base.d_xrot, 8);
        exl3_gemv_mma_f16svh_kernel<8, 2, false, false><<<dim3(16, 4), 256, 0, stream2>>>(base.d_xrot, ly.sh_d.trellis, nullptr, d_splitk_buf, 512, 2048, 4);
        join_s2();
        q4_sh_d_moe_reduce_gr_apply_kernel<<<16, 32, 0, stream>>>(d_splitk_buf, ly.sh_d.svh, base.d_sh_gate, d_moe_y8, base.d_topk_w, base.d_post, d_mtp_X, 4);

        q4_inc_pos_kernel<<<1, 1, 0, stream>>>(d_mtp_pos);

        // MTP final HC mixer + 131K draft-vocab LM head (0.36ms vs 0.68ms; target verify still checks all 248,320!)
        q4_grouped_rmsnorm_kernel<true, true><<<4, 256, 0, stream>>>(d_mtp_X, mtp_final_hc.hc_norm, base.d_Xn, 4, 2048, 1e-6f);
        q4_hc8_down_silu_kernel<<<64, 128, 0, stream>>>(mtp_final_hc.down_q, mtp_final_hc.down_sc, nullptr, base.d_Xn, base.d_gr_t, nullptr);
        q4_hc8_up_mix_fused_kernel<<<2048 / 8, 256, 0, stream>>>(mtp_final_hc.up_q, mtp_final_hc.up_sc, base.d_gr_t, base.d_Xn, base.d_h);
        constexpr int kMtpDraftVocab = 65536; // 512 blocks of 128 -> covers ASCII/code/English, ~0.17ms!
        q4_exl3_rot_in_f16suh_kernel<<<2048 / 128, 32, 0, stream>>>(base.d_h, lm_head.suh, base.d_xrot, 2048);
        if      (lm_head.w16 == 64)  exl3_gemv_mma_f16svh_kernel<4, 2, true, false><<<dim3(kMtpDraftVocab / 128, 1), 256, 0, stream>>>(base.d_h ? base.d_xrot : base.d_xrot, lm_head.trellis, lm_head.svh, base.d_logits, 2048, 248320, 1);
        else if (lm_head.w16 == 80)  exl3_gemv_mma_f16svh_kernel<5, 2, true, false><<<dim3(kMtpDraftVocab / 128, 1), 256, 0, stream>>>(base.d_xrot, lm_head.trellis, lm_head.svh, base.d_logits, 2048, 248320, 1);
        else if (lm_head.w16 == 96)  exl3_gemv_mma_f16svh_kernel<6, 2, true, false><<<dim3(kMtpDraftVocab / 128, 1), 256, 0, stream>>>(base.d_xrot, lm_head.trellis, lm_head.svh, base.d_logits, 2048, 248320, 1);
        else if (lm_head.w16 == 112) exl3_gemv_mma_f16svh_kernel<7, 2, true, false><<<dim3(kMtpDraftVocab / 128, 1), 256, 0, stream>>>(base.d_xrot, lm_head.trellis, lm_head.svh, base.d_logits, 2048, 248320, 1);
        else                         exl3_gemv_mma_f16svh_kernel<8, 2, true, false><<<dim3(kMtpDraftVocab / 128, 1), 256, 0, stream>>>(base.d_xrot, lm_head.trellis, lm_head.svh, base.d_logits, 2048, 248320, 1);
        q4_argmax_block_kernel<<<256, 256, 0, stream>>>(base.d_logits, d_am_val, d_am_idx, kMtpDraftVocab);
        q4_argmax_final_kernel<<<1, 1, 0, stream>>>(d_am_val, d_am_idx, d_best_id, 256);
    }

    inline void fork_s2() {
        cudaEventRecord(ev_fork, stream);
        cudaStreamWaitEvent(stream2, ev_fork, 0);
    }
    inline void join_s2() {
        cudaEventRecord(ev_join, stream2);
        cudaStreamWaitEvent(stream, ev_join, 0);
    }

    template <int M>
    inline void run_exl3_m(const Exl3LinearPtrs& p, const float* d_in_m, float* d_out_m, int K_dim, int N_dim, int split_k,
                           float* fuse_X_m = nullptr, const float* fuse_post_m = nullptr,
                           cudaStream_t st = nullptr, half* xrot_buf = nullptr, float* sk_buf = nullptr, bool prerotated = false) {
        if (!st)       st = stream;
        if (!xrot_buf) xrot_buf = d_xrot_m;
        if (!sk_buf)   sk_buf   = d_splitk_m;
        if (!prerotated) {
            q4_exl3_rot_in_m_f16suh_kernel<<<dim3(K_dim / 128, M), 32, 0, st>>>(d_in_m, p.suh, xrot_buf, K_dim);
        }
        int bn = N_dim / 128;
        if (split_k == 1) {
            if      (p.w16 == 48)  exl3_gemv_mma_m_f16svh_kernel<3, 2, true, M, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1);
            else if (p.w16 == 56)  exl3_gemv_mma_m_f16svh_kernel<3, 2, true, M, true ><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1);
            else if (p.w16 == 64)  exl3_gemv_mma_m_f16svh_kernel<4, 2, true, M, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1);
            else if (p.w16 == 80)  exl3_gemv_mma_m_f16svh_kernel<5, 2, true, M, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1);
            else if (p.w16 == 96)  exl3_gemv_mma_m_f16svh_kernel<6, 2, true, M, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1);
            else if (p.w16 == 112) exl3_gemv_mma_m_f16svh_kernel<7, 2, true, M, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1);
            else if (p.w16 == 128) exl3_gemv_mma_m_f16svh_kernel<8, 2, true, M, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1);
        } else {
            if      (p.w16 == 48)  exl3_gemv_mma_m_f16svh_kernel<3, 2, false, M, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 56)  exl3_gemv_mma_m_f16svh_kernel<3, 2, false, M, true ><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 64)  exl3_gemv_mma_m_f16svh_kernel<4, 2, false, M, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 80)  exl3_gemv_mma_m_f16svh_kernel<5, 2, false, M, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 96)  exl3_gemv_mma_m_f16svh_kernel<6, 2, false, M, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 112) exl3_gemv_mma_m_f16svh_kernel<7, 2, false, M, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 128) exl3_gemv_mma_m_f16svh_kernel<8, 2, false, M, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            q4_splitk_reduce_rot_out_m_f16svh_kernel<M><<<dim3(bn, M), 32, 0, st>>>(sk_buf, p.svh, d_out_m, N_dim, split_k, fuse_X_m, fuse_post_m);
        }
    }

    template <int M>
    inline void run_gr_m(const GrPtrs& g) {
        q4_grouped_rmsnorm_i8_m_kernel<M><<<dim3(4, M), 256, 0, stream>>>(d_X_m, g.hc_norm, d_Xn_m, d_Xn_q_m, d_Xn_sc_m, 1e-6f);
        q4_hc8_down_silu_dp4a_m_kernel<M><<<g.inject ? 260 : 256, 128, 0, stream>>>(g.down_q, g.down_sc, g.inject, d_Xn_m, d_Xn_q_m, d_Xn_sc_m, d_gr_t_m, d_post_m);
        q4_hc8_up_mix_dp4a_m_kernel<M><<<2048 / 8, 256, 0, stream>>>(g.up_q, g.up_sc, d_gr_t_m, d_Xn_m, d_h_m);
    }

    template <int M>
    void record_40_layers_m(bool include_head = true, bool save_rollback = true, bool bak_already_started = false) {
        if (save_rollback && !bak_already_started) {
            // Snapshot GDN + PLE recurrent states INSIDE the graph (0 host API overhead!)
            cudaMemcpyAsync(d_gdn_S_bak,    base.d_gdn_S,    (size_t)30 * 32 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(d_gdn_conv_bak, base.d_gdn_conv, (size_t)30 * 8192 * 4 * 4,       cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(d_ple_conv_bak, base.d_ple_conv, (size_t)8192 * 10 * 4,           cudaMemcpyDeviceToDevice, stream);
        }

        q4_expand_streams_m_kernel<M><<<dim3(2048 / 256, M), 256, 0, stream>>>(d_emb_m, d_X_m);

        for (int i = 0; i < 40; ++i) {
            const auto& ly = L[i];
            if (i == 0 && bak_already_started) {
                // Join async GDN+PLE backup right before Layer 0 GDN modifies state!
                cudaEventRecord(ev_bak_join, stream_bak);
                cudaStreamWaitEvent(stream, ev_bak_join, 0);
            }
            if (ly.has_ple) {
                // Batched M-token Layer-1 PLE (1x weight load instead of Mx serial loads!)
                q4_f16_matvec_m_vec8_kernel<M, 0><<<8192 / 8, 256, 0, stream>>>(ly.ple_key_proj, d_ple_m, d_qkv_m, 8192, 2048, 1.0f);
                q4_f16_matvec_m_vec8_kernel<M, 0><<<2048 / 8, 256, 0, stream>>>(ly.ple_val_proj, d_ple_m, d_h_m,   2048, 2048, 1.0f);
                q4_grouped_rmsnorm_m_kernel<false, true, M><<<dim3(4, M), 256, 0, stream>>>(d_X_m,   ly.ple_norm_q, d_Xn_m,  1e-6f);
                q4_grouped_rmsnorm_m_kernel<false, true, M><<<dim3(4, M), 256, 0, stream>>>(d_qkv_m, ly.ple_norm_k, d_qkv_m, 1e-6f);
                q4_ple_gate_m_kernel<M><<<dim3(4, M), 256, 0, stream>>>(d_Xn_m, d_qkv_m, d_h_m, d_Xn_m);
                q4_grouped_rmsnorm_m_kernel<false, true, M><<<dim3(4, M), 256, 0, stream>>>(d_Xn_m,  ly.ple_norm_conv, d_ple_nc_m, 1e-6f);
                q4_ple_dilated_conv_add_m_kernel<M><<<8192 / 256, 256, 0, stream>>>(d_X_m, d_Xn_m, d_ple_nc_m, base.d_ple_conv, ly.ple_conv1d);
            }

            run_gr_m<M>(ly.attn_hc);
            if (!ly.is_qsa) {
                // PARALLEL FORK + HIGH-OCCUPANCY SPLIT-K (256 blocks = 3.66 blocks/SM matching lm_head's 727 GB/s!)
                fork_s2();
                run_exl3_m<M>(ly.gdn_qkv, d_h_m, d_qkv_m, 2048, 8192, 4);
                q4_gdn_conv1d_silu_m_kernel<M><<<8192 / 256, 256, 0, stream>>>(
                    base.d_gdn_conv + (size_t)ly.gdn_i * 8192 * 4, ly.gdn_conv, d_qkv_m,
                    save_rollback ? (d_rep_raw_qkv + (size_t)ly.gdn_i * M * 8192) : nullptr,
                    save_rollback ? (d_rep_qkv + (size_t)ly.gdn_i * M * 8192) : nullptr);

                run_exl3_m<M>(ly.gdn_z, d_h_m, d_z_m, 2048, 4096, 8, nullptr, nullptr, stream2, d_xrot_m2, d_splitk_m2);
                q4_gdn_ab_gates_fused_m_kernel<M><<<dim3(32, M), 128, 0, stream2>>>(
                    ly.gdn_a, ly.gdn_b, d_h_m, ly.gdn_A_log, ly.gdn_dt_bias, d_glog_m, d_beta_m,
                    save_rollback ? (d_rep_gl + (size_t)ly.gdn_i * M * 32) : nullptr,
                    save_rollback ? (d_rep_bt + (size_t)ly.gdn_i * M * 32) : nullptr);
                join_s2();

                q4_gdn_step_m_strided_kernel<M><<<dim3(16, 32), 128, 0, stream>>>(
                    base.d_gdn_S + (size_t)ly.gdn_i * 32 * 128 * 128, d_qkv_m, d_glog_m, d_beta_m, d_attn_y_m);
                q4_gdn_gated_rmsnorm_rot_in_m_kernel<M><<<dim3(32, M), 32, 0, stream>>>(
                    d_attn_y_m, d_z_m, ly.gdn_norm, ly.gdn_o.suh, d_xrot_m, 1e-6f);
                run_exl3_m<M>(ly.gdn_o, nullptr, nullptr, 4096, 2048, 16, d_X_m, d_post_m, stream, d_xrot_m, d_splitk_m, true);
            } else {
                size_t qi = (size_t)ly.qsa_i;
                int max_blks = (kv128.max_seq + kIdxCompRatio - 1) / kIdxCompRatio;
                uint32_t* hkq = kv128.d_hot_kq + qi * kv128.hot_len * 2 * 32;
                half*     hks = kv128.d_hot_ks + qi * kv128.hot_len * 2 * 8;
                uint32_t* hvq = kv128.d_hot_vq + qi * kv128.hot_len * 2 * 32;
                half*     hvs = kv128.d_hot_vs + qi * kv128.hot_len * 2 * 8;
                uint32_t* rkq = kv128.d_ram_kq ? (kv128.d_ram_kq + qi * kv128.max_seq * 2 * 32) : nullptr;
                half*     rks = kv128.d_ram_ks ? (kv128.d_ram_ks + qi * kv128.max_seq * 2 * 8) : nullptr;
                uint32_t* rvq = kv128.d_ram_vq ? (kv128.d_ram_vq + qi * kv128.max_seq * 2 * 32) : nullptr;
                half*     rvs = kv128.d_ram_vs ? (kv128.d_ram_vs + qi * kv128.max_seq * 2 * 8) : nullptr;
                int8_t*   ikq = kv128.d_idx_kq + qi * max_blks * 128;
                half*     iks = kv128.d_idx_ks + qi * max_blks;

                fork_s2();
                run_exl3_m<M>(ly.qsa_q, d_h_m, d_qkv_m, 2048, 8192, 4);

                q4_pair_rot_in_m_opt_gate_kernel<M><<<dim3(2048 / 128, 2 * M), 32, 0, stream2>>>(
                    d_h_m, ly.qsa_k.suh, ly.qsa_v.suh, d_xrot_m2, d_xrot_m2 + (size_t)M * 2048, 2048);
                if      (ly.qsa_k.w16 == 64)  exl3_pair_splitk_mma_m_kernel<4, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
                else if (ly.qsa_k.w16 == 80)  exl3_pair_splitk_mma_m_kernel<5, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
                else if (ly.qsa_k.w16 == 96)  exl3_pair_splitk_mma_m_kernel<6, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
                else if (ly.qsa_k.w16 == 112) exl3_pair_splitk_mma_m_kernel<7, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
                else                          exl3_pair_splitk_mma_m_kernel<8, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
                q4_pair_splitk_reduce_m_kernel<M><<<dim3(4, 2 * M), 32, 0, stream2>>>(d_splitk_m2, ly.qsa_k.svh, d_z_m, d_splitk_m2 + 16 * M * 512, ly.qsa_v.svh, d_z_m + M * 512, 512, 16);
                run_exl3_m<M>(ly.qsa_idx_qk, d_h_m, kv128.d_idx_qk_m, 2048, 640, 16, nullptr, nullptr, stream2, d_xrot_m2, d_splitk_m2);
                q4_qsa_idx_prep_m_kernel<M><<<dim3(5, M), 32, 0, stream2>>>(
                    kv128.d_idx_qk_m, ly.qsa_idx_qln, ly.qsa_idx_kln, ikq, iks, d_pos, 1e-6f);
                q4_qsa_idx_score_m_kernel<M><<<dim3(70, M), 256, 0, stream2>>>(
                    kv128.d_idx_qk_m, ikq, iks, kv128.d_blk_sc, d_pos, max_blks);
                q4_qsa_idx_select_top_m_kernel<M><<<M, 256, 0, stream2>>>(
                    kv128.d_blk_sc, kv128.d_sel_blk, d_pos, max_blks);
                join_s2();

                q4_qsa_prep_qkv_q4_m_kernel<M, kHotKvMask><<<dim3(18, M), 32, 0, stream>>>(
                    d_qkv_m, d_z_m, d_z_m + M * 512, ly.qsa_q_norm, ly.qsa_k_norm,
                    d_q_qsa_m, d_gate_qsa_m, hkq, hks, hvq, hvs, rkq, rks, rvq, rvs, d_pos, 1e-6f);
                constexpr int M_BLK = 1; // Independent causal routing for every verification row.
                constexpr int N_MGRP = M / M_BLK;
                q4_qsa_attn_q4_128k_split_m_kernel<M, M_BLK, kHotKvLen, kHotKvMask><<<dim3(2 * kKvSplits, N_MGRP), 256, 0, stream>>>(
                    d_q_qsa_m, hkq, hks, hvq, hvs, rkq, rks, rvq, rvs,
                    kv128.d_sel_blk, kv128.d_part_o, kv128.d_part_ml, d_pos);
                q4_qsa_attn_q8_128k_reduce_m_kernel<M><<<dim3(16, M), 32, 0, stream>>>(
                    kv128.d_part_o, kv128.d_part_ml, d_gate_qsa_m, ly.qsa_o.suh, d_xrot_m, nullptr);
                run_exl3_m<M>(ly.qsa_o, nullptr, nullptr, 4096, 2048, 16, d_X_m, d_post_m, stream, d_xrot_m, d_splitk_m, true);
            }

            run_gr_m<M>(ly.mlp_hc);

            // PARALLEL FORK: stream runs Routed MoE; stream2 runs Shared Expert IN PARALLEL!
            fork_s2();
            q4_f16_matvec_m_vec8_kernel<M, 0><<<256 / 8, 256, 0, stream>>>(ly.mlp_gate, d_h_m, d_rtr_m, 256, 2048, 1.0f);
            q4_router_topk_dedup_m_kernel<M><<<1, M * 32, 0, stream>>>(d_rtr_m, d_topk_ids_m, d_topk_w_m, d_u_eid, d_u_cnt, d_u_flat, d_n_unique);
            if (d_ecnt) q4_expert_count_kernel<<<1, M * 8, 0, stream>>>(d_topk_ids_m, d_topk_w_m, M, i, d_ecnt, d_ewsum);
            q4_moe16_gu_rot_in_m_kernel<M><<<dim3(2048 / 128, 16 * M), 32, 0, stream>>>(d_h_m, ly.d_eg_suh, ly.d_eu_suh, d_topk_ids_m, d_moe_xrot_m);
            if (ly.exp_w16 == 56) q4_moe16_gu_dedup_mma_m_kernel<3, true,  M><<<dim3(512/128, 1, 16*M), 256, 0, stream>>>(d_moe_xrot_m, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_g_m, d_moe_u_m, ly.d_ek);
            else                  q4_moe16_gu_dedup_mma_m_kernel<3, false, M><<<dim3(512/128, 1, 16*M), 256, 0, stream>>>(d_moe_xrot_m, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_g_m, d_moe_u_m, ly.d_ek);
            q4_moe8_swiglu_rot_in_m_kernel<M><<<dim3(512 / 128, 8 * M), 32, 0, stream>>>(d_moe_g_m, d_moe_u_m, ly.d_ed_suh, d_topk_ids_m, d_moe_xrot_m);
            if (ly.exp_w16 == 56) q4_moe8_down_dedup_mma_m_kernel<3, true,  M><<<dim3(2048/128, 1, 8*M), 256, 0, stream>>>(d_moe_xrot_m, ly.d_ed_tr, ly.d_ed_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_y_m, ly.d_ek);
            else                  q4_moe8_down_dedup_mma_m_kernel<3, false, M><<<dim3(2048/128, 1, 8*M), 256, 0, stream>>>(d_moe_xrot_m, ly.d_ed_tr, ly.d_ed_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_y_m, ly.d_ek);

            // High-occupancy Shared Expert on stream2 (128 blocks!)
            q4_pair_rot_in_m_opt_gate_kernel<M><<<dim3(2048 / 128, 2 * M + 1), 32, 0, stream2>>>(
                d_h_m, ly.sh_g.suh, ly.sh_u.suh, d_xrot_m2, d_xrot_m2 + (size_t)M * 2048, 2048, ly.sh_gate, d_sh_gate_m);
            if      (ly.sh_g.w16 == 64)  exl3_pair_splitk_mma_m_kernel<4, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
            else if (ly.sh_g.w16 == 80)  exl3_pair_splitk_mma_m_kernel<5, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
            else if (ly.sh_g.w16 == 96)  exl3_pair_splitk_mma_m_kernel<6, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
            else if (ly.sh_g.w16 == 112) exl3_pair_splitk_mma_m_kernel<7, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
            else                         exl3_pair_splitk_mma_m_kernel<8, 2, M><<<dim3(4, 16, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 16 * M * 512, 2048, 512, 16);
            q4_sh_reduce_swiglu_rot_in_m_kernel<M><<<dim3(4, M), 32, 0, stream2>>>(d_splitk_m2, ly.sh_g.svh, d_splitk_m2 + 16 * M * 512, ly.sh_u.svh, ly.sh_d.suh, d_xrot_m2, 16);
            if      (ly.sh_d.w16 == 64)  exl3_gemv_mma_m_f16svh_kernel<4, 2, false, M, false><<<dim3(16, 8), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 8);
            else if (ly.sh_d.w16 == 80)  exl3_gemv_mma_m_f16svh_kernel<5, 2, false, M, false><<<dim3(16, 8), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 8);
            else if (ly.sh_d.w16 == 96)  exl3_gemv_mma_m_f16svh_kernel<6, 2, false, M, false><<<dim3(16, 8), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 8);
            else if (ly.sh_d.w16 == 112) exl3_gemv_mma_m_f16svh_kernel<7, 2, false, M, false><<<dim3(16, 8), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 8);
            else                         exl3_gemv_mma_m_f16svh_kernel<8, 2, false, M, false><<<dim3(16, 8), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 8);
            join_s2();

            q4_sh_d_moe_reduce_gr_apply_m_kernel<M><<<dim3(16, M), 32, 0, stream>>>(d_splitk_m2, ly.sh_d.svh, d_sh_gate_m, d_moe_y_m, d_topk_w_m, d_post_m, d_X_m, 8);
        }

        if (include_head) {
            run_gr_m<M>(final_hc);
            run_exl3_m<M>(lm_head, d_h_m, d_logits_m, 2048, 248320, 1);
            q4_argmax_m_block_kernel<<<dim3(256, M), 256, 0, stream>>>(d_logits_m, d_am_val_m, d_am_idx_m, 248320);
            q4_argmax_m_final_kernel<<<M, 1, 0, stream>>>(d_am_val_m, d_am_idx_m, d_best_ids_m, 256);
        }
    }

    inline void run_exl3_m64(const Exl3LinearPtrs& p, const float* d_in_m, float* d_out_m,
                             int K_dim, int N_dim, int split_k = 1,
                             float* fuse_X = nullptr, const float* fuse_post = nullptr,
                             cudaStream_t st = nullptr, half* xrot_buf = nullptr, float* sk_buf = nullptr, bool skip_rot_in = false) {
        if (!st) st = stream;
        if (!xrot_buf) xrot_buf = d_xrot_m;
        if (!sk_buf)   sk_buf   = d_splitk_m;
        if (!skip_rot_in) {
            q4_exl3_rot_in_m_f16suh_kernel<<<dim3(K_dim / 128, M_PRE), 32, 0, st>>>(d_in_m, p.suh, xrot_buf, K_dim);
        }
        int bn = N_dim / 128;
        if (split_k == 1) {
            if      (p.w16 == 48)  exl3_gemm_mma_m64_f16svh_kernel<3, 2, true, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1, fuse_X, fuse_post);
            else if (p.w16 == 56)  exl3_gemm_mma_m64_f16svh_kernel<3, 2, true, true ><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1, fuse_X, fuse_post);
            else if (p.w16 == 64)  exl3_gemm_mma_m64_f16svh_kernel<4, 2, true, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1, fuse_X, fuse_post);
            else if (p.w16 == 80)  exl3_gemm_mma_m64_f16svh_kernel<5, 2, true, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1, fuse_X, fuse_post);
            else if (p.w16 == 96)  exl3_gemm_mma_m64_f16svh_kernel<6, 2, true, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1, fuse_X, fuse_post);
            else if (p.w16 == 112) exl3_gemm_mma_m64_f16svh_kernel<7, 2, true, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1, fuse_X, fuse_post);
            else if (p.w16 == 128) exl3_gemm_mma_m64_f16svh_kernel<8, 2, true, false><<<dim3(bn, 1), 256, 0, st>>>(xrot_buf, p.trellis, p.svh, d_out_m, K_dim, N_dim, 1, fuse_X, fuse_post);
        } else {
            if      (p.w16 == 48)  exl3_gemm_mma_m64_f16svh_kernel<3, 2, false, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 56)  exl3_gemm_mma_m64_f16svh_kernel<3, 2, false, true ><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 64)  exl3_gemm_mma_m64_f16svh_kernel<4, 2, false, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 80)  exl3_gemm_mma_m64_f16svh_kernel<5, 2, false, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 96)  exl3_gemm_mma_m64_f16svh_kernel<6, 2, false, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 112) exl3_gemm_mma_m64_f16svh_kernel<7, 2, false, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            else if (p.w16 == 128) exl3_gemm_mma_m64_f16svh_kernel<8, 2, false, false><<<dim3(bn, split_k), 256, 0, st>>>(xrot_buf, p.trellis, nullptr, sk_buf, K_dim, N_dim, split_k);
            q4_splitk_reduce_rot_out_m_f16svh_kernel<M_PRE><<<dim3(bn, M_PRE), 32, 0, st>>>(sk_buf, p.svh, d_out_m, N_dim, split_k, fuse_X, fuse_post);
        }
    }

    inline void run_gr_m64(const GrPtrs& g) {
        q4_grouped_rmsnorm_i8_m_kernel<M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_X_m, g.hc_norm, d_Xn_m, d_Xn_q_m, d_Xn_sc_m, 1e-6f);
        q4_hc8_down_silu_tc_m64_kernel<<<dim3(g.inject ? 17 : 16, 4), 128, 0, stream>>>(g.down_q, g.down_sc, g.inject, d_Xn_m, d_Xn_q_m, d_Xn_sc_m, d_gr_t_m, d_post_m);
        q4_hc8_up_mix_tc_m64_kernel<<<128, 128, 0, stream>>>(g.up_q, g.up_sc, d_gr_t_m, d_Xn_m, d_h_m);
    }

    // Dedicated M = 64 Ultra-Fast Tensor-Core Batched Prefill (Target: 2,000+ tok/s!)
    void record_40_layers_prefill64(const int* valid_rows = nullptr) {
        q4_expand_streams_m_kernel<M_PRE><<<dim3(2048 / 256, M_PRE), 256, 0, stream>>>(d_emb_m, d_X_m);

        for (int i = 0; i < 40; ++i) {
            const auto& ly = L[i];
            if (ly.has_ple) {
                q4_f16_gemm_mma_m64_kernel<4, 8><<<dim3(8192 / 64, 1), 128, 0, stream>>>(ly.ple_key_proj, d_ple_m, d_qkv_m, 8192, 2048);
                q4_f16_gemm_mma_m64_kernel<2, 8><<<dim3(2048 / 32, 1), 64,  0, stream>>>(ly.ple_val_proj, d_ple_m, d_h_m,   2048, 2048);
                q4_grouped_rmsnorm_m_kernel<false, true, M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_X_m,   ly.ple_norm_q, d_Xn_m,  1e-6f);
                q4_grouped_rmsnorm_m_kernel<false, true, M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_qkv_m, ly.ple_norm_k, d_qkv_m, 1e-6f);
                q4_ple_gate_m_kernel<M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_Xn_m, d_qkv_m, d_h_m, d_Xn_m);
                q4_grouped_rmsnorm_m_kernel<false, true, M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_Xn_m,  ly.ple_norm_conv, d_ple_nc_m, 1e-6f);
                q4_ple_dilated_conv_add_m_kernel<M_PRE><<<8192 / 256, 256, 0, stream>>>(d_X_m, d_Xn_m, d_ple_nc_m, base.d_ple_conv, ly.ple_conv1d, valid_rows);
            }

            run_gr_m64(ly.attn_hc);
            if (!ly.is_qsa) {
                fork_s2();
                run_exl3_m64(ly.gdn_qkv, d_h_m, d_qkv_m, 2048, 8192, 1);
                q4_gdn_conv1d_silu_m_kernel<M_PRE><<<8192 / 256, 256, 0, stream>>>(
                    base.d_gdn_conv + (size_t)ly.gdn_i * 8192 * 4, ly.gdn_conv, d_qkv_m, nullptr, nullptr, valid_rows);

                run_exl3_m64(ly.gdn_z, d_h_m, d_z_m, 2048, 4096, 2, nullptr, nullptr, stream2, d_xrot_m2, d_splitk_m2);
                q4_gdn_ab_gates_fused_m_kernel<M_PRE><<<dim3(32, M_PRE), 128, 0, stream2>>>(
                    ly.gdn_a, ly.gdn_b, d_h_m, ly.gdn_A_log, ly.gdn_dt_bias, d_glog_m, d_beta_m, nullptr, nullptr);
                join_s2();

                q4_gdn_step_m64_strided_kernel<<<dim3(16, 32), 128, 0, stream>>>(
                    base.d_gdn_S + (size_t)ly.gdn_i * 32 * 128 * 128, d_qkv_m, d_glog_m, d_beta_m, d_attn_y_m, valid_rows);
                q4_gdn_gated_rmsnorm_rot_in_m_kernel<M_PRE><<<dim3(32, M_PRE), 32, 0, stream>>>(
                    d_attn_y_m, d_z_m, ly.gdn_norm, ly.gdn_o.suh, d_xrot_m, 1e-6f);
                run_exl3_m64(ly.gdn_o, nullptr, nullptr, 4096, 2048, 4, d_X_m, d_post_m, stream, d_xrot_m, d_splitk_m, true);
            } else {
                size_t qi = (size_t)ly.qsa_i;
                int max_blks = (kv128.max_seq + kIdxCompRatio - 1) / kIdxCompRatio;
                uint32_t* hkq = kv128.d_hot_kq + qi * kv128.hot_len * 2 * 32;
                half*     hks = kv128.d_hot_ks + qi * kv128.hot_len * 2 * 8;
                uint32_t* hvq = kv128.d_hot_vq + qi * kv128.hot_len * 2 * 32;
                half*     hvs = kv128.d_hot_vs + qi * kv128.hot_len * 2 * 8;
                uint32_t* rkq = kv128.d_ram_kq ? (kv128.d_ram_kq + qi * kv128.max_seq * 2 * 32) : nullptr;
                half*     rks = kv128.d_ram_ks ? (kv128.d_ram_ks + qi * kv128.max_seq * 2 * 8) : nullptr;
                uint32_t* rvq = kv128.d_ram_vq ? (kv128.d_ram_vq + qi * kv128.max_seq * 2 * 32) : nullptr;
                half*     rvs = kv128.d_ram_vs ? (kv128.d_ram_vs + qi * kv128.max_seq * 2 * 8) : nullptr;
                int8_t*   ikq = kv128.d_idx_kq + qi * max_blks * 128;
                half*     iks = kv128.d_idx_ks + qi * max_blks;

                fork_s2();
                run_exl3_m64(ly.qsa_q, d_h_m, d_qkv_m, 2048, 8192, 1);

                q4_pair_rot_in_m_opt_gate_kernel<M_PRE><<<dim3(2048 / 128, 2 * M_PRE), 32, 0, stream2>>>(
                    d_h_m, ly.qsa_k.suh, ly.qsa_v.suh, d_xrot_m2, d_xrot_m2 + (size_t)M_PRE * 2048, 2048);
                if      (ly.qsa_k.w16 == 64)  exl3_pair_splitk_mma_m64_kernel<4, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                else if (ly.qsa_k.w16 == 80)  exl3_pair_splitk_mma_m64_kernel<5, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                else if (ly.qsa_k.w16 == 96)  exl3_pair_splitk_mma_m64_kernel<6, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                else if (ly.qsa_k.w16 == 112) exl3_pair_splitk_mma_m64_kernel<7, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                else                          exl3_pair_splitk_mma_m64_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                q4_pair_splitk_reduce_m_kernel<M_PRE><<<dim3(4, 2 * M_PRE), 32, 0, stream2>>>(d_splitk_m2, ly.qsa_k.svh, d_z_m, d_splitk_m2 + 8 * M_PRE * 512, ly.qsa_v.svh, d_z_m + M_PRE * 512, 512, 8);

                run_exl3_m64(ly.qsa_idx_qk, d_h_m, kv128.d_idx_qk_m, 2048, 640, 8, nullptr, nullptr, stream2, d_xrot_m2, d_splitk_m2);
                q4_qsa_idx_prep_m_kernel<M_PRE><<<dim3(5, M_PRE), 32, 0, stream2>>>(
                    kv128.d_idx_qk_m, ly.qsa_idx_qln, ly.qsa_idx_kln, ikq, iks, d_pos, 1e-6f, valid_rows);
                q4_qsa_idx_score_m_kernel<kRouteGroups, kRouteSpan><<<dim3(70, kRouteGroups), 256, 0, stream2>>>(
                    kv128.d_idx_qk_m, ikq, iks, kv128.d_blk_sc, d_pos, max_blks);
                q4_qsa_idx_select_top_m_kernel<kRouteGroups, kRouteSpan><<<kRouteGroups, 256, 0, stream2>>>(
                    kv128.d_blk_sc, kv128.d_sel_blk, d_pos, max_blks);
                if (rkq) q4_gather_sparse_kv_stage_kernel<M_PRE, kHotKvLen, kHotKvMask><<<dim3(kIdxTopBlocks, 2, kRouteGroups), 128, 0, stream2>>>(
                    hkq, hks, hvq, hvs, rkq, rks, rvq, rvs, kv128.d_sel_blk,
                    kv128.d_stage_kq, kv128.d_stage_ks, kv128.d_stage_vq, kv128.d_stage_vs, kv128.d_stage_tok, d_pos);
                join_s2();

                q4_qsa_prep_qkv_q4_m_kernel<M_PRE, kHotKvMask><<<dim3(18, M_PRE), 32, 0, stream>>>(
                    d_qkv_m, d_z_m, d_z_m + M_PRE * 512, ly.qsa_q_norm, ly.qsa_k_norm,
                    d_q_qsa_m, d_gate_qsa_m, hkq, hks, hvq, hvs, rkq, rks, rvq, rvs, d_pos, 1e-6f, valid_rows);
                q4_qsa_attn_q4_tc_prefill64_kernel<kHotKvLen, kHotKvMask><<<dim3(2 * kPrefillKvSplits, 8), 512, 0, stream>>>(
                    d_q_qsa_m, hkq, hks, hvq, hvs,
                    kv128.d_stage_kq, kv128.d_stage_ks, kv128.d_stage_vq, kv128.d_stage_vs, kv128.d_stage_tok,
                    kv128.d_part_o, kv128.d_part_ml, d_pos, kv128.d_sel_blk, valid_rows);
                q4_qsa_attn_q8_128k_reduce_m_kernel<M_PRE, kPrefillKvSplits><<<dim3(16, M_PRE), 32, 0, stream>>>(
                    kv128.d_part_o, kv128.d_part_ml, d_gate_qsa_m, ly.qsa_o.suh, d_xrot_m, nullptr);
                run_exl3_m64(ly.qsa_o, nullptr, nullptr, 4096, 2048, 4, d_X_m, d_post_m, stream, d_xrot_m, d_splitk_m, true);
            }

            run_gr_m64(ly.mlp_hc);

            // PARALLEL FORK: Routed MoE on stream; Pair-Fused Split-K Shared Expert on stream2!
            fork_s2();
            q4_f16_gemm_mma_m64_kernel<1, 2><<<dim3(256 / 16, 4), 32, 0, stream>>>(ly.mlp_gate, d_h_m, d_rtr_m, 256, 2048);
            q4_router_topk_dedup_m64_kernel<<<1, 1024, 0, stream>>>(d_rtr_m, d_topk_ids_m, d_topk_w_m, d_u_eid, d_u_cnt, d_u_flat, d_n_unique);
            if (d_ecnt) q4_expert_count_kernel<<<1, 512, 0, stream>>>(d_topk_ids_m, d_topk_w_m, 64, i, d_ecnt, d_ewsum);
            q4_moe16_gu_rot_in_m_kernel<M_PRE><<<dim3(2048 / 128, 16 * M_PRE), 32, 0, stream>>>(d_h_m, ly.d_eg_suh, ly.d_eu_suh, d_topk_ids_m, d_moe_xrot_m);
            if (ly.exp_w16 == 56) q4_moe16_gu_dedup_mma_m_kernel<3, true, 8><<<dim3(512/128, 1, 2 * kMaxMoeChunks), 256, 0, stream>>>(d_moe_xrot_m, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_g_m, d_moe_u_m, ly.d_ek);
            else                  q4_moe16_gu_dedup_mma_m_kernel<3, false, 8><<<dim3(512/128, 1, 2 * kMaxMoeChunks), 256, 0, stream>>>(d_moe_xrot_m, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_g_m, d_moe_u_m, ly.d_ek);
            q4_moe8_swiglu_rot_in_m_kernel<M_PRE><<<dim3(512 / 128, 8 * M_PRE), 32, 0, stream>>>(d_moe_g_m, d_moe_u_m, ly.d_ed_suh, d_topk_ids_m, d_moe_xrot_m);
            if (ly.exp_w16 == 56) q4_moe8_down_dedup_mma_m_kernel<3, true, 8><<<dim3(2048/128, 1, kMaxMoeChunks), 256, 0, stream>>>(d_moe_xrot_m, ly.d_ed_tr, ly.d_ed_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_y_m, ly.d_ek);
            else                  q4_moe8_down_dedup_mma_m_kernel<3, false, 8><<<dim3(2048/128, 1, kMaxMoeChunks), 256, 0, stream>>>(d_moe_xrot_m, ly.d_ed_tr, ly.d_ed_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_y_m, ly.d_ek);

            // Pair-Fused Split-K Shared Expert on stream2 (1x weight load for ALL 64 tokens!)
            q4_pair_rot_in_m_opt_gate_kernel<M_PRE><<<dim3(2048 / 128, 2 * M_PRE + 1), 32, 0, stream2>>>(
                d_h_m, ly.sh_g.suh, ly.sh_u.suh, d_xrot_m2, d_xrot_m2 + (size_t)M_PRE * 2048, 2048, ly.sh_gate, d_sh_gate_m);
            if      (ly.sh_g.w16 == 64)  exl3_pair_splitk_mma_m64_kernel<4, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
            else if (ly.sh_g.w16 == 80)  exl3_pair_splitk_mma_m64_kernel<5, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
            else if (ly.sh_g.w16 == 96)  exl3_pair_splitk_mma_m64_kernel<6, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
            else if (ly.sh_g.w16 == 112) exl3_pair_splitk_mma_m64_kernel<7, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
            else                         exl3_pair_splitk_mma_m64_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream2>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
            q4_sh_reduce_swiglu_rot_in_m_kernel<M_PRE><<<dim3(4, M_PRE), 32, 0, stream2>>>(d_splitk_m2, ly.sh_g.svh, d_splitk_m2 + 8 * M_PRE * 512, ly.sh_u.svh, ly.sh_d.suh, d_xrot_m2, 8);
            if      (ly.sh_d.w16 == 64)  exl3_gemm_mma_m64_f16svh_kernel<4, 2, false, false><<<dim3(16, 4), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
            else if (ly.sh_d.w16 == 80)  exl3_gemm_mma_m64_f16svh_kernel<5, 2, false, false><<<dim3(16, 4), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
            else if (ly.sh_d.w16 == 96)  exl3_gemm_mma_m64_f16svh_kernel<6, 2, false, false><<<dim3(16, 4), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
            else if (ly.sh_d.w16 == 112) exl3_gemm_mma_m64_f16svh_kernel<7, 2, false, false><<<dim3(16, 4), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
            else                         exl3_gemm_mma_m64_f16svh_kernel<8, 2, false, false><<<dim3(16, 4), 256, 0, stream2>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
            join_s2();

            q4_sh_d_moe_reduce_gr_apply_m_kernel<M_PRE><<<dim3(16, M_PRE), 32, 0, stream>>>(d_splitk_m2, ly.sh_d.svh, d_sh_gate_m, d_moe_y_m, d_topk_w_m, d_post_m, d_X_m, 4);
        }
    }

    bool init(const std::string& dir, int max_ctx = 131072) {
        if (const char* ep = std::getenv("EMBER_EXPERT_STATS"); ep && *ep) {
            estats_path = ep;
            cudaMalloc(&d_ecnt, 40 * 256 * 4); cudaMemset(d_ecnt, 0, 40 * 256 * 4);
            cudaMalloc(&d_ewsum, 40 * 256 * 4); cudaMemset(d_ewsum, 0, 40 * 256 * 4);
            std::fprintf(stderr, "[estats] expert routing stats ON -> %s\n", ep);
        }
        model_dir_str = dir;
        // Pass max_ctx=0 to base so old FP16 d_qsa_k/v is NOT allocated; kv128 owns 128K Q4_0 KV + indexer!
        if (!base.init(dir, 0, true /*quantize_hc8*/, true /*load_mtp*/)) return false;
        base.max_seq = max_ctx;
        cudaStreamCreate(&stream);
        cudaStreamCreate(&stream2);
        cudaStreamCreate(&stream_bak);
        cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_bak_fork, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_bak_join, cudaEventDisableTiming);
        embd_host     = static_cast<const uint16_t*>(base.model.get("model.language_model.embed_tokens.weight")->ptr);
        d_embd_mapped = static_cast<const uint16_t*>(base.model.d_embd_mapped);
        final_hc  = resolve_gr("model.language_model.hyper_connection_mixer", false);
        lm_head   = resolve_exl3("lm_head");

        cudaMalloc(&d_pos, sizeof(int32_t));
        cudaMalloc(&d_moe_xrot8, 16 * 2048 * sizeof(half));
        cudaMalloc(&d_moe_g8,    8 * 512  * sizeof(float));
        cudaMalloc(&d_moe_u8,    8 * 512  * sizeof(float));
        cudaMalloc(&d_moe_y8,    8 * 2048 * sizeof(float));
        cudaMalloc(&d_am_val,    256 * sizeof(float));
        cudaMalloc(&d_am_idx,    256 * sizeof(int32_t));
        cudaMalloc(&d_best_id,   sizeof(int32_t));
        cudaMalloc(&d_splitk_buf, 8 * 4096 * sizeof(float));
        cudaHostAlloc(&h_ple_pinned, 2048 * sizeof(float), cudaHostAllocDefault);
        cudaMalloc(&d_tile_val, M_VER * kSampleTiles * 32 * sizeof(float));
        cudaMalloc(&d_tile_id, M_VER * kSampleTiles * 32 * sizeof(int));
        cudaMalloc(&d_last, kVocab * sizeof(int));
        cudaMalloc(&d_top_val_m, M_VER * 32 * sizeof(float));
        cudaMalloc(&d_top_idx_m, M_VER * 32 * sizeof(int));
        cudaHostAlloc(&h_top_val_pin, M_VER * 32 * sizeof(float), cudaHostAllocDefault);
        cudaHostAlloc(&h_top_idx_pin, M_VER * 32 * sizeof(int), cudaHostAllocDefault);

        int gi = 0, qi = 0;
        for (int i = 0; i < 40; ++i) {
            const std::string lp = "model.language_model.layers." + std::to_string(i);
            L[i].is_qsa  = ((i & 3) == 3);
            L[i].attn_hc = resolve_gr(lp + ".attn_hyper_connection", true);
            L[i].mlp_hc  = resolve_gr(lp + ".mlp_hyper_connection", true);
            if (i == 1 && base.ple_table.loaded) {
                L[i].has_ple       = true;
                const std::string pp = lp + ".ple";
                L[i].ple_key_proj  = static_cast<const half*>(base.model.get(pp + ".key_proj.weight")->ptr);
                L[i].ple_val_proj  = static_cast<const half*>(base.model.get(pp + ".value_proj.weight")->ptr);
                L[i].ple_norm_q    = static_cast<const uint16_t*>(base.model.get(pp + ".norm_query.weight")->ptr);
                L[i].ple_norm_k    = static_cast<const uint16_t*>(base.model.get(pp + ".norm_key.weight")->ptr);
                L[i].ple_norm_conv = static_cast<const uint16_t*>(base.model.get(pp + ".norm_conv.weight")->ptr);
                L[i].ple_conv1d    = static_cast<const half*>(base.model.get(pp + ".conv1d.weight")->ptr);
            }
            if (!L[i].is_qsa) {
                L[i].gdn_i = gi++;
                const std::string gp = lp + ".linear_attn";
                L[i].gdn_qkv     = resolve_exl3(gp + ".in_proj_qkv");
                L[i].gdn_z       = resolve_exl3(gp + ".in_proj_z");
                L[i].gdn_o       = resolve_exl3(gp + ".out_proj");
                L[i].gdn_a       = static_cast<const half*>(base.model.get(gp + ".in_proj_a.weight")->ptr);
                L[i].gdn_b       = static_cast<const half*>(base.model.get(gp + ".in_proj_b.weight")->ptr);
                L[i].gdn_conv    = static_cast<const uint16_t*>(base.model.get(gp + ".conv1d.weight")->ptr);
                L[i].gdn_A_log   = static_cast<const uint16_t*>(base.model.get(gp + ".A_log")->ptr);
                L[i].gdn_dt_bias = static_cast<const uint16_t*>(base.model.get(gp + ".dt_bias")->ptr);
                L[i].gdn_norm    = static_cast<const uint16_t*>(base.model.get(gp + ".norm.weight")->ptr);
            } else {
                L[i].qsa_i = qi++;
                const std::string ap = lp + ".self_attn";
                L[i].qsa_q      = resolve_exl3(ap + ".q_proj");
                L[i].qsa_k      = resolve_exl3(ap + ".k_proj");
                L[i].qsa_v      = resolve_exl3(ap + ".v_proj");
                L[i].qsa_o       = resolve_exl3(ap + ".o_proj");
                L[i].qsa_q_norm  = static_cast<const uint16_t*>(base.model.get(ap + ".q_norm.weight")->ptr);
                L[i].qsa_k_norm  = static_cast<const uint16_t*>(base.model.get(ap + ".k_norm.weight")->ptr);
                L[i].qsa_idx_qk  = resolve_exl3(ap + ".indexer.index_qk_proj");
                L[i].qsa_idx_qln = static_cast<const uint16_t*>(base.model.get(ap + ".indexer.q_layernorm.weight")->ptr);
                L[i].qsa_idx_kln = static_cast<const uint16_t*>(base.model.get(ap + ".indexer.k_layernorm.weight")->ptr);
            }
            L[i].mlp_gate = static_cast<const half*>(base.model.get(lp + ".mlp.gate.weight")->ptr);
            L[i].sh_gate  = static_cast<const half*>(base.model.get(lp + ".mlp.shared_expert_gate.weight")->ptr);
            L[i].sh_g     = resolve_exl3(lp + ".mlp.shared_expert.gate_proj");
            L[i].sh_u     = resolve_exl3(lp + ".mlp.shared_expert.up_proj");
            L[i].sh_d     = resolve_exl3(lp + ".mlp.shared_expert.down_proj");

            std::vector<const uint32_t*> h_eg_tr(256), h_eu_tr(256), h_ed_tr(256);
            std::vector<uint8_t> h_ek(3 * 256);
            std::vector<const half*> h_eg_suh(256), h_eg_svh(256), h_eu_suh(256), h_eu_svh(256), h_ed_suh(256), h_ed_svh(256);
            for (int e = 0; e < 256; ++e) {
                const std::string ep = lp + ".mlp.experts." + std::to_string(e);
                auto pg = resolve_exl3(ep + ".gate_proj");
                auto pu = resolve_exl3(ep + ".up_proj");
                auto pd = resolve_exl3(ep + ".down_proj");
                L[i].exp_w16 = pg.w16;
                h_ek[e] = (uint8_t)(pg.w16 / 8); h_ek[256 + e] = (uint8_t)(pu.w16 / 8); h_ek[512 + e] = (uint8_t)(pd.w16 / 8);
                h_eg_tr[e] = pg.trellis; h_eg_suh[e] = pg.suh; h_eg_svh[e] = pg.svh;
                h_eu_tr[e] = pu.trellis; h_eu_suh[e] = pu.suh; h_eu_svh[e] = pu.svh;
                h_ed_tr[e] = pd.trellis; h_ed_suh[e] = pd.suh; h_ed_svh[e] = pd.svh;
            }
            auto upload_ptrs = [](auto** dst, const auto& vec) {
                cudaMalloc(dst, vec.size() * sizeof(void*));
                cudaMemcpy(*dst, vec.data(), vec.size() * sizeof(void*), cudaMemcpyHostToDevice);
            };
            upload_ptrs(&L[i].d_eg_tr, h_eg_tr); upload_ptrs(&L[i].d_eg_suh, h_eg_suh); upload_ptrs(&L[i].d_eg_svh, h_eg_svh);
            upload_ptrs(&L[i].d_eu_tr, h_eu_tr); upload_ptrs(&L[i].d_eu_suh, h_eu_suh); upload_ptrs(&L[i].d_eu_svh, h_eu_svh);
            upload_ptrs(&L[i].d_ed_tr, h_ed_tr); upload_ptrs(&L[i].d_ed_suh, h_ed_suh); upload_ptrs(&L[i].d_ed_svh, h_ed_svh);
            bool uniform = true;
            for (int q = 1; q < 768; ++q) uniform &= (h_ek[q] == h_ek[0]);
            if (!uniform) {
                for (int q = 0; q < 768; ++q) {
                    uint8_t v = h_ek[q];
                    if (v != 4 && v != 5 && v != 6 && v != 7 && v != 8 && v != 10 && v != 12) {
                        std::fprintf(stderr, "[mixk] layer %d: unsupported expert half-bit code %d\n", i, v); return false;
                    }
                }
                uint8_t* d = nullptr; cudaMalloc(&d, 768); cudaMemcpy(d, h_ek.data(), 768, cudaMemcpyHostToDevice);
                L[i].d_ek = d;
                int hist[16] = {0}; for (int q = 0; q < 768; ++q) hist[h_ek[q]]++;
                std::fprintf(stderr, "[mixk] L%02d 2b:%d 2.5b:%d 3b:%d 3.5b:%d 4b:%d 5b:%d 6b:%d\n",
                             i, hist[4], hist[5], hist[6], hist[7], hist[8], hist[10], hist[12]);
            } else if (h_ek[0] != 6 && h_ek[0] != 7) {
                uint8_t* d = nullptr; cudaMalloc(&d, 768); cudaMemcpy(d, h_ek.data(), 768, cudaMemcpyHostToDevice);
                L[i].d_ek = d;
            }
        }

        cudaMemset(d_pos, 0, sizeof(int32_t));

        // Resolve & capture MTP Block 40 graph if loaded in VRAM!
        if (base.model.get("mtp.fc_hidden.trellis") != nullptr) {
            has_mtp = true;
            mtp_pre_emb_norm = static_cast<const uint16_t*>(base.model.get("mtp.pre_fc_norm_embedding.weight")->ptr);
            mtp_pre_hid_norm = static_cast<const half*>(base.model.get("mtp.pre_fc_norm_hidden.weight")->ptr);
            mtp_fc_emb       = resolve_exl3("mtp.fc_embedding");
            mtp_fc_hid       = resolve_exl3("mtp.fc_hidden");
            mtp_final_hc     = resolve_gr("mtp.hyper_connection_mixer", false);

            const std::string mp = "mtp.layers.0";
            mtp_L.is_qsa     = true;
            mtp_L.attn_hc    = resolve_gr(mp + ".attn_hyper_connection", true);
            mtp_L.mlp_hc     = resolve_gr(mp + ".mlp_hyper_connection", true);
            mtp_L.qsa_q      = resolve_exl3(mp + ".self_attn.q_proj");
            mtp_L.qsa_k      = resolve_exl3(mp + ".self_attn.k_proj");
            mtp_L.qsa_v      = resolve_exl3(mp + ".self_attn.v_proj");
            mtp_L.qsa_o      = resolve_exl3(mp + ".self_attn.o_proj");
            mtp_L.qsa_q_norm = static_cast<const uint16_t*>(base.model.get(mp + ".self_attn.q_norm.weight")->ptr);
            mtp_L.qsa_k_norm = static_cast<const uint16_t*>(base.model.get(mp + ".self_attn.k_norm.weight")->ptr);
            mtp_L.mlp_gate   = static_cast<const half*>(base.model.get(mp + ".mlp.gate.weight")->ptr);
            mtp_L.sh_gate    = static_cast<const half*>(base.model.get(mp + ".mlp.shared_expert_gate.weight")->ptr);
            mtp_L.sh_g       = resolve_exl3(mp + ".mlp.shared_expert.gate_proj");
            mtp_L.sh_u       = resolve_exl3(mp + ".mlp.shared_expert.up_proj");
            mtp_L.sh_d       = resolve_exl3(mp + ".mlp.shared_expert.down_proj");

            std::vector<const uint32_t*> h_eg_tr(256), h_eu_tr(256), h_ed_tr(256);
            std::vector<const half*> h_eg_suh(256), h_eg_svh(256), h_eu_suh(256), h_eu_svh(256), h_ed_suh(256), h_ed_svh(256);
            for (int e = 0; e < 256; ++e) {
                const std::string ep = mp + ".mlp.experts." + std::to_string(e);
                auto pg = resolve_exl3(ep + ".gate_proj");
                auto pu = resolve_exl3(ep + ".up_proj");
                auto pd = resolve_exl3(ep + ".down_proj");
                h_eg_tr[e] = pg.trellis; h_eg_suh[e] = pg.suh; h_eg_svh[e] = pg.svh;
                h_eu_tr[e] = pu.trellis; h_eu_suh[e] = pu.suh; h_eu_svh[e] = pu.svh;
                h_ed_tr[e] = pd.trellis; h_ed_suh[e] = pd.suh; h_ed_svh[e] = pd.svh;
            }
            auto upload_ptrs = [](auto** dst, const auto& vec) {
                cudaMalloc(dst, vec.size() * sizeof(void*));
                cudaMemcpy(*dst, vec.data(), vec.size() * sizeof(void*), cudaMemcpyHostToDevice);
            };
            upload_ptrs(&mtp_L.d_eg_tr, h_eg_tr); upload_ptrs(&mtp_L.d_eg_suh, h_eg_suh); upload_ptrs(&mtp_L.d_eg_svh, h_eg_svh);
            upload_ptrs(&mtp_L.d_eu_tr, h_eu_tr); upload_ptrs(&mtp_L.d_eu_suh, h_eu_suh); upload_ptrs(&mtp_L.d_eu_svh, h_eu_svh);
            upload_ptrs(&mtp_L.d_ed_tr, h_ed_tr); upload_ptrs(&mtp_L.d_ed_suh, h_ed_suh); upload_ptrs(&mtp_L.d_ed_svh, h_ed_svh);

            // Convert 256x3 6-bpw MTP experts (0.576 GiB PCIe) -> INT4 in pure VRAM (0.378 GiB, 20ms on GPU!)
            constexpr size_t kTilesPerExp = (2048 / 16) * (512 / 16); // 4096 tiles per matrix
            const size_t total_tiles = 256ull * 3ull * kTilesPerExp;
            cudaMalloc(&d_mtp_i4_q_arena,  total_tiles * 32 * sizeof(uint32_t));
            cudaMalloc(&d_mtp_i4_sc_arena, total_tiles * sizeof(half));
            std::vector<const uint32_t*> h_eg_q4(256), h_eu_q4(256), h_ed_q4(256);
            std::vector<const half*>     h_eg_sc(256), h_eu_sc(256), h_ed_sc(256);
            size_t tile_off = 0;
            auto conv_one = [&](const uint32_t* src_tr, const uint32_t*& dst_q, const half*& dst_s) {
                uint32_t* q_ptr = d_mtp_i4_q_arena  + tile_off * 32;
                half*     s_ptr = d_mtp_i4_sc_arena + tile_off;
                q4_convert_exl3_6bpw_to_i4_kernel<<<(int)kTilesPerExp, 32, 0, stream>>>(src_tr, q_ptr, s_ptr, (int)kTilesPerExp);
                dst_q = q_ptr; dst_s = s_ptr;
                tile_off += kTilesPerExp;
            };
            for (int e = 0; e < 256; ++e) {
                conv_one(h_eg_tr[e], h_eg_q4[e], h_eg_sc[e]);
                conv_one(h_eu_tr[e], h_eu_q4[e], h_eu_sc[e]);
                conv_one(h_ed_tr[e], h_ed_q4[e], h_ed_sc[e]);
            }
            cudaStreamSynchronize(stream);
            upload_ptrs(&d_mtp_eg_q4, h_eg_q4); upload_ptrs(&d_mtp_eg_sc, h_eg_sc);
            upload_ptrs(&d_mtp_eu_q4, h_eu_q4); upload_ptrs(&d_mtp_eu_sc, h_eu_sc);
            upload_ptrs(&d_mtp_ed_q4, h_ed_q4); upload_ptrs(&d_mtp_ed_sc, h_ed_sc);

            // (MTP Q8 KV now lives in kv128.d_mtp_kq/vq — 0 extra FP16 allocation!)
            cudaMalloc(&d_mtp_X,     4 * 2048 * sizeof(float));
            cudaMalloc(&d_mtp_e,     2048 * sizeof(float));
            cudaMalloc(&d_mtp_ep,    2048 * sizeof(float));
            cudaMalloc(&d_mtp_xrot4, 4 * 2048 * sizeof(half));
            cudaMalloc(&d_mtp_pos,   sizeof(int32_t));
            cudaMemset(d_mtp_pos, 0, sizeof(int32_t));

            // Allocate M_VER = 3 verify + M_PRE = 64 prefill scratch + exact GDN/PLE rollback buffers
            auto am = [](auto** p, size_t bytes) { cudaMalloc(p, bytes); cudaMemset(*p, 0, bytes); };
            am(&d_mtp_min_pos,  sizeof(int32_t));
            am(&d_gdn_S_bak,    (size_t)30 * 32 * 128 * 128 * 4);
            am(&d_gdn_conv_bak, (size_t)30 * 8192 * 4 * 4);
            am(&d_ple_conv_bak, (size_t)8192 * 10 * 4);
            am(&d_rep_raw_qkv,  (size_t)30 * M_VER * 8192 * sizeof(float));
            am(&d_rep_qkv,      (size_t)30 * M_VER * 8192 * sizeof(float));
            am(&d_tail_rows, sizeof(int));
            cudaMemcpy(d_tail_rows, &M_PRE, sizeof(int), cudaMemcpyHostToDevice);
            am(&d_rep_gl,       (size_t)30 * M_VER * 32 * 4);
            am(&d_rep_bt,       (size_t)30 * M_VER * 32 * 4);
            am(&d_ple_nc_m,     (size_t)M_PRE * 8192 * 4);
            am(&d_emb_m,        (size_t)M_PRE * 2048 * 2);
            am(&d_ple_m,        (size_t)M_PRE * 2048 * 4);
            am(&d_X_m,          (size_t)M_PRE * 8192 * 4);
            am(&d_Xn_m,         (size_t)M_PRE * 8192 * 4);
            am(&d_gr_t_m,       (size_t)M_PRE * 256 * 4);
            am(&d_post_m,       (size_t)M_PRE * 4 * 4);
            am(&d_h_m,          (size_t)M_PRE * 2048 * 4);
            am(&d_xrot_m,       (size_t)M_PRE * 4096 * 2);
            am(&d_xrot_m2,      (size_t)M_PRE * 4096 * 2);
            am(&d_qkv_m,        (size_t)M_PRE * 8192 * 4);
            am(&d_z_m,          (size_t)M_PRE * 4096 * 4);
            am(&d_glog_m,       (size_t)M_PRE * 32 * 4);
            am(&d_beta_m,       (size_t)M_PRE * 32 * 4);
            am(&d_attn_y_m,     (size_t)M_PRE * 4096 * 4);
            am(&d_q_qsa_m,      (size_t)M_PRE * 4096 * 4);
            am(&d_gate_qsa_m,   (size_t)M_PRE * 4096 * 4);
            am(&d_rtr_m,        (size_t)M_PRE * 256 * 4);
            am(&d_topk_ids_m,   (size_t)M_PRE * 8 * 4);
            am(&d_topk_w_m,     (size_t)M_PRE * 8 * 4);
            am(&d_sh_gate_m,    (size_t)M_PRE * 4);
            am(&d_moe_xrot_m,   (size_t)M_PRE * 16 * 2048 * 2);
            am(&d_moe_g_m,      (size_t)M_PRE * 8 * 512 * 4);
            am(&d_moe_u_m,      (size_t)M_PRE * 8 * 512 * 4);
            am(&d_moe_y_m,      (size_t)M_PRE * 8 * 2048 * 4);
            am(&d_splitk_m,     (size_t)8 * M_PRE * 1024 * 4);
            am(&d_splitk_m2,    (size_t)8 * M_PRE * 1024 * 4);
            am(&d_pre_toks,     (size_t)M_PRE * sizeof(int32_t));
            am(&d_logits_m,     (size_t)M_VER * 248320 * 4);
            am(&d_am_val_m,     (size_t)M_VER * 256 * 4);
            am(&d_am_idx_m,     (size_t)M_VER * 256 * 4);
            am(&d_best_ids_m,   (size_t)M_VER * 4);
            am(&d_Xn_q_m,       (size_t)M_PRE * 8192);
            am(&d_Xn_sc_m,      (size_t)M_PRE * 256 * 4);
            am(&d_u_eid,        (size_t)kMaxMoeChunks * 4);
            am(&d_u_cnt,        (size_t)kMaxMoeChunks * 4);
            am(&d_u_flat,       (size_t)kMaxMoeChunks * 8 * 4);
            am(&d_n_unique,     4);
            am(&d_ple_meta,     sizeof(PleGpuMeta));
            am(&d_ple_hist,     2 * sizeof(int64_t));
            am(&d_round_toks,   M_VER * sizeof(int32_t));
            cudaHostAlloc(&h_emb_m_pin,      (size_t)M_PRE * 2048 * 2, cudaHostAllocDefault);
            cudaHostAlloc(&h_ple_m_pin,      (size_t)M_PRE * 2048 * 4, cudaHostAllocDefault);
            cudaHostAlloc(&h_best_m_pin,     (size_t)M_VER * 4,        cudaHostAllocDefault);
            cudaHostAlloc(&h_round_toks_pin, (size_t)M_VER * 4,        cudaHostAllocDefault);

            // Upload PleGpuMeta for zero-sync GPU PLE lookup!
            if (base.ple_table.loaded) {
                PleGpuMeta pm{};
                std::memcpy(pm.shard_offsets,    base.ple_table.shard_offsets,    sizeof(pm.shard_offsets));
                std::memcpy(pm.head_offsets,     base.ple_table.head_offsets,     sizeof(pm.head_offsets));
                std::memcpy(pm.head_vocab_sizes, base.ple_table.head_vocab_sizes, sizeof(pm.head_vocab_sizes));
                std::memcpy(pm.layer_mult,       base.ple_table.layer_mult,       sizeof(pm.layer_mult));
                std::memcpy(pm.head_bias,        base.ple_table.head_bias,        sizeof(pm.head_bias));
                pm.rows_per_shard = base.ple_table.rows_per_shard;
                pm.kbits          = base.ple_table.kbits;
                pm.eos_token_id   = base.ple_table.eos_token_id;
                cudaMemcpy(d_ple_meta, &pm, sizeof(PleGpuMeta), cudaMemcpyHostToDevice);
            }

        }
        if (!kv128.init(max_ctx, M_PRE)) return false;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        record_40_layers(false);
        cudaStreamEndCapture(stream, &g_prefill);
        cudaGraphInstantiate(&ex_prefill, g_prefill, nullptr, nullptr, 0);

        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        record_40_layers(true);
        cudaStreamEndCapture(stream, &g_decode);
        cudaGraphInstantiate(&ex_decode, g_decode, nullptr, nullptr, 0);

        if (has_mtp) {
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            record_mtp_step();
            cudaStreamEndCapture(stream, &g_mtp_step);
            cudaGraphInstantiate(&ex_mtp_step, g_mtp_step, nullptr, nullptr, 0);

            cudaGraph_t scratch;
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            record_mtp_step(true);
            cudaStreamEndCapture(stream, &scratch);
            cudaGraphInstantiate(&ex_mtp_kv, scratch, nullptr, nullptr, 0);
            cudaGraphDestroy(scratch);

            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            record_40_layers_m<M_VER>(false, false);
            cudaStreamEndCapture(stream, &scratch);
            cudaGraphInstantiate(&ex_tail, scratch, nullptr, nullptr, 0);
            cudaGraphDestroy(scratch);

            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            record_40_layers_m<M_VER>(true, true);
            cudaStreamEndCapture(stream, &g_verify5);
            cudaGraphInstantiate(&ex_verify5, g_verify5, nullptr, nullptr, 0);

            // Dedicated M_PRE = 64 Ultra-Fast Tensor-Core Batched Prefill Graphs!
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            record_40_layers_prefill64(d_tail_rows);
            cudaStreamEndCapture(stream, &g_prefill8);
            cudaGraphInstantiate(&ex_prefill8, g_prefill8, nullptr, nullptr, 0);

            if (base.ple_table.d_ram_mapped != nullptr && d_embd_mapped != nullptr) {
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
                q4_gather_emb_m_kernel<M_PRE><<<dim3(8, M_PRE), 256, 0, stream>>>(d_embd_mapped, d_pre_toks, d_emb_m);
                q4_ple_gpu_lookup_m_kernel<M_PRE><<<dim3(16, M_PRE), 128, 0, stream>>>(
                    static_cast<const uint8_t*>(base.ple_table.d_ram_mapped), d_ple_meta, d_ple_hist, d_pre_toks, d_ple_m);
                record_40_layers_prefill64();
                q4_advance_prefill_state_kernel<M_PRE><<<1, 1, 0, stream>>>(d_pos, d_ple_hist, d_pre_toks, d_ple_meta);
                cudaStreamEndCapture(stream, &g_prefill32_gpu);
                cudaGraphInstantiate(&ex_prefill32_gpu, g_prefill32_gpu, nullptr, nullptr, 0);
            }

            // SINGLE-SYNC HIGH-OCCUPANCY M=3 SPECULATIVE ROUND GRAPH (ex_round3: async 60MB backup overlapped w/ MTP + 256-blk split-K!)
            if (base.ple_table.d_ram_mapped != nullptr) {
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
                // Overlap 60 MB GDN/PLE rollback snapshot on stream_bak DURING the 2 MTP steps (0.22 ms FREE!)
                cudaEventRecord(ev_bak_fork, stream);
                cudaStreamWaitEvent(stream_bak, ev_bak_fork, 0);
                cudaMemcpyAsync(d_gdn_S_bak,    base.d_gdn_S,    (size_t)30 * 32 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, stream_bak);
                cudaMemcpyAsync(d_gdn_conv_bak, base.d_gdn_conv, (size_t)30 * 8192 * 4 * 4,       cudaMemcpyDeviceToDevice, stream_bak);
                cudaMemcpyAsync(d_ple_conv_bak, base.d_ple_conv, (size_t)8192 * 10 * 4,           cudaMemcpyDeviceToDevice, stream_bak);

                cudaMemcpyAsync(d_mtp_X, base.d_X, 4 * 2048 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                q4_set_mtp_pos_from_devpos_kernel<<<1, 1, 0, stream>>>(d_pos, d_mtp_pos);
                q4_gather_emb_from_dev_id_kernel<<<8, 256, 0, stream>>>(d_embd_mapped, d_round_toks, base.d_emb_bf16);
                record_mtp_step(); // draft1 -> d_best_id[0]
                q4_gather_emb_from_dev_id_kernel<<<8, 256, 0, stream>>>(d_embd_mapped, d_best_id, base.d_emb_bf16, d_round_toks + 1);
                record_mtp_step(); // draft2 -> d_best_id[0]
                q4_copy_id_kernel<<<1, 1, 0, stream>>>(d_best_id, d_round_toks + 2);
                q4_gather_emb_m_kernel<M_VER><<<dim3(8, M_VER), 256, 0, stream>>>(d_embd_mapped, d_round_toks, d_emb_m);
                q4_ple_gpu_lookup_m_kernel<M_VER><<<dim3(16, M_VER), 128, 0, stream>>>(
                    static_cast<const uint8_t*>(base.ple_table.d_ram_mapped), d_ple_meta, d_ple_hist, d_round_toks, d_ple_m);
                record_40_layers_m<M_VER>(true, true, true /*bak_already_started*/);
                cudaStreamEndCapture(stream, &g_round3);
                cudaGraphInstantiate(&ex_round3, g_round3, nullptr, nullptr, 0);
            }

            // Zero-CPU-sync 2-step MTP draft graph (ex_mtp2): chains draft1 -> GPU emb gather -> draft2!
            cudaMalloc(&d_draft_ids, 2 * sizeof(int32_t));
            cudaHostAlloc(&h_draft_ids_pin, 2 * sizeof(int32_t), cudaHostAllocDefault);
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            cudaMemcpyAsync(d_mtp_X, base.d_X, 4 * 2048 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            q4_set_mtp_pos_from_devpos_kernel<<<1, 1, 0, stream>>>(d_pos, d_mtp_pos);
            record_mtp_step();
            q4_gather_emb_from_dev_id_kernel<<<8, 256, 0, stream>>>(d_embd_mapped, d_best_id, base.d_emb_bf16, d_draft_ids);
            record_mtp_step();
            q4_copy_id_kernel<<<1, 1, 0, stream>>>(d_best_id, d_draft_ids + 1);
            cudaStreamEndCapture(stream, &g_mtp2);
            cudaGraphInstantiate(&ex_mtp2, g_mtp2, nullptr, nullptr, 0);

            // Pre-capture exact GDN+PLE rollback graphs for n_acc=1 and n_acc=2!
            auto capture_rb = [&](int n_steps, cudaGraph_t& g, cudaGraphExec_t& ex) {
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
                cudaMemcpyAsync(base.d_X, d_X_m + (size_t)(n_steps - 1) * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(base.d_gdn_S,    d_gdn_S_bak,    (size_t)30 * 32 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(base.d_gdn_conv, d_gdn_conv_bak, (size_t)30 * 8192 * 4 * 4,       cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(base.d_ple_conv, d_ple_conv_bak, (size_t)8192 * 10 * 4,           cudaMemcpyDeviceToDevice, stream);
                q4_gdn_replay_all30_kernel<<<dim3(16, 32, 30), 128, 0, stream>>>(base.d_gdn_S, d_rep_qkv, d_rep_gl, d_rep_bt, M_VER, n_steps);
                q4_gdn_conv_replay_all30_kernel<<<dim3(8192 / 256, 30), 256, 0, stream>>>(base.d_gdn_conv, d_rep_raw_qkv, M_VER, n_steps);
                q4_ple_conv_replay_kernel<<<8192 / 256, 256, 0, stream>>>(base.d_ple_conv, d_ple_nc_m, n_steps);
                cudaStreamEndCapture(stream, &g);
                cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0);
            };
            capture_rb(1, g_rb1, ex_rb1);
            capture_rb(2, g_rb2, ex_rb2);
        }
        return true;
    }

    void set_mtp_min_pos(int mp) {
        mtp_min_pos = mp;
        if (d_mtp_min_pos) cudaMemcpyAsync(d_mtp_min_pos, &mtp_min_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    }

    void reset() {
        // The KV archive belongs to just one sequence, not to the host snapshots.
        snap_prefill.tokens.clear();
        snap_postgen.tokens.clear();
        base.reset();
        cudaMemsetAsync(d_pos, 0, sizeof(int32_t), stream);
        if (has_mtp) {
            mtp_pos = 0;
            cudaMemsetAsync(d_mtp_pos, 0, sizeof(int32_t), stream);
            set_mtp_min_pos(0);
        }
    }

    // Async zero-sync GPU-driven M_PRE = 32 prefill chunk (text-only chunks -> 0 CPU PLE, 0 per-chunk WDDM sync!)
    void prefill_m32_gpu_async(const int32_t toks[M_PRE]) {
        cudaMemcpyAsync(d_pre_toks, toks, (size_t)M_PRE * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaGraphLaunch(ex_prefill32_gpu, stream);
        int64_t t2 = base.hist_t2, t1 = base.hist_t1;
        for (int m = 0; m < M_PRE; ++m) {
            if (toks[m] == base.ple_table.eos_token_id) t2 = t1 = base.ple_table.eos_token_id;
            else { t2 = t1; t1 = toks[m]; }
        }
        base.hist_t2 = t2; base.hist_t1 = t1;
        base.pos += M_PRE;
        if (base.pos > peak_pos_since_reset) peak_pos_since_reset = base.pos;
    }

    // The matmuls stay 64-wide. Only real rows may update recurrent state, KV or history.
    void prefill_m8(const int32_t* toks, size_t& img_cursor, int rows = M_PRE) {
        int64_t t2 = base.hist_t2, t1 = base.hist_t1;
        for (int m = 0; m < rows; ++m) {
            const uint16_t* row = get_emb_row(toks[m], img_cursor);
            std::memcpy(h_emb_m_pin + (size_t)m * 2048, row, 2048 * 2);
            base.ple_table.lookup(t2, t1, (int64_t)toks[m], h_ple_m_pin + (size_t)m * 2048);
            if (toks[m] == base.ple_table.eos_token_id) t2 = t1 = base.ple_table.eos_token_id;
            else { t2 = t1; t1 = toks[m]; }
        }
        base.hist_t2 = t2; base.hist_t1 = t1;
        for (int m = rows; m < M_PRE; ++m) {
            std::memcpy(h_emb_m_pin + m * 2048, h_emb_m_pin, 2048 * 2);
            std::memcpy(h_ple_m_pin + m * 2048, h_ple_m_pin, 2048 * 4);
        }
        cudaMemcpyAsync(d_tail_rows, &rows, sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_emb_m, h_emb_m_pin, (size_t)M_PRE * 2048 * 2, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ple_m, h_ple_m_pin, (size_t)M_PRE * 2048 * 4, cudaMemcpyHostToDevice, stream);
        cudaGraphLaunch(ex_prefill8, stream);
        base.pos += rows;
        if (base.pos > peak_pos_since_reset) peak_pos_since_reset = base.pos;
        cudaMemcpyAsync(d_pos, &base.pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(base.d_X, d_X_m + (size_t)(rows - 1) * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaStreamSynchronize(stream);
    }

    // Save Host-RAM prefix snapshot (~64 MiB RAM, 0 VRAM, ~6 ms!)
    void save_snapshot(PrefixSnapshot& dst, const std::vector<int32_t>& toks) {
        if (toks.empty() || base.pos != (int)toks.size()) return;
        dst.tokens      = toks;
        dst.img_hashes  = img_hashes_in_prefix(toks);
        dst.pos         = base.pos;
        dst.mtp_pos     = mtp_pos;
        dst.mtp_min_pos = mtp_min_pos;
        dst.hist_t2     = base.hist_t2;
        dst.hist_t1     = base.hist_t1;
        dst.gdn_S.resize((size_t)30 * 32 * 128 * 128);
        dst.gdn_conv.resize((size_t)30 * 8192 * 4);
        dst.ple_conv.resize((size_t)8192 * 10);
        dst.X.resize(8192);
        cudaMemcpyAsync(dst.gdn_S.data(),    base.d_gdn_S,    dst.gdn_S.size() * 4,    cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(dst.gdn_conv.data(), base.d_gdn_conv, dst.gdn_conv.size() * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(dst.ple_conv.data(), base.d_ple_conv, dst.ple_conv.size() * 4, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(dst.X.data(),        base.d_X,        dst.X.size() * 4,        cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }

    // Check if either snapshot is an exact strict prefix of `prompt`; if so restore in ~7 ms!
    size_t try_restore_prefix(const std::vector<int32_t>& prompt, size_t& img_rows_done) {
        img_rows_done = 0;
        const PrefixSnapshot* best = nullptr;
        auto consider = [&](const PrefixSnapshot& s) {
            if (!s.valid() || s.tokens.size() >= prompt.size()) return;
            // Image pads in the prefix must be exactly whole images whose content hashes match, in order.
            size_t pads = 0; for (int32_t t : s.tokens) pads += (t == 248056);
            if (s.img_hashes.size() > pending_img_hashes.size()) return;
            size_t rows = 0;
            for (size_t k = 0; k < s.img_hashes.size(); ++k) {
                if (s.img_hashes[k] != pending_img_hashes[k]) return;
                rows += pending_img_ntoks[k];
            }
            if (rows != pads) return;
            if (std::memcmp(s.tokens.data(), prompt.data(), s.tokens.size() * sizeof(int32_t)) == 0) {
                if (!best || s.tokens.size() > best->tokens.size()) best = &s;
            }
        };
        consider(snap_postgen);
        consider(snap_prefill);
        if (!best) return 0;
        for (size_t k = 0; k < best->img_hashes.size(); ++k) img_rows_done += pending_img_ntoks[k];

        base.pos     = best->pos;
        base.hist_t2 = best->hist_t2;
        base.hist_t1 = best->hist_t1;
        mtp_pos      = best->mtp_pos;
        cudaMemcpyAsync(d_pos, &base.pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        if (has_mtp) {
            cudaMemcpyAsync(d_mtp_pos, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            // Make sure MTP doesn't attend to slots overwritten after best->pos!
            set_mtp_min_pos(best->pos);
        }
        cudaMemcpyAsync(base.d_gdn_S,    best->gdn_S.data(),    best->gdn_S.size() * 4,    cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(base.d_gdn_conv, best->gdn_conv.data(), best->gdn_conv.size() * 4, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(base.d_ple_conv, best->ple_conv.data(), best->ple_conv.size() * 4, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(base.d_X,        best->X.data(),        best->X.size() * 4,        cudaMemcpyHostToDevice, stream);
        // If later generation/requests wrapped the hot VRAM ring past best->pos, restore hot slots from RAM archive!
        // Only slots overwritten by wrap need restoring. Include the two uncommitted drafts.
        const int overwritten = std::min(best->pos, peak_pos_since_reset + M_VER - 1 - kHotKvLen);
        kv128.restore_hot_from_ram(std::max(0, best->pos - kHotKvLen), overwritten, stream);
        if (best == &snap_prefill) snap_postgen.tokens.clear();
        cudaStreamSynchronize(stream);
        std::fprintf(stderr, "[PREFIX-CACHE] HIT %zu / %zu tokens restored in VRAM/RAM!\n",
                     best->tokens.size(), prompt.size());
        return best->tokens.size();
    }

    // Run 1 MTP draft step given current d_mtp_X (seeded from base.d_X) and next token id
    int32_t mtp_draft_step(int32_t next_tok_id, bool seed_from_target, int set_pos = -1) {
        if (seed_from_target) {
            cudaMemcpyAsync(d_mtp_X, base.d_X, 4 * 2048 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
        if (set_pos >= 0) {
            mtp_pos = set_pos;
            cudaMemcpyAsync(d_mtp_pos, &mtp_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        }
        const uint16_t* row = embd_host + (size_t)next_tok_id * 2048;
        cudaMemcpyAsync(base.d_emb_bf16, row, 2048 * 2, cudaMemcpyHostToDevice, stream);
        cudaGraphLaunch(ex_mtp_step, stream);
        ++mtp_pos;
        int32_t best = 0;
        cudaMemcpyAsync(&best, d_best_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return best;
    }

    void profile_components() {
        auto time_ms = [&](auto fn, int iters = 10) -> float {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            fn(); // warmup
            cudaStreamSynchronize(stream);
            cudaEventRecord(e0, stream);
            for (int k = 0; k < iters; ++k) fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return ms / iters;
        };

        float t_hc8 = time_ms([&]() {
            for (int i = 0; i < 40; ++i) { run_gr(L[i].attn_hc); run_gr(L[i].mlp_hc); }
            run_gr(final_hc);
        });
        float t_gdn = time_ms([&]() {
            for (int i = 0; i < 40; ++i) if (!L[i].is_qsa) {
                const auto& ly = L[i];
                run_exl3(ly.gdn_qkv, base.d_h, base.d_qkv, 2048, 8192, 1);
                run_exl3(ly.gdn_z,   base.d_h, base.d_z,   2048, 4096, 2);
                q4_gdn_ab_gates_fused_kernel<<<32, 128, 0, stream>>>(ly.gdn_a, ly.gdn_b, base.d_h, ly.gdn_A_log, ly.gdn_dt_bias, base.d_glog, base.d_beta);
                q4_gdn_conv1d_silu_kernel<<<8192/256, 256, 0, stream>>>(base.d_gdn_conv + (size_t)ly.gdn_i*8192*4, ly.gdn_conv, base.d_qkv);
                qwen4_gdn_step_kernel<1><<<dim3(16, 32), 128, 0, stream>>>(base.d_gdn_S + (size_t)ly.gdn_i*32*128*128,
                    base.d_qkv, base.d_qkv+2048, base.d_qkv+4096, base.d_glog, base.d_beta, base.d_attn_y, true);
                q4_gdn_gated_rmsnorm_kernel<<<32, 32, 0, stream>>>(base.d_attn_y, base.d_z, ly.gdn_norm, 1e-6f);
                run_exl3(ly.gdn_o, base.d_attn_y, base.d_y, 4096, 2048, 4);
            }
        });
        float t_qsa = time_ms([&]() {
            for (int i = 0; i < 40; ++i) if (L[i].is_qsa) {
                const auto& ly = L[i];
                run_exl3(ly.qsa_q, base.d_h, base.d_qkv, 2048, 8192, 1);
                run_exl3(ly.qsa_k, base.d_h, base.d_z,   2048, 512,  8);
                run_exl3(ly.qsa_v, base.d_h, base.d_z+512, 2048, 512, 8);
                run_exl3(ly.qsa_o, base.d_attn_y, base.d_y, 4096, 2048, 4);
            }
        });
        float t_moe = time_ms([&]() {
            for (int i = 0; i < 40; ++i) {
                const auto& ly = L[i];
                q4_f16_matvec_vec8_kernel<0><<<256/8, 256, 0, stream>>>(ly.mlp_gate, base.d_h, base.d_rtr_logits, 256, 2048, 1.0f);
                qwen4_router_topk_256_8_kernel<<<1, 32, 0, stream>>>(base.d_rtr_logits, base.d_topk_ids, base.d_topk_w);
                if (d_ecnt) q4_expert_count_kernel<<<1, 8, 0, stream>>>(base.d_topk_ids, base.d_topk_w, 1, i, d_ecnt, d_ewsum);
                q4_moe16_gu_rot_in_kernel<<<dim3(2048/128, 16), 32, 0, stream>>>(base.d_h, ly.d_eg_suh, ly.d_eu_suh, base.d_topk_ids, d_moe_xrot8);
                if (ly.exp_w16 == 56) q4_moe16_gu_ptr_mma_kernel<3, true ><<<dim3(512/128, 1, 16), 256, 0, stream>>>(d_moe_xrot8, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, base.d_topk_ids, d_moe_g8, d_moe_u8, ly.d_ek);
                else                  q4_moe16_gu_ptr_mma_kernel<3, false><<<dim3(512/128, 1, 16), 256, 0, stream>>>(d_moe_xrot8, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, base.d_topk_ids, d_moe_g8, d_moe_u8, ly.d_ek);
                q4_moe8_swiglu_rot_in_kernel<<<dim3(512/128, 8), 32, 0, stream>>>(d_moe_g8, d_moe_u8, ly.d_ed_suh, base.d_topk_ids, d_moe_xrot8);
                if (ly.exp_w16 == 56) q4_moe8_ptr_mma_kernel<3, true ><<<dim3(2048/128, 1, 8), 256, 0, stream>>>(d_moe_xrot8, ly.d_ed_tr, ly.d_ed_svh, base.d_topk_ids, d_moe_y8, 512, 2048, ly.d_ek);
                else                  q4_moe8_ptr_mma_kernel<3, false><<<dim3(2048/128, 1, 8), 256, 0, stream>>>(d_moe_xrot8, ly.d_ed_tr, ly.d_ed_svh, base.d_topk_ids, d_moe_y8, 512, 2048, ly.d_ek);
            }
        });
        float t_sh = time_ms([&]() {
            for (int i = 0; i < 40; ++i) {
                const auto& ly = L[i];
                q4_pair_rot_in_opt_gate_kernel<<<dim3(2048/128, 3), 32, 0, stream>>>(base.d_h, ly.sh_g.suh, ly.sh_u.suh, base.d_xrot, base.d_xrot + 2048, 2048, ly.sh_gate, base.d_sh_gate);
                if (ly.sh_g.w16 == 112) exl3_pair_splitk_mma_kernel<7, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.sh_g.trellis, base.d_xrot + 2048, ly.sh_u.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
                else                    exl3_pair_splitk_mma_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(base.d_xrot, ly.sh_g.trellis, base.d_xrot + 2048, ly.sh_u.trellis, d_splitk_buf, d_splitk_buf + 4096, 2048, 512, 8);
                q4_sh_reduce_swiglu_rot_in_kernel<<<4, 32, 0, stream>>>(d_splitk_buf, ly.sh_g.svh, d_splitk_buf + 4096, ly.sh_u.svh, ly.sh_d.suh, base.d_xrot, 8);
                if (ly.sh_d.w16 == 112) exl3_gemv_mma_f16svh_kernel<7, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(base.d_xrot, ly.sh_d.trellis, nullptr, d_splitk_buf, 512, 2048, 4);
                else                    exl3_gemv_mma_f16svh_kernel<8, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(base.d_xrot, ly.sh_d.trellis, nullptr, d_splitk_buf, 512, 2048, 4);
                q4_sh_d_moe_reduce_gr_apply_kernel<<<16, 32, 0, stream>>>(d_splitk_buf, ly.sh_d.svh, base.d_sh_gate, d_moe_y8, base.d_topk_w, base.d_post, base.d_X, 4);
            }
        });
        float t_lm = time_ms([&]() {
            run_exl3(lm_head, base.d_h, base.d_logits, 2048, 248320, 1);
            q4_argmax_block_kernel<<<256, 256, 0, stream>>>(base.d_logits, d_am_val, d_am_idx, 248320);
            q4_argmax_final_kernel<<<1, 1, 0, stream>>>(d_am_val, d_am_idx, d_best_id, 256);
        });
        float t_graph = time_ms([&]() {
            cudaGraphLaunch(ex_decode, stream);
        }, 20);
        float t_ver5 = has_mtp ? time_ms([&]() {
            cudaGraphLaunch(ex_verify5, stream);
        }, 10) : 0.0f;
        float t_round3 = (has_mtp && ex_round3) ? time_ms([&]() {
            cudaGraphLaunch(ex_round3, stream);
        }, 10) : 0.0f;
        float t_mtp = has_mtp ? time_ms([&]() {
            cudaGraphLaunch(ex_mtp_step, stream);
        }, 20) : 0.0f;
        float t_p32_pos0 = (has_mtp && ex_prefill8) ? time_ms([&]() {
            cudaGraphLaunch(ex_prefill8, stream);
        }, 10) : 0.0f;

        // Detailed M=32 prefill component breakdown
        float p_ple = 0, p_hc8 = 0, p_gdn_p = 0, p_gdn_s = 0, p_qsa_p = 0, p_qsa_a0 = 0, p_qsa_a20k = 0, p_moe = 0, p_sh = 0;
        float v_hc8 = 0, v_gdn = 0, v_qsa = 0, v_sh = 0, v_lm = 0, v_snap = 0;
        if (has_mtp) {
            p_ple = time_ms([&]() {
                const auto& ly = L[1];
                q4_f16_gemm_mma_m64_kernel<4, 8><<<dim3(8192 / 64, 1), 128, 0, stream>>>(ly.ple_key_proj, d_ple_m, d_qkv_m, 8192, 2048);
                q4_f16_gemm_mma_m64_kernel<2, 8><<<dim3(2048 / 32, 1), 64,  0, stream>>>(ly.ple_val_proj, d_ple_m, d_h_m,   2048, 2048);
                q4_grouped_rmsnorm_m_kernel<false, true, M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_X_m,   ly.ple_norm_q, d_Xn_m,  1e-6f);
                q4_grouped_rmsnorm_m_kernel<false, true, M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_qkv_m, ly.ple_norm_k, d_qkv_m, 1e-6f);
                q4_ple_gate_m_kernel<M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_Xn_m, d_qkv_m, d_h_m, d_Xn_m);
                q4_grouped_rmsnorm_m_kernel<false, true, M_PRE><<<dim3(4, M_PRE), 256, 0, stream>>>(d_Xn_m,  ly.ple_norm_conv, d_ple_nc_m, 1e-6f);
                q4_ple_dilated_conv_add_m_kernel<M_PRE><<<8192 / 256, 256, 0, stream>>>(d_X_m, d_Xn_m, d_ple_nc_m, base.d_ple_conv, ly.ple_conv1d);
            }, 5);
            p_hc8 = time_ms([&]() {
                for (int i = 0; i < 40; ++i) { run_gr_m64(L[i].attn_hc); run_gr_m64(L[i].mlp_hc); }
            }, 5);
            p_gdn_p = time_ms([&]() {
                for (int i = 0; i < 40; ++i) if (!L[i].is_qsa) {
                    const auto& ly = L[i];
                    run_exl3_m64(ly.gdn_qkv, d_h_m, d_qkv_m, 2048, 8192, 1);
                    run_exl3_m64(ly.gdn_z, d_h_m, d_z_m, 2048, 4096, 2);
                    q4_gdn_ab_gates_fused_m_kernel<M_PRE><<<dim3(32, M_PRE), 128, 0, stream>>>(ly.gdn_a, ly.gdn_b, d_h_m, ly.gdn_A_log, ly.gdn_dt_bias, d_glog_m, d_beta_m, nullptr, nullptr);
                    run_exl3_m64(ly.gdn_o, d_attn_y_m, nullptr, 4096, 2048, 4, d_X_m, d_post_m);
                }
            }, 5);
            p_gdn_s = time_ms([&]() {
                for (int i = 0; i < 40; ++i) if (!L[i].is_qsa) {
                    const auto& ly = L[i];
                    q4_gdn_conv1d_silu_m_kernel<M_PRE><<<8192 / 256, 256, 0, stream>>>(base.d_gdn_conv + (size_t)ly.gdn_i * 8192 * 4, ly.gdn_conv, d_qkv_m, nullptr, nullptr);
                    q4_gdn_step_m64_strided_kernel<<<dim3(16, 32), 128, 0, stream>>>(base.d_gdn_S + (size_t)ly.gdn_i * 32 * 128 * 128, d_qkv_m, d_glog_m, d_beta_m, d_attn_y_m);
                    q4_gdn_gated_rmsnorm_rot_in_m_kernel<M_PRE><<<dim3(32, M_PRE), 32, 0, stream>>>(d_attn_y_m, d_z_m, ly.gdn_norm, ly.gdn_o.suh, d_xrot_m, 1e-6f);
                }
            }, 5);
            p_qsa_p = time_ms([&]() {
                for (int i = 0; i < 40; ++i) if (L[i].is_qsa) {
                    const auto& ly = L[i];
                    run_exl3_m64(ly.qsa_q, d_h_m, d_qkv_m, 2048, 8192, 1);
                    q4_pair_rot_in_m_opt_gate_kernel<M_PRE><<<dim3(2048 / 128, 2 * M_PRE), 32, 0, stream>>>(d_h_m, ly.qsa_k.suh, ly.qsa_v.suh, d_xrot_m2, d_xrot_m2 + (size_t)M_PRE * 2048, 2048);
                    if (ly.qsa_k.w16 == 112) exl3_pair_splitk_mma_m64_kernel<7, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                    else                     exl3_pair_splitk_mma_m64_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                    q4_pair_splitk_reduce_m_kernel<M_PRE><<<dim3(4, 2 * M_PRE), 32, 0, stream>>>(d_splitk_m2, ly.qsa_k.svh, d_z_m, d_splitk_m2 + 8 * M_PRE * 512, ly.qsa_v.svh, d_z_m + M_PRE * 512, 512, 8);
                    run_exl3_m64(ly.qsa_idx_qk, d_h_m, kv128.d_idx_qk_m, 2048, 640, 8, nullptr, nullptr, stream, d_xrot_m2, d_splitk_m2);
                    run_exl3_m64(ly.qsa_o, d_attn_y_m, nullptr, 4096, 2048, 4, d_X_m, d_post_m);
                }
            }, 5);
            auto run_qsa_a = [&](int pos_val) {
                cudaMemcpy(d_pos, &pos_val, 4, cudaMemcpyHostToDevice);
                return time_ms([&]() {
                    for (int i = 0; i < 40; ++i) if (L[i].is_qsa) {
                        const auto& ly = L[i];
                        size_t qi = (size_t)ly.qsa_i;
                        int max_blks = (kv128.max_seq + kIdxCompRatio - 1) / kIdxCompRatio;
                        uint32_t* hkq = kv128.d_hot_kq + qi * kv128.hot_len * 2 * 32;
                        half*     hks = kv128.d_hot_ks + qi * kv128.hot_len * 2 * 8;
                        uint32_t* hvq = kv128.d_hot_vq + qi * kv128.hot_len * 2 * 32;
                        half*     hvs = kv128.d_hot_vs + qi * kv128.hot_len * 2 * 8;
                        uint32_t* rkq = kv128.d_ram_kq ? (kv128.d_ram_kq + qi * kv128.max_seq * 2 * 32) : nullptr;
                        half*     rks = kv128.d_ram_ks ? (kv128.d_ram_ks + qi * kv128.max_seq * 2 * 8) : nullptr;
                        uint32_t* rvq = kv128.d_ram_vq ? (kv128.d_ram_vq + qi * kv128.max_seq * 2 * 32) : nullptr;
                        half*     rvs = kv128.d_ram_vs ? (kv128.d_ram_vs + qi * kv128.max_seq * 2 * 8) : nullptr;
                        int8_t*   ikq = kv128.d_idx_kq + qi * max_blks * 128;
                        half*     iks = kv128.d_idx_ks + qi * max_blks;
                        q4_qsa_idx_prep_m_kernel<M_PRE><<<dim3(5, M_PRE), 32, 0, stream>>>(kv128.d_idx_qk_m, ly.qsa_idx_qln, ly.qsa_idx_kln, ikq, iks, d_pos, 1e-6f);
                        q4_qsa_idx_score_m_kernel<kRouteGroups, kRouteSpan><<<dim3(70, kRouteGroups), 256, 0, stream>>>(kv128.d_idx_qk_m, ikq, iks, kv128.d_blk_sc, d_pos, max_blks);
                        q4_qsa_idx_select_top_m_kernel<kRouteGroups, kRouteSpan><<<kRouteGroups, 256, 0, stream>>>(kv128.d_blk_sc, kv128.d_sel_blk, d_pos, max_blks);
                        if (rkq) q4_gather_sparse_kv_stage_kernel<M_PRE, kHotKvLen, kHotKvMask><<<dim3(kIdxTopBlocks, 2, kRouteGroups), 128, 0, stream>>>(hkq, hks, hvq, hvs, rkq, rks, rvq, rvs, kv128.d_sel_blk, kv128.d_stage_kq, kv128.d_stage_ks, kv128.d_stage_vq, kv128.d_stage_vs, kv128.d_stage_tok, d_pos);
                        q4_qsa_prep_qkv_q4_m_kernel<M_PRE, kHotKvMask><<<dim3(18, M_PRE), 32, 0, stream>>>(d_qkv_m, d_z_m, d_z_m + M_PRE * 512, ly.qsa_q_norm, ly.qsa_k_norm, d_q_qsa_m, d_gate_qsa_m, hkq, hks, hvq, hvs, rkq, rks, rvq, rvs, d_pos, 1e-6f);
                        q4_qsa_attn_q4_tc_prefill64_kernel<kHotKvLen, kHotKvMask><<<dim3(2 * kPrefillKvSplits, 8), 512, 0, stream>>>(d_q_qsa_m, hkq, hks, hvq, hvs, kv128.d_stage_kq, kv128.d_stage_ks, kv128.d_stage_vq, kv128.d_stage_vs, kv128.d_stage_tok, kv128.d_part_o, kv128.d_part_ml, d_pos, kv128.d_sel_blk);
                        q4_qsa_attn_q8_128k_reduce_m_kernel<M_PRE, kPrefillKvSplits><<<dim3(16, M_PRE), 32, 0, stream>>>(kv128.d_part_o, kv128.d_part_ml, d_gate_qsa_m, ly.qsa_o.suh, d_xrot_m, nullptr);
                    }
                }, 5);
            };
            p_qsa_a0   = run_qsa_a(1024);
            p_qsa_a20k = run_qsa_a(20000);
            int zero = 0; cudaMemcpy(d_pos, &zero, 4, cudaMemcpyHostToDevice);

            p_moe = time_ms([&]() {
                for (int i = 0; i < 40; ++i) {
                    const auto& ly = L[i];
                    q4_f16_gemm_mma_m64_kernel<1, 2><<<dim3(256 / 16, 4), 32, 0, stream>>>(ly.mlp_gate, d_h_m, d_rtr_m, 256, 2048);
                    q4_router_topk_dedup_m64_kernel<<<1, 1024, 0, stream>>>(d_rtr_m, d_topk_ids_m, d_topk_w_m, d_u_eid, d_u_cnt, d_u_flat, d_n_unique);
                    if (d_ecnt) q4_expert_count_kernel<<<1, 512, 0, stream>>>(d_topk_ids_m, d_topk_w_m, 64, i, d_ecnt, d_ewsum);
                    q4_moe16_gu_rot_in_m_kernel<M_PRE><<<dim3(2048 / 128, 16 * M_PRE), 32, 0, stream>>>(d_h_m, ly.d_eg_suh, ly.d_eu_suh, d_topk_ids_m, d_moe_xrot_m);
                    if (ly.exp_w16 == 56) q4_moe16_gu_dedup_mma_m64_kernel<3, true ><<<dim3(512/128, 1, 2 * kMaxMoeChunks), 256, 0, stream>>>(d_moe_xrot_m, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_g_m, d_moe_u_m, ly.d_ek);
                    else                  q4_moe16_gu_dedup_mma_m64_kernel<3, false><<<dim3(512/128, 1, 2 * kMaxMoeChunks), 256, 0, stream>>>(d_moe_xrot_m, ly.d_eg_tr, ly.d_eg_svh, ly.d_eu_tr, ly.d_eu_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_g_m, d_moe_u_m, ly.d_ek);
                    q4_moe8_swiglu_rot_in_m_kernel<M_PRE><<<dim3(512 / 128, 8 * M_PRE), 32, 0, stream>>>(d_moe_g_m, d_moe_u_m, ly.d_ed_suh, d_topk_ids_m, d_moe_xrot_m);
                    if (ly.exp_w16 == 56) q4_moe8_down_dedup_mma_m64_kernel<3, true ><<<dim3(2048/128, 1, kMaxMoeChunks), 256, 0, stream>>>(d_moe_xrot_m, ly.d_ed_tr, ly.d_ed_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_y_m, ly.d_ek);
                    else                  q4_moe8_down_dedup_mma_m64_kernel<3, false><<<dim3(2048/128, 1, kMaxMoeChunks), 256, 0, stream>>>(d_moe_xrot_m, ly.d_ed_tr, ly.d_ed_svh, d_u_eid, d_u_cnt, d_u_flat, d_n_unique, d_moe_y_m, ly.d_ek);
                }
            }, 5);
            p_sh = time_ms([&]() {
                for (int i = 0; i < 40; ++i) {
                    const auto& ly = L[i];
                    q4_pair_rot_in_m_opt_gate_kernel<M_PRE><<<dim3(2048 / 128, 2 * M_PRE + 1), 32, 0, stream>>>(d_h_m, ly.sh_g.suh, ly.sh_u.suh, d_xrot_m2, d_xrot_m2 + (size_t)M_PRE * 2048, 2048, ly.sh_gate, d_sh_gate_m);
                    if (ly.sh_g.w16 == 112) exl3_pair_splitk_mma_m64_kernel<7, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                    else                    exl3_pair_splitk_mma_m64_kernel<8, 2><<<dim3(4, 8, 2), 256, 0, stream>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_PRE * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_PRE * 512, 2048, 512, 8);
                    q4_sh_reduce_swiglu_rot_in_m_kernel<M_PRE><<<dim3(4, M_PRE), 32, 0, stream>>>(d_splitk_m2, ly.sh_g.svh, d_splitk_m2 + 8 * M_PRE * 512, ly.sh_u.svh, ly.sh_d.suh, d_xrot_m2, 8);
                    if (ly.sh_d.w16 == 112) exl3_gemm_mma_m64_f16svh_kernel<7, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
                    else                    exl3_gemm_mma_m64_f16svh_kernel<8, 2, false, false><<<dim3(16, 4), 256, 0, stream>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
                    q4_sh_d_moe_reduce_gr_apply_m_kernel<M_PRE><<<dim3(16, M_PRE), 32, 0, stream>>>(d_splitk_m2, ly.sh_d.svh, d_sh_gate_m, d_moe_y_m, d_topk_w_m, d_post_m, d_X_m, 4);
                }
            }, 5);

            // M=3 verify component breakdown
            v_snap = time_ms([&]() {
                cudaMemcpyAsync(d_gdn_S_bak, base.d_gdn_S, (size_t)30 * 32 * 128 * 128 * 4, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(d_gdn_conv_bak, base.d_gdn_conv, (size_t)30 * 8192 * 4 * 4, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(d_ple_conv_bak, base.d_ple_conv, (size_t)8192 * 10 * 4, cudaMemcpyDeviceToDevice, stream);
            }, 10);
            v_hc8 = time_ms([&]() {
                for (int i = 0; i < 40; ++i) { run_gr_m<M_VER>(L[i].attn_hc); run_gr_m<M_VER>(L[i].mlp_hc); }
                run_gr_m<M_VER>(final_hc);
            }, 10);
            v_gdn = time_ms([&]() {
                for (int i = 0; i < 40; ++i) if (!L[i].is_qsa) {
                    const auto& ly = L[i];
                    run_exl3_m<M_VER>(ly.gdn_qkv, d_h_m, d_qkv_m, 2048, 8192, 4);
                    q4_gdn_conv1d_silu_m_kernel<M_VER><<<8192 / 256, 256, 0, stream>>>(base.d_gdn_conv + (size_t)ly.gdn_i * 8192 * 4, ly.gdn_conv, d_qkv_m, d_rep_raw_qkv, d_rep_qkv);
                    run_exl3_m<M_VER>(ly.gdn_z, d_h_m, d_z_m, 2048, 4096, 8);
                    q4_gdn_ab_gates_fused_m_kernel<M_VER><<<dim3(32, M_VER), 128, 0, stream>>>(ly.gdn_a, ly.gdn_b, d_h_m, ly.gdn_A_log, ly.gdn_dt_bias, d_glog_m, d_beta_m, d_rep_gl, d_rep_bt);
                    q4_gdn_step_m_strided_kernel<M_VER><<<dim3(16, 32), 128, 0, stream>>>(base.d_gdn_S + (size_t)ly.gdn_i * 32 * 128 * 128, d_qkv_m, d_glog_m, d_beta_m, d_attn_y_m);
                    q4_gdn_gated_rmsnorm_rot_in_m_kernel<M_VER><<<dim3(32, M_VER), 32, 0, stream>>>(d_attn_y_m, d_z_m, ly.gdn_norm, ly.gdn_o.suh, d_xrot_m, 1e-6f);
                    run_exl3_m<M_VER>(ly.gdn_o, nullptr, nullptr, 4096, 2048, 16, d_X_m, d_post_m, stream, d_xrot_m, d_splitk_m, true);
                }
            }, 10);
            v_qsa = time_ms([&]() {
                for (int i = 0; i < 40; ++i) if (L[i].is_qsa) {
                    const auto& ly = L[i];
                    run_exl3_m<M_VER>(ly.qsa_q, d_h_m, d_qkv_m, 2048, 8192, 1);
                    q4_pair_rot_in_m_opt_gate_kernel<M_VER><<<dim3(2048 / 128, 2 * M_VER), 32, 0, stream>>>(d_h_m, ly.qsa_k.suh, ly.qsa_v.suh, d_xrot_m2, d_xrot_m2 + (size_t)M_VER * 2048, 2048);
                    if (ly.qsa_k.w16 == 112) exl3_pair_splitk_mma_m_kernel<7, 2, M_VER><<<dim3(4, 8, 2), 256, 0, stream>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_VER * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_VER * 512, 2048, 512, 8);
                    else                     exl3_pair_splitk_mma_m_kernel<8, 2, M_VER><<<dim3(4, 8, 2), 256, 0, stream>>>(d_xrot_m2, ly.qsa_k.trellis, d_xrot_m2 + (size_t)M_VER * 2048, ly.qsa_v.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_VER * 512, 2048, 512, 8);
                    q4_pair_splitk_reduce_m_kernel<M_VER><<<dim3(4, 2 * M_VER), 32, 0, stream>>>(d_splitk_m2, ly.qsa_k.svh, d_z_m, d_splitk_m2 + 8 * M_VER * 512, ly.qsa_v.svh, d_z_m + M_VER * 512, 512, 8);
                    run_exl3_m<M_VER>(ly.qsa_idx_qk, d_h_m, kv128.d_idx_qk_m, 2048, 640, 8, nullptr, nullptr, stream, d_xrot_m2, d_splitk_m2);
                    run_exl3_m<M_VER>(ly.qsa_o, nullptr, nullptr, 4096, 2048, 4, d_X_m, d_post_m, stream, d_xrot_m, d_splitk_m, true);
                }
            }, 10);
            v_lm = time_ms([&]() {
                run_exl3_m<M_VER>(lm_head, d_h_m, d_logits_m, 2048, 248320, 1);
                q4_argmax_m_block_kernel<<<dim3(256, M_VER), 256, 0, stream>>>(d_logits_m, d_am_val_m, d_am_idx_m, 248320);
                q4_argmax_m_final_kernel<<<M_VER, 1, 0, stream>>>(d_am_val_m, d_am_idx_m, d_best_ids_m, 256);
            }, 10);
            v_sh = time_ms([&]() {
                for (int i = 0; i < 40; ++i) {
                    const auto& ly = L[i];
                    q4_pair_rot_in_m_opt_gate_kernel<M_VER><<<dim3(2048 / 128, 2 * M_VER + 1), 32, 0, stream>>>(d_h_m, ly.sh_g.suh, ly.sh_u.suh, d_xrot_m2, d_xrot_m2 + (size_t)M_VER * 2048, 2048, ly.sh_gate, d_sh_gate_m);
                    if (ly.sh_g.w16 == 112) exl3_pair_splitk_mma_m_kernel<7, 2, M_VER><<<dim3(4, 8, 2), 256, 0, stream>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_VER * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_VER * 512, 2048, 512, 8);
                    else                    exl3_pair_splitk_mma_m_kernel<8, 2, M_VER><<<dim3(4, 8, 2), 256, 0, stream>>>(d_xrot_m2, ly.sh_g.trellis, d_xrot_m2 + (size_t)M_VER * 2048, ly.sh_u.trellis, d_splitk_m2, d_splitk_m2 + 8 * M_VER * 512, 2048, 512, 8);
                    q4_sh_reduce_swiglu_rot_in_m_kernel<M_VER><<<dim3(4, M_VER), 32, 0, stream>>>(d_splitk_m2, ly.sh_g.svh, d_splitk_m2 + 8 * M_VER * 512, ly.sh_u.svh, ly.sh_d.suh, d_xrot_m2, 8);
                    if (ly.sh_d.w16 == 112) exl3_gemv_mma_m_f16svh_kernel<7, 2, false, M_VER, false><<<dim3(16, 4), 256, 0, stream>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
                    else                    exl3_gemv_mma_m_f16svh_kernel<8, 2, false, M_VER, false><<<dim3(16, 4), 256, 0, stream>>>(d_xrot_m2, ly.sh_d.trellis, nullptr, d_splitk_m2, 512, 2048, 4);
                    q4_sh_d_moe_reduce_gr_apply_m_kernel<M_VER><<<dim3(16, M_VER), 32, 0, stream>>>(d_splitk_m2, ly.sh_d.svh, d_sh_gate_m, d_moe_y_m, d_topk_w_m, d_post_m, d_X_m, 4);
                }
            }, 10);
        }
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::printf("PROFILE hc8=%.2fms gdn=%.2fms qsa=%.2fms moe=%.2fms shared=%.2fms lm=%.2fms graph1=%.2fms (%.1f tok/s) ver3=%.2fms round3=%.2fms mtp1=%.2fms p32=%.2fms free_vram=%.2fGiB | P32[ple=%.2f hc8=%.2f gdn_p=%.2f gdn_s=%.2f qsa_p=%.2f qsa_a0=%.2f qsa_a20k=%.2f moe0=%.2f sh=%.2f] | V3[snap=%.2f hc8=%.2f gdn=%.2f qsa=%.2f sh=%.2f lm=%.2f]\n",
                    t_hc8, t_gdn, t_qsa, t_moe, t_sh, t_lm,
                    t_graph, 1000.0f / (t_graph + 1e-6f),
                    t_ver5, t_round3, t_mtp, t_p32_pos0,
                    free_b / (double)(1ULL << 30),
                    p_ple, p_hc8, p_gdn_p, p_gdn_s, p_qsa_p, p_qsa_a0, p_qsa_a20k, p_moe, p_sh,
                    v_snap, v_hc8, v_gdn, v_qsa, v_sh, v_lm);
        std::fflush(stdout);
    }

    // Helper: get BF16 embedding row (uses pending_img_embs when tok_id == 248056 <|image_pad|>!)
    inline const uint16_t* get_emb_row(int32_t tok_id, size_t& img_cursor) const {
        if (tok_id == 248056 && (img_cursor + 1) * 2048 <= pending_img_embs.size()) {
            return pending_img_embs.data() + (img_cursor++) * 2048;
        }
        return embd_host + (size_t)tok_id * 2048;
    }

    int32_t step_token(int32_t tok_id, bool need_next, const uint16_t* custom_emb_row = nullptr) {
        const uint16_t* row = custom_emb_row ? custom_emb_row : (embd_host + (size_t)tok_id * 2048);
        cudaMemcpyAsync(base.d_emb_bf16, row, 2048 * 2, cudaMemcpyHostToDevice, stream);

        // Use non-pinned stack staging for prefill (or sync copy) so async prefill never races on h_ple_pinned!
        if (need_next) {
            base.ple_table.lookup(base.hist_t2, base.hist_t1, (int64_t)tok_id, h_ple_pinned);
            cudaMemcpyAsync(base.d_ple_emb, h_ple_pinned, 2048 * 4, cudaMemcpyHostToDevice, stream);
        } else {
            float ple_tmp[2048];
            base.ple_table.lookup(base.hist_t2, base.hist_t1, (int64_t)tok_id, ple_tmp);
            cudaMemcpyAsync(base.d_ple_emb, ple_tmp, 2048 * 4, cudaMemcpyHostToDevice, stream);
        }
        if (tok_id == base.ple_table.eos_token_id) base.hist_t2 = base.hist_t1 = base.ple_table.eos_token_id;
        else { base.hist_t2 = base.hist_t1; base.hist_t1 = tok_id; }

        // ONE SINGLE CUDA GRAPH LAUNCH FOR ALL 40 LAYERS!
        cudaGraphLaunch(need_next ? ex_decode : ex_prefill, stream);
        ++base.pos;
        if (!need_next) return -1;

        int32_t best = 0;
        cudaMemcpyAsync(&best, d_best_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        return best;
    }

    // A warm-up never consumes a prediction. Save only K/V from the verified
    // hidden row and the next embedding, without running attention, MoE or head.
    void warm_kv(const float* hidden, const uint16_t* next, cudaMemcpyKind kind) {
        cudaMemcpyAsync(d_mtp_X, hidden, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(base.d_emb_bf16, next, 2048 * sizeof(uint16_t), kind, stream);
        cudaGraphLaunch(ex_mtp_kv, stream);
        ++mtp_pos;
    }

    void commit_full_round() {
        // The drafts populated P-1 and P. A three-token commit resumes at P+2,
        // so complete P+1 from verified X[1] and the accepted token at P+2.
        warm_kv(d_X_m + 8192, d_emb_m + 2 * 2048, cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(base.d_X, d_X_m + 2 * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }

    // Fast batched M_VER prefill chunk (supports image_pad embeddings!)
    int32_t prefill_mver(const int32_t toks[M_VER], const int32_t next_toks_for_mtp[M_VER], int n_mtp_warm, size_t& img_cursor) {
        int64_t t2 = base.hist_t2, t1 = base.hist_t1;
        const uint16_t* rows[M_VER];
        for (int m = 0; m < M_VER; ++m) {
            rows[m] = get_emb_row(toks[m], img_cursor);
            std::memcpy(h_emb_m_pin + (size_t)m * 2048, rows[m], 2048 * 2);
            base.ple_table.lookup(t2, t1, (int64_t)toks[m], h_ple_m_pin + (size_t)m * 2048);
            if (toks[m] == base.ple_table.eos_token_id) t2 = t1 = base.ple_table.eos_token_id;
            else { t2 = t1; t1 = toks[m]; }
        }
        base.hist_t2 = t2; base.hist_t1 = t1;
        cudaMemcpyAsync(d_emb_m, h_emb_m_pin, M_VER * 2048 * 2, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ple_m, h_ple_m_pin, M_VER * 2048 * 4, cudaMemcpyHostToDevice, stream);
        const bool final = n_mtp_warm < M_VER;
        cudaGraphLaunch(final ? ex_verify5 : ex_tail, stream);
        if (final) cudaMemcpyAsync(h_best_m_pin, d_best_ids_m, M_VER * 4, cudaMemcpyDeviceToHost, stream);
        int pos0 = base.pos;
        base.pos += M_VER;
        cudaMemcpyAsync(d_pos, &base.pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(base.d_X, d_X_m + (size_t)(M_VER - 1) * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        mtp_pos = pos0;
        cudaMemcpyAsync(d_mtp_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        for (int m = 0; m < n_mtp_warm; ++m) {
            size_t peek = img_cursor;
            const uint16_t* next = m + 1 < M_VER ? rows[m + 1] : get_emb_row(next_toks_for_mtp[m], peek);
            warm_kv(d_X_m + (size_t)m * 8192, next, cudaMemcpyHostToDevice);
        }
        cudaStreamSynchronize(stream);
        return final ? h_best_m_pin[M_VER - 1] : -1;
    }

    void queue_candidates(const float* logits, int rows, int top_k) {
        if (top_k <= 0 || top_k > 32) {
            // Unbounded nucleus or explicitly wide K: never silently cap it to 32.
            wide_logits.resize(rows * kVocab);
            wide_order.resize(kVocab);
            cudaMemcpyAsync(wide_logits.data(), logits, wide_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
            return;
        }
        q4_top32_tiles<<<dim3(kSampleTiles, rows), 256, 0, stream>>>(logits, d_tile_val, d_tile_id);
        q4_top32_merge<<<rows, 256, 0, stream>>>(d_tile_val, d_tile_id, d_top_val_m, d_top_idx_m);
        cudaMemcpyAsync(h_top_val_pin, d_top_val_m, rows * 32 * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_top_idx_pin, d_top_idx_m, rows * 32 * sizeof(int), cudaMemcpyDeviceToHost, stream);
    }

    int sample_row(int row, float temp, float top_p, int top_k) {
        int k = top_k > 0 ? std::min(top_k, kVocab) : kVocab;
        const bool wide = k > 32;
        float* values = wide ? wide_logits.data() + row * kVocab : h_top_val_pin + row * 32;
        int* ids = wide ? wide_order.data() : h_top_idx_pin + row * 32;
        if (wide) {
            std::iota(ids, ids + kVocab, 0);
            auto higher = [&](int a, int b) {
                return values[a] == values[b] ? a < b : values[a] > values[b];
            };
            if (k == kVocab) std::sort(ids, ids + k, higher);
            else std::partial_sort(ids, ids + k, ids + kVocab, higher);
        }
        if (k == 1 || temp <= 1e-4f) return ids[0];
        auto value = [&](int i) -> float& { return values[wide ? ids[i] : i]; };
        const float mx = value(0);
        double total = 0;
        for (int i = 0; i < k; ++i) {
            value(i) = std::exp((value(i) - mx) / temp);
            total += value(i);
        }
        double mass = 0;
        int keep = 0;
        do { mass += value(keep++); } while (keep < k && mass < top_p * total);
        double draw = std::uniform_real_distribution<double>(0, mass)(rng);
        for (int i = 0; i < keep; ++i) if ((draw -= value(i)) < 0) return ids[i];
        return ids[keep - 1];
    }

    // SINGLE-SYNC HIGH-OCCUPANCY M=3 SPECULATIVE ROUND (async backup || 2 MTP drafts + 256-blk split-K verify3!)
    // Supports exact lossless speculative rejection sampling with temperature, top_p, top_k, rep_pen, pres_pen!
    int spec_round_m3(
        int32_t tok0, float temp, float top_p, int top_k, float rep_pen, float pres_pen,
        int generated, int remaining,
        int32_t out_accepted[M_VER], int32_t& out_next_tok)
    {
        const int pos_start = base.pos;
        const int64_t h2_0 = base.hist_t2, h1_0 = base.hist_t1;
        int64_t hist_pair[2] = {h2_0, h1_0};
        const bool penalize = pres_pen != 0 || rep_pen != 1;
        const bool sample = (temp > 1e-4f && top_k != 1) || penalize;
        const int k = temp > 1e-4f ? top_k : 1;

        cudaMemcpyAsync(d_round_toks, &tok0, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ple_hist, hist_pair, 2 * sizeof(int64_t), cudaMemcpyHostToDevice, stream);

        cudaGraphLaunch(ex_round3, stream);
        cudaMemcpyAsync(h_round_toks_pin, d_round_toks, M_VER * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        if (penalize)
            q4_penalize<<<dim3((kVocab + 255) / 256, M_VER), 256, 0, stream>>>(d_logits_m, d_last, d_round_toks, generated, rep_pen, pres_pen);
        const int needed = std::min(M_VER, remaining - 1);
        if (sample) queue_candidates(d_logits_m, needed, k);
        else cudaMemcpyAsync(h_best_m_pin, d_best_ids_m, M_VER * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        int32_t toks[M_VER];
        for (int m = 0; m < M_VER; ++m) toks[m] = h_round_toks_pin[m];
        out_accepted[0] = toks[0];
        int n_acc = 1;

        // The drafter is greedy (a point mass). Drawing once from the target
        // and accepting iff equal is exactly rejection sampling for that draft.
        for (int m = 0; m < needed; ++m) {
            out_next_tok = sample ? sample_row(m, temp, top_p, k) : h_best_m_pin[m];
            if (m + 1 == M_VER || out_next_tok != toks[m + 1]) break;
            out_accepted[n_acc++] = out_next_tok;
            if (out_next_tok == 248044 || out_next_tok == 248046) break;
        }
        if (penalize) q4_commit_history<<<1, 1, 0, stream>>>(d_last, d_round_toks, generated, n_acc);

        if      (n_acc == 1) cudaGraphLaunch(ex_rb1, stream);
        else if (n_acc == 2) cudaGraphLaunch(ex_rb2, stream);
        else                 commit_full_round();

        base.pos = pos_start + n_acc;
        cudaMemcpyAsync(d_pos, &base.pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        int64_t t2 = h2_0, t1 = h1_0;
        for (int m = 0; m < n_acc; ++m) {
            if (out_accepted[m] == base.ple_table.eos_token_id) t2 = t1 = base.ple_table.eos_token_id;
            else { t2 = t1; t1 = out_accepted[m]; }
        }
        base.hist_t2 = t2; base.hist_t1 = t1;
        return n_acc;
    }

    // Zero-sync 2-step MTP draft in ONE CUDA Graph launch!
    void mtp_draft2(int32_t tok0, int32_t& d1, int32_t& d2) {
        cudaMemcpyAsync(base.d_emb_bf16, embd_host + (size_t)tok0 * 2048, 2048 * 2, cudaMemcpyHostToDevice, stream);
        cudaGraphLaunch(ex_mtp2, stream);
        cudaMemcpyAsync(h_draft_ids_pin, d_draft_ids, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        d1 = h_draft_ids_pin[0];
        d2 = h_draft_ids_pin[1];
    }

    // Verify M_VER tokens [toks[0..M_VER-1]] in ONE single CUDA-graphed target pass + pre-captured rollback!
    int verify_m5(const int32_t toks[M_VER], int32_t pred[M_VER]) {
        const int pos_start = base.pos;
        const int64_t h2_0 = base.hist_t2, h1_0 = base.hist_t1;

        // 1. Stage M_VER embeddings & RAM PLE rows (snapshots are INSIDE ex_verify5!)
        int64_t t2 = h2_0, t1 = h1_0;
        for (int m = 0; m < M_VER; ++m) {
            std::memcpy(h_emb_m_pin + (size_t)m * 2048, embd_host + (size_t)toks[m] * 2048, 2048 * 2);
            base.ple_table.lookup(t2, t1, (int64_t)toks[m], h_ple_m_pin + (size_t)m * 2048);
            if (toks[m] == base.ple_table.eos_token_id) t2 = t1 = base.ple_table.eos_token_id;
            else { t2 = t1; t1 = toks[m]; }
        }
        cudaMemcpyAsync(d_emb_m, h_emb_m_pin, (size_t)M_VER * 2048 * 2, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_ple_m, h_ple_m_pin, (size_t)M_VER * 2048 * 4, cudaMemcpyHostToDevice, stream);

        // 2. ONE SINGLE CUDA GRAPH LAUNCH FOR ALL 40 LAYERS x 3 TOKENS!
        cudaGraphLaunch(ex_verify5, stream);
        cudaMemcpyAsync(h_best_m_pin, d_best_ids_m, (size_t)M_VER * 4, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        for (int m = 0; m < M_VER; ++m) pred[m] = h_best_m_pin[m];

        // 3. Exact greedy acceptance check
        int n_acc = 1;
        for (int m = 0; m < M_VER - 1; ++m) {
            if (pred[m] == toks[m + 1]) ++n_acc;
            else break;
        }

        // 4. Pre-captured rollback (or just copy last d_X_m if n_acc == 3!)
        if (n_acc == 1)      cudaGraphLaunch(ex_rb1, stream);
        else if (n_acc == 2) cudaGraphLaunch(ex_rb2, stream);
        else                 commit_full_round();

        // 5. Advance exact pos & PLE history by n_acc
        base.pos = pos_start + n_acc;
        cudaMemcpyAsync(d_pos, &base.pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        t2 = h2_0; t1 = h1_0;
        for (int m = 0; m < n_acc; ++m) {
            if (toks[m] == base.ple_table.eos_token_id) t2 = t1 = base.ple_table.eos_token_id;
            else { t2 = t1; t1 = toks[m]; }
        }
        base.hist_t2 = t2; base.hist_t1 = t1;
        return n_acc;
    }
};

} // namespace ember::qwen4

int main(int argc, char** argv) {
    std::string model_dir = (argc >= 2) ? argv[1] : "F:\\ember\\models\\Qwen4-35B-A3B-EXL3-3.05bpw";
    int max_ctx = (argc >= 3) ? std::atoi(argv[2]) : 8192;

    ember::qwen4::GraphedQwen4Runner runner;
    if (!runner.init(model_dir, max_ctx)) return 1;
    std::printf("READY\n");
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT") break;
        if (cmd == "IMG_RGB") {
            int H = 0, W = 0;
            std::string fpath;
            iss >> H >> W;
            std::getline(iss >> std::ws, fpath);
            std::vector<float> rgb((size_t)3 * H * W);
            std::ifstream rf(fpath, std::ios::binary);
            if (!rf || !rf.read(reinterpret_cast<char*>(rgb.data()), rgb.size() * sizeof(float))) {
                std::printf("IMG_ERR\n"); std::fflush(stdout); continue;
            }
            uint64_t hsh = 1469598103934665603ull ^ ((uint64_t)H << 32 | (uint32_t)W);
            {
                const uint8_t* b = reinterpret_cast<const uint8_t*>(rgb.data());
                size_t nb = rgb.size() * sizeof(float);
                for (size_t q = 0; q < nb; ++q) { hsh ^= b[q]; hsh *= 1099511628211ull; }
            }
            std::vector<uint16_t> embs;
            bool hit = false;
            for (size_t ci = 0; ci < runner.img_cache.size(); ++ci) {
                if (runner.img_cache[ci].first == hsh) {
                    embs = runner.img_cache[ci].second;
                    // Move to back (true LRU) so repeated multi-image histories never thrash!
                    if (ci + 1 < runner.img_cache.size()) {
                        auto entry = std::move(runner.img_cache[ci]);
                        runner.img_cache.erase(runner.img_cache.begin() + ci);
                        runner.img_cache.push_back(std::move(entry));
                    }
                    hit = true;
                    break;
                }
            }
            if (!hit) {
                if (!runner.vision.encode_image(runner.model_dir_str, rgb.data(), H, W, embs, runner.stream)) {
                    std::printf("IMG_ERR\n"); std::fflush(stdout); continue;
                }
                runner.img_cache.push_back({hsh, embs});
                if (runner.img_cache.size() > 128) runner.img_cache.erase(runner.img_cache.begin());
            }
            runner.pending_img_hashes.push_back(hsh);
            runner.pending_img_ntoks.push_back(embs.size() / 2048);
            size_t n_toks = embs.size() / 2048;
            runner.pending_img_embs.insert(runner.pending_img_embs.end(), embs.begin(), embs.end());
            runner.pending_img_grids.push_back({(H / 16) / 2, (W / 16) / 2});
            std::printf("IMG_OK %zu\n", n_toks);
            std::fflush(stdout);
            continue;
        }
        if (cmd == "IMG_CLEAR") {
            runner.pending_img_embs.clear();
            runner.pending_img_grids.clear();
            runner.pending_img_hashes.clear();
            runner.pending_img_ntoks.clear();
            std::printf("IMG_OK 0\n"); std::fflush(stdout); continue;
        }
        if (cmd == "PROFILE") {
            runner.reset();
            runner.profile_components();
            continue;
        }
        if (cmd == "TEST_MTP") {
            // Measure real mtp_blk40 1..4 step acceptance rate & draft latency on a prompt!
            std::vector<int32_t> prompt;
            int32_t id;
            while (iss >> id) prompt.push_back(id);
            runner.reset();
            int32_t next_tok = -1;
            for (size_t i = 0; i < prompt.size(); ++i) {
                next_tok = runner.step_token(prompt[i], i + 1 == prompt.size());
                // Also warm MTP KV cache during prefill at positions 0..prompt.size()-2
                if (runner.has_mtp && i + 1 < prompt.size()) {
                    runner.mtp_draft_step(prompt[i + 1], true, (int)i);
                }
            }
            int acc_at[4] = {0, 0, 0, 0};
            int n_steps = 40;
            double draft_ms_sum = 0.0;
            int draft_calls = 0;
            for (int s = 0; s < n_steps; ++s) {
                int pos0 = runner.base.pos - 1;
                // Draft 4 tokens autoregressively with MTP
                int32_t d[4];
                auto t0 = std::chrono::steady_clock::now();
                d[0] = runner.mtp_draft_step(next_tok, true, pos0);
                d[1] = runner.mtp_draft_step(d[0], false);
                d[2] = runner.mtp_draft_step(d[1], false);
                d[3] = runner.mtp_draft_step(d[2], false);
                auto t1 = std::chrono::steady_clock::now();
                draft_ms_sum += std::chrono::duration<double, std::milli>(t1 - t0).count();
                draft_calls += 4;

                // Compare against ground-truth target token (advance target 1 step)
                int32_t gt1 = runner.step_token(next_tok, true);
                if (d[0] == gt1) acc_at[0]++;
                // Restore MTP pos to pos0+1 for next iteration
                next_tok = gt1;
            }
            size_t fb = 0, tb = 0; cudaMemGetInfo(&fb, &tb);
            std::printf("MTP_TEST steps=%d top1_acc=%.1f%% (%d/%d) draft_ms=%.2fms/tok free_vram=%.2fGiB\n",
                        n_steps, 100.0 * acc_at[0] / n_steps, acc_at[0], n_steps,
                        draft_ms_sum / draft_calls, fb / (double)(1ULL << 30));
            std::fflush(stdout);
            continue;
        }
        if (cmd == "SCORE") {
            // SCORE <score_from> <out_path|-> <ref_path|-> ids...
            // Teacher-forced pass over ids. For every position p >= score_from (predicting ids[p+1]) we take the
            // full-vocab log-softmax and either write top-32 (ids, logprobs) to out_path (teacher mode) and/or
            // compare against the next record of ref_path (student mode): KL(ref || us) over ref's top-32 plus a
            // tail bucket, top-1 agreement, and NLL of the real next token.
            static FILE* f_out = nullptr; static FILE* f_ref = nullptr;
            static std::string out_name, ref_name;
            static float* h_logits = nullptr;
            if (!h_logits) cudaMallocHost(&h_logits, 248320 * sizeof(float));
            int score_from = 0; std::string outp, refp;
            iss >> score_from >> outp >> refp;
            std::vector<int32_t> seq; int32_t tid;
            while (iss >> tid) seq.push_back(tid);
            if (outp != "-" && outp != out_name) { if (f_out) std::fclose(f_out); f_out = std::fopen(outp.c_str(), "ab"); out_name = outp; }
            if (refp != "-" && refp != ref_name) { if (f_ref) std::fclose(f_ref); f_ref = std::fopen(refp.c_str(), "rb"); ref_name = refp; }
            runner.snap_prefill = ember::qwen4::GraphedQwen4Runner::PrefixSnapshot(); runner.snap_postgen = ember::qwen4::GraphedQwen4Runner::PrefixSnapshot();
            runner.pending_img_embs.clear();
            runner.setup_mrope(seq, runner.kv128.max_seq);
            runner.reset();
            double kl_sum = 0, nll_sum = 0; long n = 0, top1 = 0;
            std::vector<int> idx(248320);
            for (size_t p = 0; p + 1 < seq.size(); ++p) {
                const bool want = (int)p >= score_from;
                if (!want) { runner.step_token(seq[p], false); continue; }
                runner.step_token(seq[p], true);
                cudaMemcpy(h_logits, runner.base.d_logits, 248320 * sizeof(float), cudaMemcpyDeviceToHost);
                float mx = -1e30f; int am = 0;
                for (int v = 0; v < 248320; ++v) if (h_logits[v] > mx) { mx = h_logits[v]; am = v; }
                double se = 0; for (int v = 0; v < 248320; ++v) se += std::exp((double)(h_logits[v] - mx));
                const double lse = mx + std::log(se);
                nll_sum += lse - h_logits[seq[p + 1]];
                if (f_out) {
                    for (int v = 0; v < 248320; ++v) idx[v] = v;
                    std::partial_sort(idx.begin(), idx.begin() + 32, idx.end(), [&](int a, int b) { return h_logits[a] > h_logits[b]; });
                    int32_t ids[32]; float lp[32];
                    for (int k = 0; k < 32; ++k) { ids[k] = idx[k]; lp[k] = (float)(h_logits[idx[k]] - lse); }
                    std::fwrite(ids, 4, 32, f_out); std::fwrite(lp, 4, 32, f_out);
                }
                if (f_ref) {
                    int32_t ids[32]; float lp[32];
                    if (std::fread(ids, 4, 32, f_ref) != 32 || std::fread(lp, 4, 32, f_ref) != 32) { std::fprintf(stderr, "[score] ref file too short\n"); break; }
                    double ps = 0, qs = 0, kl = 0;
                    for (int k = 0; k < 32; ++k) {
                        const double pp = std::exp((double)lp[k]); const double lq = h_logits[ids[k]] - lse;
                        kl += pp * (lp[k] - lq); ps += pp; qs += std::exp(lq);
                    }
                    const double pt = std::max(1e-12, 1.0 - ps), qt = std::max(1e-12, 1.0 - qs);
                    kl += pt * std::log(pt / qt);
                    kl_sum += kl; top1 += (am == ids[0]);
                }
                ++n;
            }
            if (f_out) std::fflush(f_out);
            std::printf("SCORED %ld %.9f %ld %.9f\n", n, kl_sum, top1, nll_sum);
            std::fflush(stdout);
            continue;
        }
        if (cmd == "GEN" || cmd == "GENS" || cmd == "GENX") {
            int   max_new  = 256;
            float temp     = 0.0f;
            float top_p    = 0.95f;
            int   top_k    = 20;
            float rep_pen  = 1.0f;
            float pres_pen = 0.0f;
            iss >> max_new;
            if (cmd == "GENS") iss >> temp >> top_p;
            else if (cmd == "GENX") iss >> temp >> top_p >> top_k >> rep_pen >> pres_pen;
            std::vector<int32_t> prompt;
            int32_t id;
            while (iss >> id) prompt.push_back(id);
            if (prompt.empty()) { std::printf("DONE 0 0.0\n"); std::fflush(stdout); continue; }
            if (prompt.size() > (size_t)runner.base.max_seq || max_new <= 0) {
                std::printf("DONE 0 0.0\n"); std::fflush(stdout); continue;
            }

            int32_t next_tok = -1;
            const float* final_logits = runner.base.d_logits;
            size_t img_rows_done = 0;
            size_t pi = runner.try_restore_prefix(prompt, img_rows_done);
            bool had_images = !runner.pending_img_embs.empty();
            runner.setup_mrope(prompt, runner.kv128.max_seq);
            if (pi == 0) {
                runner.reset();
                runner.peak_pos_since_reset = 0;
                img_rows_done = 0;
            }
            size_t img_cursor = img_rows_done;
            size_t last_pad = 0; bool any_pad = false;
            for (size_t q = 0; q < prompt.size(); ++q) if (prompt[q] == 248056) { last_pad = q; any_pad = true; }
            // Leave three verification chunks for the prefix snapshot and final prediction.
            bool saved_prefill_snap = false;
            if (runner.has_mtp && runner.ex_prefill8 != nullptr) {
                const size_t initial = pi;
                size_t bulk_end = (prompt.size() > 9) ? (prompt.size() - 9) : 0;
                // Image rows need per-token embedding substitution: run them through the m8 path first,
                // then hand the remaining pure-text bulk to the fast GPU-driven prefill.
                if (had_images && any_pad && pi <= last_pad) {
                    while (pi + runner.M_PRE <= bulk_end && pi <= last_pad) {
                        runner.prefill_m8(&prompt[pi], img_cursor);
                        pi += runner.M_PRE;
                    }
                }
                bool use_gpu_async = (runner.ex_prefill32_gpu != nullptr && (!any_pad || pi > last_pad));
                if (use_gpu_async && pi + runner.M_PRE <= bulk_end) {
                    int64_t hp[2] = {runner.base.hist_t2, runner.base.hist_t1};
                    cudaMemcpyAsync(runner.d_ple_hist, hp, 2 * sizeof(int64_t), cudaMemcpyHostToDevice, runner.stream);
                    int n_queued = 0;
                    while (pi + runner.M_PRE <= bulk_end) {
                        runner.prefill_m32_gpu_async(&prompt[pi]);
                        pi += runner.M_PRE;
                        if (++n_queued >= 32) {
                            // Periodic sync every 1,024 tokens so WDDM queue stays snappy without stalls!
                            cudaStreamSynchronize(runner.stream);
                            n_queued = 0;
                        }
                    }
                    cudaMemcpyAsync(runner.base.d_X, runner.d_X_m + (size_t)(runner.M_PRE - 1) * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, runner.stream);
                    cudaStreamSynchronize(runner.stream);
                } else {
                    while (pi + runner.M_PRE <= bulk_end) {
                        runner.prefill_m8(&prompt[pi], img_cursor);
                        pi += runner.M_PRE;
                    }
                }
                int last_rows = pi > initial ? runner.M_PRE : 0;
                if (bulk_end >= pi + 13) {
                    last_rows = (int)(bulk_end - pi);
                    runner.prefill_m8(&prompt[pi], img_cursor, last_rows);
                    pi = bulk_end;
                }
                // The last bulk graph still has the verified hidden rows in d_X_m.
                int warm = std::min(last_rows, 16);
                int first = (int)pi - warm;
                runner.set_mtp_min_pos(first);
                if (warm) {
                    runner.mtp_pos = first;
                    cudaMemcpyAsync(runner.d_mtp_pos, &first, sizeof(first), cudaMemcpyHostToDevice, runner.stream);
                    for (int m = last_rows - warm; m < last_rows; ++m) {
                        size_t peek = img_cursor;
                        bool last = (m + 1 == last_rows);
                        auto next = last ? runner.get_emb_row(prompt[pi], peek) : runner.d_emb_m + (m + 1) * 2048;
                        runner.warm_kv(runner.d_X_m + m * 8192, next, last ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice);
                    }
                }
                // Save prefix snapshot right BEFORE the final <|im_start|>assistant\n<think>\n\n</think>\n\n tail!
                size_t snap_cut = (prompt.size() > 8) ? (prompt.size() - 8) : 0;
                while (pi + runner.M_VER <= prompt.size()) {
                    if (!saved_prefill_snap && pi >= 64 && pi + runner.M_VER > snap_cut) {
                        std::vector<int32_t> pfx(prompt.begin(), prompt.begin() + pi);
                        runner.save_snapshot(runner.snap_prefill, pfx);
                        saved_prefill_snap = true;
                    }
                    int32_t chunk[runner.M_VER], mtp_next[runner.M_VER];
                    for (int m = 0; m < runner.M_VER; ++m) {
                        chunk[m] = prompt[pi + m];
                        mtp_next[m] = (pi + m + 1 < prompt.size()) ? prompt[pi + m + 1] : 0;
                    }
                    int n_warm = (pi + runner.M_VER < prompt.size()) ? runner.M_VER : (runner.M_VER - 1);
                    next_tok = runner.prefill_mver(chunk, mtp_next, n_warm, img_cursor);
                    pi += runner.M_VER;
                    if (pi == prompt.size())
                        final_logits = runner.d_logits_m + (runner.M_VER - 1) * ember::qwen4::kVocab;
                    if (runner.base.pos > runner.peak_pos_since_reset) runner.peak_pos_since_reset = runner.base.pos;
                }
            }
            for (; pi < prompt.size(); ++pi) {
                const uint16_t* erow = runner.get_emb_row(prompt[pi], img_cursor);
                next_tok = runner.step_token(prompt[pi], pi + 1 == prompt.size(), erow);
                if (runner.base.pos > runner.peak_pos_since_reset) runner.peak_pos_since_reset = runner.base.pos;
                if (runner.has_mtp && pi + 1 < prompt.size()) {
                    int pos = (int)pi;
                    cudaMemcpyAsync(runner.d_mtp_pos, &pos, sizeof(pos), cudaMemcpyHostToDevice, runner.stream);
                    size_t peek = img_cursor;
                    runner.warm_kv(runner.base.d_X, runner.get_emb_row(prompt[pi + 1], peek), cudaMemcpyHostToDevice);
                }
            }
            if (!saved_prefill_snap && prompt.size() >= 64) {
                runner.save_snapshot(runner.snap_prefill, prompt);
            }
            const bool penalties = pres_pen != 0 || rep_pen != 1;
            const bool stochastic = temp > 1e-4f && top_k != 1;
            if (penalties) cudaMemsetAsync(runner.d_last, 0xff, ember::qwen4::kVocab * sizeof(int), runner.stream);
            if (stochastic) {
                runner.queue_candidates(final_logits, 1, top_k);
                cudaStreamSynchronize(runner.stream);
                next_tok = runner.sample_row(0, temp, top_p, top_k);
            }
            std::vector<int32_t> executed_tokens = prompt;
            std::vector<int32_t> gen_toks;
            gen_toks.reserve(std::min(max_new, 16384));
            auto has_deathloop = [&]() -> int {
                int n = (int)gen_toks.size();
                if (n < 40) return 0;
                // Detect an 8..128-token cycle repeated back-to-back. Needs >=5 reps AND >=192
                // repeated tokens, so legit repetitive code (zero arrays, voxel rows) isn't cut mid-write.
                for (int L = 8; L <= 128; ++L) {
                    const int reps = std::max(5, (192 + L - 1) / L);
                    if (L * reps > n) continue;
                    bool match = true;
                    const int base_off = n - L;
                    for (int rep = 1; rep < reps && match; ++rep) {
                        const int cmp_off = n - (rep + 1) * L;
                        for (int j = 0; j < L; ++j) {
                            if (gen_toks[base_off + j] != gen_toks[cmp_off + j]) { match = false; break; }
                        }
                    }
                    if (match) return L;
                }
                return 0;
            };
            auto g0 = std::chrono::steady_clock::now();
            int n_gen = 0;
            int n_rounds = 0;
            int sum_acc  = 0;
            if (runner.has_mtp && runner.ex_round3 != nullptr) {
                // SINGLE-SYNC SPECULATIVE DECODING (ex_round3: draft2 + GPU PLE + verify3 in 1 sync!)
                while (n_gen < max_new) {
                    if (next_tok == 248044 || next_tok == 248046) break;
                    // The first target token is already known. Don't hold it
                    // behind two MTP calls and a 40-layer verification pass.
                    if (n_gen == 0) {
                        std::printf("T %d\n", next_tok);
                        std::fflush(stdout);
                    }
                    if (n_gen + 1 >= max_new || runner.base.pos >= runner.base.max_seq - runner.M_VER - 1) {
                        if (n_gen != 0) std::printf("T %d\n", next_tok);
                        std::fflush(stdout);
                        ++n_gen;
                        break;
                    }
                    int32_t acc[runner.M_VER];
                    int32_t bonus_tok = 0;
                    int n_acc = runner.spec_round_m3(next_tok, temp, top_p, top_k, rep_pen, pres_pen, n_gen, max_new - n_gen, acc, bonus_tok);
                    if (runner.base.pos > runner.peak_pos_since_reset) runner.peak_pos_since_reset = runner.base.pos;
                    for (int k = 0; k < n_acc; ++k) executed_tokens.push_back(acc[k]);
                    ++n_rounds;
                    sum_acc += n_acc;

                    bool hit_eos = false;
                    for (int k = 0; k < n_acc && n_gen < max_new; ++k) {
                        int32_t t = acc[k];
                        if (t == 248044 || t == 248046) { hit_eos = true; break; }
                        if (n_gen != 0) std::printf("T %d\n", t);
                        gen_toks.push_back(t);
                        ++n_gen;
                    }
                    std::fflush(stdout);
                    if (hit_eos) break;
                    if ((n_rounds & 3) == 0) {
                        int cyc = has_deathloop();
                        if (cyc > 0) {
                            std::fprintf(stderr, "[LOOP-GUARD] broke repetition cycle (len=%d tokens) at n_gen=%d\n", cyc, n_gen);
                            break;
                        }
                    }
                    next_tok = bonus_tok;
                }
            } else if (runner.has_mtp && !stochastic && !penalties) {
                // MTP SPECULATIVE DECODING (K=2 drafts, M=3 verify — optimal for 97.5% step-1 MTP, 100% BIT-EXACT!)
                while (n_gen < max_new) {
                    if (next_tok == 248044 || next_tok == 248046) break;
                    std::printf("T %d\n", next_tok);
                    ++n_gen;
                    if (n_gen >= max_new || runner.base.pos >= runner.base.max_seq - runner.M_VER - 1) {
                        std::fflush(stdout);
                        break;
                    }

                    // Draft K=2 tokens in ONE single zero-sync CUDA Graph launch (~1.1 ms total!)
                    int32_t toks[3];
                    toks[0] = next_tok;
                    runner.mtp_draft2(toks[0], toks[1], toks[2]);

                    // Verify all 3 tokens in ONE CUDA-graphed 40-layer pass!
                    int32_t pred[3];
                    int n_acc = runner.verify_m5(toks, pred);
                    if (runner.base.pos > runner.peak_pos_since_reset) runner.peak_pos_since_reset = runner.base.pos;
                    for (int k = 0; k < n_acc; ++k) executed_tokens.push_back(toks[k]);
                    ++n_rounds;
                    sum_acc += n_acc;

                    bool hit_eos = false;
                    for (int k = 1; k < n_acc && n_gen < max_new; ++k) {
                        int32_t t = toks[k];
                        if (t == 248044 || t == 248046) { hit_eos = true; break; }
                        std::printf("T %d\n", t);
                        ++n_gen;
                    }
                    std::fflush(stdout);
                    if (hit_eos) break;
                    next_tok = pred[n_acc - 1];
                }
            } else {
                for (int step = 0; step < max_new; ++step) {
                    if (next_tok == 248044 || next_tok == 248046) break;
                    std::printf("T %d\n", next_tok);
                    std::fflush(stdout);
                    ++n_gen;
                    if (n_gen == max_new || runner.base.pos >= runner.base.max_seq - 1) break;
                    executed_tokens.push_back(next_tok);
                    int32_t prev = next_tok;
                    next_tok = runner.step_token(next_tok, true);
                    if (penalties) {
                        using namespace ember::qwen4;
                        cudaMemcpyAsync(runner.d_best_id, &prev, sizeof(prev), cudaMemcpyHostToDevice, runner.stream);
                        q4_penalize<<<(kVocab + 255) / 256, 256, 0, runner.stream>>>(
                            runner.base.d_logits, runner.d_last, runner.d_best_id, n_gen - 1, rep_pen, pres_pen);
                        q4_commit_history<<<1, 1, 0, runner.stream>>>(runner.d_last, runner.d_best_id, n_gen - 1, 1);
                    }
                    if (penalties || stochastic) {
                        int k = stochastic ? top_k : 1;
                        runner.queue_candidates(runner.base.d_logits, 1, k);
                        cudaStreamSynchronize(runner.stream);
                        next_tok = runner.sample_row(0, temp, top_p, k);
                    }
                    if (runner.base.pos > runner.peak_pos_since_reset) runner.peak_pos_since_reset = runner.base.pos;
                }
            }
            auto g1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(g1 - g0).count();
            // Save post-generation prefix snapshot in host RAM for instant Turn 2+ in Pi!
            if (executed_tokens.size() >= 64) {
                runner.save_snapshot(runner.snap_postgen, executed_tokens);
            }
            runner.pending_img_embs.clear();
            runner.pending_img_grids.clear();
            runner.pending_img_hashes.clear();
            runner.pending_img_ntoks.clear();
            runner.estats_dump();
            std::printf("DONE %d %.2f (rounds=%d avg_acc=%.2f)\n",
                        n_gen, n_gen / (sec + 1e-9), n_rounds, n_rounds ? (double)sum_acc / n_rounds : 1.0);
            std::fflush(stdout);
        }
    }
    return 0;
}
