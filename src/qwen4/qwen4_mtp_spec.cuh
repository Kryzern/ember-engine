#pragma once
// Ember Qwen4-35B-A3B Native In-File MTP (mtp_blk40) Speculative Drafter + M-Token Batch Verifier.
//
// MTP Block 40 (0.628 GiB, fits 100% in RTX 5070 Ti VRAM after hc8 quantization!):
//   Inputs: target layer-39 4-stream hidden state X_prev[4, 2048] + next token BF16 embedding emb[2048]
//   1. e_norm = RMSNorm(emb) * (1 + mtp.pre_fc_norm_embedding.weight)         [2048]
//   2. h_norm = GroupedRMSNorm(X_prev) * (1 + mtp.pre_fc_norm_hidden.weight)  [4, 2048]
//   3. e_proj = mtp.fc_embedding(e_norm)                                      [2048] (8bpw EXL3)
//   4. mtp_X[s] = mtp.fc_hidden(h_norm[s]) + e_proj   for s = 0..3            [4, 2048] (8bpw EXL3)
//   5. mtp.layers.0 (full QSA + 256-expert 6bpw MoE + 8bpw shared_expert)     -> mtp_X[4, 2048]
//   6. mtp.hyper_connection_mixer -> mtp_h[2048] -> shared lm_head -> argmax draft token!

#include "qwen4_fast_ops.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>

namespace ember::qwen4 {

// Convert BF16[2048] -> RMSNorm(1 + bf16_w) -> FP32[2048]
__global__ void q4_bf16_emb_rmsnorm_kernel(
    const uint16_t* __restrict__ emb_bf16,
    const uint16_t* __restrict__ w_bf16, // 0-centered (1 + w)
    float* __restrict__          out,
    float eps) {
    int tid = threadIdx.x;
    float sq = 0.0f;
    for (int d = tid; d < 2048; d += blockDim.x) {
        float v = bf16_val(emb_bf16[d]);
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sw[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFu, v, off);
        if (tid == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = sw[0];
    for (int d = tid; d < 2048; d += blockDim.x) {
        out[d] = bf16_val(emb_bf16[d]) * inv * (1.0f + bf16_val(w_bf16[d]));
    }
}

// Broadcast-add e_proj[2048] to 4 streams: X[s, d] += e_proj[d]
__global__ void q4_add_bcast4_kernel(float* __restrict__ X, const float* __restrict__ e_proj) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < 2048) {
        float ev = e_proj[d];
        X[0 * 2048 + d] += ev;
        X[1 * 2048 + d] += ev;
        X[2 * 2048 + d] += ev;
        X[3 * 2048 + d] += ev;
    }
}

// Multi-token (M_ROWS in 1..8) input rotation with F16 suh: x[M, K] -> x_rot[M, K]
__global__ void q4_exl3_rot_in_m_f16suh_kernel(
    const float* __restrict__ x,
    const half* __restrict__  suh,
    half* __restrict__        x_rot_h,
    int K_dim) {
    int m    = blockIdx.y;
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    const float* xp = x + (size_t)m * K_dim + base;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = xp[i] * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_h + (size_t)m * K_dim + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

// Multi-token (M_ROWS in 1..8) EXL3 Tensor Core MMA with FUSED F16 svh (or deterministic split-K!)
template <int K_BITS, int CB, bool FUSE_OUT_HAD, int M_ROWS, bool HALF = false>
__global__ __launch_bounds__(256, 6)
void exl3_gemv_mma_m_f16svh_kernel(
    const half* __restrict__     x_rot_h,  // [M_ROWS, K_dim]
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh_f16,  // [N_dim]
    float* __restrict__          y_out,    // [M_ROWS, N_dim] if FUSE_OUT_HAD, else [split_k, M_ROWS, N_dim]
    int K_dim, int N_dim, int split_k) {
    using namespace ember::exl3;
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
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                r0 = n0;
            }
        } else {
            // 2-STAGE SOFTWARE-PIPELINED SMEM (tile_u32 <= 64 -> max 2 uint32 loads/lane!)
            __shared__ uint32_t s_packed[8][tile_u32];
            uint32_t* w_smem = &s_packed[warp][0];
            uint32_t p0 = __ldg(g_tile + lane);
            uint32_t p1 = (lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
            g_tile += tile_stride;
            #pragma unroll 2
            for (int tk = tk_start; tk < tk_end; ++tk) {
                w_smem[lane] = p0;
                if (lane + 32 < tile_u32) w_smem[lane + 32] = p1;
                uint32_t n0 = 0u, n1 = 0u;
                if (tk + 1 < tk_end) {
                    n0 = __ldg(g_tile + lane);
                    if (lane + 32 < tile_u32) n1 = __ldg(g_tile + lane + 32);
                    g_tile += tile_stride;
                }
                uint32_t b0 = 0u, b1 = 0u;
                if (group < M_ROWS) {
                    const half* xptr = x_rot_h + (size_t)group * K_dim + (tk << 4) + (tid4 << 1);
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(xptr));
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(xptr + 8));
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
                    const uint32_t s1 = (uint32_t)(s2 + K_BITS);
                    const uint32_t w0 = ((s1 < 32u) ? __funnelshift_r(wb, wa, s1) : (wa >> (s1 - 32u))) & 0xFFFFu;
                    return decode_codebook_x2_u32<CB>(w0, w1);
                };
                uint32_t a0 = dq_pair_s(t_off + 0);
                uint32_t a2 = dq_pair_s(t_off + 2);
                uint32_t a1 = dq_pair_s(t_off + 4);
                uint32_t a3 = dq_pair_s(t_off + 6);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                p0 = n0; p1 = n1;
            }
        }
    }

    if constexpr (FUSE_OUT_HAD) {
        __shared__ float s_out[M_ROWS][128];
        const int c0 = warp * 16 + group;
        const int m0 = tid4 * 2, m1 = m0 + 1;
        if (m0 < M_ROWS) { s_out[m0][c0] = d0; s_out[m0][c0 + 8] = d2; }
        if (m1 < M_ROWS) { s_out[m1][c0] = d1; s_out[m1][c0 + 8] = d3; }
        __syncthreads();
        if (warp < M_ROWS) {
            const int m = warp;
            const int col_base = blockIdx.x * 128 + lane * 4;
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = s_out[m][lane * 4 + i];
            warp_hadamard_128(v);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                y_out[(size_t)m * N_dim + col_base + i] = v[i] * __half2float(svh_f16[col_base + i]);
        }
    } else {
        const int col0 = tn * 16 + group;
        const int m0 = tid4 * 2, m1 = m0 + 1;
        float* base_sk = y_out + (size_t)blockIdx.y * M_ROWS * N_dim;
        if (m0 < M_ROWS) {
            base_sk[(size_t)m0 * N_dim + col0]     = d0;
            base_sk[(size_t)m0 * N_dim + col0 + 8] = d2;
        }
        if (m1 < M_ROWS) {
            base_sk[(size_t)m1 * N_dim + col0]     = d1;
            base_sk[(size_t)m1 * N_dim + col0 + 8] = d3;
        }
    }
}

// 6-bpw SMEM MoE16 (gate+up) kernel for MTP experts (mtp.layers.0.mlp.experts.* are 6.0 bpw, tile_u32=48!)
__global__ __launch_bounds__(256, 6)
void q4_moe16_gu_ptr_mma_6bpw_kernel(
    const half* __restrict__            x_rot_16,
    const uint32_t* const* __restrict__ g_tr_tbl,
    const half* const* __restrict__     g_svh_tbl,
    const uint32_t* const* __restrict__ u_tr_tbl,
    const half* const* __restrict__     u_svh_tbl,
    const int32_t* __restrict__         topk_ids,
    float* __restrict__                 y_g8,
    float* __restrict__                 y_u8) {
    using namespace ember::exl3;
    constexpr int K_BITS   = 6;
    constexpr int tile_u32 = 48;
    const int slot = blockIdx.z;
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

    __shared__ uint32_t s_packed[8][tile_u32];
    uint32_t* w_smem = &s_packed[warp][0];
    #pragma unroll 2
    for (int tk = 0; tk < tiles_k; ++tk) {
        #pragma unroll
        for (int i = lane; i < tile_u32; i += 32) w_smem[i] = __ldg(g_tile + i);
        g_tile += tile_stride;
        uint32_t b0 = 0u, b1 = 0u;
        if (group == 0) {
            const half* xr = x_ptr + (tk << 4) + (tid4 << 1);
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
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
            return decode_codebook_x2_u32<2>(w0, w1);
        };
        uint32_t a0 = dq_pair_s(t_off + 0);
        uint32_t a2 = dq_pair_s(t_off + 2);
        uint32_t a1 = dq_pair_s(t_off + 4);
        uint32_t a3 = dq_pair_s(t_off + 6);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    __shared__ float s_out[128];
    if (tid4 == 0) { int c0 = warp * 16 + group; s_out[c0] = d0; s_out[c0 + 8] = d2; }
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

// 6-bpw SMEM MoE8 (down_proj) kernel for MTP experts
__global__ __launch_bounds__(256, 6)
void q4_moe8_ptr_mma_6bpw_kernel(
    const half* __restrict__            x_rot_8,
    const uint32_t* const* __restrict__ tr_tbl,
    const half* const* __restrict__     svh_tbl,
    const int32_t* __restrict__         topk_ids,
    float* __restrict__                 y_8,
    int K_dim, int N_dim) {
    using namespace ember::exl3;
    constexpr int K_BITS   = 6;
    constexpr int tile_u32 = 48;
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

    __shared__ uint32_t s_packed[8][tile_u32];
    uint32_t* w_smem = &s_packed[warp][0];
    #pragma unroll 2
    for (int tk = 0; tk < tiles_k; ++tk) {
        #pragma unroll
        for (int i = lane; i < tile_u32; i += 32) w_smem[i] = __ldg(g_tile + i);
        g_tile += tile_stride;
        uint32_t b0 = 0u, b1 = 0u;
        if (group == 0) {
            const half* xr = x_ptr + (tk << 4) + (tid4 << 1);
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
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
            return decode_codebook_x2_u32<2>(w0, w1);
        };
        uint32_t a0 = dq_pair_s(t_off + 0);
        uint32_t a2 = dq_pair_s(t_off + 2);
        uint32_t a1 = dq_pair_s(t_off + 4);
        uint32_t a3 = dq_pair_s(t_off + 6);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    __shared__ float s_out[128];
    if (tid4 == 0) { int c0 = warp * 16 + group; s_out[c0] = d0; s_out[c0 + 8] = d2; }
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

// =============================================================================
// M-TOKEN BATCH VERIFY KERNELS (M in 1..8 — 100% BIT-EXACT TARGET VERIFICATION!)
// =============================================================================

template <int M>
__global__ void q4_expand_streams_m_kernel(const uint16_t* __restrict__ emb_bf16_m, float* __restrict__ X_m) {
    int m = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < 2048) {
        float v = bf16_val(emb_bf16_m[(size_t)m * 2048 + d]);
        float* X = X_m + (size_t)m * 8192;
        X[0 * 2048 + d] = v; X[1 * 2048 + d] = v;
        X[2 * 2048 + d] = v; X[3 * 2048 + d] = v;
    }
}

template <bool W_IS_F16, bool ADD_ONE, int M>
__global__ void q4_grouped_rmsnorm_m_kernel(
    const float* __restrict__ x_m,   // [M, 4, 2048]
    const void* __restrict__  w_raw, // [4, 2048]
    float* __restrict__       out_m, // [M, 4, 2048]
    float eps) {
    int h = blockIdx.x; // 0..3
    int m = blockIdx.y; // 0..M-1
    int tid = threadIdx.x;
    const float* xh = x_m + ((size_t)m * 4 + h) * 2048;
    float* oh       = out_m + ((size_t)m * 4 + h) * 2048;
    float sq = 0.0f;
    for (int d = tid; d < 2048; d += blockDim.x) { float v = xh[d]; sq += v * v; }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sw[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFu, v, off);
        if (tid == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = sw[0];
    for (int d = tid; d < 2048; d += blockDim.x) {
        float w;
        if constexpr (W_IS_F16) w = __half2float(static_cast<const half*>(w_raw)[h * 2048 + d]);
        else                    w = bf16_val(static_cast<const uint16_t*>(w_raw)[h * 2048 + d]);
        if constexpr (ADD_ONE) w += 1.0f;
        oh[d] = xh[d] * inv * w;
    }
}

// HC8 DOWN + FUSED INJECT for M tokens (reads W_q ONCE for all M tokens!)
template <int M>
__global__ __launch_bounds__(128)
void q4_hc8_down_silu_m_kernel(
    const int8_t* __restrict__ W_q,      // [256, 8192]
    const half* __restrict__   W_scales, // [256, 256]
    const half* __restrict__   W_inject, // [4, 8192] or nullptr
    const float* __restrict__  x_m,      // [M, 8192]
    float* __restrict__        y_m,      // [M, 256]
    float* __restrict__        post_m    // [M, 4] or nullptr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (blockIdx.x == 64) {
        if (!W_inject) return;
        const int4* wrow = reinterpret_cast<const int4*>(W_inject + (size_t)warp * 8192);
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        for (int i = lane; i < 1024; i += 32) {
            int4 v = __ldg(wrow + i);
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            float2 w0 = __half22float2(h2[0]), w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]), w3 = __half22float2(h2[3]);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4* xf = reinterpret_cast<const float4*>(x_m + (size_t)m * 8192 + (i << 3));
                float4 x0 = xf[0], x1 = xf[1];
                acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[m]))));
                acc[m] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[m]))));
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            if (lane == 0) post_m[m * 4 + warp] = 2.0f / (1.0f + expf(-acc[m] * 0.25f));
        }
        return;
    }

    const int row = blockIdx.x * 4 + warp;
    const int4* wrow = reinterpret_cast<const int4*>(W_q + (size_t)row * 8192);
    const half* srow = W_scales + (size_t)row * 256;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int i = lane; i < 512; i += 32) {
        int4 v = __ldg(wrow + i);
        float sc = __half2float(__ldg(srow + (i >> 1)));
        #pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m] = fmaf(dot16_i8_f32(v, x_m + (size_t)m * 8192 + (i << 4)), sc, acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
        if (lane == 0) {
            float s = acc[m] * 0.25f;
            y_m[m * 256 + row] = s / (1.0f + expf(-s));
        }
    }
}

// HC8 UP + MIX FUSED for M tokens (reads W_q ONCE for all M tokens!)
template <int M>
__global__ __launch_bounds__(256)
void q4_hc8_up_mix_fused_m_kernel(
    const int8_t* __restrict__ W_q,      // [8192, 256]
    const half* __restrict__   W_scales, // [8192, 8]
    const float* __restrict__  t_m,      // [M, 256]
    const float* __restrict__  Xn_m,     // [M, 4, 2048]
    float* __restrict__        h_m       // [M, 2048]
) {
    __shared__ float st[M][256];
    #pragma unroll
    for (int m = 0; m < M; ++m) st[m][threadIdx.x] = t_m[m * 256 + threadIdx.x];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d    = blockIdx.x * 8 + warp;
    if (d >= 2048) return;

    const int half_id = lane >> 4;
    const int h_lane  = lane & 15;
    const int sc_idx  = h_lane >> 1;

    const int row0 = half_id * 2048 + d;
    int4 v0 = __ldg(reinterpret_cast<const int4*>(W_q + (size_t)row0 * 256) + h_lane);
    float s0 = __half2float(__ldg(W_scales + (size_t)row0 * 8 + sc_idx));

    const int row2 = (2 + half_id) * 2048 + d;
    int4 v2 = __ldg(reinterpret_cast<const int4*>(W_q + (size_t)row2 * 256) + h_lane);
    float s2 = __half2float(__ldg(W_scales + (size_t)row2 * 8 + sc_idx));

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float* xp = &st[m][h_lane << 4];
        float a0 = dot16_i8_f32(v0, xp) * s0;
        float a2 = dot16_i8_f32(v2, xp) * s2;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
        }
        float a1 = __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
        float a3 = __shfl_xor_sync(0xFFFFFFFFu, a2, 16);
        if (lane == 0) {
            float w0 = 1.0f / (1.0f + expf(-a0)), w1 = 1.0f / (1.0f + expf(-a1));
            float w2 = 1.0f / (1.0f + expf(-a2)), w3 = 1.0f / (1.0f + expf(-a3));
            const float* Xn = Xn_m + (size_t)m * 8192;
            h_m[(size_t)m * 2048 + d] = 0.25f * (w0 * Xn[0*2048+d] + w1 * Xn[1*2048+d] +
                                                 w2 * Xn[2*2048+d] + w3 * Xn[3*2048+d]);
        }
    }
}

// Multi-token Split-K reduce + Had128 + svh (+ optional fused gr_apply into X_m)
template <int M>
__global__ void q4_splitk_reduce_rot_out_m_f16svh_kernel(
    const float* __restrict__ partials,  // [split_k, M, N]
    const half* __restrict__  svh,       // [N]
    float* __restrict__       y_out_m,   // [M, N] or nullptr
    int N, int split_k,
    float* __restrict__       X_m    = nullptr, // [M, 4, 2048]
    const float* __restrict__ post_m = nullptr) { // [M, 4]
    int blk  = blockIdx.x;
    int m    = blockIdx.y;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float v[4] = {0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float4 p = *reinterpret_cast<const float4*>(partials + ((size_t)s * M + m) * N + base);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    ember::exl3::warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= __half2float(svh[base + i]);
    if (X_m) {
        const float* post = post_m + (size_t)m * 4;
        float* X = X_m + (size_t)m * 8192;
        float p0 = post[0], p1 = post[1], p2 = post[2], p3 = post[3];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = base + i;
            X[0*2048+d] += p0 * v[i]; X[1*2048+d] += p1 * v[i];
            X[2*2048+d] += p2 * v[i]; X[3*2048+d] += p3 * v[i];
        }
    } else {
        float* dst = y_out_m + (size_t)m * N + base;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = v[i];
    }
}

// Keep both replay streams at the same precision as the recurrent update.
template <int M>
__global__ void q4_gdn_conv1d_silu_m_kernel(
    float* __restrict__          conv_state,    // [8192, 4]
    const uint16_t* __restrict__ conv_w_bf16,   // [8192, 4]
    float* __restrict__          qkv_m,         // [M, 8192] in/out
    float* __restrict__          replay_raw_qkv,
    float* __restrict__          replay_qkv,
    const int* valid_rows = nullptr, const int* d_owed = nullptr, size_t half_len = 0
) {
    if (d_owed) replay_qkv += d_owed[2] * half_len;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float* st = conv_state + c * 4;
    float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    const uint16_t* w = conv_w_bf16 + c * 4;
    float w0 = bf16_val(w[0]), w1 = bf16_val(w[1]), w2 = bf16_val(w[2]), w3 = bf16_val(w[3]);
    const int rows = valid_rows ? *valid_rows : M;
    for (int m = 0; m < rows; ++m) {
        float x = qkv_m[(size_t)m * 8192 + c];
        if (replay_raw_qkv) replay_raw_qkv[(size_t)m * 8192 + c] = x;
        s0 = s1; s1 = s2; s2 = s3; s3 = x;
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        float y = acc / (1.0f + expf(-acc));
        qkv_m[(size_t)m * 8192 + c] = y;
        if (replay_qkv) replay_qkv[(size_t)m * 8192 + c] = y;
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
}

template <int M>
__global__ __launch_bounds__(128)
void q4_gdn_ab_gates_fused_m_kernel(
    const half* __restrict__     W_a,
    const half* __restrict__     W_b,
    const float* __restrict__    h_m,          // [M, 2048]
    const uint16_t* __restrict__ A_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__          g_log_m,      // [M, 32]
    float* __restrict__          beta_m,       // [M, 32]
    float* __restrict__          replay_glog,  // [M, 32]
    float* __restrict__          replay_beta,  // [M, 32]
    const int* d_owed = nullptr, size_t half_len = 0
) {
    if (d_owed) { replay_glog += d_owed[2] * half_len; replay_beta += d_owed[2] * half_len; }
    const int hv  = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    const float* h = h_m + (size_t)m * 2048;
    const int4* wa = reinterpret_cast<const int4*>(W_a + (size_t)hv * 2048);
    const int4* wb = reinterpret_cast<const int4*>(W_b + (size_t)hv * 2048);
    float aa = 0.0f, bb = 0.0f;
    for (int i = tid; i < 256; i += 128) {
        int4 va = __ldg(wa + i), vb = __ldg(wb + i);
        const half2* ha = reinterpret_cast<const half2*>(&va);
        const half2* hb = reinterpret_cast<const half2*>(&vb);
        const float4* xf = reinterpret_cast<const float4*>(h + (i << 3));
        float4 x0 = xf[0], x1 = xf[1];
        float2 a0 = __half22float2(ha[0]), a1 = __half22float2(ha[1]), a2 = __half22float2(ha[2]), a3 = __half22float2(ha[3]);
        float2 b0 = __half22float2(hb[0]), b1 = __half22float2(hb[1]), b2 = __half22float2(hb[2]), b3 = __half22float2(hb[3]);
        aa = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x0.z, fmaf(a1.y, x0.w, aa))));
        aa = fmaf(a2.x, x1.x, fmaf(a2.y, x1.y, fmaf(a3.x, x1.z, fmaf(a3.y, x1.w, aa))));
        bb = fmaf(b0.x, x0.x, fmaf(b0.y, x0.y, fmaf(b1.x, x0.z, fmaf(b1.y, x0.w, bb))));
        bb = fmaf(b2.x, x1.x, fmaf(b2.y, x1.y, fmaf(b3.x, x1.z, fmaf(b3.y, x1.w, bb))));
    }
    for (int off = 16; off > 0; off >>= 1) {
        aa += __shfl_xor_sync(0xFFFFFFFFu, aa, off);
        bb += __shfl_xor_sync(0xFFFFFFFFu, bb, off);
    }
    __shared__ float sa[4], sb[4];
    if ((tid & 31) == 0) { sa[tid >> 5] = aa; sb[tid >> 5] = bb; }
    __syncthreads();
    if (tid == 0) {
        float av = sa[0] + sa[1] + sa[2] + sa[3];
        float bv = sb[0] + sb[1] + sb[2] + sb[3];
        float x  = av + bf16_val(dt_bias_bf16[hv]);
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        float gl = -expf(bf16_val(A_log_bf16[hv])) * sp;
        float bt = 1.0f / (1.0f + expf(-bv));
        g_log_m[m * 32 + hv] = gl; beta_m[m * 32 + hv] = bt;
        if (replay_glog) replay_glog[m * 32 + hv] = gl;
        if (replay_beta) replay_beta[m * 32 + hv] = bt;
    }
}

// Multi-token GDN step (qkv_m layout is [M, 8192] -> q=0..2047, k=2048..4095, v=4096..8191!)
template <int M>
__global__ __launch_bounds__(128)
void q4_gdn_step_m_strided_kernel(
    float* __restrict__       S,     // [32, 128, 128]
    const float* __restrict__ qkv_m, // [M, 8192]
    const float* __restrict__ g_log, // [M, 32]
    const float* __restrict__ beta,  // [M, 32]
    float* __restrict__       y_m) { // [M, 32, 128]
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

    #pragma unroll
    for (int m = 0; m < M; ++m) {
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

// Step for speculative rounds. S holds the state before the previous round; the tokens that round accepted are
// applied first, S is stored once, and this round's rows then run without touching memory again.
// d_owed = {accepted tokens, -, log half the current round writes}; log_* = both halves for this layer, `half_*` apart.
template <int M>
__global__ __launch_bounds__(128)
void q4v_gdn_lazy_step_kernel(
    float* __restrict__       S,     // [32, 128, 128]
    const float* __restrict__ qkv_m, // [M, 8192]
    const float* __restrict__ g_log, // [M, 32]
    const float* __restrict__ beta,  // [M, 32]
    float* __restrict__       y_m,   // [M, 32, 128]
    const float* __restrict__ log_qkv, const float* __restrict__ log_gl, const float* __restrict__ log_bt,
    size_t half_qkv, size_t half_g, const int* __restrict__ d_owed) {
    const int n_steps = d_owed[0], prev = 1 - d_owed[2];
    log_qkv += prev * half_qkv; log_gl += prev * half_g; log_bt += prev * half_g;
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
    for (int m = 0; m < n_steps; ++m) {
        const float* base_qkv = log_qkv + (size_t)m * 8192;
        float4 kv = *reinterpret_cast<const float4*>(base_qkv + 2048 + hk * 128 + dk0);
        float k_sq = kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, off);
        float k_inv = rsqrtf(k_sq + 1e-6f);
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        const float decay = expf(log_gl[m * 32 + hv]);
        const float bval  = log_bt[m * 32 + hv];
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
    }
    if (n_steps > 0) {
        *reinterpret_cast<float4*>(s_row0) = sr0;
        *reinterpret_cast<float4*>(s_row1) = sr1;
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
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
}

// All-30-layers-in-parallel exact GDN S rollback replay (0.10 ms!)
// Grid: dim3(16, 32, 30), Block: 128 threads
__global__ __launch_bounds__(128)
void q4_gdn_replay_all30_kernel(
    float* __restrict__       S_all,         // [30, 32, 128, 128] (already restored from bak)
    const float* __restrict__ replay_qkv_all,// [30, M_MAX, 8192]
    const float* __restrict__ replay_gl_all, // [30, M_MAX, 32]
    const float* __restrict__ replay_bt_all, // [30, M_MAX, 32]
    int M_MAX, int n_steps, const int* __restrict__ d_steps = nullptr) { // d_steps = {steps, -, half}: logs in two halves
    if (d_steps) {
        n_steps = d_steps[0];
        const size_t half_rows = (size_t)(1 - d_steps[2]) * 30 * M_MAX;
        replay_qkv_all += half_rows * 8192; replay_gl_all += half_rows * 32; replay_bt_all += half_rows * 32;
    }
    const int gi     = blockIdx.z; // 0..29
    const int hv     = blockIdx.y; // 0..31
    const int hk     = hv >> 1;
    const int dv_blk = blockIdx.x * 8;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int dv0 = dv_blk + warp * 2 + 0;
    const int dv1 = dv_blk + warp * 2 + 1;
    const int dk0 = lane * 4;
    float* S = S_all + (size_t)gi * 32 * 128 * 128;
    float* s_row0 = S + ((size_t)hv * 128 + dv0) * 128 + dk0;
    float* s_row1 = S + ((size_t)hv * 128 + dv1) * 128 + dk0;
    float4 sr0 = *reinterpret_cast<const float4*>(s_row0);
    float4 sr1 = *reinterpret_cast<const float4*>(s_row1);

    for (int m = 0; m < n_steps; ++m) {
        const float* base_qkv = replay_qkv_all + ((size_t)gi * M_MAX + m) * 8192;
        float4 kv = *reinterpret_cast<const float4*>(base_qkv + 2048 + hk * 128 + dk0);
        float k_sq = kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, off);
        float k_inv = rsqrtf(k_sq + 1e-6f);
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        const float decay = expf(replay_gl_all[((size_t)gi * M_MAX + m) * 32 + hv]);
        const float bval  = replay_bt_all[((size_t)gi * M_MAX + m) * 32 + hv];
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
    }
    *reinterpret_cast<float4*>(s_row0) = sr0;
    *reinterpret_cast<float4*>(s_row1) = sr1;
}

// All-30-layers GDN conv_state rollback replay (<0.02 ms!)
__global__ void q4_gdn_conv_replay_all30_kernel(
    float* __restrict__      conv_all,      // [30, 8192, 4] (restored from bak)
    const float* __restrict__ raw_qkv_all,  // [30, M_MAX, 8192]
    int M_MAX, int n_steps, const int* __restrict__ d_steps = nullptr) { // d_steps = {steps, M_MAX}
    if (d_steps) { n_steps = d_steps[0]; M_MAX = d_steps[1]; }
    int gi = blockIdx.y;
    int c  = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float* st = conv_all + ((size_t)gi * 8192 + c) * 4;
    float s0 = st[0], s1 = st[1], s2 = st[2], s3 = st[3];
    for (int m = 0; m < n_steps; ++m) {
        s0 = s1; s1 = s2; s2 = s3;
        s3 = raw_qkv_all[((size_t)gi * M_MAX + m) * 8192 + c];
    }
    st[0] = s0; st[1] = s1; st[2] = s2; st[3] = s3;
}

template <int M>
__global__ void q4_gdn_gated_rmsnorm_m_kernel(
    float* __restrict__          y_m, // [M, 32, 128]
    const float* __restrict__    z_m, // [M, 32, 128]
    const uint16_t* __restrict__ norm_w_bf16,
    float eps) {
    int hv   = blockIdx.x;
    int m    = blockIdx.y;
    int lane = threadIdx.x & 31;
    float* yh       = y_m + ((size_t)m * 32 + hv) * 128;
    const float* zh = z_m + ((size_t)m * 32 + hv) * 128;
    float v[4]; float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = yh[lane*4 + i]; sq += v[i]*v[i]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        yh[d] = v[i] * inv * bf16_val(norm_w_bf16[d]) * (1.0f / (1.0f + expf(-zh[d])));
    }
}

template <int M>
__global__ void q4_qsa_prep_qkv_m_devpos_kernel(
    const float* __restrict__    q_raw_m, // [M, 8192]
    const float* __restrict__    k_raw_m, // [M, 512]
    const float* __restrict__    v_raw_m, // [M, 512]
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    float* __restrict__          q_out_m, // [M, 4096]
    float* __restrict__          gate_m,  // [M, 4096]
    half* __restrict__           k_cache, // [max_seq, 2, 256]
    half* __restrict__           v_cache,
    const int32_t* __restrict__  d_pos,
    float eps) {
    int m    = blockIdx.y;
    int pos  = (*d_pos) + m;
    int b    = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (b < 16) {
        const float* qr = q_raw_m + (size_t)m * 8192 + (size_t)b * 512;
        const float* gr = qr + 256;
        float qv[8]; float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { qv[i] = qr[lane*8 + i]; sq += qv[i]*qv[i]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
        __shared__ float sqs[256];
        float* go = gate_m + (size_t)m * 4096 + b * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            sqs[d] = qv[i] * inv * (1.0f + bf16_val(q_norm_bf16[d]));
            go[d]  = gr[d];
        }
        __syncwarp();
        float x0 = sqs[lane], x1 = sqs[lane + 32];
        float freq = 1.0f / powf(10000000.0f, (2.0f * (float)lane) / 64.0f);
        float ang  = (float)qwen4_mrope_pos(pos, lane) * freq;
        float c = cosf(ang), s = sinf(ang);
        sqs[lane] = x0 * c - x1 * s; sqs[lane + 32] = x1 * c + x0 * s;
        __syncwarp();
        float* qo = q_out_m + (size_t)m * 4096 + b * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qo[lane * 8 + i] = sqs[lane * 8 + i];
    } else {
        int hkv = b - 16;
        const float* kr = k_raw_m + (size_t)m * 512 + hkv * 256;
        const float* vr = v_raw_m + (size_t)m * 512 + hkv * 256;
        float kv[8]; float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { kv[i] = kr[lane*8 + i]; sq += kv[i]*kv[i]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
        __shared__ float sk[256];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            sk[d] = kv[i] * inv * (1.0f + bf16_val(k_norm_bf16[d]));
        }
        __syncwarp();
        float x0 = sk[lane], x1 = sk[lane + 32];
        float freq = 1.0f / powf(10000000.0f, (2.0f * (float)lane) / 64.0f);
        float ang  = (float)qwen4_mrope_pos(pos, lane) * freq;
        float c = cosf(ang), s = sinf(ang);
        sk[lane] = x0 * c - x1 * s; sk[lane + 32] = x1 * c + x0 * s;
        __syncwarp();
        half* kd = k_cache + ((size_t)pos * 2 + hkv) * 256;
        half* vd = v_cache + ((size_t)pos * 2 + hkv) * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            kd[d] = __float2half_rn(sk[d]);
            vd[d] = __float2half_rn(vr[d]);
        }
    }
}

template <int M>
__global__ void q4_qsa_causal_attn_m_devpos_kernel(
    const float* __restrict__   q_m,    // [M, 4096]
    const float* __restrict__   gate_m, // [M, 4096]
    const half* __restrict__    k_cache,
    const half* __restrict__    v_cache,
    float* __restrict__         y_m,    // [M, 4096]
    const int32_t* __restrict__ d_pos) {
    int m = blockIdx.y;
    int seq_len = (*d_pos) + m + 1;
    int hq   = blockIdx.x;
    int hkv  = hq >> 3;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr float inv_sqrt_dh = 0.0625f;

    float qr[8];
    const float* qptr = q_m + (size_t)m * 4096 + hq * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] = qptr[lane * 8 + i] * inv_sqrt_dh;

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_max = -1e30f, l_sum = 0.0f;
    for (int tok = warp; tok < seq_len; tok += 4) {
        const half* kptr = k_cache + ((size_t)tok * 2 + hkv) * 256 + lane * 8;
        const half* vptr = v_cache + ((size_t)tok * 2 + hkv) * 256 + lane * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], __half2float(kptr[i]), dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float eo = expf(m_max - nm), ec = expf(dot - nm);
        l_sum = l_sum * eo + ec; m_max = nm;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * eo + ec * __half2float(vptr[i]);
    }
    __shared__ float s_m[4], s_l[4], s_acc[4][256];
    if (lane == 0) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    if (warp == 0) {
        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = expf(s_m[0]-gm), w1 = expf(s_m[1]-gm), w2 = expf(s_m[2]-gm), w3 = expf(s_m[3]-gm);
        float inv_l = 1.0f / (w0*s_l[0] + w1*s_l[1] + w2*s_l[2] + w3*s_l[3] + 1e-12f);
        const float* gptr = gate_m + (size_t)m * 4096 + hq * 256;
        float* yptr       = y_m + (size_t)m * 4096 + hq * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            float val = (w0*s_acc[0][d] + w1*s_acc[1][d] + w2*s_acc[2][d] + w3*s_acc[3][d]) * inv_l;
            yptr[d] = val / (1.0f + expf(-gptr[d]));
        }
    }
}

// Multi-token F16 GEMV (reads W ONCE for all M tokens!)
template <int M, int ACT_MODE>
__global__ __launch_bounds__(256)
void q4_f16_matvec_m_vec8_kernel(
    const half* __restrict__  W, // [N, K]
    const float* __restrict__ x_m, // [M, K]
    float* __restrict__       y_m, // [M, N]
    int N, int K, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const int4* wrow = reinterpret_cast<const int4*>(W + (size_t)row * K);
    const int k_vec8 = K >> 3;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int i = lane; i < k_vec8; i += 32) {
        int4 v = __ldg(wrow + i);
        const half2* h2 = reinterpret_cast<const half2*>(&v);
        float2 w0 = __half22float2(h2[0]), w1 = __half22float2(h2[1]);
        float2 w2 = __half22float2(h2[2]), w3 = __half22float2(h2[3]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4* xf = reinterpret_cast<const float4*>(x_m + (size_t)m * K + (i << 3));
            float4 x0 = xf[0], x1 = xf[1];
            acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[m]))));
            acc[m] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
        if (lane == 0) {
            float s = acc[m] * scale;
            if constexpr (ACT_MODE == 1)      s = s / (1.0f + expf(-s));
            else if constexpr (ACT_MODE == 2) s = 1.0f / (1.0f + expf(-s));
            else if constexpr (ACT_MODE == 3) s = 2.0f / (1.0f + expf(-s));
            y_m[(size_t)m * N + row] = s;
        }
    }
}

// Multi-token MoE16 (gate+up) rot + MMA in 1 launch each! gridDim.z = 16 * M
template <int M>
__global__ void q4_moe16_gu_rot_in_m_kernel(
    const float* __restrict__       h_m,       // [M, 2048]
    const half* const* __restrict__ g_suh_tbl,
    const half* const* __restrict__ u_suh_tbl,
    const int32_t* __restrict__     topk_ids_m,// [M, 8]
    half* __restrict__              x_rot_16m) { // [M, 16, 2048]
    int flat = blockIdx.y; // 0..16*M-1
    int m    = flat >> 4;
    int slot = flat & 15;
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    int eid  = topk_ids_m[m * 8 + (slot & 7)] & 255;
    const half* suh = (slot < 8) ? g_suh_tbl[eid] : u_suh_tbl[eid];
    const float* xp = h_m + (size_t)m * 2048 + base;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = xp[i] * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_16m + (size_t)flat * 2048 + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

template <int K_BITS, bool HALF, int M>
__global__ __launch_bounds__(256, 6)
void q4_moe16_gu_ptr_mma_m_kernel(
    const half* __restrict__            x_rot_16m, // [M, 16, 2048]
    const uint32_t* const* __restrict__ g_tr_tbl,
    const half* const* __restrict__     g_svh_tbl,
    const uint32_t* const* __restrict__ u_tr_tbl,
    const half* const* __restrict__     u_svh_tbl,
    const int32_t* __restrict__         topk_ids_m,// [M, 8]
    float* __restrict__                 y_g8_m,    // [M, 8, 512]
    float* __restrict__                 y_u8_m) {  // [M, 8, 512]
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int flat = blockIdx.z; // 0..16*M-1
    const int m    = flat >> 4;
    const int slot = flat & 15;
    const int eid  = topk_ids_m[m * 8 + (slot & 7)] & 255;
    const uint32_t* trellis = (slot < 8) ? g_tr_tbl[eid]  : u_tr_tbl[eid];
    const half*     svh     = (slot < 8) ? g_svh_tbl[eid] : u_svh_tbl[eid];
    const half*     x_ptr   = x_rot_16m + (size_t)flat * 2048;
    float*          y_ptr   = ((slot < 8) ? y_g8_m : y_u8_m) + ((size_t)m * 8 + (slot & 7)) * 512;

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
    g_tile += tile_stride;
    #pragma unroll 2
    for (int tk = 0; tk < tiles_k; ++tk) {
        uint32_t n0 = (tk + 1 < tiles_k && lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
        if (tk + 1 < tiles_k) g_tile += tile_stride;
        uint32_t b0 = 0u, b1 = 0u;
        if (group == 0) {
            const half* xr = x_ptr + (tk << 4) + (tid4 << 1);
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
        uint32_t a0, a1, a2, a3;
        dq8_reg_to_mma_a<K_BITS, 2, HALF>(r0, 0u, t_off, a0, a1, a2, a3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        r0 = n0;
    }

    __shared__ float s_out[128];
    if (tid4 == 0) { int c0 = warp * 16 + group; s_out[c0] = d0; s_out[c0 + 8] = d2; }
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

template <int M>
__global__ void q4_moe8_swiglu_rot_in_m_kernel(
    const float* __restrict__       g8_m,      // [M, 8, 512]
    const float* __restrict__       u8_m,      // [M, 8, 512]
    const half* const* __restrict__ suh_tbl,
    const int32_t* __restrict__     topk_ids_m,// [M, 8]
    half* __restrict__              x_rot_8m) { // [M, 8, 512]
    int flat = blockIdx.y; // 0..8*M-1
    int m    = flat >> 3;
    int es   = flat & 7;
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    int eid  = topk_ids_m[m * 8 + es] & 255;
    const half*  suh = suh_tbl[eid];
    const float* gp  = g8_m + (size_t)flat * 512 + base;
    const float* up  = u8_m + (size_t)flat * 512 + base;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float gv = gp[i];
        v[i] = ((gv / (1.0f + expf(-gv))) * up[i]) * __half2float(suh[base + i]);
    }
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_8m + (size_t)flat * 512 + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

template <int K_BITS, bool HALF, int M>
__global__ __launch_bounds__(256, 6)
void q4_moe8_ptr_mma_m_kernel(
    const half* __restrict__            x_rot_8m,  // [M, 8, 512]
    const uint32_t* const* __restrict__ tr_tbl,
    const half* const* __restrict__     svh_tbl,
    const int32_t* __restrict__         topk_ids_m,// [M, 8]
    float* __restrict__                 y8_m) {    // [M, 8, 2048]
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int flat = blockIdx.z; // 0..8*M-1
    const int m    = flat >> 3;
    const int es   = flat & 7;
    const int eid  = topk_ids_m[m * 8 + es] & 255;
    const uint32_t* trellis = tr_tbl[eid];
    const half*     svh     = svh_tbl[eid];
    const half*     x_ptr   = x_rot_8m + (size_t)flat * 512;
    float*          y_ptr   = y8_m + (size_t)flat * 2048;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_k = 512  >> 4;
    const int tiles_n = 2048 >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int t_off   = lane << 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const size_t tile_stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g_tile   = trellis + (size_t)tn * tile_u32;

    uint32_t r0 = (lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
    g_tile += tile_stride;
    #pragma unroll 2
    for (int tk = 0; tk < tiles_k; ++tk) {
        uint32_t n0 = (tk + 1 < tiles_k && lane < tile_u32) ? __ldg(g_tile + lane) : 0u;
        if (tk + 1 < tiles_k) g_tile += tile_stride;
        uint32_t b0 = 0u, b1 = 0u;
        if (group == 0) {
            const half* xr = x_ptr + (tk << 4) + (tid4 << 1);
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
        uint32_t a0, a1, a2, a3;
        dq8_reg_to_mma_a<K_BITS, 2, HALF>(r0, 0u, t_off, a0, a1, a2, a3);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        r0 = n0;
    }

    __shared__ float s_out[128];
    if (tid4 == 0) { int c0 = warp * 16 + group; s_out[c0] = d0; s_out[c0 + 8] = d2; }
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

// Multi-token Shared Expert reduce + SwiGLU + rot_in (grid = dim3(4, M), block = 32)
template <int M>
__global__ void q4_sh_reduce_swiglu_rot_in_m_kernel(
    const float* __restrict__ part_g,  // [split_k, M, 512]
    const half* __restrict__  svh_g,
    const float* __restrict__ part_u,  // [split_k, M, 512]
    const half* __restrict__  svh_u,
    const half* __restrict__  suh_d,
    half* __restrict__        x_rot_dm,// [M, 512]
    int split_k) {
    int blk  = blockIdx.x;
    int m    = blockIdx.y;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float vg[4] = {0,0,0,0}, vu[4] = {0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float4 pg = *reinterpret_cast<const float4*>(part_g + ((size_t)s * M + m) * 512 + base);
        float4 pu = *reinterpret_cast<const float4*>(part_u + ((size_t)s * M + m) * 512 + base);
        vg[0] += pg.x; vg[1] += pg.y; vg[2] += pg.z; vg[3] += pg.w;
        vu[0] += pu.x; vu[1] += pu.y; vu[2] += pu.z; vu[3] += pu.w;
    }
    ember::exl3::warp_hadamard_128(vg);
    ember::exl3::warp_hadamard_128(vu);
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float g = vg[i] * __half2float(svh_g[base + i]);
        float u = vu[i] * __half2float(svh_u[base + i]);
        v[i] = ((g / (1.0f + expf(-g))) * u) * __half2float(suh_d[base + i]);
    }
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_dm + (size_t)m * 512 + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

// Multi-token Shared Expert down reduce + MoE8 weighted sum + gr_apply (grid = dim3(16, M), block = 32)
template <int M>
__global__ void q4_sh_d_moe_reduce_gr_apply_m_kernel(
    const float* __restrict__ part_d,    // [split_k, M, 2048]
    const half* __restrict__  svh_d,
    const float* __restrict__ sh_gate_m, // [M]
    const float* __restrict__ moe_y8_m,  // [M, 8, 2048]
    const float* __restrict__ topk_w_m,  // [M, 8]
    const float* __restrict__ post_m,    // [M, 4]
    float* __restrict__       X_m,       // [M, 4, 2048]
    int split_k) {
    int blk  = blockIdx.x;
    int m    = blockIdx.y;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float vd[4] = {0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float4 pd = *reinterpret_cast<const float4*>(part_d + ((size_t)s * M + m) * 2048 + base);
        vd[0] += pd.x; vd[1] += pd.y; vd[2] += pd.z; vd[3] += pd.w;
    }
    ember::exl3::warp_hadamard_128(vd);
    float sg = sh_gate_m[m];
    const float* post = post_m + (size_t)m * 4;
    const float* tw   = topk_w_m + (size_t)m * 8;
    const float* my8  = moe_y8_m + (size_t)m * 8 * 2048;
    float* X = X_m + (size_t)m * 8192;
    float p0 = post[0], p1 = post[1], p2 = post[2], p3 = post[3];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = base + i;
        float y = sg * (vd[i] * __half2float(svh_d[d]));
        #pragma unroll
        for (int e = 0; e < 8; ++e) y = fmaf(tw[e], my8[e * 2048 + d], y);
        X[0*2048+d] += p0 * y; X[1*2048+d] += p1 * y;
        X[2*2048+d] += p2 * y; X[3*2048+d] += p3 * y;
    }
}

// Multi-token Argmax (grid = dim3(256, M), block = 256 -> final grid = M, block = 1)
__global__ void q4_argmax_m_block_kernel(const float* __restrict__ logits_m, float* __restrict__ blk_val_m, int32_t* __restrict__ blk_idx_m, int N) {
    int m   = blockIdx.y;
    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;
    const float* logits = logits_m + (size_t)m * N;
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
        blk_val_m[m * 256 + blockIdx.x] = mv;
        blk_idx_m[m * 256 + blockIdx.x] = mi;
    }
}

__global__ void q4_argmax_m_final_kernel(const float* __restrict__ bv_m, const int32_t* __restrict__ bi_m, int32_t* __restrict__ out_ids, int B) {
    int m = blockIdx.x;
    const float* bv = bv_m + m * B;
    const int32_t* bi = bi_m + m * B;
    float mv = bv[0]; int32_t mi = bi[0];
    for (int i = 1; i < B; ++i) if (bv[i] > mv) { mv = bv[i]; mi = bi[i]; }
    out_ids[m] = mi;
}

__global__ void q4_ple_conv_replay_kernel(
    float* __restrict__      ple_conv,     // [8192, 10] (restored from bak)
    const float* __restrict__ ple_nc_m,    // [M_MAX, 8192]
    int n_steps, const int* __restrict__ d_steps = nullptr) {
    if (d_steps) n_steps = *d_steps;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float* st = ple_conv + c * 10;
    for (int m = 0; m < n_steps; ++m) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) st[i] = st[i + 1];
        st[9] = ple_nc_m[(size_t)m * 8192 + c];
    }
}

// =============================================================================
// FAST GPU CONVERTER: EXL3 6.0-bpw tile -> INT4 symmetric (per-256 tile scale)
// Shrinks mtp.layers.0.mlp.experts.* from 0.576 GiB (PCIe) -> 0.378 GiB (VRAM!)
// Tile layout: [tiles_k, tiles_n, 32] uint32_t (8 signed 4-bit nibbles/u32 = 256 weights)
//              + [tiles_k, tiles_n] half scale!
// =============================================================================
__global__ void q4_convert_exl3_6bpw_to_i4_kernel(
    const uint32_t* __restrict__ src_trellis, // [tiles_k * tiles_n, 48]
    uint32_t* __restrict__       dst_q4,      // [tiles_k * tiles_n, 32]
    half* __restrict__           dst_scales,  // [tiles_k * tiles_n]
    int num_tiles) {
    using namespace ember::exl3;
    int tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles) return;
    int lane = threadIdx.x & 31; // 1 warp per 16x16 tile (256 weights = 8 weights/lane)

    __shared__ uint32_t s_w[48];
    const uint32_t* g_tile = src_trellis + (size_t)tile_idx * 48;
    for (int i = lane; i < 48; i += 32) s_w[i] = __ldg(g_tile + i);
    __syncwarp();

    auto dq_pair_s = [&](int off) -> uint32_t {
        const int b0p = (off + 257) * 6 - 16;
        const int b2p = b0p + 6 + 16;
        const int i0 = b0p >> 5;
        const int i2 = (b2p - 1) >> 5;
        const int s2 = (-b2p) & 31;
        const uint32_t wa = s_w[i0 >= 48 ? i0 - 48 : i0];
        const uint32_t wb = s_w[i2 >= 48 ? i2 - 48 : i2];
        const uint32_t w1 = __funnelshift_r(wb, wa, s2) & 0xFFFFu;
        const uint32_t w0 = fshift64(wb, wa, s2 + 6) & 0xFFFFu;
        return decode_codebook_x2_u32<2>(w0, w1);
    };

    const int t_off = lane << 3;
    uint32_t p0 = dq_pair_s(t_off + 0);
    uint32_t p2 = dq_pair_s(t_off + 2);
    uint32_t p1 = dq_pair_s(t_off + 4);
    uint32_t p3 = dq_pair_s(t_off + 6);

    float w[8];
    half2 h0 = *reinterpret_cast<half2*>(&p0);
    half2 h1 = *reinterpret_cast<half2*>(&p1);
    half2 h2 = *reinterpret_cast<half2*>(&p2);
    half2 h3 = *reinterpret_cast<half2*>(&p3);
    w[0] = __half2float(h0.x); w[1] = __half2float(h0.y);
    w[2] = __half2float(h1.x); w[3] = __half2float(h1.y);
    w[4] = __half2float(h2.x); w[5] = __half2float(h2.y);
    w[6] = __half2float(h3.x); w[7] = __half2float(h3.y);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(w[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    float scale = (amax > 1e-7f) ? (amax / 7.0f) : 0.0f;
    float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    uint32_t packed = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = __float2int_rn(w[i] * inv_s);
        q = max(-7, min(7, q));
        packed |= ((uint32_t)(q & 0xF)) << (i * 4);
    }
    dst_q4[(size_t)tile_idx * 32 + lane] = packed;
    if (lane == 0) dst_scales[tile_idx] = __float2half_rn(scale);
}

// Helper: unpack 2 signed 4-bit nibbles (at bit shift sh, sh+4) -> half2 packed in uint32_t
__device__ __forceinline__ uint32_t i4_pair_to_h2(uint32_t packed, int sh, float scale) {
    int q0 = ((int)(packed << (28 - sh))) >> 28;
    int q1 = ((int)(packed << (24 - sh))) >> 28;
    half2 h = __floats2half2_rn((float)q0 * scale, (float)q1 * scale);
    return *reinterpret_cast<uint32_t*>(&h);
}

// BLAZING-FAST VRAM INT4 MoE16 (gate+up) MMA for MTP (0 SMEM, 1 u32 load/lane, ~0.02ms!)
__global__ __launch_bounds__(256, 6)
void q4_moe16_gu_ptr_mma_i4_kernel(
    const half* __restrict__            x_rot_16,
    const uint32_t* const* __restrict__ g_q4_tbl,
    const half* const* __restrict__     g_sc_tbl,
    const half* const* __restrict__     g_svh_tbl,
    const uint32_t* const* __restrict__ u_q4_tbl,
    const half* const* __restrict__     u_sc_tbl,
    const half* const* __restrict__     u_svh_tbl,
    const int32_t* __restrict__         topk_ids,
    float* __restrict__                 y_g8,
    float* __restrict__                 y_u8) {
    using namespace ember::exl3;
    const int slot = blockIdx.z;
    const int eid  = topk_ids[slot & 7] & 255;
    const uint32_t* q4_ptr = (slot < 8) ? g_q4_tbl[eid]  : u_q4_tbl[eid];
    const half*     sc_ptr = (slot < 8) ? g_sc_tbl[eid]  : u_sc_tbl[eid];
    const half*     svh    = (slot < 8) ? g_svh_tbl[eid] : u_svh_tbl[eid];
    const half*     x_ptr  = x_rot_16 + (size_t)slot * 2048;
    float*          y_ptr  = ((slot < 8) ? y_g8 : y_u8) + (size_t)(slot & 7) * 512;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_k = 2048 >> 4;
    const int tiles_n = 512  >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int tk = 0; tk < tiles_k; ++tk) {
        size_t tidx = (size_t)tk * tiles_n + tn;
        uint32_t pk = __ldg(q4_ptr + tidx * 32 + lane);
        float sc    = __half2float(__ldg(sc_ptr + tidx));
        uint32_t b0 = 0u, b1 = 0u;
        if (group == 0) {
            const half* xr = x_ptr + (tk << 4) + (tid4 << 1);
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
        uint32_t a0 = i4_pair_to_h2(pk, 0,  sc);
        uint32_t a1 = i4_pair_to_h2(pk, 8,  sc);
        uint32_t a2 = i4_pair_to_h2(pk, 16, sc);
        uint32_t a3 = i4_pair_to_h2(pk, 24, sc);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    __shared__ float s_out[128];
    if (tid4 == 0) { int c0 = warp * 16 + group; s_out[c0] = d0; s_out[c0 + 8] = d2; }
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

// BLAZING-FAST VRAM INT4 MoE8 (down_proj) MMA for MTP (~0.01ms!)
__global__ __launch_bounds__(256, 6)
void q4_moe8_ptr_mma_i4_kernel(
    const half* __restrict__            x_rot_8,
    const uint32_t* const* __restrict__ q4_tbl,
    const half* const* __restrict__     sc_tbl,
    const half* const* __restrict__     svh_tbl,
    const int32_t* __restrict__         topk_ids,
    float* __restrict__                 y_8,
    int K_dim, int N_dim) {
    using namespace ember::exl3;
    const int e_slot = blockIdx.z;
    const int eid    = topk_ids[e_slot] & 255;
    const uint32_t* q4_ptr = q4_tbl[eid];
    const half*     sc_ptr = sc_tbl[eid];
    const half*     svh    = svh_tbl[eid];
    const half*     x_ptr  = x_rot_8 + (size_t)e_slot * K_dim;
    float*          y_ptr  = y_8 + (size_t)e_slot * N_dim;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_k = K_dim >> 4;
    const int tiles_n = N_dim >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int tk = 0; tk < tiles_k; ++tk) {
        size_t tidx = (size_t)tk * tiles_n + tn;
        uint32_t pk = __ldg(q4_ptr + tidx * 32 + lane);
        float sc    = __half2float(__ldg(sc_ptr + tidx));
        uint32_t b0 = 0u, b1 = 0u;
        if (group == 0) {
            const half* xr = x_ptr + (tk << 4) + (tid4 << 1);
            b0 = *reinterpret_cast<const uint32_t*>(xr);
            b1 = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
        uint32_t a0 = i4_pair_to_h2(pk, 0,  sc);
        uint32_t a1 = i4_pair_to_h2(pk, 8,  sc);
        uint32_t a2 = i4_pair_to_h2(pk, 16, sc);
        uint32_t a3 = i4_pair_to_h2(pk, 24, sc);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    __shared__ float s_out[128];
    if (tid4 == 0) { int c0 = warp * 16 + group; s_out[c0] = d0; s_out[c0 + 8] = d2; }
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

// Multi-token FUSED pair input rotation (+ optional sh_gate for all M tokens!)
// Grid: dim3(K_dim / 128, W_gate ? (2 * M + 1) : (2 * M)), Block: 32 threads
template <int M>
__global__ void q4_pair_rot_in_m_opt_gate_kernel(
    const float* __restrict__ x_m,      // [M, K_dim]
    const half* __restrict__  suh0,     // [K_dim]
    const half* __restrict__  suh1,     // [K_dim]
    half* __restrict__        x_rot0_m, // [M, K_dim]
    half* __restrict__        x_rot1_m, // [M, K_dim]
    int K_dim,
    const half* __restrict__  W_gate     = nullptr, // [2048]
    float* __restrict__       gate_out_m = nullptr) { // [M]
    const int lane = threadIdx.x & 31;
    if (blockIdx.y == 2 * M) {
        if (blockIdx.x != 0 || !W_gate) return;
        const int4* wrow = reinterpret_cast<const int4*>(W_gate);
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        for (int i = lane; i < 256; i += 32) {
            int4 v = __ldg(wrow + i);
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            float2 w0 = __half22float2(h2[0]), w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]), w3 = __half22float2(h2[3]);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4* xf = reinterpret_cast<const float4*>(x_m + (size_t)m * K_dim + (i << 3));
                float4 x0 = xf[0], x1 = xf[1];
                acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[m]))));
                acc[m] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[m]))));
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            if (lane == 0) gate_out_m[m] = 1.0f / (1.0f + expf(-acc[m]));
        }
        return;
    }
    const int which = blockIdx.y / M; // 0 or 1
    const int m     = blockIdx.y % M;
    const int base  = blockIdx.x * 128 + lane * 4;
    const half*  suh = (which == 0) ? suh0 : suh1;
    half*        dst = ((which == 0) ? x_rot0_m : x_rot1_m) + (size_t)m * K_dim + base;
    const float* xp  = x_m + (size_t)m * K_dim + base;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = xp[i] * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

// Multi-token FUSED pair EXL3 Split-K MMA (blockIdx.z in {0, 1}, all M tokens in ONE MMA!)
template <int K_BITS, int CB, int M_ROWS>
__global__ __launch_bounds__(256, 6)
void exl3_pair_splitk_mma_m_kernel(
    const half* __restrict__     x_rot0_m,
    const uint32_t* __restrict__ tr0,
    const half* __restrict__     x_rot1_m,
    const uint32_t* __restrict__ tr1,
    float* __restrict__          part0, // [split_k, M_ROWS, N_dim]
    float* __restrict__          part1, // [split_k, M_ROWS, N_dim]
    int K_dim, int N_dim, int split_k) {
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8;
    const half*     x_rot_h = (blockIdx.z == 0) ? x_rot0_m : x_rot1_m;
    const uint32_t* trellis = (blockIdx.z == 0) ? tr0      : tr1;
    float*          y_out   = (blockIdx.z == 0) ? part0    : part1;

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

    __shared__ uint32_t s_packed[8][tile_u32];
    uint32_t* w_smem = &s_packed[warp][0];
    if (tk_start < tk_end) {
        uint32_t p0 = __ldg(g_tile + lane);
        uint32_t p1 = (lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
        g_tile += tile_stride;
        #pragma unroll 2
        for (int tk = tk_start; tk < tk_end; ++tk) {
            w_smem[lane] = p0;
            if (lane + 32 < tile_u32) w_smem[lane + 32] = p1;
            uint32_t n0 = 0u, n1 = 0u;
            if (tk + 1 < tk_end) {
                n0 = __ldg(g_tile + lane);
                if (lane + 32 < tile_u32) n1 = __ldg(g_tile + lane + 32);
                g_tile += tile_stride;
            }
            uint32_t b0 = 0u, b1 = 0u;
            if (group < M_ROWS) {
                const half* xptr = x_rot_h + (size_t)group * K_dim + (tk << 4) + (tid4 << 1);
                b0 = __ldg(reinterpret_cast<const uint32_t*>(xptr));
                b1 = __ldg(reinterpret_cast<const uint32_t*>(xptr + 8));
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
                const uint32_t s1 = (uint32_t)(s2 + K_BITS);
                const uint32_t w0 = ((s1 < 32u) ? __funnelshift_r(wb, wa, s1) : (wa >> (s1 - 32u))) & 0xFFFFu;
                return decode_codebook_x2_u32<CB>(w0, w1);
            };
            uint32_t a0 = dq_pair_s(t_off + 0);
            uint32_t a2 = dq_pair_s(t_off + 2);
            uint32_t a1 = dq_pair_s(t_off + 4);
            uint32_t a3 = dq_pair_s(t_off + 6);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            p0 = n0; p1 = n1;
        }
    }

    const int col0 = tn * 16 + group;
    const int m0 = tid4 * 2, m1 = m0 + 1;
    float* base_sk = y_out + (size_t)blockIdx.y * M_ROWS * N_dim;
    if (m0 < M_ROWS) { base_sk[(size_t)m0 * N_dim + col0] = d0; base_sk[(size_t)m0 * N_dim + col0 + 8] = d2; }
    if (m1 < M_ROWS) { base_sk[(size_t)m1 * N_dim + col0] = d1; base_sk[(size_t)m1 * N_dim + col0 + 8] = d3; }
}

// Multi-token QSA K+V pair split-K reduce (grid = dim3(4, 2*M), block = 32)
template <int M>
__global__ void q4_pair_splitk_reduce_m_kernel(
    const float* __restrict__ part0, const half* __restrict__ svh0, float* __restrict__ out0_m,
    const float* __restrict__ part1, const half* __restrict__ svh1, float* __restrict__ out1_m,
    int N, int split_k) {
    int which = blockIdx.y / M;
    int m     = blockIdx.y % M;
    const float* part = (which == 0) ? part0 : part1;
    const half*  svh  = (which == 0) ? svh0  : svh1;
    float*       out  = ((which == 0) ? out0_m : out1_m) + (size_t)m * N;
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float v[4] = {0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float4 p = *reinterpret_cast<const float4*>(part + ((size_t)s * M + m) * N + base);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    ember::exl3::warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[base + i] = v[i] * __half2float(svh[base + i]);
}

// =============================================================================
// GPU MoE EXPERT DEDUPLICATION + GROUPED m16n8k16 MMA FOR MULTI-TOKEN VERIFY!
// Deduplicates shared experts across the M tokens (<1 us) so each unique expert
// is loaded from VRAM EXACTLY ONCE and computes all cnt<=M tokens in 1 MMA!
// =============================================================================
template <int M>
__global__ void q4_moe_dedup_m_kernel(
    const int32_t* __restrict__ topk_ids_m, // [M * 8]
    int32_t* __restrict__       u_eid,      // [M * 8]
    int32_t* __restrict__       u_cnt,      // [M * 8]
    int32_t* __restrict__       u_flat,     // [M * 8 * M]
    int32_t* __restrict__       n_unique) { // [1]
    if (threadIdx.x != 0) return;
    constexpr int MAX_U = M * 8;
    int nu = 0;
    int32_t eids[MAX_U];
    int32_t cnts[MAX_U];
    for (int f = 0; f < MAX_U; ++f) {
        int eid = topk_ids_m[f] & 255;
        int found = -1;
        for (int u = 0; u < nu; ++u) {
            if (eids[u] == eid) { found = u; break; }
        }
        if (found < 0) {
            found = nu++;
            eids[found] = eid;
            cnts[found] = 0;
        }
        int c = cnts[found];
        if (c < M) {
            u_flat[found * M + c] = f;
            cnts[found] = c + 1;
        }
    }
    for (int u = 0; u < nu; ++u) {
        u_eid[u] = eids[u];
        u_cnt[u] = cnts[u];
    }
    *n_unique = nu;
}

// Grouped deduplicated MoE gate+up MMA: grid = dim3(4, 1, 2 * 8 * M), block = 256
template <int K_BITS, bool HALF, int M>
__device__ __forceinline__ void q4_moe16_gu_dedup_mma_m_kernel_kb(
    const half* __restrict__            x_rot_16m, // [M, 16, 2048]
    const uint32_t* const* __restrict__ g_tr_tbl,
    const half* const* __restrict__     g_svh_tbl,
    const uint32_t* const* __restrict__ u_tr_tbl,
    const half* const* __restrict__     u_svh_tbl,
    const int32_t* __restrict__         u_eid,
    const int32_t* __restrict__         u_cnt,
    const int32_t* __restrict__         u_flat,
    const int32_t* __restrict__         d_n_unique,
    float* __restrict__                 y_g8_m,    // [M, 8, 512]
    float* __restrict__                 y_u8_m,
    float (&s_out)[M][128]) {  // [M, 8, 512]
    using namespace ember::exl3;
    const int MAX_U = gridDim.z / 2;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int is_up = (blockIdx.z >= MAX_U) ? 1 : 0;
    const int u     = is_up ? (blockIdx.z - MAX_U) : blockIdx.z;
    if (u >= *d_n_unique) return;

    const int eid = u_eid[u];
    const int cnt = u_cnt[u];
    const uint32_t* trellis = is_up ? u_tr_tbl[eid]  : g_tr_tbl[eid];
    const half*     svh     = is_up ? u_svh_tbl[eid] : g_svh_tbl[eid];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_k = 2048 >> 4;
    const int tiles_n = 512  >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int t_off   = lane << 3;

    // Each lane consumes a single route. Avoid indexing thread-local arrays
    // with dynamic indices (spills in the mixed-bpw specializations).
    int fm = group < cnt ? u_flat[u * M + group] : 0;
    int input = (fm >> 3) * 16 + is_up * 8 + (fm & 7);
    const half* x_ptr_g = (group < cnt) ? (x_rot_16m + (size_t)input * 2048) : nullptr;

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
        if (x_ptr_g) {
            const half* xr = x_ptr_g + (tk << 4) + (tid4 << 1);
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
    const int c0 = warp * 16 + group;
    const int m0 = tid4 * 2, m1 = m0 + 1;
    if (m0 < cnt) { s_out[m0][c0] = d0; s_out[m0][c0 + 8] = d2; }
    if (m1 < cnt) { s_out[m1][c0] = d1; s_out[m1][c0 + 8] = d3; }
    __syncthreads();
    if (warp < cnt) {
        int col_base = blockIdx.x * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s_out[warp][lane * 4 + i];
        warp_hadamard_128(v);
        float* y_ptr = (is_up ? y_u8_m : y_g8_m) + (size_t)u_flat[u * M + warp] * 512 + col_base;
        #pragma unroll
        for (int i = 0; i < 4; ++i) y_ptr[i] = v[i] * __half2float(svh[col_base + i]);
    }
}

// Per-expert bit width (mixed-precision experts): k_tbl[proj * 256 + eid], proj 0=gate 1=up 2=down.
template <int K_BITS, bool HALF, int M>
__global__ __launch_bounds__(256, 6)
void q4_moe16_gu_dedup_mma_m_kernel(
    const half* __restrict__            x_rot_16m, // [M, 16, 2048]
    const uint32_t* const* __restrict__ g_tr_tbl,
    const half* const* __restrict__     g_svh_tbl,
    const uint32_t* const* __restrict__ u_tr_tbl,
    const half* const* __restrict__     u_svh_tbl,
    const int32_t* __restrict__         u_eid,
    const int32_t* __restrict__         u_cnt,
    const int32_t* __restrict__         u_flat,
    const int32_t* __restrict__         d_n_unique,
    float* __restrict__                 y_g8_m,    // [M, 8, 512]
    float* __restrict__                 y_u8_m,
    const uint8_t* __restrict__ k_tbl) {
    __shared__ float s_out[M][128];
    if (k_tbl == nullptr) { q4_moe16_gu_dedup_mma_m_kernel_kb<K_BITS, HALF, M>(x_rot_16m, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y_g8_m, y_u8_m, s_out); return; }
    const int proj_ = blockIdx.z >= gridDim.z / 2;
    const int u_ = blockIdx.z - proj_ * (gridDim.z / 2);
    if (u_ >= *d_n_unique) return;
    const int eid_ = u_eid[u_];
    switch (k_tbl[proj_ * 256 + eid_]) {
        case 4:  q4_moe16_gu_dedup_mma_m_kernel_kb<2, false, M>(x_rot_16m, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y_g8_m, y_u8_m, s_out); break;
        case 5:  q4_moe16_gu_dedup_mma_m_kernel_kb<2, true,  M>(x_rot_16m, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y_g8_m, y_u8_m, s_out); break;
        case 6:  q4_moe16_gu_dedup_mma_m_kernel_kb<3, false, M>(x_rot_16m, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y_g8_m, y_u8_m, s_out); break;
        case 7:  q4_moe16_gu_dedup_mma_m_kernel_kb<3, true,  M>(x_rot_16m, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y_g8_m, y_u8_m, s_out); break;
        case 8:  q4_moe16_gu_dedup_mma_m_kernel_kb<4, false, M>(x_rot_16m, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y_g8_m, y_u8_m, s_out); break;
        case 10: q4_moe16_gu_dedup_mma_m_kernel_kb<5, false, M>(x_rot_16m, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y_g8_m, y_u8_m, s_out); break;
        case 12: q4_moe16_gu_dedup_mma_m_kernel_kb<6, false, M>(x_rot_16m, g_tr_tbl, g_svh_tbl, u_tr_tbl, u_svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y_g8_m, y_u8_m, s_out); break;
        default: break;
    }
}

// Grouped deduplicated MoE down_proj MMA: grid = dim3(16, 1, 8 * M), block = 256
template <int K_BITS, bool HALF, int M>
__device__ __forceinline__ void q4_moe8_down_dedup_mma_m_kernel_kb(
    const half* __restrict__            x_rot_8m, // [M, 8, 512]
    const uint32_t* const* __restrict__ tr_tbl,
    const half* const* __restrict__     svh_tbl,
    const int32_t* __restrict__         u_eid,
    const int32_t* __restrict__         u_cnt,
    const int32_t* __restrict__         u_flat,
    const int32_t* __restrict__         d_n_unique,
    float* __restrict__                 y8_m,
    float (&s_out)[M][128]) {   // [M, 8, 2048]
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    const int u = blockIdx.z;
    if (u >= *d_n_unique) return;

    const int eid = u_eid[u];
    const int cnt = u_cnt[u];
    const uint32_t* trellis = tr_tbl[eid];
    const half*     svh     = svh_tbl[eid];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tiles_k = 512  >> 4;
    const int tiles_n = 2048 >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const int group   = lane >> 2;
    const int tid4    = lane & 3;
    const int t_off   = lane << 3;

    const half* x_ptr_g = (group < cnt) ? (x_rot_8m + (size_t)u_flat[u * M + group] * 512) : nullptr;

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
        if (x_ptr_g) {
            const half* xr = x_ptr_g + (tk << 4) + (tid4 << 1);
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
    const int c0 = warp * 16 + group;
    const int m0 = tid4 * 2, m1 = m0 + 1;
    if (m0 < cnt) { s_out[m0][c0] = d0; s_out[m0][c0 + 8] = d2; }
    if (m1 < cnt) { s_out[m1][c0] = d1; s_out[m1][c0 + 8] = d3; }
    __syncthreads();
    if (warp < cnt) {
        int col_base = blockIdx.x * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s_out[warp][lane * 4 + i];
        warp_hadamard_128(v);
        float* y_ptr = y8_m + (size_t)u_flat[u * M + warp] * 2048 + col_base;
        #pragma unroll
        for (int i = 0; i < 4; ++i) y_ptr[i] = v[i] * __half2float(svh[col_base + i]);
    }
}

// Per-expert bit width (mixed-precision experts): k_tbl[proj * 256 + eid], proj 0=gate 1=up 2=down.
template <int K_BITS, bool HALF, int M>
__global__ __launch_bounds__(256, 6)
void q4_moe8_down_dedup_mma_m_kernel(
    const half* __restrict__            x_rot_8m, // [M, 8, 512]
    const uint32_t* const* __restrict__ tr_tbl,
    const half* const* __restrict__     svh_tbl,
    const int32_t* __restrict__         u_eid,
    const int32_t* __restrict__         u_cnt,
    const int32_t* __restrict__         u_flat,
    const int32_t* __restrict__         d_n_unique,
    float* __restrict__                 y8_m,
    const uint8_t* __restrict__ k_tbl) {
    __shared__ float s_out[M][128];
    if (k_tbl == nullptr) { q4_moe8_down_dedup_mma_m_kernel_kb<K_BITS, HALF, M>(x_rot_8m, tr_tbl, svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y8_m, s_out); return; }
    const int u_ = blockIdx.z; if (u_ >= *d_n_unique) return; const int eid_ = u_eid[u_]; const int proj_ = 2;
    switch (k_tbl[proj_ * 256 + eid_]) {
        case 4:  q4_moe8_down_dedup_mma_m_kernel_kb<2, false, M>(x_rot_8m, tr_tbl, svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y8_m, s_out); break;
        case 5:  q4_moe8_down_dedup_mma_m_kernel_kb<2, true,  M>(x_rot_8m, tr_tbl, svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y8_m, s_out); break;
        case 6:  q4_moe8_down_dedup_mma_m_kernel_kb<3, false, M>(x_rot_8m, tr_tbl, svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y8_m, s_out); break;
        case 7:  q4_moe8_down_dedup_mma_m_kernel_kb<3, true,  M>(x_rot_8m, tr_tbl, svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y8_m, s_out); break;
        case 8:  q4_moe8_down_dedup_mma_m_kernel_kb<4, false, M>(x_rot_8m, tr_tbl, svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y8_m, s_out); break;
        case 10: q4_moe8_down_dedup_mma_m_kernel_kb<5, false, M>(x_rot_8m, tr_tbl, svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y8_m, s_out); break;
        case 12: q4_moe8_down_dedup_mma_m_kernel_kb<6, false, M>(x_rot_8m, tr_tbl, svh_tbl, u_eid, u_cnt, u_flat, d_n_unique, y8_m, s_out); break;
        default: break;
    }
}

// =============================================================================
// HARDWARE __dp4a INT8 HYPER-CONNECTIONS (4x fewer ALU ops + 4x less L2 traffic!)
// =============================================================================
__device__ __forceinline__ int dp4a_16(int4 a, int4 b) {
    int s = 0;
    s = __dp4a(a.x, b.x, s);
    s = __dp4a(a.y, b.y, s);
    s = __dp4a(a.z, b.z, s);
    s = __dp4a(a.w, b.w, s);
    return s;
}

// Grouped RMSNorm + inline per-32 INT8 activation quantization (0 extra launches!)
// Grid: dim3(4, M), Block: 256 threads (each thread handles 8 contiguous elements -> 4 threads = 32-elem group!)
template <int M>
__global__ void q4_grouped_rmsnorm_i8_m_kernel(
    const float* __restrict__ x_m,      // [M, 4, 2048]
    const half* __restrict__  w_f16,    // [4, 2048] (0-centered: 1 + w)
    float* __restrict__       out_m,    // [M, 4, 2048] FP32
    int8_t* __restrict__      out_q_m,  // [M, 4, 2048] INT8
    float* __restrict__       out_sc_m, // [M, 4, 64]   per-32 scale
    float eps) {
    int h   = blockIdx.x;
    int m   = blockIdx.y;
    int tid = threadIdx.x; // 0..255 -> 8 contiguous elems [tid*8 .. tid*8+7]
    const float* xh = x_m + ((size_t)m * 4 + h) * 2048;
    float*       oh = out_m + ((size_t)m * 4 + h) * 2048;
    int8_t*      qh = out_q_m + ((size_t)m * 4 + h) * 2048;
    float*       sh = out_sc_m + ((size_t)m * 4 + h) * 64;

    int base = tid * 8;
    float xv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { xv[i] = xh[base + i]; sq += xv[i] * xv[i]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sw[tid];
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFu, v, off);
        if (tid == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv = sw[0];

    float yv[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float y = xv[i] * inv * (1.0f + __half2float(w_f16[h * 2048 + base + i]));
        yv[i] = y;
        oh[base + i] = y;
        amax = fmaxf(amax, fabsf(y));
    }
    // 4 adjacent threads = 32 contiguous elements -> 2-step sub-warp reduction!
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
    float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if ((tid & 3) == 0) sh[tid >> 2] = sc;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = __float2int_rn(yv[i] * inv_s);
        qh[base + i] = (int8_t)max(-127, min(127, q));
    }
}

// Hardware __dp4a HC8 DOWN + FUSED INJECT for M tokens — 260 blocks x 128 threads (3.7 blocks/SM, 4-8 iters/thread!)
// Grid: has_inject ? 260 : 256 blocks (blocks 0..255 = 1 row/blk w/ 4-warp split-K; blocks 256..259 = 4 W_inject streams!)
template <int M>
__global__ __launch_bounds__(128, 4)
void q4_hc8_down_silu_dp4a_m_kernel(
    const int8_t* __restrict__ W_q,      // [256, 8192]
    const half* __restrict__   W_scales, // [256, 256]
    const half* __restrict__   W_inject, // [4, 8192] or nullptr
    const float* __restrict__  x_f_m,    // [M, 8192] FP32 (only used by blocks 256..259 inject)
    const int8_t* __restrict__ x_q_m,    // [M, 8192] INT8
    const float* __restrict__  x_sc_m,   // [M, 256]  per-32 scale
    float* __restrict__        y_m,      // [M, 256]
    float* __restrict__        post_m    // [M, 4] or nullptr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float sw[4][M];

    if (blockIdx.x >= 256) {
        if (!W_inject) return;
        const int s_id = blockIdx.x - 256; // 0..3
        const int4* wrow = reinterpret_cast<const int4*>(W_inject + (size_t)s_id * 8192);
        float acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        const int i_start = warp * 256 + lane;
        const int i_end   = (warp + 1) * 256;
        #pragma unroll 4
        for (int i = i_start; i < i_end; i += 32) {
            int4 v = __ldg(wrow + i);
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            float2 w0 = __half22float2(h2[0]), w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]), w3 = __half22float2(h2[3]);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4* xf = reinterpret_cast<const float4*>(x_f_m + (size_t)m * 8192 + (i << 3));
                float4 x0 = xf[0], x1 = xf[1];
                acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[m]))));
                acc[m] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[m]))));
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
            if (lane == 0) sw[warp][m] = acc[m];
        }
        __syncthreads();
        if (threadIdx.x < M) {
            int m = threadIdx.x;
            float tot = sw[0][m] + sw[1][m] + sw[2][m] + sw[3][m];
            post_m[m * 4 + s_id] = 2.0f / (1.0f + expf(-tot * 0.25f));
        }
        return;
    }

    const int row = blockIdx.x; // 0..255
    const int4* wrow = reinterpret_cast<const int4*>(W_q + (size_t)row * 8192);
    const half* srow = W_scales + (size_t)row * 256;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const int i_start = warp * 128 + lane;
    const int i_end   = (warp + 1) * 128;
    #pragma unroll 4
    for (int i = i_start; i < i_end; i += 32) {
        int4 wv = __ldg(wrow + i);
        int g = i >> 1;
        float wsc = __half2float(__ldg(srow + g));
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            int4 xv = *reinterpret_cast<const int4*>(x_q_m + (size_t)m * 8192 + (i << 4));
            int isum = dp4a_16(wv, xv);
            acc[m] = fmaf((float)isum, wsc * x_sc_m[m * 256 + g], acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], off);
        if (lane == 0) sw[warp][m] = acc[m];
    }
    __syncthreads();
    if (threadIdx.x < M) {
        int m = threadIdx.x;
        float s = (sw[0][m] + sw[1][m] + sw[2][m] + sw[3][m]) * 0.25f;
        y_m[m * 256 + row] = s / (1.0f + expf(-s));
    }
}

// Hardware __dp4a HC8 UP + MIX FUSED for M tokens (256 blocks = 1 dim/warp -> max SM parallelism on M=3..5!)
// Grid: 256 blocks (2048 / 8), Block: 256 threads
template <int M>
__global__ __launch_bounds__(256)
void q4_hc8_up_mix_dp4a_m_kernel(
    const int8_t* __restrict__ W_q,      // [8192, 256]
    const half* __restrict__   W_scales, // [8192, 8]
    const float* __restrict__  t_m,      // [M, 256]
    const float* __restrict__  Xn_m,     // [M, 4, 2048]
    float* __restrict__        h_m       // [M, 2048]
) {
    __shared__ int8_t st_q[M][256];
    __shared__ float  st_sc[M][8];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float tv = t_m[m * 256 + tid];
        float amax = fabsf(tv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) st_sc[m][warp] = sc;
        int q = __float2int_rn(tv * inv_s);
        st_q[m][tid] = (int8_t)max(-127, min(127, q));
    }
    __syncthreads();

    const int d = blockIdx.x * 8 + warp;
    if (d >= 2048) return;

    const int half_id = lane >> 4;
    const int h_lane  = lane & 15;
    const int sc_idx  = h_lane >> 1;

    const int row0 = half_id * 2048 + d;
    int4 v0 = __ldg(reinterpret_cast<const int4*>(W_q + (size_t)row0 * 256) + h_lane);
    float s0 = __half2float(__ldg(W_scales + (size_t)row0 * 8 + sc_idx));

    const int row2 = (2 + half_id) * 2048 + d;
    int4 v2 = __ldg(reinterpret_cast<const int4*>(W_q + (size_t)row2 * 256) + h_lane);
    float s2 = __half2float(__ldg(W_scales + (size_t)row2 * 8 + sc_idx));

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        int4 xv = *reinterpret_cast<const int4*>(&st_q[m][h_lane << 4]);
        float tsc = st_sc[m][sc_idx];
        float a0 = (float)dp4a_16(v0, xv) * (s0 * tsc);
        float a2 = (float)dp4a_16(v2, xv) * (s2 * tsc);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
            a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
        }
        float a1 = __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
        float a3 = __shfl_xor_sync(0xFFFFFFFFu, a2, 16);
        if (lane == 0) {
            float w0 = 1.0f / (1.0f + expf(-a0)), w1 = 1.0f / (1.0f + expf(-a1));
            float w2 = 1.0f / (1.0f + expf(-a2)), w3 = 1.0f / (1.0f + expf(-a3));
            const float* Xn = Xn_m + (size_t)m * 8192;
            h_m[(size_t)m * 2048 + d] = 0.25f * (w0 * Xn[0*2048+d] + w1 * Xn[1*2048+d] +
                                                 w2 * Xn[2*2048+d] + w3 * Xn[3*2048+d]);
        }
    }
}

// Zero-CPU-sync GPU gather of BF16 embedding row from CUDA-mapped pinned host RAM!
// Grid: 8 blocks, Block: 256 threads -> copies 2048 BF16 (4 KB) in ~1 us!
__global__ void q4_gather_emb_from_dev_id_kernel(
    const uint16_t* __restrict__ embd_mapped, // [248320, 2048] in mapped pinned RAM
    const int32_t* __restrict__  d_tok_id,    // [1]
    uint16_t* __restrict__       d_emb_out,   // [2048]
    int32_t* __restrict__        d_save_id = nullptr) { // optional: copy *d_tok_id -> *d_save_id
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t id = *d_tok_id;
    if (tid == 0 && d_save_id) *d_save_id = id;
    if (tid < 2048) d_emb_out[tid] = embd_mapped[(size_t)id * 2048 + tid];
}

__global__ void q4_set_mtp_pos_from_devpos_kernel(const int32_t* __restrict__ d_pos, int32_t* __restrict__ d_mtp_pos) {
    *d_mtp_pos = (*d_pos) - 1;
}

__global__ void q4_copy_id_kernel(const int32_t* __restrict__ src, int32_t* __restrict__ dst) {
    *dst = *src;
}

// FUSED M-token 256-expert Top-8 Router + Deduplication in 1 SINGLE LAUNCH (saves 40 launches!)
// Grid: 1 block, Block: M * 32 threads (1 warp per token; warp 0 deduplicates in SMEM!)
template <int M>
__global__ void q4_router_topk_dedup_m_kernel(
    const float* __restrict__ logits_m,     // [M, 256]
    int32_t* __restrict__     topk_ids_m,   // [M, 8]
    float* __restrict__       topk_w_m,     // [M, 8]
    int32_t* __restrict__     u_eid,        // [M * 8]
    int32_t* __restrict__     u_cnt,        // [M * 8]
    int32_t* __restrict__     u_flat,       // [M * 8 * M]
    int32_t* __restrict__     n_unique) {   // [1]
    const int m    = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ int32_t s_ids[M * 8];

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
    __syncthreads();
    if constexpr (M > 4) { // more routes than one warp can match: scan the shared list instead
        constexpr int R = M * 8;
        static_assert(R <= 128);
        __shared__ uint8_t s_lead[R];
        const int f = threadIdx.x;
        int first = R, cnt = 0, rank = 0, eid = -1;
        if (f < R) {
            eid = s_ids[f];
            for (int j = 0; j < R; ++j) if (s_ids[j] == eid) { if (first == R) first = j; ++cnt; rank += j < f; }
            s_lead[f] = first == f;
        }
        __syncthreads();
        if (f < R) {
            int slot = 0, all = 0;
            for (int j = 0; j < R; ++j) { all += s_lead[j]; slot += j < first && s_lead[j]; }
            if (f == 0) *n_unique = all;
            if (first == f) { u_eid[slot] = eid; u_cnt[slot] = cnt; }
            u_flat[slot * M + rank] = f;
        }
    } else if (m == 0) {
        int eid = lane < M * 8 ? s_ids[lane] : -1;
        unsigned peers = __match_any_sync(0xffffffffu, eid);
        int first = __ffs(peers) - 1;
        unsigned leaders = __ballot_sync(0xffffffffu, lane < M * 8 && lane == first);
        if (!lane) *n_unique = __popc(leaders);
        if (lane < M * 8) {
            int slot = __popc(leaders & ((1u << first) - 1));
            if (lane == first) {
                u_eid[slot] = eid;
                u_cnt[slot] = __popc(peers);
            }
            u_flat[slot * M + __popc(peers & ((1u << lane) - 1))] = lane;
        }
    }
}

// =============================================================================
// ZERO-SYNC GPU PLE 6-BIT TRELLIS LOOKUP + GPU EMB GATHER + TOP-32 SAMPLER
// Enables chaining ex_mtp2 + PLE + emb + ex_verify3 into ONE SINGLE CUDA GRAPH!
// =============================================================================
struct PleGpuMeta {
    uint64_t shard_offsets[128];
    int64_t  head_offsets[16];
    int64_t  head_vocab_sizes[16];
    int64_t  layer_mult[3];
    float    head_bias[16][128];
    int64_t  rows_per_shard;
    int64_t  eos_token_id;
    int32_t  kbits;          // 6 or 8
};

// GPU PLE 6-bit MUL1 trellis lookup from CUDA-mapped host RAM!
// Grid: dim3(16, M) (16 heads x M tokens), Block: 128 threads (1 thread/dim -> ~3 us total!)
template <int M>
__global__ void q4_ple_gpu_lookup_m_kernel(
    const uint8_t* __restrict__   ram_mapped, // 14.60 GiB ngram_embedding in mapped host RAM
    const PleGpuMeta* __restrict__ meta,
    const int64_t* __restrict__   d_hist,     // [2]: {hist_t2, hist_t1}
    const int32_t* __restrict__   d_toks,     // [M]: {tok0, draft1, draft2, ...}
    float* __restrict__           d_ple_m) {  // [M, 2048]
    const int h = blockIdx.x; // 0..15
    const int m = blockIdx.y; // 0..M-1
    const int i = threadIdx.x; // 0..127

    __shared__ uint16_t raw[1 + 8 * 8];
    const int kb = meta->kbits, row_u16 = 1 + 8 * kb, nw = 8 * kb;
    __shared__ uint32_t sym[128];

    if (i == 0) {
        int64_t t2 = d_hist[0], t1 = d_hist[1];
        int64_t eos = meta->eos_token_id;
        int64_t t0 = 0;
        for (int s = 0; s <= m; ++s) {
            t0 = (int64_t)d_toks[s];
            if (s < m) {
                if (t0 == eos) { t2 = t1 = eos; }
                else { t2 = t1; t1 = t0; }
            }
        }
        int64_t m2 = (t0 * meta->layer_mult[0]) ^ (t1 * meta->layer_mult[1]);
        int64_t m3 = m2 ^ (t2 * meta->layer_mult[2]);
        int64_t mixed = (h < 8) ? m2 : m3;
        int64_t sz = meta->head_vocab_sizes[h];
        int64_t rem = mixed % sz;
        if (rem < 0) rem += sz;
        int64_t gid = rem + meta->head_offsets[h];
        int64_t sh  = gid / meta->rows_per_shard;
        int64_t loc = gid % meta->rows_per_shard;
        if (sh >= 0 && sh < 128) {
            const uint64_t byte_off = meta->shard_offsets[sh] + (uint64_t)loc * row_u16 * 2;
            const uint16_t* src = reinterpret_cast<const uint16_t*>(ram_mapped + byte_off);
            for (int k = 0; k < row_u16; ++k) raw[k] = src[k];
        } else {
            for (int k = 0; k < row_u16; ++k) raw[k] = 0;
        }
    }
    __syncthreads();

    int bit = i * kb;
    int w0  = bit >> 4;
    int w1  = (w0 + 1 == nw) ? 0 : (w0 + 1);
    uint32_t win = (uint32_t)raw[1 + w0] | ((uint32_t)raw[1 + w1] << 16);
    sym[i] = (win >> (bit & 15)) & ((1u << kb) - 1u);
    __syncthreads();

    uint32_t state = 0;
    for (int j = 0; j * kb < 16; ++j) state |= sym[(i - j) & 127] << (j * kb);
    state &= 0xFFFFu;
    uint32_t h2u   = ember::exl3::decode_codebook_x2_u32<2>(state, 0u);
    float val      = __half2float((*reinterpret_cast<half2*>(&h2u)).x);
    float scale    = __half2float(*reinterpret_cast<const half*>(&raw[0]));
    d_ple_m[(size_t)m * 2048 + h * 128 + i] = val * scale + meta->head_bias[h][i];
}

// GPU gather of M BF16 embedding rows from mapped host RAM!
// Grid: dim3(8, M), Block: 256 threads (~2 us total!)
template <int M>
__global__ void q4_gather_emb_m_kernel(
    const uint16_t* __restrict__ embd_mapped,
    const int32_t* __restrict__  d_toks,  // [M]
    uint16_t* __restrict__       d_emb_m) { // [M, 2048]
    int m = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < 2048) {
        int32_t id = d_toks[m];
        d_emb_m[(size_t)m * 2048 + d] = embd_mapped[(size_t)id * 2048 + d];
    }
}

constexpr int kVocab = 248320;
constexpr int kSampleTiles = (kVocab + 1023) / 1024;
static_assert(kSampleTiles <= 256);

__global__ void q4_commit_history(int* last, const int* tokens, int offset, int n) {
    for (int i = 0; i < n; ++i) last[tokens[i]] = offset + i;
}

// Apply penalties before truncation. Row m may see only drafts through m.
__global__ void q4_penalize(float* logits, const int* last, const int* tokens,
                           int offset, float repeat, float presence) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= kVocab) return;
    int m = blockIdx.y;
    int pos = last[id];
    for (int i = 0; i <= m; ++i) if (tokens[i] == id) pos = offset + i;
    if (pos < 0) return;
    float v = logits[m * kVocab + id] - presence;
    if (repeat > 0 && offset + m - pos < 128) v = v > 0 ? v / repeat : v * repeat;
    logits[m * kVocab + id] = v;
}

// A tile may contain ALL global winners, e.g. adjacent digit token IDs.
// Stable descending sorts preserve ascending token IDs on ties.
__global__ void q4_top32_tiles(const float* logits, float* vals, int* ids) {
    using Sort = cub::BlockRadixSort<float, 256, 4, int>;
    __shared__ typename Sort::TempStorage tmp;
    int first = blockIdx.x * 1024 + threadIdx.x * 4;
    float v[4]; int id[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        id[i] = first + i;
        v[i] = id[i] < kVocab ? logits[blockIdx.y * kVocab + id[i]] : -CUDART_INF_F;
    }
    Sort(tmp).SortDescendingBlockedToStriped(v, id);
    if (threadIdx.x < 32) {
        int dst = (blockIdx.y * kSampleTiles + blockIdx.x) * 32 + threadIdx.x;
        vals[dst] = v[0];
        ids[dst] = id[0];
    }
}

// Only the 32 lists with the highest maxima can contribute to the final 32.
__global__ void q4_top32_merge(const float* vals, const int* ids, float* out_v, int* out_id) {
    using Sort = cub::BlockRadixSort<float, 256, 1, int>;
    __shared__ typename Sort::TempStorage tmp;
    int lane = threadIdx.x;
    int at[1] = {int((blockIdx.x * kSampleTiles + lane) * 32)};
    float key[1] = {lane < kSampleTiles ? vals[at[0]] : -CUDART_INF_F};
    Sort(tmp).SortDescending(key, at);
    if (lane >= 32) return;
    int ptr = at[0], id = ids[ptr];
    float val = key[0];
    for (int k = 0; k < 32; ++k) {
        float best = val;
        int winner = id;
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            float v = __shfl_xor_sync(0xffffffffu, best, d);
            int t = __shfl_xor_sync(0xffffffffu, winner, d);
            if (v > best || (v == best && t < winner)) { best = v; winner = t; }
        }
        if (!lane) {
            out_v[blockIdx.x * 32 + k] = best;
            out_id[blockIdx.x * 32 + k] = winner;
        }
        if (id == winner && k < 31) { ++ptr; val = vals[ptr]; id = ids[ptr]; }
    }
}

// FUSED GDN GatedRMSNorm + gdn_o EXL3 suh + Hadamard-128 -> d_xrot_m!
// Each V-head (128 dims) is 1 exact Hadamard-128 block! Saves 30 launches + 30x48KB round-trip!
template <int M>
__global__ void q4_gdn_gated_rmsnorm_rot_in_m_kernel(
    const float* __restrict__    y_m,         // [M, 32, 128]
    const float* __restrict__    z_m,         // [M, 32, 128]
    const uint16_t* __restrict__ norm_w_bf16, // [128]
    const half* __restrict__     o_suh,       // [4096]
    half* __restrict__           x_rot_m,     // [M, 4096]
    float eps) {
    int hv   = blockIdx.x; // 0..31
    int m    = blockIdx.y; // 0..M-1
    int lane = threadIdx.x & 31;
    const float* yh = y_m + ((size_t)m * 32 + hv) * 128;
    const float* zh = z_m + ((size_t)m * 32 + hv) * 128;
    const half*  sh = o_suh + hv * 128;
    float v[4]; float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = yh[lane * 4 + i]; sq += v[i] * v[i]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        float gn = v[i] * inv * bf16_val(norm_w_bf16[d]) * (1.0f / (1.0f + expf(-zh[d])));
        v[i] = gn * __half2float(sh[d]);
    }
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_m + (size_t)m * 4096 + hv * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

// FUSED QSA Causal Attention + sigmoid gate + qsa_o EXL3 suh + 2x Hadamard-128 -> d_xrot_m!
// Saves 10 launches + 10x48KB round-trip!
template <int M>
__global__ void q4_qsa_causal_attn_rot_in_m_devpos_kernel(
    const float* __restrict__   q_m,     // [M, 4096]
    const float* __restrict__   gate_m,  // [M, 4096]
    const half* __restrict__    k_cache,
    const half* __restrict__    v_cache,
    const half* __restrict__    o_suh,   // [4096]
    half* __restrict__          x_rot_m, // [M, 4096]
    const int32_t* __restrict__ d_pos) {
    int m = blockIdx.y;
    int seq_len = (*d_pos) + m + 1;
    int hq   = blockIdx.x;
    int hkv  = hq >> 3;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr float inv_sqrt_dh = 0.0625f;

    float qr[8];
    const float* qptr = q_m + (size_t)m * 4096 + hq * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] = qptr[lane * 8 + i] * inv_sqrt_dh;

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_max = -1e30f, l_sum = 0.0f;
    for (int tok = warp; tok < seq_len; tok += 4) {
        const half* kptr = k_cache + ((size_t)tok * 2 + hkv) * 256 + lane * 8;
        const half* vptr = v_cache + ((size_t)tok * 2 + hkv) * 256 + lane * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], __half2float(kptr[i]), dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float eo = expf(m_max - nm), ec = expf(dot - nm);
        l_sum = l_sum * eo + ec; m_max = nm;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * eo + ec * __half2float(vptr[i]);
    }
    __shared__ float s_m[4], s_l[4], s_acc[4][256];
    if (lane == 0) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    // Warps 0 and 1 handle the two 128-element Hadamard halves of head hq in parallel!
    if (warp < 2) {
        float gm = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = expf(s_m[0]-gm), w1 = expf(s_m[1]-gm), w2 = expf(s_m[2]-gm), w3 = expf(s_m[3]-gm);
        float inv_l = 1.0f / (w0*s_l[0] + w1*s_l[1] + w2*s_l[2] + w3*s_l[3] + 1e-12f);
        const float* gptr = gate_m + (size_t)m * 4096 + hq * 256;
        const half*  sptr = o_suh + hq * 256;
        int half_off = warp * 128;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = half_off + lane * 4 + i;
            float val = (w0*s_acc[0][d] + w1*s_acc[1][d] + w2*s_acc[2][d] + w3*s_acc[3][d]) * inv_l;
            v[i] = (val / (1.0f + expf(-gptr[d]))) * __half2float(sptr[d]);
        }
        ember::exl3::warp_hadamard_128(v);
        half* dst = x_rot_m + (size_t)m * 4096 + hq * 256 + half_off + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
    }
}

} // namespace ember::qwen4
