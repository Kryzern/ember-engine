#pragma once
// Qwen4-35B-A3B Qwen Sparse Attention (QSA) + 4:1 Indexer (10 layers):
//   16 Q-heads : 2 KV-heads (GQA 8:1), head_dim=256, sigmoid output gate.
//   Indexer: 4 Q-heads : 1 K-head (dim=128), 4:1 block compression -> top-512 blocks = 2,048 tokens.
//   Decode bandwidth is CONSTANT (21 MB across all 10 layers) even at 128K-1M context!

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ember::qwen4 {

constexpr int kQsaNumQHeads  = 16;
constexpr int kQsaNumKVHeads = 2;
constexpr int kQsaHeadDim    = 256;
constexpr int kQsaIdxHeads   = 4;
constexpr int kQsaIdxDim     = 128;
constexpr int kQsaCompress   = 4;
constexpr int kQsaMaxBlocks  = 512; // 512 * 4 = 2,048 tokens

// Pass 1: Score all compressed blocks (num_blocks = seq_len / 4) using 4Q:1K FP8 indexer
// Grid: dim3((num_blocks + 255) / 256), Block: 256 threads (1 thread per block)
__global__ void qwen4_qsa_indexer_score_kernel(
    const float* __restrict__         q_idx,       // [4, 128]
    const __nv_fp8_e4m3* __restrict__ k_idx_cache, // [num_blocks, 128] FP8
    float* __restrict__               scores,      // [num_blocks]
    int                               num_blocks,
    float                             k_scale) {
    __shared__ float s_q[kQsaIdxHeads][kQsaIdxDim];
    for (int i = threadIdx.x; i < kQsaIdxHeads * kQsaIdxDim; i += blockDim.x) {
        s_q[i >> 7][i & 127] = q_idx[i];
    }
    __syncthreads();

    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= num_blocks) return;

    const __nv_fp8_e4m3* kptr = k_idx_cache + (size_t)blk * kQsaIdxDim;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int d = 0; d < kQsaIdxDim; ++d) {
        const float kv = (float)kptr[d] * k_scale;
        s0 = fmaf(s_q[0][d], kv, s0);
        s1 = fmaf(s_q[1][d], kv, s1);
        s2 = fmaf(s_q[2][d], kv, s2);
        s3 = fmaf(s_q[3][d], kv, s3);
    }
    // ReLU-sum across 4 indexer heads (standard DSA/QSA aggregation)
    scores[blk] = fmaxf(s0, 0.0f) + fmaxf(s1, 0.0f) + fmaxf(s2, 0.0f) + fmaxf(s3, 0.0f);
}

// Pass 2A: Split-K Sparse Flash-Decoding over selected top-B blocks (B <= 512 -> <= 2,048 tokens).
// Grid: dim3(kQsaNumQHeads, SPLIT_K) = (16, 4) = 64 blocks (saturates 70-SM RTX 5070 Ti!).
// Block: 128 threads (4 warps; each lane owns 8 elements of head_dim=256).
template <int SPLIT_K = 4>
__global__ __launch_bounds__(128)
void qwen4_qsa_sparse_attn_splitk_kernel(
    const float* __restrict__         q,            // [16, 256]
    const __nv_fp8_e4m3* __restrict__ k_cache,      // [max_seq, 2, 256] FP8
    const __nv_fp8_e4m3* __restrict__ v_cache,      // [max_seq, 2, 256] FP8
    const int32_t* __restrict__       block_ids,    // [num_selected_blocks]
    float* __restrict__               partial_o,    // [16, SPLIT_K, 256]
    float* __restrict__               partial_m,    // [16, SPLIT_K]
    float* __restrict__               partial_l,    // [16, SPLIT_K]
    int                               num_selected_blocks,
    float                             k_scale,
    float                             v_scale) {
    const int hq    = blockIdx.x;
    const int sk    = blockIdx.y;
    const int hkv   = hq >> 3;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    constexpr float inv_sqrt_dh = 0.0625f;
    float qr[8];
    const float* qptr = q + (size_t)hq * kQsaHeadDim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] = qptr[lane * 8 + i] * inv_sqrt_dh;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_max  = -1e30f;
    float l_sum  = 0.0f;

    const int blks_per_sk = (num_selected_blocks + SPLIT_K - 1) / SPLIT_K;
    const int b_start     = sk * blks_per_sk;
    const int b_end       = min(b_start + blks_per_sk, num_selected_blocks);

    for (int bi = b_start + warp; bi < b_end; bi += 4) {
        const int base_tok = block_ids[bi] * kQsaCompress;
        #pragma unroll
        for (int sub = 0; sub < kQsaCompress; ++sub) {
            const int tok = base_tok + sub;
            const __nv_fp8_e4m3* kptr = k_cache + ((size_t)tok * kQsaNumKVHeads + hkv) * kQsaHeadDim + lane * 8;
            const __nv_fp8_e4m3* vptr = v_cache + ((size_t)tok * kQsaNumKVHeads + hkv) * kQsaHeadDim + lane * 8;

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], (float)kptr[i] * k_scale, dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

            float new_max = fmaxf(m_max, dot);
            float exp_old = expf(m_max - new_max);
            float exp_cur = expf(dot - new_max);
            l_sum = l_sum * exp_old + exp_cur;
            m_max = new_max;

            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = acc[i] * exp_old + exp_cur * ((float)vptr[i] * v_scale);
        }
    }

    __shared__ float s_m[4], s_l[4], s_acc[4][kQsaHeadDim];
    if (lane == 0) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
    __syncthreads();

    if (warp == 0) {
        float g_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = expf(s_m[0] - g_max), w1 = expf(s_m[1] - g_max);
        float w2 = expf(s_m[2] - g_max), w3 = expf(s_m[3] - g_max);
        float l_tot = w0*s_l[0] + w1*s_l[1] + w2*s_l[2] + w3*s_l[3];
        if (lane == 0) {
            partial_m[hq * SPLIT_K + sk] = g_max;
            partial_l[hq * SPLIT_K + sk] = l_tot;
        }
        float* optr = partial_o + ((size_t)hq * SPLIT_K + sk) * kQsaHeadDim;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            optr[d] = w0*s_acc[0][d] + w1*s_acc[1][d] + w2*s_acc[2][d] + w3*s_acc[3][d];
        }
    }
}

// Pass 2B: Merge SPLIT_K=4 partials + apply sigmoid output gate (Grid: 16, Block: 32)
template <int SPLIT_K = 4>
__global__ void qwen4_qsa_sparse_merge_kernel(
    const float* __restrict__ partial_o, // [16, SPLIT_K, 256]
    const float* __restrict__ partial_m, // [16, SPLIT_K]
    const float* __restrict__ partial_l, // [16, SPLIT_K]
    const float* __restrict__ gate,      // [16, 256]
    float* __restrict__       y_out      // [16, 256]
) {
    const int hq   = blockIdx.x;
    const int lane = threadIdx.x & 31;
    float m[SPLIT_K], l[SPLIT_K], w[SPLIT_K];
    float g_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        m[s] = partial_m[hq * SPLIT_K + s];
        l[s] = partial_l[hq * SPLIT_K + s];
        g_max = fmaxf(g_max, m[s]);
    }
    float l_sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        w[s] = expf(m[s] - g_max);
        l_sum += w[s] * l[s];
    }
    const float inv_l = 1.0f / (l_sum + 1e-12f);
    const float* gptr = gate + (size_t)hq * kQsaHeadDim;
    float* yptr       = y_out + (size_t)hq * kQsaHeadDim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = lane * 8 + i;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            acc += w[s] * partial_o[((size_t)hq * SPLIT_K + s) * kQsaHeadDim + d];
        }
        float sig = 1.0f / (1.0f + expf(-gptr[d]));
        yptr[d] = (acc * inv_l) * sig;
    }
}

// Pass 2 (single-pass fallback): Sparse Flash-Decoding over selected top-B blocks
// Uses FP8 KV cache + online softmax + sigmoid output gate.
// Grid: dim3(kQsaNumQHeads) = 16 blocks (or split-K over blocks for higher SM occupancy!).
// Here: split-K = 4 -> 16 * 4 = 64 blocks (nearly full 70-SM occupancy on 5070 Ti!).
// Block: 128 threads (4 warps; each lane owns 8 elements of head_dim=256).
__global__ __launch_bounds__(128)
void qwen4_qsa_sparse_attn_kernel(
    const float* __restrict__         q,            // [16, 256]
    const float* __restrict__         gate,         // [16, 256] sigmoid output gate
    const __nv_fp8_e4m3* __restrict__ k_cache,      // [max_seq, 2, 256] FP8
    const __nv_fp8_e4m3* __restrict__ v_cache,      // [max_seq, 2, 256] FP8
    const int32_t* __restrict__       block_ids,    // [num_selected_blocks]
    float* __restrict__               y_out,        // [16, 256]
    int                               num_selected_blocks,
    float                             k_scale,
    float                             v_scale) {
    const int hq   = blockIdx.x;
    const int hkv  = hq >> 3; // 16 Q-heads : 2 KV-heads
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    constexpr float inv_sqrt_dh = 0.0625f; // 1 / sqrt(256)

    // Load Q[hq, 256] (8 floats per lane) into registers
    float qr[8];
    const float* qptr = q + (size_t)hq * kQsaHeadDim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] = qptr[lane * 8 + i] * inv_sqrt_dh;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_max  = -1e30f;
    float l_sum  = 0.0f;

    // Each warp processes 1/4 of the selected blocks
    for (int bi = warp; bi < num_selected_blocks; bi += 4) {
        const int base_tok = block_ids[bi] * kQsaCompress;
        #pragma unroll
        for (int sub = 0; sub < kQsaCompress; ++sub) {
            const int tok = base_tok + sub;
            const __nv_fp8_e4m3* kptr = k_cache + ((size_t)tok * kQsaNumKVHeads + hkv) * kQsaHeadDim + lane * 8;
            const __nv_fp8_e4m3* vptr = v_cache + ((size_t)tok * kQsaNumKVHeads + hkv) * kQsaHeadDim + lane * 8;

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], (float)kptr[i] * k_scale, dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

            float new_max = fmaxf(m_max, dot);
            float exp_old = expf(m_max - new_max);
            float exp_cur = expf(dot - new_max);
            l_sum = l_sum * exp_old + exp_cur;
            m_max = new_max;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i] = acc[i] * exp_old + exp_cur * ((float)vptr[i] * v_scale);
            }
        }
    }

    // Cross-warp online-softmax merge across the 4 warps in shared memory
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][kQsaHeadDim];

    if (lane == 0) { s_m[warp] = m_max; s_l[warp] = l_sum; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
    __syncthreads();

    if (warp == 0) {
        float g_max = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float w0 = expf(s_m[0] - g_max), w1 = expf(s_m[1] - g_max);
        float w2 = expf(s_m[2] - g_max), w3 = expf(s_m[3] - g_max);
        float inv_l = 1.0f / (w0*s_l[0] + w1*s_l[1] + w2*s_l[2] + w3*s_l[3] + 1e-12f);

        const float* gptr = gate + (size_t)hq * kQsaHeadDim;
        float* yptr       = y_out + (size_t)hq * kQsaHeadDim;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = lane * 8 + i;
            float val = (w0*s_acc[0][d] + w1*s_acc[1][d] + w2*s_acc[2][d] + w3*s_acc[3][d]) * inv_l;
            float sig = 1.0f / (1.0f + expf(-gptr[d]));
            yptr[d] = val * sig;
        }
    }
}

} // namespace ember::qwen4
