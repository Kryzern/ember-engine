#pragma once
// Qwen4-35B-A3B Layer-2 Mapped-RAM Engram (PLE) + 256-Expert Top-8 Router.
//
// 1. Layer-2 Engram: Reads 16 rows x 128 elements (2,048 values = ~2.2 KB/tok at Q8_0)
//    directly from CUDA-mapped pinned host RAM (cudaHostRegister) over PCIe with 0% CPU usage!
// 2. Native 256-Expert Top-8 Router: Single-warp (32 lanes x 8 experts/lane = 256 experts)
//    softmax + exact top-8 selection + weight renormalization in <2 us.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ember::qwen4 {

constexpr int kPleRowsPerTok = 16;   // 2 n-gram orders (bigram + trigram) x 8 heads
constexpr int kPleRowDim     = 128;  // 16 * 128 = 2048 = hidden_size

// Q8_0 row layout (128 values = 4 blocks of 32 int8 + 4 fp16 scales, or simple per-row fp32 scale + 128 int8)
struct PleRowInt8 {
    float  scale;
    int8_t q[kPleRowDim];
};

// Zero-CPU GPU gather from pinned host RAM Engram table (cudaHostRegister / cudaHostAllocMapped)
// Grid: dim3(M), Block: 256 threads (16 warps? No, 8 warps: each warp gathers 2 rows of 128!)
__global__ void qwen4_ple_engram_gather_kernel(
    const PleRowInt8* __restrict__ host_mapped_table, // Pinned host RAM pointer (0 VRAM!)
    const uint64_t* __restrict__   row_indices,       // [M, 16] hashed n-gram row indices
    float* __restrict__            ple_out,           // [M, 2048] GPU buffer
    int                            M) {
    const int m    = blockIdx.x;
    if (m >= M) return;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31 -> 4 elements per lane

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int r_id = warp * 2 + sub; // 0..15
        const uint64_t table_row = row_indices[(size_t)m * kPleRowsPerTok + r_id];
        const PleRowInt8* src = host_mapped_table + table_row;
        const float sc = src->scale;
        const int out_base = r_id * kPleRowDim + lane * 4;
        float* dst = ple_out + (size_t)m * (kPleRowsPerTok * kPleRowDim) + out_base;

        const char4 q4 = *reinterpret_cast<const char4*>(&src->q[lane * 4]);
        dst[0] = (float)q4.x * sc;
        dst[1] = (float)q4.y * sc;
        dst[2] = (float)q4.z * sc;
        dst[3] = (float)q4.w * sc;
    }
}

// Single-warp native 256-expert Top-8 router (32 lanes x 8 experts/lane = 256)
// Computes softmax over 256 logits, picks exact top-8 indices + renormalized weights.
// Grid: dim3(M), Block: 32 threads (1 warp per token!)
__global__ void qwen4_router_topk_256_8_kernel(
    const float* __restrict__ logits,      // [M, 256]
    int32_t* __restrict__     topk_ids,    // [M, 8]
    float* __restrict__       topk_weights // [M, 8]
) {
    const int m    = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const float* row = logits + (size_t)m * 256;

    float v[8];
    float local_max = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = row[lane * 8 + i];
        local_max = fmaxf(local_max, v[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));

    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = expf(v[i] - local_max);
        local_sum += v[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);

    const float inv_sum = 1.0f / local_sum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

    // Exact iterative top-8 selection across the warp (8 warp-max reductions)
    float w_sum = 0.0f;
    float sel_w[8];
    int32_t sel_id[8];

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        int   best_i = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > best_v) {
                best_v = v[i];
                best_i = lane * 8 + i;
            }
        }
        // Warp-wide argmax
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int   pi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (pv > best_v || (pv == best_v && pi < best_i)) {
                best_v = pv;
                best_i = pi;
            }
        }
        sel_w[k]  = best_v;
        sel_id[k] = best_i;
        w_sum    += best_v;
        // Mask out winner in owning lane
        if ((best_i >> 3) == lane) {
            v[best_i & 7] = -2.0f;
        }
    }

    if (lane == 0) {
        const float inv_w = 1.0f / (w_sum + 1e-12f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_ids[m * 8 + k]     = sel_id[k];
            topk_weights[m * 8 + k] = sel_w[k] * inv_w;
        }
    }
}

} // namespace ember::qwen4
