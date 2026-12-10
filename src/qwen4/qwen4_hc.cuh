#pragma once
// Qwen4-35B-A3B 4-Stream Hyper-Connections (hc_count=4, D=2048).
// Fuses pre-op stream read + RMSNorm and post-op 4x4 stream mixing + residual injection.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ember::qwen4 {

// Pre-op: h_in[m, d] = RMSNorm(sum_{s=0..3} alpha_in[m, s] * X[m, s, d]) * norm_w[d]
// Grid: dim3(M), Block: 256 threads (D=2048 -> 8 floats/thread)
__global__ void qwen4_hc_read_rmsnorm_kernel(
    const float* __restrict__ X,         // [M, 4, D]
    const float* __restrict__ alpha_in,  // [M, 4]
    const float* __restrict__ norm_w,    // [D]
    float* __restrict__       h_in,      // [M, D]
    int                       D,
    float                     eps) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;

    const float a0 = alpha_in[m * 4 + 0];
    const float a1 = alpha_in[m * 4 + 1];
    const float a2 = alpha_in[m * 4 + 2];
    const float a3 = alpha_in[m * 4 + 3];

    const float* x0 = X + ((size_t)m * 4 + 0) * D;
    const float* x1 = X + ((size_t)m * 4 + 1) * D;
    const float* x2 = X + ((size_t)m * 4 + 2) * D;
    const float* x3 = X + ((size_t)m * 4 + 3) * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = a0 * x0[d] + a1 * x1[d] + a2 * x2[d] + a3 * x3[d];
        h_in[(size_t)m * D + d] = v;
        sum_sq += v * v;
    }

    // Block reduction for RMS
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    __shared__ float s_warp[8];
    if ((tid & 31) == 0) s_warp[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid < 8) {
        float val = s_warp[tid];
        for (int off = 4; off > 0; off >>= 1)
            val += __shfl_xor_sync(0xFFu, val, off);
        if (tid == 0) s_warp[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    for (int d = tid; d < D; d += blockDim.x) {
        h_in[(size_t)m * D + d] = h_in[(size_t)m * D + d] * inv_rms * norm_w[d];
    }
}

// FUSED Pre-op: HC 4-stream read + RMSNorm + Hadamard-128 -> FP16 x_rot_h!
// Eliminates 80 separate exl3_rotate_input_f16 launches AND 160 global memory round-trips!
// Grid: dim3(M), Block: 512 threads (16 warps x 128 elements = 2048!)
__global__ void qwen4_hc_read_rmsnorm_had128_f16_kernel(
    const float* __restrict__ X,         // [M, 4, 2048]
    const float* __restrict__ alpha_in,  // [M, 4]
    const float* __restrict__ norm_w,    // [2048]
    const float* __restrict__ suh,       // [2048] or nullptr
    half* __restrict__        x_rot_h,   // [M, 2048] FP16 ready for EXL3 MMA!
    float                     eps) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5; // 0..15 (16 blocks of 128 = 2048!)
    const int lane = tid & 31; // 4 elements/lane

    const float a0 = alpha_in[m * 4 + 0];
    const float a1 = alpha_in[m * 4 + 1];
    const float a2 = alpha_in[m * 4 + 2];
    const float a3 = alpha_in[m * 4 + 3];

    const int base = warp * 128 + lane * 4;
    const float* x0 = X + ((size_t)m * 4 + 0) * 2048 + base;
    const float* x1 = X + ((size_t)m * 4 + 1) * 2048 + base;
    const float* x2 = X + ((size_t)m * 4 + 2) * 2048 + base;
    const float* x3 = X + ((size_t)m * 4 + 3) * 2048 + base;

    float v[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = a0 * x0[i] + a1 * x1[i] + a2 * x2[i] + a3 * x3[i];
        sum_sq += v[i] * v[i];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    __shared__ float s_warp[16];
    if (lane == 0) s_warp[warp] = sum_sq;
    __syncthreads();
    if (tid < 16) {
        float val = s_warp[tid];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1)
            val += __shfl_xor_sync(0xFFFFu, val, off);
        if (tid == 0) s_warp[0] = rsqrtf(val * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float s = suh ? suh[base + i] : 1.0f;
        v[i] = v[i] * inv_rms * norm_w[base + i] * s;
    }

    // Inline warp Hadamard-128 in registers (zero smem!)
    float t0 = v[0] + v[1], t1 = v[0] - v[1];
    float t2 = v[2] + v[3], t3 = v[2] - v[3];
    v[0] = t0 + t2; v[1] = t1 + t3;
    v[2] = t0 - t2; v[3] = t1 - t3;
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
    half* dst = x_rot_h + (size_t)m * 2048 + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i] * inv_sqrt128);
}

// Post-op: X_out[m, s, d] = sum_{j=0..3} H_mix[m, s, j] * X[m, j, d] + beta_out[m, s] * y[m, d]
// Grid: dim3(M), Block: 256 threads
__global__ void qwen4_hc_mix_inject_kernel(
    const float* __restrict__ X,         // [M, 4, D]
    const float* __restrict__ y,         // [M, D]
    const float* __restrict__ H_mix,     // [M, 4, 4]
    const float* __restrict__ beta_out,  // [M, 4]
    float* __restrict__       X_out,     // [M, 4, D] (may alias X)
    int                       D) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;

    float H[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) H[i] = H_mix[m * 16 + i];
    float b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = beta_out[m * 4 + i];

    const float* x0 = X + ((size_t)m * 4 + 0) * D;
    const float* x1 = X + ((size_t)m * 4 + 1) * D;
    const float* x2 = X + ((size_t)m * 4 + 2) * D;
    const float* x3 = X + ((size_t)m * 4 + 3) * D;
    const float* ym = y + (size_t)m * D;

    float* o0 = X_out + ((size_t)m * 4 + 0) * D;
    float* o1 = X_out + ((size_t)m * 4 + 1) * D;
    float* o2 = X_out + ((size_t)m * 4 + 2) * D;
    float* o3 = X_out + ((size_t)m * 4 + 3) * D;

    for (int d = tid; d < D; d += blockDim.x) {
        const float v0 = x0[d], v1 = x1[d], v2 = x2[d], v3 = x3[d];
        const float yv = ym[d];
        o0[d] = H[ 0]*v0 + H[ 1]*v1 + H[ 2]*v2 + H[ 3]*v3 + b[0]*yv;
        o1[d] = H[ 4]*v0 + H[ 5]*v1 + H[ 6]*v2 + H[ 7]*v3 + b[1]*yv;
        o2[d] = H[ 8]*v0 + H[ 9]*v1 + H[10]*v2 + H[11]*v3 + b[2]*yv;
        o3[d] = H[12]*v0 + H[13]*v1 + H[14]*v2 + H[15]*v3 + b[3]*yv;
    }
}

} // namespace ember::qwen4
