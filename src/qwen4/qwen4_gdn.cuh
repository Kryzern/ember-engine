#pragma once
// Qwen4-35B-A3B Gated DeltaNet (30 layers):
//   16 K-heads (d_k=128), 32 V-heads (d_v=128, GQA 2:1), FP32 recurrent state S[32, 128, 128].
//
// Key optimization: Single-pass fused recurrent kernel!
// Each block handles (1 V-head, 8 rows of d_v) -> 32 * 16 = 512 blocks (saturates all 70 SMs!).
// Each warp (32 lanes) owns 2 rows of d_v (each lane holds 4 elements of d_k=128 in registers).
// For M=1..8 verify tokens, S is loaded ONCE from VRAM, updated across all M steps in registers,
// and written ONCE back to VRAM (8x tokens for 1x state bandwidth!).

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace ember::qwen4 {

constexpr int kGdnNumKHeads = 16;
constexpr int kGdnNumVHeads = 32;
constexpr int kGdnHeadDim   = 128;

// Fused Gated Delta Rule step for M_STEPS in [1..8]:
//   For each token m in 0..M_STEPS-1:
//     S <- exp(g[m, hv]) * S
//     v_pred = S @ k_norm[m, hk]
//     delta  = beta[m, hv] * (v[m, hv] - v_pred)
//     S <- S + outer(delta, k_norm[m, hk])
//     y[m, hv] = S @ q_norm[m, hk]
//
// State layout: S[hv, dv, dk] = [32, 128, 128] float32 (2.0 MiB per layer, 60 MiB for 30 layers).
// Grid: dim3(kGdnHeadDim / 8, kGdnNumVHeads) = (16, 32) = 512 blocks.
// Block: 128 threads (4 warps; each warp handles 2 rows of d_v).
template <int M_STEPS>
__global__ __launch_bounds__(128)
void qwen4_gdn_step_kernel(
    float* __restrict__       S,        // [32, 128, 128] in/out FP32 state
    const float* __restrict__ q,        // [M_STEPS, 16, 128] (pre-L2-norm or raw; normalized inline!)
    const float* __restrict__ k,        // [M_STEPS, 16, 128]
    const float* __restrict__ v,        // [M_STEPS, 32, 128]
    const float* __restrict__ g_log,    // [M_STEPS, 32] log-decay (negative float32)
    const float* __restrict__ beta,     // [M_STEPS, 32] sigmoid gate in (0, 1)
    float* __restrict__       y_out,    // [M_STEPS, 32, 128]
    bool                      l2_norm_qk) {
    const int hv     = blockIdx.y;
    const int hk     = hv >> 1; // 32 V-heads share 16 K-heads (2:1)
    const int dv_blk = blockIdx.x * 8;
    const int warp   = threadIdx.x >> 5; // 0..3
    const int lane   = threadIdx.x & 31; // 0..31 -> 4 dk elements: lane*4 .. lane*4+3

    const int dv0 = dv_blk + warp * 2 + 0;
    const int dv1 = dv_blk + warp * 2 + 1;
    const int dk0 = lane * 4;

    float* s_row0 = S + ((size_t)hv * kGdnHeadDim + dv0) * kGdnHeadDim + dk0;
    float* s_row1 = S + ((size_t)hv * kGdnHeadDim + dv1) * kGdnHeadDim + dk0;

    // 1. Load 2 rows of S (4 floats each = 1 float4 per row) ONCE into registers
    float4 sr0 = *reinterpret_cast<const float4*>(s_row0);
    float4 sr1 = *reinterpret_cast<const float4*>(s_row1);

    constexpr float inv_sqrt_dk = 0.08838834764831845f; // 1 / sqrt(128)

    #pragma unroll
    for (int m = 0; m < M_STEPS; ++m) {
        const float* q_ptr = q + ((size_t)m * kGdnNumKHeads + hk) * kGdnHeadDim + dk0;
        const float* k_ptr = k + ((size_t)m * kGdnNumKHeads + hk) * kGdnHeadDim + dk0;
        float4 qv = *reinterpret_cast<const float4*>(q_ptr);
        float4 kv = *reinterpret_cast<const float4*>(k_ptr);

        if (l2_norm_qk) {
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
        }

        const float decay = expf(g_log[m * kGdnNumVHeads + hv]);
        const float bval  = beta[m * kGdnNumVHeads + hv];
        const float v0    = v[((size_t)m * kGdnNumVHeads + hv) * kGdnHeadDim + dv0];
        const float v1    = v[((size_t)m * kGdnNumVHeads + hv) * kGdnHeadDim + dv1];

        // Decay S in registers
        sr0.x *= decay; sr0.y *= decay; sr0.z *= decay; sr0.w *= decay;
        sr1.x *= decay; sr1.y *= decay; sr1.z *= decay; sr1.w *= decay;

        // v_pred = dot(sr, k)
        float vp0 = sr0.x*kv.x + sr0.y*kv.y + sr0.z*kv.z + sr0.w*kv.w;
        float vp1 = sr1.x*kv.x + sr1.y*kv.y + sr1.z*kv.z + sr1.w*kv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vp0 += __shfl_xor_sync(0xFFFFFFFFu, vp0, off);
            vp1 += __shfl_xor_sync(0xFFFFFFFFu, vp1, off);
        }

        // Delta rank-1 update in registers
        const float d0 = bval * (v0 - vp0);
        const float d1 = bval * (v1 - vp1);
        sr0.x = fmaf(d0, kv.x, sr0.x); sr0.y = fmaf(d0, kv.y, sr0.y);
        sr0.z = fmaf(d0, kv.z, sr0.z); sr0.w = fmaf(d0, kv.w, sr0.w);
        sr1.x = fmaf(d1, kv.x, sr1.x); sr1.y = fmaf(d1, kv.y, sr1.y);
        sr1.z = fmaf(d1, kv.z, sr1.z); sr1.w = fmaf(d1, kv.w, sr1.w);

        // Output y = dot(sr, q)
        float yo0 = sr0.x*qv.x + sr0.y*qv.y + sr0.z*qv.z + sr0.w*qv.w;
        float yo1 = sr1.x*qv.x + sr1.y*qv.y + sr1.z*qv.z + sr1.w*qv.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            yo0 += __shfl_xor_sync(0xFFFFFFFFu, yo0, off);
            yo1 += __shfl_xor_sync(0xFFFFFFFFu, yo1, off);
        }

        if (lane == 0) {
            y_out[((size_t)m * kGdnNumVHeads + hv) * kGdnHeadDim + dv0] = yo0;
            y_out[((size_t)m * kGdnNumVHeads + hv) * kGdnHeadDim + dv1] = yo1;
        }
    }

    // 2. Write updated S back ONCE
    *reinterpret_cast<float4*>(s_row0) = sr0;
    *reinterpret_cast<float4*>(s_row1) = sr1;
}

} // namespace ember::qwen4
