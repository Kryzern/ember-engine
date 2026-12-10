// Fast vectorized F16 GEMV + fused F16-svh EXL3 + CUDA-Graph-ready device-pos Qwen4 kernels
#pragma once
#include "../exl3/exl3_kernels.cuh"
#include "qwen4_engine.cuh"

namespace ember::qwen4 {

// Vectorized int4 (8 x FP16 per load!) F16 GEMV: y[N] = scale * W_f16[N, K] @ x[K]
// 1 warp (32 lanes) per output row -> 8 warps/block = 8 output rows/block!
// Grid: dim3((N + 7) / 8), Block: 256 threads (8 warps).
// At K=8192 (GatedResidual down): 32 blocks x 8 warps, 32 int4 loads/lane -> ~650+ GB/s!
// At K=256  (GatedResidual up):   1024 blocks x 8 warps, 1 int4 load/lane -> ~700+ GB/s!
template <int ACT_MODE> // 0=none, 1=silu, 2=sigmoid, 3=2*sigmoid
__global__ __launch_bounds__(256)
void q4_f16_matvec_vec8_kernel(
    const half* __restrict__  W, // [N, K], K multiple of 256
    const float* __restrict__ x, // [K]
    float* __restrict__       y, // [N]
    int N, int K, float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int4* wrow = reinterpret_cast<const int4*>(W + (size_t)row * K);
    const int k_vec8 = K >> 3; // number of 8-half (16-byte) chunks

    float acc = 0.0f;
    for (int i = lane; i < k_vec8; i += 32) {
        int4 v = __ldg(wrow + i);
        const half2* h2 = reinterpret_cast<const half2*>(&v);
        const float* xp = x + (i << 3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(h2[j]);
            acc = fmaf(wf.x, xp[j * 2 + 0], acc);
            acc = fmaf(wf.y, xp[j * 2 + 1], acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);

    if (lane == 0) {
        float s = acc * scale;
        if constexpr (ACT_MODE == 1)      s = s / (1.0f + expf(-s));
        else if constexpr (ACT_MODE == 2) s = 1.0f / (1.0f + expf(-s));
        else if constexpr (ACT_MODE == 3) s = 2.0f / (1.0f + expf(-s));
        y[row] = s;
    }
}

// Helper: dot product of 16 int8s (1 int4 load) with 16 floats (4 float4 loads!)
__device__ __forceinline__ float dot16_i8_f32(int4 v, const float* __restrict__ xp) {
    const int8_t* b = reinterpret_cast<const int8_t*>(&v);
    const float4* xf = reinterpret_cast<const float4*>(xp);
    float4 x0 = xf[0], x1 = xf[1], x2 = xf[2], x3 = xf[3];
    float s = fmaf((float)b[0], x0.x, fmaf((float)b[1], x0.y, fmaf((float)b[2], x0.z, (float)b[3] * x0.w)));
    s = fmaf((float)b[4],  x1.x, fmaf((float)b[5],  x1.y, fmaf((float)b[6],  x1.z, fmaf((float)b[7],  x1.w, s))));
    s = fmaf((float)b[8],  x2.x, fmaf((float)b[9],  x2.y, fmaf((float)b[10], x2.z, fmaf((float)b[11], x2.w, s))));
    s = fmaf((float)b[12], x3.x, fmaf((float)b[13], x3.y, fmaf((float)b[14], x3.z, fmaf((float)b[15], x3.w, s))));
    return s;
}

// HC8 INT8 GatedResidual DOWN + optional FUSED inject (saves 80 launches!)
// Grid: has_inject ? 65 : 64 blocks (blocks 0..63 = 256 rows of down; block 64 = 4 rows of inject!), Block: 128 threads
__global__ __launch_bounds__(128)
void q4_hc8_down_silu_kernel(
    const int8_t* __restrict__ W_q,      // [256, 8192]
    const half* __restrict__   W_scales, // [256, 256] (per-32-elem scale)
    const half* __restrict__   W_inject, // [4, 8192] or nullptr
    const float* __restrict__  x,        // [8192]
    float* __restrict__        y,        // [256]
    float* __restrict__        post_out  // [4] or nullptr
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (blockIdx.x == 64) {
        if (!W_inject) return;
        const int4* wrow = reinterpret_cast<const int4*>(W_inject + (size_t)warp * 8192);
        float acc = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < 1024; i += 32) {
            int4 v = __ldg(wrow + i);
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            const float4* xf = reinterpret_cast<const float4*>(x + (i << 3));
            float4 x0 = xf[0], x1 = xf[1];
            float2 w0 = __half22float2(h2[0]), w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]), w3 = __half22float2(h2[3]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
            acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) post_out[warp] = 2.0f / (1.0f + expf(-acc * 0.25f));
        return;
    }

    const int row = blockIdx.x * 4 + warp;
    const int4* wrow = reinterpret_cast<const int4*>(W_q + (size_t)row * 8192);
    const half* srow = W_scales + (size_t)row * 256;

    float acc = 0.0f;
    #pragma unroll 4
    for (int i = lane; i < 512; i += 32) {
        int4 v = __ldg(wrow + i);
        float sc = __half2float(__ldg(srow + (i >> 1)));
        acc = fmaf(dot16_i8_f32(v, x + (i << 4)), sc, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);

    if (lane == 0) {
        float s = acc * 0.25f;
        y[row] = s / (1.0f + expf(-s));
    }
}

// FUSED HC8 INT8 GatedResidual UP + SIGMOID + MIX FINALIZE:
//   h[d] = 0.25 * sum_{s=0..3} sigmoid(W_up_hc8[s*2048 + d, 256] @ t[256]) * Xn[s*2048 + d]
// Eliminates d_gr_w[8192] round-trip AND q4_gr_mix_finalize_kernel launch (81 launches saved)!
// Grid: 256 blocks (8 warps/block = 8 output dims d/block), Block: 256 threads
__global__ __launch_bounds__(256)
void q4_hc8_up_mix_fused_kernel(
    const int8_t* __restrict__ W_q,      // [8192, 256]
    const half* __restrict__   W_scales, // [8192, 8] (per-32-elem scale)
    const float* __restrict__  t,        // [256]
    const float* __restrict__  Xn,       // [4, 2048]
    float* __restrict__        h_out     // [2048]
) {
    // Cache t[256] in shared memory (1 KB) once per block for all 8 warps!
    __shared__ float st[256];
    st[threadIdx.x] = t[threadIdx.x];
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d    = blockIdx.x * 8 + warp;
    if (d >= 2048) return;

    const int half_id = lane >> 4;   // 0 or 1 (processes 2 streams in parallel!)
    const int h_lane  = lane & 15;   // 0..15 -> 16 int4 chunks = 256 elements!
    const float* xp   = st + (h_lane << 4);
    const int sc_idx  = h_lane >> 1; // 0..7

    // Pair 1: streams (0, 1)
    const int row0 = half_id * 2048 + d;
    int4 v0 = __ldg(reinterpret_cast<const int4*>(W_q + (size_t)row0 * 256) + h_lane);
    float a0 = dot16_i8_f32(v0, xp) * __half2float(__ldg(W_scales + (size_t)row0 * 8 + sc_idx));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);

    // Pair 2: streams (2, 3)
    const int row2 = (2 + half_id) * 2048 + d;
    int4 v2 = __ldg(reinterpret_cast<const int4*>(W_q + (size_t)row2 * 256) + h_lane);
    float a2 = dot16_i8_f32(v2, xp) * __half2float(__ldg(W_scales + (size_t)row2 * 8 + sc_idx));
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);

    // Exchange half_id=1 results to lane 0
    float a1 = __shfl_xor_sync(0xFFFFFFFFu, a0, 16);
    float a3 = __shfl_xor_sync(0xFFFFFFFFu, a2, 16);

    if (lane == 0) {
        float w0 = 1.0f / (1.0f + expf(-a0));
        float w1 = 1.0f / (1.0f + expf(-a1));
        float w2 = 1.0f / (1.0f + expf(-a2));
        float w3 = 1.0f / (1.0f + expf(-a3));
        h_out[d] = 0.25f * (w0 * Xn[0 * 2048 + d] + w1 * Xn[1 * 2048 + d] +
                            w2 * Xn[2 * 2048 + d] + w3 * Xn[3 * 2048 + d]);
    }
}

// EXL3 Tensor Core MMA with FUSED F16 svh output multiply (eliminates 320 separate svh launches!)
// Supports BOTH split_k == 1 (fused output Hadamard-128 + F16 svh) and split_k > 1 (atomicAdd partial).
template <int K_BITS, int CB, bool FUSE_OUT_HAD, bool HALF = false>
__global__ __launch_bounds__(256, 6)
void exl3_gemv_mma_f16svh_kernel(
    const half* __restrict__     x_rot_h,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh_f16,
    float* __restrict__          y_out,
    int                          K_dim,
    int                          N_dim,
    int                          split_k) {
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
                if (group == 0) {
                    const half* xptr = x_rot_h + (tk << 4) + (tid4 << 1);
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
            // Issues next tile's __ldg BEFORE decode+MMA to hide HBM latency completely!
            __shared__ uint32_t s_packed[8][tile_u32];
            uint32_t* w_smem = &s_packed[warp][0];
            uint32_t p0 = __ldg(g_tile + lane);
            uint32_t p1 = (lane + 32 < tile_u32) ? __ldg(g_tile + lane + 32) : 0u;
            g_tile += tile_stride;
            #pragma unroll 2
            for (int tk = tk_start; tk < tk_end; ++tk) {
                w_smem[lane] = p0;
                if (lane + 32 < tile_u32) w_smem[lane + 32] = p1;
                // Prefetch next tile into registers while current tile decodes & runs MMA!
                uint32_t n0 = 0u, n1 = 0u;
                if (tk + 1 < tk_end) {
                    n0 = __ldg(g_tile + lane);
                    if (lane + 32 < tile_u32) n1 = __ldg(g_tile + lane + 32);
                    g_tile += tile_stride;
                }
                uint32_t b0 = 0u, b1 = 0u;
                if (group == 0) {
                    const half* xptr = x_rot_h + (tk << 4) + (tid4 << 1);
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
        __shared__ float s_out[128];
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
            for (int i = 0; i < 4; ++i) y_out[col_base + i] = v[i] * __half2float(svh_f16[col_base + i]);
        }
    } else {
        // ZERO-MEMSET, ZERO-ATOMIC deterministic split-K partial store: y_out[blockIdx.y * N_dim + col]!
        if (tid4 == 0) {
            int col0 = tn * 16 + group;
            float* dst = y_out + (size_t)blockIdx.y * N_dim;
            dst[col0]     = d0;
            dst[col0 + 8] = d2;
        }
    }
}

// Deterministic Split-K reduce + Output Hadamard-128 + F16 svh (eliminates 210 cudaMemsetAsync + atomicAdd!)
// Optional FUSED gr_apply: if X_streams != nullptr, also does X[s, d] += post[s] * y[d] (saves 40 launches!)
__global__ void q4_splitk_reduce_rot_out_f16svh_kernel(
    const float* __restrict__ partials,  // [split_k, N]
    const half* __restrict__  svh,       // [N]
    float* __restrict__       y_out,     // [N] (can be nullptr if X_streams != nullptr)
    int N, int split_k,
    float* __restrict__       X_streams = nullptr, // [4, 2048] optional fused gr_apply
    const float* __restrict__ post      = nullptr) {
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(partials + (size_t)s * N + base);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    ember::exl3::warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= __half2float(svh[base + i]);
    if (X_streams) {
        float p0 = post[0], p1 = post[1], p2 = post[2], p3 = post[3];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = base + i;
            X_streams[0 * 2048 + d] += p0 * v[i];
            X_streams[1 * 2048 + d] += p1 * v[i];
            X_streams[2 * 2048 + d] += p2 * v[i];
            X_streams[3 * 2048 + d] += p3 * v[i];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) y_out[base + i] = v[i];
    }
}

// FUSED pair input rotation (2 matrices sharing input x[K_dim], e.g. sh_g+sh_u or qsa_k+qsa_v)
// Optional: if W_gate != nullptr, block (0, 2) computes sigmoid(dot(W_gate, x)) -> gate_out!
// Grid: dim3(K_dim / 128, W_gate ? 3 : 2), Block: 32 threads (or 256 if W_gate? Keep 32: 64 elems/lane!)
__global__ void q4_pair_rot_in_opt_gate_kernel(
    const float* __restrict__ x,        // [K_dim]
    const half* __restrict__  suh0,     // [K_dim]
    const half* __restrict__  suh1,     // [K_dim]
    half* __restrict__        x_rot0,   // [K_dim]
    half* __restrict__        x_rot1,   // [K_dim]
    int K_dim,
    const half* __restrict__  W_gate   = nullptr, // [2048] optional sh_gate
    float* __restrict__       gate_out = nullptr) {
    const int lane = threadIdx.x & 31;
    if (blockIdx.y == 2) {
        if (blockIdx.x != 0 || !W_gate) return;
        const int4* wrow = reinterpret_cast<const int4*>(W_gate);
        float acc = 0.0f;
        for (int i = lane; i < 256; i += 32) {
            int4 v = __ldg(wrow + i);
            const half2* h2 = reinterpret_cast<const half2*>(&v);
            const float4* xf = reinterpret_cast<const float4*>(x + (i << 3));
            float4 x0 = xf[0], x1 = xf[1];
            float2 w0 = __half22float2(h2[0]), w1 = __half22float2(h2[1]);
            float2 w2 = __half22float2(h2[2]), w3 = __half22float2(h2[3]);
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
            acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) *gate_out = 1.0f / (1.0f + expf(-acc));
        return;
    }
    const int blk  = blockIdx.x;
    const int base = blk * 128 + lane * 4;
    const half* suh = (blockIdx.y == 0) ? suh0 : suh1;
    half*       dst = (blockIdx.y == 0) ? x_rot0 : x_rot1;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x[base + i] * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[base + i] = __float2half_rn(v[i]);
}

// FUSED pair EXL3 Split-K MMA (2 matrices of same K_dim, N_dim, K_BITS: blockIdx.z in {0, 1})
// Grid: dim3(N_dim/128, split_k, 2), Block: 256 threads
template <int K_BITS, int CB>
__global__ __launch_bounds__(256, 6)
void exl3_pair_splitk_mma_kernel(
    const half* __restrict__     x_rot0,
    const uint32_t* __restrict__ tr0,
    const half* __restrict__     x_rot1,
    const uint32_t* __restrict__ tr1,
    float* __restrict__          partials0, // [split_k, N_dim]
    float* __restrict__          partials1, // [split_k, N_dim]
    int K_dim, int N_dim, int split_k) {
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8;
    const half*     x_rot_h = (blockIdx.z == 0) ? x_rot0    : x_rot1;
    const uint32_t* trellis = (blockIdx.z == 0) ? tr0       : tr1;
    float*          y_out   = (blockIdx.z == 0) ? partials0 : partials1;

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
            if (group == 0) {
                const half* xptr = x_rot_h + (tk << 4) + (tid4 << 1);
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

    if (tid4 == 0) {
        int col0 = tn * 16 + group;
        float* dst = y_out + (size_t)blockIdx.y * N_dim;
        dst[col0]     = d0;
        dst[col0 + 8] = d2;
    }
}

// FUSED Shared Expert: reduce(sh_g) + had128 + svh_g + reduce(sh_u) + had128 + svh_u + SwiGLU + suh_d + had128 -> x_rot_d!
// Eliminates 4 separate kernels per layer (160 launches saved!)
// Grid: 4 blocks (512 / 128), Block: 32 threads
__global__ void q4_sh_reduce_swiglu_rot_in_kernel(
    const float* __restrict__ part_g,  // [split_k, 512]
    const half* __restrict__  svh_g,   // [512]
    const float* __restrict__ part_u,  // [split_k, 512]
    const half* __restrict__  svh_u,   // [512]
    const half* __restrict__  suh_d,   // [512]
    half* __restrict__        x_rot_d, // [512]
    int split_k) {
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float vg[4] = {0,0,0,0}, vu[4] = {0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float4 pg = *reinterpret_cast<const float4*>(part_g + (size_t)s * 512 + base);
        float4 pu = *reinterpret_cast<const float4*>(part_u + (size_t)s * 512 + base);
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
        float sg = (g / (1.0f + expf(-g))) * u;
        v[i] = sg * __half2float(suh_d[base + i]);
    }
    ember::exl3::warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) x_rot_d[base + i] = __float2half_rn(v[i]);
}

// FUSED Shared Expert down reduce + had128 + svh_d + sh_gate + MoE8 weighted sum + gr_apply(X += post * y)!
// Eliminates 2 separate kernels per layer (80 launches saved!)
// Grid: 16 blocks (2048 / 128), Block: 32 threads
__global__ void q4_sh_d_moe_reduce_gr_apply_kernel(
    const float* __restrict__ part_d,   // [split_k, 2048]
    const half* __restrict__  svh_d,    // [2048]
    const float* __restrict__ sh_gate,  // [1]
    const float* __restrict__ moe_y8,   // [8, 2048]
    const float* __restrict__ topk_w,   // [8]
    const float* __restrict__ post,     // [4]
    float* __restrict__       X_streams,// [4, 2048]
    int split_k) {
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float vd[4] = {0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float4 pd = *reinterpret_cast<const float4*>(part_d + (size_t)s * 2048 + base);
        vd[0] += pd.x; vd[1] += pd.y; vd[2] += pd.z; vd[3] += pd.w;
    }
    ember::exl3::warp_hadamard_128(vd);
    float sg = *sh_gate;
    float p0 = post[0], p1 = post[1], p2 = post[2], p3 = post[3];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = base + i;
        float y = sg * (vd[i] * __half2float(svh_d[d]));
        #pragma unroll
        for (int e = 0; e < 8; ++e) y = fmaf(topk_w[e], moe_y8[e * 2048 + d], y);
        X_streams[0 * 2048 + d] += p0 * y;
        X_streams[1 * 2048 + d] += p1 * y;
        X_streams[2 * 2048 + d] += p2 * y;
        X_streams[3 * 2048 + d] += p3 * y;
    }
}

// FUSED QSA pair K+V split-K reduce -> d_z[0..511] (K) and d_z[512..1023] (V) in 1 launch!
// Grid: dim3(4, 2), Block: 32 threads
__global__ void q4_pair_splitk_reduce_kernel(
    const float* __restrict__ part0, const half* __restrict__ svh0, float* __restrict__ out0,
    const float* __restrict__ part1, const half* __restrict__ svh1, float* __restrict__ out1,
    int N, int split_k) {
    const float* part = (blockIdx.y == 0) ? part0 : part1;
    const half*  svh  = (blockIdx.y == 0) ? svh0  : svh1;
    float*       out  = (blockIdx.y == 0) ? out0  : out1;
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float v[4] = {0,0,0,0};
    for (int s = 0; s < split_k; ++s) {
        float4 p = *reinterpret_cast<const float4*>(part + (size_t)s * N + base);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    ember::exl3::warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) out[base + i] = v[i] * __half2float(svh[base + i]);
}

// FUSED GDN in_proj_a + in_proj_b + A_log/dt_bias -> g_log[32], beta[32] in 1 launch (saves 60 launches!)
// Grid: 32 blocks (1 block per V-head), Block: 128 threads (4 warps)
__global__ __launch_bounds__(128)
void q4_gdn_ab_gates_fused_kernel(
    const half* __restrict__     W_a,         // [32, 2048]
    const half* __restrict__     W_b,         // [32, 2048]
    const float* __restrict__    h,           // [2048]
    const uint16_t* __restrict__ A_log_bf16,  // [32]
    const uint16_t* __restrict__ dt_bias_bf16,// [32]
    float* __restrict__          g_log,       // [32]
    float* __restrict__          beta         // [32]
) {
    const int hv  = blockIdx.x;
    const int tid = threadIdx.x;
    const int4* wa = reinterpret_cast<const int4*>(W_a + (size_t)hv * 2048);
    const int4* wb = reinterpret_cast<const int4*>(W_b + (size_t)hv * 2048);
    float aa = 0.0f, bb = 0.0f;
    // 256 int4 chunks / 128 threads = 2 chunks/thread!
    for (int i = tid; i < 256; i += 128) {
        int4 va = __ldg(wa + i);
        int4 vb = __ldg(wb + i);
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
    #pragma unroll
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
        g_log[hv] = -expf(bf16_val(A_log_bf16[hv])) * sp;
        beta[hv]  = 1.0f / (1.0f + expf(-bv));
    }
}

// Device-pos QSA prep + causal attn (so the ENTIRE 40-layer pass is 100% CUDA-Graph capturable!)
__global__ void q4_qsa_prep_qkv_devpos_kernel(
    const float* __restrict__    q_raw,
    const float* __restrict__    k_raw,
    const float* __restrict__    v_raw,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    float* __restrict__          q_out,
    float* __restrict__          gate_out,
    half* __restrict__           k_cache,
    half* __restrict__           v_cache,
    const int32_t* __restrict__  d_pos,
    float eps) {
    int pos  = *d_pos;
    int b    = blockIdx.x;
    int lane = threadIdx.x & 31;
    if (b < 16) {
        const float* qr = q_raw + (size_t)b * 512;
        const float* gr = qr + 256;
        float qv[8]; float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { qv[i] = qr[lane*8 + i]; sq += qv[i]*qv[i]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
        __shared__ float sqs[256];
        float* go = gate_out + b * 256;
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
        sqs[lane]      = x0 * c - x1 * s;
        sqs[lane + 32] = x1 * c + x0 * s;
        __syncwarp();
        float* qo = q_out + b * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qo[lane * 8 + i] = sqs[lane * 8 + i];
    } else {
        int hkv = b - 16;
        const float* kr = k_raw + hkv * 256;
        const float* vr = v_raw + hkv * 256;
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
        sk[lane]      = x0 * c - x1 * s;
        sk[lane + 32] = x1 * c + x0 * s;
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

__global__ void q4_qsa_causal_attn_devpos_kernel(
    const float* __restrict__   q,
    const float* __restrict__   gate,
    const half* __restrict__    k_cache,
    const half* __restrict__    v_cache,
    float* __restrict__         y_out,
    const int32_t* __restrict__ d_pos) {
    int seq_len = (*d_pos) + 1;
    int hq   = blockIdx.x;
    int hkv  = hq >> 3;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    constexpr float inv_sqrt_dh = 0.0625f;

    float qr[8];
    const float* qptr = q + hq * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) qr[i] = qptr[lane * 8 + i] * inv_sqrt_dh;

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_max  = -1e30f;
    float l_sum  = 0.0f;

    for (int tok = warp; tok < seq_len; tok += 4) {
        const half* kptr = k_cache + ((size_t)tok * 2 + hkv) * 256 + lane * 8;
        const half* vptr = v_cache + ((size_t)tok * 2 + hkv) * 256 + lane * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qr[i], __half2float(kptr[i]), dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float nm = fmaxf(m_max, dot);
        float eo = expf(m_max - nm);
        float ec = expf(dot - nm);
        l_sum = l_sum * eo + ec;
        m_max = nm;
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
        const float* gptr = gate + hq * 256;
        float* yptr       = y_out + hq * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            float val = (w0*s_acc[0][d] + w1*s_acc[1][d] + w2*s_acc[2][d] + w3*s_acc[3][d]) * inv_l;
            yptr[d] = val / (1.0f + expf(-gptr[d]));
        }
    }
}

__global__ void q4_inc_pos_kernel(int32_t* d_pos) { (*d_pos)++; }

} // namespace ember::qwen4
