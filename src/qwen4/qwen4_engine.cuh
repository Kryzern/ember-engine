#pragma once
// Ember Qwen4-35B-A3B Complete End-to-End 40-Layer EXL3 Executor (RTX 5070 Ti 16 GB, zero-spill).
// Implements the exact Qwen4-35B-A3B forward pass:
//   - ExpandStreams (4 FP32 streams [4, 2048] from pinned-RAM BF16 embed_tokens)
//   - GatedResidual (exact low-rank 256 sigmoid mix + 2*sigmoid inject + final collapse)
//   - Layer-1 PLE Engram (exact 16-head n-gram hash + 6-bit MUL1 trellis row decode + dilated conv1d)
//   - 30x Gated DeltaNet (in_proj_qkv + causal conv1d + SiLU + A_log/dt_bias + FP32 delta rule + sigmoid GatedRMSNorm)
//   - 10x Qwen Sparse Attention (interleaved Q+gate, q_norm/k_norm (1+w), 25% partial RoPE, causal FP16 KV)
//   - 40x 256-Expert Top-8 SwiGLU MoE (3.0 / 3.5 bpw EXL3) + Gated Shared Expert (7.0 bpw EXL3)
//   - Final hyper_connection_mixer -> 248,320 LM Head (8.0 bpw EXL3) -> greedy / temperature+top-p sampler

#include "../exl3/exl3_kernels.cuh"
#include "qwen4_loader.hpp"
#include "qwen4_gdn.cuh"
#include "qwen4_engram_router.cuh"
#include "qwen4_mrope.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace ember::qwen4 {

// -----------------------------------------------------------------------------
// Helper device kernels for exact Qwen4-35B-A3B math (M=1 decode / prefill step)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float bf16_val(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

// 1. Expand BF16 embedding [2048] -> 4 identical FP32 streams [4, 2048]
__global__ void q4_expand_streams_kernel(const uint16_t* __restrict__ emb_bf16, float* __restrict__ X) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < 2048) {
        float v = bf16_val(emb_bf16[d]);
        X[0 * 2048 + d] = v;
        X[1 * 2048 + d] = v;
        X[2 * 2048 + d] = v;
        X[3 * 2048 + d] = v;
    }
}

// 2. Grouped RMSNorm (1 + w) on [H, D] FP32 -> [H, D] FP32 (w is F16 or BF16)
template <bool W_IS_F16, bool ADD_ONE>
__global__ void q4_grouped_rmsnorm_kernel(
    const float* __restrict__ x,
    const void* __restrict__  w_raw,
    float* __restrict__       out,
    int H, int D, float eps) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    const float* xh = x + (size_t)h * D;
    float* oh = out + (size_t)h * D;
    float sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) { float v = xh[d]; sq += v * v; }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = (tid < (blockDim.x >> 5)) ? sw[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFu, v, off);
        if (tid == 0) sw[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv = sw[0];
    for (int d = tid; d < D; d += blockDim.x) {
        float w;
        if constexpr (W_IS_F16) w = __half2float(static_cast<const half*>(w_raw)[h * D + d]);
        else                    w = bf16_val(static_cast<const uint16_t*>(w_raw)[h * D + d]);
        if constexpr (ADD_ONE) w += 1.0f;
        oh[d] = xh[d] * inv * w;
    }
}

// 3. F16 Matrix-Vector product: y[N] = scale * (W_f16[N, K] @ x[K])
// Grid: dim3(N), Block: 256 (1 block per output row; ideal for N=256, 4, 1, 2048, 8192!)
__global__ void q4_f16_matvec_kernel(
    const half* __restrict__  W, // [N, K] row-major
    const float* __restrict__ x, // [K]
    float* __restrict__       y, // [N]
    int N, int K, float scale, int act_mode) { // act_mode: 0=none, 1=silu, 2=sigmoid, 3=2*sigmoid
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const half* wrow = W + (size_t)row * K;
    float acc = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) acc = fmaf(__half2float(wrow[k]), x[k], acc);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) s += sw[i];
        s *= scale;
        if (act_mode == 1)      s = s / (1.0f + expf(-s));         // silu
        else if (act_mode == 2) s = 1.0f / (1.0f + expf(-s));      // sigmoid
        else if (act_mode == 3) s = 2.0f / (1.0f + expf(-s));      // 2*sigmoid
        y[row] = s;
    }
}

// 4. GatedResidual mix finalize: mixed[d] = 0.25 * sum_{s=0..3} w[s, d] * normed[s, d]
__global__ void q4_gr_mix_finalize_kernel(
    const float* __restrict__ w,      // [4, 2048] (already sigmoid)
    const float* __restrict__ normed, // [4, 2048]
    float* __restrict__       mixed   // [2048]
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < 2048) {
        float s = w[0*2048+d]*normed[0*2048+d] + w[1*2048+d]*normed[1*2048+d]
                + w[2*2048+d]*normed[2*2048+d] + w[3*2048+d]*normed[3*2048+d];
        mixed[d] = 0.25f * s;
    }
}

// 5. GatedResidual apply_: X[s, d] += post[s] * y[d]
__global__ void q4_gr_apply_kernel(float* __restrict__ X, const float* __restrict__ post, const float* __restrict__ y) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < 2048) {
        float yv = y[d];
        X[0*2048+d] += post[0] * yv;
        X[1*2048+d] += post[1] * yv;
        X[2*2048+d] += post[2] * yv;
        X[3*2048+d] += post[3] * yv;
    }
}

// 6. EXL3 Input Rotation with F16 suh directly! (No extra f16->f32 kernel needed!)
__global__ void q4_exl3_rot_in_f16suh_kernel(
    const float* __restrict__ x,
    const half* __restrict__  suh,
    half* __restrict__        x_rot_h,
    int K_dim) {
    int blk  = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = blk * 128 + lane * 4;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x[base + i] * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) x_rot_h[base + i] = __float2half_rn(v[i]);
}

// 7. EXL3 Output svh multiply (F16 svh) after FUSE_OUT_HAD with svh=nullptr
__global__ void q4_mul_f16_svh_kernel(float* __restrict__ y, const half* __restrict__ svh, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] *= __half2float(svh[i]);
}

// 8. Causal Conv1D (k=4, C=8192) + SiLU for Gated DeltaNet
// state layout: [8192, 4] FP32 (ring/shift buffer, newest at col 3)
__global__ void q4_gdn_conv1d_silu_kernel(
    float* __restrict__          conv_state, // [8192, 4]
    const uint16_t* __restrict__ conv_w_bf16,// [8192, 4] BF16
    float* __restrict__          qkv         // [8192] in/out
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float* st = conv_state + c * 4;
    st[0] = st[1];
    st[1] = st[2];
    st[2] = st[3];
    st[3] = qkv[c];
    const uint16_t* w = conv_w_bf16 + c * 4;
    float s = st[0]*bf16_val(w[0]) + st[1]*bf16_val(w[1]) + st[2]*bf16_val(w[2]) + st[3]*bf16_val(w[3]);
    qkv[c] = s / (1.0f + expf(-s)); // SiLU
}

// 9. GDN gate calculation: g_log[hv] = -exp(A_log[hv]) * softplus(a[hv] + dt_bias[hv]), beta[hv] = sigmoid(b[hv])
__global__ void q4_gdn_gates_kernel(
    const float* __restrict__    a,
    const float* __restrict__    b,
    const uint16_t* __restrict__ A_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__          g_log,
    float* __restrict__          beta) {
    int hv = threadIdx.x;
    if (hv < 32) {
        float x = a[hv] + bf16_val(dt_bias_bf16[hv]);
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        g_log[hv] = -expf(bf16_val(A_log_bf16[hv])) * sp;
        beta[hv]  = 1.0f / (1.0f + expf(-b[hv]));
    }
}

// 10. GDN GatedRMSNorm: y[hv, d] = RMSNorm(y[hv, :], eps) * norm_w[d] * sigmoid(z[hv, d])  (config.json: output_gate_type="sigmoid")
__global__ void q4_gdn_gated_rmsnorm_kernel(
    float* __restrict__          y,          // [32, 128] in/out
    const float* __restrict__    z,          // [32, 128]
    const uint16_t* __restrict__ norm_w_bf16,// [128] plain w (NOT 1+w!)
    float eps) {
    int hv   = blockIdx.x;
    int lane = threadIdx.x & 31; // 4 elements/lane -> 128
    float* yh = y + hv * 128;
    const float* zh = z + hv * 128;
    float v[4];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = yh[lane*4 + i]; sq += v[i]*v[i]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        float sig = 1.0f / (1.0f + expf(-zh[d]));
        yh[d] = v[i] * inv * bf16_val(norm_w_bf16[d]) * sig;
    }
}

// 11. QSA: Extract interleaved Q+Gate [16, 2, 256] -> q_norm(1+w) + 25% RoPE, and k_norm(1+w) + 25% RoPE -> append to FP16 KV cache
__global__ void q4_qsa_prep_qkv_kernel(
    const float* __restrict__    q_raw,      // [16, 2, 256] (first 256=Q, second 256=gate)
    const float* __restrict__    k_raw,      // [2, 256]
    const float* __restrict__    v_raw,      // [2, 256]
    const uint16_t* __restrict__ q_norm_bf16,// [256] (1+w)
    const uint16_t* __restrict__ k_norm_bf16,// [256] (1+w)
    float* __restrict__          q_out,      // [16, 256]
    float* __restrict__          gate_out,   // [16, 256]
    half* __restrict__           k_cache,    // [max_seq, 2, 256] FP16
    half* __restrict__           v_cache,    // [max_seq, 2, 256] FP16
    int pos, float eps) {
    // Blocks 0..15: Q heads; Blocks 16..17: KV heads
    int b    = blockIdx.x;
    int lane = threadIdx.x & 31; // 8 elements/lane -> 256
    if (b < 16) {
        const float* qr = q_raw + (size_t)b * 512;
        const float* gr = qr + 256;
        float qv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { qv[i] = qr[lane*8 + i]; sq += qv[i]*qv[i]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
        float* qo = q_out + b * 256;
        float* go = gate_out + b * 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            qo[d] = qv[i] * inv * (1.0f + bf16_val(q_norm_bf16[d]));
            go[d] = gr[d];
        }
        __syncwarp();
        // 25% partial RoPE on first 64 dims (half=32 -> lane 0..31 handles pair (lane, lane+32))
        float x0 = qo[lane], x1 = qo[lane + 32];
        float freq = 1.0f / powf(10000000.0f, (2.0f * (float)lane) / 64.0f);
        float ang  = (float)qwen4_mrope_pos(pos, lane) * freq;
        float c = cosf(ang), s = sinf(ang);
        qo[lane]      = x0 * c - x1 * s;
        qo[lane + 32] = x1 * c + x0 * s;
    } else {
        int hkv = b - 16;
        const float* kr = k_raw + hkv * 256;
        const float* vr = v_raw + hkv * 256;
        float kv[8];
        float sq = 0.0f;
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

// 12. QSA Causal Flash-Decoding over FP16 KV cache (exact up to seq_len; sigmoid output gate)
// Grid: 16 Q-heads, Block: 128 threads (4 warps)
__global__ void q4_qsa_causal_attn_f16_kernel(
    const float* __restrict__ q,       // [16, 256]
    const float* __restrict__ gate,    // [16, 256]
    const half* __restrict__  k_cache, // [max_seq, 2, 256]
    const half* __restrict__  v_cache, // [max_seq, 2, 256]
    float* __restrict__       y_out,   // [16, 256]
    int seq_len) {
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

// 13. SwiGLU: out[i] = silu(gate[i]) * up[i]
__global__ void q4_swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float gv = g[i];
        out[i] = (gv / (1.0f + expf(-gv))) * u[i];
    }
}

// 14. Weighted accumulate: y[d] += scale * x[d]
__global__ void q4_axpy_kernel(float* __restrict__ y, const float* __restrict__ x, float scale, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) y[i] += scale * x[i];
}

// 15. PLE gate + dilated causal conv1d (k=4, dilation=3 -> state_len=9) + add to streams in-place
__global__ void q4_ple_gate_kernel(
    const float* __restrict__ q_normed, // [4, 2048]
    const float* __restrict__ k_normed, // [4, 2048]
    const float* __restrict__ value,    // [2048]
    float* __restrict__       gated     // [4, 2048]
) {
    int s = blockIdx.x; // 0..3
    int tid = threadIdx.x;
    float dot = 0.0f;
    for (int d = tid; d < 2048; d += blockDim.x)
        dot = fmaf(q_normed[s*2048+d], k_normed[s*2048+d], dot);
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) total += sw[i];
        float scaled = total * 0.022097086912f; // 1 / sqrt(2048)
        float ssqrt  = copysignf(sqrtf(fabsf(scaled) + 1e-6f), scaled);
        sw[0] = 1.0f / (1.0f + expf(-ssqrt));
    }
    __syncthreads();
    float g = sw[0];
    for (int d = tid; d < 2048; d += blockDim.x) gated[s*2048+d] = g * value[d];
}

__global__ void q4_ple_dilated_conv_add_kernel(
    float* __restrict__       X,          // [4, 2048] in/out
    const float* __restrict__ gated,      // [4, 2048]
    const float* __restrict__ normed,     // [8192]
    float* __restrict__       conv_state, // [8192, 10] (ring buffer for dilation=3, k=4: indices 0,3,6,9)
    const half* __restrict__  conv_w      // [8192, 4] F16
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;
    float* st = conv_state + c * 10;
    #pragma unroll
    for (int i = 0; i < 9; ++i) st[i] = st[i + 1];
    st[9] = normed[c];
    const half* w = conv_w + c * 4;
    float co = st[0]*__half2float(w[0]) + st[3]*__half2float(w[1])
             + st[6]*__half2float(w[2]) + st[9]*__half2float(w[3]);
    co = co / (1.0f + expf(-co)); // SiLU activation on Engram/PLE conv1d
    X[c] += gated[c] + co;
}

// -----------------------------------------------------------------------------
// Host-side PLE 6-bit MUL1 trellis row reader (zero-VRAM; preloaded into 64GB host RAM!)
// -----------------------------------------------------------------------------
struct PleNgramTable {
    std::ifstream file;
    std::vector<uint8_t> ram_buf;
    void*    d_ram_mapped   = nullptr; // GPU UVA pointer to ram_buf (enables 0-sync GPU PLE lookup!)
    uint64_t shard_offsets[128]{};
    int64_t  head_offsets[16]{};
    int64_t  head_vocab_sizes[16]{};
    int64_t  layer_mult[3]{};
    float    head_bias[16][128]{};
    int64_t  rows_per_shard = 1250028;
    int      kbits          = 6;    // ngram trellis bits per element (6 or 8); row = 1 + 8*kbits u16
    int64_t  eos_token_id   = 248044;
    bool     loaded         = false;
    bool     in_ram         = false;

    bool open(const std::string& path, bool preload_ram = true) {
        using namespace ember::exl3;
        SafetensorsFile sf = parse_safetensors_header(path);
        file.open(path, std::ios::binary | std::ios::ate);
        if (!file) return false;
        const size_t file_size = static_cast<size_t>(file.tellg());
        file.seekg(0, std::ios::beg);
        const std::string pfx = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
        auto read_t = [&](const std::string& name, void* dst, size_t bytes) {
            auto it = sf.tensors.find(pfx + name);
            if (it == sf.tensors.end()) return false;
            file.seekg(static_cast<std::streamoff>(sf.data_base + it->second.offset_begin), std::ios::beg);
            file.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
            return true;
        };
        read_t("head_offsets", head_offsets, sizeof(head_offsets));
        read_t("head_vocab_sizes", head_vocab_sizes, sizeof(head_vocab_sizes));
        read_t("layer_multipliers", layer_mult, sizeof(layer_mult));
        uint16_t hb_f16[16 * 128];
        read_t("head_bias", hb_f16, sizeof(hb_f16));
        for (int h = 0; h < 16; ++h)
            for (int d = 0; d < 128; ++d)
                head_bias[h][d] = fp16_bits_to_f32(hb_f16[h * 128 + d]);
        for (int s = 0; s < 128; ++s) {
            auto it = sf.tensors.find(pfx + "shard_" + std::to_string(s) + ".trellis");
            if (it == sf.tensors.end()) return false;
            shard_offsets[s] = sf.data_base + it->second.offset_begin;
            rows_per_shard   = it->second.shape[0];
            kbits            = (int)((it->second.shape[1] - 1) / 8);
        }
        if (preload_ram && file_size > 0) {
            try {
                ram_buf.resize(file_size);
                file.seekg(0, std::ios::beg);
                constexpr size_t CHUNK = 64ull * 1024 * 1024;
                size_t off = 0;
                while (off < file_size) {
                    size_t n = std::min(CHUNK, file_size - off);
                    file.read(reinterpret_cast<char*>(ram_buf.data() + off), static_cast<std::streamsize>(n));
                    off += n;
                }
                in_ram = true;
                file.close();
                if (cudaHostRegister(ram_buf.data(), file_size, cudaHostRegisterMapped | cudaHostRegisterReadOnly) == cudaSuccess) {
                    cudaHostGetDevicePointer(&d_ram_mapped, ram_buf.data(), 0);
                }
                std::fprintf(stderr, "[ple] preloaded %.2f GiB ngram table into host RAM (gpu_mapped=%d)\n",
                             (double)file_size / (1024.0 * 1024.0 * 1024.0), d_ram_mapped ? 1 : 0);
            } catch (...) {
                ram_buf.clear();
                ram_buf.shrink_to_fit();
                in_ram = false;
                std::fprintf(stderr, "[ple] RAM preload failed, falling back to disk seek\n");
            }
        }
        loaded = true;
        return true;
    }

    // Lookup & decode 16 rows (2,048 floats) for token history (t2, t1, t0)
    void lookup(int64_t t2, int64_t t1, int64_t t0, float out_2048[2048]) {
        using namespace ember::exl3;
        if (!loaded) { std::memset(out_2048, 0, 2048 * sizeof(float)); return; }
        int64_t m2 = (t0 * layer_mult[0]) ^ (t1 * layer_mult[1]);
        int64_t m3 = m2 ^ (t2 * layer_mult[2]);
        uint16_t raw_buf[1 + 8 * 8];
        const int row_u16 = 1 + 8 * kbits, nw = 8 * kbits; const uint32_t kmask = (1u << kbits) - 1u;
        uint32_t sym[128];

        for (int h = 0; h < 16; ++h) {
            int64_t mixed = (h < 8) ? m2 : m3;
            int64_t sz = head_vocab_sizes[h];
            int64_t rem = mixed % sz;
            if (rem < 0) rem += sz;
            int64_t gid = rem + head_offsets[h];
            int64_t sh  = gid / rows_per_shard;
            int64_t loc = gid % rows_per_shard;
            if (sh < 0 || sh >= 128) { std::memset(out_2048 + h * 128, 0, 128 * sizeof(float)); continue; }

            const uint64_t byte_off = shard_offsets[sh] + (uint64_t)loc * row_u16 * 2;
            const uint16_t* raw = raw_buf;
            if (in_ram) {
                raw = reinterpret_cast<const uint16_t*>(ram_buf.data() + byte_off);
            } else {
                file.seekg(static_cast<std::streamoff>(byte_off), std::ios::beg);
                file.read(reinterpret_cast<char*>(raw_buf), row_u16 * 2);
            }

            float scale = fp16_bits_to_f32(raw[0]);
            const uint16_t* st = raw + 1;
            for (int i = 0; i < 128; ++i) {
                int bit = i * kbits;
                int w0 = bit >> 4;
                int w1 = (w0 + 1) % nw;
                uint32_t win = (uint32_t)st[w0] | ((uint32_t)st[w1] << 16);
                sym[i] = (win >> (bit & 15)) & kmask;
            }
            for (int i = 0; i < 128; ++i) {
                uint32_t state = 0;
                for (int j = 0; j * kbits < 16; ++j) state |= sym[(i - j) & 127] << (j * kbits);
                state &= 0xFFFFu;
                out_2048[h * 128 + i] = decode_codebook_ref(state, Codebook::Mul1) * scale + head_bias[h][i];
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Complete 40-Layer Qwen4-35B-A3B Engine State & Forward Step
// -----------------------------------------------------------------------------
struct Qwen4Engine {
    Qwen4Exl3Model model;
    PleNgramTable  ple_table;
    int max_seq = 4096;
    int pos     = 0;
    int64_t hist_t1 = 248044, hist_t2 = 248044;

    // Recurrent & KV state on GPU
    float* d_gdn_S    = nullptr; // [30, 32, 128, 128] FP32 (60 MiB)
    float* d_gdn_conv = nullptr; // [30, 8192, 4] FP32 (3.75 MiB)
    float* d_ple_conv = nullptr; // [8192, 10] FP32 (0.3 MiB)
    half*  d_qsa_k    = nullptr; // [10, max_seq, 2, 256] FP16
    half*  d_qsa_v    = nullptr; // [10, max_seq, 2, 256] FP16

    // Workspace on GPU (~8 MiB total)
    uint16_t* d_emb_bf16 = nullptr;
    float *d_X, *d_Xn, *d_gr_t, *d_gr_w, *d_post, *d_h, *d_y;
    half  *d_xrot;
    float *d_qkv, *d_z, *d_a, *d_b, *d_glog, *d_beta, *d_attn_y, *d_q_qsa, *d_gate_qsa;
    float *d_ple_emb, *d_ple_k, *d_ple_v, *d_ple_qn, *d_ple_kn, *d_ple_gated, *d_ple_nc;
    float *d_rtr_logits, *d_topk_w, *d_exp_g, *d_exp_u, *d_exp_d, *d_sh_g, *d_sh_u, *d_sh_d, *d_sh_gate;
    int32_t *d_topk_ids;
    float *d_logits;

    bool init(const std::string& model_dir, int max_ctx = 4096, bool quantize_hc8 = false, bool load_mtp = false) {
        max_seq = max_ctx;
        if (!load_qwen4_exl3_model(model_dir, model, false, quantize_hc8, load_mtp)) return false;
        { const char* ng = std::getenv("EMBER_NGRAM_PATH");   // override: e.g. the 8-bit table from the 6.05bpw quant
          ple_table.open(ng && ng[0] ? std::string(ng) : model_dir + "\\ngram_embedding.safetensors"); }

        auto alloc = [](auto** p, size_t bytes) {
            cudaError_t e = cudaMalloc(p, bytes);
            if (e != cudaSuccess) { std::fprintf(stderr, "OOM %.2f MiB: %s\n", bytes/1048576.0, cudaGetErrorString(e)); std::exit(1); }
            cudaMemset(*p, 0, bytes);
        };
        alloc(&d_gdn_S,    (size_t)30 * 32 * 128 * 128 * 4);
        alloc(&d_gdn_conv, (size_t)30 * 8192 * 4 * 4);
        alloc(&d_ple_conv, (size_t)8192 * 10 * 4);
        if (max_seq > 0) {
            alloc(&d_qsa_k, (size_t)10 * max_seq * 2 * 256 * 2);
            alloc(&d_qsa_v, (size_t)10 * max_seq * 2 * 256 * 2);
        }

        alloc(&d_emb_bf16, 2048 * 2);
        alloc(&d_X, 4 * 2048 * 4);
        alloc(&d_Xn, 4 * 2048 * 4);
        alloc(&d_gr_t, 256 * 4);
        alloc(&d_gr_w, 8192 * 4);
        alloc(&d_post, 4 * 4);
        alloc(&d_h, 2048 * 4);
        alloc(&d_y, 2048 * 4);
        alloc(&d_xrot, 4096 * 2);
        alloc(&d_qkv, 8192 * 4);
        alloc(&d_z, 4096 * 4);
        alloc(&d_a, 32 * 4);
        alloc(&d_b, 32 * 4);
        alloc(&d_glog, 32 * 4);
        alloc(&d_beta, 32 * 4);
        alloc(&d_attn_y, 4096 * 4);
        alloc(&d_q_qsa, 4096 * 4);
        alloc(&d_gate_qsa, 4096 * 4);
        alloc(&d_ple_emb, 2048 * 4);
        alloc(&d_ple_k, 8192 * 4);
        alloc(&d_ple_v, 2048 * 4);
        alloc(&d_ple_qn, 8192 * 4);
        alloc(&d_ple_kn, 8192 * 4);
        alloc(&d_ple_gated, 8192 * 4);
        alloc(&d_ple_nc, 8192 * 4);
        alloc(&d_rtr_logits, 256 * 4);
        alloc(&d_topk_ids, 8 * 4);
        alloc(&d_topk_w, 8 * 4);
        alloc(&d_exp_g, 512 * 4);
        alloc(&d_exp_u, 512 * 4);
        alloc(&d_exp_d, 2048 * 4);
        alloc(&d_sh_g, 512 * 4);
        alloc(&d_sh_u, 512 * 4);
        alloc(&d_sh_d, 2048 * 4);
        alloc(&d_sh_gate, 4);
        alloc(&d_logits, 248320 * 4);

        reset();
        return true;
    }

    void reset() {
        pos = 0;
        hist_t1 = hist_t2 = ple_table.eos_token_id;
        cudaMemset(d_gdn_S, 0, (size_t)30 * 32 * 128 * 128 * 4);
        cudaMemset(d_gdn_conv, 0, (size_t)30 * 8192 * 4 * 4);
        cudaMemset(d_ple_conv, 0, (size_t)8192 * 10 * 4);
    }

    // Dispatch any EXL3 linear layer by inspecting its real trellis shape[2] (48=3.0, 56=3.5, 96=6.0, 112=7.0, 128=8.0)
    void run_exl3_linear(const std::string& pfx, const float* d_in, float* d_out, int K_dim, int N_dim) {
        using namespace ember::exl3;
        const auto* t_tr  = model.get(pfx + ".trellis");
        const auto* t_suh = model.get(pfx + ".suh");
        const auto* t_svh = model.get(pfx + ".svh");
        q4_exl3_rot_in_f16suh_kernel<<<K_dim / 128, 32>>>(d_in, static_cast<const half*>(t_suh->ptr), d_xrot, K_dim);
        const uint32_t* tr = static_cast<const uint32_t*>(t_tr->ptr);
        const int w16 = (int)t_tr->shape[2];
        const int blocks_n = N_dim / 128;
        if      (w16 == 48)  exl3_gemv_mma_kernel<3, 2, 1, true, false><<<dim3(blocks_n, 1), 256>>>(d_xrot, tr, nullptr, d_out, K_dim, N_dim, 1);
        else if (w16 == 56)  exl3_gemv_mma_kernel<3, 2, 1, true, true ><<<dim3(blocks_n, 1), 256>>>(d_xrot, tr, nullptr, d_out, K_dim, N_dim, 1);
        else if (w16 == 96)  exl3_gemv_mma_kernel<6, 2, 1, true, false><<<dim3(blocks_n, 1), 256>>>(d_xrot, tr, nullptr, d_out, K_dim, N_dim, 1);
        else if (w16 == 112) exl3_gemv_mma_kernel<7, 2, 1, true, false><<<dim3(blocks_n, 1), 256>>>(d_xrot, tr, nullptr, d_out, K_dim, N_dim, 1);
        else if (w16 == 128) exl3_gemv_mma_kernel<8, 2, 1, true, false><<<dim3(blocks_n, 1), 256>>>(d_xrot, tr, nullptr, d_out, K_dim, N_dim, 1);
        q4_mul_f16_svh_kernel<<<(N_dim + 255) / 256, 256>>>(d_out, static_cast<const half*>(t_svh->ptr), N_dim);
    }

    void run_gated_residual_mix(const std::string& pfx, bool has_inject) {
        const auto* t_norm = model.get(pfx + ".hc_norm.weight");
        const auto* t_dn   = model.get(pfx + ".input_mix_weight_down.weight");
        const auto* t_up   = model.get(pfx + ".input_mix_weight_up.weight");
        q4_grouped_rmsnorm_kernel<true, true><<<4, 256>>>(d_X, t_norm->ptr, d_Xn, 4, 2048, 1e-6f);
        q4_f16_matvec_kernel<<<256, 256>>>(static_cast<const half*>(t_dn->ptr), d_Xn, d_gr_t, 256, 8192, 0.25f, 1);
        q4_f16_matvec_kernel<<<8192, 64>>>(static_cast<const half*>(t_up->ptr), d_gr_t, d_gr_w, 8192, 256, 1.0f, 2);
        q4_gr_mix_finalize_kernel<<<2048 / 256, 256>>>(d_gr_w, d_Xn, d_h);
        if (has_inject) {
            const auto* t_inj = model.get(pfx + ".block_inject_weight.weight");
            q4_f16_matvec_kernel<<<4, 256>>>(static_cast<const half*>(t_inj->ptr), d_Xn, d_post, 4, 8192, 0.25f, 3);
        }
    }

    // Run 1 exact token forward through all 40 real layers -> returns argmax next token (and fills logits if requested)
    int32_t forward_token(int32_t tok_id, bool need_logits = true) {
        // 1. Embedding lookup from pinned RAM -> expand to 4 streams
        const auto* embd = model.get("model.language_model.embed_tokens.weight");
        const uint16_t* row = static_cast<const uint16_t*>(embd->ptr) + (size_t)tok_id * 2048;
        cudaMemcpy(d_emb_bf16, row, 2048 * 2, cudaMemcpyHostToDevice);
        q4_expand_streams_kernel<<<2048 / 256, 256>>>(d_emb_bf16, d_X);

        // Pre-compute Layer-1 PLE n-gram lookup on CPU (<20 us!)
        float h_ple_emb[2048];
        ple_table.lookup(hist_t2, hist_t1, (int64_t)tok_id, h_ple_emb);
        if (tok_id == ple_table.eos_token_id) { hist_t2 = hist_t1 = ple_table.eos_token_id; }
        else { hist_t2 = hist_t1; hist_t1 = tok_id; }

        int gdn_i = 0, qsa_i = 0;
        for (int L = 0; L < 40; ++L) {
            const std::string lp = "model.language_model.layers." + std::to_string(L);

            // Layer-1 PLE injection right BEFORE layer 1!
            if (L == 1 && ple_table.loaded) {
                cudaMemcpy(d_ple_emb, h_ple_emb, 2048 * 4, cudaMemcpyHostToDevice);
                const std::string pp = lp + ".ple";
                q4_f16_matvec_kernel<<<8192, 256>>>(static_cast<const half*>(model.get(pp + ".key_proj.weight")->ptr), d_ple_emb, d_ple_k, 8192, 2048, 1.0f, 0);
                q4_f16_matvec_kernel<<<2048, 256>>>(static_cast<const half*>(model.get(pp + ".value_proj.weight")->ptr), d_ple_emb, d_ple_v, 2048, 2048, 1.0f, 0);
                q4_grouped_rmsnorm_kernel<false, true><<<4, 256>>>(d_X, model.get(pp + ".norm_query.weight")->ptr, d_ple_qn, 4, 2048, 1e-6f);
                q4_grouped_rmsnorm_kernel<false, true><<<4, 256>>>(d_ple_k, model.get(pp + ".norm_key.weight")->ptr, d_ple_kn, 4, 2048, 1e-6f);
                q4_ple_gate_kernel<<<4, 256>>>(d_ple_qn, d_ple_kn, d_ple_v, d_ple_gated);
                q4_grouped_rmsnorm_kernel<false, true><<<4, 256>>>(d_ple_gated, model.get(pp + ".norm_conv.weight")->ptr, d_ple_nc, 4, 2048, 1e-6f);
                q4_ple_dilated_conv_add_kernel<<<8192 / 256, 256>>>(d_X, d_ple_gated, d_ple_nc, d_ple_conv, static_cast<const half*>(model.get(pp + ".conv1d.weight")->ptr));
            }

            // A. Attention / GDN block
            run_gated_residual_mix(lp + ".attn_hyper_connection", true);
            const bool is_qsa = ((L & 3) == 3);
            if (!is_qsa) {
                const std::string gp = lp + ".linear_attn";
                run_exl3_linear(gp + ".in_proj_qkv", d_h, d_qkv, 2048, 8192);
                run_exl3_linear(gp + ".in_proj_z",   d_h, d_z,   2048, 4096);
                q4_f16_matvec_kernel<<<32, 256>>>(static_cast<const half*>(model.get(gp + ".in_proj_a.weight")->ptr), d_h, d_a, 32, 2048, 1.0f, 0);
                q4_f16_matvec_kernel<<<32, 256>>>(static_cast<const half*>(model.get(gp + ".in_proj_b.weight")->ptr), d_h, d_b, 32, 2048, 1.0f, 0);
                q4_gdn_conv1d_silu_kernel<<<8192 / 256, 256>>>(
                    d_gdn_conv + (size_t)gdn_i * 8192 * 4,
                    static_cast<const uint16_t*>(model.get(gp + ".conv1d.weight")->ptr), d_qkv);
                q4_gdn_gates_kernel<<<1, 32>>>(
                    d_a, d_b,
                    static_cast<const uint16_t*>(model.get(gp + ".A_log")->ptr),
                    static_cast<const uint16_t*>(model.get(gp + ".dt_bias")->ptr),
                    d_glog, d_beta);
                qwen4_gdn_step_kernel<1><<<dim3(16, 32), 128>>>(
                    d_gdn_S + (size_t)gdn_i * 32 * 128 * 128,
                    d_qkv, d_qkv + 2048, d_qkv + 4096, d_glog, d_beta, d_attn_y, true);
                q4_gdn_gated_rmsnorm_kernel<<<32, 32>>>(
                    d_attn_y, d_z, static_cast<const uint16_t*>(model.get(gp + ".norm.weight")->ptr), 1e-6f);
                run_exl3_linear(gp + ".out_proj", d_attn_y, d_y, 4096, 2048);
                ++gdn_i;
            } else {
                const std::string ap = lp + ".self_attn";
                run_exl3_linear(ap + ".q_proj", d_h, d_qkv, 2048, 8192);
                run_exl3_linear(ap + ".k_proj", d_h, d_z,   2048, 512);
                run_exl3_linear(ap + ".v_proj", d_h, d_z + 512, 2048, 512);
                half* kc = d_qsa_k + (size_t)qsa_i * max_seq * 2 * 256;
                half* vc = d_qsa_v + (size_t)qsa_i * max_seq * 2 * 256;
                q4_qsa_prep_qkv_kernel<<<18, 32>>>(
                    d_qkv, d_z, d_z + 512,
                    static_cast<const uint16_t*>(model.get(ap + ".q_norm.weight")->ptr),
                    static_cast<const uint16_t*>(model.get(ap + ".k_norm.weight")->ptr),
                    d_q_qsa, d_gate_qsa, kc, vc, pos, 1e-6f);
                q4_qsa_causal_attn_f16_kernel<<<16, 128>>>(d_q_qsa, d_gate_qsa, kc, vc, d_attn_y, pos + 1);
                run_exl3_linear(ap + ".o_proj", d_attn_y, d_y, 4096, 2048);
                ++qsa_i;
            }
            q4_gr_apply_kernel<<<2048 / 256, 256>>>(d_X, d_post, d_y);

            // B. MoE + Shared Expert block
            run_gated_residual_mix(lp + ".mlp_hyper_connection", true);
            q4_f16_matvec_kernel<<<256, 256>>>(static_cast<const half*>(model.get(lp + ".mlp.gate.weight")->ptr), d_h, d_rtr_logits, 256, 2048, 1.0f, 0);
            qwen4_router_topk_256_8_kernel<<<1, 32>>>(d_rtr_logits, d_topk_ids, d_topk_w);

            int32_t h_ids[8];
            float   h_w[8];
            cudaMemcpy(h_ids, d_topk_ids, 8 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_w,   d_topk_w,   8 * 4, cudaMemcpyDeviceToHost);

            cudaMemset(d_y, 0, 2048 * 4);
            for (int e = 0; e < 8; ++e) {
                const std::string ep = lp + ".mlp.experts." + std::to_string(h_ids[e]);
                run_exl3_linear(ep + ".gate_proj", d_h, d_exp_g, 2048, 512);
                run_exl3_linear(ep + ".up_proj",   d_h, d_exp_u, 2048, 512);
                q4_swiglu_kernel<<<512 / 256, 256>>>(d_exp_g, d_exp_u, d_exp_g, 512);
                run_exl3_linear(ep + ".down_proj", d_exp_g, d_exp_d, 512, 2048);
                q4_axpy_kernel<<<2048 / 256, 256>>>(d_y, d_exp_d, h_w[e], 2048);
            }

            // Shared expert
            const std::string sp = lp + ".mlp.shared_expert";
            run_exl3_linear(sp + ".gate_proj", d_h, d_sh_g, 2048, 512);
            run_exl3_linear(sp + ".up_proj",   d_h, d_sh_u, 2048, 512);
            q4_swiglu_kernel<<<512 / 256, 256>>>(d_sh_g, d_sh_u, d_sh_g, 512);
            run_exl3_linear(sp + ".down_proj", d_sh_g, d_sh_d, 512, 2048);
            q4_f16_matvec_kernel<<<1, 256>>>(static_cast<const half*>(model.get(lp + ".mlp.shared_expert_gate.weight")->ptr), d_h, d_sh_gate, 1, 2048, 1.0f, 2);
            float h_shg = 0.0f;
            cudaMemcpy(&h_shg, d_sh_gate, 4, cudaMemcpyDeviceToHost);
            q4_axpy_kernel<<<2048 / 256, 256>>>(d_y, d_sh_d, h_shg, 2048);

            q4_gr_apply_kernel<<<2048 / 256, 256>>>(d_X, d_post, d_y);
        }

        ++pos;
        if (!need_logits) return -1;

        // Final collapse + 248,320 LM head
        run_gated_residual_mix("model.language_model.hyper_connection_mixer", false);
        run_exl3_linear("lm_head", d_h, d_logits, 2048, 248320);

        std::vector<float> h_logits(248320);
        cudaMemcpy(h_logits.data(), d_logits, 248320 * 4, cudaMemcpyDeviceToHost);
        int32_t best_id = 0;
        float best_val = h_logits[0];
        for (int32_t i = 1; i < 248320; ++i) {
            if (h_logits[i] > best_val) { best_val = h_logits[i]; best_id = i; }
        }
        return best_id;
    }
};

} // namespace ember::qwen4
