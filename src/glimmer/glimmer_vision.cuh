#pragma once
// Ember Muse-Glimmer-1.5-30B Zero-VRAM On-Demand Vision Encoder (glimmer_vision.cuh)
//
// Exact parity with Meta MuseGlimmerForConditionalGeneration / MuseGlimmerVisionModel (v1.5):
//   - Lazy-loads model-vision-exl3.safetensors (1.35 GiB, uniform K=6 EXL3) into CUDA-mapped
//     pinned host RAM on the first image request (0.00 GiB VRAM at startup, 0.00 GiB retained!).
//   - Stages one EXL3 weight matrix at a time (<= 19.5 MiB) into the engine's idle d_overlay
//     scratch arena, so PCIe carries the 1.35 GiB weights only once per image (~116 ms on Gen3 x16)
//     while the RTX L2 cache serves our existing FP16 Tensor Core EXL3 MMA kernels at TB/s.
//   - Exact v1.5 vision math:
//       1. Temporal-summed 14x14 patch embedding + 32x32 bilinear pos_emb (use_ij_pos_encoding=true,
//          align_corners=False, zero-padding)
//       2. ln_pre (LayerNorm eps=1e-5) + 32x32-patch window reorder
//       3. 50 ViT layers (D=1536, I=8960, 16 heads x head_dim=96, 1-indexed 2D axial RoPE theta=10000
//          with (pos_w, pos_h) order, 3:1 window_attention / full_attention, exact erf GELU)
//       4. Inverse window reorder + ln_post + channel-major 2x2 pixel shuffle (1536 -> 6144)
//       5. vision_adapter (fc1 6144->4096 exact GELU -> fc2 4096->4096 exact GELU)
//       6. vision_projection (4096->6656) + weightless RMSNorm (eps=1e-5) -> BF16 [Nm, 6656]

#include "glimmer_kernels.cuh"
#include "../exl3/exl3_format.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::glimmer {

constexpr int   kVisLayers     = 50;
constexpr int   kVisH          = 1536;
constexpr int   kVisI          = 8960;
constexpr int   kVisHeads      = 16;
constexpr int   kVisHeadDim    = 96;
constexpr int   kVisPatch      = 14;
constexpr int   kVisMerge      = 2;
constexpr int   kVisPosSide    = 32;
constexpr int   kVisWinPatches = 32;  // window_size (448) / patch_size (14)
constexpr int   kVisMergedDim  = kVisH * kVisMerge * kVisMerge; // 6144
constexpr int   kVisProjDim    = 4096;
constexpr float kVisLnEps      = 1e-5f;
constexpr float kVisRopeTheta  = 10000.0f;
constexpr int   kImageStartTok = 200080; // <|image_start|>
constexpr int   kImageEndTok   = 200081; // <|image_end|>
constexpr int   kImagePatchTok = 200092; // <|patch|>

struct VisExl3 {
    const uint32_t* trellis = nullptr; // in mapped host RAM (staged to d_wstage before GEMM)
    const half*     suh     = nullptr; // F16 [K] in mapped host RAM
    const half*     svh     = nullptr; // F16 [N] in mapped host RAM
    const uint16_t* bias    = nullptr; // optional BF16 [N] in mapped host RAM
    size_t          tr_bytes = 0;
};

struct VisLayerPtrs {
    bool            is_full = false;
    const uint16_t* n1_w    = nullptr;
    const uint16_t* n1_b    = nullptr;
    const uint16_t* n2_w    = nullptr;
    const uint16_t* n2_b    = nullptr;
    VisExl3         q, k, v, proj, fc1, fc2;
};

// Patch embedding + bilinear pos_emb (already added into x on host or GPU)
// patches: [N, 588] f32 (single-frame RGB 3x14x14), Wt: [588, 1536] f32 (t0 + t1 summed)
__global__ void gl_vis_patch_embed_kernel(
    const float* __restrict__ patches,
    const float* __restrict__ Wt,
    float* __restrict__       x, // pre-filled with bilinear pos_emb [N, 1536]
    int N) {
    __shared__ float sp[588];
    const int n = blockIdx.x;
    if (n >= N) return;
    for (int i = threadIdx.x; i < 588; i += blockDim.x) sp[i] = patches[(size_t)n * 588 + i];
    __syncthreads();
    for (int oc = threadIdx.x; oc < kVisH; oc += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < 588; ++k) acc += sp[k] * Wt[(size_t)k * kVisH + oc];
        x[(size_t)n * kVisH + oc] += acc;
    }
}

// Standard LayerNorm with BF16 weight & bias (D = 1536, 256 threads = 6 elems/thread)
__global__ void gl_vis_layernorm_bf16_kernel(
    const float* __restrict__    x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ b,
    float* __restrict__          y,
    int N, int D, float eps) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* xn = x + (size_t)n * D;
    float*       yn = y + (size_t)n * D;

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += xn[d];
    sum = gl_wsum(sum);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = sum;
    __syncthreads();
    float mean = 0.0f;
    if (tid == 0) {
        for (int i = 0; i < 8; ++i) mean += sw[i];
        sw[0] = mean / (float)D;
    }
    __syncthreads();
    mean = sw[0];

    float var = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        const float df = xn[d] - mean;
        var += df * df;
    }
    var = gl_wsum(var);
    if (lane == 0) sw[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t += sw[i];
        sw[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    const float inv = sw[0];

    for (int d = tid; d < D; d += blockDim.x) {
        yn[d] = (xn[d] - mean) * inv * gl_bf16(w[d]) + gl_bf16(b[d]);
    }
}

// Row gather: dst[i, :] = src[idx[i], :]
__global__ void gl_vis_gather_rows_kernel(
    const float* __restrict__   src,
    const int32_t* __restrict__ idx,
    float* __restrict__         dst,
    int N, int D) {
    const int r = blockIdx.x;
    if (r >= N) return;
    const int s = idx[r];
    const float4* sp = reinterpret_cast<const float4*>(src + (size_t)s * D);
    float4*       dp = reinterpret_cast<float4*>(dst + (size_t)r * D);
    const int n4 = D >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dp[i] = sp[i];
}

// Batched 2D-grid M=16 FP16 Tensor Core EXL3 (K=6) GEMM for vision.
// Grid: dim3(ceil(N_dim / kMmaBlockN), ceil(valid_rows / 16)), 256 threads.
// Saturates all SMs in ONE launch per chunk (instead of looping M=16 on host!).
__global__ __launch_bounds__(256, kMmaOcc)
void gl_vis_exl3_m16_batched_kernel(
    const half* __restrict__     x_rot,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh,
    float* __restrict__          y_out,
    int                          K_dim,
    int                          N_dim,
    int                          valid_rows) {
    constexpr int M_ROWS = 16, PASSES = 2, C = kMmaCols;
    __shared__ __align__(8) uint32_t smem[kMmaSmemWords];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int tn = (blockIdx.x * 8 + warp) * C;
    const int row0 = blockIdx.y * M_ROWS;
    if (row0 >= valid_rows) return;

    const half* xr = x_rot + (size_t)row0 * K_dim;
    float d[C][PASSES][4] = {};
    if (tn * 16 < N_dim) gl_exl3_tiles<6, false, M_ROWS, PASSES, false>(xr, trellis, smem, K_dim, N_dim, tn, 0, K_dim >> 4, d);

    float* s_out = reinterpret_cast<float*>(smem);
    const int m0 = tid4 * 2;
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            float* o = s_out + m0 * kMmaBlockN + (warp * C + c) * 16 + group;
            o[0]          = d[c][q][0]; o[8]              = d[c][q][2];
            o[kMmaBlockN] = d[c][q][1]; o[kMmaBlockN + 8] = d[c][q][3];
        }
        __syncthreads();
        const int m = q * 8 + warp;
        if (row0 + m < valid_rows) {
            #pragma unroll
            for (int h = 0; h < kMmaBlockN / 128; ++h) {
                const int col = blockIdx.x * kMmaBlockN + h * 128 + lane * 4;
                if (col >= N_dim) break;
                const float4 sc = gl_load_h4(svh + col);
                const float* so = s_out + warp * kMmaBlockN + h * 128 + lane * 4;
                float v[4] = {so[0], so[1], so[2], so[3]};
                ember::exl3::warp_hadamard_128(v);
                *reinterpret_cast<float4*>(y_out + (size_t)(row0 + m) * N_dim + col) =
                    make_float4(v[0] * sc.x, v[1] * sc.y, v[2] * sc.z, v[3] * sc.w);
            }
        }
        if constexpr (PASSES > 1) __syncthreads();
    }
}

// Rotate all rows of a chunk (up to chunk_rows, padded to multiple of 16) into gl_store_xrot FP16 MMA layout.
// Grid: dim3(K / 128, padded_rows), 32 threads.
__global__ void gl_vis_rot_in_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__  suh,
    half* __restrict__        x_rot_h,
    int K_dim, int valid_rows) {
    const int m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m < valid_rows) {
        const float4 a = *reinterpret_cast<const float4*>(x + (size_t)m * K_dim + base);
        const float4 s = gl_load_h4(suh + base);
        v[0] = a.x * s.x; v[1] = a.y * s.y; v[2] = a.z * s.z; v[3] = a.w * s.w;
        ember::exl3::warp_hadamard_128(v);
    }
    gl_store_xrot(x_rot_h + (size_t)m * K_dim, base, v);
}

// Add optional BF16 bias + write to FP16 buffer (for Q/K/V)
__global__ void gl_vis_bias_to_f16_kernel(
    const float* __restrict__    src,
    const uint16_t* __restrict__ bias,
    half* __restrict__           dst,
    int N, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        float v = src[idx];
        if (bias) v += gl_bf16(bias[idx % D]);
        dst[idx] = __float2half_rn(v);
    }
}

// Add BF16 bias + residual: x[i] += y[i] + bias[i % D]
__global__ void gl_vis_add_bias_residual_kernel(
    float* __restrict__          x,
    const float* __restrict__    y,
    const uint16_t* __restrict__ bias,
    int N, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        float v = y[idx];
        if (bias) v += gl_bf16(bias[idx % D]);
        x[idx] += v;
    }
}

// Exact erf GELU with optional BF16 bias (in-place on f32)
__global__ void gl_vis_gelu_exact_kernel(
    float* __restrict__          y,
    const uint16_t* __restrict__ bias,
    int N, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        float v = y[idx];
        if (bias) v += gl_bf16(bias[idx % D]);
        y[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

// 2D Axial Vision RoPE on FP16 [N, 16, 96]:
//   NEOX rotate_half pairs (d, d + 48):
//   i = 0..23: (i, i + 48) uses pos_w[n] (1-indexed), (24 + i, 72 + i) uses pos_h[n] (1-indexed)
//   Grid: dim3(N, 16), 32 threads
__global__ void gl_vis_rope2d_f16_kernel(
    half* __restrict__          qk,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ pos_h,
    int N) {
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    if (n >= N || i >= 24) return;
    half* p = qk + ((size_t)n * kVisHeads + h) * kVisHeadDim;
    const float freq = 1.0f / powf(kVisRopeTheta, (2.0f * (float)i) / 48.0f);

    const float aw = (float)pos_w[n] * freq;
    const float cw = cosf(aw), sw = sinf(aw);
    const float w0 = __half2float(p[i]), w1 = __half2float(p[i + 48]);
    p[i]      = __float2half_rn(w0 * cw - w1 * sw);
    p[i + 48] = __float2half_rn(w1 * cw + w0 * sw);

    const float ah = (float)pos_h[n] * freq;
    const float ch = cosf(ah), sh = sinf(ah);
    const float h0 = __half2float(p[24 + i]), h1 = __half2float(p[72 + i]);
    p[24 + i] = __float2half_rn(h0 * ch - h1 * sh);
    p[72 + i] = __float2half_rn(h1 * ch + h0 * sh);
}

// Warp-per-query bidirectional Flash-style attention on FP16 Q/K/V -> f32 out [N, 16, 96].
// Supports both window attention (win_start/win_end != nullptr) and full attention (nullptr -> [0, N)).
// Grid: dim3((N + 7) / 8, 16), 256 threads (8 warps = 8 queries per block).
__global__ void __launch_bounds__(256) gl_vis_attn_warp_f16_kernel(
    const half* __restrict__    q,
    const half* __restrict__    k,
    const half* __restrict__    v,
    float* __restrict__         out,
    const int32_t* __restrict__ win_start,
    const int32_t* __restrict__ win_end,
    int N) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qi = blockIdx.x * 8 + warp, h = blockIdx.y;
    constexpr float kScale = 0.10206207261596575f; // 1 / sqrt(96)

    __shared__ float sq[8][96];
    if (qi < N) {
        const half* qp = q + ((size_t)qi * kVisHeads + h) * kVisHeadDim;
        for (int d = lane; d < 96; d += 32) sq[warp][d] = __half2float(qp[d]) * kScale;
    }
    __syncwarp();
    if (qi >= N) return;

    const int j0 = win_start ? win_start[qi] : 0;
    const int j1 = win_end   ? win_end[qi]   : N;

    float acc[96];
    #pragma unroll
    for (int d = 0; d < 96; ++d) acc[d] = 0.0f;
    float m = -1e30f, l = 0.0f;

    for (int j = j0 + lane; j < j1; j += 32) {
        const uint4* kp = reinterpret_cast<const uint4*>(k + ((size_t)j * kVisHeads + h) * kVisHeadDim);
        float s = 0.0f;
        #pragma unroll
        for (int g = 0; g < 12; ++g) {
            const uint4 kw = kp[g];
            const half2 h0 = *reinterpret_cast<const half2*>(&kw.x);
            const half2 h1 = *reinterpret_cast<const half2*>(&kw.y);
            const half2 h2 = *reinterpret_cast<const half2*>(&kw.z);
            const half2 h3 = *reinterpret_cast<const half2*>(&kw.w);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
            const int b = g * 8;
            s += sq[warp][b + 0] * f0.x + sq[warp][b + 1] * f0.y
               + sq[warp][b + 2] * f1.x + sq[warp][b + 3] * f1.y
               + sq[warp][b + 4] * f2.x + sq[warp][b + 5] * f2.y
               + sq[warp][b + 6] * f3.x + sq[warp][b + 7] * f3.y;
        }
        const float nm = fmaxf(m, s);
        const float eo = __expf(m - nm);
        const float ec = __expf(s - nm);
        l = l * eo + ec;
        m = nm;

        const uint4* vp = reinterpret_cast<const uint4*>(v + ((size_t)j * kVisHeads + h) * kVisHeadDim);
        #pragma unroll
        for (int g = 0; g < 12; ++g) {
            const uint4 vw = vp[g];
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&vw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&vw.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&vw.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&vw.w));
            const int b = g * 8;
            acc[b + 0] = acc[b + 0] * eo + ec * f0.x; acc[b + 1] = acc[b + 1] * eo + ec * f0.y;
            acc[b + 2] = acc[b + 2] * eo + ec * f1.x; acc[b + 3] = acc[b + 3] * eo + ec * f1.y;
            acc[b + 4] = acc[b + 4] * eo + ec * f2.x; acc[b + 5] = acc[b + 5] * eo + ec * f2.y;
            acc[b + 6] = acc[b + 6] * eo + ec * f3.x; acc[b + 7] = acc[b + 7] * eo + ec * f3.y;
        }
    }

    float gm = m;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));
    const float sc = __expf(m - gm);
    l = gl_wsum(l * sc);
    const float inv = 1.0f / (l + 1e-12f);

    float* op = out + ((size_t)qi * kVisHeads + h) * kVisHeadDim;
    #pragma unroll
    for (int d = 0; d < 96; ++d) {
        const float a = gl_wsum(acc[d] * sc);
        if (lane == (d & 31)) op[d] = a * inv;
    }
}

// Channel-major 2x2 pixel shuffle: [gh * gw, 1536] -> [(gh/2)*(gw/2), 6144]
// out[m, c * 4 + (sy * 2 + sx)] = in[(by * 2 + sy) * gw + (bx * 2 + sx), c]
__global__ void gl_vis_pixel_shuffle_kernel(
    const float* __restrict__ src,
    float* __restrict__       dst,
    int gh, int gw) {
    const int mgw = gw >> 1;
    const int m   = blockIdx.x;
    const int by  = m / mgw;
    const int bx  = m % mgw;
    const float* r00 = src + (size_t)((by * 2 + 0) * gw + (bx * 2 + 0)) * kVisH;
    const float* r01 = src + (size_t)((by * 2 + 0) * gw + (bx * 2 + 1)) * kVisH;
    const float* r10 = src + (size_t)((by * 2 + 1) * gw + (bx * 2 + 0)) * kVisH;
    const float* r11 = src + (size_t)((by * 2 + 1) * gw + (bx * 2 + 1)) * kVisH;
    float4* out4 = reinterpret_cast<float4*>(dst + (size_t)m * kVisMergedDim);
    for (int c = threadIdx.x; c < kVisH; c += blockDim.x) {
        out4[c] = make_float4(r00[c], r01[c], r10[c], r11[c]);
    }
}

// Weightless RMSNorm (eps=1e-5) + round-to-nearest-even BF16 conversion: [Nm, kH] f32 -> BF16
__global__ void gl_vis_rmsnorm_to_bf16_kernel(
    const float* __restrict__ src,
    uint16_t* __restrict__    dst,
    int Nm) {
    const int m = blockIdx.x;
    if (m >= Nm) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* sr = src + (size_t)m * kH;
    uint16_t*    dr = dst + (size_t)m * kH;

    float v[26];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const float x = sr[i * 256 + tid];
        v[i] = x;
        sq += x * x;
    }
    sq = gl_wsum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += sw[w];
    const float inv = rsqrtf(tot * (1.0f / (float)kH) + kRmsEps);
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const uint32_t u = __float_as_uint(v[i] * inv);
        dr[i * 256 + tid] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}

struct GlimmerVisionEncoder {
    bool   loaded       = false;
    void*  h_vis_pinned = nullptr;
    void*  d_vis_mapped = nullptr;
    size_t vis_bytes    = 0;

    std::unordered_map<std::string, void*> h_ptrs;
    std::unordered_map<std::string, void*> d_ptrs;
    std::unordered_map<std::string, size_t> t_bytes;

    std::vector<float> h_Wt;        // [588, 1536] f32 (temporal t0+t1 summed, transposed)
    const uint16_t*    h_pos_emb  = nullptr; // [1024, 1536] BF16 (host)
    const uint16_t*    ln_pre_w   = nullptr;
    const uint16_t*    ln_pre_b   = nullptr;
    const uint16_t*    ln_post_w  = nullptr;
    const uint16_t*    ln_post_b  = nullptr;
    VisLayerPtrs       L[kVisLayers];
    VisExl3            ad_fc1, ad_fc2, proj;

    void free_all() {
        if (h_vis_pinned) { cudaFreeHost(h_vis_pinned); h_vis_pinned = nullptr; d_vis_mapped = nullptr; }
        h_ptrs.clear(); d_ptrs.clear(); t_bytes.clear();
        h_Wt.clear();
        loaded = false;
    }

    static std::string find_vision_shard(const std::string& model_dir) {
        if (const char* envp = std::getenv("EMBER_VISION_PATH")) {
            if (envp[0] && std::filesystem::exists(envp)) return envp;
        }
        const std::string direct = model_dir + "/model-vision-exl3.safetensors";
        if (std::filesystem::exists(direct)) return direct;
        return "";
    }

    bool ensure_loaded(const std::string& model_dir) {
        if (loaded) return true;
        using namespace ember::exl3;
        auto t0 = std::chrono::steady_clock::now();

        std::vector<std::string> shard_paths;
        const std::string vshard = find_vision_shard(model_dir);
        if (!vshard.empty()) {
            shard_paths.push_back(vshard);
        } else {
            // Fallback: scan multi-shard safetensors in model_dir
            for (const auto& de : std::filesystem::directory_iterator(model_dir)) {
                if (!de.is_regular_file()) continue;
                const std::string fn = de.path().filename().string();
                if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
                    shard_paths.push_back(de.path().string());
                }
            }
            std::sort(shard_paths.begin(), shard_paths.end());
        }
        if (shard_paths.empty()) {
            std::fprintf(stderr, "[GLIMMER-VISION] No vision safetensors found in %s\n", model_dir.c_str());
            return false;
        }

        std::vector<SafetensorsFile> shards;
        for (const auto& sp : shard_paths) shards.push_back(parse_safetensors_header(sp));

        auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
        struct Item { int si; std::string name; uint64_t off, bytes; size_t dst; };
        std::vector<Item> plan;
        size_t cursor = 0;
        for (int si = 0; si < (int)shards.size(); ++si) {
            for (const auto& kv : shards[si].tensors) {
                const auto& e = kv.second;
                if (e.name.rfind("model.vision_", 0) != 0) continue;
                const uint64_t sz = e.offset_end - e.offset_begin;
                plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, cursor});
                cursor = align256(cursor + sz);
            }
        }
        if (plan.empty()) {
            std::fprintf(stderr, "[GLIMMER-VISION] No model.vision_* tensors found (download model-vision-exl3.safetensors)\n");
            return false;
        }

        vis_bytes = cursor;
        cudaError_t err = cudaHostAlloc(&h_vis_pinned, vis_bytes, cudaHostAllocMapped);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[GLIMMER-VISION] cudaHostAllocMapped(%.2f GiB) failed: %s\n",
                         vis_bytes / (double)(1ULL << 30), cudaGetErrorString(err));
            return false;
        }
        cudaHostGetDevicePointer(&d_vis_mapped, h_vis_pinned, 0);

        std::sort(plan.begin(), plan.end(), [](const Item& a, const Item& b) {
            return (a.si != b.si) ? (a.si < b.si) : (a.off < b.off);
        });
        std::vector<std::ifstream> files(shards.size());
        for (size_t i = 0; i < shards.size(); ++i) files[i].open(shards[i].path, std::ios::binary);

        for (const auto& it : plan) {
            uint8_t* hd = static_cast<uint8_t*>(h_vis_pinned) + it.dst;
            uint8_t* dd = static_cast<uint8_t*>(d_vis_mapped) + it.dst;
            files[it.si].seekg(static_cast<std::streamoff>(it.off), std::ios::beg);
            files[it.si].read(reinterpret_cast<char*>(hd), static_cast<std::streamsize>(it.bytes));
            h_ptrs[it.name]  = hd;
            d_ptrs[it.name]  = dd;
            t_bytes[it.name] = (size_t)it.bytes;
        }

        auto get_d = [&](const std::string& n) -> void* {
            auto it = d_ptrs.find(n);
            if (it == d_ptrs.end()) {
                std::fprintf(stderr, "[GLIMMER-VISION] Missing tensor: %s\n", n.c_str());
                return nullptr;
            }
            return it->second;
        };
        auto get_exl3 = [&](const std::string& pfx, bool has_bias) -> VisExl3 {
            VisExl3 e{};
            e.trellis  = static_cast<const uint32_t*>(get_d(pfx + ".trellis"));
            e.suh      = static_cast<const half*>(get_d(pfx + ".suh"));
            e.svh      = static_cast<const half*>(get_d(pfx + ".svh"));
            e.bias     = has_bias ? static_cast<const uint16_t*>(get_d(pfx + ".bias")) : nullptr;
            e.tr_bytes = t_bytes[pfx + ".trellis"];
            return e;
        };

        const uint16_t* h_patch_w = static_cast<const uint16_t*>(h_ptrs["model.vision_tower.patch_embedder.patch_embedding.weight"]);
        h_pos_emb = static_cast<const uint16_t*>(h_ptrs["model.vision_tower.patch_embedder.position_embedding_table.weight"]);
        ln_pre_w  = static_cast<const uint16_t*>(get_d("model.vision_tower.ln_pre.weight"));
        ln_pre_b  = static_cast<const uint16_t*>(get_d("model.vision_tower.ln_pre.bias"));
        ln_post_w = static_cast<const uint16_t*>(get_d("model.vision_tower.ln_post.weight"));
        ln_post_b = static_cast<const uint16_t*>(get_d("model.vision_tower.ln_post.bias"));
        if (!h_patch_w || !h_pos_emb || !ln_pre_w || !ln_post_w) { free_all(); return false; }

        // Pre-sum temporal t=0 and t=1 patch weights: [1536, 2*588] BF16 -> Wt [588, 1536] f32
        auto bf16_to_f = [](uint16_t u) -> float {
            uint32_t v = (uint32_t)u << 16;
            float f; std::memcpy(&f, &v, 4); return f;
        };
        h_Wt.resize((size_t)588 * kVisH);
        for (int oc = 0; oc < kVisH; ++oc) {
            const uint16_t* w0 = h_patch_w + (size_t)oc * 1176;
            const uint16_t* w1 = w0 + 588;
            for (int k = 0; k < 588; ++k) {
                h_Wt[(size_t)k * kVisH + oc] = bf16_to_f(w0[k]) + bf16_to_f(w1[k]);
            }
        }

        for (int l = 0; l < kVisLayers; ++l) {
            const std::string p = "model.vision_tower.layers." + std::to_string(l);
            L[l].is_full = (l == kVisLayers - 1) || ((l + 1) % 4 == 0);
            L[l].n1_w = static_cast<const uint16_t*>(get_d(p + ".norm1.weight"));
            L[l].n1_b = static_cast<const uint16_t*>(get_d(p + ".norm1.bias"));
            L[l].n2_w = static_cast<const uint16_t*>(get_d(p + ".norm2.weight"));
            L[l].n2_b = static_cast<const uint16_t*>(get_d(p + ".norm2.bias"));
            L[l].q    = get_exl3(p + ".attn.q_proj", true);
            L[l].k    = get_exl3(p + ".attn.k_proj", true);
            L[l].v    = get_exl3(p + ".attn.v_proj", true);
            L[l].proj = get_exl3(p + ".attn.proj",   true);
            L[l].fc1  = get_exl3(p + ".mlp.fc1",     true);
            L[l].fc2  = get_exl3(p + ".mlp.fc2",     true);
            if (!L[l].q.trellis || !L[l].fc2.trellis) { free_all(); return false; }
        }
        ad_fc1 = get_exl3("model.vision_adapter.fc1", false);
        ad_fc2 = get_exl3("model.vision_adapter.fc2", false);
        proj   = get_exl3("model.vision_projection",  false);
        if (!ad_fc1.trellis || !ad_fc2.trellis || !proj.trellis) { free_all(); return false; }

        loaded = true;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[GLIMMER-VISION] Lazy-loaded %.3f GiB (K=6 EXL3) into pinned host RAM (0 VRAM!) in %.2fs\n",
                     vis_bytes / (double)(1ULL << 30), sec);
        return true;
    }

    // Batched 2D-grid M=16 FP16 Tensor Core EXL3 (K=6) GEMM using VRAM-staged trellis + suh + svh.
    // d_xrot must hold `max_xrot_elems` halfs; chunks automatically if N * K_dim exceeds d_xrot!
    static void run_vis_exl3_batched(
        const VisExl3& w,
        uint32_t* d_wstage,
        half* d_suh_stage,
        half* d_svh_stage,
        const float* d_in,
        half* d_xrot, size_t max_xrot_elems,
        float* d_out,
        int N, int K_dim, int N_dim,
        cudaStream_t st,
        bool already_staged = false) {
        const uint32_t* tr = w.trellis;
        if (d_wstage) {
            if (!already_staged) cudaMemcpyAsync(d_wstage, w.trellis, w.tr_bytes, cudaMemcpyHostToDevice, st);
            tr = d_wstage;
        }
        cudaMemcpyAsync(d_suh_stage, w.suh, (size_t)K_dim * sizeof(half), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_svh_stage, w.svh, (size_t)N_dim * sizeof(half), cudaMemcpyHostToDevice, st);

        const int grid_n = (N_dim + kMmaBlockN - 1) / kMmaBlockN;
        const int max_rows = std::max(16, (int)((max_xrot_elems / (size_t)K_dim) & ~(size_t)15));
        for (int off = 0; off < N; off += max_rows) {
            const int cn = std::min(max_rows, N - off);
            const int cnp = (cn + 15) & ~15;
            gl_vis_rot_in_f16_kernel<<<dim3(K_dim / 128, cnp), 32, 0, st>>>(
                d_in + (size_t)off * K_dim, d_suh_stage, d_xrot, K_dim, cn);
            gl_vis_exl3_m16_batched_kernel<<<dim3(grid_n, cnp / 16), 256, 0, st>>>(
                d_xrot, tr, d_svh_stage, d_out + (size_t)off * N_dim, K_dim, N_dim, cn);
        }
    }

    // Encode normalized RGB float32 CHW [3, H, W] (H, W multiples of 28) -> BF16 [Nm, 6656] on host.
    // Reuses `d_overlay` (size `overlay_bytes >= 20.5 MiB`) as weight staging so ZERO extra VRAM is spent on weights!
    bool encode_image(
        const std::string& model_dir,
        const float* rgb_chw, int H, int W,
        void* d_overlay, size_t overlay_bytes,
        std::vector<uint16_t>& out_bf16,
        cudaStream_t st) {
        if (!ensure_loaded(model_dir)) return false;
        if (H <= 0 || W <= 0 || (H % 28) != 0 || (W % 28) != 0) {
            std::fprintf(stderr, "[GLIMMER-VISION] Invalid image dimensions %dx%d (must be multiples of 28)\n", W, H);
            return false;
        }
        auto t0 = std::chrono::steady_clock::now();

        const int gh = H / kVisPatch;
        const int gw = W / kVisPatch;
        const int N  = gh * gw;
        const int Np = (N + 15) & ~15;     // padded for M=16 MMA
        const int Nm = (gh / 2) * (gw / 2);
        const int Nmp = (Nm + 15) & ~15;

        // 1. Host: extract single-frame patches [N, 588] + exact v1.5 bilinear 32x32 pos_emb [N, 1536]
        auto bf16_to_f = [](uint16_t u) -> float {
            uint32_t v = (uint32_t)u << 16;
            float f; std::memcpy(&f, &v, 4); return f;
        };

        std::vector<float> h_patches((size_t)N * 588);
        std::vector<float> h_pos((size_t)N * kVisH, 0.0f);

        for (int py = 0; py < gh; ++py) {
            const float hy = ((float)py + 0.5f) * ((float)kVisPosSide / (float)gh) - 0.5f;
            const int y0 = (int)std::floor(hy);
            const int y1 = y0 + 1;
            const float fy = hy - (float)y0;

            for (int px = 0; px < gw; ++px) {
                const int idx = py * gw + px;
                float* p = h_patches.data() + (size_t)idx * 588;
                for (int c = 0; c < 3; ++c) {
                    for (int dy = 0; dy < kVisPatch; ++dy) {
                        const float* row_rgb = rgb_chw + (size_t)(c * H + py * kVisPatch + dy) * W + (px * kVisPatch);
                        std::memcpy(p + c * 196 + dy * kVisPatch, row_rgb, kVisPatch * sizeof(float));
                    }
                }

                const float wx = ((float)px + 0.5f) * ((float)kVisPosSide / (float)gw) - 0.5f;
                const int x0 = (int)std::floor(wx);
                const int x1 = x0 + 1;
                const float fx = wx - (float)x0;

                const int ys[2] = {y0, y1}, xs[2] = {x0, x1};
                const float wy[2] = {1.0f - fy, fy}, wxf[2] = {1.0f - fx, fx};
                float* dst = h_pos.data() + (size_t)idx * kVisH;
                for (int iy = 0; iy < 2; ++iy) {
                    if (ys[iy] < 0 || ys[iy] >= kVisPosSide) continue;
                    for (int ix = 0; ix < 2; ++ix) {
                        if (xs[ix] < 0 || xs[ix] >= kVisPosSide) continue;
                        const float wt = wy[iy] * wxf[ix];
                        const uint16_t* tbl = h_pos_emb + (size_t)(ys[iy] * kVisPosSide + xs[ix]) * kVisH;
                        for (int oc = 0; oc < kVisH; ++oc) dst[oc] += wt * bf16_to_f(tbl[oc]);
                    }
                }
            }
        }

        // 2. Host: build 32x32-patch window permutation, inverse permutation, per-query [win_start, win_end), and 1-indexed (pos_w, pos_h)
        const int nwh = (gh + kVisWinPatches - 1) / kVisWinPatches;
        const int nww = (gw + kVisWinPatches - 1) / kVisWinPatches;
        std::vector<int32_t> h_win_idx; h_win_idx.reserve(N);
        std::vector<int32_t> h_inv_idx(N, 0);
        std::vector<int32_t> h_win_start(N, 0), h_win_end(N, 0);
        std::vector<int32_t> h_pos_w(N, 0), h_pos_h(N, 0);

        for (int wy = 0; wy < nwh; ++wy) {
            const int y_beg = wy * kVisWinPatches;
            const int y_end = std::min(gh, y_beg + kVisWinPatches);
            for (int wx = 0; wx < nww; ++wx) {
                const int x_beg = wx * kVisWinPatches;
                const int x_end = std::min(gw, x_beg + kVisWinPatches);
                const int s0 = (int)h_win_idx.size();
                for (int py = y_beg; py < y_end; ++py) {
                    for (int px = x_beg; px < x_end; ++px) {
                        const int orig = py * gw + px;
                        const int cur  = (int)h_win_idx.size();
                        h_win_idx.push_back(orig);
                        h_inv_idx[orig] = cur;
                        h_pos_w[cur] = px + 1; // 1-indexed!
                        h_pos_h[cur] = py + 1;
                    }
                }
                const int s1 = (int)h_win_idx.size();
                for (int q = s0; q < s1; ++q) { h_win_start[q] = s0; h_win_end[q] = s1; }
            }
        }

        // 3. Allocate minimal temporary GPU workspace (freed immediately on exit!)
        //    Reuse d_overlay (already >= 20.5 MiB) for d_wstage so zero extra VRAM is needed for weights.
        uint32_t* d_wstage = (d_overlay && overlay_bytes >= 21ull * 1024 * 1024)
                           ? static_cast<uint32_t*>(d_overlay) : nullptr;
        uint32_t* d_wstage_own = nullptr;
        if (!d_wstage) {
            if (cudaMalloc(&d_wstage_own, 21ull * 1024 * 1024) != cudaSuccess) return false;
            d_wstage = d_wstage_own;
        }

        const int kMlpChunk = std::min(Np, 512); // caps d_mlp at <= 17.5 MiB even for 4096-patch images!
        const size_t kXrotElems = (size_t)kMlpChunk * kVisI; // 512 * 8960 halfs = 8.75 MiB (holds ~3000 rows of 1536!)
        float *d_x = nullptr, *d_tmp = nullptr, *d_a = nullptr, *d_mlp = nullptr;
        half  *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_xrot = nullptr;
        half  *d_suh_st = nullptr, *d_svh_st = nullptr;
        uint16_t *d_nw_st = nullptr, *d_nb_st = nullptr, *d_bias_st = nullptr;
        int32_t *d_win_idx = nullptr, *d_inv_idx = nullptr, *d_ws = nullptr, *d_we = nullptr, *d_pw = nullptr, *d_ph = nullptr;

        bool ok = true;
        auto alloc_f = [&](float*& p, size_t n) { ok = ok && (cudaMalloc(&p, n * sizeof(float)) == cudaSuccess); };
        auto alloc_h = [&](half*& p,  size_t n) { ok = ok && (cudaMalloc(&p, n * sizeof(half))  == cudaSuccess); };
        auto alloc_u = [&](uint16_t*& p, size_t n) { ok = ok && (cudaMalloc(&p, n * sizeof(uint16_t)) == cudaSuccess); };
        auto alloc_i = [&](int32_t*& p, size_t n) { ok = ok && (cudaMalloc(&p, n * sizeof(int32_t)) == cudaSuccess); };

        alloc_f(d_x,    (size_t)Np * kVisH);
        alloc_f(d_tmp,  (size_t)Np * kVisH);
        alloc_f(d_a,    (size_t)Np * kVisH);
        alloc_f(d_mlp,  (size_t)kMlpChunk * kVisI);
        alloc_h(d_q,    (size_t)Np * kVisH);
        alloc_h(d_k,    (size_t)Np * kVisH);
        alloc_h(d_v,    (size_t)Np * kVisH);
        alloc_h(d_xrot, kXrotElems);
        alloc_h(d_suh_st, kVisI);
        alloc_h(d_svh_st, kVisI);
        alloc_u(d_nw_st,  kVisH);
        alloc_u(d_nb_st,  kVisH);
        alloc_u(d_bias_st, kVisI);
        alloc_i(d_win_idx, N);
        alloc_i(d_inv_idx, N);
        alloc_i(d_ws, N);
        alloc_i(d_we, N);
        alloc_i(d_pw, N);
        alloc_i(d_ph, N);

        auto cleanup_main = [&]() {
            if (d_wstage_own) cudaFree(d_wstage_own);
            if (d_x) cudaFree(d_x); if (d_tmp) cudaFree(d_tmp); if (d_a) cudaFree(d_a); if (d_mlp) cudaFree(d_mlp);
            if (d_q) cudaFree(d_q); if (d_k) cudaFree(d_k); if (d_v) cudaFree(d_v); if (d_xrot) cudaFree(d_xrot);
            if (d_suh_st) cudaFree(d_suh_st); if (d_svh_st) cudaFree(d_svh_st);
            if (d_nw_st) cudaFree(d_nw_st); if (d_nb_st) cudaFree(d_nb_st); if (d_bias_st) cudaFree(d_bias_st);
            if (d_win_idx) cudaFree(d_win_idx); if (d_inv_idx) cudaFree(d_inv_idx);
            if (d_ws) cudaFree(d_ws); if (d_we) cudaFree(d_we); if (d_pw) cudaFree(d_pw); if (d_ph) cudaFree(d_ph);
        };
        if (!ok) {
            std::fprintf(stderr, "[GLIMMER-VISION] Temporary GPU workspace allocation failed for %dx%d (N=%d)\n", W, H, N);
            cleanup_main();
            return false;
        }

        auto stage_ln = [&](const uint16_t* w, const uint16_t* b) {
            cudaMemcpyAsync(d_nw_st, w, kVisH * sizeof(uint16_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_nb_st, b, kVisH * sizeof(uint16_t), cudaMemcpyHostToDevice, st);
        };
        auto stage_bias = [&](const uint16_t* b, int D) -> const uint16_t* {
            if (!b) return nullptr;
            cudaMemcpyAsync(d_bias_st, b, (size_t)D * sizeof(uint16_t), cudaMemcpyHostToDevice, st);
            return d_bias_st;
        };

        // Upload pos_emb + patches + Wt, run patch_embed -> d_tmp, then ln_pre + window permute -> d_x
        cudaMemcpyAsync(d_tmp, h_pos.data(), (size_t)N * kVisH * sizeof(float), cudaMemcpyHostToDevice, st);
        {
            float *d_patches = nullptr, *d_Wt = nullptr;
            if (cudaMalloc(&d_patches, (size_t)N * 588 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&d_Wt, h_Wt.size() * sizeof(float)) != cudaSuccess) {
                if (d_patches) cudaFree(d_patches);
                if (d_Wt) cudaFree(d_Wt);
                cleanup_main();
                return false;
            }
            cudaMemcpyAsync(d_patches, h_patches.data(), (size_t)N * 588 * sizeof(float), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_Wt, h_Wt.data(), h_Wt.size() * sizeof(float), cudaMemcpyHostToDevice, st);
            gl_vis_patch_embed_kernel<<<N, 256, 0, st>>>(d_patches, d_Wt, d_tmp, N);
            cudaStreamSynchronize(st);
            cudaFree(d_patches);
            cudaFree(d_Wt);
        }

        cudaMemcpyAsync(d_win_idx, h_win_idx.data(), (size_t)N * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_inv_idx, h_inv_idx.data(), (size_t)N * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ws,      h_win_start.data(), (size_t)N * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_we,      h_win_end.data(),   (size_t)N * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_pw,      h_pos_w.data(),     (size_t)N * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ph,      h_pos_h.data(),     (size_t)N * 4, cudaMemcpyHostToDevice, st);

        // ln_pre -> d_a, then window permute -> d_x
        stage_ln(ln_pre_w, ln_pre_b);
        gl_vis_layernorm_bf16_kernel<<<N, 256, 0, st>>>(d_tmp, d_nw_st, d_nb_st, d_a, N, kVisH, kVisLnEps);
        gl_vis_gather_rows_kernel<<<N, 256, 0, st>>>(d_a, d_win_idx, d_x, N, kVisH);

        // 4. Run all 50 ViT layers (every weight/scale/bias staged in VRAM -> zero PCIe inside kernels!)
        const int blocks_nh = (N * kVisH + 255) / 256;
        for (int l = 0; l < kVisLayers; ++l) {
            const VisLayerPtrs& ly = L[l];
            stage_ln(ly.n1_w, ly.n1_b);
            gl_vis_layernorm_bf16_kernel<<<N, 256, 0, st>>>(d_x, d_nw_st, d_nb_st, d_tmp, N, kVisH, kVisLnEps);

            run_vis_exl3_batched(ly.q, d_wstage, d_suh_st, d_svh_st, d_tmp, d_xrot, kXrotElems, d_a, N, kVisH, kVisH, st);
            gl_vis_bias_to_f16_kernel<<<blocks_nh, 256, 0, st>>>(d_a, stage_bias(ly.q.bias, kVisH), d_q, N, kVisH);

            run_vis_exl3_batched(ly.k, d_wstage, d_suh_st, d_svh_st, d_tmp, d_xrot, kXrotElems, d_a, N, kVisH, kVisH, st);
            gl_vis_bias_to_f16_kernel<<<blocks_nh, 256, 0, st>>>(d_a, stage_bias(ly.k.bias, kVisH), d_k, N, kVisH);

            run_vis_exl3_batched(ly.v, d_wstage, d_suh_st, d_svh_st, d_tmp, d_xrot, kXrotElems, d_a, N, kVisH, kVisH, st);
            gl_vis_bias_to_f16_kernel<<<blocks_nh, 256, 0, st>>>(d_a, stage_bias(ly.v.bias, kVisH), d_v, N, kVisH);

            gl_vis_rope2d_f16_kernel<<<dim3(N, kVisHeads), 32, 0, st>>>(d_q, d_pw, d_ph, N);
            gl_vis_rope2d_f16_kernel<<<dim3(N, kVisHeads), 32, 0, st>>>(d_k, d_pw, d_ph, N);

            gl_vis_attn_warp_f16_kernel<<<dim3((N + 7) / 8, kVisHeads), 256, 0, st>>>(
                d_q, d_k, d_v, d_a,
                ly.is_full ? nullptr : d_ws,
                ly.is_full ? nullptr : d_we,
                N);

            run_vis_exl3_batched(ly.proj, d_wstage, d_suh_st, d_svh_st, d_a, d_xrot, kXrotElems, d_tmp, N, kVisH, kVisH, st);
            gl_vis_add_bias_residual_kernel<<<blocks_nh, 256, 0, st>>>(d_x, d_tmp, stage_bias(ly.proj.bias, kVisH), N, kVisH);

            // MLP: stage BOTH fc1 (9.84 MiB) and fc2 (9.84 MiB) ONCE into d_wstage (21 MiB), then chunk rows!
            stage_ln(ly.n2_w, ly.n2_b);
            gl_vis_layernorm_bf16_kernel<<<N, 256, 0, st>>>(d_x, d_nw_st, d_nb_st, d_tmp, N, kVisH, kVisLnEps);
            const uint16_t* d_fc1_b = stage_bias(ly.fc1.bias, kVisI);
            if (N <= kMlpChunk) {
                run_vis_exl3_batched(ly.fc1, d_wstage, d_suh_st, d_svh_st, d_tmp, d_xrot, kXrotElems, d_mlp, N, kVisH, kVisI, st);
                gl_vis_gelu_exact_kernel<<<(N * kVisI + 255) / 256, 256, 0, st>>>(d_mlp, d_fc1_b, N, kVisI);
                run_vis_exl3_batched(ly.fc2, d_wstage, d_suh_st, d_svh_st, d_mlp, d_xrot, kXrotElems, d_a, N, kVisI, kVisH, st);
            } else {
                const size_t off2 = ((ly.fc1.tr_bytes + 255ull) & ~255ull) / sizeof(uint32_t);
                uint32_t* d_wstage2 = d_wstage + off2;
                cudaMemcpyAsync(d_wstage,  ly.fc1.trellis, ly.fc1.tr_bytes, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(d_wstage2, ly.fc2.trellis, ly.fc2.tr_bytes, cudaMemcpyHostToDevice, st);
                for (int off = 0; off < N; off += kMlpChunk) {
                    const int cn = std::min(kMlpChunk, N - off);
                    run_vis_exl3_batched(ly.fc1, d_wstage,  d_suh_st, d_svh_st, d_tmp + (size_t)off * kVisH, d_xrot, kXrotElems, d_mlp, cn, kVisH, kVisI, st, true);
                    gl_vis_gelu_exact_kernel<<<(cn * kVisI + 255) / 256, 256, 0, st>>>(d_mlp, d_fc1_b, cn, kVisI);
                    run_vis_exl3_batched(ly.fc2, d_wstage2, d_suh_st, d_svh_st, d_mlp, d_xrot, kXrotElems, d_a + (size_t)off * kVisH, cn, kVisI, kVisH, st, true);
                }
            }
            gl_vis_add_bias_residual_kernel<<<blocks_nh, 256, 0, st>>>(d_x, d_a, stage_bias(ly.fc2.bias, kVisH), N, kVisH);
        }

        // 5. Un-permute back to raster order -> ln_post -> channel-major 2x2 pixel shuffle -> adapter -> projection -> RMSNorm BF16
        gl_vis_gather_rows_kernel<<<N, 256, 0, st>>>(d_x, d_inv_idx, d_a, N, kVisH);
        stage_ln(ln_post_w, ln_post_b);
        gl_vis_layernorm_bf16_kernel<<<N, 256, 0, st>>>(d_a, d_nw_st, d_nb_st, d_tmp, N, kVisH, kVisLnEps);

        // Free attention/MLP scratch before allocating merger/projector buffers (keeps peak VRAM minimal!)
        cudaStreamSynchronize(st);
        cudaFree(d_x); d_x = nullptr;
        cudaFree(d_a); d_a = nullptr;
        cudaFree(d_mlp); d_mlp = nullptr;
        cudaFree(d_q); d_q = nullptr;
        cudaFree(d_k); d_k = nullptr;
        cudaFree(d_v); d_v = nullptr;
        cudaFree(d_win_idx); d_win_idx = nullptr;
        cudaFree(d_inv_idx); d_inv_idx = nullptr;
        cudaFree(d_ws); d_ws = nullptr;
        cudaFree(d_we); d_we = nullptr;
        cudaFree(d_pw); d_pw = nullptr;
        cudaFree(d_ph); d_ph = nullptr;

        float *d_shuf = nullptr, *d_ad1 = nullptr, *d_ad2 = nullptr, *d_proj = nullptr;
        uint16_t* d_out_bf16 = nullptr;
        ok = (cudaMalloc(&d_shuf,     (size_t)Nmp * kVisMergedDim * sizeof(float)) == cudaSuccess) &&
             (cudaMalloc(&d_ad1,      (size_t)Nmp * kVisProjDim   * sizeof(float)) == cudaSuccess) &&
             (cudaMalloc(&d_ad2,      (size_t)Nmp * kVisProjDim   * sizeof(float)) == cudaSuccess) &&
             (cudaMalloc(&d_proj,     (size_t)Nmp * kH            * sizeof(float)) == cudaSuccess) &&
             (cudaMalloc(&d_out_bf16, (size_t)Nm  * kH            * sizeof(uint16_t)) == cudaSuccess);
        if (!ok) {
            if (d_shuf) cudaFree(d_shuf); if (d_ad1) cudaFree(d_ad1); if (d_ad2) cudaFree(d_ad2);
            if (d_proj) cudaFree(d_proj); if (d_out_bf16) cudaFree(d_out_bf16);
            cleanup_main();
            return false;
        }

        gl_vis_pixel_shuffle_kernel<<<Nm, 256, 0, st>>>(d_tmp, d_shuf, gh, gw);
        run_vis_exl3_batched(ad_fc1, d_wstage, d_suh_st, d_svh_st, d_shuf, d_xrot, kXrotElems, d_ad1, Nm, kVisMergedDim, kVisProjDim, st);
        gl_vis_gelu_exact_kernel<<<(Nm * kVisProjDim + 255) / 256, 256, 0, st>>>(d_ad1, nullptr, Nm, kVisProjDim);
        run_vis_exl3_batched(ad_fc2, d_wstage, d_suh_st, d_svh_st, d_ad1, d_xrot, kXrotElems, d_ad2, Nm, kVisProjDim, kVisProjDim, st);
        gl_vis_gelu_exact_kernel<<<(Nm * kVisProjDim + 255) / 256, 256, 0, st>>>(d_ad2, nullptr, Nm, kVisProjDim);
        run_vis_exl3_batched(proj, d_wstage, d_suh_st, d_svh_st, d_ad2, d_xrot, kXrotElems, d_proj, Nm, kVisProjDim, kH, st);
        gl_vis_rmsnorm_to_bf16_kernel<<<Nm, 256, 0, st>>>(d_proj, d_out_bf16, Nm);

        out_bf16.resize((size_t)Nm * kH);
        cudaMemcpyAsync(out_bf16.data(), d_out_bf16, (size_t)Nm * kH * sizeof(uint16_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        cudaFree(d_shuf); cudaFree(d_ad1); cudaFree(d_ad2); cudaFree(d_proj); cudaFree(d_out_bf16);
        cleanup_main();

        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[GLIMMER-VISION] Encoded %dx%d (%d patches -> %d tokens) in %.1f ms (0 VRAM retained)\n",
                     W, H, N, Nm, ms);
        return true;
    }
};

} // namespace ember::glimmer
