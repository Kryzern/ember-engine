#pragma once
// Ember Muse-Glimmer-1.5-30B EXL3 & Transformer CUDA Kernels.
// Exact architecture parity with Meta MuseGlimmerForConditionalGeneration (52 dense layers):
//   - Weightless RMSNorm on embed_tokens (eps=1e-5); raw un-normed embed_tokens for DFlash2
//   - Centered RMSNorm (1 + w) on input_layernorm (1e-5), post_attention_layernorm (1e-8),
//     pre_feedforward_layernorm (1e-5), post_feedforward_layernorm (1e-8)
//   - Standard RMSNorm (w, no +1) on final model.language_model.norm (1e-5)
//   - Weightless QK-norm (eps=1e-5) with qk_scale_factor=3.87 on Q; RoPE theta=500000 on sliding layers, NoPE on global layers
//   - Attention output gate: attn_out *= sigmoid(gate_proj(x_norm)) before o_proj
//   - Output logits: 20.0 * tanh((logits * 0.19611613513818404) / 20.0)
//   - Supports ALL EXL3 bit-widths {2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0} in both
//     M=1..16 FP16 Tensor Core verify/decode AND W=512 INT8 m16n8k32 wide prefill!

#include "../exl3/exl3_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ember::glimmer {

constexpr int   kH           = 6656;
constexpr int   kI           = 19968;
constexpr int   kHeads       = 32;
constexpr int   kKvHeads     = 2;
constexpr int   kHeadDim     = 128;
constexpr int   kQDim        = kHeads * kHeadDim;   // 4096
constexpr int   kKvDim       = kKvHeads * kHeadDim; // 256
constexpr int   kLayers      = 52;
constexpr int   kSwaLayers   = 39;                  // layer % 4 != 3
constexpr int   kFullLayers  = 13;                  // layer % 4 == 3
constexpr int   kWindow      = 2048;
constexpr int   kVocab       = 202048;
constexpr int   kBosToken    = 200000;
constexpr int   kEosToken0   = 200001;              // <|end_of_text|>
constexpr int   kEosToken1   = 200008;              // <|eot|>
constexpr int   kEomToken    = 200007;              // <|eom|>
constexpr int   kPadToken    = 200018;

constexpr float kRmsEps      = 1e-5f;
constexpr float kPostNormEps = 1e-8f;
constexpr float kQkScale     = 3.87f;
constexpr float kRopeTheta   = 500000.0f;
constexpr float kOutMult     = 0.19611613513818404f;
constexpr float kSoftcap     = 20.0f;

constexpr int   kWideM       = 512;
constexpr int   kWideTok     = 64;
constexpr int   kQSeg        = 512;
constexpr int   kSampleTiles = 198;                 // ceil(202048 / 1024) = 198
constexpr int   kTopKMax     = 64;                  // Native GPU top-64 (Glimmer default top_k=64!)

struct Exl3Linear {
    const uint32_t* trellis = nullptr;
    const half*     suh     = nullptr;
    const half*     svh     = nullptr;
    int             w16     = 64; // 16 * bpw: 40,48,56,64,72,80,96,112,128
};

__device__ __forceinline__ float gl_bf16(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float gl_wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float4 gl_load_h4(const half* p) {
    const int2 w = *reinterpret_cast<const int2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&w.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&w.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void gl_mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gl_mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    const int z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z));
}

// =============================================================================
// 1. Embedding Lookup + Weightless RMSNorm (MuseGlimmerTextNormedEmbedding)
//    Reads BF16 from CUDA-mapped pinned host RAM (0 VRAM), applies eps=1e-5 RMSNorm.
//    Grid: M blocks, 256 threads (each thread processes 26 floats: 256 * 26 = 6656 exact!).
// =============================================================================
__global__ void gl_embed_norm_kernel(
    const uint16_t* __restrict__ embd_mapped,
    const int32_t* __restrict__  tok_ids,
    float* __restrict__          h_out,
    const int* __restrict__      valid_rows) {
    const int m = blockIdx.x;
    if (valid_rows && m >= *valid_rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int id   = tok_ids[m];
    const uint16_t* row = embd_mapped + (size_t)id * kH;
    float* out = h_out + (size_t)m * kH;

    float v[26];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int c = i * 256 + tid;
        const float x = gl_bf16(row[c]);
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
        out[i * 256 + tid] = v[i] * inv;
    }
}

// =============================================================================
// 2. RMSNorm (Centered 1+w or Standard w) & Fused Post-Norm + Residual Add
//    Grid: M blocks, 256 threads (26 elems/thread -> 6656 exact!).
// =============================================================================
template <bool CENTERED>
__global__ void gl_rms_norm_kernel(
    const float* __restrict__    x,
    const uint16_t* __restrict__ w,
    float* __restrict__          y,
    float                        eps,
    const int* __restrict__      valid_rows) {
    const int m = blockIdx.x;
    if (valid_rows && m >= *valid_rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + (size_t)m * kH;
    float* yr       = y + (size_t)m * kH;

    float v[26];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int c = i * 256 + tid;
        v[i] = xr[c];
        sq += v[i] * v[i];
    }
    sq = gl_wsum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += sw[wi];
    const float inv = rsqrtf(tot * (1.0f / (float)kH) + eps);
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int c = i * 256 + tid;
        const float gw = gl_bf16(__ldg(w + c));
        yr[c] = v[i] * inv * (CENTERED ? (1.0f + gw) : gw);
    }
}

// Fused: residual[m] += CenteredRMSNorm(sub_out[m], post_w, eps=1e-8)
// Saves 104 launches per pass! Grid: M blocks, 256 threads.
__global__ void gl_post_norm_res_add_kernel(
    const float* __restrict__    sub_out,
    const uint16_t* __restrict__ post_w,
    float* __restrict__          residual,
    const int* __restrict__      valid_rows) {
    const int m = blockIdx.x;
    if (valid_rows && m >= *valid_rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* sr = sub_out  + (size_t)m * kH;
    float* rr       = residual + (size_t)m * kH;

    float v[26];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int c = i * 256 + tid;
        v[i] = sr[c];
        sq += v[i] * v[i];
    }
    sq = gl_wsum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += sw[wi];
    const float inv = rsqrtf(tot * (1.0f / (float)kH) + kPostNormEps);
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int c = i * 256 + tid;
        const float gw = 1.0f + gl_bf16(__ldg(post_w + c));
        rr[c] += v[i] * inv * gw;
    }
}

// =============================================================================
// 3. EXL3 Input Rotation (Hadamard-128 + F16 suh) & Fused Gating / SwiGLU Rotations
// =============================================================================
// Standard input rotation: x_rot_h[m, K] = H_128(x[m, K] * suh[K]). Grid: dim3(K/128, M), 32 threads.
__global__ void gl_exl3_rot_in_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__  suh,
    half* __restrict__        x_rot_h,
    int                       K_dim,
    const int* __restrict__   valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(x + (size_t)m * K_dim + base);
    const float4 s = gl_load_h4(suh + base);
    float v[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_h + (size_t)m * K_dim + base;
    const half2 h0 = __floats2half2_rn(v[0], v[1]);
    const half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<int2*>(dst) = make_int2(*reinterpret_cast<const int*>(&h0), *reinterpret_cast<const int*>(&h1));
}

// Fused 2-way input rotation (e.g. mlp_gate + mlp_up): reads x[m, K] ONCE -> writes 2 rotated buffers.
// Saves 52 kernel launches + 52x activation reads per forward pass! Grid: dim3(K/128, M), 32 threads.
__global__ void gl_pair_rot_in_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__  suh0,
    const half* __restrict__  suh1,
    half* __restrict__        rot0,
    half* __restrict__        rot1,
    int                       K_dim,
    const int* __restrict__   valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(x + (size_t)m * K_dim + base);
    auto emit = [&](const half* suh, half* out) {
        const float4 s = gl_load_h4(suh + base);
        float v[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
        ember::exl3::warp_hadamard_128(v);
        const half2 h0 = __floats2half2_rn(v[0], v[1]);
        const half2 h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<int2*>(out + (size_t)m * K_dim + base) =
            make_int2(*reinterpret_cast<const int*>(&h0), *reinterpret_cast<const int*>(&h1));
    };
    emit(suh0, rot0);
    emit(suh1, rot1);
}

// Fused 3-way input rotation (DFlash-2 q/k/v): reads x[m, K] ONCE -> writes 3 rotated buffers.
// Grid: dim3(K/128, M), 32 threads.
__global__ void gl_triple_rot_in_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__  suh0,
    const half* __restrict__  suh1,
    const half* __restrict__  suh2,
    half* __restrict__        rot0,
    half* __restrict__        rot1,
    half* __restrict__        rot2,
    int                       K_dim,
    const int* __restrict__   valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(x + (size_t)m * K_dim + base);
    auto emit = [&](const half* suh, half* out) {
        const float4 s = gl_load_h4(suh + base);
        float v[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
        ember::exl3::warp_hadamard_128(v);
        const half2 h0 = __floats2half2_rn(v[0], v[1]);
        const half2 h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<int2*>(out + (size_t)m * K_dim + base) =
            make_int2(*reinterpret_cast<const int*>(&h0), *reinterpret_cast<const int*>(&h1));
    };
    emit(suh0, rot0);
    emit(suh1, rot1);
    emit(suh2, rot2);
}

// Fused 4-way input rotation (q, k, v, attn_gate): reads x[m, K] ONCE -> writes 4 rotated buffers.
// Saves 156 kernel launches + 3x activation reads per forward pass! Grid: dim3(K/128, M), 32 threads.
__global__ void gl_quad_rot_in_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__  suh0,
    const half* __restrict__  suh1,
    const half* __restrict__  suh2,
    const half* __restrict__  suh3,
    half* __restrict__        rot0,
    half* __restrict__        rot1,
    half* __restrict__        rot2,
    half* __restrict__        rot3,
    int                       K_dim,
    const int* __restrict__   valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(x + (size_t)m * K_dim + base);
    auto emit = [&](const half* suh, half* out) {
        const float4 s = gl_load_h4(suh + base);
        float v[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
        ember::exl3::warp_hadamard_128(v);
        const half2 h0 = __floats2half2_rn(v[0], v[1]);
        const half2 h1 = __floats2half2_rn(v[2], v[3]);
        *reinterpret_cast<int2*>(out + (size_t)m * K_dim + base) =
            make_int2(*reinterpret_cast<const int*>(&h0), *reinterpret_cast<const int*>(&h1));
    };
    emit(suh0, rot0);
    emit(suh1, rot1);
    emit(suh2, rot2);
    emit(suh3, rot3);
}

// Fused attention output gate + o_proj EXL3 input rotation:
//   x_rot_h[m, 4096] = H_128((attn_out[m] * sigmoid(gate[m])) * o_suh)
// Grid: dim3(4096/128 = 32, M), 32 threads.
__global__ void gl_attn_gate_rot_in_f16_kernel(
    const float* __restrict__ attn_out,
    const float* __restrict__ gate_raw,
    const half* __restrict__  o_suh,
    half* __restrict__        x_rot_h,
    const int* __restrict__   valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(attn_out + (size_t)m * kQDim + base);
    const float4 g = *reinterpret_cast<const float4*>(gate_raw + (size_t)m * kQDim + base);
    const float4 s = gl_load_h4(o_suh + base);
    float v[4] = {
        (a.x / (1.0f + expf(-g.x))) * s.x,
        (a.y / (1.0f + expf(-g.y))) * s.y,
        (a.z / (1.0f + expf(-g.z))) * s.z,
        (a.w / (1.0f + expf(-g.w))) * s.w,
    };
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_h + (size_t)m * kQDim + base;
    const half2 h0 = __floats2half2_rn(v[0], v[1]);
    const half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<int2*>(dst) = make_int2(*reinterpret_cast<const int*>(&h0), *reinterpret_cast<const int*>(&h1));
}

// Fused SwiGLU + down_proj EXL3 input rotation:
//   x_rot_h[m, 19968] = H_128((silu(gate[m]) * up[m]) * down_suh)
// Grid: dim3(19968/128 = 156, M), 32 threads.
__global__ void gl_swiglu_rot_in_f16_kernel(
    const float* __restrict__ gate_m,
    const float* __restrict__ up_m,
    const half* __restrict__  down_suh,
    half* __restrict__        x_rot_h,
    const int* __restrict__   valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    const float4 g = *reinterpret_cast<const float4*>(gate_m + (size_t)m * kI + base);
    const float4 u = *reinterpret_cast<const float4*>(up_m   + (size_t)m * kI + base);
    const float4 s = gl_load_h4(down_suh + base);
    float v[4] = {
        (g.x / (1.0f + expf(-g.x))) * u.x * s.x,
        (g.y / (1.0f + expf(-g.y))) * u.y * s.y,
        (g.z / (1.0f + expf(-g.z))) * u.z * s.z,
        (g.w / (1.0f + expf(-g.w))) * u.w * s.w,
    };
    ember::exl3::warp_hadamard_128(v);
    half* dst = x_rot_h + (size_t)m * kI + base;
    const half2 h0 = __floats2half2_rn(v[0], v[1]);
    const half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<int2*>(dst) = make_int2(*reinterpret_cast<const int*>(&h0), *reinterpret_cast<const int*>(&h1));
}

// Separate output Hadamard-128 + F16 svh (used when split_k > 1). Grid: dim3(N/128, M), 32 threads.
__global__ void gl_exl3_rot_out_f16_kernel(
    float* __restrict__      y,
    const half* __restrict__ svh,
    int                      N_dim,
    const int* __restrict__  valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    float* yp = y + (size_t)m * N_dim + base;
    const float4 a = *reinterpret_cast<const float4*>(yp);
    const float4 s = gl_load_h4(svh + base);
    float v[4] = {a.x, a.y, a.z, a.w};
    ember::exl3::warp_hadamard_128(v);
    *reinterpret_cast<float4*>(yp) = make_float4(v[0] * s.x, v[1] * s.y, v[2] * s.z, v[3] * s.w);
}

// =============================================================================
// 4. Universal Zero-SMEM EXL3 Tensor Core MMA Kernel (M = 1, 2, 4, 8, 16)
//    Uses Q4wWindow<K_BITS, HALF>::decode_f16: zero shuffles, zero tile SMEM,
//    2-stage register prefetch, supports ALL 9 EXL3 bit-widths (2.5..8.0 bpw)!
//    For M <= 8: 1 MMA per tk; for M == 16: 2 MMAs per tk (reads weights ONCE!).
//    Grid: dim3(N / 128, split_k), Block: 256 threads (8 warps = 128 output cols).
// =============================================================================
template <int K_BITS, bool HALF, int M_ROWS, bool FUSE_OUT_HAD>
__global__ __launch_bounds__(256, 4)
void gl_exl3_mma_kernel(
    const half* __restrict__     x_rot_h,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh,
    float* __restrict__          y_out,
    int                          K_dim,
    int                          N_dim,
    int                          split_k) {
    using namespace ember::exl3;
    static_assert(M_ROWS >= 1 && M_ROWS <= 16, "M_ROWS must be 1..16");
    constexpr int PASSES   = (M_ROWS > 8) ? 2 : 1;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    using Win = Q4wWindow<K_BITS, HALF>;
    constexpr int NW = Win::NW;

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
    const Win win(lane);

    float d[PASSES][4] = {};
    const size_t tile_stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g_tile   = trellis + ((size_t)tk_start * tiles_n + tn) * tile_u32;

    if (tk_start < tk_end) {
        uint32_t cur_w[NW];
        #pragma unroll
        for (int i = 0; i < NW; ++i) cur_w[i] = __ldg(g_tile + win.at[i]);
        g_tile += tile_stride;

        #pragma unroll 2
        for (int tk = tk_start; tk < tk_end; ++tk) {
            uint32_t nxt_w[NW];
            if (tk + 1 < tk_end) {
                #pragma unroll
                for (int i = 0; i < NW; ++i) nxt_w[i] = __ldg(g_tile + win.at[i]);
                g_tile += tile_stride;
            }
            uint32_t a0, a1, a2, a3;
            win.decode_f16(cur_w, a0, a1, a2, a3);

            #pragma unroll
            for (int p = 0; p < PASSES; ++p) {
                const int m_row = p * 8 + group;
                uint32_t b0 = 0u, b1 = 0u;
                if (m_row < M_ROWS) {
                    const half* xptr = x_rot_h + (size_t)m_row * K_dim + (tk << 4) + (tid4 << 1);
                    b0 = __ldg(reinterpret_cast<const uint32_t*>(xptr));
                    b1 = __ldg(reinterpret_cast<const uint32_t*>(xptr + 8));
                }
                gl_mma_m16n8k16_f16(d[p][0], d[p][1], d[p][2], d[p][3], a0, a1, a2, a3, b0, b1);
            }
            #pragma unroll
            for (int i = 0; i < NW; ++i) cur_w[i] = nxt_w[i];
        }
    }

    if constexpr (FUSE_OUT_HAD) {
        __shared__ float s_out[8][128];
        const int local_c0 = warp * 16 + group;
        const int m0 = tid4 * 2, m1 = m0 + 1;
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int base_m = p * 8;
            if (base_m + m0 < M_ROWS) { s_out[m0][local_c0] = d[p][0]; s_out[m0][local_c0 + 8] = d[p][2]; }
            if (base_m + m1 < M_ROWS) { s_out[m1][local_c0] = d[p][1]; s_out[m1][local_c0 + 8] = d[p][3]; }
            __syncthreads();
            const int m = base_m + warp;
            if (m < M_ROWS) {
                const int col_base = blockIdx.x * 128 + lane * 4;
                float v[4] = {s_out[warp][lane * 4 + 0], s_out[warp][lane * 4 + 1],
                              s_out[warp][lane * 4 + 2], s_out[warp][lane * 4 + 3]};
                warp_hadamard_128(v);
                const float4 sc = gl_load_h4(svh + col_base);
                *reinterpret_cast<float4*>(y_out + (size_t)m * N_dim + col_base) =
                    make_float4(v[0] * sc.x, v[1] * sc.y, v[2] * sc.z, v[3] * sc.w);
            }
            if constexpr (PASSES > 1) __syncthreads();
        }
    } else {
        const int col0 = tn * 16 + group;
        const int m0 = tid4 * 2, m1 = m0 + 1;
        #pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int r0 = p * 8 + m0;
            const int r1 = p * 8 + m1;
            if (r0 < M_ROWS) {
                atomicAdd(&y_out[(size_t)r0 * N_dim + col0],     d[p][0]);
                atomicAdd(&y_out[(size_t)r0 * N_dim + col0 + 8], d[p][2]);
            }
            if (r1 < M_ROWS) {
                atomicAdd(&y_out[(size_t)r1 * N_dim + col0],     d[p][1]);
                atomicAdd(&y_out[(size_t)r1 * N_dim + col0 + 8], d[p][3]);
            }
        }
    }
}

template <int M_ROWS>
inline void launch_gl_exl3_mma(
    cudaStream_t st, const Exl3Linear& W, const half* x_rot_h, float* y_out,
    int K_dim, int N_dim, int split_k = 1, const int* d_valid = nullptr) {
    const int n_blocks = N_dim / 128;
    if (split_k > 1) cudaMemsetAsync(y_out, 0, (size_t)M_ROWS * N_dim * sizeof(float), st);
    auto disp = [&](auto fuse_tag) {
        constexpr bool FUSE = decltype(fuse_tag)::value;
        dim3 grid(n_blocks, split_k);
        #define GL_EXL3_CASE(W16, KB, HLF) \
            case W16: gl_exl3_mma_kernel<KB, HLF, M_ROWS, FUSE><<<grid, 256, 0, st>>>(x_rot_h, W.trellis, W.svh, y_out, K_dim, N_dim, split_k); break;
        switch (W.w16) {
            GL_EXL3_CASE(40,  2, true)
            GL_EXL3_CASE(48,  3, false)
            GL_EXL3_CASE(56,  3, true)
            GL_EXL3_CASE(64,  4, false)
            GL_EXL3_CASE(72,  4, true)
            GL_EXL3_CASE(80,  5, false)
            GL_EXL3_CASE(96,  6, false)
            GL_EXL3_CASE(112, 7, false)
            GL_EXL3_CASE(128, 8, false)
            default: break;
        }
        #undef GL_EXL3_CASE
    };
    if (split_k == 1) {
        disp(std::true_type{});
    } else {
        disp(std::false_type{});
        gl_exl3_rot_out_f16_kernel<<<dim3(n_blocks, M_ROWS), 32, 0, st>>>(y_out, W.svh, N_dim, d_valid);
    }
}

// =============================================================================
// 5. Wide Batched INT8 Tensor-Core EXL3 Prefill (m16n8k32, TOK=64, W<=512)
//    Input activations rotated via H_128 and quantized to INT8 per 512-dim segment.
//    Note: K=6656 (13*512), K=19968 (39*512), K=4096 (8*512) are ALL exact multiples of 512!
// =============================================================================
__device__ __forceinline__ void gl_store_q8_512(const float (&v)[4], int warp, int lane, int8_t* dst, float* sc) {
    __shared__ float wm[4];
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) wm[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    const float s = mx > 1e-12f ? mx / 127.0f : 0.0f;
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (warp == 0 && lane == 0) *sc = s;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = warp * 128 + lane * 4 + i, in = k & 15;
        dst[(k & ~15) + ((in & 7) >> 1) * 4 + (in & 1) + ((in >> 3) << 1)] = (int8_t)__float2int_rn(v[i] * inv);
    }
}

// Grid: dim3(K / 512, M), 128 threads.
__global__ void gl_rot_in_q8_kernel(
    const float* __restrict__ x, const half* __restrict__ suh,
    int8_t* __restrict__ q, float* __restrict__ sc, int K, const int* __restrict__ valid_rows) {
    const int m = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (valid_rows && m >= *valid_rows) return;
    const int base = blockIdx.x * kQSeg + warp * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(x + (size_t)m * K + base);
    const float4 s = gl_load_h4(suh + base);
    float v[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
    ember::exl3::warp_hadamard_128(v);
    gl_store_q8_512(v, warp, lane, q + (size_t)m * K + blockIdx.x * kQSeg, sc + (size_t)m * (K / kQSeg) + blockIdx.x);
}

// Fused attn_out * sigmoid(gate) + suh + H_128 -> INT8. Grid: dim3(4096/512 = 8, M), 128 threads.
__global__ void gl_attn_gate_rot_in_q8_kernel(
    const float* __restrict__ attn_out, const float* __restrict__ gate_raw, const half* __restrict__ o_suh,
    int8_t* __restrict__ q, float* __restrict__ sc, const int* __restrict__ valid_rows) {
    const int m = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (valid_rows && m >= *valid_rows) return;
    const int base = blockIdx.x * kQSeg + warp * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(attn_out + (size_t)m * kQDim + base);
    const float4 g = *reinterpret_cast<const float4*>(gate_raw + (size_t)m * kQDim + base);
    const float4 s = gl_load_h4(o_suh + base);
    float v[4] = {
        (a.x / (1.0f + expf(-g.x))) * s.x,
        (a.y / (1.0f + expf(-g.y))) * s.y,
        (a.z / (1.0f + expf(-g.z))) * s.z,
        (a.w / (1.0f + expf(-g.w))) * s.w,
    };
    ember::exl3::warp_hadamard_128(v);
    gl_store_q8_512(v, warp, lane, q + (size_t)m * kQDim + blockIdx.x * kQSeg, sc + (size_t)m * (kQDim / kQSeg) + blockIdx.x);
}

// Fused silu(gate) * up + suh + H_128 -> INT8. Grid: dim3(19968/512 = 39, M), 128 threads.
__global__ void gl_swiglu_rot_in_q8_kernel(
    const float* __restrict__ gate_m, const float* __restrict__ up_m, const half* __restrict__ down_suh,
    int8_t* __restrict__ q, float* __restrict__ sc, const int* __restrict__ valid_rows) {
    const int m = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (valid_rows && m >= *valid_rows) return;
    const int base = blockIdx.x * kQSeg + warp * 128 + lane * 4;
    const float4 g = *reinterpret_cast<const float4*>(gate_m + (size_t)m * kI + base);
    const float4 u = *reinterpret_cast<const float4*>(up_m   + (size_t)m * kI + base);
    const float4 s = gl_load_h4(down_suh + base);
    float v[4] = {
        (g.x / (1.0f + expf(-g.x))) * u.x * s.x,
        (g.y / (1.0f + expf(-g.y))) * u.y * s.y,
        (g.z / (1.0f + expf(-g.z))) * u.z * s.z,
        (g.w / (1.0f + expf(-g.w))) * u.w * s.w,
    };
    ember::exl3::warp_hadamard_128(v);
    gl_store_q8_512(v, warp, lane, q + (size_t)m * kI + blockIdx.x * kQSeg, sc + (size_t)m * (kI / kQSeg) + blockIdx.x);
}

// Dense EXL3 INT8 Tensor Core GEMM (m16n8k32), TOK=64 tokens per CTA, fused H_128 + svh output!
// Grid: dim3(N / 128, 1, (rows + 63) / 64), 256 threads.
template <int K_BITS, bool HALF, int TOK = kWideTok>
__global__ __launch_bounds__(256, 2)
void gl_exl3_wide_q8_kernel(
    const int8_t* __restrict__   xq,
    const float* __restrict__    xs,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh,
    float* __restrict__          y_out,
    int                          K_dim,
    int                          N_dim,
    const int* __restrict__      valid_rows) {
    using namespace ember::exl3;
    const int tok0 = blockIdx.z * TOK;
    const int rows = *valid_rows;
    if (tok0 >= rows) return;

    __shared__ uint32_t sx[2][TOK][8];
    __shared__ float    sy[8][128];

    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0);
    constexpr int NT  = TOK / 8;
    constexpr int PER = TOK / 32;
    using Win = Q4wWindow<K_BITS, HALF>;
    constexpr int NW = Win::NW;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int group = lane >> 2;
    const int tid4  = lane & 3;
    const int xk    = tid & 7;
    const int pairs = K_dim >> 5;
    const int segs  = K_dim / kQSeg;
    const int tiles_n = N_dim >> 4;
    const int tn      = blockIdx.x * 8 + warp;
    const size_t stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g = trellis + (size_t)tn * tile_u32;
    const uint32_t* const g_end = g + (size_t)(K_dim >> 4) * stride;

    const uint32_t* xr[PER];
    uint32_t px[PER];
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int r = tok0 + (tid >> 3) + i * 32;
        xr[i] = (r < rows) ? (reinterpret_cast<const uint32_t*>(xq + (size_t)r * K_dim) + xk) : nullptr;
        sx[0][(tid >> 3) + i * 32][xk] = xr[i] ? __ldg(xr[i]) : 0u;
        px[i] = xr[i] ? __ldg(xr[i] + 8) : 0u;
    }

    int rs[NT][2];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int r0 = tok0 + t * 8 + tid4 * 2;
        rs[t][0] = (r0 < rows) ? r0 : -1;
        rs[t][1] = (r0 + 1 < rows) ? (r0 + 1) : -1;
    }

    float f[NT][4] = {};
    int   c[NT][4] = {};
    const Win win(lane);
    uint32_t w0[NW], w1[NW];
    #pragma unroll
    for (int i = 0; i < NW; ++i) w0[i] = __ldg(g + win.at[i]);
    g += stride;
    #pragma unroll
    for (int i = 0; i < NW; ++i) w1[i] = (g < g_end) ? __ldg(g + win.at[i]) : 0u;
    g += stride;

    auto next_s8 = [&](uint32_t& lo, uint32_t& hi) {
        uint32_t cur[NW];
        #pragma unroll
        for (int i = 0; i < NW; ++i) { cur[i] = w0[i]; w0[i] = w1[i]; }
        if (g < g_end) {
            #pragma unroll
            for (int i = 0; i < NW; ++i) w1[i] = __ldg(g + win.at[i]);
        }
        g += stride;
        win.decode_s8(cur, lo, hi);
    };

    __syncthreads();
    for (int s = 0; s < segs; ++s) {
        for (int k = s * (kQSeg / 32); k < (s + 1) * (kQSeg / 32); ++k) {
            const int cur = k & 1;
            if (k + 1 < pairs) {
                #pragma unroll
                for (int i = 0; i < PER; ++i) {
                    sx[cur ^ 1][(tid >> 3) + i * 32][xk] = px[i];
                    if (k + 2 < pairs && xr[i]) px[i] = __ldg(xr[i] + (k + 2) * 8);
                }
            }
            uint32_t a0, a1, a2, a3;
            next_s8(a0, a1);
            next_s8(a2, a3);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                int d0, d1, d2, d3;
                gl_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3,
                                   sx[cur][t * 8 + group][tid4], sx[cur][t * 8 + group][tid4 + 4]);
                c[t][0] += d0; c[t][1] += d1; c[t][2] += d2; c[t][3] += d3;
            }
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s0 = (rs[t][0] >= 0) ? (xs[(size_t)rs[t][0] * segs + s] * kCb8Scale) : 0.0f;
            const float s1 = (rs[t][1] >= 0) ? (xs[(size_t)rs[t][1] * segs + s] * kCb8Scale) : 0.0f;
            f[t][0] += (float)c[t][0] * s0; f[t][1] += (float)c[t][1] * s1;
            f[t][2] += (float)c[t][2] * s0; f[t][3] += (float)c[t][3] * s1;
            c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0;
        }
    }

    const int c0  = warp * 16 + group;
    const int m0  = tid4 * 2;
    const int col = blockIdx.x * 128 + lane * 4;
    const float4 sc = gl_load_h4(svh + col);
    #pragma unroll 1
    for (int t = 0; t < NT; ++t) {
        sy[m0][c0]     = f[t][0]; sy[m0 + 1][c0]     = f[t][1];
        sy[m0][c0 + 8] = f[t][2]; sy[m0 + 1][c0 + 8] = f[t][3];
        __syncthreads();
        const int m = tok0 + t * 8 + warp;
        if (m < rows) {
            float v[4] = {sy[warp][lane * 4 + 0], sy[warp][lane * 4 + 1],
                          sy[warp][lane * 4 + 2], sy[warp][lane * 4 + 3]};
            warp_hadamard_128(v);
            *reinterpret_cast<float4*>(y_out + (size_t)m * N_dim + col) =
                make_float4(v[0] * sc.x, v[1] * sc.y, v[2] * sc.z, v[3] * sc.w);
        }
        __syncthreads();
    }
}

inline void launch_gl_exl3_wide_q8(
    cudaStream_t st, const Exl3Linear& W, const int8_t* xq, const float* xs, float* y_out,
    int K_dim, int N_dim, int max_rows, const int* d_valid) {
    dim3 grid(N_dim / 128, 1, (max_rows + kWideTok - 1) / kWideTok);
    #define GL_WIDE_CASE(W16, KB, HLF) \
        case W16: gl_exl3_wide_q8_kernel<KB, HLF, kWideTok><<<grid, 256, 0, st>>>(xq, xs, W.trellis, W.svh, y_out, K_dim, N_dim, d_valid); break;
    switch (W.w16) {
        GL_WIDE_CASE(40,  2, true)
        GL_WIDE_CASE(48,  3, false)
        GL_WIDE_CASE(56,  3, true)
        GL_WIDE_CASE(64,  4, false)
        GL_WIDE_CASE(72,  4, true)
        GL_WIDE_CASE(80,  5, false)
        GL_WIDE_CASE(96,  6, false)
        GL_WIDE_CASE(112, 7, false)
        GL_WIDE_CASE(128, 8, false)
        default: break;
    }
    #undef GL_WIDE_CASE
}

// =============================================================================
// 6. Final Logit Scale (output_multiplier) + Tanh Softcap (20.0) + Native Top-64 Sampler
// =============================================================================
// Applies 20.0 * tanh((logits * 0.19611613513818404) / 20.0) to rows [0..M-1], cols [0..kVocab-1].
// Grid: dim3((kVocab + 255) / 256, M), 256 threads.
__global__ void gl_logit_softcap_kernel(float* __restrict__ logits, int stride_n) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kVocab) return;
    float* p = logits + (size_t)blockIdx.y * stride_n + c;
    constexpr float kMultOverCap = kOutMult / kSoftcap;
    *p = kSoftcap * tanhf((*p) * kMultOverCap);
}

__global__ void gl_logit_scale_only_kernel(float* __restrict__ logits, int stride_n) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kVocab) return;
    logits[(size_t)blockIdx.y * stride_n + c] *= kOutMult;
}

// Repetition + presence penalty over generated history window.
__global__ void gl_penalize_kernel(
    float* __restrict__ logits, const int* __restrict__ last_seen,
    const int32_t* __restrict__ toks, int step0, float rep_pen, float pres_pen, int stride_n) {
    const int v = blockIdx.x * 256 + threadIdx.x;
    if (v >= kVocab) return;
    const int row = blockIdx.y;
    bool seen = (last_seen[v] >= 0);
    for (int k = 0; k < row; ++k) if (toks[k] == v) seen = true;
    if (!seen) return;
    float x = logits[(size_t)row * stride_n + v];
    if (rep_pen != 1.0f) x = (x > 0.0f) ? (x / rep_pen) : (x * rep_pen);
    if (pres_pen != 0.0f) x -= pres_pen;
    logits[(size_t)row * stride_n + v] = x;
}

__global__ void gl_commit_history_kernel(int* __restrict__ last_seen, const int32_t* __restrict__ toks, int step0, int count) {
    for (int i = 0; i < count; ++i) {
        const int t = toks[i];
        if (t >= 0 && t < kVocab) last_seen[t] = step0 + i;
    }
}

// Argmax over 0..kVocab-1 for M rows.
// Stage 1: Grid dim3(kSampleTiles, M), 256 threads.
__global__ void gl_argmax_stage1_kernel(
    const float* __restrict__ logits, int stride_n,
    float* __restrict__ blk_v, int32_t* __restrict__ blk_i) {
    const int m = blockIdx.y, tid = threadIdx.x;
    const int base = blockIdx.x * 1024;
    const float* row = logits + (size_t)m * stride_n;
    float bv = -1e30f; int32_t bi = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = base + j * 256 + tid;
        if (idx < kVocab) {
            const float v = row[idx];
            if (v > bv) { bv = v; bi = idx; }
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t pi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid < 8) {
        bv = sv[tid]; bi = si[tid];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffu, bv, o);
            const int32_t pi = __shfl_xor_sync(0xffu, bi, o);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        if (tid == 0) {
            blk_v[m * kSampleTiles + blockIdx.x] = bv;
            blk_i[m * kSampleTiles + blockIdx.x] = bi;
        }
    }
}

// Stage 2: Grid M, 256 threads -> writes argmax id per row.
__global__ void gl_argmax_stage2_kernel(
    const float* __restrict__ blk_v, const int32_t* __restrict__ blk_i, int32_t* __restrict__ out_id) {
    const int m = blockIdx.x, tid = threadIdx.x;
    float bv = (tid < kSampleTiles) ? blk_v[m * kSampleTiles + tid] : -1e30f;
    int32_t bi = (tid < kSampleTiles) ? blk_i[m * kSampleTiles + tid] : 0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t pi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid < 8) {
        bv = sv[tid]; bi = si[tid];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffu, bv, o);
            const int32_t pi = __shfl_xor_sync(0xffu, bi, o);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        if (tid == 0) out_id[m] = bi;
    }
}

// Native Top-K (up to K <= 64, covering Glimmer's default top_k=64 AND DFlash2's top_k=16!)
// Stage 1: per-tile sorted top-K (each tile covers 1024 vocab entries). Grid: dim3(kSampleTiles, M), 256 threads.
__global__ void gl_topk_tile_kernel(
    const float* __restrict__ logits, int stride_n, int K,
    float* __restrict__ tile_v, int32_t* __restrict__ tile_i) {
    const int m = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x;
    const int base = tile * 1024;
    const float* row = logits + (size_t)m * stride_n;
    __shared__ float vals[1024];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int loc = j * 256 + tid;
        const int idx = base + loc;
        vals[loc] = (idx < kVocab) ? row[idx] : -1e30f;
    }
    __syncthreads();
    __shared__ float wv[8]; __shared__ int wi[8];
    const int out_base = (m * kSampleTiles + tile) * kTopKMax;
    for (int k = 0; k < K; ++k) {
        float bv = -1e30f; int bl = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int loc = j * 256 + tid;
            const float v = vals[loc];
            if (v > bv) { bv = v; bl = loc; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float pv = __shfl_xor_sync(0xffffffffu, bv, o);
            const int pl = __shfl_xor_sync(0xffffffffu, bl, o);
            if (pv > bv || (pv == bv && pl < bl)) { bv = pv; bl = pl; }
        }
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bl; }
        __syncthreads();
        if (tid == 0) {
            float mv = wv[0]; int ml = wi[0];
            for (int w = 1; w < 8; ++w) {
                if (wv[w] > mv || (wv[w] == mv && wi[w] < ml)) { mv = wv[w]; ml = wi[w]; }
            }
            vals[ml] = -1e30f;
            tile_v[out_base + k] = mv;
            tile_i[out_base + k] = base + ml;
        }
        __syncthreads();
    }
}

// Stage 2: merge kSampleTiles sorted lists into final sorted top-K per row. Grid: M, 256 threads.
__global__ void gl_topk_merge_kernel(
    const float* __restrict__ tile_v, const int32_t* __restrict__ tile_i, int K,
    float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    const int m = blockIdx.x, t = threadIdx.x;
    const int base = (m * kSampleTiles + t) * kTopKMax;
    int at = 0;
    __shared__ float wv[8]; __shared__ int wt[8];
    __shared__ int win;
    for (int k = 0; k < K; ++k) {
        float b = (t < kSampleTiles && at < K) ? tile_v[base + at] : -1e30f;
        int who = t;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, b, o);
            const int w = __shfl_xor_sync(0xffffffffu, who, o);
            if (v > b || (v == b && w < who)) { b = v; who = w; }
        }
        if ((t & 31) == 0) { wv[t >> 5] = b; wt[t >> 5] = who; }
        __syncthreads();
        if (t == 0) {
            int bm = 0;
            for (int i = 1; i < 8; ++i) if (wv[i] > wv[bm]) bm = i;
            win = wt[bm];
        }
        __syncthreads();
        if (win == t) {
            out_v[m * kTopKMax + k] = tile_v[base + at];
            out_i[m * kTopKMax + k] = tile_i[base + at];
            ++at;
        }
        __syncthreads();
    }
}

} // namespace ember::glimmer
