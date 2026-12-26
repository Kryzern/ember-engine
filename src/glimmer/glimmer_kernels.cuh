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
//     M=1..16 FP16 Tensor Core verify/decode AND W=256 INT8 m16n8k32 wide prefill!

#include "../exl3/exl3_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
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

constexpr int   kWideM       = 256;                 // 4 full 64-token INT8 MMA tiles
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

// FP16 MMA input layout: every 32-element chunk (two K-tiles) is permuted so that one lane reads its B operands
// {b0, b1} of BOTH tiles with a single 16-byte load. Written by every *_rot_in_f16 kernel, read by gl_exl3_tiles.
//   lane (mod 4) = t, tile = 0/1  ->  slot t * 8 + tile * 4 + {k = 2t, 2t+1, 2t+8, 2t+9}
// `row` is the row start, `k` the (multiple of 4) index of v[0].
__device__ __forceinline__ void gl_store_xrot(half* row, int k, const float (&v)[4]) {
    uint32_t* chunk = reinterpret_cast<uint32_t*>(row + (k & ~31));
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int   p = ((k & 31) >> 1) + i;  // half2 index inside the 32-element chunk
        const half2 h = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
        chunk[(p & 3) * 4 + (p >> 3) * 2 + ((p >> 2) & 1)] = *reinterpret_cast<const uint32_t*>(&h);
    }
}

__device__ __forceinline__ float4 gl_load_bf4(const uint16_t* p) {
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(p));
    return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                       __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u));
}

// Sum the split-K partials [split, rows, N] of 4 columns, then H_128 and svh: v = final projection output.
__device__ __forceinline__ void gl_reduce_rot_out(
    const float* part, const half* svh, int split, int rows, int N, int m, int col, float (&v)[4]) {
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    const float* p = part + (size_t)m * N + col;
    for (int s = 0; s < split; ++s, p += (size_t)rows * N) {
        const float4 a = *reinterpret_cast<const float4*>(p);
        v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
    }
    ember::exl3::warp_hadamard_128(v);
    const float4 sc = gl_load_h4(svh + col);
    v[0] *= sc.x; v[1] *= sc.y; v[2] *= sc.z; v[3] *= sc.w;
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
    int (&c)[4], // accumulated in place
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
    gl_store_xrot(x_rot_h + (size_t)m * K_dim, base, v);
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
        gl_store_xrot(out + (size_t)m * K_dim, base, v);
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
        gl_store_xrot(out + (size_t)m * K_dim, base, v);
    };
    emit(suh0, rot0);
    emit(suh1, rot1);
    emit(suh2, rot2);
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
    gl_store_xrot(x_rot_h + (size_t)m * kI, base, v);
}

// Deterministic split-K reduce + output Hadamard-128 + F16 svh. Grid: dim3(N/128, M), 32 threads.
__global__ void gl_exl3_reduce_rot_out_kernel(
    const float* __restrict__ part,   // [split, rows, N]
    float* __restrict__       y,      // [rows, N]
    const half* __restrict__  svh,
    int                       N_dim,
    int                       split,
    int                       rows,
    const int* __restrict__   valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int col = blockIdx.x * 128 + (threadIdx.x & 31) * 4;
    float v[4];
    gl_reduce_rot_out(part, svh, split, rows, N_dim, m, col, v);
    *reinterpret_cast<float4*>(y + (size_t)m * N_dim + col) = make_float4(v[0], v[1], v[2], v[3]);
}

// =============================================================================
// 4. EXL3 Tensor Core MMA for M = 1..16 rows, all 9 bit-widths (2.5..8.0 bpw)
//    One warp owns 16 output columns and walks its K-tiles two at a time:
//      - each tile is ONE coalesced load (32- or 64-bit per lane), prefetched a tile pair ahead in registers
//      - the pair is parked in per-warp SMEM and every lane picks its Q4wWindow words from there
//      - activations are read with one 16-byte load per 8 rows per tile pair (gl_store_xrot layout)
//    Weights are read once regardless of M; M > 8 runs a second MMA per tile.
// =============================================================================
constexpr int kMmaSmemWords = 1024; // 8 warps x 2 tiles x 64 words (8.0 bpw), shared by every bit-width branch
constexpr int kMaxSplit     = 8;

// CTAs per SM: M <= 4 fits in 40 registers/thread; more rows need more registers to avoid spilling.
template <int M_ROWS> constexpr int kMmaOcc = (M_ROWS <= 4) ? 6 : 5;

template <int K_BITS, bool HALF, int M_ROWS, int PASSES>
__device__ __forceinline__ void gl_exl3_tiles(
    const half* __restrict__     x_rot_h,
    const uint32_t* __restrict__ trellis,
    uint32_t* __restrict__       smem,     // [kMmaSmemWords]
    int K_dim, int N_dim, int tn, int tk_start, int tk_end,
    float (&d)[PASSES][4]) {
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32, NW = Win::NW;
    const int lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const Win win(lane);
    uint32_t* ws = smem + (threadIdx.x >> 5) * 128;

    const size_t stride = (size_t)(N_dim >> 4) * T;
    const uint32_t* g   = trellis + ((size_t)tk_start * (N_dim >> 4) + tn) * T;

    struct Pair { uint2 w[2]; uint4 x[PASSES]; };
    auto load = [&](Pair& p, int tk) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            p.w[t] = make_uint2(0u, 0u);
            if constexpr (T <= 32) { if (lane < T)     p.w[t].x = __ldg(g + lane); }
            else                   { if (lane < T / 2) p.w[t]   = __ldg(reinterpret_cast<const uint2*>(g) + lane); }
            g += stride;
        }
        #pragma unroll
        for (int q = 0; q < PASSES; ++q) {
            const int m = q * 8 + group;
            p.x[q] = make_uint4(0u, 0u, 0u, 0u);
            if (m < M_ROWS) p.x[q] = __ldg(reinterpret_cast<const uint4*>(x_rot_h + (size_t)m * K_dim + (tk << 4)) + tid4);
        }
    };

    if (tk_start >= tk_end) return;
    Pair cur, nxt;
    load(cur, tk_start);
    #pragma unroll 1
    for (int tk = tk_start; tk < tk_end; tk += 2) {
        if (tk + 2 < tk_end) load(nxt, tk + 2);
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            if constexpr (T <= 32) { if (lane < T)     ws[t * 64 + lane] = cur.w[t].x; }
            else                   { if (lane < T / 2) reinterpret_cast<uint2*>(ws + t * 64)[lane] = cur.w[t]; }
        }
        __syncwarp();
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t w[NW], a0, a1, a2, a3;
            #pragma unroll
            for (int i = 0; i < NW; ++i) w[i] = ws[t * 64 + win.at[i]];
            win.decode_f16(w, a0, a1, a2, a3);
            #pragma unroll
            for (int q = 0; q < PASSES; ++q) {
                gl_mma_m16n8k16_f16(d[q][0], d[q][1], d[q][2], d[q][3], a0, a1, a2, a3,
                                    t ? cur.x[q].z : cur.x[q].x, t ? cur.x[q].w : cur.x[q].y);
            }
        }
        __syncwarp();
        cur = nxt;
    }
}

// Single matrix, no split, fused output H_128 + svh (lm_head, DFlash-2). Grid: N / 128, 256 threads.
template <int K_BITS, bool HALF, int M_ROWS>
__global__ __launch_bounds__(256, kMmaOcc<M_ROWS>)
void gl_exl3_mma_kernel(
    const half* __restrict__     x_rot_h,
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh,
    float* __restrict__          y_out,
    int                          K_dim,
    int                          N_dim) {
    constexpr int PASSES = (M_ROWS > 8) ? 2 : 1;
    __shared__ __align__(8) uint32_t smem[kMmaSmemWords];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    float d[PASSES][4] = {};
    gl_exl3_tiles<K_BITS, HALF, M_ROWS, PASSES>(x_rot_h, trellis, smem, K_dim, N_dim, blockIdx.x * 8 + warp, 0, K_dim >> 4, d);

    float* s_out = reinterpret_cast<float*>(smem); // [8][128]
    const int c0 = warp * 16 + group, m0 = tid4 * 2;
    const int col = blockIdx.x * 128 + lane * 4;
    const float4 sc = gl_load_h4(svh + col);
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        s_out[m0 * 128 + c0]       = d[q][0]; s_out[m0 * 128 + c0 + 8]       = d[q][2];
        s_out[(m0 + 1) * 128 + c0] = d[q][1]; s_out[(m0 + 1) * 128 + c0 + 8] = d[q][3];
        __syncthreads();
        const int m = q * 8 + warp;
        if (m < M_ROWS) {
            const float* so = s_out + warp * 128 + lane * 4;
            float v[4] = {so[0], so[1], so[2], so[3]};
            ember::exl3::warp_hadamard_128(v);
            *reinterpret_cast<float4*>(y_out + (size_t)m * N_dim + col) =
                make_float4(v[0] * sc.x, v[1] * sc.y, v[2] * sc.z, v[3] * sc.w);
        }
        if constexpr (PASSES > 1) __syncthreads();
    }
}

// Up to 4 matrices of any shape / bit-width in ONE launch. Each block computes 128 columns over 1/split of K and
// stores raw partials part[split, M, N]: no memset, no atomics, bit-reproducible. The consumer reduces them.
struct GlExl3Job {
    const uint32_t* trellis;
    const half*     x_rot;
    float*          part;
    int             K, N, w16, split;
};
struct GlExl3Batch {
    GlExl3Job job[4] = {};
    int       n      = 0;
    void add(const Exl3Linear& W, const half* x_rot, float* part, int K, int N, int split) {
        job[n++] = {W.trellis, x_rot, part, K, N, W.w16, split};
    }
    int blocks() const {
        int b = 0;
        for (int i = 0; i < n; ++i) b += job[i].N / 128 * job[i].split;
        return b;
    }
};

template <int M_ROWS>
__global__ __launch_bounds__(256, kMmaOcc<M_ROWS>)
void gl_exl3_batch_kernel(GlExl3Batch b) {
    constexpr int PASSES = (M_ROWS > 8) ? 2 : 1;
    __shared__ __align__(8) uint32_t smem[kMmaSmemWords];
    int i = 0, blk = blockIdx.x;
    while (i < b.n - 1 && blk >= (b.job[i].N >> 7) * b.job[i].split) {
        blk -= (b.job[i].N >> 7) * b.job[i].split;
        ++i;
    }
    const GlExl3Job j = b.job[i];
    const int nblk = j.N >> 7, split = blk / nblk;
    const int tn   = (blk - split * nblk) * 8 + (threadIdx.x >> 5);
    const int per  = (((j.K >> 5) + j.split - 1) / j.split) * 2; // tile pairs stay together
    const int tk0  = split * per, tk1 = min(tk0 + per, j.K >> 4);

    float d[PASSES][4] = {};
    #define GL_EXL3_CASE(W16, KB, HLF) \
        case W16: gl_exl3_tiles<KB, HLF, M_ROWS, PASSES>(j.x_rot, j.trellis, smem, j.K, j.N, tn, tk0, tk1, d); break;
    switch (j.w16) {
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

    const int lane = threadIdx.x & 31, m0 = (lane & 3) * 2;
    float* out = j.part + (size_t)split * M_ROWS * j.N + tn * 16 + (lane >> 2);
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = q * 8 + m0 + r;
            if (m < M_ROWS) {
                out[(size_t)m * j.N]     = d[q][r];
                out[(size_t)m * j.N + 8] = d[q][r + 2];
            }
        }
    }
}

// Largest split that keeps every block of a launch resident at once (one wave, no straggler tail).
template <int M_ROWS>
inline int gl_pick_split(int n_cols, int sm_count, int max_split = kMaxSplit) {
    return std::min(max_split, std::max(1, sm_count * kMmaOcc<M_ROWS> / (n_cols / 128)));
}

template <int M_ROWS>
inline void launch_gl_exl3_batch(cudaStream_t st, const GlExl3Batch& b) {
    gl_exl3_batch_kernel<M_ROWS><<<b.blocks(), 256, 0, st>>>(b);
}

// y_out[M, N] = W @ x. split_k > 1 needs `part` [split_k, M, N] as scratch.
template <int M_ROWS>
inline void launch_gl_exl3_mma(
    cudaStream_t st, const Exl3Linear& W, const half* x_rot_h, float* y_out,
    int K_dim, int N_dim, int split_k = 1, const int* d_valid = nullptr, float* part = nullptr) {
    const int n_blocks = N_dim / 128;
    if (split_k > 1 && part) {
        GlExl3Batch b;
        b.add(W, x_rot_h, part, K_dim, N_dim, split_k);
        launch_gl_exl3_batch<M_ROWS>(st, b);
        gl_exl3_reduce_rot_out_kernel<<<dim3(n_blocks, M_ROWS), 32, 0, st>>>(part, y_out, W.svh, N_dim, split_k, M_ROWS, d_valid);
        return;
    }
    #define GL_EXL3_CASE(W16, KB, HLF) \
        case W16: gl_exl3_mma_kernel<KB, HLF, M_ROWS><<<n_blocks, 256, 0, st>>>(x_rot_h, W.trellis, W.svh, y_out, K_dim, N_dim); break;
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
}

// -----------------------------------------------------------------------------
// 4b. Fused epilogues: consume raw split-K partials and emit the next projection's rotated input directly
// -----------------------------------------------------------------------------

// Everything between two projections that touches the residual, for one row per block:
//   h += CenteredRMSNorm(H_128(sum(part)) * svh, post_w, 1e-8)        (skipped when !HAS_SUB, i.e. right after embed)
//   taps[m, tap_slot] = h                                             (optional)
//   rot[i] = H_128(RMSNorm(h, pre_w, 1e-5) * suh[i]), i < N_ROT
// Grid: M, 416 threads (13 warps x 4 Hadamard groups = 52 * 128 = 6656 exact).
struct GlResidualStep {
    const float*    part      = nullptr; // [split, rows, kH]
    const half*     svh       = nullptr;
    const uint16_t* post_w    = nullptr;
    int             split     = 1;
    int             rows      = 1;
    float*          h         = nullptr; // [rows, kH]
    float*          taps      = nullptr; // [rows, 5, kH]
    int             tap_slot  = 0;
    const uint16_t* pre_w     = nullptr;
    float           pre_bias  = 1.0f;    // 1 = centered (1 + w), 0 = standard (w)
    const half*     suh[4]    = {};
    half*           rot[4]    = {};
};

constexpr int kResThreads = 416;

template <int N_ROT, bool HAS_SUB>
__global__ __launch_bounds__(kResThreads)
void gl_residual_step_kernel(GlResidualStep a) {
    const int m = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sq[2][13];
    auto inv_rms = [&](float s, int slot, float eps) {
        s = gl_wsum(s);
        if (lane == 0) sq[slot][warp] = s;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 13; ++w) tot += sq[slot][w];
        return rsqrtf(tot * (1.0f / (float)kH) + eps);
    };
    auto col = [&](int g) { return (warp * 4 + g) * 128 + lane * 4; };

    float* hr = a.h + (size_t)m * kH;
    float4 h[4], pre[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        h[g]   = *reinterpret_cast<const float4*>(hr + col(g));
        pre[g] = gl_load_bf4(a.pre_w + col(g));
    }

    if constexpr (HAS_SUB) {
        float v[4][4], s = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            gl_reduce_rot_out(a.part, a.svh, a.split, a.rows, kH, m, col(g), v[g]);
            s += v[g][0] * v[g][0] + v[g][1] * v[g][1] + v[g][2] * v[g][2] + v[g][3] * v[g][3];
        }
        const float inv = inv_rms(s, 0, kPostNormEps);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 w = gl_load_bf4(a.post_w + col(g));
            h[g].x += v[g][0] * inv * (1.0f + w.x);
            h[g].y += v[g][1] * inv * (1.0f + w.y);
            h[g].z += v[g][2] * inv * (1.0f + w.z);
            h[g].w += v[g][3] * inv * (1.0f + w.w);
            *reinterpret_cast<float4*>(hr + col(g)) = h[g];
        }
    }
    if (a.taps) {
        float* tr = a.taps + ((size_t)m * 5 + a.tap_slot) * kH;
        #pragma unroll
        for (int g = 0; g < 4; ++g) *reinterpret_cast<float4*>(tr + col(g)) = h[g];
    }

    float s = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) s += h[g].x * h[g].x + h[g].y * h[g].y + h[g].z * h[g].z + h[g].w * h[g].w;
    const float inv = inv_rms(s, 1, kRmsEps);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        h[g].x *= inv * (a.pre_bias + pre[g].x);
        h[g].y *= inv * (a.pre_bias + pre[g].y);
        h[g].z *= inv * (a.pre_bias + pre[g].z);
        h[g].w *= inv * (a.pre_bias + pre[g].w);
    }
    #pragma unroll
    for (int i = 0; i < N_ROT; ++i) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float4 su = gl_load_h4(a.suh[i] + col(g));
            float v[4] = {h[g].x * su.x, h[g].y * su.y, h[g].z * su.z, h[g].w * su.w};
            ember::exl3::warp_hadamard_128(v);
            gl_store_xrot(a.rot[i] + (size_t)m * kH, col(g), v);
        }
    }
}

// q/k/v partials -> reduce + H_128 + svh -> weightless QK-norm -> RoPE (sliding) or NoPE (global) -> Q to q_out,
// K/V to the FP16 ring (sliding) or the Q4_0 linear cache (global). One head = one Hadamard group = one warp.
// Grid: dim3(kHeads + kKvHeads, M), 32 threads.
struct GlQkvPrep {
    const float *pq, *pk, *pv;       // [split, rows, 4096 | 256 | 256]
    const half  *svq, *svk, *svv;
    int          split, rows;
    float       *q_out;              // [rows, 4096]
    half        *swa_k, *swa_v;      // [ring, 2, 128]
    int          ring_mask;
    uint32_t    *full_kq, *full_vq;  // [max_seq, 2, 16]
    half        *full_ks, *full_vs;  // [max_seq, 2, 4]
    const int   *d_pos;
};

// 128 floats (4 per lane) -> 16 u32 of nibbles + 4 half scales, one scale per 32 dims (8 lanes).
__device__ __forceinline__ void gl_warp_pack_q4(const float (&v)[4], uint32_t* q_dst, half* s_dst) {
    const int lane = threadIdx.x & 31;
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc  = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
    const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if ((lane & 7) == 0) s_dst[lane >> 3] = __float2half_rn(sc);
    uint32_t p = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) p |= (uint32_t)(max(-7, min(7, __float2int_rn(v[j] * isc))) + 8) << (j * 4);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, p, 1);
    if ((lane & 1) == 0) q_dst[lane >> 1] = p | (hi << 16);
}

template <bool FULL>
__global__ __launch_bounds__(32)
void gl_qkv_prep_kernel(GlQkvPrep a) {
    const int m = blockIdx.y, blk = blockIdx.x, lane = threadIdx.x & 31;
    const int pos  = *a.d_pos + m;
    const bool isq = blk < kHeads;
    const int head = isq ? blk : blk - kHeads;
    const int col  = head * kHeadDim + lane * 4;

    float v[4];
    gl_reduce_rot_out(isq ? a.pq : a.pk, isq ? a.svq : a.svk, a.split, a.rows, isq ? kQDim : kKvDim, m, col, v);
    const float ss  = gl_wsum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + kRmsEps) * (isq ? kQkScale : 1.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= inv;
    if constexpr (!FULL) {
        // Half-split RoPE: dim i pairs with i + 64, which is the same slot 16 lanes away.
        const bool hi = lane >= 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[j], 16);
            float sn, cs;
            sincosf((float)pos * powf(kRopeTheta, -(float)((lane & 15) * 4 + j) / 64.0f), &sn, &cs);
            v[j] = v[j] * cs + (hi ? peer : -peer) * sn;
        }
    }
    if (isq) {
        *reinterpret_cast<float4*>(a.q_out + (size_t)m * kQDim + col) = make_float4(v[0], v[1], v[2], v[3]);
        return;
    }
    float w[4];
    gl_reduce_rot_out(a.pv, a.svv, a.split, a.rows, kKvDim, m, col, w);
    if constexpr (FULL) {
        const size_t at = (size_t)pos * kKvHeads + head;
        gl_warp_pack_q4(v, a.full_kq + at * 16, a.full_ks + at * 4);
        gl_warp_pack_q4(w, a.full_vq + at * 16, a.full_vs + at * 4);
    } else {
        const size_t at = ((size_t)(pos & a.ring_mask) * kKvHeads + head) * kHeadDim + lane * 4;
        const half2 k0 = __floats2half2_rn(v[0], v[1]), k1 = __floats2half2_rn(v[2], v[3]);
        const half2 v0 = __floats2half2_rn(w[0], w[1]), v1 = __floats2half2_rn(w[2], w[3]);
        *reinterpret_cast<uint2*>(a.swa_k + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&k0), *reinterpret_cast<const uint32_t*>(&k1));
        *reinterpret_cast<uint2*>(a.swa_v + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&v0), *reinterpret_cast<const uint32_t*>(&v1));
    }
}

// Merge attention splits, reduce the gate partials, and rotate for o_proj:
//   x_rot[m] = H_128(softmax_merge(part_o) * sigmoid(gate) * o_suh). Grid: dim3(kHeads, M), 32 threads.
__global__ __launch_bounds__(32)
void gl_attn_merge_gate_rot_kernel(
    const float* __restrict__ part_o,     // [M, kHeads, attn_splits, 128]
    const float* __restrict__ part_ml,    // [M, kHeads, attn_splits, 2] = {max, sum}
    const float* __restrict__ gate_part,  // [split, rows, 4096]
    const half* __restrict__  gate_svh,
    const half* __restrict__  o_suh,
    half* __restrict__        x_rot,
    int attn_splits, int split, int rows) {
    const int m = blockIdx.y, lane = threadIdx.x & 31;
    const int col = blockIdx.x * kHeadDim + lane * 4;
    const size_t base = ((size_t)m * kHeads + blockIdx.x) * attn_splits;
    float mx = -1e30f, l = 0.0f;
    for (int s = 0; s < attn_splits; ++s) {
        const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
        if (ml.y > 0.0f) mx = fmaxf(mx, ml.x);
    }
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < attn_splits; ++s) {
        const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
        const float4 p  = reinterpret_cast<const float4*>(part_o + (base + s) * kHeadDim)[lane];
        if (ml.y > 0.0f) {
            const float f = expf(ml.x - mx);
            l += f * ml.y;
            o.x += f * p.x; o.y += f * p.y; o.z += f * p.z; o.w += f * p.w;
        }
    }
    const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float g[4];
    gl_reduce_rot_out(gate_part, gate_svh, split, rows, kQDim, m, col, g);
    const float4 su = gl_load_h4(o_suh + col);
    float v[4] = {
        o.x * il / (1.0f + expf(-g[0])) * su.x,
        o.y * il / (1.0f + expf(-g[1])) * su.y,
        o.z * il / (1.0f + expf(-g[2])) * su.z,
        o.w * il / (1.0f + expf(-g[3])) * su.w,
    };
    ember::exl3::warp_hadamard_128(v);
    gl_store_xrot(x_rot + (size_t)m * kQDim, col, v);
}

// mlp gate/up partials -> x_rot[m] = H_128(silu(gate) * up * down_suh). Grid: dim3(156, M), 32 threads.
__global__ __launch_bounds__(32)
void gl_swiglu_part_rot_kernel(
    const float* __restrict__ gate_part, // [split, rows, 19968]
    const float* __restrict__ up_part,
    const half* __restrict__  gate_svh,
    const half* __restrict__  up_svh,
    const half* __restrict__  down_suh,
    half* __restrict__        x_rot,
    int split, int rows) {
    const int m = blockIdx.y, col = blockIdx.x * 128 + (threadIdx.x & 31) * 4;
    float g[4], v[4];
    gl_reduce_rot_out(gate_part, gate_svh, split, rows, kI, m, col, g);
    gl_reduce_rot_out(up_part,   up_svh,   split, rows, kI, m, col, v);
    const float4 su = gl_load_h4(down_suh + col);
    v[0] *= g[0] / (1.0f + expf(-g[0])) * su.x;
    v[1] *= g[1] / (1.0f + expf(-g[1])) * su.y;
    v[2] *= g[2] / (1.0f + expf(-g[2])) * su.z;
    v[3] *= g[3] / (1.0f + expf(-g[3])) * su.w;
    ember::exl3::warp_hadamard_128(v);
    gl_store_xrot(x_rot + (size_t)m * kI, col, v);
}

// =============================================================================
// 5. Wide Batched INT8 Tensor-Core EXL3 Prefill (m16n8k32, TOK=64, W<=256)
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
// OCC = CTAs per SM: 2 is fastest per block, 3 (some spilling) wins once a launch needs more than 2 per SM.
template <int K_BITS, bool HALF, int OCC, int TOK = kWideTok>
__global__ __launch_bounds__(256, OCC)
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
                gl_mma_m16n8k32_s8(c[t], a0, a1, a2, a3,
                                   sx[cur][t * 8 + group][tid4], sx[cur][t * 8 + group][tid4 + 4]);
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
    int K_dim, int N_dim, int max_rows, int sm_count, const int* d_valid) {
    dim3 grid(N_dim / 128, 1, (max_rows + kWideTok - 1) / kWideTok);
    const bool dense = (int)(grid.x * grid.z) > 2 * sm_count;
    #define GL_WIDE_CASE(W16, KB, HLF) \
        case W16: \
            if (dense) gl_exl3_wide_q8_kernel<KB, HLF, 3><<<grid, 256, 0, st>>>(xq, xs, W.trellis, W.svh, y_out, K_dim, N_dim, d_valid); \
            else       gl_exl3_wide_q8_kernel<KB, HLF, 2><<<grid, 256, 0, st>>>(xq, xs, W.trellis, W.svh, y_out, K_dim, N_dim, d_valid); \
            break;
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
