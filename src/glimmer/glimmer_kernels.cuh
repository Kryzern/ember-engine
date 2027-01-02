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
//   - Supports ALL EXL3 bit-widths {2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0} in both
//     M=1..16 FP16 Tensor Core verify/decode AND W=256 INT8 m16n8k32 wide prefill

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

constexpr int   kWideM       = 256;                 // prefill chunk
constexpr int   kWideTok     = 128;                 // prefill tokens per weight read
constexpr int   kQSeg        = 512;
constexpr int   kMaxSplit    = 8;                   // K-splits of one EXL3 GEMM
constexpr int   kSampleTiles = 198;                 // ceil(202048 / 1024) = 198
constexpr int   kDfTop       = 16;                  // candidates per drafted slot
constexpr int   kCandMax     = 512;                 // sampling candidates of a row handed to the host, see GlCand
constexpr int   kCandBins    = 2048;                // logit histogram that finds them

#ifndef EMBER_COPY_ROWS
#define EMBER_COPY_ROWS 32
#endif
constexpr int   kDraftRows   = 16;                  // nodes of the drafter's tree
constexpr int   kMaxVer      = EMBER_COPY_ROWS;     // widest exact verify pass: copy rounds
constexpr int   kTreeDepth   = kMaxVer;                  // deepest path: a whole copy round (drafter trees stay below kDraftRows)

// Speculative tree of a verify pass. Node m is row m of the graph and KV slot p0 + m; its token stands at position
// p0 + depth[m]. A parent always comes before its children, so the first W nodes are a valid tree for every W.
// anc[m][d] is the node at depth d on the path to m (d <= depth[m]); a plain continuation is depth[m] = m, anc[m][d] = d.
struct GlTree {
    int32_t depth[kMaxVer];
    uint8_t anc[kMaxVer][kTreeDepth];
    void set_linear() {
        for (int m = 0; m < kMaxVer; ++m) {
            depth[m] = m;
            for (int d = 0; d < kTreeDepth; ++d) anc[m][d] = (uint8_t)std::min(d, m);
        }
    }
};

struct GlPath { // accepted nodes of a round, node[k] at depth k
    int     n = 0;
    uint8_t node[kTreeDepth] = {};
};

// 13 global layers, Q4_0: positions below `dev` live in VRAM, the rest in mapped host RAM (`host`). Attention never reads
// `host`: every pass copies the cold part of a layer to `stage`, one VRAM buffer shared by all layers, before it gets there.
// All pointers are per layer and already shifted, so every side is indexed by the absolute position:
// [pos, 2, 16] nibble words, [pos, 2, 4] scales.
struct GlFullKv {
    struct Side { uint32_t *kq, *vq; half *ks, *vs; } vram, stage, host;
    int dev;
    __host__ __device__ __forceinline__ const Side& at(int pos) const { return pos < dev ? vram : stage; }
};

struct Exl3Linear {
    const uint32_t* trellis = nullptr;
    const half*     suh     = nullptr;
    const half*     svh     = nullptr;
    int             w16     = 64; // 16 * bpw: 32,40,48,56,64,72,80,96,112,128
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
    // All loads go out before the first sum: one memory latency instead of `split` in a row
    const float4* p = reinterpret_cast<const float4*>(part + (size_t)m * N + col);
    const size_t step = (size_t)rows * N / 4;
    float4 a[kMaxSplit];
    #pragma unroll
    for (int s = 0; s < kMaxSplit; ++s) if (s < split) a[s] = p[s * step];
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    #pragma unroll
    for (int s = 0; s < kMaxSplit; ++s)
        if (s < split) { v[0] += a[s].x; v[1] += a[s].y; v[2] += a[s].z; v[3] += a[s].w; }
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
    const uint16_t* __restrict__        embd_mapped,
    const int32_t* __restrict__         tok_ids,
    float* __restrict__                 h_out,
    const int* __restrict__             valid_rows,
    const uint16_t* const* __restrict__ d_img_ptr = nullptr) {
    const int m = blockIdx.x;
    if (valid_rows && m >= *valid_rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int id   = tok_ids[m];
    const uint16_t* row = (id < 0 && d_img_ptr && *d_img_ptr)
                        ? ((*d_img_ptr) + (size_t)(-id - 1) * kH)
                        : (embd_mapped + (size_t)id * kH);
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
// 3. EXL3 Input Rotation (Hadamard-128 + F16 suh) & Fused Gating / SwiGLU Rotations
// =============================================================================
// Standard input rotation: x_rot_h[m, K] = H_128(x[m, K] * suh[K]). Grid: dim3(K/128, M), 32 threads.
__global__ void gl_exl3_rot_in_f16_kernel(
    const float* __restrict__ x,
    const half* __restrict__  suh,
    half* __restrict__        x_rot_h,
    int                       K_dim,
    const int* __restrict__   valid_rows,
    const int* __restrict__   row_map) { // row m reads x[row_map[m]]
    const int m = blockIdx.y;
    if (m >= *valid_rows) return;
    const int lane = threadIdx.x & 31;
    const int base = blockIdx.x * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(x + (size_t)row_map[m] * K_dim + base);
    const float4 s = gl_load_h4(suh + base);
    float v[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
    ember::exl3::warp_hadamard_128(v);
    gl_store_xrot(x_rot_h + (size_t)m * K_dim, base, v);
}

// =============================================================================
// 4. EXL3 Tensor Core MMA for M = 1..16 rows, all 10 bit-widths (2.0..8.0 bpw)
//    One warp owns 32 output columns (two 16-column tiles) and walks their K-tiles two at a time:
//      - each tile is ONE coalesced load (32- or 64-bit per lane), prefetched a tile pair ahead in registers
//      - the four tiles are parked in per-warp SMEM and every lane picks its Q4wWindow words from there
//      - both column tiles use the same activations: one 16-byte load per 8 rows per tile pair (gl_store_xrot layout). At
//        M = 16 activations are 4x the bytes of the weights, so this halves most of what the SM reads
//    Weights are read once regardless of M; M > 8 runs a second MMA per tile. Every column is one unbroken chain of MMAs over
//    its K range, so the results do not depend on how columns are grouped into warps and blocks.
// =============================================================================
constexpr int kMmaCols      = 2;                   // 16-column tiles per warp
constexpr int kMmaBlockN    = 8 * kMmaCols * 16;   // output columns per block of 256 threads
constexpr int kMmaSmemWords = kMmaCols * 1024;     // 8 warps x 2 column tiles x 2 K-tiles x 64 words (8.0 bpw)
constexpr int kMmaOcc       = 3;                   // CTAs per SM, 80 registers per thread

// Q8 = INT8 activations in gl_put_q8 layout and int32 sums (DFlash-2 drafter only): one m16n8k32 per tile pair instead of
// two m16n8k16, and half the activation traffic. The target model always runs in FP16.
template <bool Q8> struct GlMmaIo        { using X = uint4; using D = float; static constexpr int kBytes = 2; };
template <>        struct GlMmaIo<true>  { using X = uint2; using D = int;   static constexpr int kBytes = 1; };

__device__ __forceinline__ uint32_t gl_ldg_ef_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.nc.L1::evict_first.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint2 gl_ldg_ef_u2(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.nc.L1::evict_first.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

template <int K_BITS, bool HALF, int M_ROWS, int PASSES, bool Q8 = false>
__device__ __forceinline__ void gl_exl3_tiles(
    const void* __restrict__     x_rot,
    const uint32_t* __restrict__ trellis,
    uint32_t* __restrict__       smem,     // [kMmaSmemWords]
    int K_dim, int N_dim,
    int tn,                                // first of the warp's column tiles
    int tk0, int tk1,                      // K-tile range
    typename GlMmaIo<Q8>::D (&d)[kMmaCols][PASSES][4]) {
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    using X   = typename GlMmaIo<Q8>::X;
    constexpr int T = Win::tile_u32, NW = Win::NW, C = kMmaCols;
    const int lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const Win win(lane);
    uint32_t* ws = smem + (threadIdx.x >> 5) * (128 * C);

    // Loop state is kept small: 32-bit strides, one weight and one activation pointer.
    const uint32_t stride = (uint32_t)(N_dim >> 4) * T;
    const uint32_t x_hi   = (uint32_t)K_dim; // 8 rows of K activations, in X
    const uint32_t* g = trellis + ((size_t)tk0 * (N_dim >> 4) + tn) * T;
    const X* x = reinterpret_cast<const X*>(static_cast<const uint8_t*>(x_rot) + ((size_t)group * K_dim + (tk0 << 4)) * GlMmaIo<Q8>::kBytes) + tid4;

    struct Pair { uint2 w[C][2]; X x[PASSES]; };
    auto load = [&](Pair& p) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const uint32_t* gt = g + t * stride + c * T;
                p.w[c][t] = make_uint2(0u, 0u);
                if constexpr (T <= 32) { if (lane < T)     p.w[c][t].x = gl_ldg_ef_u32(gt + lane); }
                else                   { if (lane < T / 2) p.w[c][t]   = gl_ldg_ef_u2(gt + lane * 2); }
            }
        }
        g += 2 * stride;
        #pragma unroll
        for (int q = 0; q < PASSES; ++q) {
            p.x[q] = X{};
            if (q * 8 + group < M_ROWS) p.x[q] = __ldg(x + q * x_hi);
        }
        x += 4;
    };

    const int len = (tk1 - tk0 + 1) >> 1;
    if (len <= 0) return;
    Pair cur, nxt;
    load(cur);
    #pragma unroll 1
    for (int k = 1; k <= len; ++k) {
        // Park the current pairs first: their weight registers are free before the next ones are loaded.
        #pragma unroll
        for (int i = 0; i < 2 * C; ++i) {
            const uint2 w = cur.w[i >> 1][i & 1];
            if constexpr (T <= 32) { if (lane < T)     ws[i * 64 + lane] = w.x; }
            else                   { if (lane < T / 2) reinterpret_cast<uint2*>(ws + i * 64)[lane] = w; }
        }
        if (k < len) load(nxt);
        __syncwarp();
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            uint32_t s8[4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t w[NW];
                #pragma unroll
                for (int n = 0; n < NW; ++n) w[n] = ws[(c * 2 + t) * 64 + win.at[n]];
                if constexpr (Q8) {
                    win.decode_s8(w, s8[2 * t], s8[2 * t + 1]);
                } else {
                    uint32_t a0, a1, a2, a3;
                    win.decode_f16(w, a0, a1, a2, a3);
                    #pragma unroll
                    for (int q = 0; q < PASSES; ++q)
                        gl_mma_m16n8k16_f16(d[c][q][0], d[c][q][1], d[c][q][2], d[c][q][3], a0, a1, a2, a3,
                                            t ? cur.x[q].z : cur.x[q].x, t ? cur.x[q].w : cur.x[q].y);
                }
            }
            if constexpr (Q8) {
                #pragma unroll
                for (int q = 0; q < PASSES; ++q) gl_mma_m16n8k32_s8(d[c][q], s8[0], s8[1], s8[2], s8[3], cur.x[q].x, cur.x[q].y);
            }
        }
        __syncwarp();
        cur = nxt;
    }
}

// lm_head: no split, fused output H_128 + svh. CAP: final logits, i.e. output_multiplier and tanh softcap.
// Grid: ceil(N / kMmaBlockN), 256 threads.
__device__ __forceinline__ float gl_softcap(float x) {
    constexpr float kMultOverCap = kOutMult / kSoftcap;
    return kSoftcap * tanhf(x * kMultOverCap);
}
template <int K_BITS, bool HALF, int M_ROWS, bool Q8, bool CAP>
__global__ __launch_bounds__(256, (M_ROWS > 16 ? 2 : kMmaOcc))
void gl_exl3_mma_kernel(
    const void* __restrict__     x_rot,
    const float* __restrict__    xs,       // Q8: [M_ROWS] row scales
    const uint32_t* __restrict__ trellis,
    const half* __restrict__     svh,
    float* __restrict__          y_out,
    int                          K_dim,
    int                          N_dim) {
    constexpr int PASSES = (M_ROWS + 7) / 8, C = kMmaCols;
    __shared__ __align__(8) uint32_t smem[kMmaSmemWords];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int tn = (blockIdx.x * 8 + warp) * C;
    typename GlMmaIo<Q8>::D d[C][PASSES][4] = {};
    // N is a multiple of 128: in the last block the upper warps may have no columns
    if (tn * 16 < N_dim) gl_exl3_tiles<K_BITS, HALF, M_ROWS, PASSES, Q8>(x_rot, trellis, smem, K_dim, N_dim, tn, 0, K_dim >> 4, d);

    float* s_out = reinterpret_cast<float*>(smem); // [8][kMmaBlockN]
    static_assert(8 * kMmaBlockN <= kMmaSmemWords);
    const int m0 = tid4 * 2;
    __syncthreads();
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            float* o = s_out + m0 * kMmaBlockN + (warp * C + c) * 16 + group;
            o[0]          = (float)d[c][q][0]; o[8]              = (float)d[c][q][2];
            o[kMmaBlockN] = (float)d[c][q][1]; o[kMmaBlockN + 8] = (float)d[c][q][3];
        }
        __syncthreads();
        const int m = q * 8 + warp;
        if (m < M_ROWS) {
            const float unit = Q8 ? xs[m] * ember::exl3::kCb8Scale : 1.0f;
            #pragma unroll
            for (int h = 0; h < kMmaBlockN / 128; ++h) {
                const int col = blockIdx.x * kMmaBlockN + h * 128 + lane * 4;
                if (col >= N_dim) break;
                const float4 sc = gl_load_h4(svh + col);
                const float* so = s_out + warp * kMmaBlockN + h * 128 + lane * 4;
                float v[4] = {so[0], so[1], so[2], so[3]};
                ember::exl3::warp_hadamard_128(v);
                float4 y = Q8 ? make_float4(v[0] * sc.x * unit, v[1] * sc.y * unit, v[2] * sc.z * unit, v[3] * sc.w * unit)
                              : make_float4(v[0] * sc.x, v[1] * sc.y, v[2] * sc.z, v[3] * sc.w);
                if constexpr (CAP) y = make_float4(gl_softcap(y.x), gl_softcap(y.y), gl_softcap(y.z), gl_softcap(y.w));
                *reinterpret_cast<float4*>(y_out + (size_t)m * N_dim + col) = y;
            }
        }
        if constexpr (PASSES > 1) __syncthreads();
    }
}

// Up to NJ matrices of any shape / bit-width in ONE launch (N: multiples of kMmaBlockN). Each block computes kMmaBlockN columns
// over 1/split of K and stores raw partials part[split, M, N]: no memset, no atomics, bit-reproducible. The consumer reduces them.
struct GlExl3Job {
    const uint32_t* trellis;
    const void*     x_rot;
    float*          part;
    int             K, N, w16, split;
    const float*    xs; // Q8: [split, M_ROWS] scales
};
template <int NJ = 4>
struct GlExl3Batch {
    GlExl3Job job[NJ] = {};
    int       n      = 0;
    void add(const Exl3Linear& W, const void* x_rot, float* part, int K, int N, int split, const float* xs = nullptr) {
        job[n++] = {W.trellis, x_rot, part, K, N, W.w16, split, xs};
    }
    int blocks() const {
        int b = 0;
        for (int i = 0; i < n; ++i) b += job[i].N / kMmaBlockN * job[i].split;
        return b;
    }
};

// Q8 splits K at multiples of 128, so that the kernels that quantize a row know which chunks share a scale.
__host__ __device__ __forceinline__ int gl_q8_chunks_per_split(int chunks, int split) { return (chunks + split - 1) / split; }

template <int M_ROWS, int NJ, bool Q8>
__global__ __launch_bounds__(256, (M_ROWS > 16 ? 2 : kMmaOcc))
void gl_exl3_batch_kernel(GlExl3Batch<NJ> b) {
    constexpr int PASSES = (M_ROWS + 7) / 8, C = kMmaCols;
    __shared__ __align__(8) uint32_t smem[kMmaSmemWords];
    // {job, split, first column tile} of this warp. The volatile read of ctaid keeps the compiler from carrying the
    // output pointers through the tile loop: they are looked up again afterwards.
    auto locate = [&](int& split, int& tn) {
        int i = 0, blk;
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(blk));
        for (int n; i < b.n - 1 && blk >= (n = b.job[i].N / kMmaBlockN * b.job[i].split); ++i) blk -= n;
        const int nblk = b.job[i].N / kMmaBlockN;
        split = blk / nblk;
        tn    = ((blk - split * nblk) * 8 + (threadIdx.x >> 5)) * C;
        return i;
    };

    typename GlMmaIo<Q8>::D d[C][PASSES][4] = {};
    {
        int split, tn;
        const GlExl3Job j = b.job[locate(split, tn)];
        const int per = Q8 ? gl_q8_chunks_per_split(j.K >> 7, j.split) * 8 : (((j.K >> 5) + j.split - 1) / j.split) * 2; // tile pairs stay together
        const int end = j.K >> 4, tk0 = min(split * per, end), tk1 = min(tk0 + per, end);
        #define GL_EXL3_CASE(W16, KB, HLF) \
            case W16: gl_exl3_tiles<KB, HLF, M_ROWS, PASSES, Q8>(j.x_rot, j.trellis, smem, j.K, j.N, tn, tk0, tk1, d); break;
        switch (j.w16) {
            GL_EXL3_CASE(32,  2, false)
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

    int split, tn;
    const GlExl3Job j = b.job[locate(split, tn)];
    const int lane = threadIdx.x & 31, m0 = (lane & 3) * 2;
    float* out = j.part + (size_t)split * M_ROWS * j.N + tn * 16 + (lane >> 2);
    #pragma unroll
    for (int q = 0; q < PASSES; ++q) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = q * 8 + m0 + r;
            if (m >= M_ROWS) continue;
            const float u = Q8 ? j.xs[split * M_ROWS + m] * ember::exl3::kCb8Scale : 1.0f;
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                float* o = out + (size_t)m * j.N + c * 16;
                if constexpr (Q8) { o[0] = (float)d[c][q][r] * u; o[8] = (float)d[c][q][r + 2] * u; }
                else              { o[0] = d[c][q][r];            o[8] = d[c][q][r + 2]; }
            }
        }
    }
}

// Split-K count: at most `occ` units of 128 columns per SM for one launch, i.e. never more than one resident wave. The split sets the float summation order, so for the target
// model it must not depend on M: with one split for all widths, a row's logits are bit-identical between M = 1 decode
// and M = 2..16 verification. kSplitOcc = 6 keeps the M = 1 results of v2.2 Pass 1 (KL references stay valid).
constexpr int kSplitOcc = 6;
static_assert(kSplitOcc * 128 == kMmaOcc * kMmaBlockN);
inline int gl_pick_split(int n_cols, int sm_count, int max_split = kMaxSplit) {
    return std::min(max_split, std::max(1, sm_count * kSplitOcc / (n_cols / 128)));
}

template <int M_ROWS, bool Q8 = false, int NJ>
inline void launch_gl_exl3_batch(cudaStream_t st, const GlExl3Batch<NJ>& b) {
    gl_exl3_batch_kernel<M_ROWS, NJ, Q8><<<b.blocks(), 256, 0, st>>>(b);
}

// y_out[M, N] = W @ x, output rotation fused. Q8: x_rot is INT8 with row scales xs[M_ROWS].
template <int M_ROWS, bool Q8, bool CAP>
inline void launch_gl_exl3_mma(
    cudaStream_t st, const Exl3Linear& W, const void* x_rot, float* y_out, int K_dim, int N_dim, const float* xs = nullptr) {
    #define GL_EXL3_CASE(W16, KB, HLF) \
        case W16: gl_exl3_mma_kernel<KB, HLF, M_ROWS, Q8, CAP><<<(N_dim + kMmaBlockN - 1) / kMmaBlockN, 256, 0, st>>>(x_rot, xs, W.trellis, W.svh, y_out, K_dim, N_dim); break;
    switch (W.w16) {
        GL_EXL3_CASE(32,  2, false)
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

// INT8 activations for the wide prefill GEMM: one scale per 512 values (kQSeg) of a rotated row. A chunk of 32 bytes is
// permuted so that one lane reads its m16n8k32 B operands with a single 8-byte load:
//   lane (mod 4) = t, tile = 0/1  ->  word t * 2 + tile = {k = 2t, 2t+1, 2t+8, 2t+9} of that 16-wide tile.
__device__ __forceinline__ void gl_put_q8(int8_t* row, int k, const float (&v)[4], float inv) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int in = (k & 15) + 2 * i, tile = (k >> 4) & 1;
        const int at = (k & ~31) + ((((in & 7) >> 1) * 2 + tile) << 2) + ((in >> 3) << 1);
        const int lo = __float2int_rn(v[2 * i] * inv), hi = __float2int_rn(v[2 * i + 1] * inv);
        *reinterpret_cast<uint16_t*>(row + at) = (uint16_t)((lo & 255) | ((hi & 255) << 8));
    }
}

// Scale table of one rotated input, [2 * segs + 1][kWideM]: scale[seg], ratio[seg] = scale[seg - 1] / scale[seg], row scale.
// The GEMM keeps ONE int32 accumulator and re-expresses it in the next segment's unit with `ratio`. Scales are floored at
// 1/16 of the row maximum, which bounds that growth and costs nothing next to the row's largest rounding error.
constexpr float kQ8Floor = 1.0f / 16.0f;
__device__ __forceinline__ float gl_q8_scale(float seg_max, float row_max) {
    return row_max > 1e-20f ? fmaxf(seg_max, row_max * kQ8Floor) * (1.0f / 127.0f) : 1.0f;
}
__device__ __forceinline__ void gl_put_q8_scales(float* xs, int segs, int m, int seg, const float* seg_max, float row_max) {
    const float s = gl_q8_scale(seg_max[seg], row_max);
    xs[(size_t)seg * kWideM + m] = s;
    xs[(size_t)(segs + seg) * kWideM + m] = seg > 0 ? gl_q8_scale(seg_max[seg - 1], row_max) / s : 1.0f;
    if (seg == 0) xs[(size_t)2 * segs * kWideM + m] = row_max > 1e-20f ? row_max * (1.0f / 127.0f) : 1.0f;
}
__device__ __forceinline__ float gl_wmax(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float gl_amax4(const float (&v)[4]) {
    return fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
}

// One rotated row (CHUNKS x 128 values, spread over a whole block: this warp owns chunks c0 .. c0 + G - 1) -> INT8 with one
// scale: xs[m]. `cm` is SMEM of CHUNKS floats. Syncs the block.
template <int CHUNKS, int G>
__device__ __forceinline__ void gl_put_row_q8(const float (&v)[G][4], int c0, float* cm, int8_t* xq, float* xs, int m) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const float mx = gl_wmax(gl_amax4(v[g]));
        if (lane == 0) cm[c0 + g] = mx;
    }
    __syncthreads();
    float mx = 0.0f;
    for (int c = 0; c < CHUNKS; ++c) mx = fmaxf(mx, cm[c]);
    const float s = mx > 1e-20f ? mx * (1.0f / 127.0f) : 1.0f;
    if (threadIdx.x == 0) xs[m] = s;
    #pragma unroll
    for (int g = 0; g < G; ++g) gl_put_q8(xq + (size_t)m * CHUNKS * 128, (c0 + g) * 128 + lane * 4, v[g], 1.0f / s);
}

// The same for a row with one scale per K-split of the GEMM that reads it, xs[split, rows]: one block of 256 threads handles
// one split. rotate(chunk, v) computes this lane's 4 values of a 128-wide chunk; they are parked in `buf`
// [chunks per split][128] until the maximum of the split is known.
template <typename Rotate>
__device__ __forceinline__ void gl_put_split_q8(
    Rotate&& rotate, int chunks, int split, int n_splits, float* buf, int8_t* xq, float* xs, int rows, int m) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, per = gl_q8_chunks_per_split(chunks, n_splits);
    const int c0 = split * per, n = min(per, chunks - c0);
    __shared__ float wm[8];
    float mx = 0.0f;
    for (int c = warp; c < n; c += 8) {
        float v[4];
        rotate(c0 + c, v);
        mx = fmaxf(mx, gl_amax4(v));
        reinterpret_cast<float4*>(buf + c * 128)[lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    mx = gl_wmax(mx);
    if (lane == 0) wm[warp] = mx;
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, wm[w]);
    const float s = mx > 1e-20f ? mx * (1.0f / 127.0f) : 1.0f;
    if (threadIdx.x == 0) xs[split * rows + m] = s;
    for (int c = warp; c < n; c += 8) {
        const float4 b = reinterpret_cast<const float4*>(buf + c * 128)[lane];
        const float v[4] = {b.x, b.y, b.z, b.w};
        gl_put_q8(xq + (size_t)m * chunks * 128, (c0 + c) * 128 + lane * 4, v, 1.0f / s);
    }
    __syncthreads(); // buf and wm may be reused
}

// -----------------------------------------------------------------------------
// 4b. Fused epilogues: consume raw split-K partials and emit the next projection's rotated input directly
// -----------------------------------------------------------------------------

// Everything between two projections that touches the residual, for one row per block:
//   h += CenteredRMSNorm(H_128(sum(part)) * svh, post_w, 1e-8)        (skipped when !HAS_SUB, i.e. right after embed)
//   taps[m, tap_slot] = h                                             (optional)
//   rot[i] = H_128(RMSNorm(h, pre_w, 1e-5) * suh[i]), i < N_ROT
// Grid: M, 416 threads (13 warps x 4 Hadamard groups = 52 * 128 = 6656 exact).
// Optional runtime directional ablation slot (105 slots: 2*l post-prev-MLP, 2*l+1 post-attn, 104 post-final-MLP).
// Active only when EMBER_ABL is set; abl_dir == nullptr keeps zero overhead on the default path.
static constexpr int kAblSlots   = 2 * kLayers + 1; // 105
static constexpr int kAblMaxRank = 4;

struct alignas(16) GlAblSlot {
    int32_t dir_off;             // starting direction index into abl_dir [num_dirs, kH]
    int32_t rank;                // 0..kAblMaxRank (0 = disabled at this slot)
    int32_t mode;                // 0=two-sided (al*dot), 1=ReLU clamp (dot>th ? al*(dot-th) : 0),
                                 // 2=gated full (dot>th ? al*dot : 0), 3=softplus (al*softplus(dot-th)),
                                 // 4=gated shift (dot>th ? al : 0)
    int32_t norm_preserve;       // 0=plain, 1=preserve ||h|| after projection
    float   alpha[kAblMaxRank];
    float   thresh[kAblMaxRank];
};
static_assert(sizeof(GlAblSlot) == 48, "GlAblSlot must be 48 bytes");

struct GlResidualStep {
    const float*     part       = nullptr; // [split, rows, kH]
    const half*      svh        = nullptr;
    const uint16_t*  post_w     = nullptr;
    int              split      = 1;
    int              rows       = 1;
    float*           h          = nullptr; // [rows, kH]
    float*           taps       = nullptr; // [rows, 5, kH]
    int              tap_slot   = 0;
    const uint16_t*  pre_w      = nullptr;
    float            pre_bias   = 1.0f;    // 1 = centered (1 + w), 0 = standard (w)
    const half*      suh[4]     = {};
    half*            rot[4]     = {};
    int8_t*          xq[4]      = {};      // Q8: [kWideM, kH] and its scale table, instead of rot
    float*           xs[4]      = {};
    const int*       valid_rows = nullptr;
    const float*     abl_dir    = nullptr; // [num_dirs, kH] unit refusal directions (nullptr = off)
    const GlAblSlot* abl_cfg    = nullptr; // [kAblSlots]
    int*             abl_votes  = nullptr; // [1 + kWideM]: [0]=turn latched flag, [1+m]=per-token simultaneous vote count
    int              abl_slot   = 0;
    const float*     tl_o_B     = nullptr; // [kH] rank-1 LoRA B for o_proj (nullptr = off)
    const float*     tl_z       = nullptr; // [rows] scalar z = scale * (A . x)
    float*           tl_save_in = nullptr; // [rows, kH] save post-in_norm unrotated input (nullptr = off)
};

constexpr int kResThreads = 416;

template <int N_ROT, bool HAS_SUB, bool Q8 = false>
__global__ __launch_bounds__(kResThreads)
void gl_residual_step_kernel(GlResidualStep a) {
    const int m = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (a.valid_rows && m >= *a.valid_rows) return;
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

    if constexpr (!HAS_SUB) {
        // Start of layer 0: reset per-token simultaneous vote counter for row m (long-context safe!).
        if (a.abl_votes && warp == 0 && lane == 0) a.abl_votes[1 + m] = 0;
    }
    if constexpr (HAS_SUB) {
        float v[4][4], s = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            gl_reduce_rot_out(a.part, a.svh, a.split, a.rows, kH, m, col(g), v[g]);
            if (a.tl_o_B) {
                const float z = a.tl_z[m];
                const float4 b = *reinterpret_cast<const float4*>(a.tl_o_B + col(g));
                v[g][0] += z * b.x; v[g][1] += z * b.y; v[g][2] += z * b.z; v[g][3] += z * b.w;
            }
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
        }
        if (a.abl_dir) {
            const GlAblSlot cfg = a.abl_cfg[a.abl_slot];
            if (cfg.rank > 0) {
                float s0 = 0.0f;
                if (cfg.norm_preserve) {
                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                        s0 += h[g].x * h[g].x + h[g].y * h[g].y + h[g].z * h[g].z + h[g].w * h[g].w;
                    s0 = gl_wsum(s0);
                    if (lane == 0) sq[0][warp] = s0;
                    __syncthreads();
                    s0 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 13; ++w) s0 += sq[0][w];
                    __syncthreads();
                }
                bool changed = false;
                for (int k = 0; k < cfg.rank; ++k) {
                    const float al = cfg.alpha[k];
                    if (al == 0.0f) continue;
                    const float* rd = a.abl_dir + (size_t)(cfg.dir_off + k) * kH;
                    float4 r[4];
                    float dot = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        r[g] = *reinterpret_cast<const float4*>(rd + col(g));
                        dot += h[g].x * r[g].x + h[g].y * r[g].y + h[g].z * r[g].z + h[g].w * r[g].w;
                    }
                    dot = gl_wsum(dot);
                    if (lane == 0) sq[1][warp] = dot;
                    __syncthreads();
                    float tot = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 13; ++w) tot += sq[1][w];
                    __syncthreads();
                    const float th = cfg.thresh[k];
                    float coeff = 0.0f;
                    if (cfg.mode == 0) {
                        coeff = al * tot;
                    } else if (cfg.mode == 1) {
                        if (tot > th) coeff = al * (tot - th);
                    } else if (cfg.mode == 2) {
                        if (tot > th) coeff = al * tot;
                    } else if (cfg.mode == 3) {
                        const float d = tot - th;
                        const float sp = (d > 12.0f) ? d : ((d < -12.0f) ? 0.0f : log1pf(expf(d)));
                        coeff = al * sp;
                    } else if (cfg.mode == 4) {
                        if (tot > th) coeff = al;
                    } else if (cfg.mode == 5) {
                        // Continuous ramp from 0 at th_lo=thresh[k] to full al*tot at th_hi=thresh[k+2] (for rank<=2)
                        const float th_hi = (k < 2 && cfg.thresh[k + 2] > th) ? cfg.thresh[k + 2] : (th * 1.6f);
                        if (tot > th) {
                            const float t = fminf(1.0f, (tot - th) / fmaxf(th_hi - th, 1e-4f));
                            coeff = al * tot * t;
                        }
                    } else if (cfg.mode == 6 || cfg.mode == 7) {
                        // Per-token simultaneous consensus latch (immune to long-context drift up to 262K!):
                        //   - If cfg.rank == 2: k=0 is detector-only (e.g. Fisher-LDA SNR=12.06), k=1 is ablation dir (biproj).
                        //   - If cfg.rank == 1: k=0 is both detector and ablation dir.
                        //   - Reset abl_votes[1+m] at layer 0; if a single token hits tot > th across >= min_v layers,
                        //     latches abl_votes[0] = 1 for the turn!
                        const int min_v = (cfg.thresh[2] > 0.5f) ? (int)cfg.thresh[2] : 8;
                        const bool is_det = (k == 0);
                        const bool is_abl = (cfg.rank == 1) || (k == 1);
                        if (lane == 0 && warp == 0) {
                            int lat = a.abl_votes ? a.abl_votes[0] : 0;
                            if (is_det && tot > th && a.abl_votes) {
                                int v = a.abl_votes[1 + m] + 1;
                                a.abl_votes[1 + m] = v;
                                // Only increment once per distinct token; require >=2 tokens hitting consensus to latch.
                                if (v == min_v) {
                                    lat = atomicAdd(&a.abl_votes[0], 1) + 1;
                                }
                            }
                            sq[1][0] = (lat >= 2) ? 1.0f : 0.0f;
                        }
                        __syncthreads();
                        const bool latched = (sq[1][0] > 0.5f);
                        __syncthreads();
                        if (is_abl && latched) {
                            if (cfg.mode == 6) {
                                if (tot > 0.0f) coeff = al * tot;
                            } else {
                                coeff = al * tot;
                            }
                        }
                    }
                    if (coeff != 0.0f) {
                        changed = true;
                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            h[g].x -= coeff * r[g].x;
                            h[g].y -= coeff * r[g].y;
                            h[g].z -= coeff * r[g].z;
                            h[g].w -= coeff * r[g].w;
                        }
                    }
                }
                if (cfg.norm_preserve && changed) {
                    float s1 = 0.0f;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g)
                        s1 += h[g].x * h[g].x + h[g].y * h[g].y + h[g].z * h[g].z + h[g].w * h[g].w;
                    s1 = gl_wsum(s1);
                    if (lane == 0) sq[0][warp] = s1;
                    __syncthreads();
                    s1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 13; ++w) s1 += sq[0][w];
                    __syncthreads();
                    const float sc = sqrtf(s0 / (s1 + 1e-12f));
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        h[g].x *= sc; h[g].y *= sc; h[g].z *= sc; h[g].w *= sc;
                    }
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) *reinterpret_cast<float4*>(hr + col(g)) = h[g];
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
    if (a.tl_save_in) {
        float* sr = a.tl_save_in + (size_t)m * kH;
        #pragma unroll
        for (int g = 0; g < 4; ++g) *reinterpret_cast<float4*>(sr + col(g)) = h[g];
    }
    if constexpr (Q8) {
        __shared__ float sm[N_ROT][13];
        #pragma unroll
        for (int i = 0; i < N_ROT; ++i) {
            float v[4][4], mx = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float4 su = gl_load_h4(a.suh[i] + col(g));
                v[g][0] = h[g].x * su.x; v[g][1] = h[g].y * su.y; v[g][2] = h[g].z * su.z; v[g][3] = h[g].w * su.w;
                ember::exl3::warp_hadamard_128(v[g]);
                mx = fmaxf(mx, gl_amax4(v[g]));
            }
            mx = gl_wmax(mx);
            if (lane == 0) sm[i][warp] = mx;
            __syncthreads();
            float rm = 0.0f;
            #pragma unroll
            for (int w = 0; w < 13; ++w) rm = fmaxf(rm, sm[i][w]);
            const float iq = 1.0f / gl_q8_scale(mx, rm);
            if (lane == 0) gl_put_q8_scales(a.xs[i], 13, m, warp, sm[i], rm);
            #pragma unroll
            for (int g = 0; g < 4; ++g) gl_put_q8(a.xq[i] + (size_t)m * kH, col(g), v[g], iq);
        }
    } else {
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
    int          ring;
    GlFullKv     full;
    const GlTree *tree;              // decode / verify; nullptr: rows are consecutive tokens
    const int   *d_pos;
    const int   *valid_rows;         // wide prefill only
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
    if (a.valid_rows && m >= *a.valid_rows) return;
    const int slot = *a.d_pos + m, pos = a.tree ? *a.d_pos + a.tree->depth[m] : slot;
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
        const size_t at = (size_t)slot * kKvHeads + head;
        auto store = [&](const GlFullKv::Side& kv) {
            gl_warp_pack_q4(v, kv.kq + at * 16, kv.ks + at * 4);
            gl_warp_pack_q4(w, kv.vq + at * 16, kv.vs + at * 4);
        };
        store(a.full.at(slot));
        if (slot >= a.full.dev) store(a.full.host);
    } else {
        const size_t at = ((size_t)(slot % a.ring) * kKvHeads + head) * kHeadDim + lane * 4;
        const half2 k0 = __floats2half2_rn(v[0], v[1]), k1 = __floats2half2_rn(v[2], v[3]);
        const half2 v0 = __floats2half2_rn(w[0], w[1]), v1 = __floats2half2_rn(w[2], w[3]);
        *reinterpret_cast<uint2*>(a.swa_k + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&k0), *reinterpret_cast<const uint32_t*>(&k1));
        *reinterpret_cast<uint2*>(a.swa_v + at) = make_uint2(*reinterpret_cast<const uint32_t*>(&v0), *reinterpret_cast<const uint32_t*>(&v1));
    }
}

// Softmax-weighted merge of the split-K attention partials of one head: this lane's 4 of 128 dims. At most 32 splits.
__device__ __forceinline__ float4 gl_merge_attn(const float* part_o, const float* part_ml, size_t base, int splits) {
    const int lane = threadIdx.x & 31;
    const float2 ml = lane < splits ? *reinterpret_cast<const float2*>(part_ml + (base + lane) * 2) : make_float2(-1e30f, 0.0f);
    float mx = ml.y > 0.0f ? ml.x : -1e30f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float w = ml.y > 0.0f ? expf(ml.x - mx) : 0.0f;
    float l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    constexpr int kAt = 8; // loads in flight
    for (int s0 = 0; s0 < splits; s0 += kAt) {
        float  f[kAt];
        float4 p[kAt];
        #pragma unroll
        for (int i = 0; i < kAt; ++i) {
            f[i] = __shfl_sync(0xffffffffu, w, s0 + i);
            l   += f[i] * __shfl_sync(0xffffffffu, ml.y, s0 + i);
            if (f[i] > 0.0f) p[i] = reinterpret_cast<const float4*>(part_o + (base + s0 + i) * kHeadDim)[lane];
        }
        #pragma unroll
        for (int i = 0; i < kAt; ++i)
            if (f[i] > 0.0f) { o.x += f[i] * p[i].x; o.y += f[i] * p[i].y; o.z += f[i] * p[i].z; o.w += f[i] * p[i].w; }
    }
    const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
    return make_float4(o.x * il, o.y * il, o.z * il, o.w * il);
}

// Merge attention splits, reduce the gate partials, and rotate for o_proj:
//   x_rot[m] = H_128(softmax_merge(part_o) * sigmoid(gate) * o_suh). Grid: dim3(kHeads, M), 32 threads.
//   `used_splits` of the `attn_splits` slots per head hold something.
__global__ __launch_bounds__(32)
void gl_attn_merge_gate_rot_kernel(
    const float* __restrict__ part_o,     // [M, kHeads, attn_splits, 128]
    const float* __restrict__ part_ml,    // [M, kHeads, attn_splits, 2] = {max, sum}
    const float* __restrict__ gate_part,  // [split, rows, 4096]
    const half* __restrict__  gate_svh,
    const half* __restrict__  o_suh,
    half* __restrict__        x_rot,
    int attn_splits, int used_splits, int split, int rows,
    float* __restrict__       tl_x = nullptr,
    const float* __restrict__ tl_gate_B = nullptr,
    const float* __restrict__ tl_z = nullptr) {
    const int m = blockIdx.y, lane = threadIdx.x & 31;
    const int col = blockIdx.x * kHeadDim + lane * 4;
    const float4 o = gl_merge_attn(part_o, part_ml, ((size_t)m * kHeads + blockIdx.x) * attn_splits, used_splits);
    float g[4];
    gl_reduce_rot_out(gate_part, gate_svh, split, rows, kQDim, m, col, g);
    if (tl_gate_B) {
        const float z = tl_z[m];
        const float4 gb = *reinterpret_cast<const float4*>(tl_gate_B + col);
        g[0] += z * gb.x; g[1] += z * gb.y; g[2] += z * gb.z; g[3] += z * gb.w;
    }
    const float4 su = gl_load_h4(o_suh + col);
    const float x0 = o.x / (1.0f + expf(-g[0]));
    const float x1 = o.y / (1.0f + expf(-g[1]));
    const float x2 = o.z / (1.0f + expf(-g[2]));
    const float x3 = o.w / (1.0f + expf(-g[3]));
    if (tl_x) *reinterpret_cast<float4*>(tl_x + (size_t)m * kQDim + col) = make_float4(x0, x1, x2, x3);
    float v[4] = { x0 * su.x, x1 * su.y, x2 * su.z, x3 * su.w };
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
// 5. Wide Batched INT8 Tensor-Core EXL3 Prefill (m16n8k32, kWideM = 256 rows per graph)
//    Same shape as the decode path: every GEMM writes raw partials, the consumer reduces, rotates and quantizes them.
//    Note: K=6656 (13*512), K=19968 (39*512), K=4096 (8*512) are ALL exact multiples of 512!
// =============================================================================

// Attention partials * sigmoid(gate) -> o_proj input. One row per block, one 512-wide segment per warp. Grid: kWideM, 256 threads.
__global__ __launch_bounds__(256)
void gl_attn_merge_gate_rot_q8_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const float* __restrict__ gate_part,
    const half* __restrict__ gate_svh, const half* __restrict__ o_suh,
    int8_t* __restrict__ xq, float* __restrict__ xs, int attn_splits, int split, const int* __restrict__ valid_rows,
    float* __restrict__ tl_x = nullptr) {
    const int m = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    __shared__ float sm[8];
    float v[4][4], mx = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int h = warp * 4 + g, col = h * kHeadDim + lane * 4;
        const size_t base = ((size_t)m * kHeads + h) * attn_splits;
        float top = -1e30f, l = 0.0f;
        for (int s = 0; s < attn_splits; ++s) {
            const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
            if (ml.y > 0.0f) top = fmaxf(top, ml.x);
        }
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < attn_splits; ++s) {
            const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
            if (ml.y > 0.0f) {
                const float4 p = reinterpret_cast<const float4*>(part_o + (base + s) * kHeadDim)[lane];
                const float f = expf(ml.x - top);
                l += f * ml.y;
                o.x += f * p.x; o.y += f * p.y; o.z += f * p.z; o.w += f * p.w;
            }
        }
        const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float gt[4];
        gl_reduce_rot_out(gate_part, gate_svh, split, kWideM, kQDim, m, col, gt);
        const float4 su = gl_load_h4(o_suh + col);
        const float x0 = o.x * il / (1.0f + expf(-gt[0]));
        const float x1 = o.y * il / (1.0f + expf(-gt[1]));
        const float x2 = o.z * il / (1.0f + expf(-gt[2]));
        const float x3 = o.w * il / (1.0f + expf(-gt[3]));
        if (tl_x) *reinterpret_cast<float4*>(tl_x + (size_t)m * kQDim + col) = make_float4(x0, x1, x2, x3);
        v[g][0] = x0 * su.x;
        v[g][1] = x1 * su.y;
        v[g][2] = x2 * su.z;
        v[g][3] = x3 * su.w;
        ember::exl3::warp_hadamard_128(v[g]);
        mx = fmaxf(mx, gl_amax4(v[g]));
    }
    mx = gl_wmax(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    float rm = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) rm = fmaxf(rm, sm[w]);
    const float iq = 1.0f / gl_q8_scale(mx, rm);
    if (lane == 0) gl_put_q8_scales(xs, 8, m, warp, sm, rm);
    #pragma unroll
    for (int g = 0; g < 4; ++g) gl_put_q8(xq + (size_t)m * kQDim, (warp * 4 + g) * 128 + lane * 4, v[g], iq);
}

// H_128(row of half partials) * svh * row scale (gate / up partials are stored in units of their input's row scale)
__device__ __forceinline__ void gl_rot_out_h(const half* part, const half* svh, float unit, int col, float (&v)[4]) {
    const float4 a = gl_load_h4(part + col);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    ember::exl3::warp_hadamard_128(v);
    const float4 sc = gl_load_h4(svh + col);
    v[0] *= sc.x * unit; v[1] *= sc.y * unit; v[2] *= sc.z * unit; v[3] *= sc.w * unit;
}

// silu(gate) * up -> down_proj input. One row per block, three segments per warp. Grid: kWideM, 416 threads.
__global__ __launch_bounds__(kResThreads)
void gl_swiglu_rot_q8_kernel(
    const half* __restrict__ gate_part, const half* __restrict__ up_part,
    const float* __restrict__ gate_unit, const float* __restrict__ up_unit, // [kWideM] row scales
    const half* __restrict__ gate_svh, const half* __restrict__ up_svh, const half* __restrict__ down_suh,
    int8_t* __restrict__ xq, float* __restrict__ xs, const int* __restrict__ valid_rows) {
    const int m = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    __shared__ float sm[39];
    const float gu = gate_unit[m], uu = up_unit[m];
    const size_t row = (size_t)m * kI;
    float v[3][4][4], mx[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        mx[i] = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int col = ((warp * 3 + i) * 4 + g) * 128 + lane * 4;
            float gt[4], (&u)[4] = v[i][g];
            gl_rot_out_h(gate_part + row, gate_svh, gu, col, gt);
            gl_rot_out_h(up_part + row,   up_svh,   uu, col, u);
            const float4 su = gl_load_h4(down_suh + col);
            u[0] *= gt[0] / (1.0f + expf(-gt[0])) * su.x;
            u[1] *= gt[1] / (1.0f + expf(-gt[1])) * su.y;
            u[2] *= gt[2] / (1.0f + expf(-gt[2])) * su.z;
            u[3] *= gt[3] / (1.0f + expf(-gt[3])) * su.w;
            ember::exl3::warp_hadamard_128(u);
            mx[i] = fmaxf(mx[i], gl_amax4(u));
        }
        mx[i] = gl_wmax(mx[i]);
        if (lane == 0) sm[warp * 3 + i] = mx[i];
    }
    __syncthreads();
    float rm = 0.0f;
    #pragma unroll
    for (int w = 0; w < 39; ++w) rm = fmaxf(rm, sm[w]);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int seg = warp * 3 + i;
        const float iq = 1.0f / gl_q8_scale(mx[i], rm);
        if (lane == 0) gl_put_q8_scales(xs, 39, m, seg, sm, rm);
        #pragma unroll
        for (int g = 0; g < 4; ++g) gl_put_q8(xq + row, (seg * 4 + g) * 128 + lane * 4, v[i][g], iq);
    }
}

// Residual stream -> rotated INT8 input without a norm (DFlash-2 fc reads the raw taps). Grid: kWideM, 416 threads.
__global__ __launch_bounds__(kResThreads)
void gl_tap_rot_q8_kernel(
    const float* __restrict__ h, const half* __restrict__ suh, int8_t* __restrict__ xq, float* __restrict__ xs,
    const int* __restrict__ valid_rows) {
    const int m = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    __shared__ float sm[13];
    float v[4][4], mx = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int col = (warp * 4 + g) * 128 + lane * 4;
        const float4 x = *reinterpret_cast<const float4*>(h + (size_t)m * kH + col), su = gl_load_h4(suh + col);
        v[g][0] = x.x * su.x; v[g][1] = x.y * su.y; v[g][2] = x.z * su.z; v[g][3] = x.w * su.w;
        ember::exl3::warp_hadamard_128(v[g]);
        mx = fmaxf(mx, gl_amax4(v[g]));
    }
    mx = gl_wmax(mx);
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    float rm = 0.0f;
    #pragma unroll
    for (int w = 0; w < 13; ++w) rm = fmaxf(rm, sm[w]);
    const float iq = 1.0f / gl_q8_scale(mx, rm);
    if (lane == 0) gl_put_q8_scales(xs, 13, m, warp, sm, rm);
    #pragma unroll
    for (int g = 0; g < 4; ++g) gl_put_q8(xq + (size_t)m * kH, (warp * 4 + g) * 128 + lane * 4, v[g], iq);
}

// Up to NJ INT8 GEMMs in one launch. One CTA: 128 columns x kWideTok rows over 1 / split of K; one warp owns 16 columns.
// Raw partials part[split, kWideM, N]. The kWideM / kWideTok row tiles of one weight block are neighbours in the grid, so
// they run side by side and the second weight read hits L2. A row's result does not depend on its position in the chunk.
struct GlWideJob {
    const uint32_t* trellis;
    const int8_t*   xq;      // [kWideM, K]
    const float*    xs;      // scale table, see gl_put_q8_scales
    void*           part;
    int             K, N, w16, split;
    bool            half_out; // half partials in units of the row scale
    bool            add;      // part += (split must be 1)
};
template <int NJ = 4>
struct GlWideBatch {
    GlWideJob  job[NJ] = {};
    int        n = 0;
    const int* valid_rows = nullptr;
    void add(const Exl3Linear& W, const int8_t* xq, const float* xs, void* part, int K, int N, int split, bool half_out = false) {
        job[n++] = {W.trellis, xq, xs, part, K, N, W.w16, split, half_out, false};
    }
    int blocks() const {
        int b = 0;
        for (int i = 0; i < n; ++i) b += job[i].N / 128 * job[i].split;
        return b * (kWideM / kWideTok);
    }
};

// Two CTAs of 128 registers per SM, 128 rows each: one block of 256 rows leaves the Tensor Cores idle at every sync.
constexpr int kWideOcc = 2;
constexpr int kWideNT  = kWideTok / 8;
constexpr int kWidePP  = 2; // tile pairs (32 inputs each) per block sync

__device__ __forceinline__ void gl_cpa16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t s = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    int src = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem_ptr), "r"(src));
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}
__device__ __forceinline__ void gl_cpa_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N> __device__ __forceinline__ void gl_cpa_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

template <int K_BITS, bool HALF>
__device__ __forceinline__ void gl_wide_tiles(
    const GlWideJob& j, int tok0, int tn, int s0, int s1, // K segments [s0, s1)
    uint4* sx,       // [3][kWidePP][kWideTok * 2] (24 KB)
    uint32_t* ws,    // [3][8 warps][kWidePP * 2 tiles][64] (24 KB)
    int (&c)[kWideNT][4]) {
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    constexpr int T = Win::tile_u32, NW = Win::NW, NTile = 2 * kWidePP, kStages = 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2, tid4 = lane & 3;
    const Win win(lane);
    const int tiles_n = j.N >> 4, steps = (s1 - s0) * (kQSeg / 32 / kWidePP);
    const uint32_t stride = (uint32_t)tiles_n * T;
    const uint32_t* g = j.trellis + ((size_t)s0 * (kQSeg / 16) * tiles_n + tn) * T;
    const uint4* x = reinterpret_cast<const uint4*>(j.xq + (size_t)(tok0 + (tid >> 1)) * j.K + s0 * kQSeg) + (tid & 1);
    const float2* ratio_base = reinterpret_cast<const float2*>(j.xs + (size_t)(j.K / kQSeg + s0) * kWideM + tok0) + tid4;
    ws += warp * NTile * 64;

    auto issue = [&](int buf, int st) {
        const bool ok = st < steps;
        uint32_t* wp = ws + buf * (8 * NTile * 64);
        #pragma unroll
        for (int t = 0; t < NTile; ++t) {
            if (lane < T / 4) gl_cpa16(wp + t * 64 + lane * 4, g + lane * 4, ok);
            g += stride;
        }
        #pragma unroll
        for (int i = 0; i < kWidePP; ++i)
            gl_cpa16(&sx[(buf * kWidePP + i) * (kWideTok * 2) + tid], x + i * 2, ok);
        x += 2 * kWidePP;
        gl_cpa_commit();
    };
    issue(0, 0);
    issue(1, 1);
    #pragma unroll 1
    for (int k = 0; k < steps; ++k) {
        gl_cpa_wait<1>();
        __syncthreads();
        issue((k + 2) % kStages, k + 2);
        if (k > 0 && (k & (kQSeg / 32 / kWidePP - 1)) == 0) {
            const float2* ratio = ratio_base + (size_t)(k / (kQSeg / 32 / kWidePP)) * (kWideM / 2);
            #pragma unroll
            for (int t = 0; t < kWideNT; ++t) {
                const float2 r = __ldg(ratio + t * 4);
                c[t][0] = __float2int_rn((float)c[t][0] * r.x); c[t][1] = __float2int_rn((float)c[t][1] * r.y);
                c[t][2] = __float2int_rn((float)c[t][2] * r.x); c[t][3] = __float2int_rn((float)c[t][3] * r.y);
            }
        }
        const int buf = k % kStages;
        const uint2* sb = reinterpret_cast<const uint2*>(sx + buf * kWidePP * (kWideTok * 2)) + group * 4 + tid4;
        const uint32_t* wb = ws + buf * (8 * NTile * 64);
        #pragma unroll
        for (int i = 0; i < kWidePP; ++i) {
            uint32_t a[4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t q[NW];
                #pragma unroll
                for (int n = 0; n < NW; ++n) q[n] = wb[(i * 2 + t) * 64 + win.at[n]];
                win.decode_s8(q, a[2 * t], a[2 * t + 1]);
            }
            #pragma unroll
            for (int t = 0; t < kWideNT; ++t) {
                const uint2 b = sb[i * (kWideTok * 4) + t * 32];
                gl_mma_m16n8k32_s8(c[t], a[0], a[1], a[2], a[3], b.x, b.y);
            }
        }
    }
    gl_cpa_wait<0>();
}

template <int NJ>
__global__ __launch_bounds__(256, kWideOcc)
void gl_exl3_wide_batch_kernel(GlWideBatch<NJ> b) {
    constexpr int TT = kWideM / kWideTok;
    const int tok0 = (blockIdx.x % TT) * kWideTok, rows = *b.valid_rows;
    if (tok0 >= rows) return;
    __shared__ __align__(16) uint4 sx[3 * kWidePP * kWideTok * 2];
    __shared__ __align__(16) uint32_t ws[3 * 8 * kWidePP * 2 * 64];
    auto locate = [&](int& split, int& tn) {
        int i = 0, blk;
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(blk)); // keep output pointers out of the tile loop's registers
        blk /= TT;
        for (int n; i < b.n - 1 && blk >= (n = (b.job[i].N >> 7) * b.job[i].split); ++i) blk -= n;
        const int nblk = b.job[i].N >> 7;
        split = blk / nblk;
        tn    = (blk - split * nblk) * 8 + (threadIdx.x >> 5);
        return i;
    };
    auto seg_range = [](const GlWideJob& j, int split, int& s0, int& s1) {
        const int segs = j.K / kQSeg, per = (segs + j.split - 1) / j.split;
        s0 = min(split * per, segs); s1 = min(s0 + per, segs);
    };
    int c[kWideNT][4] = {};
    {
        int split, tn, s0, s1;
        const GlWideJob j = b.job[locate(split, tn)];
        seg_range(j, split, s0, s1);
        #define GL_WIDE_CASE(W16, KB, HLF) case W16: gl_wide_tiles<KB, HLF>(j, tok0, tn, s0, s1, sx, ws, c); break;
        switch (j.w16) {
            GL_WIDE_CASE(32,  2, false)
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
    int split, tn, s0, s1;
    const GlWideJob j = b.job[locate(split, tn)];
    seg_range(j, split, s0, s1);
    const int lane = threadIdx.x & 31, col = tn * 16 + (lane >> 2), segs = j.K / kQSeg;
    #pragma unroll
    for (int t = 0; t < kWideNT; ++t) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = tok0 + t * 8 + (lane & 3) * 2 + r;
            if (m >= rows) continue;
            const float u = j.xs[(size_t)(s1 - 1) * kWideM + m] * ember::exl3::kCb8Scale;
            const float d0 = (float)c[t][r] * u, d1 = (float)c[t][r + 2] * u;
            if (j.half_out) {
                const float iu = 1.0f / j.xs[(size_t)2 * segs * kWideM + m];
                half* o = static_cast<half*>(j.part) + (size_t)m * j.N + col;
                o[0] = __float2half_rn(d0 * iu); o[8] = __float2half_rn(d1 * iu);
            } else {
                float* o = static_cast<float*>(j.part) + ((size_t)split * kWideM + m) * j.N + col;
                if (j.add) { o[0] += d0; o[8] += d1; }
                else       { o[0]  = d0; o[8]  = d1; }
            }
        }
    }
}

template <int NJ>
inline void launch_gl_wide_batch(cudaStream_t st, const GlWideBatch<NJ>& b) {
    gl_exl3_wide_batch_kernel<NJ><<<b.blocks(), 256, 0, st>>>(b);
}

// =============================================================================
// 6. Penalties, Argmax, Sampling Candidates, Draft Top-16
// =============================================================================
// Repetition + presence penalty over the generated history and the row's own path through the tree.
__global__ void gl_penalize_kernel(
    float* __restrict__ logits, const int* __restrict__ last_seen,
    const int32_t* __restrict__ toks, const GlTree* __restrict__ tree, float rep_pen, float pres_pen, int stride_n) {
    const int v = blockIdx.x * 256 + threadIdx.x;
    if (v >= kVocab) return;
    const int row = blockIdx.y;
    bool seen = (last_seen[v] >= 0);
    const int depth = tree->depth[row];
    for (int d = 0; d < depth; ++d) if (toks[tree->anc[row][d]] == v) seen = true;
    if (!seen) return;
    float x = logits[(size_t)row * stride_n + v];
    if (rep_pen != 1.0f) x = (x > 0.0f) ? (x / rep_pen) : (x * rep_pen);
    if (pres_pen != 0.0f) x -= pres_pen;
    logits[(size_t)row * stride_n + v] = x;
}

__global__ void gl_commit_history_kernel(int* __restrict__ last_seen, const int32_t* __restrict__ toks, int step0, GlPath path) {
    for (int i = 0; i < path.n; ++i) {
        const int t = toks[path.node[i]];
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

// Sampling distribution of a row, exact for every temperature / top_p / top_k: the first `n` tokens in descending logit order
// (unsorted here: the host sorts them) plus the probability mass of all others. A histogram of the logits finds the longest
// prefix that fits kCandMax. Weights are exp((logit - ref) / temp).
struct GlCand {
    int32_t n;
    float   ref;                  // upper edge of the best token's bin
    int32_t cut;                  // tokens in bins >= cut are not listed
    float   tail[kSampleTiles];   // their weights, summed per 1024 tokens
    int32_t id[kCandMax];
    float   v[kCandMax];
};
constexpr float kCandScale = kCandBins / (2.0f * kSoftcap); // softcapped logits lie in (-20, 20)
__device__ __forceinline__ int gl_cand_bin(float v) { return max(0, min(kCandBins - 1, (int)((kSoftcap - v) * kCandScale))); }

// Stage 1: histogram [M][kCandBins], zero on entry. Grid: dim3(kSampleTiles, M), 256 threads.
__global__ void gl_cand_hist_kernel(const float* __restrict__ logits, int stride_n, int* __restrict__ hist) {
    __shared__ int bins[kCandBins];
    const float* row = logits + (size_t)blockIdx.y * stride_n;
    for (int b = threadIdx.x; b < kCandBins; b += 256) bins[b] = 0;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = blockIdx.x * 1024 + j * 256 + threadIdx.x;
        if (c < kVocab) atomicAdd(&bins[gl_cand_bin(row[c])], 1);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < kCandBins; b += 256)
        if (bins[b]) atomicAdd(&hist[blockIdx.y * kCandBins + b], bins[b]);
}

// Stage 2: longest prefix of bins with at most kCandMax tokens; clears the histogram. Grid: M, 256 threads.
__global__ void gl_cand_cut_kernel(int* __restrict__ hist, GlCand* __restrict__ out) {
    constexpr int kPer = kCandBins / 256;
    __shared__ int bins[kCandBins], sum[256];
    int* h = hist + blockIdx.x * kCandBins + threadIdx.x * kPer;
    int s = 0;
    #pragma unroll
    for (int i = 0; i < kPer; ++i) { const int c = h[i]; h[i] = 0; bins[threadIdx.x * kPer + i] = c; s += c; }
    sum[threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.x) return;
    int g = 0, n = 0;
    while (g < 255 && sum[g] == 0) ++g;
    int first = g * kPer;
    while (first < kCandBins - 1 && bins[first] == 0) ++first;
    while (g < 256 && n + sum[g] <= kCandMax) n += sum[g++];
    int b = g * kPer;
    while (b < kCandBins && n + bins[b] <= kCandMax) n += bins[b++];
    GlCand& o = out[blockIdx.x];
    o.n = 0; o.cut = b; o.ref = kSoftcap - (float)first / kCandScale;
}

// Stage 3: list the prefix, sum up the rest. Grid: dim3(kSampleTiles, M), 256 threads.
__global__ void gl_cand_emit_kernel(const float* __restrict__ logits, int stride_n, float inv_temp, GlCand* __restrict__ out) {
    const float* row = logits + (size_t)blockIdx.y * stride_n;
    GlCand& o = out[blockIdx.y];
    const int cut = o.cut;
    const float ref = o.ref;
    float t = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = blockIdx.x * 1024 + j * 256 + threadIdx.x;
        if (c >= kVocab) continue;
        const float v = row[c];
        if (gl_cand_bin(v) < cut) {
            const int at = atomicAdd(&o.n, 1);
            o.id[at] = c; o.v[at] = v;
        } else {
            t += expf((v - ref) * inv_temp);
        }
    }
    __shared__ float sw[8];
    t = gl_wsum(t);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) t += sw[w];
        o.tail[blockIdx.x] = t;
    }
}

// Top-kDfTop of the drafted slots.
// Stage 1: per-tile sorted top-K (each tile covers 1024 vocab entries). Grid: dim3(kSampleTiles, M), 256 threads.
__global__ void gl_topk_tile_kernel(
    const float* __restrict__ logits, int stride_n,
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
    const int out_base = (m * kSampleTiles + tile) * kDfTop;
    for (int k = 0; k < kDfTop; ++k) {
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
    const float* __restrict__ tile_v, const int32_t* __restrict__ tile_i,
    float* __restrict__ out_v, int32_t* __restrict__ out_i) {
    const int m = blockIdx.x, t = threadIdx.x;
    const int base = (m * kSampleTiles + t) * kDfTop;
    int at = 0;
    __shared__ float wv[8]; __shared__ int wt[8];
    __shared__ int win;
    for (int k = 0; k < kDfTop; ++k) {
        float b = (t < kSampleTiles && at < kDfTop) ? tile_v[base + at] : -1e30f;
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
            out_v[m * kDfTop + k] = tile_v[base + at];
            out_i[m * kDfTop + k] = tile_i[base + at];
            ++at;
        }
        __syncthreads();
    }
}

} // namespace ember::glimmer
