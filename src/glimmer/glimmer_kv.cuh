#pragma once
// Ember Muse-Glimmer-1.5-30B Hybrid Pure-VRAM KV Cache & FlashDecoding Attention.
//
// Hybrid 3:1 layout (52 layers):
//   - 39 Sliding-Window layers (layer % 4 != 3):
//       * Lossless FP16 ring buffer of length 2048 -> [39, 2048, 2, 128] K + V = 78.0 MiB fixed VRAM!
//       * Half-split RoPE (theta = 500000.0) after weightless QK-norm (Q scaled by 3.87).
//   - 13 Global Full-Attention layers (layer % 4 == 3):
//       * Per-32-dim Q4_0 linear VRAM cache -> [13, max_seq, 2, 16] uint32 + [13, max_seq, 2, 4] half
//         = 3.60 MiB per 1K tokens (468 MiB at 128K, 936 MiB at 256K — 100% pure VRAM, zero PCIe!).
//       * NoPE (zero rotary embedding!) after weightless QK-norm (Q scaled by 3.87).
//
// Both verify/decode (M = 1..16) and wide prefill (up to kWideM = 512) run through Split-K FlashDecoding.

#include "glimmer_kernels.cuh"
#include <cstdio>

namespace ember::glimmer {

constexpr int kSwaRing      = 2048;
constexpr int kSwaRingMask  = kSwaRing - 1;
constexpr int kAttnSplits   = 8;     // 32 heads * 8 splits = 256 CTAs (saturates 70-128 SMs cleanly!)
constexpr int kPrefillRows  = 16;    // Attention query tile during wide prefill

// Maps layer index 0..51 -> sliding index 0..38 (or -1 if global) and global index 0..12 (or -1 if sliding)
inline constexpr bool is_full_layer(int l)  { return (l & 3) == 3; }
inline constexpr int  swa_layer_idx(int l)  { return is_full_layer(l) ? -1 : (l - (l >> 2)); }
inline constexpr int  full_layer_idx(int l) { return is_full_layer(l) ? (l >> 2) : -1; }

struct GlimmerHybridKv {
    int max_seq = 131072;

    // 39 Sliding-Window layers (FP16 ring, 2048 slots)
    half* d_swa_k = nullptr; // [39, 2048, 2, 128]
    half* d_swa_v = nullptr; // [39, 2048, 2, 128]

    // 13 Global NoPE layers (Q4_0 linear VRAM, max_seq slots)
    // Per head (128 dims): 4 groups of 32 dims -> 16 uint32 (8 nibbles/u32 = 128 nibbles = 64B) + 4 half scales (8B)
    uint32_t* d_full_kq = nullptr; // [13, max_seq, 2, 16]
    uint32_t* d_full_vq = nullptr; // [13, max_seq, 2, 16]
    half*     d_full_ks = nullptr; // [13, max_seq, 2, 4]
    half*     d_full_vs = nullptr; // [13, max_seq, 2, 4]

    // FlashDecoding partial reduction buffers: [kPrefillRows, kHeads, kAttnSplits, kHeadDim] & [..., 2]
    float* d_part_o  = nullptr;
    float* d_part_ml = nullptr;

    size_t vram_bytes = 0;

    bool init(int max_ctx) {
        max_seq = max_ctx;
        vram_bytes = 0;
        auto av = [&](auto** p, size_t n) -> bool {
            const size_t b = n * sizeof(**p);
            if (cudaMalloc(p, b) != cudaSuccess) return false;
            cudaMemset(*p, 0, b);
            vram_bytes += b;
            return true;
        };
        const size_t swa_elems  = (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim;
        const size_t full_q_el  = (size_t)kFullLayers * max_seq * kKvHeads * 16;
        const size_t full_s_el  = (size_t)kFullLayers * max_seq * kKvHeads * 4;
        const size_t part_slots = (size_t)kPrefillRows * kHeads * kAttnSplits;

        if (!av(&d_swa_k, swa_elems) || !av(&d_swa_v, swa_elems) ||
            !av(&d_full_kq, full_q_el) || !av(&d_full_vq, full_q_el) ||
            !av(&d_full_ks, full_s_el) || !av(&d_full_vs, full_s_el) ||
            !av(&d_part_o, part_slots * kHeadDim) || !av(&d_part_ml, part_slots * 2)) {
            free_all();
            return false;
        }
        std::fprintf(stderr,
                     "[GLIMMER-KV] Pure-VRAM hybrid KV ready: max_ctx=%d (39 SWA FP16=%.1f MiB + 13 Global Q4=%.1f MiB = %.1f MiB total)\n",
                     max_seq,
                     (2.0 * swa_elems * 2) / 1048576.0,
                     (2.0 * full_q_el * 4 + 2.0 * full_s_el * 2) / 1048576.0,
                     vram_bytes / 1048576.0);
        return true;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_swa_k); cf(d_swa_v);
        cf(d_full_kq); cf(d_full_vq); cf(d_full_ks); cf(d_full_vs);
        cf(d_part_o); cf(d_part_ml);
        vram_bytes = 0;
    }

    void clear(cudaStream_t st) {
        cudaMemsetAsync(d_swa_k, 0, (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim * sizeof(half), st);
        cudaMemsetAsync(d_swa_v, 0, (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim * sizeof(half), st);
    }
};

// =============================================================================
// 1. QK Weightless RMSNorm (eps=1e-5, Q *= 3.87) + Conditional RoPE + KV Store
//    Grid: dim3(kHeads + kKvHeads = 34, M), 64 threads (2 warps = 128 dims = 64 RoPE pairs!).
// =============================================================================
template <bool DO_ROPE>
__device__ __forceinline__ void gl_qk_norm_rope_pair(
    const float* __restrict__ src, int pos, int i, float scale_mul, float& a, float& b) {
    a = src[i];
    b = src[i + 64];
    float ss = a * a + b * b;
    __shared__ float part[2];
    ss = gl_wsum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((part[0] + part[1]) * (1.0f / 128.0f) + kRmsEps) * scale_mul;
    const float u = a * inv, v = b * inv;
    if constexpr (DO_ROPE) {
        float sn, cs;
        sincosf((float)pos * powf(kRopeTheta, -(float)i / 64.0f), &sn, &cs);
        a = u * cs - v * sn;
        b = v * cs + u * sn;
    } else {
        a = u;
        b = v;
    }
}

// Sliding layer (RoPE + FP16 ring store). Grid: dim3(34, M), 64 threads.
__global__ void gl_prep_qkv_swa_kernel(
    float* __restrict__          q_m,      // [M, 4096] in-place
    const float* __restrict__    k_m,      // [M, 256]
    const float* __restrict__    v_m,      // [M, 256]
    half* __restrict__           swa_k,    // [2048, 2, 128]
    half* __restrict__           swa_v,    // [2048, 2, 128]
    const int32_t* __restrict__  d_pos,
    const int* __restrict__      valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int blk = blockIdx.x;
    const int i   = threadIdx.x; // 0..63
    const int pos = (*d_pos) + m;

    if (blk < kHeads) {
        float* q = q_m + (size_t)m * kQDim + blk * kHeadDim;
        float a, b;
        gl_qk_norm_rope_pair<true>(q, pos, i, kQkScale, a, b);
        q[i] = a; q[i + 64] = b;
    } else {
        const int hkv = blk - kHeads;
        const float* k = k_m + (size_t)m * kKvDim + hkv * kHeadDim;
        const float* v = v_m + (size_t)m * kKvDim + hkv * kHeadDim;
        float a, b;
        gl_qk_norm_rope_pair<true>(k, pos, i, 1.0f, a, b);
        const size_t at = ((size_t)(pos & kSwaRingMask) * kKvHeads + hkv) * kHeadDim;
        swa_k[at + i]      = __float2half_rn(a);
        swa_k[at + i + 64] = __float2half_rn(b);
        swa_v[at + i]      = __float2half_rn(v[i]);
        swa_v[at + i + 64] = __float2half_rn(v[i + 64]);
    }
}

// Helper: quantize 128 floats in smem[128] -> 16 uint32 (4 groups of 32 dims, 8 nibbles/u32) + 4 half scales.
// Called by 64 threads (thread 0..31 packs group 0/1, etc. -> simpler: first 16 threads pack 16 uint32s!).
__device__ __forceinline__ void gl_pack_q4_128(
    const float (&smem)[128], int tid, uint32_t* __restrict__ q_dst, half* __restrict__ s_dst) {
    // 4 groups of 32 elements: g = 0..3
    // Each of the 4 groups is handled by 16 threads (tid / 16 = g, local = tid & 15 -> 2 elems each)
    const int g = tid >> 4;     // 0..3
    const int l = tid & 15;     // 0..15
    const float v0 = smem[g * 32 + l * 2];
    const float v1 = smem[g * 32 + l * 2 + 1];
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
    const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (l == 0) s_dst[g] = __float2half_rn(sc);

    // Pack 8 consecutive elements into one uint32 (4 uint32s per group -> 16 uint32s per 128-dim head)
    // Threads l in {0, 4, 8, 12} pack 8 elements (g*32 + (l/4)*8 .. +7)
    if ((l & 3) == 0) {
        const int u_idx = g * 4 + (l >> 2);
        const int base  = g * 32 + (l >> 2) * 8;
        uint32_t packed = 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = __float2int_rn(smem[base + j] * isc);
            q = max(-7, min(7, q)) + 8; // unsigned nibble 1..15, center 8
            packed |= (static_cast<uint32_t>(q) << (j * 4));
        }
        q_dst[u_idx] = packed;
    }
}

// Global NoPE layer (No RoPE + Q4_0 linear VRAM store). Grid: dim3(34, M), 64 threads.
__global__ void gl_prep_qkv_full_q4_kernel(
    float* __restrict__          q_m,       // [M, 4096] in-place
    const float* __restrict__    k_m,       // [M, 256]
    const float* __restrict__    v_m,       // [M, 256]
    uint32_t* __restrict__       full_kq,   // [max_seq, 2, 16]
    half* __restrict__           full_ks,   // [max_seq, 2, 4]
    uint32_t* __restrict__       full_vq,   // [max_seq, 2, 16]
    half* __restrict__           full_vs,   // [max_seq, 2, 4]
    const int32_t* __restrict__  d_pos,
    const int* __restrict__      valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int blk = blockIdx.x;
    const int i   = threadIdx.x; // 0..63
    const int pos = (*d_pos) + m;

    if (blk < kHeads) {
        float* q = q_m + (size_t)m * kQDim + blk * kHeadDim;
        float a, b;
        gl_qk_norm_rope_pair<false>(q, pos, i, kQkScale, a, b);
        q[i] = a; q[i + 64] = b;
    } else {
        const int hkv = blk - kHeads;
        const float* k = k_m + (size_t)m * kKvDim + hkv * kHeadDim;
        const float* v = v_m + (size_t)m * kKvDim + hkv * kHeadDim;
        float ka, kb;
        gl_qk_norm_rope_pair<false>(k, pos, i, 1.0f, ka, kb);
        __shared__ float sk[128], sv[128];
        sk[i] = ka; sk[i + 64] = kb;
        sv[i] = v[i]; sv[i + 64] = v[i + 64];
        __syncthreads();
        const size_t q_off = ((size_t)pos * kKvHeads + hkv) * 16;
        const size_t s_off = ((size_t)pos * kKvHeads + hkv) * 4;
        gl_pack_q4_128(sk, i, full_kq + q_off, full_ks + s_off);
        gl_pack_q4_128(sv, i, full_vq + q_off, full_vs + s_off);
    }
}

// =============================================================================
// 2. Split-K FlashDecoding Attention (Sliding FP16 Ring & Global Q4_0 Linear)
//    One block serves 1 query head, 1 split, and up to M_TILE rows simultaneously,
//    so every K/V vector is loaded ONCE and reused across all M_TILE query rows!
//    Grid: kHeads * kAttnSplits = 256 blocks, 256 threads (8 warps).
// =============================================================================
template <int M_TILE>
__global__ void gl_attn_swa_fp16_kernel(
    const float* __restrict__   q_m,       // [total_rows, 4096]
    const half* __restrict__    swa_k,     // [2048, 2, 128]
    const half* __restrict__    swa_v,     // [2048, 2, 128]
    float* __restrict__         part_o,    // [M_TILE, 32, kAttnSplits, 128]
    float* __restrict__         part_ml,   // [M_TILE, 32, kAttnSplits, 2]
    const int32_t* __restrict__ d_pos,
    int                         row_off,
    const int* __restrict__     valid_rows) {
    const int split = blockIdx.x % kAttnSplits;
    const int h     = blockIdx.x / kAttnSplits;
    const int kh    = h / (kHeads / kKvHeads); // 16 Q heads per KV head!
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    const int n_valid = valid_rows ? min(M_TILE, max(0, *valid_rows - row_off)) : M_TILE;
    if (n_valid <= 0) return;

    const int pos0 = (*d_pos) + row_off;
    const int last = pos0 + n_valid - 1;
    const int lo   = max(0, pos0 - (kWindow - 1));
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128) (qk_scale 3.87 already folded into Q!)

    float4 q[M_TILE], acc[M_TILE];
    float  mx[M_TILE], ls[M_TILE];
    #pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        q[r]   = (r < n_valid) ? reinterpret_cast<const float4*>(q_m + (size_t)(row_off + r) * kQDim + h * kHeadDim)[lane]
                               : make_float4(0, 0, 0, 0);
        acc[r] = make_float4(0, 0, 0, 0);
        mx[r]  = -1e30f;
        ls[r]  = 0.0f;
    }

    for (int p = lo + split * 8 + warp; p <= last; p += 8 * kAttnSplits) {
        const size_t at = ((size_t)(p & kSwaRingMask) * kKvHeads + kh) * kHeadDim;
        const uint2 kw = reinterpret_cast<const uint2*>(swa_k + at)[lane];
        const uint2 vw = reinterpret_cast<const uint2*>(swa_v + at)[lane];
        const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kw.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kw.y));
        const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vw.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vw.y));
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
            if (r >= n_valid) continue;
            const int qp = pos0 + r;
            if (p > qp || p <= qp - kWindow) continue;
            const float s = gl_wsum(q[r].x * k0.x + q[r].y * k0.y + q[r].z * k1.x + q[r].w * k1.y) * kScale;
            float w = 1.0f;
            if (s > mx[r]) {
                const float f = expf(mx[r] - s);
                acc[r].x *= f; acc[r].y *= f; acc[r].z *= f; acc[r].w *= f;
                ls[r] *= f; mx[r] = s;
            } else {
                w = expf(s - mx[r]);
            }
            ls[r] += w;
            acc[r].x += w * v0.x; acc[r].y += w * v0.y; acc[r].z += w * v1.x; acc[r].w += w * v1.y;
        }
    }

    __shared__ float  sm[8][M_TILE], sl[8][M_TILE];
    __shared__ float4 sa[8][32];
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) { sm[warp][r] = mx[r]; sl[warp][r] = ls[r]; }
    }
    __syncthreads();
    for (int r = 0; r < n_valid; ++r) {
        sa[warp][lane] = acc[r];
        __syncthreads();
        if (warp == 0) {
            float m = -1e30f, l = 0.0f;
            float4 a = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w][r]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float f = (sl[w][r] > 0.0f) ? expf(sm[w][r] - m) : 0.0f;
                const float4 sv = sa[w][lane];
                l += f * sl[w][r];
                a.x += f * sv.x; a.y += f * sv.y; a.z += f * sv.z; a.w += f * sv.w;
            }
            const size_t out_at = ((size_t)r * kHeads + h) * kAttnSplits + split;
            reinterpret_cast<float4*>(part_o + out_at * kHeadDim)[lane] = a;
            if (lane == 0) { part_ml[out_at * 2] = m; part_ml[out_at * 2 + 1] = l; }
        }
        __syncthreads();
    }
}

// Global NoPE layer Split-K FlashDecoding over Q4_0 linear VRAM cache.
// Lane 0..31 reads 4 consecutive dims = 1 half-word (4 nibbles) of uint32[16] + group scale half[4]!
template <int M_TILE>
__global__ void gl_attn_full_q4_kernel(
    const float* __restrict__   q_m,
    const uint32_t* __restrict__ full_kq,  // [max_seq, 2, 16]
    const half* __restrict__    full_ks,   // [max_seq, 2, 4]
    const uint32_t* __restrict__ full_vq,  // [max_seq, 2, 16]
    const half* __restrict__    full_vs,   // [max_seq, 2, 4]
    float* __restrict__         part_o,
    float* __restrict__         part_ml,
    const int32_t* __restrict__ d_pos,
    int                         row_off,
    const int* __restrict__     valid_rows) {
    const int split = blockIdx.x % kAttnSplits;
    const int h     = blockIdx.x / kAttnSplits;
    const int kh    = h / (kHeads / kKvHeads);
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int u_idx = lane >> 1;      // 0..15 (each uint32 holds 8 nibbles = 2 lanes of 4 floats!)
    const int hi4   = (lane & 1) * 16; // 0 or 16 bit shift inside uint32
    const int g_idx = lane >> 3;      // 0..3 (per-32-dim scale index)

    const int n_valid = valid_rows ? min(M_TILE, max(0, *valid_rows - row_off)) : M_TILE;
    if (n_valid <= 0) return;

    const int pos0 = (*d_pos) + row_off;
    const int last = pos0 + n_valid - 1;
    constexpr float kScale = 0.08838834764831845f;

    float4 q[M_TILE], acc[M_TILE];
    float  mx[M_TILE], ls[M_TILE];
    #pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        q[r]   = (r < n_valid) ? reinterpret_cast<const float4*>(q_m + (size_t)(row_off + r) * kQDim + h * kHeadDim)[lane]
                               : make_float4(0, 0, 0, 0);
        acc[r] = make_float4(0, 0, 0, 0);
        mx[r]  = -1e30f;
        ls[r]  = 0.0f;
    }

    for (int p = split * 8 + warp; p <= last; p += 8 * kAttnSplits) {
        const size_t q_at = ((size_t)p * kKvHeads + kh) * 16 + u_idx;
        const size_t s_at = ((size_t)p * kKvHeads + kh) * 4 + g_idx;
        const uint32_t kpack = (__ldg(full_kq + q_at) >> hi4);
        const uint32_t vpack = (__ldg(full_vq + q_at) >> hi4);
        const float ks = __half2float(__ldg(full_ks + s_at));
        const float vs = __half2float(__ldg(full_vs + s_at));

        const float kx = (float)((int)( kpack        & 15u) - 8) * ks;
        const float ky = (float)((int)((kpack >>  4) & 15u) - 8) * ks;
        const float kz = (float)((int)((kpack >>  8) & 15u) - 8) * ks;
        const float kw = (float)((int)((kpack >> 12) & 15u) - 8) * ks;

        const float vx = (float)((int)( vpack        & 15u) - 8) * vs;
        const float vy = (float)((int)((vpack >>  4) & 15u) - 8) * vs;
        const float vz = (float)((int)((vpack >>  8) & 15u) - 8) * vs;
        const float vw = (float)((int)((vpack >> 12) & 15u) - 8) * vs;

        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
            if (r >= n_valid || p > pos0 + r) continue;
            const float s = gl_wsum(q[r].x * kx + q[r].y * ky + q[r].z * kz + q[r].w * kw) * kScale;
            float w = 1.0f;
            if (s > mx[r]) {
                const float f = expf(mx[r] - s);
                acc[r].x *= f; acc[r].y *= f; acc[r].z *= f; acc[r].w *= f;
                ls[r] *= f; mx[r] = s;
            } else {
                w = expf(s - mx[r]);
            }
            ls[r] += w;
            acc[r].x += w * vx; acc[r].y += w * vy; acc[r].z += w * vz; acc[r].w += w * vw;
        }
    }

    __shared__ float  sm[8][M_TILE], sl[8][M_TILE];
    __shared__ float4 sa[8][32];
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) { sm[warp][r] = mx[r]; sl[warp][r] = ls[r]; }
    }
    __syncthreads();
    for (int r = 0; r < n_valid; ++r) {
        sa[warp][lane] = acc[r];
        __syncthreads();
        if (warp == 0) {
            float m = -1e30f, l = 0.0f;
            float4 a = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w][r]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float f = (sl[w][r] > 0.0f) ? expf(sm[w][r] - m) : 0.0f;
                const float4 sv = sa[w][lane];
                l += f * sl[w][r];
                a.x += f * sv.x; a.y += f * sv.y; a.z += f * sv.z; a.w += f * sv.w;
            }
            const size_t out_at = ((size_t)r * kHeads + h) * kAttnSplits + split;
            reinterpret_cast<float4*>(part_o + out_at * kHeadDim)[lane] = a;
            if (lane == 0) { part_ml[out_at * 2] = m; part_ml[out_at * 2 + 1] = l; }
        }
        __syncthreads();
    }
}

// Merge kAttnSplits partials -> attn_out[row_off + r, h, 128]. Grid: dim3(kHeads, M_TILE), 128 threads.
__global__ void gl_attn_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    float* __restrict__       attn_out,
    int                       row_off,
    const int* __restrict__   valid_rows) {
    const int r = blockIdx.y;
    if (valid_rows && (row_off + r) >= *valid_rows) return;
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const size_t base = ((size_t)r * kHeads + h) * kAttnSplits;
    float m = -1e30f, l = 0.0f, a = 0.0f;
    #pragma unroll
    for (int s = 0; s < kAttnSplits; ++s) {
        if (part_ml[(base + s) * 2 + 1] > 0.0f) m = fmaxf(m, part_ml[(base + s) * 2]);
    }
    #pragma unroll
    for (int s = 0; s < kAttnSplits; ++s) {
        const float ls = part_ml[(base + s) * 2 + 1];
        if (ls > 0.0f) {
            const float f = expf(part_ml[(base + s) * 2] - m);
            l += f * ls;
            a += f * part_o[(base + s) * kHeadDim + d];
        }
    }
    attn_out[((size_t)(row_off + r) * kHeads + h) * kHeadDim + d] = (l > 0.0f) ? (a / l) : 0.0f;
}

// Tap residual hidden state for DFlash2 context: taps[m, slot, kH] = h[m, kH].
// Grid: dim3(kH / 256 = 26, M), 256 threads.
__global__ void gl_tap_kernel(
    const float* __restrict__ h, float* __restrict__ taps,
    int slot, const int* __restrict__ valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int c = blockIdx.x * 256 + threadIdx.x;
    taps[((size_t)m * 5 + slot) * kH + c] = h[(size_t)m * kH + c];
}

} // namespace ember::glimmer
