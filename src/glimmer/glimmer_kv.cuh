#pragma once
// Ember Muse-Glimmer-1.5-30B Hybrid Pure-VRAM KV Cache & FlashDecoding Attention.
//
// Hybrid 3:1 layout (52 layers):
//   - 39 Sliding-Window layers (layer % 4 != 3):
//       * Lossless FP16 ring of 2304 slots (2048 window + one 256-row prefill chunk) -> [39, 2304, 2, 128] K + V = 87.8 MiB.
//         A whole chunk is stored before attention reads it, so the ring must hold the window of its first row too.
//       * Half-split RoPE (theta = 500000.0) after weightless QK-norm (Q scaled by 3.87).
//   - 13 Global Full-Attention layers (layer % 4 == 3):
//       * Per-32-dim Q4_0 linear VRAM cache -> [13, max_seq, 2, 16] uint32 + [13, max_seq, 2, 4] half
//         = 3.60 MiB per 1K tokens (468 MiB at 128K, 936 MiB at 256K — 100% pure VRAM, zero PCIe!).
//       * NoPE (zero rotary embedding!) after weightless QK-norm (Q scaled by 3.87).
//
// Every path is Split-K FlashDecoding over ABSOLUTE positions: which split a key belongs to, and the order in which it is
// summed, depends only on its position. A row's result is therefore bit-identical for every verify width / prefill chunking.

#include "glimmer_kernels.cuh"
#include <cstdio>

namespace ember::glimmer {

constexpr int kSwaRing      = kWindow + kWideM; // slot = pos % kSwaRing; multiple of 16 (Tensor Core key tile)
constexpr int kAttnSplits   = 8;     // decode, sliding layers: 32 heads * 8 splits = 256 CTAs
constexpr int kTcSplits     = 32;    // decode, Tensor Core kernel; also the stride of all decode partials
constexpr int kTcMinPos     = 4096;  // decode: rows from this position on use the Tensor Core kernel
constexpr int kWideSplits   = 2;     // wide prefill (Tensor Core kernel): 32 row groups * 2 KV heads * 2 = 128 CTAs
static_assert(kSwaRing % 16 == 0 && kSwaRing >= kWindow + kWideM);

// Maps layer index 0..51 -> sliding index 0..38 (or -1 if global) and global index 0..12 (or -1 if sliding)
inline constexpr bool is_full_layer(int l)  { return (l & 3) == 3; }
inline constexpr int  swa_layer_idx(int l)  { return is_full_layer(l) ? -1 : (l - (l >> 2)); }
inline constexpr int  full_layer_idx(int l) { return is_full_layer(l) ? (l >> 2) : -1; }

struct GlimmerHybridKv {
    int max_seq = 131072;

    // 39 Sliding-Window layers (FP16 ring)
    half* d_swa_k = nullptr; // [39, kSwaRing, 2, 128]
    half* d_swa_v = nullptr; // [39, kSwaRing, 2, 128]

    // 13 Global NoPE layers (Q4_0 linear VRAM, max_seq slots)
    // Per head (128 dims): 4 groups of 32 dims -> 16 uint32 (8 nibbles/u32 = 128 nibbles = 64B) + 4 half scales (8B)
    uint32_t* d_full_kq = nullptr; // [13, max_seq, 2, 16]
    uint32_t* d_full_vq = nullptr; // [13, max_seq, 2, 16]
    half*     d_full_ks = nullptr; // [13, max_seq, 2, 4]
    half*     d_full_vs = nullptr; // [13, max_seq, 2, 4]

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

        if (!av(&d_swa_k, swa_elems) || !av(&d_swa_v, swa_elems) ||
            !av(&d_full_kq, full_q_el) || !av(&d_full_vq, full_q_el) ||
            !av(&d_full_ks, full_s_el) || !av(&d_full_vs, full_s_el)) {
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
        vram_bytes = 0;
    }

    void clear(cudaStream_t st) {
        cudaMemsetAsync(d_swa_k, 0, (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim * sizeof(half), st);
        cudaMemsetAsync(d_swa_v, 0, (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim * sizeof(half), st);
    }
};

// =============================================================================
// 1. Decode / verify on sliding layers: one block serves 1 query head, 1 split and up to M_TILE rows, so every K/V vector
//    is loaded once for all rows. Grid: kHeads * kAttnSplits = 256 blocks, 256 threads (8 warps).
//    Both FP32 kernels here serve rows in front of kTcMinPos and fill the first kAttnSplits of kTcSplits partials.
// =============================================================================
// One lane's 4 dims of a split's sum; the splits these kernels do not have get weight 0.
__device__ __forceinline__ void gl_put_attn_partial(float* part_o, float* part_ml, int r, int h, int split, const float4& a, float m, float l) {
    const int lane = threadIdx.x & 31;
    const size_t at = ((size_t)r * kHeads + h) * kTcSplits + split;
    reinterpret_cast<float4*>(part_o + at * kHeadDim)[lane] = a;
    if (lane == 0) { part_ml[at * 2] = m; part_ml[at * 2 + 1] = l; }
    else if (lane * kAttnSplits + split < kTcSplits) part_ml[(at + lane * kAttnSplits) * 2 + 1] = 0.0f;
}

template <int M_TILE>
__global__ void gl_attn_swa_fp16_kernel(
    const float* __restrict__   q_m,       // [total_rows, 4096]
    const half* __restrict__    swa_k,     // [kSwaRing, 2, 128]
    const half* __restrict__    swa_v,     // [kSwaRing, 2, 128]
    float* __restrict__         part_o,    // [M_TILE, 32, kTcSplits, 128]
    float* __restrict__         part_ml,   // [M_TILE, 32, kTcSplits, 2]
    const int32_t* __restrict__ d_pos,
    int                         row_off) {
    const int split = blockIdx.x % kAttnSplits;
    const int h     = blockIdx.x / kAttnSplits;
    const int kh    = h / (kHeads / kKvHeads); // 16 Q heads per KV head!
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    const int pos0 = (*d_pos) + row_off;
    const int n_valid = min(M_TILE, kTcMinPos - pos0);
    if (n_valid <= 0) return;
    const int last = pos0 + n_valid - 1;
    const int lo   = max(0, pos0 - (kWindow - 1));
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128) (qk_scale 3.87 already folded into Q!)

    float4 q[M_TILE], acc[M_TILE];
    float  mx[M_TILE], ls[M_TILE];
    #pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        q[r]   = reinterpret_cast<const float4*>(q_m + (size_t)(row_off + r) * kQDim + h * kHeadDim)[lane];
        acc[r] = make_float4(0, 0, 0, 0);
        mx[r]  = -1e30f;
        ls[r]  = 0.0f;
    }

    // Start on a multiple of 64 so that a key's split and warp do not depend on row_off / M_TILE (rows mask p < lo).
    for (int p = (lo & ~(8 * kAttnSplits - 1)) + split * 8 + warp; p <= last; p += 8 * kAttnSplits) {
        const size_t at = ((size_t)(p % kSwaRing) * kKvHeads + kh) * kHeadDim;
        const uint2 kw = reinterpret_cast<const uint2*>(swa_k + at)[lane];
        const uint2 vw = reinterpret_cast<const uint2*>(swa_v + at)[lane];
        const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kw.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kw.y));
        const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vw.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vw.y));
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
            const int qp = pos0 + r;
            if (r >= n_valid || p > qp || p <= qp - kWindow) continue;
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
            gl_put_attn_partial(part_o, part_ml, r, h, split, a, m, l);
        }
        __syncthreads();
    }
}

// Decode / verify on global layers.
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
    int                         row_off) {
    const int split = blockIdx.x % kAttnSplits;
    const int h     = blockIdx.x / kAttnSplits;
    const int kh    = h / (kHeads / kKvHeads);
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int u_idx = lane >> 1;      // 0..15 (each uint32 holds 8 nibbles = 2 lanes of 4 floats!)
    const int hi4   = (lane & 1) * 16; // 0 or 16 bit shift inside uint32
    const int g_idx = lane >> 3;      // 0..3 (per-32-dim scale index)

    const int pos0 = (*d_pos) + row_off;
    const int n_valid = min(M_TILE, kTcMinPos - pos0);
    if (n_valid <= 0) return;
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
            gl_put_attn_partial(part_o, part_ml, r, h, split, a, m, l);
        }
        __syncthreads();
    }
}

// =============================================================================
// 2. FP16 Tensor Core Split-K attention: the whole wide prefill, and decode rows from kTcMinPos on.
//    16 query heads share one KV head, so one warp holds {1 row, 16 heads} as an m16n8k16 A operand and a block of 8 warps
//    reuses each 16-key tile for 128 queries: S = Q K^T (16 MMAs), softmax in registers, O += P V (16 MMAs).
//    The score fragment already is the A operand of the second product, so S never leaves the registers.
//    Grid: x = row group (8 rows) * 2 + KV head, y = split; 256 threads. Neighbours read the same keys (L2 hits).
//    Decode switches at kTcMinPos, where the FP32 kernels start to cost milliseconds per round (~18 at 120K). The kernel is
//    picked by a row's own position, so all verify widths still agree bit for bit.
//    PRECISE (decode) loses nothing to FP16: Q4_0 K / V enter as integers, their scales are applied in FP32 (K) or
//    folded into P (V), and Q and P are split into a high and a low FP16 part. The wide prefill rounds each operand once
//    and, on Q4_0 layers, takes S from INT8 products (4x the FP16 -> FP32 rate): Q gets one scale per head and 32 dims.
// =============================================================================
struct GlAttnTc {
    const float    *q;            // [rows, 4096]
    const half     *swa_k, *swa_v; // [kSwaRing, 2, 128]
    const uint32_t *kq, *vq;      // [max_seq, 2, 16]
    const half     *ks, *vs;      // [max_seq, 2, 4]
    float          *part_o;       // [rows, 32, splits, 128]
    float          *part_ml;      // [rows, 32, splits, 2]
    const int      *d_pos;
    const int      *valid_rows;   // nullptr: all rows
    int             rows, splits;
    int             min_pos;      // rows in front of this position belong to gl_attn_full_q4_kernel
};

// SMEM tiles are blocks of 64 words (8 lanes-groups x 4 x one 8-byte B operand) padded to 66: loads stay conflict-free with
// immediate offsets, and the rotation spreads the transposed stores over the banks.
constexpr int kTcPad = 66;

__device__ __forceinline__ uint32_t gl_h2(float a, float b) {
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// What gl_h2(a, b) lost, as FP16 again
__device__ __forceinline__ uint32_t gl_h2_rest(float a, float b, uint32_t hi) {
    const float2 h = __half22float2(*reinterpret_cast<const half2*>(&hi));
    return gl_h2(a - h.x, b - h.y);
}

template <bool FULL, bool PRECISE = false>
__global__ __launch_bounds__(256, PRECISE ? 1 : 2)
void gl_attn_tc_kernel(GlAttnTc a) {
    constexpr bool Q8 = FULL && !PRECISE;                   // INT8 scores: Q4 keys are integers already
    constexpr int kParts = PRECISE ? 2 : 1, kGrp = PRECISE && FULL ? 4 : 1; // operand halves, separately scaled 32-dim groups
    constexpr int kAhead = PRECISE ? 2 : 1; // key tiles in flight
    const int kh = blockIdx.x & 1, row0 = (blockIdx.x >> 1) * 8, split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t4 = lane & 3;
    const int rows = a.valid_rows ? min(a.rows, *a.valid_rows) : a.rows;
    const int  row    = row0 + warp;
    const int  base   = *a.d_pos, qp = base + row;
    const int  last   = base + min(row0 + 8, rows) - 1;
    if (row0 >= rows || last < a.min_pos) return;
    const bool active = row < rows && qp >= a.min_pos;
    const int  first  = FULL ? 0 : max(0, base + row0 - (kWindow - 1));
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float kLogP  = 6.931471805599453f;   // probabilities are scaled by 1024 to stay clear of FP16 subnormals

    __shared__ __align__(8) uint32_t sk[2][16 * kTcPad]; // [n-tile * 8 + k-tile][key & 7][t][2]
    __shared__ __align__(8) uint32_t sv[2][16 * kTcPad]; // [dim >> 3][dim & 7][t][2], two keys per word

    __shared__ __align__(16) float ssc[2][FULL ? 16 : 1][8]; // {ks[4], vs[4]} per key

    uint32_t q[8][4], ql[PRECISE ? 8 : 1][4]; // Q8: q[group * 2 + {k 0-15, k 16-31}][{0, 1}]
    float qs[Q8 ? 4 : 1][2];                  // Q8: scale per 32 dims of heads g, g + 8
    if (active) {
        const float* qa = a.q + (size_t)row * kQDim + (kh * 16 + grp) * kHeadDim + t4 * 2;
        if constexpr (Q8) {
            // m16n8k32 A fragment: row g / g + 8, bytes k = 4t..4t+3 and 16 + 4t..: one scale per row and 32 dims
            const float* qb = a.q + (size_t)row * kQDim + (kh * 16 + grp) * kHeadDim + t4 * 4;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float4 x = *reinterpret_cast<const float4*>(qb + g * 32 + r * 8 * kHeadDim);
                    const float4 y = *reinterpret_cast<const float4*>(qb + g * 32 + 16 + r * 8 * kHeadDim);
                    const float u[4] = {x.x, x.y, x.z, x.w}, w[4] = {y.x, y.y, y.z, y.w};
                    float mx = fmaxf(gl_amax4(u), gl_amax4(w));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2)), 1e-12f);
                    qs[g][r] = mx * (kScale / 127.0f);
                    const float iq = 127.0f / mx;
                    uint32_t pu = 0u, pw = 0u;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        pu |= (uint32_t)(__float2int_rn(u[i] * iq) & 255) << (i * 8);
                        pw |= (uint32_t)(__float2int_rn(w[i] * iq) & 255) << (i * 8);
                    }
                    q[g * 2][r] = pu; q[g * 2 + 1][r] = pw;
                }
            }
        } else
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { // {head g, g + 8} x {dims 2t, 2t + 8}
                const float2 v = *reinterpret_cast<const float2*>(qa + k * 16 + (i >> 1) * 8 + (i & 1) * 8 * kHeadDim);
                q[k][i] = gl_h2(v.x * kScale, v.y * kScale);
                if constexpr (PRECISE) ql[k][i] = gl_h2_rest(v.x * kScale, v.y * kScale, q[k][i]);
            }
        }
    }

    float o[16][4] = {};
    float mx0 = -1e30f, mx1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    // Each lane carries 8 dims of one key: lanes 0-15 key 2 * warp, lanes 16-31 key 2 * warp + 1.
    const int word = lane & 15, ki = warp * 2 + (lane >> 4);
    struct Raw { uint4 k, v; };
    auto load = [&](int tile) {
        Raw r;
        uint4 &rk = r.k, &rv = r.v;
        const int p = tile * 16 + ki;
        if constexpr (FULL) {
            const size_t at = (size_t)p * kKvHeads + kh;
            rk.x = __ldg(a.kq + at * 16 + word);
            rv.x = __ldg(a.vq + at * 16 + word);
            rk.y = __ldg(reinterpret_cast<const uint16_t*>(a.ks) + at * 4 + (word >> 2));
            rv.y = __ldg(reinterpret_cast<const uint16_t*>(a.vs) + at * 4 + (word >> 2));
        } else {
            const size_t at = ((size_t)(p % kSwaRing) * kKvHeads + kh) * kHeadDim + word * 8;
            rk = __ldg(reinterpret_cast<const uint4*>(a.swa_k + at));
            rv = __ldg(reinterpret_cast<const uint4*>(a.swa_v + at));
        }
        return r;
    };
    auto unpack = [&](const uint4& r, uint32_t (&h)[4]) {
        if constexpr (FULL) {
            const uint16_t sb = (uint16_t)r.y;
            const float    sc = PRECISE ? 1.0f : __half2float(*reinterpret_cast<const half*>(&sb));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = gl_h2((float)((int)((r.x >> (j * 8)) & 15u) - 8) * sc, (float)((int)((r.x >> (j * 8 + 4)) & 15u) - 8) * sc);
            }
        } else {
            h[0] = r.x; h[1] = r.y; h[2] = r.z; h[3] = r.w;
        }
    };
    auto park = [&](int buf, const Raw& r) {
        uint32_t h[4];
        if constexpr (FULL) {
            if ((word & 3) == 0) {
                const uint16_t ks = (uint16_t)r.k.y, vs = (uint16_t)r.v.y;
                ssc[buf][ki][word >> 2]       = __half2float(*reinterpret_cast<const half*>(&ks));
                ssc[buf][ki][(word >> 2) + 4] = __half2float(*reinterpret_cast<const half*>(&vs));
            }
        }
        if constexpr (Q8) {
            // INT8 B operand: [n-tile * 4 + group][key & 7][t][{k 4t, k 16 + 4t}]
            uint32_t* pk = sk[buf] + ((ki >> 3) * 4 + (word >> 2)) * kTcPad + (ki & 7) * 8 + (word & 1) * 4 + ((word >> 1) & 1);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t n = r.k.x >> (j * 16); // 4 nibbles -> 4 signed bytes (value - 8)
                const uint32_t b = (n & 0xfu) | ((n & 0xf0u) << 4) | ((n & 0xf00u) << 8) | ((n & 0xf000u) << 12);
                pk[j * 2] = ((b | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            }
        } else {
            unpack(r.k, h);
            uint32_t* pk = sk[buf] + ((ki >> 3) * 8 + (word >> 1)) * kTcPad + (ki & 7) * 8 + (word & 1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) pk[j * 2] = h[j];
        }
        unpack(r.v, h);
        // Trade half of the dims with the lane that holds the other key of the pair, then store {even key, odd key} words.
        const bool odd = lane >= 16;
        uint32_t* pv = sv[buf] + word * kTcPad + (odd ? 32 : 0) + (warp & 3) * 2 + (warp >> 2);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t other = __shfl_xor_sync(0xffffffffu, odd ? h[j] : h[j + 2], 16);
            const uint32_t own   = odd ? h[j + 2] : h[j];
            const uint32_t e = odd ? other : own, d = odd ? own : other;
            pv[j * 16]     = __byte_perm(e, d, 0x5410);
            pv[j * 16 + 8] = __byte_perm(e, d, 0x7632);
        }
    };

    // First tile >= first / 16 that belongs to this split
    int tile = first >> 4;
    tile += (split - tile % a.splits + a.splits) % a.splits;
    const int tile_end = last >> 4;
    int buf = 0;
    Raw ahead[kAhead];
    #pragma unroll
    for (int i = 0; i < kAhead; ++i) if (tile + i * a.splits <= tile_end) ahead[i] = load(tile + i * a.splits);
    if (tile <= tile_end) park(0, ahead[0]);
    for (; tile <= tile_end; tile += a.splits, buf ^= 1) {
        const bool more = tile + a.splits <= tile_end;
        #pragma unroll
        for (int i = 0; i + 1 < kAhead; ++i) ahead[i] = ahead[i + 1];
        if (tile + kAhead * a.splits <= tile_end) ahead[kAhead - 1] = load(tile + kAhead * a.splits);
        __syncthreads();
        if (active) {
            float s[2][4] = {};
            const uint32_t* pk = sk[buf] + lane * 2;
            if constexpr (Q8) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const float4 c0 = *reinterpret_cast<const float4*>(ssc[buf][n * 8 + t4 * 2]), c1 = *reinterpret_cast<const float4*>(ssc[buf][n * 8 + t4 * 2 + 1]);
                    const float ks0[4] = {c0.x, c0.y, c0.z, c0.w}, ks1[4] = {c1.x, c1.y, c1.z, c1.w};
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint2 b = *reinterpret_cast<const uint2*>(pk + (n * 4 + g) * kTcPad);
                        int d[4] = {};
                        gl_mma_m16n8k32_s8(d, q[g * 2][0], q[g * 2][1], q[g * 2 + 1][0], q[g * 2 + 1][1], b.x, b.y);
                        s[n][0] += (float)d[0] * qs[g][0] * ks0[g]; s[n][1] += (float)d[1] * qs[g][0] * ks1[g];
                        s[n][2] += (float)d[2] * qs[g][1] * ks0[g]; s[n][3] += (float)d[3] * qs[g][1] * ks1[g];
                    }
                }
            } else
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                #pragma unroll
                for (int g = 0; g < kGrp; ++g) {
                    float d[4] = {};
                    #pragma unroll
                    for (int k = g * (8 / kGrp); k < (g + 1) * (8 / kGrp); ++k) {
                        const uint2 b = *reinterpret_cast<const uint2*>(pk + (n * 8 + k) * kTcPad);
                        gl_mma_m16n8k16_f16(d[0], d[1], d[2], d[3], q[k][0], q[k][1], q[k][2], q[k][3], b.x, b.y);
                        if constexpr (PRECISE) gl_mma_m16n8k16_f16(d[0], d[1], d[2], d[3], ql[k][0], ql[k][1], ql[k][2], ql[k][3], b.x, b.y);
                    }
                    const int key = n * 8 + t4 * 2;
                    const float c0 = kGrp > 1 ? ssc[buf][kGrp > 1 ? key : 0][g] : 1.0f, c1 = kGrp > 1 ? ssc[buf][kGrp > 1 ? key + 1 : 0][g] : 1.0f;
                    s[n][0] += d[0] * c0; s[n][1] += d[1] * c1; s[n][2] += d[2] * c0; s[n][3] += d[3] * c1;
                }
            }
            const int p0 = tile * 16;
            if (p0 + 15 > qp || (!FULL && p0 <= qp - kWindow)) {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int p = p0 + n * 8 + t4 * 2 + i;
                        if (p > qp || (!FULL && p <= qp - kWindow)) s[n][i] = s[n][i + 2] = -3e30f;
                    }
                }
            }
            float m0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            float m1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            #pragma unroll
            for (int x = 1; x <= 2; x <<= 1) {
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, x));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, x));
            }
            if (__any_sync(0xffffffffu, m0 > mx0 || m1 > mx1)) {
                const float f0 = m0 > mx0 ? expf(mx0 - m0) : 1.0f, f1 = m1 > mx1 ? expf(mx1 - m1) : 1.0f;
                #pragma unroll
                for (int n = 0; n < 16; ++n) { o[n][0] *= f0; o[n][1] *= f0; o[n][2] *= f1; o[n][3] *= f1; }
                l0 *= f0; l1 *= f1;
                mx0 = fmaxf(mx0, m0); mx1 = fmaxf(mx1, m1);
            }
            float e[2][4];
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                e[n][0] = expf(s[n][0] - mx0 + kLogP); e[n][1] = expf(s[n][1] - mx0 + kLogP);
                e[n][2] = expf(s[n][2] - mx1 + kLogP); e[n][3] = expf(s[n][3] - mx1 + kLogP);
                l0 += e[n][0] + e[n][1]; l1 += e[n][2] + e[n][3];
            }
            const uint32_t* pv = sv[buf] + lane * 2;
            #pragma unroll
            for (int g = 0; g < kGrp; ++g) {
                uint32_t pa[kParts][4]; // {row g, row g + 8} x {keys 2t, 2t + 8}
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int   n = i >> 1, r = (i & 1) * 2, key = n * 8 + t4 * 2;
                    const float c0 = kGrp > 1 ? ssc[buf][kGrp > 1 ? key : 0][4 + g] : 1.0f, c1 = kGrp > 1 ? ssc[buf][kGrp > 1 ? key + 1 : 0][4 + g] : 1.0f;
                    const float x0 = e[n][r] * c0, x1 = e[n][r + 1] * c1;
                    pa[0][i] = gl_h2(x0, x1);
                    if constexpr (PRECISE) pa[kParts - 1][i] = gl_h2_rest(x0, x1, pa[0][i]);
                }
                #pragma unroll
                for (int n = g * (16 / kGrp); n < (g + 1) * (16 / kGrp); ++n) {
                    const uint2 b = *reinterpret_cast<const uint2*>(pv + n * kTcPad);
                    #pragma unroll
                    for (int h = 0; h < kParts; ++h)
                        gl_mma_m16n8k16_f16(o[n][0], o[n][1], o[n][2], o[n][3], pa[h][0], pa[h][1], pa[h][2], pa[h][3], b.x, b.y);
                }
            }
        }
        if (more) park(buf ^ 1, ahead[0]);
    }
    if (!active) return;
    #pragma unroll
    for (int x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    const size_t at0 = ((size_t)row * kHeads + kh * 16 + grp) * a.splits + split, at1 = at0 + (size_t)8 * a.splits;
    float2* p0 = reinterpret_cast<float2*>(a.part_o + at0 * kHeadDim) + t4;
    float2* p1 = reinterpret_cast<float2*>(a.part_o + at1 * kHeadDim) + t4;
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        p0[n * 4] = make_float2(o[n][0], o[n][1]);
        p1[n * 4] = make_float2(o[n][2], o[n][3]);
    }
    if (t4 == 0) {
        *reinterpret_cast<float2*>(a.part_ml + at0 * 2) = make_float2(mx0, l0);
        *reinterpret_cast<float2*>(a.part_ml + at1 * 2) = make_float2(mx1, l1);
    }
}

} // namespace ember::glimmer
