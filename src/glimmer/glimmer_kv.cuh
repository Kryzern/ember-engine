#pragma once
// Ember Muse-Glimmer-1.5-30B Hybrid Pure-VRAM KV Cache & FlashDecoding Attention.
//
// Hybrid 3:1 layout (52 layers):
//   - 39 Sliding-Window layers (layer % 4 != 3):
//       * Lossless FP16 ring of 2304 slots (2048 window + one 256-row prefill chunk) -> [39, 2304, 2, 128] K + V = 87.8 MiB.
//         A whole chunk is stored before attention reads it, so the ring must hold the window of its first row too.
//       * Half-split RoPE (theta = 500000.0) after weightless QK-norm (Q scaled by 3.87).
//   - 13 Global Full-Attention layers (layer % 4 == 3):
//       * Per-32-dim Q4_0 linear cache -> [13, max_seq, 2, 16] uint32 + [13, max_seq, 2, 4] half
//         = 3.66 MiB per 1024 tokens (468 MiB at 128K). It is allocated last, from what VRAM is really left: all of it if
//         that fits, else the first dev_ctx positions in VRAM and the rest in CUDA-mapped host RAM. Passes that reach the
//         host part stream it, layer by layer, into a VRAM staging buffer while the sliding layers in between compute.
//       * NoPE (zero rotary embedding!) after weightless QK-norm (Q scaled by 3.87).
//
// Every path is Split-K FlashDecoding over ABSOLUTE positions: which split a key belongs to, and the order in which it is
// summed, depends only on its position. A row's result is therefore bit-identical for every verify width / prefill chunking.
// That includes speculative trees: a row visits the keys of its own path at their LOGICAL positions p0 + depth, wherever the
// node is stored, so tree verification reproduces plain M = 1 decoding exactly.

#include "glimmer_kernels.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ember::glimmer {

constexpr int kSwaRing      = kWindow + kWideM; // slot = pos % kSwaRing; multiple of 16 (Tensor Core key tile)
constexpr int kAttnSplits   = 8;     // decode, sliding layers: 32 heads * 8 splits = 256 CTAs
constexpr int kTcSplits     = 32;    // decode, Tensor Core kernel (global layers); also the stride of all decode partials
constexpr int kSwaTcSplits  = 16;    // decode, Tensor Core kernel (sliding layers: 128 tiles max -> halves part_o traffic)
constexpr int kTcMinPos     = 0;     // decode: always use Tensor Core attention (bit-exact across all verify widths)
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

    // 13 Global NoPE layers (Q4_0). Per head (128 dims): 16 uint32 (one nibble per dim) + 4 half scales (32 dims each).
    // Each side is one block: [13, n, 2, 16] kq | same vq | [13, n, 2, 4] ks | same vs, n = dev_ctx or max_seq - dev_ctx.
    int   dev_ctx   = 0;             // positions [0, dev_ctx) in VRAM, multiple of 16 (attention reads 16-key tiles)
    void* d_full    = nullptr;
    void* h_full    = nullptr;       // host pointer of the mapped part
    void* hd_full   = nullptr;       // its device alias
    void* d_stage   = nullptr;       // one layer of the host part
    static constexpr size_t kQWords = kKvHeads * 16, kScales = kKvHeads * 4;              // per layer and position
    static constexpr size_t kFullBytes = 2 * (kQWords * 4 + kScales * 2);                 // K + V, per layer and position
    static constexpr int    kDevStep = 8192, kDevMin = 8192;
    static_assert(kDevMin >= kTcMinPos + kMaxVer); // passes that stream use Tensor Core attention only

    size_t vram_bytes = 0;

    // Pointers of one layer (block of n positions starting at position `first`), shifted to absolute positions
    static GlFullKv::Side side(void* base, int n, int first, int layer, int layers = kFullLayers) {
        GlFullKv::Side r{};
        if (!base) return r;
        const size_t q = (size_t)layers * n * kQWords, sc = (size_t)layers * n * kScales;
        const ptrdiff_t at = (ptrdiff_t)layer * n - first;
        uint32_t* w = static_cast<uint32_t*>(base);
        half*     h = reinterpret_cast<half*>(w + 2 * q);
        r.kq = w + at * (ptrdiff_t)kQWords; r.vq = r.kq + q;
        r.ks = h + at * (ptrdiff_t)kScales; r.vs = r.ks + sc;
        return r;
    }
    GlFullKv full(int layer) const {
        const int n = max_seq - dev_ctx;
        return {side(d_full, dev_ctx, 0, layer), side(d_stage, n, dev_ctx, 0, 1), side(hd_full, n, dev_ctx, layer), dev_ctx};
    }

    // dev_ctx = max_ctx if that leaves `reserve` bytes of VRAM free, else the largest multiple of kDevStep that does. The first
    // guess comes from the free VRAM before the allocation, then what is really free decides: under WDDM the first number moves
    // by 100+ MiB while Windows makes room.
    bool init(int max_ctx, size_t reserve) {
        max_seq = max_ctx;
        vram_bytes = 0;
        const size_t swa_elems = (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim;
        for (half** p : {&d_swa_k, &d_swa_v}) {
            if (cudaMalloc(p, swa_elems * sizeof(half)) != cudaSuccess) { free_all(); return false; }
            cudaMemset(*p, 0, swa_elems * sizeof(half));
            vram_bytes += swa_elems * sizeof(half);
        }
        const char*  forced  = std::getenv("EMBER_KV_DEV_CTX");
        const size_t per_pos = (size_t)kFullLayers * kFullBytes;
        const size_t free_b  = free_vram(), budget = free_b > reserve ? free_b - reserve : 0;
        // VRAM for a split at n: n positions of all layers + the staging buffer, i.e. the other positions of one layer
        const ptrdiff_t fits = ((ptrdiff_t)budget - (ptrdiff_t)(kFullBytes * max_seq)) / (ptrdiff_t)(per_pos - kFullBytes);
        auto split_at = [&](ptrdiff_t n) { return (int)std::min<ptrdiff_t>(max_seq, std::max<ptrdiff_t>(kDevMin, n / kDevStep * kDevStep)); };
        dev_ctx = forced ? split_at(std::atoi(forced)) : budget >= per_pos * max_seq ? max_seq : split_at(fits);
        size_t dev_bytes = 0, host_bytes = 0, stage_bytes = 0;
        for (;; dev_ctx = split_at(dev_ctx - 1)) {
            dev_bytes = per_pos * dev_ctx; host_bytes = per_pos * (max_seq - dev_ctx); stage_bytes = host_bytes / kFullLayers;
            const bool ok = cudaMalloc(&d_full, dev_bytes) == cudaSuccess &&
                            (!stage_bytes || cudaMalloc(&d_stage, stage_bytes) == cudaSuccess);
            if (ok) {
                cudaMemset(d_full, 0, dev_bytes);
                if (stage_bytes) cudaMemset(d_stage, 0, stage_bytes);
                cudaDeviceSynchronize();
                const size_t after = free_vram();
                if (forced || dev_ctx <= kDevMin || after >= reserve) break;
                std::fprintf(stderr, "[GLIMMER-KV] dev_ctx=%d left %.0f MiB (< %.0f MiB reserve), stepping down...\n",
                             dev_ctx, after / 1048576.0, reserve / 1048576.0);
            } else if (forced || dev_ctx <= kDevMin) { free_all(); return false; }
            if (d_full)  { cudaFree(d_full);  d_full  = nullptr; }
            if (d_stage) { cudaFree(d_stage); d_stage = nullptr; }
        }
        vram_bytes += dev_bytes + stage_bytes;
        if (host_bytes) {
            if (cudaHostAlloc(&h_full, host_bytes, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&hd_full, h_full, 0) != cudaSuccess) { free_all(); return false; }
            std::memset(h_full, 0, host_bytes);
        }
        std::fprintf(stderr,
                     "[GLIMMER-KV] Hybrid KV ready: max_ctx=%d (39 SWA FP16=%.1f MiB + 13 Global Q4: %d positions in VRAM=%.1f MiB, %d in mapped host RAM=%.1f MiB + %.1f MiB VRAM staging)\n",
                     max_seq, (2.0 * swa_elems * 2) / 1048576.0, dev_ctx, dev_bytes / 1048576.0, max_seq - dev_ctx, host_bytes / 1048576.0,
                     stage_bytes / 1048576.0);
        return true;
    }

    static size_t free_vram() {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        return free_b;
    }

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_swa_k); cf(d_swa_v); cf(d_full); cf(d_stage);
        if (h_full) { cudaFreeHost(h_full); h_full = hd_full = nullptr; }
        vram_bytes = 0;
    }

    // Copy positions [0, n) of all global layers between the cache and one packed host block of n * kFullBytes * 13 bytes
    void copy_full(void* host_block, int n, bool save, cudaStream_t st) const {
        for (int l = 0; l < kFullLayers; ++l) {
            const GlFullKv kv = full(l);
            const GlFullKv::Side snap = side(host_block, n, 0, l), cold = side(h_full, max_seq - dev_ctx, dev_ctx, l);
            const int nd = std::min(n, dev_ctx);
            auto part = [&](auto* c_dev, auto* c_host, auto* s, size_t per) {
                const size_t b = sizeof(*s) * per;
                if (save) cudaMemcpyAsync(s, c_dev, b * nd, cudaMemcpyDeviceToHost, st);
                else      cudaMemcpyAsync(c_dev, s, b * nd, cudaMemcpyHostToDevice, st);
                if (n > nd) { // the stream is idle here: see save_snapshot / try_restore_prefix
                    if (save) std::memcpy(s + per * nd, c_host + per * nd, b * (n - nd));
                    else      std::memcpy(c_host + per * nd, s + per * nd, b * (n - nd));
                }
            };
            part(kv.vram.kq, cold.kq, snap.kq, kQWords); part(kv.vram.vq, cold.vq, snap.vq, kQWords);
            part(kv.vram.ks, cold.ks, snap.ks, kScales); part(kv.vram.vs, cold.vs, snap.vs, kScales);
        }
    }

    void clear(cudaStream_t st) {
        cudaMemsetAsync(d_swa_k, 0, (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim * sizeof(half), st);
        cudaMemsetAsync(d_swa_v, 0, (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim * sizeof(half), st);
    }
};

// =============================================================================
// 1. Decode / verify in FP32: one block serves 1 query head, 1 split and up to M_TILE rows, so every K/V vector is loaded
//    once for all rows. Grid: dim3(kHeads * kAttnSplits = 256, ceil(M / M_TILE)), 256 threads (8 warps).
//    Serves rows in front of kTcMinPos and fills the first kAttnSplits of kTcSplits partials.
// =============================================================================
struct GlAttnFp {
    const float   *q;              // [rows, 4096]
    const half    *swa_k, *swa_v;  // [kSwaRing, 2, 128]
    GlFullKv       full;
    float         *part_o;         // [rows, 32, kTcSplits, 128]
    float         *part_ml;        // [rows, 32, kTcSplits, 2]
    const int32_t *d_pos;
    const GlTree  *tree;
    int            rows;
};

template <bool FULL, int M_TILE>
__global__ void gl_attn_fp32_kernel(GlAttnFp a) {
    const int split = blockIdx.x % kAttnSplits, h = blockIdx.x / kAttnSplits, row0 = blockIdx.y * M_TILE;
    const int kh    = h / (kHeads / kKvHeads); // 16 Q heads per KV head!
    const int warp  = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p0    = *a.d_pos;
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128) (qk_scale 3.87 already folded into Q!)

    float4 q[M_TILE], acc[M_TILE];
    float  mx[M_TILE], ls[M_TILE];
    int    qp[M_TILE]; // logical position of a row, -1: not served here
    int    last = -1;
    #pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        const int m = row0 + r;
        qp[r] = m < a.rows ? p0 + a.tree->depth[m] : -1;
        if (qp[r] >= kTcMinPos) qp[r] = -1;
        last   = max(last, qp[r]);
        q[r]   = qp[r] >= 0 ? reinterpret_cast<const float4*>(a.q + (size_t)m * kQDim + h * kHeadDim)[lane] : make_float4(0, 0, 0, 0);
        acc[r] = make_float4(0, 0, 0, 0);
        mx[r]  = -1e30f;
        ls[r]  = 0.0f;
    }
    if (last < 0) return;

    struct Kv { float4 k, v; };
    auto load = [&](int slot) {
        Kv e;
        if constexpr (FULL) {
            // 4 consecutive dims = one half-word of uint32[16] + the scale of their 32-dim group
            const GlFullKv::Side& kv = a.full.at(slot);
            const size_t at = (size_t)slot * kKvHeads + kh;
            const uint32_t kp = __ldg(kv.kq + at * 16 + (lane >> 1)) >> ((lane & 1) * 16);
            const uint32_t vp = __ldg(kv.vq + at * 16 + (lane >> 1)) >> ((lane & 1) * 16);
            const float ks = __half2float(__ldg(kv.ks + at * 4 + (lane >> 3))), vs = __half2float(__ldg(kv.vs + at * 4 + (lane >> 3)));
            auto dq = [](uint32_t w, float sc) {
                return make_float4((float)((int)(w & 15u) - 8) * sc,        (float)((int)((w >> 4) & 15u) - 8) * sc,
                                   (float)((int)((w >> 8) & 15u) - 8) * sc, (float)((int)((w >> 12) & 15u) - 8) * sc);
            };
            e.k = dq(kp, ks); e.v = dq(vp, vs);
        } else {
            const size_t at = ((size_t)(slot % kSwaRing) * kKvHeads + kh) * kHeadDim + lane * 4;
            e.k = gl_load_h4(a.swa_k + at); e.v = gl_load_h4(a.swa_v + at);
        }
        return e;
    };
    // Online softmax: one key for all rows at once, without branches, so that the rows' shuffles overlap. A row that skips the
    // key keeps its state bit for bit. The FMAs are spelled out: the rounding of every step is part of the result.
    auto visit = [&](const Kv (&e)[M_TILE], const bool (&use)[M_TILE]) {
        float s[M_TILE];
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r)
            s[r] = __fmaf_rn(q[r].w, e[r].k.w, __fmaf_rn(q[r].z, e[r].k.z, __fmaf_rn(q[r].x, e[r].k.x, __fmul_rn(q[r].y, e[r].k.y))));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float t[M_TILE];
            #pragma unroll
            for (int r = 0; r < M_TILE; ++r) t[r] = __shfl_xor_sync(0xffffffffu, s[r], o);
            #pragma unroll
            for (int r = 0; r < M_TILE; ++r) s[r] += t[r];
        }
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
            s[r] *= kScale;
            const bool  up = s[r] > mx[r];
            const float x  = expf(up ? mx[r] - s[r] : s[r] - mx[r]);
            const float f = use[r] && up ? x : 1.0f, w = use[r] ? (up ? 1.0f : x) : 0.0f;
            if (use[r] && up) mx[r] = s[r];
            ls[r]    = __fadd_rn(__fmul_rn(ls[r], f), w);
            acc[r].x = __fmaf_rn(w, e[r].v.x, __fmul_rn(acc[r].x, f)); acc[r].y = __fmaf_rn(w, e[r].v.y, __fmul_rn(acc[r].y, f));
            acc[r].z = __fmaf_rn(w, e[r].v.z, __fmul_rn(acc[r].z, f)); acc[r].w = __fmaf_rn(w, e[r].v.w, __fmul_rn(acc[r].w, f));
        }
    };

    // Start on a multiple of 64 so that a key's split and warp depend on nothing but its position (rows mask what they skip)
    constexpr int kStep = 8 * kAttnSplits;
    static_assert(kStep >= kTreeDepth); // the tail below is at most one key per warp
    int p = (FULL ? 0 : max(0, p0 - (kWindow - 1)) & ~(kStep - 1)) + split * 8 + warp;
    Kv   e[M_TILE], next;
    bool use[M_TILE];
    if (p < p0) next = load(p);
    for (; p < p0; p += kStep) { // committed keys, shared by all rows; the next one is always in flight
        const Kv cur = next;
        if (p + kStep < p0) next = load(p + kStep);
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) { e[r] = cur; use[r] = p < qp[r] && (FULL || p > qp[r] - kWindow); }
        visit(e, use);
    }
    if (p <= last) { // keys of this pass: position p belongs to a different node for every row
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) {
            use[r] = p <= qp[r];
            e[r]   = load(p0 + (use[r] ? a.tree->anc[row0 + r][p - p0] : 0));
        }
        visit(e, use);
    }

    __shared__ float  sm[8][M_TILE], sl[8][M_TILE];
    __shared__ float4 sa[8][32];
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < M_TILE; ++r) { sm[warp][r] = mx[r]; sl[warp][r] = ls[r]; }
    }
    __syncthreads();
    for (int r = 0; r < M_TILE; ++r) {
        if (qp[r] < 0) continue;
        sa[warp][lane] = acc[r];
        __syncthreads();
        if (warp == 0) {
            float m = -1e30f, l = 0.0f;
            float4 o = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w][r]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float f = (sl[w][r] > 0.0f) ? expf(sm[w][r] - m) : 0.0f;
                const float4 sv = sa[w][lane];
                l += f * sl[w][r];
                o.x += f * sv.x; o.y += f * sv.y; o.z += f * sv.z; o.w += f * sv.w;
            }
            // One lane's 4 dims of the split's sum; the splits this kernel does not have get weight 0.
            const size_t at = ((size_t)(row0 + r) * kHeads + h) * kTcSplits + split;
            reinterpret_cast<float4*>(a.part_o + at * kHeadDim)[lane] = o;
            if (lane == 0) { a.part_ml[at * 2] = m; a.part_ml[at * 2 + 1] = l; }
            else if (lane * kAttnSplits + split < kTcSplits) a.part_ml[(at + lane * kAttnSplits) * 2 + 1] = 0.0f;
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
    GlFullKv        full;
    float          *part_o;       // [rows, 32, splits, 128]
    float          *part_ml;      // [rows, 32, splits, 2]
    const int      *d_pos;
    const int      *valid_rows;   // wide prefill; nullptr: all rows
    const GlTree   *tree;         // decode
    int             rows, splits;
    int             min_pos;      // rows in front of this position belong to gl_attn_fp32_kernel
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

template <bool FULL, bool PRECISE = false, bool TREE = PRECISE>
__global__ __launch_bounds__(256, PRECISE ? 1 : 2)
void gl_attn_tc_kernel(GlAttnTc a) {
    constexpr bool Q8 = FULL && !PRECISE;                   // INT8 scores: Q4 keys are integers already
    constexpr int kParts = PRECISE ? 2 : 1, kGrp = PRECISE && FULL ? 4 : 1; // operand halves, separately scaled 32-dim groups
    constexpr int kAhead = PRECISE ? 2 : 1; // key tiles in flight
    const int kh = blockIdx.x & 1, row0 = (blockIdx.x >> 1) * 8, split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = lane >> 2, t4 = lane & 3;
    const int rows = a.valid_rows ? min(a.rows, *a.valid_rows) : a.rows;
    const int  row    = row0 + warp;
    const int  base   = *a.d_pos;
    if (row0 >= rows) return;
    // Decode: tiles that reach past `base` hold keys of this pass, and every path through the tree has its own version of
    // them. Rows whose path is a prefix of another row's path share that row's version: lead = deepest such row of the group.
    int qp, last;
    uint32_t leads = 0u; // rows of the group whose version is needed
    int my_lead = -1;
    if constexpr (TREE) {
        const GlTree& t = *a.tree;
        qp = row < rows ? base + t.depth[row] : -1;
        last = -1;
        #pragma unroll 1
        for (int r = row0; r < min(row0 + 8, rows); ++r) {
            const int d = t.depth[r];
            int lead = r;
            #pragma unroll 1
            for (int o = row0; o < min(row0 + 8, rows); ++o)
                if (t.depth[o] > t.depth[lead] && t.anc[o][d] == r) lead = o;
            leads |= 1u << (lead - row0);
            if (r == row) my_lead = lead;
            last = max(last, base + d);
        }
    } else {
        qp = base + row;
        last = base + min(row0 + 8, rows) - 1;
    }
    if (last < a.min_pos) return;
    const bool active = row < rows && qp >= a.min_pos;
    const int  first  = FULL ? 0 : max(0, base + (TREE ? 0 : row0) - (kWindow - 1));
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr float kLogP  = 6.931471805599453f;   // probabilities are scaled by 1024 to stay clear of FP16 subnormals

    __shared__ __align__(8) uint32_t sk[2][16 * kTcPad]; // [n-tile * 8 + k-tile][key & 7][t][2]
    __shared__ __align__(8) uint32_t sv[2][16 * kTcPad]; // [dim >> 3][dim & 7][t][2], two keys per word

    __shared__ __align__(16) float ssc[2][FULL ? 16 : 1][8]; // {ks[4], vs[4]} per key
    __shared__ float s_qs[Q8 ? 8 : 1][Q8 ? 8 : 1][4][2]; // Q8 scale per [warp][grp][g][r]: frees 8 regs/thread!
    __shared__ uint32_t s_leads;
    __shared__ int      s_lead[8];
    if constexpr (TREE) {
        if (threadIdx.x == 0) { s_leads = leads; }
        if (lane == 0 && warp < 8) s_lead[warp] = my_lead;
        __syncthreads();
    }

    uint32_t q[8][Q8 ? 2 : 4];                // Q8: q[group * 2 + {k 0-15, k 16-31}][{0, 1}]
    uint32_t ql[PRECISE ? 8 : 1][PRECISE ? 4 : 1];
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
                    if (t4 == 0) s_qs[warp][grp][g][r] = mx * (kScale / 127.0f);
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
    struct RawF { uint32_t kx, ky, vx, vy; };
    using RawT = std::conditional_t<FULL, RawF, Raw>;
    auto load = [&](int tile, int lead) -> RawT { // lead < 0: committed keys only
        int p = tile * 16 + ki;
        if constexpr (TREE) {
            if (lead >= 0 && p >= base) p = base + (p - base <= a.tree->depth[lead] ? a.tree->anc[lead][p - base] : 0); // else masked
        }
        if constexpr (FULL) {
            RawF r;
            const size_t at = (size_t)p * kKvHeads + kh;
            const GlFullKv::Side& kv = a.full.at(p);
            r.kx = gl_ldg_ef_u32(kv.kq + at * 16 + word);
            r.vx = gl_ldg_ef_u32(kv.vq + at * 16 + word);
            r.ky = __ldg(reinterpret_cast<const uint16_t*>(kv.ks) + at * 4 + (word >> 2));
            r.vy = __ldg(reinterpret_cast<const uint16_t*>(kv.vs) + at * 4 + (word >> 2));
            return r;
        } else {
            Raw r;
            const size_t at = ((size_t)(p % kSwaRing) * kKvHeads + kh) * kHeadDim + word * 8;
            r.k = __ldg(reinterpret_cast<const uint4*>(a.swa_k + at));
            r.v = __ldg(reinterpret_cast<const uint4*>(a.swa_v + at));
            return r;
        }
    };
    auto unpack = [&](uint32_t x, uint32_t y, uint32_t z, uint32_t w, uint32_t (&h)[4]) {
        if constexpr (FULL) {
            const uint16_t sb = (uint16_t)y;
            const float    sc = PRECISE ? 1.0f : __half2float(*reinterpret_cast<const half*>(&sb));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                h[j] = gl_h2((float)((int)((x >> (j * 8)) & 15u) - 8) * sc, (float)((int)((x >> (j * 8 + 4)) & 15u) - 8) * sc);
            }
        } else {
            h[0] = x; h[1] = y; h[2] = z; h[3] = w;
        }
    };
    auto park = [&](int buf, const RawT& r) {
        uint32_t h[4];
        if constexpr (FULL) {
            if ((word & 3) == 0) {
                const uint16_t ks = (uint16_t)r.ky, vs = (uint16_t)r.vy;
                ssc[buf][ki][word >> 2]       = __half2float(*reinterpret_cast<const half*>(&ks));
                ssc[buf][ki][(word >> 2) + 4] = __half2float(*reinterpret_cast<const half*>(&vs));
            }
        }
        if constexpr (Q8) {
            // INT8 B operand: [n-tile * 4 + group][key & 7][t][{k 4t, k 16 + 4t}]
            uint32_t* pk = sk[buf] + ((ki >> 3) * 4 + (word >> 2)) * kTcPad + (ki & 7) * 8 + (word & 1) * 4 + ((word >> 1) & 1);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t n = r.kx >> (j * 16); // 4 nibbles -> 4 signed bytes (value - 8)
                const uint32_t b = (n & 0xfu) | ((n & 0xf0u) << 4) | ((n & 0xf00u) << 8) | ((n & 0xf000u) << 12);
                pk[j * 2] = ((b | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
            }
        } else {
            if constexpr (FULL) unpack(r.kx, r.ky, 0u, 0u, h);
            else                unpack(r.k.x, r.k.y, r.k.z, r.k.w, h);
            uint32_t* pk = sk[buf] + ((ki >> 3) * 8 + (word >> 1)) * kTcPad + (ki & 7) * 8 + (word & 1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) pk[j * 2] = h[j];
        }
        if constexpr (FULL) unpack(r.vx, r.vy, 0u, 0u, h);
        else                unpack(r.v.x, r.v.y, r.v.z, r.v.w, h);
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

    auto consume = [&](int buf, int tile, bool check_mask) {
        float s[2][4] = {};
        const uint32_t* pk = sk[buf] + lane * 2;
        if constexpr (Q8) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float4 c0 = *reinterpret_cast<const float4*>(ssc[buf][n * 8 + t4 * 2]);
                const float4 c1 = *reinterpret_cast<const float4*>(ssc[buf][n * 8 + t4 * 2 + 1]);
                const float ks0[4] = {c0.x, c0.y, c0.z, c0.w}, ks1[4] = {c1.x, c1.y, c1.z, c1.w};
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint2 b = *reinterpret_cast<const uint2*>(pk + (n * 4 + g) * kTcPad);
                    int d[4] = {};
                    gl_mma_m16n8k32_s8(d, q[g * 2][0], q[g * 2][1], q[g * 2 + 1][0], q[g * 2 + 1][1], b.x, b.y);
                    const float qs0 = s_qs[warp][grp][g][0], qs1 = s_qs[warp][grp][g][1];
                    s[n][0] += (float)d[0] * qs0 * ks0[g]; s[n][1] += (float)d[1] * qs0 * ks1[g];
                    s[n][2] += (float)d[2] * qs1 * ks0[g]; s[n][3] += (float)d[3] * qs1 * ks1[g];
                }
            }
        } else {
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
        }
        if (check_mask) {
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
            uint32_t pa[kParts][4];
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
    };

    const int tile_end = last >> 4;
    int t0 = first >> 4;
    t0 += (split - t0 % a.splits + a.splits) % a.splits;
    int buf = 0;

    if constexpr (!PRECISE) {
        // Fast split loop: committed fully unmasked tiles run with zero TREE/mask overhead (bit-exact vs unified loop).
        const int full_start = FULL ? 0 : ((max(0, last - (kWindow - 1)) + 15) >> 4);
        const int comm_end   = (base >> 4) - 1;
        int tile = t0;
        if constexpr (!FULL) {
            while (tile < full_start && tile <= comm_end) {
                RawT r = load(tile, -1);
                park(buf, r);
                __syncthreads();
                if (active) consume(buf, tile, true);
                buf ^= 1;
                tile += a.splits;
            }
        }
        if (tile <= comm_end) {
            RawT cur = load(tile, -1);
            park(buf, cur);
            for (; tile <= comm_end; tile += a.splits, buf ^= 1) {
                const bool more = (tile + a.splits <= comm_end);
                RawT nxt;
                if (more) nxt = load(tile + a.splits, -1);
                __syncthreads();
                if (active) consume(buf, tile, false);
                if (more) park(buf ^ 1, nxt);
            }
        }
        for (; tile <= tile_end; tile += a.splits) {
            if constexpr (TREE) {
                for (uint32_t rest = s_leads; rest; rest &= (rest - 1u)) {
                    const int lead = row0 + __ffs(rest) - 1;
                    RawT r = load(tile, lead);
                    park(buf, r);
                    __syncthreads();
                    if (active && lead == s_lead[warp]) consume(buf, tile, true);
                    buf ^= 1;
                }
            } else {
                RawT r = load(tile, -1);
                park(buf, r);
                __syncthreads();
                if (active) consume(buf, tile, true);
                buf ^= 1;
            }
        }
    } else {
        struct Item { int tile, lead; };
        auto from_tile = [&](int t) -> Item {
            if constexpr (TREE) { if (t <= tile_end && t * 16 + 15 >= base) return {t, row0 + __ffs(s_leads) - 1}; }
            return {t, -1};
        };
        auto after = [&](const Item& i) -> Item {
            if constexpr (TREE) {
                if (i.lead >= 0) {
                    const uint32_t rest = s_leads & (0xfffffffeu << (i.lead - row0));
                    if (rest) return {i.tile, row0 + __ffs(rest) - 1};
                }
            }
            return from_tile(i.tile + a.splits);
        };
        Item item[kAhead + 1];
        RawT ahead[kAhead];
        item[0] = from_tile(t0);
        #pragma unroll
        for (int i = 0; i < kAhead; ++i) item[i + 1] = after(item[i]);
        #pragma unroll
        for (int i = 0; i < kAhead; ++i) if (item[i].tile <= tile_end) ahead[i] = load(item[i].tile, item[i].lead);
        if (item[0].tile <= tile_end) park(0, ahead[0]);
        for (; item[0].tile <= tile_end; buf ^= 1) {
            const int  tile = item[0].tile;
            const bool mine = active && (item[0].lead < 0 || !TREE || item[0].lead == s_lead[warp]), more = item[1].tile <= tile_end;
            #pragma unroll
            for (int i = 0; i + 1 < kAhead; ++i) ahead[i] = ahead[i + 1];
            if (item[kAhead].tile <= tile_end) ahead[kAhead - 1] = load(item[kAhead].tile, item[kAhead].lead);
            #pragma unroll
            for (int i = 0; i < kAhead; ++i) item[i] = item[i + 1];
            item[kAhead] = after(item[kAhead]);
            __syncthreads();
            if (mine) consume(buf, tile, true);
            if (more) park(buf ^ 1, ahead[0]);
        }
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

// =============================================================================
// 3. After a tree round: move the K/V of the accepted path from slots p0 + path[k] to p0 + k (path[k] >= k, ascending, and
//    one thread moves its bytes for all k in order, so nothing is overwritten before it is read).
//    Grid: kLayers, 128 threads.
// =============================================================================
struct GlCompact {
    half    *swa_k, *swa_v;           // [39, kSwaRing, 2, 128]
    GlFullKv full0, full1;            // global layers 0 and 1: the others follow at the same distance
};
__global__ void gl_kv_compact_kernel(GlCompact a, GlPath path, int p0) {
    const int l = blockIdx.x, t = threadIdx.x;
    if ((l & 3) != 3) {
        uint2* c = reinterpret_cast<uint2*>((t & 1 ? a.swa_v : a.swa_k) + (size_t)(l - (l >> 2)) * kSwaRing * kKvHeads * kHeadDim) + (t >> 1);
        constexpr size_t row = kKvHeads * kHeadDim / 4; // 64 x 8 bytes
        for (int k = 1; k < path.n; ++k)
            if (path.node[k] != k) c[(size_t)((p0 + k) % kSwaRing) * row] = c[(size_t)((p0 + path.node[k]) % kSwaRing) * row];
    } else if (t < 72) {
        auto word = [&](int pos) -> uint32_t* { // 32 nibble words + 4 x 2 scales, K then V
            const bool hot = pos < a.full0.dev;
            const GlFullKv::Side &s0 = hot ? a.full0.vram : a.full0.host, &s1 = hot ? a.full1.vram : a.full1.host;
            const ptrdiff_t fl = l >> 2;
            if (t < 64) {
                uint32_t* b = t & 1 ? s0.vq : s0.kq;
                return b + fl * (s1.kq - s0.kq) + (ptrdiff_t)pos * 32 + (t >> 1);
            }
            half* b = t & 1 ? s0.vs : s0.ks;
            return reinterpret_cast<uint32_t*>(b + fl * (s1.ks - s0.ks) + (ptrdiff_t)pos * 8) + ((t - 64) >> 1);
        };
        for (int k = 1; k < path.n; ++k)
            if (path.node[k] != k) *word(p0 + k) = *word(p0 + path.node[k]);
    }
}

// =============================================================================
// 4. Host part of one global layer, positions [dev, *d_pos), -> staging buffer. A kernel rather than a copy node: WDDM runs
//    copy nodes and kernels of a graph one after the other, while this leaves all but kStageBlocks CTA slots to the sliding
//    layers on the other branch. Grid: kStageBlocks, 256 threads.
// =============================================================================
constexpr int kStageBlocks = 8;
__global__ void gl_kv_stage_kernel(GlFullKv kv, const int *d_pos) {
    const int n = *d_pos - kv.dev;
    if (n <= 0) return;
    // 18 chunks of 16 bytes per position: 8 kq, 8 vq, 1 ks, 1 vs
    auto chunk = [&](const GlFullKv::Side& s, size_t i) -> uint4* {
        const size_t q = (size_t)n * 8, first = kv.dev;
        if (i < q)         return reinterpret_cast<uint4*>(s.kq + first * 32) + i;
        if (i < 2 * q)     return reinterpret_cast<uint4*>(s.vq + first * 32) + (i - q);
        if (i < 2 * q + n) return reinterpret_cast<uint4*>(s.ks + first * 8) + (i - 2 * q);
        return reinterpret_cast<uint4*>(s.vs + first * 8) + (i - 2 * q - n);
    };
    constexpr int kAhead = 4; // loads in flight per thread
    constexpr size_t kStride = (size_t)kStageBlocks * 256;
    const size_t end = (size_t)n * 18;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < end; i += kStride * kAhead) {
        uint4 v[kAhead];
        #pragma unroll
        for (int j = 0; j < kAhead; ++j) if (i + j * kStride < end) v[j] = *chunk(kv.host, i + j * kStride);
        #pragma unroll
        for (int j = 0; j < kAhead; ++j) if (i + j * kStride < end) *chunk(kv.stage, i + j * kStride) = v[j];
    }
}

} // namespace ember::glimmer
