#pragma once
// Ember Muse-Glimmer-1.5-30B EXL3 DFlash-2 Block-16 Speculative Drafter.
// Loads Honkware/Muse-Glimmer-1.5-30B-assistant-exl3-*bpw directly (~1.35 GiB VRAM + 206 MiB pinned host RAM):
//   - 5 sliding-window GQA layers (H=6656, I=19968, 32Q/8KV, head_dim=128, window=2048, theta=500000)
//   - EXL3 weights (fc, q/k/v/o, gate/up/down) run through Ember's zero-SMEM EXL3 Tensor Core MMA
//   - Dynamic 2-tap grouped convolutions (kernel_size=2, group_size=16) + rank-256 selector projection
//     are quantized on load from F16/BF16 to tiled INT8 (DfQ8) for 2x lower VRAM & 2x faster MMA
//   - Rank-256 predecessor & successor codebooks stay in CUDA-mapped pinned host RAM (206 MiB, 0 VRAM)
//   - Raw un-normed target embed_tokens + shared target lm_head (with output_multiplier + softcap)

#include "../exl3/exl3_format.hpp"
#include "glimmer_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::glimmer {

constexpr int   kDfB         = 16;
constexpr int   kDfLayers    = 5;
constexpr int   kDfH         = 6656;
constexpr int   kDfI         = 19968;
constexpr int   kDfHeads     = 32;
constexpr int   kDfKv        = 8;
constexpr int   kDfD         = 128;
constexpr int   kDfQDim      = kDfHeads * kDfD; // 4096
constexpr int   kDfKvDim     = kDfKv * kDfD;    // 1024
constexpr int   kDfTapDim    = 5 * kDfH;        // 33280
constexpr int   kDfGroups    = kDfH / 16;       // 416
constexpr int   kDfCoef      = 4 * kDfGroups;   // 1664
constexpr int   kDfRing      = 4096;
constexpr int   kDfRingMask  = kDfRing - 1;
constexpr int   kDfWindow    = 2048;
constexpr int   kDfRank      = 256;
constexpr int   kDfTop       = 16;
constexpr int   kDfMask      = 201818;
constexpr int   kDfAttnSplit = 4;
constexpr float kDfEps       = 1e-5f;
constexpr float kDfTheta     = 500000.0f;

// Tiled per-row INT8 matrix for the small F16/BF16 conv & selector projections
struct DfQ8 {
    const int8_t* w  = nullptr;
    const float*  sc = nullptr;
    int           N  = 0;
    int           K  = 0;
};

__device__ __forceinline__ uint32_t gl_df_i8x2_half2(uint32_t v) {
    const half2 h = __floats2half2_rn((float)(int8_t)(v & 255u), (float)(int8_t)((v >> 8) & 255u));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// y[rows, N] = W_q8[N, K] @ x[rows, K] (rows rounded to multiple of 8). Grid: dim3(N/16, rows/8), 256 threads.
__global__ void gl_df_q8_mma_kernel(DfQ8 W, const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int tiles = W.K >> 4;
    const int per   = (tiles + 7) / 8;
    const int t0    = warp * per;
    const int t1    = min(t0 + per, tiles);
    const uint2* w  = reinterpret_cast<const uint2*>(W.w + ((size_t)blockIdx.x * tiles + t0) * 256) + lane;
    const float* xr = x + (size_t)(blockIdx.y * 8 + group) * W.K + t0 * 16 + tid4 * 2;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int t = t0; t < t1; ++t, w += 32, xr += 16) {
        const uint2 v = __ldg(w);
        const half2 h0 = __floats2half2_rn(xr[0], xr[1]);
        const half2 h1 = __floats2half2_rn(xr[8], xr[9]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&h0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&h1);
        gl_mma_m16n8k16_f16(d0, d1, d2, d3,
                            gl_df_i8x2_half2(v.x), gl_df_i8x2_half2(v.x >> 16),
                            gl_df_i8x2_half2(v.y), gl_df_i8x2_half2(v.y >> 16), b0, b1);
    }
    __shared__ float4 part[8][32];
    part[warp][lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();
    if (warp == 0) {
        float4 a = part[0][lane];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            const float4 b = part[i][lane];
            a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        }
        const int r0 = blockIdx.x * 16 + group, r1 = r0 + 8;
        const int m  = blockIdx.y * 8 + tid4 * 2;
        const float s0 = W.sc[r0], s1 = W.sc[r1];
        y[(size_t)m       * W.N + r0] = a.x * s0;
        y[(size_t)(m + 1) * W.N + r0] = a.y * s0;
        y[(size_t)m       * W.N + r1] = a.z * s1;
        y[(size_t)(m + 1) * W.N + r1] = a.w * s1;
    }
}

// Standard RMSNorm (w, NO +1) for DFlash2 rows. Grid: rows, 256 threads (26 elems/thread = 6656 exact!).
__global__ void gl_df_norm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    const int* __restrict__ valid_rows) {
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (valid_rows && r >= *valid_rows) return;
    const float* xr = x + (size_t)r * kDfH;
    float* yr       = y + (size_t)r * kDfH;
    float v[26], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int c = i * 256 + tid;
        v[i] = xr[c];
        ss += v[i] * v[i];
    }
    ss = gl_wsum(ss);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) tot += sw[wi];
    const float s = rsqrtf(tot * (1.0f / (float)kDfH) + kDfEps);
    #pragma unroll
    for (int i = 0; i < 26; ++i) {
        const int c = i * 256 + tid;
        yr[c] = v[i] * s * w[c];
    }
}

// Raw un-normed target embedding lookup for anchor (row 0) + mask token (rows 1..15).
// Matches MuseGlimmerTextNormedEmbedding comment: DFlash embeds WITHOUT weightless embed_norm!
// Grid: dim3(26, kDfB), 256 threads.
__global__ void gl_df_embed_kernel(
    const uint16_t* __restrict__ embd_mapped, const int32_t* __restrict__ anchor, float* __restrict__ h) {
    const int c  = blockIdx.x * 256 + threadIdx.x;
    const int r  = blockIdx.y;
    const int id = r ? kDfMask : *anchor;
    h[(size_t)r * kDfH + c] = gl_bf16(embd_mapped[(size_t)id * kDfH + c]);
}

// Dynamic 2-tap grouped conv (kernel=2, group=16). side 0 writes y, side 1 adds to residual y.
// Grid: dim3(26, kDfB), 256 threads.
__global__ void gl_df_conv_kernel(
    const float* __restrict__ x, const float* __restrict__ coef,
    const float* __restrict__ base, float* __restrict__ y, int side) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    const int g = c >> 4;
    const float* b = base + (size_t)side * 2 * kDfH;
    const float* d = coef + (size_t)r * kDfCoef + side * 2 * kDfGroups;
    float v = (b[c] + d[g]) * x[(size_t)r * kDfH + c];
    if (r > 0) v += (b[kDfH + c] + d[kDfGroups + g]) * x[(size_t)(r - 1) * kDfH + c];
    if (side) y[(size_t)r * kDfH + c] += v;
    else      y[(size_t)r * kDfH + c]  = v;
}

__device__ __forceinline__ void gl_df_norm_rope(
    const float* __restrict__ x, const float* __restrict__ w, int pos, int i, float& a, float& b) {
    a = x[i]; b = x[i + 64];
    float ss = a * a + b * b;
    __shared__ float part[2];
    ss = gl_wsum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float s = rsqrtf((part[0] + part[1]) * (1.0f / (float)kDfD) + kDfEps);
    const float u = a * s * w[i], v = b * s * w[i + 64];
    float sn, cs;
    sincosf((float)pos * powf(kDfTheta, -(float)i / 64.0f), &sn, &cs);
    a = u * cs - v * sn;
    b = v * cs + u * sn;
}

// In-place Q norm + RoPE for block rows 0..15. Grid: dim3(kDfHeads, kDfB), 64 threads.
__global__ void gl_df_rope_q_kernel(float* __restrict__ q, const float* __restrict__ qn, const int32_t* __restrict__ d_pos) {
    const int i = threadIdx.x, r = blockIdx.y;
    float* qp = q + (size_t)r * kDfQDim + blockIdx.x * kDfD;
    float a, b;
    gl_df_norm_rope(qp, qn, *d_pos + r, i, a, b);
    qp[i] = a; qp[i + 64] = b;
}

// K norm + RoPE and K/V store into FP16 ring [4096, 8, 128]. Grid: dim3(kDfKv, rows), 64 threads.
__global__ void gl_df_store_kv_kernel(
    const float* __restrict__ k_buf, const float* __restrict__ v_buf,
    const float* __restrict__ kn, half* __restrict__ kc, half* __restrict__ vc,
    const int32_t* __restrict__ d_pos, const int* __restrict__ valid_rows) {
    const int i = threadIdx.x, r = blockIdx.y, h = blockIdx.x;
    if (valid_rows && r >= *valid_rows) return;
    const int pos = *d_pos + r;
    const float* kp = k_buf + (size_t)r * kDfKvDim + h * kDfD;
    const float* vp = v_buf + (size_t)r * kDfKvDim + h * kDfD;
    float a, b;
    gl_df_norm_rope(kp, kn, pos, i, a, b);
    const size_t at = ((size_t)(pos & kDfRingMask) * kDfKv + h) * kDfD;
    kc[at + i]      = __float2half_rn(a);
    kc[at + i + 64] = __float2half_rn(b);
    vc[at + i]      = __float2half_rn(vp[i]);
    vc[at + i + 64] = __float2half_rn(vp[i + 64]);
}

// Sliding-window attention for 8 block rows at a time (called twice for B=16: row_off=0 and row_off=8)
// to maintain high SM occupancy. Supports both non-causal (bidirectional block, default) and causal.
// Grid: kDfHeads * kDfAttnSplit = 128 blocks, 256 threads.
__global__ void gl_df_attn8_kernel(
    const float* __restrict__   q,
    const half* __restrict__    kc,
    const half* __restrict__    vc,
    float* __restrict__         part_o,
    float* __restrict__         part_ml,
    const int32_t* __restrict__ d_pos,
    const int32_t* __restrict__ d_min_pos,
    int                         row_off,
    bool                        is_causal) {
    const int split = blockIdx.x % kDfAttnSplit;
    const int h     = blockIdx.x / kDfAttnSplit;
    const int kh    = h / (kDfHeads / kDfKv);
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;

    const int pos  = *d_pos;
    const int last = pos + kDfB - 1;
    const int lo   = max(max(*d_min_pos, pos - (kDfWindow - 1)), 0);
    constexpr float kScale = 0.08838834764831845f;

    float4 qr[8], acc[8];
    float  mx[8], ls[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        qr[r]  = reinterpret_cast<const float4*>(q + (size_t)(row_off + r) * kDfQDim + h * kDfD)[lane];
        acc[r] = make_float4(0, 0, 0, 0);
        mx[r]  = -1e30f;
        ls[r]  = 0.0f;
    }

    for (int p = lo + split * 8 + warp; p <= last; p += 8 * kDfAttnSplit) {
        const size_t at = ((size_t)(p & kDfRingMask) * kDfKv + kh) * kDfD;
        const uint2 kw = reinterpret_cast<const uint2*>(kc + at)[lane];
        const uint2 vw = reinterpret_cast<const uint2*>(vc + at)[lane];
        const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kw.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kw.y));
        const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vw.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(&vw.y));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int qp = pos + row_off + r;
            if (is_causal && p > qp) continue;
            if (p <= qp - kDfWindow) continue;
            const float s = gl_wsum(qr[r].x * k0.x + qr[r].y * k0.y + qr[r].z * k1.x + qr[r].w * k1.y) * kScale;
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

    __shared__ float  sm[8][8], sl[8][8];
    __shared__ float4 sa[8][32];
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) { sm[warp][r] = mx[r]; sl[warp][r] = ls[r]; }
    }
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        sa[warp][lane] = acc[r];
        __syncthreads();
        if (warp == 0) {
            float m = -1e30f, l = 0.0f;
            float4 a = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int w = 0; w < 8; ++w) if (sl[w][r] > 0.0f) m = fmaxf(m, sm[w][r]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (sl[w][r] > 0.0f) {
                    const float f = expf(sm[w][r] - m);
                    const float4 sv = sa[w][lane];
                    l += f * sl[w][r];
                    a.x += f * sv.x; a.y += f * sv.y; a.z += f * sv.z; a.w += f * sv.w;
                }
            }
            const size_t at = ((size_t)(row_off + r) * kDfHeads + h) * kDfAttnSplit + split;
            reinterpret_cast<float4*>(part_o + at * kDfD)[lane] = a;
            if (lane == 0) { part_ml[at * 2] = m; part_ml[at * 2 + 1] = l; }
        }
        __syncthreads();
    }
}

// Grid: dim3(kDfHeads, kDfB), 128 threads.
__global__ void gl_df_attn_reduce_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, float* __restrict__ y) {
    const size_t at = ((size_t)blockIdx.y * kDfHeads + blockIdx.x) * kDfAttnSplit;
    float m = -1e30f, l = 0.0f, a = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDfAttnSplit; ++s) {
        if (part_ml[(at + s) * 2 + 1] > 0.0f) m = fmaxf(m, part_ml[(at + s) * 2]);
    }
    #pragma unroll
    for (int s = 0; s < kDfAttnSplit; ++s) {
        const float ls = part_ml[(at + s) * 2 + 1];
        if (ls > 0.0f) {
            const float f = expf(part_ml[(at + s) * 2] - m);
            l += f * ls;
            a += f * part_o[(at + s) * kDfD + threadIdx.x];
        }
    }
    y[((size_t)blockIdx.y * kDfHeads + blockIdx.x) * kDfD + threadIdx.x] = (l > 0.0f) ? (a / l) : 0.0f;
}

// Greedy walk over top-16 candidates of slots 1..15 using rank-256 host-mapped codebooks.
// cand/val come from gl_topk_merge_kernel (stride kTopKMax=64 per row, top-16 in slots 0..15).
// Grid: 1, 512 threads (16 warps = 16 candidates evaluated in parallel!).
__global__ void gl_df_select_kernel(
    const int32_t* __restrict__  cand,
    const float* __restrict__    val,
    const float* __restrict__    hproj,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    int32_t* __restrict__        toks,
    float* __restrict__          prob,
    bool                         softcap_post) {
    __shared__ float key[kDfRank], score[kDfTop];
    __shared__ int32_t prev;
    const int c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) prev = toks[0];
    __syncthreads();
    for (int s = 1; s < kDfB; ++s) {
        if (threadIdx.x < kDfRank) {
            key[threadIdx.x] = gl_bf16(pred[(size_t)prev * kDfRank + threadIdx.x]) *
                               hproj[(size_t)s * kDfRank + threadIdx.x];
        }
        const int32_t cid = cand[s * kTopKMax + c];
        const uint4 w = reinterpret_cast<const uint4*>(succ + (size_t)cid * kDfRank)[lane];
        __syncthreads();
        const uint32_t* wp = &w.x;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot += gl_bf16((uint16_t)(wp[i] & 0xFFFFu)) * key[lane * 8 + 2 * i] +
                   gl_bf16((uint16_t)(wp[i] >> 16))     * key[lane * 8 + 2 * i + 1];
        }
        dot = gl_wsum(dot);
        if (lane == 0) {
            float sc = val[s * kTopKMax + c] + dot;
            if (softcap_post) sc = kSoftcap * tanhf(sc / kSoftcap);
            score[c] = sc;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 0;
            for (int i = 1; i < kDfTop; ++i) if (score[i] > score[b]) b = i;
            float sum = 0.0f;
            for (int i = 0; i < kDfTop; ++i) sum += expf(score[i] - score[b]);
            prev = cand[s * kTopKMax + b];
            toks[s] = prev;
            prob[s] = 1.0f / sum;
        }
        __syncthreads();
    }
}

struct GlimmerDFlash2 {
    struct Layer {
        Exl3Linear q, k, v, o, gate, up, down;
        DfQ8 acoef, mcoef;
        float *n1 = nullptr, *n2 = nullptr, *qn = nullptr, *kn = nullptr;
        float *abase = nullptr, *mbase = nullptr;
        half  *kc = nullptr, *vc = nullptr;
    } L[kDfLayers];

    Exl3Linear fc;
    DfQ8 hp;
    float *hidden_norm = nullptr, *norm = nullptr;

    void*  exl3_arena       = nullptr;
    size_t exl3_arena_bytes = 0;
    std::vector<void*> aux_allocs;

    uint16_t *h_pred = nullptr, *h_succ = nullptr;
    const uint16_t *d_pred = nullptr, *d_succ = nullptr;

    // Scratch buffers (all sized for kDfB = 16 rows)
    float *h = nullptr, *x = nullptr, *x2 = nullptr, *coef = nullptr;
    float *q = nullptr, *k_buf = nullptr, *v_buf = nullptr;
    float *g_buf = nullptr, *u_buf = nullptr;
    float *po = nullptr, *pml = nullptr, *hproj = nullptr, *prob = nullptr;
    float *ctx = nullptr;
    half  *x_rot = nullptr; // sized max(kDfTapDim, kDfI) * kDfB = 16 * 33280 * 2 = 1.07 MiB
    // Notice 16 * 33280 = 5 * (16 * 6656), so x_rot can hold up to 5 concurrent [16, 6656] rotated views!
    int32_t *d_min = nullptr;

    int  min_pos      = 0;
    bool is_causal    = false;
    bool softcap_post = true;
    bool ready        = false;
    size_t vram       = 0;

    template <typename T> bool dev_alloc(T*& p, size_t n) {
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return false;
        cudaMemset(p, 0, n * sizeof(T));
        aux_allocs.push_back(p);
        vram += n * sizeof(T);
        return true;
    }

    void free_all() {
        if (exl3_arena) { cudaFree(exl3_arena); exl3_arena = nullptr; }
        for (void* p : aux_allocs) cudaFree(p);
        aux_allocs.clear();
        if (h_pred) { cudaFreeHost(h_pred); h_pred = nullptr; d_pred = nullptr; }
        if (h_succ) { cudaFreeHost(h_succ); h_succ = nullptr; d_succ = nullptr; }
        ready = false;
        vram = 0;
    }

    bool load(const std::string& path_or_dir) {
        using namespace ember::exl3;
        const char* c_env = std::getenv("EMBER_DFLASH2_CAUSAL");
        is_causal = (c_env && c_env[0] == '1');
        const char* sp_env = std::getenv("EMBER_DFLASH2_SOFTCAP_POST");
        softcap_post = !(sp_env && sp_env[0] == '0'); // default true for Muse-Glimmer-1.5!

        std::string sf_path = path_or_dir;
        if (std::filesystem::is_directory(path_or_dir)) {
            if (std::filesystem::exists(path_or_dir + "/model.safetensors"))
                sf_path = path_or_dir + "/model.safetensors";
            else {
                for (const auto& de : std::filesystem::directory_iterator(path_or_dir)) {
                    const std::string fn = de.path().filename().string();
                    if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
                        sf_path = de.path().string();
                        break;
                    }
                }
            }
        }
        if (!std::filesystem::exists(sf_path)) {
            std::fprintf(stderr, "[glimmer-df2] file not found: %s\n", sf_path.c_str());
            return false;
        }

        SafetensorsFile sf = parse_safetensors_header(sf_path);
        if (sf.tensors.find("fc.trellis") == sf.tensors.end()) {
            std::fprintf(stderr, "[glimmer-df2] expected EXL3 assistant checkpoint (fc.trellis missing in %s)\n", sf_path.c_str());
            return false;
        }

        std::ifstream f(sf_path, std::ios::binary);
        if (!f) return false;

        auto align256 = [](size_t n) -> size_t { return (n + 255ull) & ~255ull; };

        // 1. Allocate single contiguous VRAM arena for all EXL3 tensors (.trellis, .suh, .svh)
        struct ExlItem { std::string name; uint64_t off, bytes; size_t dst; std::vector<int64_t> shape; };
        std::vector<ExlItem> exl_items;
        size_t cursor = 0;
        for (const auto& kv : sf.tensors) {
            const auto& k = kv.first;
            const auto& e = kv.second;
            if ((k.size() >= 8 && k.substr(k.size() - 8) == ".trellis") ||
                (k.size() >= 4 && (k.substr(k.size() - 4) == ".suh" || k.substr(k.size() - 4) == ".svh"))) {
                const uint64_t sz = e.offset_end - e.offset_begin;
                exl_items.push_back({k, e.file_data_base + e.offset_begin, sz, cursor, e.shape});
                cursor = align256(cursor + sz);
            }
        }
        exl3_arena_bytes = cursor;
        if (cudaMalloc(&exl3_arena, exl3_arena_bytes) != cudaSuccess) {
            std::fprintf(stderr, "[glimmer-df2] cudaMalloc(%.2f GiB EXL3 arena) failed\n", exl3_arena_bytes / (double)(1ULL << 30));
            return false;
        }
        vram += exl3_arena_bytes;
        std::sort(exl_items.begin(), exl_items.end(), [](const ExlItem& a, const ExlItem& b) { return a.off < b.off; });
        std::unordered_map<std::string, std::pair<void*, std::vector<int64_t>>> exl_map;
        std::vector<uint8_t> stage;
        for (const auto& it : exl_items) {
            stage.resize(it.bytes);
            f.seekg((std::streamoff)it.off, std::ios::beg);
            f.read(reinterpret_cast<char*>(stage.data()), (std::streamsize)it.bytes);
            uint8_t* dst = static_cast<uint8_t*>(exl3_arena) + it.dst;
            cudaMemcpy(dst, stage.data(), it.bytes, cudaMemcpyHostToDevice);
            exl_map[it.name] = {dst, it.shape};
        }

        auto bind_exl3 = [&](Exl3Linear& lin, const std::string& pfx) -> bool {
            auto it_t = exl_map.find(pfx + ".trellis");
            auto it_u = exl_map.find(pfx + ".suh");
            auto it_v = exl_map.find(pfx + ".svh");
            if (it_t == exl_map.end() || it_u == exl_map.end() || it_v == exl_map.end()) {
                std::fprintf(stderr, "[glimmer-df2] missing EXL3 %s\n", pfx.c_str());
                return false;
            }
            lin.trellis = static_cast<const uint32_t*>(it_t->second.first);
            lin.suh     = static_cast<const half*>(it_u->second.first);
            lin.svh     = static_cast<const half*>(it_v->second.first);
            lin.w16     = (int)it_t->second.second.back();
            return true;
        };

        auto read_f32_vec = [&](const std::string& name, std::vector<float>& out_f) -> bool {
            auto it = sf.tensors.find(name);
            if (it == sf.tensors.end()) {
                std::fprintf(stderr, "[glimmer-df2] missing tensor %s\n", name.c_str());
                return false;
            }
            const auto& e = it->second;
            const uint64_t nb = e.offset_end - e.offset_begin;
            std::vector<uint16_t> raw(nb / 2);
            f.seekg((std::streamoff)(e.file_data_base + e.offset_begin), std::ios::beg);
            f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)nb);
            out_f.resize(raw.size());
            if (e.dtype == "F16") {
                for (size_t i = 0; i < raw.size(); ++i) out_f[i] = fp16_bits_to_f32(raw[i]);
            } else {
                for (size_t i = 0; i < raw.size(); ++i) {
                    const uint32_t u = (uint32_t)raw[i] << 16;
                    std::memcpy(&out_f[i], &u, 4);
                }
            }
            return true;
        };

        auto load_vec = [&](float*& p, const std::string& name, size_t elems) -> bool {
            std::vector<float> v;
            if (!read_f32_vec(name, v) || v.size() != elems) return false;
            return dev_alloc(p, elems) && cudaMemcpy(p, v.data(), elems * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        };

        auto load_q8 = [&](DfQ8& q, const std::string& name, int N, int K) -> bool {
            std::vector<float> r;
            if (!read_f32_vec(name, r) || r.size() != (size_t)N * K) return false;
            const int tk = K / 16;
            std::vector<int8_t> w(r.size());
            std::vector<float> sc(N);
            for (int n = 0; n < N; ++n) {
                float mx = 1e-9f;
                for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(r[(size_t)n * K + k]));
                sc[n] = mx / 127.0f;
                const int half_row = (n & 15) >> 3, group = n & 7;
                for (int k = 0; k < K; ++k) {
                    const int c = k & 15, lane = group * 4 + ((c & 7) >> 1);
                    const int slot = ((c >> 3) * 2 + half_row) * 2 + (c & 1);
                    w[((size_t)(n >> 4) * tk + (k >> 4)) * 256 + lane * 8 + slot] =
                        (int8_t)std::lrintf(r[(size_t)n * K + k] / sc[n]);
                }
            }
            int8_t* dw = nullptr; float* ds = nullptr;
            if (!dev_alloc(dw, w.size()) || !dev_alloc(ds, N)) return false;
            cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(ds, sc.data(), N * 4, cudaMemcpyHostToDevice);
            q.w = dw; q.sc = ds; q.N = N; q.K = K;
            return true;
        };

        auto load_host_codebook = [&](uint16_t*& hp_ptr, const uint16_t*& dp_ptr, const std::string& name) -> bool {
            auto it = sf.tensors.find(name);
            if (it == sf.tensors.end()) return false;
            const auto& e = it->second;
            const size_t expected = (size_t)kVocab * kDfRank * 2;
            if (e.offset_end - e.offset_begin != expected) return false;
            if (cudaHostAlloc((void**)&hp_ptr, expected, cudaHostAllocMapped) != cudaSuccess) return false;
            f.seekg((std::streamoff)(e.file_data_base + e.offset_begin), std::ios::beg);
            f.read(reinterpret_cast<char*>(hp_ptr), (std::streamsize)expected);
            void* devp = nullptr;
            cudaHostGetDevicePointer(&devp, hp_ptr, 0);
            dp_ptr = static_cast<const uint16_t*>(devp);
            return true;
        };

        if (!bind_exl3(fc, "fc") ||
            !load_vec(hidden_norm, "hidden_norm.weight", kDfH) ||
            !load_vec(norm, "norm.weight", kDfH) ||
            !load_q8(hp, "candidate_selector.hidden_projection.weight", kDfRank, kDfH) ||
            !load_host_codebook(h_pred, d_pred, "candidate_selector.predecessor_codebook") ||
            !load_host_codebook(h_succ, d_succ, "candidate_selector.successor_codebook")) {
            free_all();
            return false;
        }

        for (int i = 0; i < kDfLayers; ++i) {
            const std::string p = "layers." + std::to_string(i) + ".";
            const std::string a = p + "self_attn.", m = p + "mlp.";
            Layer& l = L[i];
            if (!bind_exl3(l.q, a + "q_proj") || !bind_exl3(l.k, a + "k_proj") ||
                !bind_exl3(l.v, a + "v_proj") || !bind_exl3(l.o, a + "o_proj") ||
                !bind_exl3(l.gate, m + "gate_proj") || !bind_exl3(l.up, m + "up_proj") ||
                !bind_exl3(l.down, m + "down_proj") ||
                !load_q8(l.acoef, p + "attention_conv.kernel_projection.weight", kDfCoef, kDfH) ||
                !load_q8(l.mcoef, p + "mlp_conv.kernel_projection.weight", kDfCoef, kDfH) ||
                !load_vec(l.abase, p + "attention_conv.base_kernel", 4 * kDfH) ||
                !load_vec(l.mbase, p + "mlp_conv.base_kernel", 4 * kDfH) ||
                !load_vec(l.n1, p + "input_layernorm.weight", kDfH) ||
                !load_vec(l.n2, p + "post_attention_layernorm.weight", kDfH) ||
                !load_vec(l.qn, a + "q_norm.weight", kDfD) ||
                !load_vec(l.kn, a + "k_norm.weight", kDfD) ||
                !dev_alloc(l.kc, (size_t)kDfRing * kDfKvDim) ||
                !dev_alloc(l.vc, (size_t)kDfRing * kDfKvDim)) {
                free_all();
                return false;
            }
        }

        const size_t B = kDfB;
        ready = dev_alloc(h, B * kDfH) && dev_alloc(x, B * kDfH) && dev_alloc(x2, B * kDfH) &&
                dev_alloc(coef, B * kDfCoef) && dev_alloc(q, B * kDfQDim) &&
                dev_alloc(k_buf, B * kDfKvDim) && dev_alloc(v_buf, B * kDfKvDim) &&
                dev_alloc(g_buf, B * kDfI) && dev_alloc(u_buf, B * kDfI) &&
                dev_alloc(po, B * kDfHeads * kDfAttnSplit * kDfD) &&
                dev_alloc(pml, B * kDfHeads * kDfAttnSplit * 2) &&
                dev_alloc(hproj, B * kDfRank) && dev_alloc(prob, B) &&
                dev_alloc(ctx, B * kDfH) && dev_alloc(x_rot, B * kDfTapDim) &&
                dev_alloc(d_min, 1);

        std::fprintf(stderr,
                     "[glimmer-df2] %s: %.2f GiB VRAM (EXL3=%.2f GiB + conv/KV/scratch=%.2f GiB) + 197 MiB host codebooks (causal=%d softcap_post=%d)\n",
                     ready ? "READY" : "FAILED",
                     vram / (double)(1ULL << 30),
                     exl3_arena_bytes / (double)(1ULL << 30),
                     (vram - exl3_arena_bytes) / (double)(1ULL << 30),
                     (int)is_causal, (int)softcap_post);
        return ready;
    }

    template <int M>
    void exl3_mul(cudaStream_t st, const Exl3Linear& W, const float* in, float* out, int K, int N, const int* d_valid = nullptr) {
        gl_exl3_rot_in_f16_kernel<<<dim3(K / 128, M), 32, 0, st>>>(in, W.suh, x_rot, K, d_valid);
        launch_gl_exl3_mma<M>(st, W, x_rot, out, K, N, 1, d_valid);
    }

    void q8_mul(cudaStream_t st, const DfQ8& W, const float* in, float* out, int rows = kDfB) {
        gl_df_q8_mma_kernel<<<dim3(W.N / 16, (rows + 7) / 8), 256, 0, st>>>(W, in, out);
    }

    // Inject up to kDfB=16 committed context tokens from target taps [rows, 5 * 6656] into all 5 layers' KV rings.
    template <int M>
    void record_context(cudaStream_t st, const float* taps, const int32_t* d_pos, const int* valid_rows = nullptr) {
        exl3_mul<M>(st, fc, taps, ctx, kDfTapDim, kDfH, valid_rows);
        gl_df_norm_kernel<<<M, 256, 0, st>>>(ctx, hidden_norm, ctx, valid_rows);
        half* xr0 = x_rot;
        half* xr1 = x_rot + (size_t)M * kDfH;
        float* part = reinterpret_cast<float*>(x_rot + (size_t)2 * M * kDfH); // k/v split-K partials [4, M, 1024]
        for (int i = 0; i < kDfLayers; ++i) {
            gl_pair_rot_in_f16_kernel<<<dim3(kDfH / 128, M), 32, 0, st>>>(
                ctx, L[i].k.suh, L[i].v.suh, xr0, xr1, kDfH, valid_rows);
            launch_gl_exl3_mma<M>(st, L[i].k, xr0, k_buf, kDfH, kDfKvDim, 4, valid_rows, part);
            launch_gl_exl3_mma<M>(st, L[i].v, xr1, v_buf, kDfH, kDfKvDim, 4, valid_rows, part);
            gl_df_store_kv_kernel<<<dim3(kDfKv, M), 64, 0, st>>>(k_buf, v_buf, L[i].kn, L[i].kc, L[i].vc, d_pos, valid_rows);
        }
    }

    // Run 5-layer block-16 diffusion forward; leaves final normed hidden rows [16, 6656] in x and selector hproj [16, 256].
    void record_block(cudaStream_t st, const uint16_t* embd_mapped, const int32_t* toks, const int32_t* d_pos) {
        constexpr int B = kDfB;
        gl_df_embed_kernel<<<dim3(kDfH / 256, B), 256, 0, st>>>(embd_mapped, toks, h);
        for (int i = 0; i < kDfLayers; ++i) {
            const Layer& l = L[i];
            gl_df_norm_kernel<<<B, 256, 0, st>>>(h, l.n1, x, nullptr);
            q8_mul(st, l.acoef, x, coef, B);
            gl_df_conv_kernel<<<dim3(kDfH / 256, B), 256, 0, st>>>(x, coef, l.abase, x2, 0);

            half* xr0 = x_rot;
            half* xr1 = x_rot + (size_t)B * kDfH;
            half* xr2 = x_rot + (size_t)2 * B * kDfH;
            float* part = reinterpret_cast<float*>(x_rot + (size_t)3 * B * kDfH); // k/v split-K partials [4, B, 1024]
            gl_triple_rot_in_f16_kernel<<<dim3(kDfH / 128, B), 32, 0, st>>>(
                x2, l.q.suh, l.k.suh, l.v.suh, xr0, xr1, xr2, kDfH, nullptr);
            launch_gl_exl3_mma<B>(st, l.q, xr0, q,     kDfH, kDfQDim,  1, nullptr);
            launch_gl_exl3_mma<B>(st, l.k, xr1, k_buf, kDfH, kDfKvDim, 4, nullptr, part);
            launch_gl_exl3_mma<B>(st, l.v, xr2, v_buf, kDfH, kDfKvDim, 4, nullptr, part);

            gl_df_rope_q_kernel<<<dim3(kDfHeads, B), 64, 0, st>>>(q, l.qn, d_pos);
            gl_df_store_kv_kernel<<<dim3(kDfKv, B), 64, 0, st>>>(k_buf, v_buf, l.kn, l.kc, l.vc, d_pos, nullptr);

            gl_df_attn8_kernel<<<kDfHeads * kDfAttnSplit, 256, 0, st>>>(q, l.kc, l.vc, po, pml, d_pos, d_min, 0, is_causal);
            gl_df_attn8_kernel<<<kDfHeads * kDfAttnSplit, 256, 0, st>>>(q, l.kc, l.vc, po, pml, d_pos, d_min, 8, is_causal);
            gl_df_attn_reduce_kernel<<<dim3(kDfHeads, B), 128, 0, st>>>(po, pml, x2);

            exl3_mul<B>(st, l.o, x2, x, kDfQDim, kDfH);
            gl_df_conv_kernel<<<dim3(kDfH / 256, B), 256, 0, st>>>(x, coef, l.abase, h, 1);

            gl_df_norm_kernel<<<B, 256, 0, st>>>(h, l.n2, x, nullptr);
            q8_mul(st, l.mcoef, x, coef, B);
            gl_df_conv_kernel<<<dim3(kDfH / 256, B), 256, 0, st>>>(x, coef, l.mbase, x2, 0);

            gl_pair_rot_in_f16_kernel<<<dim3(kDfH / 128, B), 32, 0, st>>>(
                x2, l.gate.suh, l.up.suh, xr0, xr1, kDfH, nullptr);
            launch_gl_exl3_mma<B>(st, l.gate, xr0, g_buf, kDfH, kDfI, 1, nullptr);
            launch_gl_exl3_mma<B>(st, l.up,   xr1, u_buf, kDfH, kDfI, 1, nullptr);
            gl_swiglu_rot_in_f16_kernel<<<dim3(kDfI / 128, B), 32, 0, st>>>(g_buf, u_buf, l.down.suh, x_rot, nullptr);
            launch_gl_exl3_mma<B>(st, l.down, x_rot, x, kDfI, kDfH, 1, nullptr);
            gl_df_conv_kernel<<<dim3(kDfH / 256, B), 256, 0, st>>>(x, coef, l.mbase, h, 1);
        }
        gl_df_norm_kernel<<<B, 256, 0, st>>>(h, norm, x, nullptr);
        q8_mul(st, hp, x, hproj, B);
    }

    void record_select(cudaStream_t st, const int32_t* cand, const float* val, int32_t* toks) {
        gl_df_select_kernel<<<1, 512, 0, st>>>(cand, val, hproj, d_pred, d_succ, toks, prob, softcap_post);
    }

    void set_min_pos(int p, cudaStream_t st) {
        min_pos = p;
        cudaMemcpyAsync(d_min, &min_pos, sizeof(int), cudaMemcpyHostToDevice, st);
    }
};

} // namespace ember::glimmer
