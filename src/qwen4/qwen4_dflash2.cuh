#pragma once
// DFlash2 block drafter for Qwen4-35B-A3B: five causal GQA layers (16 query / 2 KV heads of 128),
// dynamic two-tap grouped convolutions around every sublayer, and a rank-256 candidate selector.
// The target's embedding and lm_head are shared. The input for each committed token is the
// attention-block input of target layers 20, 24, 28, 32 and 36, packed as float [row][5 * 2048].
// Block row 0 is the anchor (last decided token); rows 1..7 propose the next seven tokens.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include "qwen4_mtp_spec.cuh"
#include "qwen4_prefill32.cuh"

namespace ember::qwen4 {

constexpr int kDfB = 8, kDfLayers = 5, kDfH = 2048, kDfFfn = 6144, kDfHeads = 16, kDfKv = 2, kDfD = 128;
constexpr int kDfTapDim = 5 * kDfH, kDfGroups = kDfH / 16, kDfCoef = 4 * kDfGroups;
constexpr int kDfQkv = (kDfHeads + 2 * kDfKv) * kDfD, kDfKvDim = 2 * kDfKv * kDfD;
constexpr int kDfRing = 4096, kDfWindow = 2048, kDfRank = 256, kDfTop = 16, kDfMask = 248077;
constexpr float kDfEps = 1e-6f, kDfTheta = 1e7f;

__device__ __forceinline__ float df_wsum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float df_bf16(uint16_t b) { return __uint_as_float((unsigned)b << 16); }

// Int8 weight matrix, one scale per output row, stored in 16x16 tiles so that each lane of a warp
// reads the eight weights of its tensor-core fragment as one 8-byte load.
struct DfQ8 { const int8_t* w = nullptr; const float* sc = nullptr; int N = 0, K = 0; };

__device__ __forceinline__ uint32_t df_i8x2_half2(uint32_t v) {
    const half2 h = __floats2half2_rn((float)(int8_t)(v & 255), (float)(int8_t)((v >> 8) & 255));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// y[8, N] = W[N, K] @ x[8, K]. Eight warps split K, the block sums them. Grid: (N / 16, rows / 8), 256 threads.
__global__ void df_q8_mma_kernel(DfQ8 W, const float* __restrict__ x, float* __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int tiles = W.K >> 4, per = (tiles + 7) / 8, t0 = warp * per, t1 = min(t0 + per, tiles);
    const uint2* w = reinterpret_cast<const uint2*>(W.w + ((size_t)blockIdx.x * tiles + t0) * 256) + lane;
    const float* xr = x + (size_t)(blockIdx.y * 8 + group) * W.K + t0 * 16 + tid4 * 2;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int t = t0; t < t1; ++t, w += 32, xr += 16) {
        const uint2 v = __ldg(w);
        const half2 h0 = __floats2half2_rn(xr[0], xr[1]), h1 = __floats2half2_rn(xr[8], xr[9]);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&h0), b1 = *reinterpret_cast<const uint32_t*>(&h1);
        p32_mma_m16n8k16(d0, d1, d2, d3, df_i8x2_half2(v.x), df_i8x2_half2(v.x >> 16), df_i8x2_half2(v.y), df_i8x2_half2(v.y >> 16), b0, b1);
    }
    __shared__ float4 part[8][32];
    part[warp][lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();
    if (warp == 0) {
        float4 a = part[0][lane];
        #pragma unroll
        for (int i = 1; i < 8; ++i) { const float4 b = part[i][lane]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
        const int r0 = blockIdx.x * 16 + group, r1 = r0 + 8, m = blockIdx.y * 8 + tid4 * 2;
        const float s0 = W.sc[r0], s1 = W.sc[r1];
        y[(size_t)m * W.N + r0] = a.x * s0; y[(size_t)(m + 1) * W.N + r0] = a.y * s0;
        y[(size_t)m * W.N + r1] = a.z * s1; y[(size_t)(m + 1) * W.N + r1] = a.w * s1;
    }
}

// RMSNorm of whole rows. Grid: rows, 256 threads.
__global__ void df_norm_kernel(const float* x, const float* w, float* y, const int* valid_rows) {
    const int r = blockIdx.x, t = threadIdx.x;
    if (valid_rows && r >= *valid_rows) return;
    x += (size_t)r * kDfH; y += (size_t)r * kDfH;
    __shared__ float part[8];
    float v[8], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = x[t * 8 + i]; ss += v[i] * v[i]; }
    ss = df_wsum(ss);
    if ((t & 31) == 0) part[t >> 5] = ss;
    __syncthreads();
    ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss += part[i];
    const float s = rsqrtf(ss / kDfH + kDfEps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[t * 8 + i] = v[i] * s * w[t * 8 + i];
}

// Anchor followed by masks -> embeddings. Grid: dim3(8, kDfB), 256 threads.
__global__ void df_embed_kernel(const uint16_t* embd_mapped, const int32_t* anchor, float* h) {
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    const int id = r ? kDfMask : *anchor;
    h[(size_t)r * kDfH + c] = df_bf16(embd_mapped[(size_t)id * kDfH + c]);
}

// y[r] = (b0 + d0[r]) * x[r] + (b1 + d1[r]) * x[r-1]. side 0 writes, side 1 adds to the residual.
// Grid: dim3(8, kDfB), 256 threads.
__global__ void df_conv_kernel(const float* x, const float* coef, const float* base, float* y, int side) {
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y, g = c >> 4;
    const float* b = base + (size_t)side * 2 * kDfH;
    const float* d = coef + (size_t)r * kDfCoef + side * 2 * kDfGroups;
    float v = (b[c] + d[g]) * x[(size_t)r * kDfH + c];
    if (r) v += (b[kDfH + c] + d[kDfGroups + g]) * x[(size_t)(r - 1) * kDfH + c];
    if (side) y[(size_t)r * kDfH + c] += v;
    else      y[(size_t)r * kDfH + c] = v;
}

__device__ __forceinline__ void df_norm_rope(const float* x, const float* w, int pos, int i, float& a, float& b) {
    a = x[i]; b = x[i + 64];
    float ss = a * a + b * b; // 64 threads = two warps
    __shared__ float part[2];
    ss = df_wsum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float s = rsqrtf((part[0] + part[1]) / kDfD + kDfEps);
    const float u = a * s * w[i], v = b * s * w[i + 64];
    float sn, cs;
    sincosf((float)pos * powf(kDfTheta, -(float)i / 64.0f), &sn, &cs);
    a = u * cs - v * sn;
    b = v * cs + u * sn;
}

// Query rows in place. Grid: dim3(kDfHeads, kDfB), 64 threads.
__global__ void df_rope_q_kernel(float* qkv, const float* w, const int* d_pos) {
    const int i = threadIdx.x, r = blockIdx.y;
    float* q = qkv + (size_t)r * kDfQkv + blockIdx.x * kDfD;
    float a, b;
    df_norm_rope(q, w, *d_pos + r, i, a, b);
    q[i] = a; q[i + 64] = b;
}

// K and V of `rows` tokens starting at position *d_pos + add into the ring [slot][head][128].
// kv row layout: K heads then V heads, `stride` floats apart. Grid: dim3(kDfKv, rows), 64 threads.
__global__ void df_store_kv_kernel(const float* kv, int stride, const float* w, half* kc, half* vc,
                                   const int* d_pos, const int* valid_rows, int keep_from) {
    const int i = threadIdx.x, r = blockIdx.y, h = blockIdx.x;
    if (r < keep_from || (valid_rows && r >= *valid_rows)) return;
    const int pos = *d_pos + r;
    const float* k = kv + (size_t)r * stride + h * kDfD;
    const float* v = k + kDfKv * kDfD;
    float a, b;
    df_norm_rope(k, w, pos, i, a, b);
    const size_t at = ((size_t)(pos & (kDfRing - 1)) * kDfKv + h) * kDfD;
    kc[at + i] = __float2half_rn(a);    kc[at + i + 64] = __float2half_rn(b);
    vc[at + i] = __float2half_rn(v[i]); vc[at + i + 64] = __float2half_rn(v[i + 64]);
}

// Causal sliding-window attention of the block rows over the ring. One block serves one query head
// and all kDfB rows, so each key and value is read once. Grid: kDfHeads * kDfAttnSplit, 256 threads.
constexpr int kDfAttnSplit = 4;
__global__ void df_attn_kernel(const float* qkv, const half* kc, const half* vc, float* part_o, float* part_ml,
                               const int* d_pos, const int* d_min_pos) {
    const int split = blockIdx.x % kDfAttnSplit, h = blockIdx.x / kDfAttnSplit, kh = h / (kDfHeads / kDfKv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = *d_pos, last = pos + kDfB - 1;
    const int lo = max(max(*d_min_pos, pos - (kDfWindow - 1)), 0);
    float4 q[kDfB], acc[kDfB];
    float mx[kDfB], ls[kDfB];
    #pragma unroll
    for (int r = 0; r < kDfB; ++r) {
        q[r] = reinterpret_cast<const float4*>(qkv + (size_t)r * kDfQkv + h * kDfD)[lane];
        acc[r] = make_float4(0, 0, 0, 0); mx[r] = -1e30f; ls[r] = 0.0f;
    }
    const float scale = 1.0f / sqrtf((float)kDfD);
    for (int p = lo + split * 8 + warp; p <= last; p += 8 * kDfAttnSplit) {
        const size_t at = ((size_t)(p & (kDfRing - 1)) * kDfKv + kh) * kDfD;
        const uint2 kw = reinterpret_cast<const uint2*>(kc + at)[lane], vw = reinterpret_cast<const uint2*>(vc + at)[lane];
        const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kw.x)), k1 = __half22float2(*reinterpret_cast<const half2*>(&kw.y));
        const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(&vw.x)), v1 = __half22float2(*reinterpret_cast<const half2*>(&vw.y));
        #pragma unroll
        for (int r = 0; r < kDfB; ++r) {
            float s = df_wsum(q[r].x * k0.x + q[r].y * k0.y + q[r].z * k1.x + q[r].w * k1.y) * scale;
            if (p > pos + r || p <= pos + r - kDfWindow) continue;
            float w = 1.0f;
            if (s > mx[r]) {
                const float f = expf(mx[r] - s);
                acc[r].x *= f; acc[r].y *= f; acc[r].z *= f; acc[r].w *= f; ls[r] *= f; mx[r] = s;
            } else w = expf(s - mx[r]);
            ls[r] += w;
            acc[r].x += w * v0.x; acc[r].y += w * v0.y; acc[r].z += w * v1.x; acc[r].w += w * v1.y;
        }
    }
    // merge the eight warps of this block
    __shared__ float sm[8][kDfB], sl[8][kDfB];
    __shared__ float4 sa[8][32];
    if (lane == 0) for (int r = 0; r < kDfB; ++r) { sm[warp][r] = mx[r]; sl[warp][r] = ls[r]; }
    __syncthreads();
    for (int r = 0; r < kDfB; ++r) {
        sa[warp][lane] = acc[r];
        __syncthreads();
        if (warp == 0) {
            float m = -1e30f, l = 0.0f; float4 a = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w][r]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float f = expf(sm[w][r] - m); const float4 s = sa[w][lane];
                l += f * sl[w][r]; a.x += f * s.x; a.y += f * s.y; a.z += f * s.z; a.w += f * s.w;
            }
            const size_t at = ((size_t)r * kDfHeads + h) * kDfAttnSplit + split;
            reinterpret_cast<float4*>(part_o + at * kDfD)[lane] = a;
            if (lane == 0) { part_ml[at * 2] = m; part_ml[at * 2 + 1] = l; }
        }
        __syncthreads();
    }
}

// Grid: dim3(kDfHeads, kDfB), 128 threads.
__global__ void df_attn_reduce_kernel(const float* part_o, const float* part_ml, float* y) {
    const size_t at = ((size_t)blockIdx.y * kDfHeads + blockIdx.x) * kDfAttnSplit;
    float m = -1e30f, l = 0.0f, a = 0.0f;
    #pragma unroll
    for (int s = 0; s < kDfAttnSplit; ++s) m = fmaxf(m, part_ml[(at + s) * 2]);
    #pragma unroll
    for (int s = 0; s < kDfAttnSplit; ++s) {
        const float f = expf(part_ml[(at + s) * 2] - m);
        l += f * part_ml[(at + s) * 2 + 1]; a += f * part_o[(at + s) * kDfD + threadIdx.x];
    }
    y[((size_t)blockIdx.y * kDfHeads + blockIdx.x) * kDfD + threadIdx.x] = a / l;
}

// silu(gate) * up. Grid: dim3(24, kDfB), 256 threads.
__global__ void df_swiglu_kernel(const float* gu, float* y) {
    const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    const float g = gu[(size_t)r * 2 * kDfFfn + c], u = gu[(size_t)r * 2 * kDfFfn + kDfFfn + c];
    y[(size_t)r * kDfFfn + c] = g / (1.0f + expf(-g)) * u;
}

// Best 16 of `tiles` sorted 32-entry lists, best first, 32 slots per row. Grid: rows, 256 threads.
__global__ void df_top16_kernel(const float* vals, const int* ids, float* out_v, int* out_id, int tiles) {
    const int t = threadIdx.x, base = (blockIdx.x * kSampleTiles + t) * 32;
    int at = 0;
    __shared__ float wv[8]; __shared__ int wt[8];
    __shared__ int win;
    for (int k = 0; k < kDfTop; ++k) {
        float b = t < tiles ? vals[base + at] : -1e30f; int who = t;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, b, o); const int w = __shfl_xor_sync(0xffffffffu, who, o);
            if (v > b || (v == b && w < who)) { b = v; who = w; }
        }
        if ((t & 31) == 0) { wv[t >> 5] = b; wt[t >> 5] = who; }
        __syncthreads();
        if (t == 0) { int m = 0; for (int i = 1; i < 8; ++i) if (wv[i] > wv[m]) m = i; win = wt[m]; }
        __syncthreads();
        if (win == t) { out_v[blockIdx.x * 32 + k] = vals[base + at]; out_id[blockIdx.x * 32 + k] = ids[base + at]; ++at; }
        __syncthreads();
    }
}

// Greedy walk over the 16 candidates of each slot; codebooks stay in host RAM (bf16).
// cand/val come from q4_top32_merge (32 per row, best first), rows 1..7 of the block.
// Writes toks[1..7] and the selector's probability of each choice. Grid: 1, 512 threads.
__global__ void df_select_kernel(const int* cand, const float* val, const float* hproj, const uint16_t* pred,
                                 const uint16_t* succ, int32_t* toks, float* prob) {
    __shared__ float key[kDfRank], score[kDfTop];
    __shared__ int prev;
    const int c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) prev = toks[0];
    __syncthreads();
    for (int s = 1; s < kDfB; ++s) {
        if (threadIdx.x < kDfRank)
            key[threadIdx.x] = df_bf16(pred[(size_t)prev * kDfRank + threadIdx.x]) * hproj[(size_t)s * kDfRank + threadIdx.x];
        const uint4 w = reinterpret_cast<const uint4*>(succ + (size_t)cand[s * 32 + c] * kDfRank)[lane];
        __syncthreads();
        const uint32_t* wp = &w.x;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            dot += df_bf16((uint16_t)wp[i]) * key[lane * 8 + 2 * i] + df_bf16((uint16_t)(wp[i] >> 16)) * key[lane * 8 + 2 * i + 1];
        dot = df_wsum(dot);
        if (lane == 0) score[c] = val[s * 32 + c] + dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 0; float sum = 0.0f;
            for (int i = 1; i < kDfTop; ++i) if (score[i] > score[b]) b = i;
            for (int i = 0; i < kDfTop; ++i) sum += expf(score[i] - score[b]);
            prev = cand[s * 32 + b]; toks[s] = prev; prob[s] = 1.0f / sum;
        }
        __syncthreads();
    }
}

struct DFlash2 {
    struct Layer {
        DfQ8 qkv, o, gu, down, acoef, mcoef;
        float *n1, *n2, *qn, *kn, *abase, *mbase;
        half *kc, *vc;
    } L[kDfLayers];
    DfQ8 fc, hp, kvall; // kvall: K and V of all five layers, stacked
    float *hidden_norm = nullptr, *norm = nullptr;
    uint16_t *h_pred = nullptr, *h_succ = nullptr;
    const uint16_t *d_pred = nullptr, *d_succ = nullptr;
    float *h = nullptr, *x = nullptr, *x2 = nullptr, *coef = nullptr, *qkv = nullptr, *gu = nullptr, *ff = nullptr;
    float *po = nullptr, *pml = nullptr, *hproj = nullptr, *prob = nullptr, *ctx = nullptr, *ctxkv = nullptr;
    int  *d_min = nullptr;
    int min_pos = 0;
    size_t vram = 0;
    bool ready = false;

    template <typename T> bool dev(T*& p, size_t n) {
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return false;
        vram += n * sizeof(T);
        cudaMemset(p, 0, n * sizeof(T));
        return true;
    }

    // max_rows: the most context rows one graph feeds (the wide prefill batch).
    bool load(const std::string& path, int max_rows) {
        std::ifstream f(path, std::ios::binary);
        uint64_t n = 0;
        if (!f || !f.read((char*)&n, 8) || n > (1u << 24)) return false;
        std::string js(n, 0); f.read(js.data(), (std::streamsize)n);
        auto read = [&](const std::string& name, size_t elems, std::vector<uint16_t>& out) {
            const size_t k = js.find("\"" + name + "\"");
            if (k == std::string::npos) { std::fprintf(stderr, "[dflash2] missing %s\n", name.c_str()); return false; }
            const size_t end = js.find('}', k), o = js.find("data_offsets", k), d = js.find("\"BF16\"", k);
            unsigned long long a = 0, b = 0;
            if (o > end || d > end || std::sscanf(js.c_str() + js.find('[', o), "[%llu,%llu]", &a, &b) != 2 || b - a != elems * 2) {
                std::fprintf(stderr, "[dflash2] bad tensor %s\n", name.c_str()); return false;
            }
            const size_t at = out.size(); out.resize(at + elems);
            f.seekg((std::streamoff)(8 + n + a)); f.read((char*)(out.data() + at), (std::streamsize)(elems * 2));
            return (bool)f;
        };
        auto as_float = [](const std::vector<uint16_t>& v) {
            std::vector<float> r(v.size());
            for (size_t i = 0; i < v.size(); ++i) { const uint32_t u = (uint32_t)v[i] << 16; std::memcpy(&r[i], &u, 4); }
            return r;
        };
        auto mat = [&](DfQ8& q, int K, std::initializer_list<std::pair<std::string, size_t>> parts) { // stacked rows
            std::vector<uint16_t> v;
            for (auto& e : parts) if (!read(e.first, e.second, v)) return false;
            const std::vector<float> r = as_float(v);
            const int N = (int)(r.size() / K), tk = K / 16;
            std::vector<int8_t> w(r.size()); std::vector<float> sc(N);
            for (int n = 0; n < N; ++n) {
                float mx = 1e-9f;
                for (int k = 0; k < K; ++k) mx = std::max(mx, std::fabs(r[(size_t)n * K + k]));
                sc[n] = mx / 127.f;
                const int half_row = (n & 15) >> 3, group = n & 7; // fragment rows: group, group + 8
                for (int k = 0; k < K; ++k) {
                    const int c = k & 15, lane = group * 4 + ((c & 7) >> 1);
                    const int slot = ((c >> 3) * 2 + half_row) * 2 + (c & 1);
                    w[((size_t)(n >> 4) * tk + (k >> 4)) * 256 + lane * 8 + slot] = (int8_t)std::lrintf(r[(size_t)n * K + k] / sc[n]);
                }
            }
            int8_t* dw = nullptr; float* ds = nullptr;
            if (!dev(dw, w.size()) || !dev(ds, N)) return false;
            cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); cudaMemcpy(ds, sc.data(), N * 4, cudaMemcpyHostToDevice);
            q.w = dw; q.sc = ds; q.N = N; q.K = K;
            return true;
        };
        auto vec = [&](float*& p, const std::string& name, size_t elems) {
            std::vector<uint16_t> v; if (!read(name, elems, v)) return false;
            const std::vector<float> r = as_float(v);
            return dev(p, elems) && cudaMemcpy(p, r.data(), elems * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        };
        const size_t H = kDfH, KV = kDfKv * kDfD;
        for (int i = 0; i < kDfLayers; ++i) {
            const std::string p = "layers." + std::to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
            Layer& l = L[i];
            if (!mat(l.qkv, kDfH, {{a + "q_proj.weight", H * H}, {a + "k_proj.weight", KV * H}, {a + "v_proj.weight", KV * H}}) ||
                !mat(l.o, kDfH, {{a + "o_proj.weight", H * H}}) ||
                !mat(l.gu, kDfH, {{m + "gate_proj.weight", kDfFfn * H}, {m + "up_proj.weight", kDfFfn * H}}) ||
                !mat(l.down, kDfFfn, {{m + "down_proj.weight", kDfFfn * H}}) ||
                !mat(l.acoef, kDfH, {{p + "attention_conv.kernel_projection.weight", kDfCoef * H}}) ||
                !mat(l.mcoef, kDfH, {{p + "mlp_conv.kernel_projection.weight", kDfCoef * H}}) ||
                !vec(l.abase, p + "attention_conv.base_kernel", 4 * H) || !vec(l.mbase, p + "mlp_conv.base_kernel", 4 * H) ||
                !vec(l.n1, p + "input_layernorm.weight", H) || !vec(l.n2, p + "post_attention_layernorm.weight", H) ||
                !vec(l.qn, a + "q_norm.weight", kDfD) || !vec(l.kn, a + "k_norm.weight", kDfD) ||
                !dev(l.kc, (size_t)kDfRing * KV) || !dev(l.vc, (size_t)kDfRing * KV)) return false;
        }
        const std::string A = "layers.", KP = ".self_attn.k_proj.weight", VP = ".self_attn.v_proj.weight";
        if (!mat(kvall, kDfH, {{A + "0" + KP, KV * H}, {A + "0" + VP, KV * H}, {A + "1" + KP, KV * H}, {A + "1" + VP, KV * H}, {A + "2" + KP, KV * H},
                               {A + "2" + VP, KV * H}, {A + "3" + KP, KV * H}, {A + "3" + VP, KV * H}, {A + "4" + KP, KV * H}, {A + "4" + VP, KV * H}})) return false;
        if (!mat(fc, kDfTapDim, {{"fc.weight", (size_t)kDfTapDim * H}}) || !mat(hp, kDfH, {{"candidate_selector.hidden_projection.weight", kDfRank * H}}) ||
            !vec(hidden_norm, "hidden_norm.weight", H) || !vec(norm, "norm.weight", H)) return false;
        auto host = [&](uint16_t*& p, const uint16_t*& d, const std::string& name) {
            std::vector<uint16_t> v; const size_t e = (size_t)kVocab * kDfRank;
            if (!read(name, e, v) || cudaHostAlloc((void**)&p, e * 2, cudaHostAllocMapped) != cudaSuccess) return false;
            std::memcpy(p, v.data(), e * 2);
            void* q = nullptr; cudaHostGetDevicePointer(&q, p, 0); d = (const uint16_t*)q; return true;
        };
        if (!host(h_pred, d_pred, "candidate_selector.predecessor_codebook") ||
            !host(h_succ, d_succ, "candidate_selector.successor_codebook")) return false;
        const size_t B = kDfB, R = (size_t)max_rows;
        ready = dev(h, B * H) && dev(x, B * H) && dev(x2, B * H) && dev(coef, B * kDfCoef) && dev(qkv, B * kDfQkv) &&
                dev(gu, B * 2 * kDfFfn) && dev(ff, B * kDfFfn) && dev(po, B * kDfHeads * kDfAttnSplit * kDfD) &&
                dev(pml, B * kDfHeads * kDfAttnSplit * 2) && dev(hproj, B * kDfRank) && dev(prob, B) && dev(d_min, 1) &&
                dev(ctx, R * H) && dev(ctxkv, R * kDfKvDim * kDfLayers);
        std::fprintf(stderr, "[dflash2] %s, %.0f MiB VRAM + 242 MiB host codebooks\n", ready ? "ready" : "out of memory", vram / 1048576.0);
        return ready;
    }

    void mul(cudaStream_t st, const DfQ8& W, const float* x, float* y, int rows = kDfB) {
        df_q8_mma_kernel<<<dim3(W.N / 16, (rows + 7) / 8), 256, 0, st>>>(W, x, y);
    }

    // K/V for `rows` committed tokens (rounded up to eight) from their taps, float [rows][kDfTapDim].
    void record_context(cudaStream_t st, const float* taps, const int* d_pos, const int* valid_rows, int rows) {
        mul(st, fc, taps, ctx, rows);
        df_norm_kernel<<<rows, 256, 0, st>>>(ctx, hidden_norm, ctx, valid_rows);
        mul(st, kvall, ctx, ctxkv, rows);
        for (int i = 0; i < kDfLayers; ++i)
            df_store_kv_kernel<<<dim3(kDfKv, rows), 64, 0, st>>>(ctxkv + i * kDfKvDim, kDfKvDim * kDfLayers, L[i].kn, L[i].kc, L[i].vc, d_pos, valid_rows, 0);
    }

    // toks[0] = anchor at position *d_pos; leaves the final hidden rows in x (row s proposes slot s).
    void record_block(cudaStream_t st, const uint16_t* embd_mapped, const int32_t* toks, const int* d_pos) {
        constexpr int B = kDfB;
        df_embed_kernel<<<dim3(8, B), 256, 0, st>>>(embd_mapped, toks, h);
        for (int i = 0; i < kDfLayers; ++i) {
            const Layer& l = L[i];
            df_norm_kernel<<<B, 256, 0, st>>>(h, l.n1, x, nullptr);
            mul(st, l.acoef, x, coef);
            df_conv_kernel<<<dim3(8, B), 256, 0, st>>>(x, coef, l.abase, x2, 0);
            mul(st, l.qkv, x2, qkv);
            df_rope_q_kernel<<<dim3(kDfHeads, B), 64, 0, st>>>(qkv, l.qn, d_pos);
            df_store_kv_kernel<<<dim3(kDfKv, B), 64, 0, st>>>(qkv + kDfHeads * kDfD, kDfQkv, l.kn, l.kc, l.vc, d_pos, nullptr, 0);
            df_attn_kernel<<<kDfHeads * kDfAttnSplit, 256, 0, st>>>(qkv, l.kc, l.vc, po, pml, d_pos, d_min);
            df_attn_reduce_kernel<<<dim3(kDfHeads, B), 128, 0, st>>>(po, pml, x2);
            mul(st, l.o, x2, x);
            df_conv_kernel<<<dim3(8, B), 256, 0, st>>>(x, coef, l.abase, h, 1);
            df_norm_kernel<<<B, 256, 0, st>>>(h, l.n2, x, nullptr);
            mul(st, l.mcoef, x, coef);
            df_conv_kernel<<<dim3(8, B), 256, 0, st>>>(x, coef, l.mbase, x2, 0);
            mul(st, l.gu, x2, gu);
            df_swiglu_kernel<<<dim3(kDfFfn / 256, B), 256, 0, st>>>(gu, ff);
            mul(st, l.down, ff, x);
            df_conv_kernel<<<dim3(8, B), 256, 0, st>>>(x, coef, l.mbase, h, 1);
        }
        df_norm_kernel<<<B, 256, 0, st>>>(h, norm, x, nullptr);
        mul(st, hp, x, hproj);
    }

    void record_select(cudaStream_t st, const int* cand, const float* val, int32_t* toks) {
        df_select_kernel<<<1, 512, 0, st>>>(cand, val, hproj, d_pred, d_succ, toks, prob);
    }

    void set_min_pos(int p, cudaStream_t st) {
        min_pos = p;
        cudaMemcpyAsync(d_min, &min_pos, sizeof(int), cudaMemcpyHostToDevice, st);
    }
};

} // namespace ember::qwen4
