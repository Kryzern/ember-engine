// DSpark (DFlash-architecture) 3-layer parallel block drafter for Inkling-2-Mini.
#include "dspark.hpp"

#include "../prefill/batched_kernels.cuh"
#include "../serving/exec_snapshot/kernels/gemv2/include/gemv2_moe32_repack.h"
#include "../serving/exec_snapshot/src/model/ggml_types.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "dflash2_impl.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::spec {
namespace {

constexpr int kLayers = 3;
constexpr int kHidden = 2304;
constexpr int kFfn = 9216;
constexpr int kQHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kQDim = kQHeads * kHeadDim;   // 3072
constexpr int kKvDim = kKvHeads * kHeadDim; // 1024
constexpr int kRank = 256;
constexpr int kMarkovSlots = 32;
constexpr int kWindow = 1024;
constexpr float kEps = 1e-6f;
constexpr float kTheta = 1e6f;
constexpr float kCap = 30.0f;
constexpr int kCandBlocks = 256;
constexpr int kCandPerBlock = 4;
constexpr int kNumCands = kCandBlocks * kCandPerBlock; // 1024

[[noreturn]] void fail(const std::string& w) { throw std::runtime_error("dspark: " + w); }
void check_cuda(cudaError_t e, const char* w) {
    if (e != cudaSuccess) fail(std::string(w) + ": " + cudaGetErrorString(e));
}
uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

// ---- DSpark CUDA kernels --------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

// Mix 4 target taps [4][rows][H] with 4 softmaxed weights, apply RMSNorm(w), write fp32 out.
__global__ void spark_mix_norm_kernel(const float* taps4, const float* w4, const float* norm_w,
                                      float* out, int rows, int H, int64_t tap_stride) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float c0 = w4[0], c1 = w4[1], c2 = w4[2], c3 = w4[3];
    const float* t0 = taps4 + (int64_t)0 * tap_stride + (int64_t)r * H;
    const float* t1 = taps4 + (int64_t)1 * tap_stride + (int64_t)r * H;
    const float* t2 = taps4 + (int64_t)2 * tap_stride + (int64_t)r * H;
    const float* t3 = taps4 + (int64_t)3 * tap_stride + (int64_t)r * H;
    float* dst = out + (int64_t)r * H;

    float part = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = c0 * t0[i] + c1 * t1[i] + c2 * t2[i] + c3 * t3[i];
        dst[i] = v;
        part = fmaf(v, v, part);
    }
    part = warp_sum(part);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = part;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) red[0] = rsqrtf(s / (float)H + kEps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = dst[i] * inv * norm_w[i];
    }
}

// Copy mixed markov context rows into circular ring [32][H] at slot (start_pos + r) % 32.
__global__ void spark_ring_store_kernel(const float* src, float* ring, int rows, int H, int64_t start_pos) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)rows * H) return;
    const int r = (int)(idx / H);
    const int c = (int)(idx % H);
    const int64_t slot = (start_pos + r) % kMarkovSlots;
    ring[slot * H + c] = src[idx];
}

// Per-head RMSNorm + 1D NeoX RoPE on Q in-place (heads=24, D=128), pos from device cell.
__global__ void spark_rope_q_kernel(float* q, const float* norm_w, int rows, const int64_t* pos_ptr) {
    const int64_t start_pos = *pos_ptr;
    const int h = blockIdx.x % kQHeads;
    const int r = blockIdx.x / kQHeads;
    if (r >= rows) return;
    const int lane = threadIdx.x & 31; // 64 threads = 2 warps, each thread handles 1 pair (i, i+64)
    const int i = threadIdx.x; // 0..63
    float* qh = q + ((int64_t)r * kQHeads + h) * kHeadDim;
    const float x0 = qh[i];
    const float x1 = qh[i + 64];
    float ss = x0 * x0 + x1 * x1;
    ss = warp_sum(ss);
    __shared__ float red[2];
    if (lane == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1]) / (float)kHeadDim + kEps);
    const float y0 = x0 * inv * norm_w[i];
    const float y1 = x1 * inv * norm_w[i + 64];
    const double pos = (double)(start_pos + r);
    const double angle = pos * pow((double)kTheta, -2.0 * (double)i / (double)kHeadDim);
    const float cs = (float)cos(angle);
    const float sn = (float)sin(angle);
    qh[i]      = y0 * cs - y1 * sn;
    qh[i + 64] = y1 * cs + y0 * sn;
}

// Per-head RMSNorm + 1D NeoX RoPE on K and write K, V as FP16 into cache [max_ctx][8][128].
__global__ void spark_rope_kv_store_kernel(const float* k_in, const float* v_in,
                                           const float* k_norm_w,
                                           uint16_t* k_cache, uint16_t* v_cache,
                                           int rows, int64_t start_pos_imm, const int64_t* pos_ptr,
                                           int64_t ring_cap) {
    const int64_t start_pos = pos_ptr ? *pos_ptr : start_pos_imm;
    const int h = blockIdx.x % kKvHeads;
    const int r = blockIdx.x / kKvHeads;
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
    const int i = threadIdx.x; // 0..63
    const float* kh = k_in + ((int64_t)r * kKvHeads + h) * kHeadDim;
    const float* vh = v_in + ((int64_t)r * kKvHeads + h) * kHeadDim;
    const float x0 = kh[i];
    const float x1 = kh[i + 64];
    float ss = x0 * x0 + x1 * x1;
    ss = warp_sum(ss);
    __shared__ float red[2];
    if (lane == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1]) / (float)kHeadDim + kEps);
    const float y0 = x0 * inv * k_norm_w[i];
    const float y1 = x1 * inv * k_norm_w[i + 64];
    const double pos = (double)(start_pos + r);
    const double angle = pos * pow((double)kTheta, -2.0 * (double)i / (double)kHeadDim);
    const float cs = (float)cos(angle);
    const float sn = (float)sin(angle);
    const float rk0 = y0 * cs - y1 * sn;
    const float rk1 = y1 * cs + y0 * sn;
    const int64_t slot = (start_pos + r) % ring_cap;
    const int64_t off = (slot * kKvHeads + h) * kHeadDim;
    __half hk0 = __float2half_rn(rk0), hk1 = __float2half_rn(rk1);
    __half hv0 = __float2half_rn(vh[i]), hv1 = __float2half_rn(vh[i + 64]);
    k_cache[off + i]      = *reinterpret_cast<uint16_t*>(&hk0);
    k_cache[off + i + 64] = *reinterpret_cast<uint16_t*>(&hk1);
    v_cache[off + i]      = *reinterpret_cast<uint16_t*>(&hv0);
    v_cache[off + i + 64] = *reinterpret_cast<uint16_t*>(&hv1);
}

// Uniform-block non-causal FP16 attention for DSpark: every row r in 0..B-1 attends
// to [first .. anchor_pos + B - 1] (no sink, no bias, standard GQA 24/8, D=128).
__global__ void spark_uniform_attn_kernel(const float* q, const uint16_t* k_cache,
                                          const uint16_t* v_cache, float* out,
                                          int B, const int64_t* pos_ptr, int64_t ring_cap,
                                          bool is_swa) {
    const int64_t anchor_pos = *pos_ptr;
    const int h = blockIdx.x % kQHeads;
    const int r = blockIdx.x / kQHeads;
    if (r >= B) return;
    const int kvh = h / (kQHeads / kKvHeads);
    const int64_t end_pos = anchor_pos + B; // exclusive
    int64_t first = 0;
    if (is_swa && anchor_pos > kWindow) first = anchor_pos - kWindow;
    const int64_t count = end_pos - first;
    const float scale = rsqrtf((float)kHeadDim);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float4 sm_acc[8][32];

    const float4 qv = reinterpret_cast<const float4*>(q + ((int64_t)r * kQHeads + h) * kHeadDim)[lane];
    float m_w = -INFINITY, l_w = 0.0f;
    float4 acc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int64_t j = warp; j < count; j += nwarps) {
        const int64_t slot = (first + j) % ring_cap;
        const int64_t kv_off = (slot * kKvHeads + kvh) * kHeadDim;
        const uint2 kh = reinterpret_cast<const uint2*>(k_cache + kv_off)[lane];
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
        float dot = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y)));
        dot = warp_sum(dot);
        const float score = dot * scale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (m_w == -INFINITY) ? 0.0f : __expf(m_w - m_new);
        const float p = __expf(score - m_new);
        l_w = fmaf(l_w, alpha, p);
        const uint2 vh = reinterpret_cast<const uint2*>(v_cache + kv_off)[lane];
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
        acc_w.x = fmaf(acc_w.x, alpha, p * v0.x);
        acc_w.y = fmaf(acc_w.y, alpha, p * v0.y);
        acc_w.z = fmaf(acc_w.z, alpha, p * v1.x);
        acc_w.w = fmaf(acc_w.w, alpha, p * v1.y);
        m_w = m_new;
    }

    if (lane == 0) { sm_m[warp] = m_w; sm_l[warp] = l_w; }
    sm_acc[warp][lane] = acc_w;
    __syncthreads();

    if (warp == 0) {
        float gm = -INFINITY;
        for (int w = 0; w < nwarps; ++w) gm = fmaxf(gm, sm_m[w]);
        float gl = 0.0f;
        float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int w = 0; w < nwarps; ++w) {
            if (sm_m[w] > -INFINITY) {
                const float sc = __expf(sm_m[w] - gm);
                gl = fmaf(sm_l[w], sc, gl);
                const float4 a = sm_acc[w][lane];
                gacc.x = fmaf(a.x, sc, gacc.x);
                gacc.y = fmaf(a.y, sc, gacc.y);
                gacc.z = fmaf(a.z, sc, gacc.z);
                gacc.w = fmaf(a.w, sc, gacc.w);
            }
        }
        const float inv = 1.0f / gl;
        gacc.x *= inv; gacc.y *= inv; gacc.z *= inv; gacc.w *= inv;
        reinterpret_cast<float4*>(out + ((int64_t)r * kQHeads + h) * kHeadDim)[lane] = gacc;
    }
}

__global__ void add_inplace_kernel(float* a, const float* b, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void silu_mul_kernel(const float* gate, const float* up, float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

__global__ void bf16_to_f32_rows_kernel(const __nv_bfloat16* src, float* dst, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// Fast block-partitioned top-1024 candidate selector (256 blocks x 4 top items each).
__global__ void spark_topk_cands_kernel(const float* base_logits, int64_t vocab,
                                        int32_t* out_ids, float* out_vals) {
    const int b = blockIdx.x; // 0..255
    const int64_t begin = (vocab * b) / kCandBlocks;
    const int64_t end = (vocab * (b + 1)) / kCandBlocks;
    float best_v[kCandPerBlock];
    int32_t best_i[kCandPerBlock];
#pragma unroll
    for (int k = 0; k < kCandPerBlock; ++k) { best_v[k] = -INFINITY; best_i[k] = 0; }
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        const float v = base_logits[i];
        if (v > best_v[kCandPerBlock - 1]) {
            best_v[kCandPerBlock - 1] = v;
            best_i[kCandPerBlock - 1] = (int32_t)i;
#pragma unroll
            for (int k = kCandPerBlock - 1; k > 0; --k) {
                if (best_v[k] > best_v[k - 1] || (best_v[k] == best_v[k - 1] && best_i[k] < best_i[k - 1])) {
                    float tv = best_v[k]; best_v[k] = best_v[k - 1]; best_v[k - 1] = tv;
                    int32_t ti = best_i[k]; best_i[k] = best_i[k - 1]; best_i[k - 1] = ti;
                }
            }
        }
    }
    __shared__ float sm_v[256 * kCandPerBlock];
    __shared__ int32_t sm_i[256 * kCandPerBlock];
    for (int k = 0; k < kCandPerBlock; ++k) {
        sm_v[threadIdx.x * kCandPerBlock + k] = best_v[k];
        sm_i[threadIdx.x * kCandPerBlock + k] = best_i[k];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tv[kCandPerBlock];
        int32_t ti[kCandPerBlock];
        for (int k = 0; k < kCandPerBlock; ++k) { tv[k] = -INFINITY; ti[k] = 0; }
        for (int idx = 0; idx < blockDim.x * kCandPerBlock; ++idx) {
            const float v = sm_v[idx];
            const int32_t id = sm_i[idx];
            if (v > tv[kCandPerBlock - 1]) {
                tv[kCandPerBlock - 1] = v;
                ti[kCandPerBlock - 1] = id;
                for (int k = kCandPerBlock - 1; k > 0; --k) {
                    if (tv[k] > tv[k - 1] || (tv[k] == tv[k - 1] && ti[k] < ti[k - 1])) {
                        float fv = tv[k]; tv[k] = tv[k - 1]; tv[k - 1] = fv;
                        int32_t fi = ti[k]; ti[k] = ti[k - 1]; ti[k - 1] = fi;
                    }
                }
            }
        }
        for (int k = 0; k < kCandPerBlock; ++k) {
            out_ids[b * kCandPerBlock + k] = ti[k];
            out_vals[b * kCandPerBlock + k] = tv[k];
        }
    }
}

// Compute joint_proj: j[768] = W[768][5120] * [state(256), w1[prev](256), hidden(2304), ctx(2304)] + bias[768].
__global__ void spark_joint_proj_kernel(const __nv_bfloat16* W, const float* bias,
                                        const float* state, const __nv_bfloat16* w1,
                                        const int32_t* prev_tok, const float* hidden_row,
                                        const float* markov_ring, const int64_t* pos_ptr,
                                        float* j_out) {
    const int o = blockIdx.x; // 0..767
    if (o >= 3 * kRank) return;
    const int64_t anchor_pos = *pos_ptr;
    const int64_t ctx_slot = (anchor_pos > 0 ? (anchor_pos - 1) : 0) % kMarkovSlots;
    const float* ctx_row = markov_ring + ctx_slot * kHidden;
    const int32_t pt = *prev_tok;
    const __nv_bfloat16* wr = W + (int64_t)o * 5120;
    const __nv_bfloat16* w1r = w1 + (int64_t)pt * kRank;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < 5120; i += blockDim.x) {
        float xv;
        if (i < kRank) xv = state[i];
        else if (i < 2 * kRank) xv = __bfloat162float(w1r[i - kRank]);
        else if (i < 2 * kRank + kHidden) xv = hidden_row[i - 2 * kRank];
        else xv = ctx_row[i - 2 * kRank - kHidden];
        acc = fmaf(__bfloat162float(wr[i]), xv, acc);
    }
    acc = warp_sum(acc);
    __shared__ float red[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) j_out[o] = v + bias[o];
    }
}

// Score 1024 candidates in parallel across 32 blocks (256 warps, 4 cands/warp) with uint4 loads.
constexpr int kScoreBlocks = 32;

__global__ void spark_score_cands_kernel(const float* j, const int32_t* cand_ids,
                                         const float* cand_vals, const __nv_bfloat16* w2,
                                         const float* w2_bias, float* block_best_v,
                                         int32_t* block_best_i) {
    __shared__ float tj[kRank];
    __shared__ float sm_best_v[8];
    __shared__ int32_t sm_best_i[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    if (tid < kRank) {
        tj[tid] = tanhf(j[2 * kRank + tid]);
    }
    __syncthreads();

    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = kScoreBlocks * 8; // 256
    float my_v = -INFINITY;
    int32_t my_i = 0x7fffffff;
    const float4 tj0 = reinterpret_cast<const float4*>(tj)[lane * 2];
    const float4 tj1 = reinterpret_cast<const float4*>(tj)[lane * 2 + 1];

    for (int c = global_warp; c < kNumCands; c += total_warps) {
        const int32_t v = cand_ids[c];
        const uint4 wv = reinterpret_cast<const uint4*>(w2 + (int64_t)v * kRank)[lane];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        float dot = fmaf(f0.x, tj0.x, fmaf(f0.y, tj0.y, fmaf(f1.x, tj0.z, fmaf(f1.y, tj0.w,
                    fmaf(f2.x, tj1.x, fmaf(f2.y, tj1.y, fmaf(f3.x, tj1.z, f3.y * tj1.w)))))));
        dot = warp_sum(dot);
        if (lane == 0) {
            const float logit = kCap * tanhf((cand_vals[c] + w2_bias[v] + dot) / kCap);
            if (logit > my_v || (logit == my_v && v < my_i)) {
                my_v = logit;
                my_i = v;
            }
        }
    }
    if (lane == 0) {
        sm_best_v[warp] = my_v;
        sm_best_i[warp] = my_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        for (int w = 0; w < 8; ++w) {
            if (sm_best_v[w] > bv || (sm_best_v[w] == bv && sm_best_i[w] < bi)) {
                bv = sm_best_v[w];
                bi = sm_best_i[w];
            }
        }
        block_best_v[blockIdx.x] = bv;
        block_best_i[blockIdx.x] = bi;
    }
}

__global__ void spark_step_reduce_kernel(const float* j, const float* block_best_v,
                                         const int32_t* block_best_i, float* state,
                                         int32_t* prev_tok, int32_t* draft_out) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        float bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        for (int b = 0; b < kScoreBlocks; ++b) {
            if (block_best_v[b] > bv || (block_best_v[b] == bv && block_best_i[b] < bi)) {
                bv = block_best_v[b];
                bi = block_best_i[b];
            }
        }
        *draft_out = bi;
        *prev_tok = bi;
    }
    if (tid < kRank) {
        const float gate = 1.0f / (1.0f + __expf(-j[tid]));
        const float cand = tanhf(j[kRank + tid]);
        state[tid] = cand + gate * (state[tid] - cand);
    }
}

// Repack Q8_0 row (34-byte blocks) to split Q8_0 (32-byte quants then fp16 scales).
std::vector<uint8_t> repack_q8_split(const std::vector<uint8_t>& raw, int64_t rows, int64_t K) {
    const int64_t units = K / 32;
    const int64_t rb = units * 34;
    std::vector<uint8_t> out(raw.size());
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* src = raw.data() + r * rb;
        uint8_t* dst_q = out.data() + r * rb;
        uint8_t* dst_s = dst_q + K;
        for (int64_t u = 0; u < units; ++u) {
            const uint8_t* b = src + u * 34;
            std::memcpy(dst_q + u * 32, b + 2, 32);
            std::memcpy(dst_s + u * 2, b, 2);
        }
    }
    return out;
}

} // namespace

struct dspark_drafter::impl {
    struct q8_mat {
        uint8_t* ptr = nullptr;
        int64_t rb = 0;
        int64_t rows = 0;
        int64_t cols = 0;
        bool is_iq4nl = false;
    };
    struct layer_t {
        q8_mat q, k, v, o, k_ctx, v_ctx, gate, up, down;
        float *attn_norm = nullptr, *ffn_norm = nullptr, *ctx_norm = nullptr;
        float *q_norm = nullptr, *k_norm = nullptr, *k_ctx_norm = nullptr;
        float *ctx_mix_sm = nullptr; // 4 softmaxed floats on device
        uint16_t *k_cache = nullptr, *v_cache = nullptr;
        int64_t ring_cap = 0;
        bool is_swa = false;
    };

    dspark_options opt;
    cudaStream_t stream = nullptr;
    const uint8_t* target_embd = nullptr;
    int64_t embd_rb = 0;
    const float* target_embd_norm = nullptr;
    const uint8_t* target_lm_head = nullptr;
    int64_t lm_head_rb = 0;
    bool lm_head_split = true;
    bool lm_head_q6k = false;
    bool embd_q6k = false;
    int64_t n_vocab_padded = 0, n_vocab_unpadded = 0;

    std::vector<void*> allocs;
    std::vector<void*> host_allocs;
    uint64_t total_bytes = 0;

    struct d2_layer_t {
        q8_mat q, k, v, o, gate, up, down, attn_conv_proj, mlp_conv_proj;
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        float *q_norm = nullptr, *k_norm = nullptr;
        float *attn_conv_base = nullptr, *mlp_conv_base = nullptr;
        uint16_t *k_cache = nullptr, *v_cache = nullptr;
    };

    bool is_dflash2 = false;
    d2_layer_t d2_layers[dflash2::kLayers];
    q8_mat d2_fc, d2_hidden_proj;
    float *d2_hidden_norm = nullptr, *d2_norm = nullptr;
    uint8_t *d2_pred_cb = nullptr, *d2_succ_cb = nullptr;
    float *d2_ctx_cat = nullptr, *d2_conv_coeff = nullptr, *d2_conv_in = nullptr;
    float *d2_h_proj = nullptr, *d2_s1_vals = nullptr, *d2_s2_vals = nullptr;
    uint8_t *d2_q8_cat = nullptr;
    uint32_t *d2_block_toks = nullptr;
    int32_t *d2_s1_ids = nullptr, *d2_s2_ids = nullptr, *d2_q_ids = nullptr;
    float* d2_q_probs = nullptr;
    dflash2::d2_sample_params* d2_sample_params = nullptr;
    int64_t *d2_min_valid_pos = nullptr;
    int64_t h_d2_min_valid = -1, h_d2_last_end = -1;

    layer_t layers[kLayers];
    float *token_embd_norm = nullptr, *output_norm = nullptr;
    float *markov_ctx_mix_sm = nullptr, *markov_ctx_norm = nullptr;
    float *joint_bias = nullptr, *markov_w2_bias = nullptr;
    __nv_bfloat16 *mask_embd = nullptr, *joint_weight = nullptr;
    __nv_bfloat16 *markov_w1 = nullptr, *markov_w2 = nullptr;

    // Persistent drafter state
    float* markov_ring = nullptr; // [32][2304]

    // Scratch buffers for B <= 8
    float *h = nullptr, *normed = nullptr, *q_buf = nullptr, *k_buf = nullptr, *v_buf = nullptr;
    float *attn_out = nullptr, *proj_out = nullptr, *gate_buf = nullptr, *up_buf = nullptr, *ffn_mid = nullptr;
    float *ctx_tmp = nullptr, *final_h = nullptr, *base_logits = nullptr;
    uint8_t *q8_h = nullptr, *q8_q = nullptr, *q8_ffn = nullptr;
    int32_t *d_anchor = nullptr, *d_prev = nullptr, *d_drafts = nullptr, *d_cand_ids = nullptr, *d_blk_i = nullptr;
    int64_t *d_anchor_pos = nullptr;
    float *d_cand_vals = nullptr, *d_blk_v = nullptr, *d_joint = nullptr, *d_state = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaGraph_t draft_graphs[8] = {};
    cudaGraphExec_t draft_graph_execs[8] = {};

    void* dalloc(size_t bytes) {
        bytes = align_up(bytes, 256);
        void* p = nullptr;
        check_cuda(cudaMalloc(&p, bytes), "dspark cudaMalloc");
        allocs.push_back(p);
        total_bytes += bytes;
        return p;
    }

    void* halloc_mapped(size_t bytes) {
        bytes = align_up(bytes, 256);
        void* p = nullptr;
        check_cuda(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "dspark cudaHostAlloc");
        host_allocs.push_back(p);
        return p;
    }

    impl(const std::string& gguf_path,
         const uint8_t* t_embd, int64_t t_embd_rb, const float* t_embd_norm,
         const uint8_t* t_lm, int64_t t_lm_rb, bool t_lm_split,
         int64_t vp, int64_t vu, void* st, dspark_options o, bool t_lm_q6k = false, bool t_embd_q6k = false)
        : opt(o), stream(static_cast<cudaStream_t>(st)),
          target_embd(t_embd), embd_rb(t_embd_rb), target_embd_norm(t_embd_norm),
          target_lm_head(t_lm), lm_head_rb(t_lm_rb), lm_head_split(t_lm_split), lm_head_q6k(t_lm_q6k),
          embd_q6k(t_embd_q6k), n_vocab_padded(vp), n_vocab_unpadded(vu) {
        gguf::file_source src(gguf_path);
        if (!src.is_open()) fail("cannot open " + gguf_path);
        gguf::error ge;
        gguf::file gf = gguf::parse(src, ge);
        if (ge) fail("gguf parse failed: " + ge.detail);

        std::unordered_map<std::string, const gguf::tensor_info*> tmap;
        for (const auto& t : gf.tensors) tmap[t.name] = &t;

        auto load_raw = [&](const std::string& name) -> std::vector<uint8_t> {
            auto it = tmap.find(name);
            if (it == tmap.end()) fail("missing tensor: " + name);
            std::vector<uint8_t> buf((size_t)it->second->payload_bytes);
            if (!src.read(it->second->payload_offset, buf.data(), buf.size())) fail("read failed: " + name);
            return buf;
        };
        auto load_f32 = [&](const std::string& name) -> float* {
            auto buf = load_raw(name);
            float* p = (float*)dalloc(buf.size());
            check_cuda(cudaMemcpy(p, buf.data(), buf.size(), cudaMemcpyHostToDevice), name.c_str());
            return p;
        };
        // ctx_mix.weight and markov_ctx_mix.weight are ALREADY softmaxed probabilities in the GGUF.
        auto load_mix_sm = [&](const std::string& name) -> float* {
            return load_f32(name);
        };
        auto load_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
            auto buf = load_raw(name);
            auto* p = (__nv_bfloat16*)dalloc(buf.size());
            check_cuda(cudaMemcpy(p, buf.data(), buf.size(), cudaMemcpyHostToDevice), name.c_str());
            return p;
        };
        const bool draft_host = []{
            const char* v = std::getenv("EMBER_DRAFT_HOST");
            return v && std::atoi(v) != 0;
        }();
        auto alloc_upload_mat = [&](const std::vector<uint8_t>& data, const std::string& name) -> uint8_t* {
            if (draft_host) {
                uint8_t* hp = (uint8_t*)halloc_mapped(data.size());
                std::memcpy(hp, data.data(), data.size());
                uint8_t* dp = nullptr;
                check_cuda(cudaHostGetDevicePointer(&dp, hp, 0), name.c_str());
                return dp;
            }
            uint8_t* p = (uint8_t*)dalloc(data.size());
            check_cuda(cudaMemcpy(p, data.data(), data.size(), cudaMemcpyHostToDevice), name.c_str());
            return p;
        };
        auto load_q8 = [&](const std::string& name) -> q8_mat {
            auto it = tmap.find(name);
            if (it == tmap.end()) fail("missing q8 tensor: " + name);
            const auto& ti = *it->second;
            int64_t K = (int64_t)ti.ne[0], R = (int64_t)ti.ne[1];
            auto raw = load_raw(name);
            if (ti.type == static_cast<uint32_t>(ggml_type::iq4_nl)) {
                int64_t rb = (int64_t)align_up((uint64_t)(K / 32) * 18, 16);
                auto planar = ember::gemv2::repack_iq4nl_planar_linear_rows(raw, R, K, rb);
                uint8_t* p = alloc_upload_mat(planar, name);
                return q8_mat{p, rb, R, K, true};
            }
            if (ti.type == static_cast<uint32_t>(ggml_type::q8_0)) {
                auto split = repack_q8_split(raw, R, K);
                uint8_t* p = alloc_upload_mat(split, name);
                return q8_mat{p, (K / 32) * 34, R, K, false};
            }
            fail("unsupported drafter tensor type for " + name);
        };

        if (tmap.count("fc.weight") > 0) {
            is_dflash2 = true;
            auto load_raw_host_mapped = [&](const std::string& name) -> uint8_t* {
                auto buf = load_raw(name);
                uint8_t* hp = (uint8_t*)halloc_mapped(buf.size());
                std::memcpy(hp, buf.data(), buf.size());
                uint8_t* dp = nullptr;
                check_cuda(cudaHostGetDevicePointer(&dp, hp, 0), name.c_str());
                return dp;
            };
            d2_fc = load_q8("fc.weight");
            d2_hidden_norm = load_f32("hidden_norm.weight");
            d2_norm = load_f32("norm.weight");
            d2_hidden_proj = load_q8("candidate_selector.hidden_projection.weight");
            d2_pred_cb = load_raw_host_mapped("candidate_selector.predecessor_codebook");
            d2_succ_cb = load_raw_host_mapped("candidate_selector.successor_codebook");

            for (int l = 0; l < dflash2::kLayers; ++l) {
                std::string b = "layers." + std::to_string(l) + ".";
                d2_layer_t& L = d2_layers[l];
                L.q = load_q8(b + "self_attn.q_proj.weight");
                L.k = load_q8(b + "self_attn.k_proj.weight");
                L.v = load_q8(b + "self_attn.v_proj.weight");
                L.o = load_q8(b + "self_attn.o_proj.weight");
                L.q_norm = load_f32(b + "self_attn.q_norm.weight");
                L.k_norm = load_f32(b + "self_attn.k_norm.weight");
                L.attn_norm = load_f32(b + "input_layernorm.weight");
                L.ffn_norm = load_f32(b + "post_attention_layernorm.weight");
                L.gate = load_q8(b + "mlp.gate_proj.weight");
                L.up = load_q8(b + "mlp.up_proj.weight");
                L.down = load_q8(b + "mlp.down_proj.weight");
                if (L.q.is_iq4nl != L.k.is_iq4nl || L.q.is_iq4nl != L.v.is_iq4nl) {
                    fail("mismatched quant type in dflash2 qkv layer " + std::to_string(l));
                }
                if (L.gate.is_iq4nl != L.up.is_iq4nl) {
                    fail("mismatched quant type in dflash2 gate/up layer " + std::to_string(l));
                }
                L.attn_conv_proj = load_q8(b + "attention_conv.kernel_projection.weight");
                L.attn_conv_base = load_f32(b + "attention_conv.base_kernel");
                L.mlp_conv_proj = load_q8(b + "mlp_conv.kernel_projection.weight");
                L.mlp_conv_base = load_f32(b + "mlp_conv.base_kernel");
                size_t kv_bytes = (size_t)dflash2::kRingCap * dflash2::kKvDim * sizeof(uint16_t);
                L.k_cache = (uint16_t*)dalloc(kv_bytes);
                L.v_cache = (uint16_t*)dalloc(kv_bytes);
                check_cuda(cudaMemset(L.k_cache, 0, kv_bytes), "d2 zero k_cache");
                check_cuda(cudaMemset(L.v_cache, 0, kv_bytes), "d2 zero v_cache");
            }

            const int B = opt.max_block;
            h = (float*)dalloc((size_t)B * dflash2::kHidden * 4);
            normed = (float*)dalloc((size_t)B * dflash2::kHidden * 4);
            d2_conv_in = (float*)dalloc((size_t)B * dflash2::kHidden * 4);
            d2_conv_coeff = (float*)dalloc((size_t)B * dflash2::kConvProjOut * 4);
            q_buf = (float*)dalloc((size_t)B * dflash2::kQDim * 4);
            k_buf = (float*)dalloc((size_t)B * dflash2::kKvDim * 4);
            v_buf = (float*)dalloc((size_t)B * dflash2::kKvDim * 4);
            attn_out = (float*)dalloc((size_t)B * dflash2::kQDim * 4);
            proj_out = (float*)dalloc((size_t)B * dflash2::kHidden * 4);
            gate_buf = (float*)dalloc((size_t)B * dflash2::kFfn * 4);
            up_buf = (float*)dalloc((size_t)B * dflash2::kFfn * 4);
            ffn_mid = (float*)dalloc((size_t)B * dflash2::kFfn * 4);
            d2_ctx_cat = (float*)dalloc((size_t)B * 4 * dflash2::kHidden * 4);
            ctx_tmp = (float*)dalloc((size_t)B * dflash2::kHidden * 4);
            final_h = (float*)dalloc((size_t)B * dflash2::kHidden * 4);
            base_logits = (float*)dalloc((size_t)(B - 1) * n_vocab_padded * 4);
            d2_h_proj = (float*)dalloc((size_t)(B - 1) * dflash2::kRank * 4);
            d2_s1_ids = (int32_t*)dalloc((size_t)(B - 1) * dflash2::kTopKBlocks * dflash2::kTopK * 4);
            d2_s1_vals = (float*)dalloc((size_t)(B - 1) * dflash2::kTopKBlocks * dflash2::kTopK * 4);
            d2_s2_ids = (int32_t*)dalloc((size_t)(B - 1) * dflash2::kTopK * 4);
            d2_s2_vals = (float*)dalloc((size_t)(B - 1) * dflash2::kTopK * 4);
            d2_q_ids = (int32_t*)dalloc((size_t)(B - 1) * dflash2::kTopK * 4);
            d2_q_probs = (float*)dalloc((size_t)(B - 1) * dflash2::kTopK * 4);
            d2_sample_params = (dflash2::d2_sample_params*)dalloc(sizeof(dflash2::d2_sample_params));
            q8_h = (uint8_t*)dalloc((size_t)B * (dflash2::kHidden / 32) * 36);
            q8_q = (uint8_t*)dalloc((size_t)B * (dflash2::kQDim / 32) * 36);
            q8_ffn = (uint8_t*)dalloc((size_t)B * (dflash2::kFfn / 32) * 36);
            d2_q8_cat = (uint8_t*)dalloc((size_t)B * ((4 * dflash2::kHidden) / 32) * 36);
            d_anchor = (int32_t*)dalloc(4);
            d_anchor_pos = (int64_t*)dalloc(8);
            d2_min_valid_pos = (int64_t*)dalloc(8);
            check_cuda(cudaMemset(d2_min_valid_pos, 0, 8), "d2 zero min_valid");
            d2_block_toks = (uint32_t*)dalloc((size_t)B * 4);
            d_drafts = (int32_t*)dalloc((size_t)B * 4);
            check_cuda(cudaEventCreate(&ev0), "d2 ev0");
            check_cuda(cudaEventCreate(&ev1), "d2 ev1");
            return;
        }

        token_embd_norm = load_f32("token_embd_norm.weight");
        output_norm = load_f32("output_norm.weight");
        markov_ctx_mix_sm = load_mix_sm("markov_ctx_mix.weight");
        markov_ctx_norm = load_f32("markov_ctx_norm.weight");
        joint_bias = load_f32("joint_proj.bias");
        joint_weight = load_bf16("joint_proj.weight");
        markov_w1 = load_bf16("markov_w1.weight");
        markov_w2 = load_bf16("markov_w2.weight");
        markov_w2_bias = load_f32("markov_w2.bias");
        mask_embd = load_bf16("mask_embd.weight");

        const bool swa_pat[3] = {true, false, true};
        for (int l = 0; l < kLayers; ++l) {
            std::string b = "blk." + std::to_string(l) + ".";
            layer_t& L = layers[l];
            L.is_swa = swa_pat[l];
            L.ring_cap = L.is_swa ? (int64_t)(kWindow + opt.max_block + 16) : (int64_t)opt.max_context;
            L.q = load_q8(b + "attn_q.weight");
            L.k = load_q8(b + "attn_k.weight");
            L.v = load_q8(b + "attn_v.weight");
            L.o = load_q8(b + "attn_output.weight");
            L.k_ctx = load_q8(b + "attn_k_ctx.weight");
            L.v_ctx = load_q8(b + "attn_v_ctx.weight");
            L.gate = load_q8(b + "ffn_gate.weight");
            L.up = load_q8(b + "ffn_up.weight");
            L.down = load_q8(b + "ffn_down.weight");
            if (L.q.is_iq4nl != L.k.is_iq4nl || L.q.is_iq4nl != L.v.is_iq4nl ||
                L.k_ctx.is_iq4nl != L.v_ctx.is_iq4nl || L.gate.is_iq4nl != L.up.is_iq4nl) {
                fail("mismatched quant type in dspark layer " + std::to_string(l));
            }
            L.attn_norm = load_f32(b + "attn_norm.weight");
            L.ffn_norm = load_f32(b + "ffn_norm.weight");
            L.ctx_norm = load_f32(b + "ctx_norm.weight");
            L.q_norm = load_f32(b + "attn_q_norm.weight");
            L.k_norm = load_f32(b + "attn_k_norm.weight");
            L.k_ctx_norm = load_f32(b + "attn_k_ctx_norm.weight");
            L.ctx_mix_sm = load_mix_sm(b + "ctx_mix.weight");
            size_t kv_bytes = (size_t)L.ring_cap * kKvDim * sizeof(uint16_t);
            L.k_cache = (uint16_t*)dalloc(kv_bytes);
            L.v_cache = (uint16_t*)dalloc(kv_bytes);
            check_cuda(cudaMemset(L.k_cache, 0, kv_bytes), "zero k_cache");
            check_cuda(cudaMemset(L.v_cache, 0, kv_bytes), "zero v_cache");
        }

        markov_ring = (float*)dalloc((size_t)kMarkovSlots * kHidden * sizeof(float));
        check_cuda(cudaMemset(markov_ring, 0, (size_t)kMarkovSlots * kHidden * sizeof(float)), "zero markov_ring");

        const int B = opt.max_block;
        h = (float*)dalloc((size_t)B * kHidden * 4);
        normed = (float*)dalloc((size_t)B * kHidden * 4);
        q_buf = (float*)dalloc((size_t)B * kQDim * 4);
        k_buf = (float*)dalloc((size_t)B * kKvDim * 4);
        v_buf = (float*)dalloc((size_t)B * kKvDim * 4);
        attn_out = (float*)dalloc((size_t)B * kQDim * 4);
        proj_out = (float*)dalloc((size_t)B * kHidden * 4);
        gate_buf = (float*)dalloc((size_t)B * kFfn * 4);
        up_buf = (float*)dalloc((size_t)B * kFfn * 4);
        ffn_mid = (float*)dalloc((size_t)B * kFfn * 4);
        ctx_tmp = (float*)dalloc((size_t)B * kHidden * 4);
        final_h = (float*)dalloc((size_t)B * kHidden * 4);
        base_logits = (float*)dalloc((size_t)(B - 1) * n_vocab_padded * 4);
        q8_h = (uint8_t*)dalloc((size_t)B * (kHidden / 32) * 36);
        q8_q = (uint8_t*)dalloc((size_t)B * (kQDim / 32) * 36);
        q8_ffn = (uint8_t*)dalloc((size_t)B * (kFfn / 32) * 36);
        d_anchor = (int32_t*)dalloc(4);
        d_anchor_pos = (int64_t*)dalloc(8);
        d_prev = (int32_t*)dalloc(4);
        d_drafts = (int32_t*)dalloc((size_t)B * 4);
        d_cand_ids = (int32_t*)dalloc((size_t)kNumCands * 4);
        d_cand_vals = (float*)dalloc((size_t)kNumCands * 4);
        d_blk_i = (int32_t*)dalloc((size_t)kScoreBlocks * 4);
        d_blk_v = (float*)dalloc((size_t)kScoreBlocks * 4);
        d_joint = (float*)dalloc((size_t)3 * kRank * 4);
        d_state = (float*)dalloc((size_t)kRank * 4);
        check_cuda(cudaEventCreateWithFlags(&ev0, cudaEventDefault), "ev0");
        check_cuda(cudaEventCreateWithFlags(&ev1, cudaEventDefault), "ev1");
    }

    ~impl() {
        for (int i = 0; i < 8; ++i) {
            if (draft_graph_execs[i]) cudaGraphExecDestroy(draft_graph_execs[i]);
            if (draft_graphs[i]) cudaGraphDestroy(draft_graphs[i]);
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        for (auto it = allocs.rbegin(); it != allocs.rend(); ++it) cudaFree(*it);
        for (auto it = host_allocs.rbegin(); it != host_allocs.rend(); ++it) cudaFreeHost(*it);
    }

    void run_mat(const prefill::kernels::q8_rows_seg* segs, int nsegs, const q8_mat& m, int batch, const char* tag) {
        if (m.is_iq4nl) {
            check_cuda(prefill::kernels::gemv_iq4nl_rows(segs, nsegs, m.rb, m.cols, batch, stream), tag);
        } else {
            check_cuda(prefill::kernels::gemv_q8_rows(segs, nsegs, m.rb, m.cols, true, batch, stream), tag);
        }
    }

    void ingest_taps(const float* taps4_dev, int rows, int64_t start_pos, int tap_row_stride) {
        if (is_dflash2) {
            if (h_d2_min_valid < 0 || start_pos > h_d2_last_end || start_pos < h_d2_min_valid) {
                h_d2_min_valid = start_pos;
                check_cuda(cudaMemcpyAsync(d2_min_valid_pos, &h_d2_min_valid, 8, cudaMemcpyHostToDevice, stream),
                           "d2 min_valid H2D");
            }
            h_d2_last_end = start_pos + rows;
            const int64_t tap_stride = (int64_t)(tap_row_stride > 0 ? tap_row_stride : rows) * dflash2::kHidden;
            const int64_t act_cat = ((4 * dflash2::kHidden) / 32) * 36;
            const int64_t act_h = (dflash2::kHidden / 32) * 36;
            const int64_t cat_total = (int64_t)rows * 4 * dflash2::kHidden;
            dflash2::d2_concat_taps4_kernel<<<(unsigned)((cat_total + 255) / 256), 256, 0, stream>>>(
                taps4_dev, d2_ctx_cat, rows, tap_stride);
            check_cuda(prefill::kernels::quantize_q8_rows(d2_ctx_cat, 4 * dflash2::kHidden, rows, d2_q8_cat, stream), "d2 cat q8");
            prefill::kernels::q8_rows_seg fcseg[1] = {{d2_fc.ptr, d2_q8_cat, proj_out, dflash2::kHidden, act_cat, dflash2::kHidden}};
            run_mat(fcseg, 1, d2_fc, rows, "d2 fc");
            check_cuda(prefill::kernels::rms_norm_rows(proj_out, d2_hidden_norm, ctx_tmp, dflash2::kHidden, rows, dflash2::kEps, stream), "d2 ctx norm");
            check_cuda(prefill::kernels::quantize_q8_rows(ctx_tmp, dflash2::kHidden, rows, q8_h, stream), "d2 ctx q8");
            for (int l = 0; l < dflash2::kLayers; ++l) {
                d2_layer_t& L = d2_layers[l];
                prefill::kernels::q8_rows_seg segs[2] = {
                    {L.k.ptr, q8_h, k_buf, dflash2::kKvDim, act_h, dflash2::kKvDim},
                    {L.v.ptr, q8_h, v_buf, dflash2::kKvDim, act_h, dflash2::kKvDim},
                };
                run_mat(segs, 2, L.k, rows, "d2 kv_ctx");
                dflash2::d2_rope_kv_store_kernel<<<rows * dflash2::kKvHeads, 64, 0, stream>>>(
                    k_buf, v_buf, L.k_norm, L.k_cache, L.v_cache, rows, start_pos, nullptr);
            }
            return;
        }
        const int64_t tap_stride = (int64_t)(tap_row_stride > 0 ? tap_row_stride : rows) * kHidden;
        const int64_t act_h = (kHidden / 32) * 36;
        for (int l = 0; l < kLayers; ++l) {
            layer_t& L = layers[l];
            spark_mix_norm_kernel<<<rows, 256, 0, stream>>>(taps4_dev, L.ctx_mix_sm, L.ctx_norm, ctx_tmp, rows, kHidden, tap_stride);
            check_cuda(prefill::kernels::quantize_q8_rows(ctx_tmp, kHidden, rows, q8_h, stream), "spark ctx q8");
            prefill::kernels::q8_rows_seg segs[2] = {
                {L.k_ctx.ptr, q8_h, k_buf, (int)kKvDim, act_h, kKvDim},
                {L.v_ctx.ptr, q8_h, v_buf, (int)kKvDim, act_h, kKvDim},
            };
            run_mat(segs, 2, L.k_ctx, rows, "spark kv_ctx");
            spark_rope_kv_store_kernel<<<rows * kKvHeads, 64, 0, stream>>>(
                k_buf, v_buf, L.k_ctx_norm, L.k_cache, L.v_cache, rows, start_pos, nullptr, L.ring_cap);
        }
        // Update Markov context ring
        spark_mix_norm_kernel<<<rows, 256, 0, stream>>>(taps4_dev, markov_ctx_mix_sm, markov_ctx_norm, ctx_tmp, rows, kHidden, tap_stride);
        spark_ring_store_kernel<<<((rows * kHidden) + 255) / 256, 256, 0, stream>>>(ctx_tmp, markov_ring, rows, kHidden, start_pos);
    }

    void encode_draft_commands(int K) {
        const int B = K + 1;
        if (is_dflash2) {
            dflash2::d2_fill_block_tokens_kernel<<<1, 32, 0, stream>>>(d_anchor, d2_block_toks, B);
            if (embd_q6k) {
                check_cuda(prefill::kernels::dequant_embedding_rows_q6_k(
                               target_embd, embd_rb, reinterpret_cast<const int32_t*>(d2_block_toks), normed, dflash2::kHidden, B, stream),
                           "d2 block embd q6k");
            } else {
                check_cuda(prefill::kernels::dequant_embedding_rows_q8_0(
                               target_embd, embd_rb, reinterpret_cast<const int32_t*>(d2_block_toks), normed, dflash2::kHidden, B, stream),
                           "d2 block embd");
            }
            if (target_embd_norm) {
                check_cuda(prefill::kernels::rms_norm_rows(normed, target_embd_norm, h, dflash2::kHidden, B, dflash2::kEps, stream),
                           "d2 block embd norm");
            } else {
                check_cuda(cudaMemcpyAsync(h, normed, (size_t)B * dflash2::kHidden * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                           "d2 block embd copy");
            }

            const int64_t act_h = (dflash2::kHidden / 32) * 36;
            const int64_t act_q = (dflash2::kQDim / 32) * 36;
            const int64_t act_f = (dflash2::kFfn / 32) * 36;
            const unsigned bh_grid = (unsigned)(((int64_t)B * dflash2::kHidden + 255) / 256);

            for (int l = 0; l < dflash2::kLayers; ++l) {
                d2_layer_t& L = d2_layers[l];
                // Pre-norm + attention_conv.prepare
                check_cuda(prefill::kernels::rms_norm_rows(h, L.attn_norm, normed, dflash2::kHidden, B, dflash2::kEps, stream), "d2 attn norm");
                check_cuda(prefill::kernels::quantize_q8_rows(normed, dflash2::kHidden, B, q8_h, stream), "d2 attn q8");
                prefill::kernels::q8_rows_seg cseg[1] = {{L.attn_conv_proj.ptr, q8_h, d2_conv_coeff, dflash2::kConvProjOut, act_h, dflash2::kConvProjOut}};
                run_mat(cseg, 1, L.attn_conv_proj, B, "d2 aconv proj");
                dflash2::d2_grouped_conv_kernel<<<bh_grid, 256, 0, stream>>>(normed, d2_conv_coeff, L.attn_conv_base, d2_conv_in, B, 0, false);

                // QKV + QK-norm + RoPE + non-causal SWA-2048 attention + O proj
                check_cuda(prefill::kernels::quantize_q8_rows(d2_conv_in, dflash2::kHidden, B, q8_h, stream), "d2 qkv q8");
                prefill::kernels::q8_rows_seg qkv[3] = {
                    {L.q.ptr, q8_h, q_buf, dflash2::kQDim, act_h, dflash2::kQDim},
                    {L.k.ptr, q8_h, k_buf, dflash2::kKvDim, act_h, dflash2::kKvDim},
                    {L.v.ptr, q8_h, v_buf, dflash2::kKvDim, act_h, dflash2::kKvDim},
                };
                run_mat(qkv, 3, L.q, B, "d2 qkv");
                dflash2::d2_rope_q_kernel<<<B * dflash2::kQHeads, 64, 0, stream>>>(q_buf, L.q_norm, B, d_anchor_pos);
                dflash2::d2_rope_kv_store_kernel<<<B * dflash2::kKvHeads, 64, 0, stream>>>(
                    k_buf, v_buf, L.k_norm, L.k_cache, L.v_cache, B, 0, d_anchor_pos);
                dflash2::d2_uniform_attn_kernel<<<B * dflash2::kQHeads, 256, 0, stream>>>(
                    q_buf, L.k_cache, L.v_cache, attn_out, B, d_anchor_pos, d2_min_valid_pos);
                check_cuda(prefill::kernels::quantize_q8_rows(attn_out, dflash2::kQDim, B, q8_q, stream), "d2 o q8");
                prefill::kernels::q8_rows_seg oseg[1] = {{L.o.ptr, q8_q, proj_out, dflash2::kHidden, act_q, dflash2::kHidden}};
                run_mat(oseg, 1, L.o, B, "d2 o");

                // attention_conv.finish + residual add
                dflash2::d2_grouped_conv_kernel<<<bh_grid, 256, 0, stream>>>(proj_out, d2_conv_coeff, L.attn_conv_base, h, B, 1, true);

                // Post-attn norm + mlp_conv.prepare
                check_cuda(prefill::kernels::rms_norm_rows(h, L.ffn_norm, normed, dflash2::kHidden, B, dflash2::kEps, stream), "d2 ffn norm");
                check_cuda(prefill::kernels::quantize_q8_rows(normed, dflash2::kHidden, B, q8_h, stream), "d2 mconv q8");
                prefill::kernels::q8_rows_seg mseg[1] = {{L.mlp_conv_proj.ptr, q8_h, d2_conv_coeff, dflash2::kConvProjOut, act_h, dflash2::kConvProjOut}};
                run_mat(mseg, 1, L.mlp_conv_proj, B, "d2 mconv proj");
                dflash2::d2_grouped_conv_kernel<<<bh_grid, 256, 0, stream>>>(normed, d2_conv_coeff, L.mlp_conv_base, d2_conv_in, B, 0, false);

                // SwiGLU MLP + mlp_conv.finish + residual add
                check_cuda(prefill::kernels::quantize_q8_rows(d2_conv_in, dflash2::kHidden, B, q8_h, stream), "d2 mlp q8");
                prefill::kernels::q8_rows_seg gu[2] = {
                    {L.gate.ptr, q8_h, gate_buf, dflash2::kFfn, act_h, dflash2::kFfn},
                    {L.up.ptr, q8_h, up_buf, dflash2::kFfn, act_h, dflash2::kFfn},
                };
                run_mat(gu, 2, L.gate, B, "d2 gu");
                silu_mul_kernel<<<(unsigned)(((int64_t)B * dflash2::kFfn + 255) / 256), 256, 0, stream>>>(
                    gate_buf, up_buf, ffn_mid, (int64_t)B * dflash2::kFfn);
                check_cuda(prefill::kernels::quantize_q8_rows(ffn_mid, dflash2::kFfn, B, q8_ffn, stream), "d2 dn q8");
                prefill::kernels::q8_rows_seg dn[1] = {{L.down.ptr, q8_ffn, proj_out, dflash2::kHidden, act_f, dflash2::kHidden}};
                run_mat(dn, 1, L.down, B, "d2 dn");
                dflash2::d2_grouped_conv_kernel<<<bh_grid, 256, 0, stream>>>(proj_out, d2_conv_coeff, L.mlp_conv_base, h, B, 1, true);
            }

            // Final norm -> target LM head on slots 1..K -> Top-16 -> Rank-256 CandidateSelector walk
            check_cuda(prefill::kernels::rms_norm_rows(h, d2_norm, final_h, dflash2::kHidden, B, dflash2::kEps, stream), "d2 final norm");
            check_cuda(prefill::kernels::quantize_q8_rows(final_h + dflash2::kHidden, dflash2::kHidden, K, q8_h, stream), "d2 head q8");
            if (lm_head_q6k) {
                check_cuda(prefill::kernels::gemv_q6_k_rows(
                    target_lm_head, lm_head_rb, q8_h, act_h, dflash2::kHidden, n_vocab_padded,
                    base_logits, n_vocab_padded, K, stream), "d2 lm head q6k");
            } else {
                prefill::kernels::q8_rows_seg lmseg[1] = {{target_lm_head, q8_h, base_logits, (int)n_vocab_padded, act_h, n_vocab_padded}};
                check_cuda(prefill::kernels::gemv_q8_rows(lmseg, 1, lm_head_rb, dflash2::kHidden, lm_head_split, K, stream), "d2 lm head");
            }
            prefill::kernels::q8_rows_seg hpseg[1] = {{d2_hidden_proj.ptr, q8_h, d2_h_proj, dflash2::kRank, act_h, dflash2::kRank}};
            run_mat(hpseg, 1, d2_hidden_proj, K, "d2 hproj");

            dflash2::d2_topk16_stage1_kernel<<<K * dflash2::kTopKBlocks, 256, 0, stream>>>(
                base_logits, n_vocab_padded, n_vocab_unpadded, d2_s1_ids, d2_s1_vals, K);
            dflash2::d2_topk16_stage2_kernel<<<K, 256, 0, stream>>>(
                d2_s1_ids, d2_s1_vals, d2_s2_ids, d2_s2_vals, K);
            dflash2::d2_selector_walk_kernel<<<1, 512, 0, stream>>>(
                d2_s2_ids, d2_s2_vals, d2_h_proj, d2_pred_cb, d2_succ_cb, d_anchor,
                d2_sample_params, d2_q_ids, d2_q_probs,
                reinterpret_cast<uint32_t*>(d_drafts), K);
            return;
        }
        if (embd_q6k) {
            check_cuda(prefill::kernels::dequant_embedding_rows_q6_k(target_embd, embd_rb, d_anchor, normed, kHidden, 1, stream), "anchor embd q6k");
        } else {
            check_cuda(prefill::kernels::dequant_embedding_rows_q8_0(target_embd, embd_rb, d_anchor, normed, kHidden, 1, stream), "anchor embd");
        }
        check_cuda(prefill::kernels::rms_norm_rows(normed, token_embd_norm, h, kHidden, 1, kEps, stream), "anchor norm");
        bf16_to_f32_rows_kernel<<<((K * kHidden) + 255) / 256, 256, 0, stream>>>(mask_embd, h + kHidden, (int64_t)K * kHidden);

        const int64_t act_h = (kHidden / 32) * 36;
        const int64_t act_q = (kQDim / 32) * 36;
        const int64_t act_f = (kFfn / 32) * 36;

        for (int l = 0; l < kLayers; ++l) {
            layer_t& L = layers[l];
            check_cuda(prefill::kernels::rms_norm_rows(h, L.attn_norm, normed, kHidden, B, kEps, stream), "dspark attn norm");
            check_cuda(prefill::kernels::quantize_q8_rows(normed, kHidden, B, q8_h, stream), "dspark q8");
            prefill::kernels::q8_rows_seg qkv[3] = {
                {L.q.ptr, q8_h, q_buf, kQDim, act_h, kQDim},
                {L.k.ptr, q8_h, k_buf, kKvDim, act_h, kKvDim},
                {L.v.ptr, q8_h, v_buf, kKvDim, act_h, kKvDim},
            };
            run_mat(qkv, 3, L.q, B, "dspark qkv");
            spark_rope_q_kernel<<<B * kQHeads, 64, 0, stream>>>(q_buf, L.q_norm, B, d_anchor_pos);
            spark_rope_kv_store_kernel<<<B * kKvHeads, 64, 0, stream>>>(
                k_buf, v_buf, L.k_norm, L.k_cache, L.v_cache, B, 0, d_anchor_pos, L.ring_cap);
            spark_uniform_attn_kernel<<<B * kQHeads, 256, 0, stream>>>(
                q_buf, L.k_cache, L.v_cache, attn_out, B, d_anchor_pos, L.ring_cap, L.is_swa);
            check_cuda(prefill::kernels::quantize_q8_rows(attn_out, kQDim, B, q8_q, stream), "dspark attn q8");
            prefill::kernels::q8_rows_seg oseg[1] = {{L.o.ptr, q8_q, proj_out, kHidden, act_q, kHidden}};
            run_mat(oseg, 1, L.o, B, "dspark o");
            add_inplace_kernel<<<((B * kHidden) + 255) / 256, 256, 0, stream>>>(h, proj_out, (int64_t)B * kHidden);

            check_cuda(prefill::kernels::rms_norm_rows(h, L.ffn_norm, normed, kHidden, B, kEps, stream), "dspark ffn norm");
            check_cuda(prefill::kernels::quantize_q8_rows(normed, kHidden, B, q8_h, stream), "dspark ffn q8");
            prefill::kernels::q8_rows_seg gu[2] = {
                {L.gate.ptr, q8_h, gate_buf, kFfn, act_h, kFfn},
                {L.up.ptr, q8_h, up_buf, kFfn, act_h, kFfn},
            };
            run_mat(gu, 2, L.gate, B, "dspark gu");
            silu_mul_kernel<<<((B * kFfn) + 255) / 256, 256, 0, stream>>>(gate_buf, up_buf, ffn_mid, (int64_t)B * kFfn);
            check_cuda(prefill::kernels::quantize_q8_rows(ffn_mid, kFfn, B, q8_ffn, stream), "dspark mid q8");
            prefill::kernels::q8_rows_seg dn[1] = {{L.down.ptr, q8_ffn, proj_out, kHidden, act_f, kHidden}};
            run_mat(dn, 1, L.down, B, "dspark dn");
            add_inplace_kernel<<<((B * kHidden) + 255) / 256, 256, 0, stream>>>(h, proj_out, (int64_t)B * kHidden);
        }

        check_cuda(prefill::kernels::rms_norm_rows(h, output_norm, final_h, kHidden, B, kEps, stream), "dspark final norm");
        check_cuda(prefill::kernels::quantize_q8_rows(final_h + kHidden, kHidden, K, q8_h, stream), "dspark head q8");
        prefill::kernels::q8_rows_seg lmseg[1] = {{target_lm_head, q8_h, base_logits, (int)n_vocab_padded, act_h, n_vocab_padded}};
        check_cuda(prefill::kernels::gemv_q8_rows(lmseg, 1, lm_head_rb, kHidden, lm_head_split, K, stream), "dspark lm head");

        check_cuda(cudaMemsetAsync(d_state, 0, kRank * sizeof(float), stream), "zero state");
        check_cuda(cudaMemcpyAsync(d_prev, d_anchor, 4, cudaMemcpyDeviceToDevice, stream), "init prev");
        for (int s = 0; s < K; ++s) {
            const float* row_logits = base_logits + (int64_t)s * n_vocab_padded;
            spark_topk_cands_kernel<<<kCandBlocks, 256, 0, stream>>>(row_logits, n_vocab_unpadded, d_cand_ids, d_cand_vals);
            spark_joint_proj_kernel<<<3 * kRank, 256, 0, stream>>>(
                joint_weight, joint_bias, d_state, markov_w1, d_prev,
                final_h + (int64_t)(s + 1) * kHidden, markov_ring, d_anchor_pos, d_joint);
            spark_score_cands_kernel<<<kScoreBlocks, 256, 0, stream>>>(
                d_joint, d_cand_ids, d_cand_vals, markov_w2, markov_w2_bias, d_blk_v, d_blk_i);
            spark_step_reduce_kernel<<<1, 256, 0, stream>>>(
                d_joint, d_blk_v, d_blk_i, d_state, d_prev, d_drafts + s);
        }
    }

    void ensure_draft_graph(int K) {
        if (draft_graph_execs[K]) return;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "draft graph begin");
        encode_draft_commands(K);
        cudaError_t err = cudaStreamEndCapture(stream, &draft_graphs[K]);
        if (err != cudaSuccess) {
            cudaStreamEndCapture(stream, &draft_graphs[K]);
            fail(std::string("draft graph end: ") + cudaGetErrorString(err));
        }
        size_t num_nodes = 0;
        if (cudaGraphGetNodes(draft_graphs[K], nullptr, &num_nodes) == cudaSuccess && num_nodes > 0) {
            std::vector<cudaGraphNode_t> nodes(num_nodes);
            if (cudaGraphGetNodes(draft_graphs[K], nodes.data(), &num_nodes) == cudaSuccess) {
                cudaLaunchAttributeValue attr_val{};
                attr_val.programmaticStreamSerializationAllowed = 1;
                for (cudaGraphNode_t node : nodes) {
                    cudaGraphNodeType ntype{};
                    if (cudaGraphNodeGetType(node, &ntype) == cudaSuccess && ntype == cudaGraphNodeTypeKernel) {
                        cudaGraphKernelNodeSetAttribute(node, cudaLaunchAttributeProgrammaticStreamSerialization, &attr_val);
                    }
                }
                cudaGetLastError();
            }
        }
        check_cuda(cudaGraphInstantiate(&draft_graph_execs[K], draft_graphs[K], 0), "draft graph instantiate");
    }

    void draft(uint32_t anchor_token, int64_t anchor_pos, int K,
               uint32_t* out_drafts_host, double* out_draft_ms,
               dspark_draft_result* stochastic_out, float temperature, uint64_t seed, float min_p) {
        if (K < 1 || K > opt.max_block - 1) fail("K out of range");
        ensure_draft_graph(K);
        check_cuda(cudaMemcpyAsync(d_anchor, &anchor_token, 4, cudaMemcpyHostToDevice, stream), "anchor H2D");
        check_cuda(cudaMemcpyAsync(d_anchor_pos, &anchor_pos, 8, cudaMemcpyHostToDevice, stream), "anchor pos H2D");
        if (is_dflash2) {
            dflash2::d2_sample_params sp{};
            static const float draft_temp_scale = []{
                const char* v = std::getenv("EMBER_DRAFT_TEMP_SCALE");
                return v ? (float)atof(v) : 1.0f;
            }();
            sp.temperature = temperature * draft_temp_scale;
            sp.use_sampling = (stochastic_out && temperature > 0.0f) ? 1u : 0u;
            sp.min_p = min_p;
            static const float unary_softcap = []{
                const char* v = std::getenv("EMBER_DFLASH_UNARY_SOFTCAP");
                return v ? (float)atof(v) : 0.0f;
            }();
            sp.unary_softcap = unary_softcap;
            sp.seed = seed;
            check_cuda(cudaMemcpyAsync(d2_sample_params, &sp, sizeof(sp), cudaMemcpyHostToDevice, stream), "d2 sample params H2D");
        }
        if (out_draft_ms) check_cuda(cudaEventRecord(ev0, stream), "draft ev0");
        check_cuda(cudaGraphLaunch(draft_graph_execs[K], stream), "draft graph launch");
        if (out_draft_ms) check_cuda(cudaEventRecord(ev1, stream), "draft ev1");
        check_cuda(cudaMemcpyAsync(out_drafts_host, d_drafts, (size_t)K * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "drafts D2H");
        if (stochastic_out) {
            check_cuda(cudaMemcpyAsync(stochastic_out->tokens, d_drafts, (size_t)K * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2 result tokens D2H");
            if (is_dflash2) {
                check_cuda(cudaMemcpyAsync(stochastic_out->q_ids, d2_q_ids, (size_t)K * dflash2::kTopK * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2 q ids D2H");
                check_cuda(cudaMemcpyAsync(stochastic_out->q_probs, d2_q_probs, (size_t)K * dflash2::kTopK * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2 q probs D2H");
            }
        }
        check_cuda(cudaStreamSynchronize(stream), "draft sync");
        if (out_draft_ms) {
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "draft elapsed");
            *out_draft_ms = (double)ms;
        }
    }
};

dspark_drafter::dspark_drafter(const std::string& gguf_path,
                               const uint8_t* target_embd_q8, int64_t embd_row_bytes,
                               const float* target_embd_norm,
                               const uint8_t* target_lm_head_q8, int64_t lm_head_row_bytes,
                               bool lm_head_split, int64_t n_vocab_padded, int64_t n_vocab_unpadded,
                               void* cuda_stream, dspark_options opt, bool lm_head_is_q6k, bool embd_is_q6k)
    : p_(new impl(gguf_path, target_embd_q8, embd_row_bytes, target_embd_norm, target_lm_head_q8, lm_head_row_bytes,
                  lm_head_split, n_vocab_padded, n_vocab_unpadded, cuda_stream, opt, lm_head_is_q6k, embd_is_q6k)) {}
dspark_drafter::~dspark_drafter() = default;
void dspark_drafter::ingest_taps(const float* taps4_dev, int rows, int64_t start_pos, int tap_row_stride) {
    p_->ingest_taps(taps4_dev, rows, start_pos, tap_row_stride);
}
void dspark_drafter::draft(uint32_t anchor_token, int64_t anchor_pos, int K,
                           uint32_t* out_drafts_host, double* out_draft_ms,
                           dspark_draft_result* stochastic_out, float temperature, uint64_t seed, float min_p) {
    p_->draft(anchor_token, anchor_pos, K, out_drafts_host, out_draft_ms, stochastic_out, temperature, seed, min_p);
}
uint64_t dspark_drafter::device_bytes() const { return p_->total_bytes; }
bool dspark_drafter::is_dflash2() const { return p_->is_dflash2; }

} // namespace ember::spec
