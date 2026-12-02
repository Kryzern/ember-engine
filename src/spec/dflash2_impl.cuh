#pragma once
// DFlash 2 (5-layer Qwen3-style non-causal block drafter + dynamic grouped conv +
// rank-256 CandidateSelector) for Inkling-2-Mini.
// Included by dspark.cu and auto-selected when the draft GGUF has "fc.weight".

namespace ember::spec::dflash2 {

constexpr int kLayers = 5;
constexpr int kHidden = 2304;
constexpr int kFfn = 6912;
constexpr int kQHeads = 32;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kQDim = kQHeads * kHeadDim;   // 4096
constexpr int kKvDim = kKvHeads * kHeadDim; // 1024
constexpr int kWindow = 2048;
constexpr int kRingCap = kWindow + 32;      // 2080 (all 5 layers are SWA!)
constexpr int kMaskToken = 200056;
constexpr int kRank = 256;
constexpr int kTopK = 16;
constexpr int kConvGroups = 144;            // 2304 / 16
constexpr int kConvProjOut = 576;           // 2 * 2 * 144
constexpr float kEps = 1e-6f;
constexpr float kTheta = 10000.0f;
constexpr int kTopKBlocks = 128;

__device__ __forceinline__ float d2_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

// Concatenate 4 target taps [4][tap_row_stride][2304] -> [rows][9216]
__global__ void d2_concat_taps4_kernel(const float* taps4, float* out, int rows, int64_t tap_stride) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * 4 * kHidden;
    if (idx >= total) return;
    const int r = (int)(idx / (4 * kHidden));
    const int rem = (int)(idx % (4 * kHidden));
    const int t = rem / kHidden;
    const int c = rem % kHidden;
    out[idx] = taps4[(int64_t)t * tap_stride + (int64_t)r * kHidden + c];
}

// Fill token buffer [B]: tok[0] = *anchor_ptr, tok[1..B-1] = kMaskToken
__global__ void d2_fill_block_tokens_kernel(const int32_t* anchor_ptr, uint32_t* tok_out, int B) {
    const int i = threadIdx.x;
    if (i < B) tok_out[i] = (i == 0) ? (uint32_t)(*anchor_ptr) : (uint32_t)kMaskToken;
}

// Per-head RMSNorm + 1D NeoX RoPE on Q (32 heads, D=128, theta=10000)
__global__ void d2_rope_q_kernel(float* q, const float* norm_w, int rows, const int64_t* pos_ptr) {
    const int64_t start_pos = *pos_ptr;
    const int h = blockIdx.x % kQHeads;
    const int r = blockIdx.x / kQHeads;
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
    const int i = threadIdx.x; // 0..63
    float* qh = q + ((int64_t)r * kQHeads + h) * kHeadDim;
    const float x0 = qh[i];
    const float x1 = qh[i + 64];
    float ss = d2_warp_sum(x0 * x0 + x1 * x1);
    __shared__ float red[2];
    if (lane == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1]) / (float)kHeadDim + kEps);
    const float y0 = x0 * inv * norm_w[i];
    const float y1 = x1 * inv * norm_w[i + 64];
    const float pos = (float)(start_pos + r);
    const float angle = pos * powf((float)kTheta, -2.0f * (float)i / (float)kHeadDim);
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    qh[i]      = y0 * cs - y1 * sn;
    qh[i + 64] = y1 * cs + y0 * sn;
}

// Per-head RMSNorm + 1D NeoX RoPE on K and write FP16 K, V into ring [kRingCap][8][128]
__global__ void d2_rope_kv_store_kernel(const float* k_in, const float* v_in, const float* k_norm_w,
                                        uint16_t* k_cache, uint16_t* v_cache,
                                        int rows, int64_t start_pos_imm, const int64_t* pos_ptr) {
    const int64_t start_pos = pos_ptr ? *pos_ptr : start_pos_imm;
    const int h = blockIdx.x % kKvHeads;
    const int r = blockIdx.x / kKvHeads;
    if (r >= rows) return;
    const int lane = threadIdx.x & 31;
    const int i = threadIdx.x;
    const float* kh = k_in + ((int64_t)r * kKvHeads + h) * kHeadDim;
    const float* vh = v_in + ((int64_t)r * kKvHeads + h) * kHeadDim;
    const float x0 = kh[i];
    const float x1 = kh[i + 64];
    float ss = d2_warp_sum(x0 * x0 + x1 * x1);
    __shared__ float red[2];
    if (lane == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1]) / (float)kHeadDim + kEps);
    const float y0 = x0 * inv * k_norm_w[i];
    const float y1 = x1 * inv * k_norm_w[i + 64];
    const float pos = (float)(start_pos + r);
    const float angle = pos * powf((float)kTheta, -2.0f * (float)i / (float)kHeadDim);
    float cs, sn;
    __sincosf(angle, &sn, &cs);
    const float rk0 = y0 * cs - y1 * sn;
    const float rk1 = y1 * cs + y0 * sn;
    const int64_t slot = (start_pos + r) % kRingCap;
    const int64_t off = (slot * kKvHeads + h) * kHeadDim;
    __half hk0 = __float2half_rn(rk0), hk1 = __float2half_rn(rk1);
    __half hv0 = __float2half_rn(vh[i]), hv1 = __float2half_rn(vh[i + 64]);
    k_cache[off + i]      = *reinterpret_cast<uint16_t*>(&hk0);
    k_cache[off + i + 64] = *reinterpret_cast<uint16_t*>(&hk1);
    v_cache[off + i]      = *reinterpret_cast<uint16_t*>(&hv0);
    v_cache[off + i + 64] = *reinterpret_cast<uint16_t*>(&hv1);
}

// Non-causal GQA (32Q / 8KV, D=128) sliding-window=2048 attention over [first .. anchor_pos + B - 1]
__global__ void d2_uniform_attn_kernel(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                       float* out, int B, const int64_t* pos_ptr, const int64_t* min_valid_ptr) {
    const int64_t anchor_pos = *pos_ptr;
    const int h = blockIdx.x % kQHeads;
    const int r = blockIdx.x / kQHeads;
    if (r >= B) return;
    const int kvh = h / (kQHeads / kKvHeads);
    const int64_t end_pos = anchor_pos + B;
    const int64_t swa_first = (anchor_pos > kWindow) ? (anchor_pos - kWindow) : 0;
    const int64_t min_valid = min_valid_ptr ? *min_valid_ptr : 0;
    const int64_t first = (min_valid > swa_first) ? min_valid : swa_first;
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
        const int64_t slot = (first + j) % kRingCap;
        const int64_t kv_off = (slot * kKvHeads + kvh) * kHeadDim;
        const uint2 kh = reinterpret_cast<const uint2*>(k_cache + kv_off)[lane];
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
        const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
        float dot = d2_warp_sum(fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y))));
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

// 2-tap grouped dynamic depthwise convolution across one DFlash block [B, 2304].
// coeff: [B, 2(side), 2(taps), 144(groups)], base: [2(side), 2(taps), 2304].
// If residual_add != nullptr, adds result into residual_add[idx].
__global__ void d2_grouped_conv_kernel(const float* x, const float* coeff, const float* base_kernel,
                                       float* out, int B, int side, bool add_to_out) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)B * kHidden;
    if (idx >= total) return;
    const int r = (int)(idx / kHidden);
    const int c = (int)(idx % kHidden);
    const int g = c >> 4; // group_size = 16
    const float* base0 = base_kernel + (int64_t)side * 2 * kHidden;
    const float* base1 = base0 + kHidden;
    const float* cf0 = coeff + (int64_t)r * kConvProjOut + (int64_t)side * 2 * kConvGroups;
    const float* cf1 = cf0 + kConvGroups;
    float v = (base0[c] + cf0[g]) * x[idx];
    if (r >= 1) {
        v = fmaf(base1[c] + cf1[g], x[idx - kHidden], v);
    }
    if (add_to_out) out[idx] += v;
    else out[idx] = v;
}

// Stage 1: Per-block top-16 over n_vocab_unpadded for K rows (grid = K * kTopKBlocks, block = 256)
// Each thread sees at most ceil(ceil(vocab/128)/256)=7 tokens for the current
// 201024-token vocabulary, so keeping 8 local candidates per thread makes the
// block-level top-16 exact rather than merely approximate.
__global__ void d2_topk16_stage1_kernel(const float* logits, int64_t stride, int64_t n_vocab,
                                        int32_t* blk_ids, float* blk_vals, int K) {
    const int row = blockIdx.x / kTopKBlocks;
    const int blk = blockIdx.x % kTopKBlocks;
    if (row >= K) return;
    const float* row_l = logits + (int64_t)row * stride;

    const int64_t chunk = (n_vocab + kTopKBlocks - 1) / kTopKBlocks;
    const int64_t lo = (int64_t)blk * chunk;
    const int64_t hi = (lo + chunk < n_vocab) ? (lo + chunk) : n_vocab;

    float lv[8];
    int32_t li[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { lv[j] = -INFINITY; li[j] = 0; }
    for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const float v = row_l[i];
        if (v > lv[7]) {
            int slot = 7;
#pragma unroll
            for (int j = 6; j >= 0; --j) {
                if (v > lv[j]) {
                    lv[j + 1] = lv[j];
                    li[j + 1] = li[j];
                    slot = j;
                }
            }
            lv[slot] = v;
            li[slot] = (int32_t)i;
        }
    }

    __shared__ float sv[2048];
    __shared__ int32_t si[2048];
    __shared__ float wtop_v[8 * 16];
    __shared__ int32_t wtop_i[8 * 16];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int woff = warp * 256;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sv[woff + lane * 8 + j] = lv[j];
        si[woff + lane * 8 + j] = li[j];
    }
    __syncwarp();

    for (int k = 0; k < kTopK; ++k) {
        float bv = -INFINITY;
        int bi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = woff + lane * 8 + j;
            const float v = sv[idx];
            if (v > bv) { bv = v; bi = idx; }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ovx = __shfl_xor_sync(0xFFFFFFFFu, bv, m);
            const int oix = __shfl_xor_sync(0xFFFFFFFFu, bi, m);
            if (ovx > bv) { bv = ovx; bi = oix; }
        }
        if (lane == 0) {
            wtop_v[warp * kTopK + k] = bv;
            wtop_i[warp * kTopK + k] = si[bi];
            sv[bi] = -INFINITY;
        }
        __syncwarp();
    }
    __syncthreads();

    if (warp == 0) {
        int32_t* oi = blk_ids + ((int64_t)row * kTopKBlocks + blk) * kTopK;
        float* ov = blk_vals + ((int64_t)row * kTopKBlocks + blk) * kTopK;
        float tv[4];
        int32_t ti[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tv[j] = wtop_v[lane + 32 * j];
            ti[j] = wtop_i[lane + 32 * j];
        }
        for (int k = 0; k < kTopK; ++k) {
            float bv = -INFINITY;
            int bj = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (tv[j] > bv) { bv = tv[j]; bj = j; }
            }
            float wbv = bv;
            int wlane = lane;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                const float ovx = __shfl_xor_sync(0xFFFFFFFFu, wbv, m);
                const int ol = __shfl_xor_sync(0xFFFFFFFFu, wlane, m);
                if (ovx > wbv) { wbv = ovx; wlane = ol; }
            }
            const int32_t win_id = __shfl_sync(0xFFFFFFFFu, ti[bj], wlane);
            if (lane == 0) {
                ov[k] = wbv;
                oi[k] = win_id;
            }
            if (lane == wlane) {
                if (bj == 0) tv[0] = -INFINITY;
                else if (bj == 1) tv[1] = -INFINITY;
                else if (bj == 2) tv[2] = -INFINITY;
                else tv[3] = -INFINITY;
            }
        }
    }
}

// Stage 2: Merge kTopKBlocks * 16 candidates -> exact top-16 per row (grid = K, block = 256)
__global__ void d2_topk16_stage2_kernel(const int32_t* blk_ids, const float* blk_vals,
                                        int32_t* out_ids, float* out_vals, int K) {
    const int row = blockIdx.x;
    if (row >= K) return;
    const int N = kTopKBlocks * kTopK; // 2048
    const int32_t* bi = blk_ids + (int64_t)row * N;
    const float* bv = blk_vals + (int64_t)row * N;

    __shared__ float sv[2048];
    __shared__ int32_t si[2048];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sv[i] = bv[i];
        si[i] = bi[i];
    }
    __syncthreads();

    __shared__ float wv[8];
    __shared__ int32_t wi[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int k = 0; k < kTopK; ++k) {
        float lv = -INFINITY;
        int li = -1;
        for (int i = threadIdx.x; i < N; i += blockDim.x) {
            if (sv[i] > lv) { lv = sv[i]; li = i; }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, m);
            int oi = __shfl_xor_sync(0xFFFFFFFFu, li, m);
            if (ov > lv) { lv = ov; li = oi; }
        }
        if (lane == 0) { wv[warp] = lv; wi[warp] = li; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv_g = -INFINITY;
            int bi_g = 0;
            for (int w = 0; w < 8; ++w) {
                if (wv[w] > bv_g) { bv_g = wv[w]; bi_g = wi[w]; }
            }
            out_vals[row * kTopK + k] = bv_g;
            out_ids[row * kTopK + k] = si[bi_g];
            sv[bi_g] = -INFINITY;
        }
        __syncthreads();
    }
}

// Dequantize one element of a raw (non-split) Q8_0 row (34 bytes per 32 elements)
__device__ __forceinline__ float d2_q8_elem(const uint8_t* row_ptr, int col) {
    const int blk = col >> 5;
    const int sub = col & 31;
    const uint8_t* b = row_ptr + blk * 34;
    const __half dh = *reinterpret_cast<const __half*>(b);
    const int8_t q = *reinterpret_cast<const int8_t*>(b + 2 + sub);
    return __half2float(dh) * (float)q;
}

struct d2_sample_params {
    float temperature = 0.0f;
    float min_p = 0.0f;
    float unary_softcap = 0.0f;
    uint32_t use_sampling = 0;
    uint64_t seed = 0;
};

__device__ __forceinline__ float d2_splitmix_u01(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x = x ^ (x >> 31);
    return ((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

// Walk through K slots with rank-256 Q8_0 predecessor/successor codebooks.
// At temperature zero this is the original greedy path. At nonzero temperature it
// samples each step from the softmax over the 16 selector scores and records that
// sparse q distribution for exact speculative rejection sampling in the target.
// Launch <<<1, 512>>> (16 warps, 1 warp per candidate c = 0..15).
__global__ void d2_selector_walk_kernel(const int32_t* cand_ids, const float* unary_vals,
                                        const float* h_proj, const uint8_t* pred_cb,
                                        const uint8_t* succ_cb, const int32_t* anchor_ptr,
                                        const d2_sample_params* sample_params,
                                        int32_t* out_q_ids, float* out_q_probs,
                                        uint32_t* out_drafts, int K) {
    const int c = threadIdx.x >> 5;   // 0..15
    const int lane = threadIdx.x & 31;
    const int64_t cb_rb = (kRank / 32) * 34; // 272 bytes per row

    __shared__ int32_t s_prev;
    __shared__ float s_scores[kTopK];
    __shared__ float s_probs[kTopK];
    if (threadIdx.x == 0) s_prev = *anchor_ptr;
    __syncthreads();

    const bool stochastic = sample_params && sample_params->use_sampling && sample_params->temperature > 0.0f;
    const float inv_t = stochastic ? (1.0f / fmaxf(sample_params->temperature, 1e-5f)) : 1.0f;
    const uint64_t seed = sample_params ? sample_params->seed : 0;

    for (int s = 0; s < K; ++s) {
        const int32_t prev = s_prev;
        const int32_t cid = cand_ids[s * kTopK + c];
        const uint8_t* p_row = pred_cb + (int64_t)prev * cb_rb;
        const uint8_t* s_row = succ_cb + (int64_t)cid * cb_rb;
        const float* hp = h_proj + (int64_t)s * kRank;

        float dot = 0.0f;
        for (int r = lane; r < kRank; r += 32) {
            dot = fmaf(d2_q8_elem(p_row, r) * hp[r], d2_q8_elem(s_row, r), dot);
        }
        dot = d2_warp_sum(dot);
        if (lane == 0) {
            float unary = unary_vals[s * kTopK + c];
            const float cap = sample_params ? sample_params->unary_softcap : 0.0f;
            if (cap > 0.0f) unary = cap * tanhf(unary / cap);
            s_scores[c] = unary + dot;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float mx = -INFINITY;
            for (int j = 0; j < kTopK; ++j) mx = fmaxf(mx, s_scores[j]);
            float sum = 0.0f;
            if (stochastic) {
                for (int j = 0; j < kTopK; ++j) sum += __expf((s_scores[j] - mx) * inv_t);
            }
            float bv = -INFINITY;
            int bc = 0;
            for (int j = 0; j < kTopK; ++j) {
                const float q = stochastic ? (__expf((s_scores[j] - mx) * inv_t) / sum) : 0.0f;
                s_probs[j] = stochastic ? q : 0.0f;
                if (s_scores[j] > bv) { bv = s_scores[j]; bc = j; }
            }
            int win_c = bc;
            if (stochastic) {
                const float mp = sample_params->min_p;
                if (mp > 0.0f && mp < 1.0f) {
                    const float qmax = s_probs[bc];
                    float keep_sum = 0.0f;
                    for (int j = 0; j < kTopK; ++j) {
                        if (s_probs[j] < mp * qmax) s_probs[j] = 0.0f;
                        keep_sum += s_probs[j];
                    }
                    if (keep_sum > 0.0f) {
                        for (int j = 0; j < kTopK; ++j) s_probs[j] /= keep_sum;
                    }
                }
                const float u = d2_splitmix_u01(seed ^ ((uint64_t)s * 0x517cc1b727220a95ull));
                float cdf_sum = 0.0f;
                for (int j = 0; j < kTopK; ++j) cdf_sum += s_probs[j];
                const float cutoff = u * cdf_sum;
                float acc = 0.0f;
                int last_nonzero = bc;
                for (int j = 0; j < kTopK; ++j) {
                    if (s_probs[j] > 0.0f) last_nonzero = j;
                    acc += s_probs[j];
                    if (cutoff <= acc && s_probs[j] > 0.0f) { win_c = j; break; }
                    if (j == kTopK - 1) win_c = last_nonzero;
                }
            } else {
                for (int j = 0; j < kTopK; ++j) s_probs[j] = 0.0f;
                s_probs[bc] = 1.0f;
            }
            const int32_t win = cand_ids[s * kTopK + win_c];
            s_prev = win;
            out_drafts[s] = (uint32_t)win;
        }
        __syncthreads();

        if (out_q_ids && out_q_probs && threadIdx.x < kTopK) {
            const int j = threadIdx.x;
            out_q_ids[s * kTopK + j] = cand_ids[s * kTopK + j];
            out_q_probs[s * kTopK + j] = s_probs[j];
        }
        __syncthreads();
    }
}

} // namespace ember::spec::dflash2
