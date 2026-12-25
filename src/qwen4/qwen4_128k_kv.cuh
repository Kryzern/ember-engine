#pragma once
// Ember Qwen4-35B-A3B 128K High-Speed Context Engine:
//   - Per-32-dim Q4_0 KV Cache (virtually lossless, 1.8x smaller than Q8_0, 3.6x smaller than FP16):
//       * Linear device cache when it fits; otherwise a 64K device ring and mapped archive.
//   - Qwen4 Native QSA Sparse Indexer (config.json: compress_ratio=4):
//       * 32,768 compressed 4-token blocks in VRAM (40.6 MiB total across all 10 QSA layers)
//       * Verify routes independently per token; prefill routes from each group's first token.

#include "qwen4_mtp_spec.cuh"

namespace ember::qwen4 {

constexpr int kHotKvLen     = 65536; // 64K hot VRAM ring (~380 MiB Q4): 0 PCIe up to 64K ctx on 12.99 GiB King!
constexpr int kHotKvMask    = kHotKvLen - 1;
constexpr int kLocalAttnLen = 1536;  // Dense local attention window (latest 1,536 tokens); older tokens use true Global Top-K QSA!
constexpr int kMtpKvLen     = 4096;  // 4K hot VRAM ring for MTP (2.4 MiB in Q4_0)
constexpr int kMtpKvMask    = kMtpKvLen - 1;
constexpr int kIdxCompRatio = 4;
constexpr int kMaxIdxBlocks = 32768; // 131,072 / 4
constexpr int kIdxTopBlocks = 1024;  // QSA spec is 2048/4 = 512; 1024 (2x budget) measured best: exact-recall 105/108 vs 93 (512) vs 73 (old 256+max) on 6-76K needle sweep, ~-10% decode past 30K
constexpr int kKvSplits     = 32;    // 64 concurrent CTAs saturating all 70 SMs & PCIe 3.0 x16!
// Each prefill group routes from its FIRST query, never a future token.
constexpr int kRouteSpan = 16;
constexpr int kRouteGroups = 64 / kRouteSpan;
constexpr int kRouteRows   = 8; // per-row routing scratch for the widest verification batch
static_assert(kRouteGroups >= 3 && kRouteSpan % 8 == 0 && 64 % kRouteSpan == 0);

struct Qwen4Kv128K {
    int max_seq = 131072;
    int hot_len = kHotKvLen;

    // Device Q4_0 cache:
    //   kq/vq: [layer, slot, 32] uint32_t (256 nibbles packed = 128 bytes/head)
    //   ks/vs: [layer, slot, 8]  half     (8 per-32-dim group scales = 16 bytes/head)
    uint32_t *d_hot_kq = nullptr, *d_hot_vq = nullptr;
    half     *d_hot_ks = nullptr, *d_hot_vs = nullptr;
    uint32_t *d_mtp_kq = nullptr, *d_mtp_vq = nullptr;
    half     *d_mtp_ks = nullptr, *d_mtp_vs = nullptr;

    // Full 128K Q4_0 archive in CUDA-mapped pinned host RAM (0.70 GiB RAM, 0 VRAM!)
    void     *h_ram_kv_pin = nullptr;
    uint32_t *d_ram_kq = nullptr, *d_ram_vq = nullptr;
    half     *d_ram_ks = nullptr, *d_ram_vs = nullptr;

    // Native QSA Sparse Indexer cache in VRAM (40.6 MiB for all 128K tokens across 10 layers!)
    int8_t  *d_idx_kq   = nullptr; // [10, 32768, 128]
    half    *d_idx_ks   = nullptr; // [10, 32768]
    float   *d_idx_qk_m = nullptr; // [M_MAX, 640] workspace
    int32_t *d_sel_blk  = nullptr; // [M_MAX, kIdxTopBlocks] selected compressed block IDs
    float   *d_blk_sc   = nullptr; // [M_MAX, kMaxIdxBlocks] temporary block scores

    // FlashDecoding partial buffers and per-route staging for mapped KV.
    float    *d_part_o    = nullptr;
    float    *d_part_ml   = nullptr;
    uint32_t *d_stage_kq  = nullptr; // [kIdxTopBlocks*4, 2, 32] = 256 KB
    uint32_t *d_stage_vq  = nullptr; // [kIdxTopBlocks*4, 2, 32] = 256 KB
    half     *d_stage_ks  = nullptr; // [kIdxTopBlocks*4, 2, 8]  = 32 KB
    half     *d_stage_vs  = nullptr; // [kIdxTopBlocks*4, 2, 8]  = 32 KB
    int32_t  *d_stage_tok = nullptr; // [kIdxTopBlocks*4]        = 4 KB

    bool init(int max_ctx, int m_max = 8) {
        max_seq = max_ctx;
        auto av = [](auto** p, size_t b) -> bool {
            if (cudaMalloc(p, b) != cudaSuccess) return false;
            cudaMemset(*p, 0, b);
            return true;
        };
        if (!av(&d_mtp_kq, (size_t)kMtpKvLen * 2 * 32 * 4))       return false;
        if (!av(&d_mtp_vq, (size_t)kMtpKvLen * 2 * 32 * 4))       return false;
        if (!av(&d_mtp_ks, (size_t)kMtpKvLen * 2 * 8 * 2))        return false;
        if (!av(&d_mtp_vs, (size_t)kMtpKvLen * 2 * 8 * 2))        return false;

        int max_blks = (max_seq + kIdxCompRatio - 1) / kIdxCompRatio;
        if (max_blks < 1) max_blks = 1;
        if (!av(&d_idx_kq,   (size_t)10 * max_blks * 128))              return false;
        if (!av(&d_idx_ks,   (size_t)10 * max_blks * 2))                return false;
        if (!av(&d_idx_qk_m, (size_t)m_max * 640 * 4))                  return false;
        if (!av(&d_sel_blk,  (size_t)kRouteRows * kIdxTopBlocks * 4)) return false;
        if (!av(&d_blk_sc,   (size_t)kRouteRows * max_blks * 4))      return false;
        size_t part_slots = std::max((size_t)m_max * 16 * 8, (size_t)8 * 16 * kKvSplits);
        if (!av(&d_part_o,    part_slots * 256 * 4))                    return false;
        if (!av(&d_part_ml,   part_slots * 2 * 4))                      return false;
        // Plan once, after weights, drafter and scratch, before graph capture.
        // Leave room for graph instantiation and desktop fluctuations under WDDM.
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return false;
        constexpr size_t reserve = 448ull << 20;
        constexpr size_t bytes_per_token = 10 * 2 * 2 * (32 * 4 + 8 * 2);
        if (max_seq > kHotKvLen && free_bytes >= reserve + bytes_per_token * max_seq &&
            !std::getenv("EMBER_QWEN4_MAPPED_KV")) hot_len = max_seq;
        if (!av(&d_hot_kq, (size_t)10 * hot_len * 2 * 32 * 4)) return false;
        if (!av(&d_hot_vq, (size_t)10 * hot_len * 2 * 32 * 4)) return false;
        if (!av(&d_hot_ks, (size_t)10 * hot_len * 2 * 8 * 2)) return false;
        if (!av(&d_hot_vs, (size_t)10 * hot_len * 2 * 8 * 2)) return false;

        // Allocate full max_seq Q4_0 archive in CUDA-mapped pinned host RAM (0 VRAM!)
        if (max_seq > hot_len) {
            constexpr size_t staged = kRouteGroups * kIdxTopBlocks * 4;
            if (!av(&d_stage_kq,  staged * 2 * 32 * 4)) return false;
            if (!av(&d_stage_vq,  staged * 2 * 32 * 4)) return false;
            if (!av(&d_stage_ks,  staged * 2 * 8 * 2))  return false;
            if (!av(&d_stage_vs,  staged * 2 * 8 * 2))  return false;
            if (!av(&d_stage_tok, staged * 4))          return false;
            size_t q_bytes = (size_t)10 * max_seq * 2 * 32 * 4;
            size_t s_bytes = (size_t)10 * max_seq * 2 * 8 * 2;
            size_t total   = 2 * q_bytes + 2 * s_bytes;
            if (cudaHostAlloc(&h_ram_kv_pin, total, cudaHostAllocMapped) != cudaSuccess) {
                std::fprintf(stderr, "[kv128k] cudaHostAllocMapped(%.2f GiB) failed!\n", total / (double)(1ULL << 30));
                return false;
            }
            void* d_base = nullptr;
            cudaHostGetDevicePointer(&d_base, h_ram_kv_pin, 0);
            uint8_t* bp = static_cast<uint8_t*>(d_base);
            d_ram_kq = reinterpret_cast<uint32_t*>(bp);                bp += q_bytes;
            d_ram_vq = reinterpret_cast<uint32_t*>(bp);                bp += q_bytes;
            d_ram_ks = reinterpret_cast<half*>(bp);                    bp += s_bytes;
            d_ram_vs = reinterpret_cast<half*>(bp);
            std::fprintf(stderr, "[kv128k] ready: max_ctx=%d (hot %d VRAM Q4 + %.2f GiB mapped-RAM Q4 + %.1f MiB VRAM indexer)\n",
                         max_seq, kHotKvLen, total / (double)(1ULL << 30),
                         ((size_t)10 * max_blks * 130) / 1048576.0);
        } else {
            std::fprintf(stderr, "[kv128k] linear device KV: %d positions, %.1f MiB, no mapped archive\n",
                         max_seq, hot_len * bytes_per_token / 1048576.0);
        }
        return true;
    }

    // Restore hot VRAM ring slots [start_pos .. end_pos) from 128K RAM archive (used by prefix cache restore!)
    void restore_hot_from_ram(int start_pos, int end_pos, cudaStream_t stream) {
        if (!d_ram_kq || end_pos <= start_pos) return;
        if (end_pos - start_pos > kHotKvLen) start_pos = end_pos - kHotKvLen;
        for (int qi = 0; qi < 10; ++qi) {
            size_t hot_off_q = (size_t)qi * kHotKvLen * 2 * 32;
            size_t hot_off_s = (size_t)qi * kHotKvLen * 2 * 8;
            size_t ram_off_q = (size_t)qi * max_seq   * 2 * 32;
            size_t ram_off_s = (size_t)qi * max_seq   * 2 * 8;
            int p = start_pos;
            while (p < end_pos) {
                int slot = p & kHotKvMask;
                int chunk = std::min(end_pos - p, kHotKvLen - slot);
                cudaMemcpyAsync(d_hot_kq + hot_off_q + (size_t)slot * 64,
                                d_ram_kq + ram_off_q + (size_t)p * 64,
                                (size_t)chunk * 64 * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(d_hot_vq + hot_off_q + (size_t)slot * 64,
                                d_ram_vq + ram_off_q + (size_t)p * 64,
                                (size_t)chunk * 64 * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(d_hot_ks + hot_off_s + (size_t)slot * 16,
                                d_ram_ks + ram_off_s + (size_t)p * 16,
                                (size_t)chunk * 16 * sizeof(half), cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(d_hot_vs + hot_off_s + (size_t)slot * 16,
                                d_ram_vs + ram_off_s + (size_t)p * 16,
                                (size_t)chunk * 16 * sizeof(half), cudaMemcpyDeviceToDevice, stream);
                p += chunk;
            }
        }
    }
};

// 1. QSA QKV Prep with per-32-dim Q4_0 quantization -> writes Hot VRAM ring AND (if allocated) 128K mapped RAM!
template <int M, int HOT_MASK>
__global__ void q4_qsa_prep_qkv_q4_m_kernel(
    const float* __restrict__    q_raw_m,  // [M, 8192]
    const float* __restrict__    k_raw_m,  // [M, 512]
    const float* __restrict__    v_raw_m,  // [M, 512]
    const uint16_t* __restrict__ q_norm_w, // [256] (1+w)
    const uint16_t* __restrict__ k_norm_w, // [256] (1+w)
    float* __restrict__          q_out_m,  // [M, 4096]
    float* __restrict__          g_out_m,  // [M, 4096]
    uint32_t* __restrict__       hot_kq,   // [HOT_LEN, 2, 32]
    half* __restrict__           hot_ks,   // [HOT_LEN, 2, 8]
    uint32_t* __restrict__       hot_vq,   // [HOT_LEN, 2, 32]
    half* __restrict__           hot_vs,   // [HOT_LEN, 2, 8]
    uint32_t* __restrict__       ram_kq,   // [max_seq, 2, 32] or nullptr
    half* __restrict__           ram_ks,   // [max_seq, 2, 8]  or nullptr
    uint32_t* __restrict__       ram_vq,
    half* __restrict__           ram_vs,
    const int32_t* __restrict__  d_pos,
    float eps, const int* valid_rows = nullptr) {
    int blk  = blockIdx.x; // 0..15=Q heads, 16..17=KV heads
    int m    = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    if (!q_raw_m && blk < 16) return;
    int pos  = (*d_pos) + m;
    int lane = threadIdx.x & 31; // 8 elems/lane -> 256

    if (blk < 16) {
        const float* qr = q_raw_m + (size_t)m * 8192 + blk * 512;
        float* qo = q_out_m + (size_t)m * 4096 + blk * 256;
        float* go = g_out_m + (size_t)m * 4096 + blk * 256;
        float v[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            v[i] = qr[d];
            go[d] = qr[256 + d];
            sq += v[i] * v[i];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
        __shared__ float sqs[256];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            sqs[d] = v[i] * inv * (1.0f + bf16_val(q_norm_w[d]));
        }
        __syncwarp();
        if (lane < 32) {
            float x0 = sqs[lane], x1 = sqs[lane + 32];
            float freq = 1.0f / powf(10000000.0f, (2.0f * (float)lane) / 64.0f);
            float ang  = (float)qwen4_mrope_pos(pos, lane) * freq;
            float c = cosf(ang), s = sinf(ang);
            sqs[lane] = x0 * c - x1 * s;
            sqs[lane + 32] = x1 * c + x0 * s;
        }
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 8; ++i) qo[lane * 8 + i] = sqs[lane * 8 + i];
    } else {
        int hkv = blk - 16;
        const float* kr = k_raw_m + (size_t)m * 512 + hkv * 256;
        const float* vr = v_raw_m + (size_t)m * 512 + hkv * 256;
        float kv[8], vv[8];
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            kv[i] = kr[d];
            vv[i] = vr[d];
            sq += kv[i] * kv[i];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv = rsqrtf(sq * (1.0f / 256.0f) + eps);
        __shared__ float sk[256];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane * 8 + i;
            sk[d] = kv[i] * inv * (1.0f + bf16_val(k_norm_w[d]));
        }
        __syncwarp();
        if (lane < 32) {
            float x0 = sk[lane], x1 = sk[lane + 32];
            float freq = 1.0f / powf(10000000.0f, (2.0f * (float)lane) / 64.0f);
            float ang  = (float)qwen4_mrope_pos(pos, lane) * freq;
            float c = cosf(ang), s = sinf(ang);
            sk[lane] = x0 * c - x1 * s;
            sk[lane + 32] = x1 * c + x0 * s;
        }
        __syncwarp();

        // Per-32-dim Q4_0 quantization: 4 lanes (sub=0..3) form 1 group g = lane >> 2 (0..7)
        float kamax = 0.0f, vamax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i] = sk[lane * 8 + i];
            kamax = fmaxf(kamax, fabsf(kv[i]));
            vamax = fmaxf(vamax, fabsf(vv[i]));
        }
        // Reduce max across the 4 lanes of group g (xor 1, xor 2)
        kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, 1));
        kamax = fmaxf(kamax, __shfl_xor_sync(0xFFFFFFFFu, kamax, 2));
        vamax = fmaxf(vamax, __shfl_xor_sync(0xFFFFFFFFu, vamax, 1));
        vamax = fmaxf(vamax, __shfl_xor_sync(0xFFFFFFFFu, vamax, 2));

        float ksc = (kamax > 1e-8f) ? (kamax * (1.0f / 7.0f)) : 0.0f;
        float vsc = (vamax > 1e-8f) ? (vamax * (1.0f / 7.0f)) : 0.0f;
        float kinv = (ksc > 0.0f) ? (1.0f / ksc) : 0.0f;
        float vinv = (vsc > 0.0f) ? (1.0f / vsc) : 0.0f;

        uint32_t pk = 0u, pv = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t qk = (uint32_t)(max(-7, min(7, __float2int_rn(kv[i] * kinv))) + 8);
            uint32_t qv = (uint32_t)(max(-7, min(7, __float2int_rn(vv[i] * vinv))) + 8);
            pk |= (qk << (i * 4));
            pv |= (qv << (i * 4));
        }

        int g = lane >> 2;
        const bool linear = HOT_MASK == kHotKvMask && !ram_kq;
        int hot_slot = (linear ? pos : (pos & HOT_MASK)) * 2 + hkv;
        hot_kq[(size_t)hot_slot * 32 + lane] = pk;
        hot_vq[(size_t)hot_slot * 32 + lane] = pv;
        if ((lane & 3) == 0) {
            hot_ks[(size_t)hot_slot * 8 + g] = __float2half_rn(ksc);
            hot_vs[(size_t)hot_slot * 8 + g] = __float2half_rn(vsc);
        }
        if (ram_kq) {
            size_t rslot = (size_t)pos * 2 + hkv;
            ram_kq[rslot * 32 + lane] = pk;
            ram_vq[rslot * 32 + lane] = pv;
            if ((lane & 3) == 0) {
                ram_ks[rslot * 8 + g] = __float2half_rn(ksc);
                ram_vs[rslot * 8 + g] = __float2half_rn(vsc);
            }
        }
    }
}

// 2. Native QSA Indexer: update compressed 4:1 block key cache in VRAM!
template <int M>
__global__ void q4_qsa_idx_prep_m_kernel(
    float* __restrict__          idx_qk_m, // [M, 640] in/out (first 512=4x128 Q, last 128=K)
    const uint16_t* __restrict__ q_ln_bf16,// [128] (1+w)
    const uint16_t* __restrict__ k_ln_bf16,// [128] (1+w)
    int8_t* __restrict__         idx_kq,   // [max_blks, 128]
    half* __restrict__           idx_ks,   // [max_blks]
    const int32_t* __restrict__  d_pos,
    float eps, const int* valid_rows = nullptr) {
    int b    = blockIdx.x; // 0..3=Q, 4=K
    int m    = blockIdx.y;
    const int rows = valid_rows ? *valid_rows : M;
    if (m >= rows) return;
    int pos  = (*d_pos) + m;
    int lane = threadIdx.x & 31;
    float* ptr = idx_qk_m + (size_t)m * 640 + b * 128;
    const uint16_t* w = (b < 4) ? q_ln_bf16 : k_ln_bf16;
    float v[4]; float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = ptr[lane * 4 + i]; sq += v[i] * v[i]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    __shared__ float sv[128];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane * 4 + i;
        sv[d] = v[i] * inv * (1.0f + bf16_val(w[d]));
    }
    __syncwarp();
    if (lane < 16) {
        float x0 = sv[lane], x1 = sv[lane + 16];
        float freq = 1.0f / powf(10000000.0f, (2.0f * (float)lane) / 32.0f);
        float ang  = (float)qwen4_mrope_pos_1d(pos) * freq;
        float c = cosf(ang), s = sinf(ang);
        sv[lane] = x0 * c - x1 * s; sv[lane + 16] = x1 * c + x0 * s;
    }
    __syncwarp();
    if (b < 4) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) ptr[lane * 4 + i] = sv[lane * 4 + i];
    } else {
        if (((pos & 3) != 3) && (m != rows - 1)) return;
        int blk_id = pos >> 2;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { v[i] = sv[lane * 4 + i]; amax = fmaxf(amax, fabsf(v[i])); }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float sc = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        int8_t* dst = idx_kq + (size_t)blk_id * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = (int8_t)max(-127, min(127, __float2int_rn(v[i] * inv_s)));
        if (lane == 0) idx_ks[blk_id] = __float2half_rn(sc);
    }
}

// 3. Score older compressed blocks in VRAM (exits immediately when seq_len <= kLocalAttnLen!)
// M_SPAN is the stride between causal routing queries.
template <int M_SCORE, int M_SPAN = 1>
__global__ void q4_qsa_idx_score_m_kernel(
    const float* __restrict__   idx_qk_m, // [M, 640]
    const int8_t* __restrict__  idx_kq,   // [max_blks, 128]
    const half* __restrict__    idx_ks,   // [max_blks]
    float* __restrict__         blk_sc_m, // [M_SCORE, max_blks]
    const int32_t* __restrict__ d_pos,
    int max_blks) {
    int m = blockIdx.y;
    int seq_len = (*d_pos) + m * M_SPAN + 1;
    if (seq_len <= kLocalAttnLen + kIdxTopBlocks * 4) return;
    int n_old_blks = (seq_len - kLocalAttnLen + kIdxCompRatio - 1) >> 2;
    int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
    int total_warps = gridDim.x * 8;
    int lane = threadIdx.x & 31;

    const float* q0 = idx_qk_m + (size_t)m * M_SPAN * 640;
    // Hoist all 4 Q heads (16 floats) into registers once before scanning up to 32K blocks!
    float4 qv0 = *reinterpret_cast<const float4*>(q0 + 0 * 128 + lane * 4);
    float4 qv1 = *reinterpret_cast<const float4*>(q0 + 1 * 128 + lane * 4);
    float4 qv2 = *reinterpret_cast<const float4*>(q0 + 2 * 128 + lane * 4);
    float4 qv3 = *reinterpret_cast<const float4*>(q0 + 3 * 128 + lane * 4);
    for (int blk_id = warp_global; blk_id < n_old_blks; blk_id += total_warps) {
        const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(idx_kq + (size_t)blk_id * 128 + lane * 4));
        const float k0 = (float)(int8_t)(pk);
        const float k1 = (float)(int8_t)(pk >> 8);
        const float k2 = (float)(int8_t)(pk >> 16);
        const float k3 = (float)(int8_t)(pk >> 24);
        const float ksc = __half2float(__ldg(idx_ks + blk_id));

        // QSA spec (Eq. 15): I_ib = sum_h ReLU(<q_i^h, k_b>)
        float d0 = qv0.x*k0 + qv0.y*k1 + qv0.z*k2 + qv0.w*k3;
        float d1 = qv1.x*k0 + qv1.y*k1 + qv1.z*k2 + qv1.w*k3;
        float d2 = qv2.x*k0 + qv2.y*k1 + qv2.z*k2 + qv2.w*k3;
        float d3 = qv3.x*k0 + qv3.y*k1 + qv3.z*k2 + qv3.w*k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xFFFFFFFFu, d0, off);
            d1 += __shfl_xor_sync(0xFFFFFFFFu, d1, off);
            d2 += __shfl_xor_sync(0xFFFFFFFFu, d2, off);
            d3 += __shfl_xor_sync(0xFFFFFFFFu, d3, off);
        }
        if (lane == 0) {
            float best_h = fmaxf(d0 * ksc, 0.0f) + fmaxf(d1 * ksc, 0.0f)
                         + fmaxf(d2 * ksc, 0.0f) + fmaxf(d3 * ksc, 0.0f);
            blk_sc_m[(size_t)m * max_blks + blk_id] = best_h;
        }
    }
}

// Radix-select nonnegative QSA scores, then compact in block-ID order. An
// atomic append at an approximate threshold can drop a better block and even
// reorder the FP32 reduction between two greedy runs of the same prompt.
template <int M_SCORE, int M_SPAN = 1>
__global__ void q4_qsa_idx_select_top_m_kernel(
    const float* __restrict__   blk_sc_m,
    int32_t* __restrict__       sel_blk_m,
    const int32_t* __restrict__ d_pos,
    int max_blks) {
    int m = blockIdx.x;
    int seq_len = (*d_pos) + m * M_SPAN + 1;
    if (seq_len <= kLocalAttnLen) return;
    int n_old_blks = (seq_len - kLocalAttnLen + kIdxCompRatio - 1) >> 2;
    const float* sc = blk_sc_m + (size_t)m * max_blks;
    int32_t* out = sel_blk_m + (size_t)m * kIdxTopBlocks;
    const int tid = threadIdx.x;

    if (n_old_blks <= kIdxTopBlocks) {
        for (int b = tid; b < kIdxTopBlocks; b += blockDim.x) {
            out[b] = (b < n_old_blks) ? b : -1;
        }
        return;
    }

    constexpr int kSinkBlks = 16; // Always keep first 64 tokens (system prompt / attention sinks / header)
    constexpr int kNeed     = kIdxTopBlocks - kSinkBlks;
    if (tid < kSinkBlks) out[tid] = tid;

    __shared__ int hist[256], rank;
    __shared__ unsigned int cutoff;
    if (!tid) { cutoff = 0; rank = kNeed; }
    const int lane = tid & 31, warp = tid >> 5;
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned prefix = cutoff;
        for (int i = kSinkBlks + tid; i < n_old_blks; i += 256) {
            unsigned bits = __float_as_uint(sc[i]);
            if ((bits & mask) == prefix) atomicAdd(&hist[(bits >> shift) & 255], 1);
        }
        __syncthreads();
        if (warp == 0) {
            int remaining = rank;
            for (int high = 255; high >= 0; high -= 32) {
                int freq = hist[high - lane], sum = freq;
                for (int d = 1; d < 32; d <<= 1) {
                    int v = __shfl_up_sync(0xffffffffu, sum, d);
                    if (lane >= d) sum += v;
                }
                int total = __shfl_sync(0xffffffffu, sum, 31);
                if (remaining <= total) {
                    if (remaining > sum - freq && remaining <= sum) {
                        cutoff = prefix | ((unsigned)(high - lane) << shift);
                        rank = remaining - (sum - freq);
                    }
                    break;
                }
                remaining -= total;
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const int span = (n_old_blks - kSinkBlks + 7) / 8;
    const int first = kSinkBlks + warp * span, end = min(first + span, n_old_blks);
    int better = 0, equal = 0;
    for (int i = first + lane; i < end; i += 32) {
        unsigned b = __float_as_uint(sc[i]);
        better += b > cutoff;
        equal += b == cutoff;
    }
    better = __reduce_add_sync(0xffffffffu, better);
    equal = __reduce_add_sync(0xffffffffu, equal);
    if (!lane) { hist[warp] = better; hist[warp + 8] = equal; }
    __syncthreads();
    int dst = kSinkBlks, tie = kIdxTopBlocks - rank;
    for (int w = 0; w < warp; ++w) { dst += hist[w]; tie += hist[w + 8]; }
    const unsigned before = (1u << lane) - 1;
    for (int base = first; base < end; base += 32) {
        int i = base + lane;
        unsigned b = i < end ? __float_as_uint(sc[i]) : 0;
        unsigned gt = __ballot_sync(0xffffffffu, i < end && b > cutoff);
        unsigned eq = __ballot_sync(0xffffffffu, i < end && b == cutoff);
        if (gt & (1u << lane)) out[dst + __popc(gt & before)] = i;
        int t = tie + __popc(eq & before);
        if ((eq & (1u << lane)) && t < kIdxTopBlocks) out[t] = i;
        dst += __popc(gt);
        tie += __popc(eq);
    }
}

// 4a. 24:1 M-SHARED x 8-GQA FlashDecoding Split-K Q4_0 Causal Attention!
// Processes M_BLK consecutive tokens (1, 3, or 4) in ONE block -> ALL M_BLK * 8 Q-heads share 1 VRAM/PCIe KV read!
// Grid: dim3(2 * kKvSplits, N_M_GROUPS), Block: 256 threads (8 warps = 8 Q-heads of hkv)
template <int M_TOTAL, int M_BLK, int HOT_LEN, int HOT_MASK>
__global__ __launch_bounds__(256)
void q4_qsa_attn_q4_128k_split_m_kernel(
    const float* __restrict__    q_m,       // [M_TOTAL, 4096]
    const uint32_t* __restrict__ hot_kq,    // [HOT_LEN, 2, 32]
    const half* __restrict__     hot_ks,    // [HOT_LEN, 2, 8]
    const uint32_t* __restrict__ hot_vq,    // [HOT_LEN, 2, 32]
    const half* __restrict__     hot_vs,    // [HOT_LEN, 2, 8]
    const uint32_t* __restrict__ ram_kq,    // [max_seq, 2, 32] or nullptr
    const half* __restrict__     ram_ks,    // [max_seq, 2, 8]  or nullptr
    const uint32_t* __restrict__ ram_vq,
    const half* __restrict__     ram_vs,
    const int32_t* __restrict__  sel_blk0,  // [M_TOTAL / M_BLK, kIdxTopBlocks]
    float* __restrict__          part_o,    // [M_TOTAL, 16, kKvSplits, 256]
    float* __restrict__          part_ml,   // [M_TOTAL, 16, kKvSplits, 2]
    const int32_t* __restrict__  d_pos,
    const int32_t* __restrict__  d_min_pos = nullptr) {
    const int hkv     = blockIdx.x / kKvSplits;
    const int sp      = blockIdx.x % kKvSplits;
    const int m_base  = blockIdx.y * M_BLK;
    const int pos0    = (*d_pos) + m_base;
    const int max_seq_len = pos0 + M_BLK;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int hq      = hkv * 8 + warp;

    // Prep already wrote *all* M_TOTAL rows, including later speculative rows.
    const bool linear = HOT_LEN == kHotKvLen && !ram_kq;
    const int vram_start = linear ? 0 : max(0, *d_pos + M_TOTAL - HOT_LEN);
    const int local_win  = (d_min_pos != nullptr) ? HOT_LEN : kLocalAttnLen;
    int hot_start = (max_seq_len > local_win) ? (max_seq_len - local_win) : 0;
    if (d_min_pos != nullptr) {
        int mp = *d_min_pos;
        if (mp > hot_start) hot_start = mp;
    }
    const bool has_hot = (hot_start + sp * 4) < max_seq_len;
    const bool has_sparse = (max_seq_len > kLocalAttnLen && sel_blk0 != nullptr && d_min_pos == nullptr);
    if (!has_hot && !has_sparse) {
        if (lane == 0) {
            #pragma unroll
            for (int k = 0; k < M_BLK; ++k) {
                size_t ml_off = ((size_t)((m_base + k) * 16 + hq) * kKvSplits + sp) * 2;
                part_ml[ml_off]     = -1e30f;
                part_ml[ml_off + 1] = 0.0f;
            }
        }
        return;
    }

    constexpr float inv_sqrt_dh = 0.0625f;
    float q_lo[M_BLK][4], q_hi[M_BLK][4];
    float acc_lo[M_BLK][4], acc_hi[M_BLK][4];
    float m_max[M_BLK], l_sum[M_BLK];
    #pragma unroll
    for (int k = 0; k < M_BLK; ++k) {
        const float* qptr = q_m + (size_t)(m_base + k) * 4096 + hq * 256;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            q_lo[k][i] = qptr[lane * 4 + i] * inv_sqrt_dh;
            q_hi[k][i] = qptr[128 + lane * 4 + i] * inv_sqrt_dh;
            acc_lo[k][i] = 0.0f;
            acc_hi[k][i] = 0.0f;
        }
        m_max[k] = -1e30f;
        l_sum[k] = 0.0f;
    }

    // Shared memory for 4 Q4_0 tokens: 1 KB K + 1 KB V + 256 B scales
    alignas(16) __shared__ uint32_t s_k[4][32];
    alignas(16) __shared__ uint32_t s_v[4][32];
    __shared__ float s_ks[4][8];
    __shared__ float s_vs[4][8];

    const int ld_b  = tid >> 6; // 0..3 (which token in 4-token batch)
    const int ld_w  = tid & 63; // 0..31 -> K, 32..63 -> V
    const int g_lo  = lane >> 3;        // 0..3
    const int g_hi  = 4 + (lane >> 3);  // 4..7
    const int w_lo  = lane >> 1;        // 0..15
    const int w_hi  = 16 + (lane >> 1); // 16..31
    const int shf   = (lane & 1) * 16;  // 0 or 16

    auto process_batch = [&](int t0, int count, bool check_causal) {
        __syncthreads();
        for (int b = 0; b < count; ++b) {
            uint32_t kw_lo = s_k[b][w_lo] >> shf;
            uint32_t kw_hi = s_k[b][w_hi] >> shf;
            float k0 = (float)((int)( kw_lo        & 0xFu) - 8);
            float k1 = (float)((int)((kw_lo >>  4) & 0xFu) - 8);
            float k2 = (float)((int)((kw_lo >>  8) & 0xFu) - 8);
            float k3 = (float)((int)((kw_lo >> 12) & 0xFu) - 8);
            float k4 = (float)((int)( kw_hi        & 0xFu) - 8);
            float k5 = (float)((int)((kw_hi >>  4) & 0xFu) - 8);
            float k6 = (float)((int)((kw_hi >>  8) & 0xFu) - 8);
            float k7 = (float)((int)((kw_hi >> 12) & 0xFu) - 8);
            float ks_l = s_ks[b][g_lo];
            float ks_h = s_ks[b][g_hi];

            uint32_t vw_lo = s_v[b][w_lo] >> shf;
            uint32_t vw_hi = s_v[b][w_hi] >> shf;
            float vs_l = s_vs[b][g_lo];
            float vs_h = s_vs[b][g_hi];
            float v0 = (float)((int)( vw_lo        & 0xFu) - 8) * vs_l;
            float v1 = (float)((int)((vw_lo >>  4) & 0xFu) - 8) * vs_l;
            float v2 = (float)((int)((vw_lo >>  8) & 0xFu) - 8) * vs_l;
            float v3 = (float)((int)((vw_lo >> 12) & 0xFu) - 8) * vs_l;
            float v4 = (float)((int)( vw_hi        & 0xFu) - 8) * vs_h;
            float v5 = (float)((int)((vw_hi >>  4) & 0xFu) - 8) * vs_h;
            float v6 = (float)((int)((vw_hi >>  8) & 0xFu) - 8) * vs_h;
            float v7 = (float)((int)((vw_hi >> 12) & 0xFu) - 8) * vs_h;

            int t = t0 + b;
            #pragma unroll
            for (int k = 0; k < M_BLK; ++k) {
                if (check_causal && t > pos0 + k) continue;
                float dot = (q_lo[k][0]*k0 + q_lo[k][1]*k1 + q_lo[k][2]*k2 + q_lo[k][3]*k3) * ks_l
                          + (q_hi[k][0]*k4 + q_hi[k][1]*k5 + q_hi[k][2]*k6 + q_hi[k][3]*k7) * ks_h;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                float nm = fmaxf(m_max[k], dot);
                float eo = expf(m_max[k] - nm);
                float ec = expf(dot - nm);
                l_sum[k] = l_sum[k] * eo + ec;
                m_max[k] = nm;
                acc_lo[k][0] = fmaf(ec, v0, acc_lo[k][0] * eo);
                acc_lo[k][1] = fmaf(ec, v1, acc_lo[k][1] * eo);
                acc_lo[k][2] = fmaf(ec, v2, acc_lo[k][2] * eo);
                acc_lo[k][3] = fmaf(ec, v3, acc_lo[k][3] * eo);
                acc_hi[k][0] = fmaf(ec, v4, acc_hi[k][0] * eo);
                acc_hi[k][1] = fmaf(ec, v5, acc_hi[k][1] * eo);
                acc_hi[k][2] = fmaf(ec, v6, acc_hi[k][2] * eo);
                acc_hi[k][3] = fmaf(ec, v7, acc_hi[k][3] * eo);
            }
        }
        __syncthreads();
    };

    // Part A: Hot VRAM ring (1 coalesced uint32_t load/thread loads BOTH K & V for 4 tokens!)
    for (int t0 = hot_start + sp * 4; t0 < max_seq_len; t0 += kKvSplits * 4) {
        int cnt = min(4, max_seq_len - t0);
        if (ld_b < cnt) {
            int slot = (linear ? t0 + ld_b : ((t0 + ld_b) & HOT_MASK)) * 2 + hkv;
            if (ld_w < 32) {
                s_k[ld_b][ld_w] = __ldg(hot_kq + (size_t)slot * 32 + ld_w);
                if (ld_w < 8) s_ks[ld_b][ld_w] = __half2float(__ldg(hot_ks + (size_t)slot * 8 + ld_w));
            } else {
                int vw = ld_w - 32;
                s_v[ld_b][vw] = __ldg(hot_vq + (size_t)slot * 32 + vw);
                if (vw < 8) s_vs[ld_b][vw] = __half2float(__ldg(hot_vs + (size_t)slot * 8 + vw));
            }
        }
        bool need_mask = (t0 + cnt > pos0 + 1);
        process_batch(t0, cnt, need_mask);
    }

    // Part B: Sparse older blocks (read from fast 16K VRAM ring if t >= vram_start, else 128K mapped RAM!)
    if (has_sparse) {
        const int blocks = min(kIdxTopBlocks, (hot_start + 3) >> 2);
        for (int bi = sp; bi < blocks; bi += kKvSplits) {
            int blk_id = sel_blk0[blockIdx.y * kIdxTopBlocks + bi];
            if (blk_id < 0) continue;
            int t0 = blk_id << 2;
            int cnt = min(4, hot_start - t0);
            if (cnt <= 0) continue;
            if (ld_b < cnt) {
                int tok_t = t0 + ld_b;
                if (tok_t >= vram_start) {
                    int slot = (linear ? tok_t : (tok_t & HOT_MASK)) * 2 + hkv;
                    if (ld_w < 32) {
                        s_k[ld_b][ld_w] = __ldg(hot_kq + (size_t)slot * 32 + ld_w);
                        if (ld_w < 8) s_ks[ld_b][ld_w] = __half2float(__ldg(hot_ks + (size_t)slot * 8 + ld_w));
                    } else {
                        int vw = ld_w - 32;
                        s_v[ld_b][vw] = __ldg(hot_vq + (size_t)slot * 32 + vw);
                        if (vw < 8) s_vs[ld_b][vw] = __half2float(__ldg(hot_vs + (size_t)slot * 8 + vw));
                    }
                } else if (ram_kq != nullptr) {
                    size_t rslot = (size_t)tok_t * 2 + hkv;
                    if (ld_w < 32) {
                        s_k[ld_b][ld_w] = ram_kq[rslot * 32 + ld_w];
                        if (ld_w < 8) s_ks[ld_b][ld_w] = __half2float(ram_ks[rslot * 8 + ld_w]);
                    } else {
                        int vw = ld_w - 32;
                        s_v[ld_b][vw] = ram_vq[rslot * 32 + vw];
                        if (vw < 8) s_vs[ld_b][vw] = __half2float(ram_vs[rslot * 8 + vw]);
                    }
                }
            }
            process_batch(t0, cnt, false);
        }
    }

    // Store partial accumulators & (m_max, l_sum) for all M_BLK tokens
    #pragma unroll
    for (int k = 0; k < M_BLK; ++k) {
        size_t base_idx = (size_t)((m_base + k) * 16 + hq) * kKvSplits + sp;
        float* po = part_o + base_idx * 256;
        *reinterpret_cast<float4*>(po + lane * 4)       = make_float4(acc_lo[k][0], acc_lo[k][1], acc_lo[k][2], acc_lo[k][3]);
        *reinterpret_cast<float4*>(po + 128 + lane * 4) = make_float4(acc_hi[k][0], acc_hi[k][1], acc_hi[k][2], acc_hi[k][3]);
        if (lane == 0) {
            part_ml[base_idx * 2]     = m_max[k];
            part_ml[base_idx * 2 + 1] = l_sum[k];
        }
    }
}

// 4b. FlashDecoding Split-K Reduction + sigmoid(gate) + o_proj.suh + 2x Hadamard-128 in registers!
template <int M, int SPLITS = kKvSplits>
__global__ __launch_bounds__(32)
void q4_qsa_attn_q8_128k_reduce_m_kernel(
    const float* __restrict__ part_o,    // [M, 16, SPLITS, 256]
    const float* __restrict__ part_ml,   // [M, 16, SPLITS, 2]
    const float* __restrict__ gate_m,    // [M, 4096]
    const half* __restrict__  o_suh,     // [4096] (if nullptr, writes FP32 to y_out_m)
    half* __restrict__        x_rot_m,   // [M, 4096]
    float* __restrict__       y_out_m) { // [M, 4096]
    const int hq   = blockIdx.x;
    const int m    = blockIdx.y;
    const int lane = threadIdx.x;

    size_t head_base = (size_t)(m * 16 + hq) * SPLITS;
    float gm = -1e30f;
    float sm[SPLITS], sl[SPLITS];
    #pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        float m_s = part_ml[(head_base + s) * 2];
        float l_s = part_ml[(head_base + s) * 2 + 1];
        sm[s] = m_s;
        sl[s] = l_s;
        if (l_s > 0.0f) gm = fmaxf(gm, m_s);
    }

    float acc_lo[4] = {0,0,0,0}, acc_hi[4] = {0,0,0,0};
    float gl = 0.0f;
    for (int s = 0; s < SPLITS; ++s) {
        if (sl[s] <= 0.0f) continue;
        float w = expf(sm[s] - gm);
        gl += sl[s] * w;
        const float* po = part_o + (head_base + s) * 256;
        float4 vlo = *reinterpret_cast<const float4*>(po + lane * 4);
        float4 vhi = *reinterpret_cast<const float4*>(po + 128 + lane * 4);
        acc_lo[0] = fmaf(w, vlo.x, acc_lo[0]); acc_lo[1] = fmaf(w, vlo.y, acc_lo[1]);
        acc_lo[2] = fmaf(w, vlo.z, acc_lo[2]); acc_lo[3] = fmaf(w, vlo.w, acc_lo[3]);
        acc_hi[0] = fmaf(w, vhi.x, acc_hi[0]); acc_hi[1] = fmaf(w, vhi.y, acc_hi[1]);
        acc_hi[2] = fmaf(w, vhi.z, acc_hi[2]); acc_hi[3] = fmaf(w, vhi.w, acc_hi[3]);
    }

    float inv_l = 1.0f / (gl + 1e-12f);
    const float* gptr = gate_m + (size_t)m * 4096 + hq * 256;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int dl = lane * 4 + i;
        int dh = 128 + dl;
        acc_lo[i] = (acc_lo[i] * inv_l) / (1.0f + expf(-gptr[dl]));
        acc_hi[i] = (acc_hi[i] * inv_l) / (1.0f + expf(-gptr[dh]));
    }

    if (o_suh != nullptr) {
        const half* sptr = o_suh + hq * 256;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc_lo[i] *= __half2float(sptr[lane * 4 + i]);
            acc_hi[i] *= __half2float(sptr[128 + lane * 4 + i]);
        }
        ember::exl3::warp_hadamard_128(acc_lo);
        ember::exl3::warp_hadamard_128(acc_hi);
        half* dst = x_rot_m + (size_t)m * 4096 + hq * 256;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[lane * 4 + i]       = __float2half_rn(acc_lo[i]);
            dst[128 + lane * 4 + i] = __float2half_rn(acc_hi[i]);
        }
    } else {
        float* yptr = y_out_m + (size_t)m * 4096 + hq * 256;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            yptr[lane * 4 + i]       = acc_lo[i];
            yptr[128 + lane * 4 + i] = acc_hi[i];
        }
    }
}

} // namespace ember::qwen4
