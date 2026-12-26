// Ember Muse-Glimmer-1.5-30B EXL3 CUDA-Graphed Streaming Worker (v2.2.0)
//
// Features:
//   - All 52 dense layers + lm_head in one contiguous VRAM arena; embed_tokens (2.51 GiB BF16)
//     in CUDA-mapped pinned host RAM (0 VRAM); vision tower skipped (lazy vision)
//   - Pure-VRAM hybrid KV cache: 39 lossless FP16 sliding-window (2048) rings + 13 global NoPE Q4_0
//   - Native EXL3 DFlash-2 block-16 speculative decoding (~1.35 GiB VRAM + 197 MiB host codebooks)
//     with throughput-optimal verification widths (2, 4, 8, 12, 16) and exact greedy + stochastic rejection sampling
//   - Wide INT8 Tensor Core (m16n8k32) EXL3 batched prefill (W=256, TOK=64)
//   - Native GPU Top-64 sampler (matches Glimmer's default top_k=64) + exact host fallback
//   - Commands: GEN, GENS, GENX, SCORE, PROFILE, QUIT

#include "glimmer_loader.hpp"
#include "glimmer_kernels.cuh"
#include "glimmer_kv.cuh"
#include "glimmer_dflash2.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ember::glimmer {

struct LayerPtrs {
    bool is_full = false;
    int  swa_i   = -1;
    int  full_i  = -1;

    const uint16_t* in_norm   = nullptr; // CenteredRMSNorm (1+w), eps=1e-5
    const uint16_t* post_attn = nullptr; // CenteredRMSNorm (1+w), eps=1e-8
    const uint16_t* pre_ffn   = nullptr; // CenteredRMSNorm (1+w), eps=1e-5
    const uint16_t* post_ffn  = nullptr; // CenteredRMSNorm (1+w), eps=1e-8

    Exl3Linear q, k, v, attn_gate, o;
    Exl3Linear mlp_gate, mlp_up, mlp_down;
};

__global__ void gl_add_pos_kernel(int32_t* d_pos, const int* d_delta) {
    *d_pos += *d_delta;
}

__global__ void gl_add_pos_const_kernel(int32_t* d_pos, int delta) {
    *d_pos += delta;
}

// Speculative round bookkeeping without host-to-device copies: values travel as kernel arguments.
__global__ void gl_commit_round_kernel(int32_t* d_pos, int pos, int32_t* d_df_pos, int df_pos, int* d_df_valid, int n_acc) {
    *d_pos = pos; *d_df_pos = df_pos; *d_df_valid = n_acc;
}
__global__ void gl_begin_draft_kernel(int32_t* d_df_toks, int32_t tok0, int32_t* d_df_pos, int df_pos) {
    d_df_toks[0] = tok0; *d_df_pos = df_pos;
}

// Copy row (valid - 1) of h_m [M, kH] into h_out [1, kH] (used at end of wide prefill)
__global__ void gl_copy_last_row_kernel(const float* __restrict__ h_m, float* __restrict__ h_out, const int* __restrict__ d_valid) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int last = max(0, (*d_valid) - 1);
    h_out[c] = h_m[(size_t)last * kH + c];
}

struct GlimmerRunner {
    GlimmerExl3Model model;
    GlimmerHybridKv  kv;
    GlimmerDFlash2   df;

    LayerPtrs L[kLayers];
    const uint16_t* final_norm = nullptr; // Standard RMSNorm (w, NO +1), eps=1e-5
    Exl3Linear      lm_head;
    int             lm_head_n  = kVocab;  // Padded N (e.g. 202112)

    cudaStream_t stream = nullptr;
    int  pos            = 0;
    int  max_seq        = 131072;
    bool use_df         = false;
    int  tap_shift      = 1;              // Default 1: tap input to {2,14,26,38,50} = output of {1,13,25,37,49}
    int  tap_layers[5]  = {2, 14, 26, 38, 50};
    int   fixed_df_width = 0;             // 0 = throughput-optimal; >0 = force width
    // Selector confidence -> acceptance calibration: P(accept) = prob^(alpha * exp(-df_bias)). The raw selector is heavily
    // underconfident (prob 0.15 is accepted 46% of the time, 0.35 80%), so the exponent is well below 1. Fitted on ~4200
    // logged rounds (honk-3.0 + aktor-4.0, greedy + sampled). df_bias tracks how predictable the current text is.
    float df_alpha       = 0.6f;
    float df_bias        = 0.0f;          // reset per generation
    float df_expect      = 1.0f;          // expected accepted tokens at the width picked last

    static constexpr int kVerWidths[]  = {2, 4, 8, 12, 16};
    static constexpr int kNumVer       = 5;
    static constexpr int kCtxWidths[]  = {4, 8, 16};
    static constexpr int kNumCtx       = 3;
    float t_ver[kNumVer] = {19.7f, 19.7f, 19.7f, 22.3f, 22.8f}; // ms, measured by measure_round_costs()
    float t_fixed        = 3.5f;                                // ms, draft + context injection
    bool    draft_queued = false;         // draft for (queued_tok, queued_pos) is already on the stream
    int32_t queued_tok   = 0;
    int     queued_pos   = 0;

    static constexpr int kMaxVer  = 16;   // DFlash2 block_size = 16
    static constexpr int kTapWide = 64;   // Wide prefill tap chunk when warming DFlash2 KV

    // Activation & workspace buffers (shared between decode/verify and wide prefill!)
    std::vector<void*> allocs;
    size_t scratch_vram = 0;

    // d_overlay is one arena of [2, kWideM, kI] floats; everything marked (ov) lives inside it (see bind_overlay).
    float   *d_overlay  = nullptr;
    float   *d_h_m      = nullptr; // [kWideM, kH]     residual stream
    float   *d_q_m      = nullptr; // (ov) [kWideM, kQDim]
    float   *d_k_m      = nullptr; // (ov) [kWideM, kKvDim]
    float   *d_v_m      = nullptr; // (ov) [kWideM, kKvDim]
    float   *d_ag_m     = nullptr; // (ov) [kWideM, kQDim]  attention output gate
    float   *d_ao_m     = nullptr; // (ov) [kWideM, kQDim]  attention SDPA output
    float   *d_sub_m    = nullptr; // (ov) [kWideM, kH]     o_proj / down_proj output
    float   *d_part     = nullptr; // (ov) [kPartFloats]    decode split-K partials (same place as d_sub_m)
    float   *d_mg_m     = nullptr; // (ov) [kWideM, kI]     MLP gate
    float   *d_mu_m     = nullptr; // (ov) [kWideM, kI]     MLP up
    float   *d_xn_m     = nullptr; // (ov) [kWideM, kH]     normed projection input
    float   *d_logits_m = nullptr; // (ov) [kMaxVer, lm_head_n]
    half    *d_xrot_h   = nullptr; // [max(kMaxVer*kI, 4*kMaxVer*kH)] FP16 rotated input (holds 4x [16,6656]!)
    int8_t  *d_xq_wide  = nullptr; // [kWideM, kI]     INT8 rotated input for wide prefill
    float   *d_xs_wide  = nullptr; // [kWideM, kI/512] INT8 segment scales
    float   *d_taps_m   = nullptr; // [kTapWide, 5 * kH] (only allocated if use_df -> 8.1 MiB)

    int sm_count = 70;

    // Partials of one stage at a time: {q,k,v,gate} | o | {gate,up} | down
    static constexpr int    kMaxSplitGu = 2;
    static constexpr size_t kPartFloats = (size_t)kMaxVer * std::max({kMaxSplit * (2 * kQDim + 2 * kKvDim), kMaxSplit * kH, kMaxSplitGu * 2 * kI});

    // Sampling & device control state
    int32_t *d_toks     = nullptr; // [kWideM]
    int32_t *d_pos      = nullptr; // [1]
    int32_t *d_df_pos   = nullptr; // [1]
    int     *d_valid    = nullptr; // [1]
    int     *d_df_valid = nullptr; // [1]
    float   *d_am_v     = nullptr; // [kMaxVer, kSampleTiles]
    int32_t *d_am_i     = nullptr; // [kMaxVer, kSampleTiles]
    int32_t *d_pred_id  = nullptr; // [kMaxVer]
    float   *d_tk_tile_v = nullptr; // [kMaxVer, kSampleTiles, kTopKMax]
    int32_t *d_tk_tile_i = nullptr; // [kMaxVer, kSampleTiles, kTopKMax]
    float   *d_tk_v     = nullptr; // [kMaxVer, kTopKMax]
    int32_t *d_tk_i     = nullptr; // [kMaxVer, kTopKMax]
    int     *d_last     = nullptr; // [kVocab] penalty history
    int32_t *d_df_toks  = nullptr; // [kMaxVer]

    // Pinned host staging for fast syncs
    int32_t *h_pred_id  = nullptr;
    int32_t *h_df_toks  = nullptr;
    float   *h_df_prob  = nullptr;
    float   *h_tk_v     = nullptr;
    int32_t *h_tk_i     = nullptr;

    // CUDA Graphs
    cudaGraphExec_t ex_step1        = nullptr;
    cudaGraphExec_t ex_ver[kNumVer]   = {};     // kVerWidths
    cudaGraphExec_t ex_wide         = nullptr; // W = kWideM, no taps
    cudaGraphExec_t ex_wide_tap     = nullptr; // W = 64, with DFlash2 taps
    cudaGraphExec_t ex_df_draft     = nullptr;
    cudaGraphExec_t ex_df_ctx[kNumCtx] = {};    // kCtxWidths

    std::mt19937 rng{42};

    // Host-RAM prefix snapshot for instant Turn 2+ restore
    struct PrefixSnapshot {
        std::vector<int32_t> tokens;
        int                  pos = 0;
        std::vector<half>    swa_k, swa_v;
        std::vector<uint32_t> full_kq, full_vq;
        std::vector<half>    full_ks, full_vs;
        std::vector<half>    df_k, df_v;
        int                  df_min_pos = 0;
    };
    PrefixSnapshot snap_prefill, snap_postgen;

    template <typename T> bool dev_alloc(T*& p, size_t n) {
        if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) return false;
        cudaMemset(p, 0, n * sizeof(T));
        allocs.push_back(p);
        scratch_vram += n * sizeof(T);
        return true;
    }

    int tap_slot_of(int layer) const {
        for (int s = 0; s < 5; ++s) if (tap_layers[s] == layer) return s;
        return -1;
    }

    // Overlay layout (floats), W = kWideM:
    //   attention:  | q k v gate attn_out | sub or decode partials | .. | xn       | logits |
    //   MLP:        | mlp_gate [W, kI]                                  | mlp_up [W, kI]     |
    // Wide prefill: xn is only read by input rotations, and the last one (up_proj) runs before mlp_up is written; sub is
    // written after its stage's inputs were rotated into d_xq_wide. Decode touches only q, partials and logits, which
    // are disjoint. Logits never outlive the next wide prefill.
    bool bind_overlay() {
        size_t at = 0;
        auto take = [&](float*& p, size_t n) { p = d_overlay + at; at += n; };
        const size_t W = kWideM, half_sz = W * kI;
        take(d_q_m, W * kQDim); take(d_k_m, W * kKvDim); take(d_v_m, W * kKvDim);
        take(d_ag_m, W * kQDim); take(d_ao_m, W * kQDim);
        d_part = d_overlay + at;
        if (at + kPartFloats > half_sz) return false;
        take(d_sub_m, W * kH);
        if (at > half_sz) return false;
        d_mg_m = d_overlay;
        d_mu_m = d_overlay + half_sz;
        at = half_sz;
        take(d_xn_m, W * kH);
        take(d_logits_m, (size_t)kMaxVer * lm_head_n);
        return at <= 2 * half_sz;
    }

    bool bind_exl3(Exl3Linear& dst, const std::string& pfx) {
        const auto* tr = model.get(pfx + ".trellis");
        const auto* su = model.get(pfx + ".suh");
        const auto* sv = model.get(pfx + ".svh");
        if (!tr || !su || !sv) {
            std::fprintf(stderr, "[GLIMMER] Missing EXL3 tensor: %s\n", pfx.c_str());
            return false;
        }
        dst.trellis = static_cast<const uint32_t*>(tr->ptr);
        dst.suh     = static_cast<const half*>(su->ptr);
        dst.svh     = static_cast<const half*>(sv->ptr);
        dst.w16     = (int)tr->shape.back();
        return true;
    }

    bool init(const std::string& model_dir, int max_ctx) {
        max_seq = max_ctx;
        if (!load_glimmer_exl3_model(model_dir, model)) return false;
        cudaStreamCreate(&stream);
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);

        // Bind model weights
        for (int l = 0; l < kLayers; ++l) {
            const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            L[l].is_full = is_full_layer(l);
            L[l].swa_i   = swa_layer_idx(l);
            L[l].full_i  = full_layer_idx(l);

            auto get_bf16 = [&](const std::string& n) -> const uint16_t* {
                const auto* t = model.get(n);
                if (!t) std::fprintf(stderr, "[GLIMMER] Missing norm: %s\n", n.c_str());
                return t ? static_cast<const uint16_t*>(t->ptr) : nullptr;
            };
            L[l].in_norm   = get_bf16(p + "input_layernorm.weight");
            L[l].post_attn = get_bf16(p + "post_attention_layernorm.weight");
            L[l].pre_ffn   = get_bf16(p + "pre_feedforward_layernorm.weight");
            L[l].post_ffn  = get_bf16(p + "post_feedforward_layernorm.weight");
            if (!L[l].in_norm || !L[l].post_attn || !L[l].pre_ffn || !L[l].post_ffn) return false;

            if (!bind_exl3(L[l].q,         p + "self_attn.q_proj") ||
                !bind_exl3(L[l].k,         p + "self_attn.k_proj") ||
                !bind_exl3(L[l].v,         p + "self_attn.v_proj") ||
                !bind_exl3(L[l].attn_gate, p + "self_attn.gate_proj") ||
                !bind_exl3(L[l].o,         p + "self_attn.o_proj") ||
                !bind_exl3(L[l].mlp_gate,  p + "mlp.gate_proj") ||
                !bind_exl3(L[l].mlp_up,    p + "mlp.up_proj") ||
                !bind_exl3(L[l].mlp_down,  p + "mlp.down_proj")) return false;
        }
        const auto* fn = model.get("model.language_model.norm.weight");
        if (!fn) { std::fprintf(stderr, "[GLIMMER] Missing model.language_model.norm.weight\n"); return false; }
        final_norm = static_cast<const uint16_t*>(fn->ptr);
        if (!bind_exl3(lm_head, "lm_head")) return false;
        lm_head_n = (int)model.get("lm_head.svh")->shape[0];

        // Configure DFlash2 tap shift & optional assistant loading
        if (const char* ts = std::getenv("EMBER_DFLASH2_TAP_SHIFT")) tap_shift = std::atoi(ts);
        const int base_taps[5] = {1, 13, 25, 37, 49};
        for (int s = 0; s < 5; ++s) tap_layers[s] = std::min(kLayers - 1, std::max(0, base_taps[s] + tap_shift));
        if (const char* fw = std::getenv("EMBER_DFLASH2_WIDTH")) fixed_df_width = std::atoi(fw);
        if (const char* al = std::getenv("EMBER_DFLASH2_ALPHA")) df_alpha = (float)std::atof(al);

        std::string df_path;
        const char* df_env = std::getenv("EMBER_DFLASH2");
        if (df_env) {
            if (df_env[0] != '\0' && std::strcmp(df_env, "0") != 0) df_path = df_env;
        } else {
            for (const char* sub : {"dflash2", "assistant"}) {
                std::string cand = model_dir + "/" + sub;
                if (std::filesystem::exists(cand)) { df_path = cand; break; }
            }
        }
        if (!df_path.empty()) {
            use_df = df.load(df_path);
        }

        // Allocate hybrid pure-VRAM KV cache
        if (!kv.init(max_seq)) return false;

        // Allocate scratch buffers
        bool ok =
            dev_alloc(d_h_m,      (size_t)kWideM * kH) &&
            dev_alloc(d_overlay,  (size_t)2 * kWideM * kI) && bind_overlay() &&
            dev_alloc(d_xrot_h,   (size_t)kMaxVer * 4 * kH) && // 4*6656=26624 >= kI=19968 (852 KB total!)
            dev_alloc(d_xq_wide,  (size_t)kWideM * kI) &&
            dev_alloc(d_xs_wide,  (size_t)kWideM * (kI / kQSeg)) &&
            dev_alloc(d_toks,     kWideM) &&
            dev_alloc(d_pos,      1) &&
            dev_alloc(d_df_pos,   1) &&
            dev_alloc(d_valid,    1) &&
            dev_alloc(d_df_valid, 1) &&
            dev_alloc(d_am_v,     (size_t)kMaxVer * kSampleTiles) &&
            dev_alloc(d_am_i,     (size_t)kMaxVer * kSampleTiles) &&
            dev_alloc(d_pred_id,  kMaxVer) &&
            dev_alloc(d_tk_tile_v, (size_t)kMaxVer * kSampleTiles * kTopKMax) &&
            dev_alloc(d_tk_tile_i, (size_t)kMaxVer * kSampleTiles * kTopKMax) &&
            dev_alloc(d_tk_v,     (size_t)kMaxVer * kTopKMax) &&
            dev_alloc(d_tk_i,     (size_t)kMaxVer * kTopKMax) &&
            dev_alloc(d_last,     kVocab) &&
            dev_alloc(d_df_toks,  kMaxVer);
        // DFlash2 scratch lives in the first half of the overlay: never live across graphs, and disjoint from d_logits_m
        if (ok && use_df) ok = dev_alloc(d_taps_m, (size_t)kTapWide * kDfTapDim) &&
                               df.bind_scratch(d_overlay, (size_t)kWideM * kI, static_cast<const uint16_t*>(model.host_embd_pinned), sm_count);
        if (!ok) {
            std::fprintf(stderr, "[GLIMMER] Scratch allocation failed (%.1f MiB requested)\n", scratch_vram / 1048576.0);
            return false;
        }

        cudaHostAlloc(&h_pred_id, kMaxVer * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_df_toks, kMaxVer * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_df_prob, kMaxVer * sizeof(float),   cudaHostAllocDefault);
        cudaHostAlloc(&h_tk_v,    kMaxVer * kTopKMax * sizeof(float),   cudaHostAllocDefault);
        cudaHostAlloc(&h_tk_i,    kMaxVer * kTopKMax * sizeof(int32_t), cudaHostAllocDefault);

        capture_graphs();
        if (use_df) measure_round_costs();

        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::fprintf(stderr,
                     "[GLIMMER] Engine READY: lm_head_n=%d (w16=%d) | scratch=%.1f MiB | dflash2=%s | free_vram=%.2f / %.2f GiB\n",
                     lm_head_n, lm_head.w16, scratch_vram / 1048576.0,
                     use_df ? "ON" : "OFF", fb / (double)(1ULL << 30), tb / (double)(1ULL << 30));
        return true;
    }

    // -------------------------------------------------------------------------
    // Core Forward Pass Recording (M = 1, 2, 4, 8, 12, 16)
    // -------------------------------------------------------------------------
    template <int M>
    void record_exl3_m(const Exl3Linear& W, const float* in, float* out, int K, int N, int split_k = 1) {
        gl_exl3_rot_in_f16_kernel<<<dim3(K / 128, M), 32, 0, stream>>>(in, W.suh, d_xrot_h, K, nullptr);
        launch_gl_exl3_mma<M>(stream, W, d_xrot_h, out, K, N, split_k, nullptr, d_part, sm_count);
    }

    int split_attn() const { return gl_pick_split(2 * kQDim + 2 * kKvDim, sm_count); }
    int split_sub()  const { return gl_pick_split(kH, sm_count); }
    int split_gu()   const { return gl_pick_split(2 * kI, sm_count, kMaxSplitGu); }

    template <int M> half* xrot_slot(int i) const { return d_xrot_h + (size_t)i * M * kH; }

    // Residual update from `sub`'s partials (nullptr right after embedding), optional DFlash2 tap, then pre-norm +
    // input rotation for the listed projections.
    template <int M, int N_ROT>
    void step_residual(const Exl3Linear* sub, const uint16_t* post_w, int tap_slot,
                       const uint16_t* pre_w, bool centered, const Exl3Linear* const (&next)[N_ROT]) {
        GlResidualStep a;
        a.h        = d_h_m;
        a.rows     = M;
        a.taps     = tap_slot >= 0 ? d_taps_m : nullptr;
        a.tap_slot = tap_slot;
        a.pre_w    = pre_w;
        a.pre_bias = centered ? 1.0f : 0.0f;
        for (int i = 0; i < N_ROT; ++i) { a.suh[i] = next[i]->suh; a.rot[i] = xrot_slot<M>(i); }
        if (sub) {
            a.part = d_part; a.svh = sub->svh; a.post_w = post_w; a.split = split_sub();
            gl_residual_step_kernel<N_ROT, true><<<M, kResThreads, 0, stream>>>(a);
        } else {
            gl_residual_step_kernel<N_ROT, false><<<M, kResThreads, 0, stream>>>(a);
        }
    }

    // q, k, v and attention gate in one launch
    template <int M>
    void step_qkvg(const LayerPtrs& ly) {
        const int sp = split_attn();
        const size_t n = (size_t)sp * M;
        GlExl3Batch<> b;
        b.add(ly.q,         xrot_slot<M>(0), d_part,                            kH, kQDim,  sp);
        b.add(ly.k,         xrot_slot<M>(1), d_part + n * kQDim,                kH, kKvDim, sp);
        b.add(ly.v,         xrot_slot<M>(2), d_part + n * (kQDim + kKvDim),     kH, kKvDim, sp);
        b.add(ly.attn_gate, xrot_slot<M>(3), d_part + n * (kQDim + 2 * kKvDim), kH, kQDim,  sp);
        launch_gl_exl3_batch<M>(stream, b, sm_count);
    }

    // QK-norm + RoPE/NoPE + KV store
    template <int M>
    void step_prep(const LayerPtrs& ly) {
        const size_t n = (size_t)split_attn() * M;
        GlQkvPrep a{};
        a.pq = d_part; a.pk = d_part + n * kQDim; a.pv = d_part + n * (kQDim + kKvDim);
        a.svq = ly.q.svh; a.svk = ly.k.svh; a.svv = ly.v.svh;
        a.split = split_attn(); a.rows = M;
        a.q_out = d_q_m;
        a.d_pos = d_pos;
        if (!ly.is_full) {
            const size_t off = (size_t)ly.swa_i * kSwaRing * kKvHeads * kHeadDim;
            a.swa_k = kv.d_swa_k + off; a.swa_v = kv.d_swa_v + off; a.ring_mask = kSwaRingMask;
            gl_qkv_prep_kernel<false><<<dim3(kHeads + kKvHeads, M), 32, 0, stream>>>(a);
        } else {
            const size_t q_off = (size_t)ly.full_i * max_seq * kKvHeads * 16;
            const size_t s_off = (size_t)ly.full_i * max_seq * kKvHeads * 4;
            a.full_kq = kv.d_full_kq + q_off; a.full_vq = kv.d_full_vq + q_off;
            a.full_ks = kv.d_full_ks + s_off; a.full_vs = kv.d_full_vs + s_off;
            gl_qkv_prep_kernel<true><<<dim3(kHeads + kKvHeads, M), 32, 0, stream>>>(a);
        }
    }

    // Split-K FlashDecoding, at most 8 query rows per launch
    template <int M>
    void step_attn(const LayerPtrs& ly) {
        constexpr int kTile = (M > 8) ? 8 : M;
        for (int r0 = 0; r0 < M; r0 += kTile) {
            float* po  = kv.d_part_o  + (size_t)r0 * kHeads * kAttnSplits * kHeadDim;
            float* pml = kv.d_part_ml + (size_t)r0 * kHeads * kAttnSplits * 2;
            if (!ly.is_full) {
                const size_t off = (size_t)ly.swa_i * kSwaRing * kKvHeads * kHeadDim;
                gl_attn_swa_fp16_kernel<kTile><<<kHeads * kAttnSplits, 256, 0, stream>>>(
                    d_q_m, kv.d_swa_k + off, kv.d_swa_v + off, po, pml, d_pos, r0, nullptr);
            } else {
                const size_t q_off = (size_t)ly.full_i * max_seq * kKvHeads * 16;
                const size_t s_off = (size_t)ly.full_i * max_seq * kKvHeads * 4;
                gl_attn_full_q4_kernel<kTile><<<kHeads * kAttnSplits, 256, 0, stream>>>(
                    d_q_m, kv.d_full_kq + q_off, kv.d_full_ks + s_off, kv.d_full_vq + q_off, kv.d_full_vs + s_off,
                    po, pml, d_pos, r0, nullptr);
            }
        }
    }

    // Attention merge * sigmoid(gate) -> o_proj partials
    template <int M>
    void step_gate_rot(const LayerPtrs& ly) {
        const int sp = split_attn();
        gl_attn_merge_gate_rot_kernel<<<dim3(kHeads, M), 32, 0, stream>>>(
            kv.d_part_o, kv.d_part_ml, d_part + (size_t)sp * M * (kQDim + 2 * kKvDim),
            ly.attn_gate.svh, ly.o.suh, d_xrot_h, kAttnSplits, sp, M);
    }

    template <int M>
    void step_sub(const Exl3Linear& W, int K) {
        GlExl3Batch<> b;
        b.add(W, d_xrot_h, d_part, K, kH, split_sub());
        launch_gl_exl3_batch<M>(stream, b, sm_count);
    }

    template <int M>
    void step_gate_up(const LayerPtrs& ly) {
        const int sp = split_gu();
        GlExl3Batch<> b;
        b.add(ly.mlp_gate, xrot_slot<M>(0), d_part,                       kH, kI, sp);
        b.add(ly.mlp_up,   xrot_slot<M>(1), d_part + (size_t)sp * M * kI, kH, kI, sp);
        launch_gl_exl3_batch<M>(stream, b, sm_count);
    }

    template <int M>
    void step_swiglu(const LayerPtrs& ly) {
        const int sp = split_gu();
        gl_swiglu_part_rot_kernel<<<dim3(kI / 128, M), 32, 0, stream>>>(
            d_part, d_part + (size_t)sp * M * kI, ly.mlp_gate.svh, ly.mlp_up.svh, ly.mlp_down.suh, d_xrot_h, sp, M);
    }

    template <int M, bool DO_HEAD, bool DO_TAPS>
    void record_forward_m() {
        static_assert(DO_HEAD, "decode/verify graphs always end in lm_head");
        const uint16_t* embd_dev = static_cast<const uint16_t*>(model.d_embd_mapped);
        gl_embed_norm_kernel<<<M, 256, 0, stream>>>(embd_dev, d_toks, d_h_m, nullptr);

        const Exl3Linear* prev = nullptr; // projection whose partials the next residual step consumes
        const uint16_t* prev_norm = nullptr;
        for (int l = 0; l < kLayers; ++l) {
            const LayerPtrs& ly = L[l];
            step_residual<M, 4>(prev, prev_norm, DO_TAPS ? tap_slot_of(l) : -1, ly.in_norm, true,
                                {&ly.q, &ly.k, &ly.v, &ly.attn_gate});
            step_qkvg<M>(ly);
            step_prep<M>(ly);
            step_attn<M>(ly);
            step_gate_rot<M>(ly);
            step_sub<M>(ly.o, kQDim);
            step_residual<M, 2>(&ly.o, ly.post_attn, -1, ly.pre_ffn, true, {&ly.mlp_gate, &ly.mlp_up});
            step_gate_up<M>(ly);
            step_swiglu<M>(ly);
            step_sub<M>(ly.mlp_down, kI);
            prev = &ly.mlp_down;
            prev_norm = ly.post_ffn;
        }
        // Final norm: standard RMSNorm (w, NO +1!), eps=1e-5 -> lm_head -> output_multiplier + tanh softcap -> argmax
        step_residual<M, 1>(prev, prev_norm, -1, final_norm, false, {&lm_head});
        launch_gl_exl3_mma<M>(stream, lm_head, d_xrot_h, d_logits_m, kH, lm_head_n);
        gl_logit_softcap_kernel<<<dim3((kVocab + 255) / 256, M), 256, 0, stream>>>(d_logits_m, lm_head_n);
        gl_argmax_stage1_kernel<<<dim3(kSampleTiles, M), 256, 0, stream>>>(d_logits_m, lm_head_n, d_am_v, d_am_i);
        gl_argmax_stage2_kernel<<<M, 256, 0, stream>>>(d_am_v, d_am_i, d_pred_id);
        gl_add_pos_const_kernel<<<1, 1, 0, stream>>>(d_pos, M);
    }

    // -------------------------------------------------------------------------
    // Wide Batched INT8 Tensor-Core Prefill Recording (W = kWideM or W = 64 with taps)
    // -------------------------------------------------------------------------
    template <int W_MAX, bool DO_TAPS>
    void record_wide_prefill() {
        const uint16_t* embd_dev = static_cast<const uint16_t*>(model.d_embd_mapped);
        gl_embed_norm_kernel<<<W_MAX, 256, 0, stream>>>(embd_dev, d_toks, d_h_m, d_valid);

        auto run_wide_lin = [&](const Exl3Linear& W, const float* in, float* out, int K, int N) {
            gl_rot_in_q8_kernel<<<dim3(K / kQSeg, W_MAX), 128, 0, stream>>>(in, W.suh, d_xq_wide, d_xs_wide, K, d_valid);
            launch_gl_exl3_wide_q8(stream, W, d_xq_wide, d_xs_wide, out, K, N, W_MAX, sm_count, d_valid);
        };

        for (int l = 0; l < kLayers; ++l) {
            if constexpr (DO_TAPS) {
                const int slot = tap_slot_of(l);
                if (slot >= 0) gl_tap_kernel<<<dim3(kH / 256, W_MAX), 256, 0, stream>>>(d_h_m, d_taps_m, slot, d_valid);
            }
            const LayerPtrs& ly = L[l];
            gl_rms_norm_kernel<true><<<W_MAX, 256, 0, stream>>>(d_h_m, ly.in_norm, d_xn_m, kRmsEps, d_valid);

            run_wide_lin(ly.q,         d_xn_m, d_q_m,  kH, kQDim);
            run_wide_lin(ly.k,         d_xn_m, d_k_m,  kH, kKvDim);
            run_wide_lin(ly.v,         d_xn_m, d_v_m,  kH, kKvDim);
            run_wide_lin(ly.attn_gate, d_xn_m, d_ag_m, kH, kQDim);

            if (!ly.is_full) {
                const size_t swa_off = (size_t)ly.swa_i * kSwaRing * kKvHeads * kHeadDim;
                half* sk = kv.d_swa_k + swa_off;
                half* sv = kv.d_swa_v + swa_off;
                gl_prep_qkv_swa_kernel<<<dim3(kHeads + kKvHeads, W_MAX), 64, 0, stream>>>(
                    d_q_m, d_k_m, d_v_m, sk, sv, d_pos, d_valid);
                for (int r0 = 0; r0 < W_MAX; r0 += 8) {
                    gl_attn_swa_fp16_kernel<8><<<kHeads * kAttnSplits, 256, 0, stream>>>(
                        d_q_m, sk, sv, kv.d_part_o, kv.d_part_ml, d_pos, r0, d_valid);
                    gl_attn_reduce_kernel<<<dim3(kHeads, 8), 128, 0, stream>>>(
                        kv.d_part_o, kv.d_part_ml, d_ao_m, r0, d_valid);
                }
            } else {
                const size_t q_off = (size_t)ly.full_i * max_seq * kKvHeads * 16;
                const size_t s_off = (size_t)ly.full_i * max_seq * kKvHeads * 4;
                uint32_t* fkq = kv.d_full_kq + q_off;
                uint32_t* fvq = kv.d_full_vq + q_off;
                half*     fks = kv.d_full_ks + s_off;
                half*     fvs = kv.d_full_vs + s_off;
                gl_prep_qkv_full_q4_kernel<<<dim3(kHeads + kKvHeads, W_MAX), 64, 0, stream>>>(
                    d_q_m, d_k_m, d_v_m, fkq, fks, fvq, fvs, d_pos, d_valid);
                for (int r0 = 0; r0 < W_MAX; r0 += 8) {
                    gl_attn_full_q4_kernel<8><<<kHeads * kAttnSplits, 256, 0, stream>>>(
                        d_q_m, fkq, fks, fvq, fvs, kv.d_part_o, kv.d_part_ml, d_pos, r0, d_valid);
                    gl_attn_reduce_kernel<<<dim3(kHeads, 8), 128, 0, stream>>>(
                        kv.d_part_o, kv.d_part_ml, d_ao_m, r0, d_valid);
                }
            }

            gl_attn_gate_rot_in_q8_kernel<<<dim3(kQDim / kQSeg, W_MAX), 128, 0, stream>>>(
                d_ao_m, d_ag_m, ly.o.suh, d_xq_wide, d_xs_wide, d_valid);
            launch_gl_exl3_wide_q8(stream, ly.o, d_xq_wide, d_xs_wide, d_sub_m, kQDim, kH, W_MAX, sm_count, d_valid);
            gl_post_norm_res_add_kernel<<<W_MAX, 256, 0, stream>>>(d_sub_m, ly.post_attn, d_h_m, d_valid);

            gl_rms_norm_kernel<true><<<W_MAX, 256, 0, stream>>>(d_h_m, ly.pre_ffn, d_xn_m, kRmsEps, d_valid);
            run_wide_lin(ly.mlp_gate, d_xn_m, d_mg_m, kH, kI);
            run_wide_lin(ly.mlp_up,   d_xn_m, d_mu_m, kH, kI);
            gl_swiglu_rot_in_q8_kernel<<<dim3(kI / kQSeg, W_MAX), 128, 0, stream>>>(
                d_mg_m, d_mu_m, ly.mlp_down.suh, d_xq_wide, d_xs_wide, d_valid);
            launch_gl_exl3_wide_q8(stream, ly.mlp_down, d_xq_wide, d_xs_wide, d_sub_m, kI, kH, W_MAX, sm_count, d_valid);
            gl_post_norm_res_add_kernel<<<W_MAX, 256, 0, stream>>>(d_sub_m, ly.post_ffn, d_h_m, d_valid);
        }
        gl_add_pos_kernel<<<1, 1, 0, stream>>>(d_pos, d_valid);
    }

    // -------------------------------------------------------------------------
    // CUDA Graph Capture
    // -------------------------------------------------------------------------
    template <typename Fn>
    cudaGraphExec_t capture(Fn&& fn) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        fn();
        cudaStreamEndCapture(stream, &g);
        cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        return ex;
    }

    // DFlash2 draft = 5-layer block -> shared lm_head on slots 1..15 (row = slot - 1) -> top-16 -> selector walk
    void record_df_block() {
        df.record_block(stream, static_cast<const uint16_t*>(model.d_embd_mapped), d_df_toks, d_df_pos, lm_head.suh, d_xrot_h);
    }
    void record_df_head() {
        launch_gl_exl3_mma<kDfSlots>(stream, lm_head, d_xrot_h, d_logits_m, kH, lm_head_n);
    }
    void record_df_select() {
        gl_topk_tile_kernel<<<dim3(kSampleTiles, kDfSlots), 256, 0, stream>>>(d_logits_m, lm_head_n, kDfTop, d_tk_tile_v, d_tk_tile_i);
        gl_topk_merge_kernel<<<kDfSlots, 256, 0, stream>>>(d_tk_tile_v, d_tk_tile_i, kDfTop, d_tk_v, d_tk_i);
        df.record_select(stream, d_tk_i, d_tk_v, d_df_toks);
    }

    void launch_df_ctx(int rows) {
        int ci = 0;
        while (kCtxWidths[ci] < rows) ++ci;
        cudaGraphLaunch(ex_df_ctx[ci], stream);
    }

    // Time draft, context injection and the verify widths once at startup (~0.2 s). M = 2 / 4 are never
    // faster than M = 8 (both are weight-bandwidth bound), so they share its cost and only run at the end of a generation.
    void measure_round_costs() {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto best_ms = [&](cudaGraphExec_t ex, int iters) {
            float best = 1e9f;
            for (int i = 0; i < iters; ++i) {
                // Mid-sized context, so attention (which M > 8 runs twice) is part of the cost
                gl_commit_round_kernel<<<1, 1, 0, stream>>>(d_pos, std::min(512, max_seq / 2), d_df_pos, std::min(512, max_seq / 2), d_df_valid, 4);
                cudaEventRecord(e0, stream);
                cudaGraphLaunch(ex, stream);
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms > 0.0f) best = std::min(best, ms);
            }
            return best;
        };
        best_ms(ex_ver[2], 1); // clocks up, first-touch
        const float d = best_ms(ex_df_draft, 4), c = best_ms(ex_df_ctx[0], 4);
        const float v8 = best_ms(ex_ver[2], 2), v12 = best_ms(ex_ver[3], 2), v16 = best_ms(ex_ver[4], 2);
        if (std::max({d, c, v8, v12, v16}) < 1e8f) { // else keep the calibrated defaults
            t_fixed = d + c + 0.1f; // + host turnaround
            t_ver[0] = t_ver[1] = t_ver[2] = v8; t_ver[3] = v12; t_ver[4] = v16;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        reset();
        std::fprintf(stderr, "[glimmer-df2] round cost (ms): draft+ctx=%.2f | verify M=8: %.2f, M=12: %.2f, M=16: %.2f | alpha=%.2f width=%s\n",
                     t_fixed, t_ver[2], t_ver[3], t_ver[4], df_alpha, fixed_df_width > 0 ? std::to_string(fixed_df_width).c_str() : "auto");
    }

    void capture_graphs() {
        ex_step1 = capture([&]() { record_forward_m<1, true, false>(); });
        if (use_df) {
            ex_ver[0] = capture([&]() { record_forward_m<2,  true, true>(); });
            ex_ver[1] = capture([&]() { record_forward_m<4,  true, true>(); });
            ex_ver[2] = capture([&]() { record_forward_m<8,  true, true>(); });
            ex_ver[3] = capture([&]() { record_forward_m<12, true, true>(); });
            ex_ver[4] = capture([&]() { record_forward_m<16, true, true>(); });

            ex_df_draft = capture([&]() { record_df_block(); record_df_head(); record_df_select(); });
            ex_df_ctx[0] = capture([&]() { df.record_context<4>(stream, d_taps_m, d_df_pos, d_df_valid); });
            ex_df_ctx[1] = capture([&]() { df.record_context<8>(stream, d_taps_m, d_df_pos, d_df_valid); });
            ex_df_ctx[2] = capture([&]() { df.record_context<16>(stream, d_taps_m, d_df_pos, d_df_valid); });
            ex_wide_tap = capture([&]() { record_wide_prefill<kTapWide, true>(); });
        }
        ex_wide = capture([&]() { record_wide_prefill<kWideM, false>(); });
    }

    // -------------------------------------------------------------------------
    // Reset & Host-RAM Prefix Cache Snapshots
    // -------------------------------------------------------------------------
    void reset() {
        pos = 0;
        draft_queued = false;
        cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream);
        kv.clear(stream);
        if (use_df) df.set_min_pos(0, stream);
        cudaStreamSynchronize(stream);
    }

    void save_snapshot(PrefixSnapshot& snap, const std::vector<int32_t>& tokens) {
        if (pos <= 0 || tokens.empty()) return;
        cudaStreamSynchronize(stream);
        snap.tokens = tokens;
        snap.pos    = pos;

        const size_t swa_n = (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim;
        snap.swa_k.resize(swa_n);
        snap.swa_v.resize(swa_n);
        cudaMemcpy(snap.swa_k.data(), kv.d_swa_k, swa_n * sizeof(half), cudaMemcpyDeviceToHost);
        cudaMemcpy(snap.swa_v.data(), kv.d_swa_v, swa_n * sizeof(half), cudaMemcpyDeviceToHost);

        const size_t q_per_l = (size_t)pos * kKvHeads * 16;
        const size_t s_per_l = (size_t)pos * kKvHeads * 4;
        snap.full_kq.resize((size_t)kFullLayers * q_per_l);
        snap.full_vq.resize((size_t)kFullLayers * q_per_l);
        snap.full_ks.resize((size_t)kFullLayers * s_per_l);
        snap.full_vs.resize((size_t)kFullLayers * s_per_l);
        for (int fl = 0; fl < kFullLayers; ++fl) {
            const size_t d_q_off = (size_t)fl * max_seq * kKvHeads * 16;
            const size_t d_s_off = (size_t)fl * max_seq * kKvHeads * 4;
            cudaMemcpy(snap.full_kq.data() + fl * q_per_l, kv.d_full_kq + d_q_off, q_per_l * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(snap.full_vq.data() + fl * q_per_l, kv.d_full_vq + d_q_off, q_per_l * sizeof(uint32_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(snap.full_ks.data() + fl * s_per_l, kv.d_full_ks + d_s_off, s_per_l * sizeof(half),     cudaMemcpyDeviceToHost);
            cudaMemcpy(snap.full_vs.data() + fl * s_per_l, kv.d_full_vs + d_s_off, s_per_l * sizeof(half),     cudaMemcpyDeviceToHost);
        }
        if (use_df) {
            const size_t df_per_l = (size_t)kDfRing * kDfKvDim;
            snap.df_k.resize((size_t)kDfLayers * df_per_l);
            snap.df_v.resize((size_t)kDfLayers * df_per_l);
            for (int i = 0; i < kDfLayers; ++i) {
                cudaMemcpy(snap.df_k.data() + i * df_per_l, df.L[i].kc, df_per_l * sizeof(half), cudaMemcpyDeviceToHost);
                cudaMemcpy(snap.df_v.data() + i * df_per_l, df.L[i].vc, df_per_l * sizeof(half), cudaMemcpyDeviceToHost);
            }
            snap.df_min_pos = df.min_pos;
        }
    }

    size_t try_restore_prefix(const std::vector<int32_t>& prompt) {
        const PrefixSnapshot* best = nullptr;
        size_t best_len = 0;
        for (const PrefixSnapshot* cand : {&snap_postgen, &snap_prefill}) {
            if (cand->pos <= 0 || cand->tokens.size() >= prompt.size()) continue;
            size_t n = cand->tokens.size();
            if (std::equal(cand->tokens.begin(), cand->tokens.end(), prompt.begin())) {
                if (n > best_len) { best = cand; best_len = n; }
            }
        }
        if (!best || best_len < 32) return 0;

        pos = best->pos;
        draft_queued = false;
        cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream);

        const size_t swa_n = (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim;
        cudaMemcpyAsync(kv.d_swa_k, best->swa_k.data(), swa_n * sizeof(half), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(kv.d_swa_v, best->swa_v.data(), swa_n * sizeof(half), cudaMemcpyHostToDevice, stream);

        const size_t q_per_l = (size_t)pos * kKvHeads * 16;
        const size_t s_per_l = (size_t)pos * kKvHeads * 4;
        for (int fl = 0; fl < kFullLayers; ++fl) {
            const size_t d_q_off = (size_t)fl * max_seq * kKvHeads * 16;
            const size_t d_s_off = (size_t)fl * max_seq * kKvHeads * 4;
            cudaMemcpyAsync(kv.d_full_kq + d_q_off, best->full_kq.data() + fl * q_per_l, q_per_l * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(kv.d_full_vq + d_q_off, best->full_vq.data() + fl * q_per_l, q_per_l * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(kv.d_full_ks + d_s_off, best->full_ks.data() + fl * s_per_l, s_per_l * sizeof(half),     cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(kv.d_full_vs + d_s_off, best->full_vs.data() + fl * s_per_l, s_per_l * sizeof(half),     cudaMemcpyHostToDevice, stream);
        }
        if (use_df && !best->df_k.empty()) {
            const size_t df_per_l = (size_t)kDfRing * kDfKvDim;
            for (int i = 0; i < kDfLayers; ++i) {
                cudaMemcpyAsync(df.L[i].kc, best->df_k.data() + i * df_per_l, df_per_l * sizeof(half), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(df.L[i].vc, best->df_v.data() + i * df_per_l, df_per_l * sizeof(half), cudaMemcpyHostToDevice, stream);
            }
            df.set_min_pos(best->df_min_pos, stream);
        }
        return best_len;
    }

    // -------------------------------------------------------------------------
    // Stepping, Prefill, Sampling, and DFlash2 Speculative Decoding
    // -------------------------------------------------------------------------
    int32_t step_token(int32_t tok) {
        cudaMemcpyAsync(d_toks, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaGraphLaunch(ex_step1, stream);
        cudaMemcpyAsync(h_pred_id, d_pred_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        ++pos;
        return h_pred_id[0];
    }

    // Prefill prompt[pi .. prompt.size()) and return greedy next_tok + leave last row logits in d_logits_m[0]
    int32_t prefill_prompt(const std::vector<int32_t>& prompt, size_t pi) {
        const size_t total = prompt.size();
        const size_t bulk_end = (total > 2) ? (total - 2) : 0; // last 2 tokens run in FP16, as in the DFlash2 path

        // If DFlash2 is enabled, warm its 2048-window KV cache on the last <= 2048 prompt tokens
        const size_t df_warm_start = (use_df && total > (size_t)kDfWindow) ? (total - kDfWindow) : pi;
        if (use_df && pi == 0) df.set_min_pos((int)df_warm_start, stream);

        // 1. Fast W=kWideM wide INT8 prefill for everything before df_warm_start (or all bulk if no DFlash2)
        const size_t fast_end = use_df ? std::min(bulk_end, df_warm_start) : bulk_end;
        while (pi < fast_end) {
            const int n = (int)std::min<size_t>(kWideM, fast_end - pi);
            cudaMemcpyAsync(d_toks, &prompt[pi], (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_valid, &n, sizeof(int), cudaMemcpyHostToDevice, stream);
            cudaGraphLaunch(ex_wide, stream);
            pi += n;
            pos += n;
        }

        // 2. If DFlash2 is enabled, run the last <= 2048 bulk tokens in 64-row wide INT8 chunks with taps
        //    and immediately inject into DFlash2's 5-layer KV ring in 16-row slices!
        while (use_df && pi < bulk_end) {
            const int n = (int)std::min<size_t>(kTapWide, bulk_end - pi);
            const int p0 = pos;
            cudaMemcpyAsync(d_toks, &prompt[pi], (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_valid, &n, sizeof(int), cudaMemcpyHostToDevice, stream);
            cudaGraphLaunch(ex_wide_tap, stream);

            // Inject tapped rows [0..n) into DFlash2 KV ring in 16-row slices
            for (int off = 0; off < n; off += kDfB) {
                const int cnt = std::min(kDfB, n - off);
                const int dp = p0 + off;
                cudaMemcpyAsync(d_df_pos, &dp, sizeof(int), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_df_valid, &cnt, sizeof(int), cudaMemcpyHostToDevice, stream);
                if (off > 0) {
                    cudaMemcpyAsync(d_taps_m, d_taps_m + (size_t)off * kDfTapDim,
                                    (size_t)cnt * kDfTapDim * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                }
                launch_df_ctx(cnt);
            }
            pi += n;
            pos += n;
        }

        // Save prefill prefix snapshot right before the final token if prompt is long enough
        if (pi >= 64) {
            std::vector<int32_t> pfx(prompt.begin(), prompt.begin() + pi);
            save_snapshot(snap_prefill, pfx);
        }

        // 3. Remaining (at most 2) prompt tokens through ex_step1: exact logits for the last one in d_logits_m[0]
        int32_t next_tok = 0;
        for (; pi < total; ++pi) next_tok = step_token(prompt[pi]);
        return next_tok;
    }

    int32_t prefill_prompt_exact(const std::vector<int32_t>& prompt, size_t pi) {
        const size_t total = prompt.size();
        if (!use_df || total - pi < 2) return prefill_prompt(prompt, pi);

        const size_t bulk_end = total - 2;
        const size_t df_warm_start = (total > (size_t)kDfWindow) ? (total - kDfWindow) : pi;
        if (pi == 0) df.set_min_pos((int)df_warm_start, stream);

        const size_t fast_end = std::min(bulk_end, df_warm_start);
        while (pi < fast_end) {
            const int n = (int)std::min<size_t>(kWideM, fast_end - pi);
            cudaMemcpyAsync(d_toks, &prompt[pi], (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_valid, &n, sizeof(int), cudaMemcpyHostToDevice, stream);
            cudaGraphLaunch(ex_wide, stream);
            pi += n;
            pos += n;
        }
        while (pi < bulk_end) {
            const int n = (int)std::min<size_t>(kTapWide, bulk_end - pi);
            const int p0 = pos;
            cudaMemcpyAsync(d_toks, &prompt[pi], (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_valid, &n, sizeof(int), cudaMemcpyHostToDevice, stream);
            cudaGraphLaunch(ex_wide_tap, stream);
            for (int off = 0; off < n; off += kDfB) {
                const int cnt = std::min(kDfB, n - off);
                const int dp = p0 + off;
                cudaMemcpyAsync(d_df_pos, &dp, sizeof(int), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_df_valid, &cnt, sizeof(int), cudaMemcpyHostToDevice, stream);
                if (off > 0) {
                    cudaMemcpyAsync(d_taps_m, d_taps_m + (size_t)off * kDfTapDim,
                                    (size_t)cnt * kDfTapDim * sizeof(float), cudaMemcpyDeviceToDevice, stream);
                }
                launch_df_ctx(cnt);
            }
            pi += n;
            pos += n;
        }

        if (pi >= 64) {
            std::vector<int32_t> pfx(prompt.begin(), prompt.begin() + pi);
            save_snapshot(snap_prefill, pfx);
        }

        // Last 2 prompt tokens via ex_ver[0] (M=2): computes taps for BOTH tokens + exact logits for final token!
        const int p0 = pos;
        int32_t tail2[2] = {prompt[total - 2], prompt[total - 1]};
        cudaMemcpyAsync(d_toks, tail2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaGraphLaunch(ex_ver[0], stream);
        const int two = 2;
        cudaMemcpyAsync(d_df_pos, &p0, sizeof(int), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_df_valid, &two, sizeof(int), cudaMemcpyHostToDevice, stream);
        launch_df_ctx(two);
        cudaMemcpyAsync(h_pred_id, d_pred_id, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        // Copy row 1 logits into row 0 so caller always finds final prompt logits at d_logits_m[0]
        cudaMemcpyAsync(d_logits_m, d_logits_m + lm_head_n, (size_t)kVocab * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaStreamSynchronize(stream);
        pos += 2;
        return h_pred_id[1];
    }

    // Native GPU top-K candidate fetch (K <= 64) -> h_tk_v[rows, 64], h_tk_i[rows, 64]
    void fetch_topk_candidates(const float* logits, int rows, int top_k) {
        const int k = (top_k > 0 && top_k <= kTopKMax) ? top_k : kTopKMax;
        gl_topk_tile_kernel<<<dim3(kSampleTiles, rows), 256, 0, stream>>>(logits, lm_head_n, k, d_tk_tile_v, d_tk_tile_i);
        gl_topk_merge_kernel<<<rows, 256, 0, stream>>>(d_tk_tile_v, d_tk_tile_i, k, d_tk_v, d_tk_i);
        cudaMemcpyAsync(h_tk_v, d_tk_v, (size_t)rows * kTopKMax * sizeof(float),   cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_tk_i, d_tk_i, (size_t)rows * kTopKMax * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }

    int32_t sample_from_candidates(int row, float temp, float top_p, int top_k) {
        const int k = (top_k > 0 && top_k <= kTopKMax) ? top_k : kTopKMax;
        const float*   vs = h_tk_v + row * kTopKMax;
        const int32_t* is = h_tk_i + row * kTopKMax;
        if (temp <= 1e-4f || k == 1) return is[0];
        float probs[kTopKMax];
        float mx = vs[0];
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) {
            probs[i] = std::exp((vs[i] - mx) / temp);
            sum += probs[i];
        }
        float inv = 1.0f / (sum + 1e-12f);
        for (int i = 0; i < k; ++i) probs[i] *= inv;
        int keep = k;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < k; ++i) {
                cum += probs[i];
                if (cum >= top_p) { keep = i + 1; break; }
            }
        }
        float keep_sum = 0.0f;
        for (int i = 0; i < keep; ++i) keep_sum += probs[i];
        std::uniform_real_distribution<float> U(0.0f, keep_sum);
        float r = U(rng);
        float acc = 0.0f;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) return is[i];
        }
        return is[keep - 1];
    }

    // Queue the draft for anchor `tok0` at `p0` plus its readback. Never blocks.
    void queue_draft(int32_t tok0, int p0) {
        gl_begin_draft_kernel<<<1, 1, 0, stream>>>(d_df_toks, tok0, d_df_pos, p0);
        cudaGraphLaunch(ex_df_draft, stream);
        cudaMemcpyAsync(h_df_toks, d_df_toks, kDfB * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_df_prob, df.prob,   kDfB * sizeof(float),   cudaMemcpyDeviceToHost, stream);
        cudaStreamQuery(stream); // WDDM: submit the batch now instead of at the next synchronize
        draft_queued = true; queued_tok = tok0; queued_pos = p0;
    }

    // Verification width (index into kVerWidths) that maximizes expected accepted tokens per millisecond:
    //   (1 + sum_{s=1..W-1} prod_{j=1..s} prob[j]^alpha) / (t_draft + t_ctx + t_ver[W])
    int pick_width(int max_rem) {
        auto fits = [&](int wi) { return kVerWidths[wi] <= max_rem && pos + kVerWidths[wi] < max_seq - 1; };
        int best = 0;
        if (fixed_df_width > 0) {
            while (best < kNumVer - 1 && kVerWidths[best] < fixed_df_width) ++best;
            while (best > 0 && !fits(best)) --best;
            return best;
        }
        const float alpha = df_alpha * std::exp(-df_bias);
        float best_rate = 0.0f, expect = 1.0f, reach = 1.0f;
        int s = 1;
        for (int wi = 0; wi < kNumVer && (wi == 0 || fits(wi)); ++wi) {
            for (; s < kVerWidths[wi]; ++s) {
                reach *= std::pow(std::min(1.0f, std::max(1e-3f, h_df_prob[s])), alpha);
                expect += reach;
            }
            const float rate = expect / (t_fixed + t_ver[wi]);
            if (rate > best_rate) { best_rate = rate; best = wi; df_expect = expect; }
        }
        return best;
    }

    // One DFlash-2 speculative round:
    //   1. Draft 15 tokens from anchor `tok0` at `pos` (normally already queued by the previous round)
    //   2. Pick the verification width with the best expected throughput
    //   3. Verify W tokens in 1 CUDA-graphed 52-layer forward pass
    //   4. Accept matching prefix (greedy or exact stochastic sampling), then queue context injection and the next draft
    int spec_round_df(
        int32_t tok0, float temp, float top_p, int top_k, float rep_pen, float pres_pen,
        int step0, int max_rem, int32_t* out_acc, int32_t& out_bonus) {
        const int p0 = pos;
        if (!draft_queued || queued_tok != tok0 || queued_pos != p0) queue_draft(tok0, p0);
        cudaStreamSynchronize(stream);
        draft_queued = false;

        const int wi = pick_width(max_rem);
        const int W = kVerWidths[wi];

        // Launch 52-layer verification graph for W tokens
        cudaMemcpyAsync(d_toks, d_df_toks, (size_t)W * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
        cudaGraphLaunch(ex_ver[wi], stream);

        const bool penalties  = (rep_pen != 1.0f || pres_pen != 0.0f);
        const bool stochastic = (temp > 1e-4f && top_k != 1);
        if (penalties) {
            gl_penalize_kernel<<<dim3((kVocab + 255) / 256, W), 256, 0, stream>>>(
                d_logits_m, d_last, d_toks, step0, rep_pen, pres_pen, lm_head_n);
        }

        int32_t target_toks[kMaxVer];
        if (stochastic || penalties) {
            fetch_topk_candidates(d_logits_m, W, stochastic ? top_k : 1);
            for (int r = 0; r < W; ++r) target_toks[r] = sample_from_candidates(r, temp, top_p, stochastic ? top_k : 1);
        } else {
            cudaMemcpyAsync(h_pred_id, d_pred_id, (size_t)W * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            for (int r = 0; r < W; ++r) target_toks[r] = h_pred_id[r];
        }

        // Count accepted tokens: out_acc[0] = tok0 (already verified), then check draft slots 1..W-1
        int n_acc = 1;
        out_acc[0] = tok0;
        out_bonus  = target_toks[0];
        for (int s = 1; s < W; ++s) {
            if (target_toks[s - 1] == h_df_toks[s]) {
                out_acc[n_acc++] = h_df_toks[s];
                out_bonus = target_toks[s];
            } else {
                break;
            }
        }

        if (fixed_df_width <= 0) df_bias = std::min(1.2f, std::max(-1.2f, df_bias + 0.05f * ((float)n_acc - df_expect)));

        // Roll back pos from p0 + W -> p0 + n_acc (KV slots at p0 + n_acc .. p0 + W - 1 are simply overwritten next step!)
        // and inject the accepted tokens' tapped hidden states into DFlash2's KV ring.
        pos = p0 + n_acc;
        gl_commit_round_kernel<<<1, 1, 0, stream>>>(d_pos, pos, d_df_pos, p0, d_df_valid, n_acc);
        launch_df_ctx(n_acc);
        if (penalties) {
            gl_commit_history_kernel<<<1, 1, 0, stream>>>(d_last, d_toks, step0, n_acc);
        }
        // The next anchor is known: keep the GPU busy while the host streams this round's tokens.
        if (max_rem - n_acc > 1 && out_bonus != kEosToken0 && out_bonus != kEosToken1) queue_draft(out_bonus, pos);
        return n_acc;
    }

    void profile_once() {
        reset();
        auto t0 = std::chrono::steady_clock::now();
        int32_t tok = kBosToken;
        for (int i = 0; i < 32; ++i) tok = step_token(tok);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 32.0;
        std::printf("PROFILE single_tok_ms=%.3f raw_tok_s=%.2f\n", ms, 1000.0 / ms);
        std::fflush(stdout);
    }

    template <int M>
    void profile_breakdown_m(cudaEvent_t e0, cudaEvent_t e1, int p_save) {
        auto bench_ms = [&](auto&& fn, int iters) -> double {
            fn();
            cudaStreamSynchronize(stream);
            cudaEventRecord(e0, stream);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            return (double)ms / iters;
        };
        pos = p_save;
        cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream);
        const LayerPtrs& ls = L[0];
        const LayerPtrs& lf = L[3];
        const double t_resa = bench_ms([&]() {
            step_residual<M, 4>(&ls.mlp_down, ls.post_ffn, -1, ls.in_norm, true, {&ls.q, &ls.k, &ls.v, &ls.attn_gate});
        }, 40) * 52.0;
        const double t_resm = bench_ms([&]() {
            step_residual<M, 2>(&ls.o, ls.post_attn, -1, ls.pre_ffn, true, {&ls.mlp_gate, &ls.mlp_up});
        }, 40) * 52.0;
        const double t_qkvg = bench_ms([&]() { step_qkvg<M>(ls); }, 25) * 52.0;
        const double t_prep = bench_ms([&]() { step_prep<M>(ls); }, 40) * 52.0;
        const double t_swa  = bench_ms([&]() { step_attn<M>(ls); }, 40) * 39.0;
        const double t_full = bench_ms([&]() { step_attn<M>(lf); }, 40) * 13.0;
        const double t_grot = bench_ms([&]() { step_gate_rot<M>(ls); }, 40) * 52.0;
        const double t_o    = bench_ms([&]() { step_sub<M>(ls.o, kQDim); }, 25) * 52.0;
        const double t_mgu  = bench_ms([&]() { step_gate_up<M>(ls); }, 20) * 52.0;
        const double t_swi  = bench_ms([&]() { step_swiglu<M>(ls); }, 40) * 52.0;
        const double t_mdn  = bench_ms([&]() { step_sub<M>(ls.mlp_down, kI); }, 20) * 52.0;
        const double t_lm   = bench_ms([&]() {
            launch_gl_exl3_mma<M>(stream, lm_head, d_xrot_h, d_logits_m, kH, lm_head_n);
            gl_logit_softcap_kernel<<<dim3((kVocab + 255) / 256, M), 256, 0, stream>>>(d_logits_m, lm_head_n);
        }, 15);
        std::printf("KPROF M=%d (ms x52L): res_attn=%.2f res_mlp=%.2f qkvg=%.2f prep=%.2f swa=%.2f full=%.2f gate_rot=%.2f o=%.2f mlp_gu=%.2f swiglu=%.2f mlp_dn=%.2f lm=%.2f | sum=%.2f\n",
                    M, t_resa, t_resm, t_qkvg, t_prep, t_swa, t_full, t_grot, t_o, t_mgu, t_swi, t_mdn, t_lm,
                    t_resa + t_resm + t_qkvg + t_prep + t_swa + t_full + t_grot + t_o + t_mgu + t_swi + t_mdn + t_lm);
    }

    // Detailed CUDA-event per-component microsecond profiler (M=1, M=4, M=8, M=16 + DFlash-2)
    void profile_kernels() {
        reset();
        // Warm KV to 256 tokens so attention has realistic sequence length
        std::vector<int32_t> warm(256, kBosToken);
        prefill_prompt_exact(warm, 0);
        cudaStreamSynchronize(stream);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto bench_ms = [&](auto&& fn, int iters) -> double {
            fn(); // warmup
            cudaStreamSynchronize(stream);
            cudaEventRecord(e0, stream);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            return (double)ms / iters;
        };

        const int p_save = pos;
        auto restore_p = [&]() {
            pos = p_save;
            cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream);
        };

        // 1. Full graph timings for M=1 and M=2,4,8,16
        double g1 = bench_ms([&]() { restore_p(); cudaGraphLaunch(ex_step1, stream); }, 20);
        std::printf("KPROF graph_M1=%.3f ms (%.2f tok/s)\n", g1, 1000.0 / g1);
        if (use_df) {
            for (int wi = 0; wi < kNumVer; ++wi) {
                double gm = bench_ms([&]() { restore_p(); cudaGraphLaunch(ex_ver[wi], stream); }, 12);
                std::printf("KPROF graph_M%d=%.3f ms (%.2f ms/row)\n", kVerWidths[wi], gm, gm / kVerWidths[wi]);
            }
            double gdf = bench_ms([&]() {
                cudaMemcpyAsync(d_df_pos, &p_save, sizeof(int), cudaMemcpyHostToDevice, stream);
                cudaGraphLaunch(ex_df_draft, stream);
            }, 15);
            int four = 4;
            cudaMemcpyAsync(d_df_valid, &four, sizeof(int), cudaMemcpyHostToDevice, stream);
            double gctx = bench_ms([&]() {
                cudaMemcpyAsync(d_df_pos, &p_save, sizeof(int), cudaMemcpyHostToDevice, stream);
                cudaGraphLaunch(ex_df_ctx[0], stream);
            }, 15);
            std::printf("KPROF df_draft16=%.3f ms | df_ctx4=%.3f ms\n", gdf, gctx);
        }

        // 2. Per-op breakdown at M=1 (summed across all 52 layers) and M=8
        profile_breakdown_m<1>(e0, e1, p_save);
        profile_breakdown_m<8>(e0, e1, p_save);
        if (use_df) {
            profile_breakdown_m<12>(e0, e1, p_save);
            profile_breakdown_m<16>(e0, e1, p_save);
        }
        if (use_df) {
            double t_dfb  = bench_ms([&]() { record_df_block(); }, 15);
            double t_dflm = bench_ms([&]() { record_df_head(); }, 15);
            double t_dftk = bench_ms([&]() { record_df_select(); }, 20);
            std::printf("KPROF DF16 breakdown: 5L_block=%.2f ms | lm_head15=%.2f ms | top16+select=%.2f ms\n",
                        t_dfb, t_dflm, t_dftk);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        std::fflush(stdout);
    }
};

} // namespace ember::glimmer

static inline bool is_glimmer_stop(int32_t t) {
    return t == ember::glimmer::kEosToken0 || t == ember::glimmer::kEosToken1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: glimmer_worker.exe <model_dir> [max_ctx=131072]\n");
        return 1;
    }
    const std::string model_dir = argv[1];
    const int max_ctx = (argc >= 3) ? std::atoi(argv[2]) : 131072;

    ember::glimmer::GlimmerRunner runner;
    if (!runner.init(model_dir, max_ctx)) {
        std::fprintf(stderr, "[GLIMMER] Initialization failed!\n");
        return 1;
    }
    std::printf("READY\n");
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;
        if (cmd == "QUIT") break;

        if (cmd == "PROFILE") {
            runner.profile_once();
            continue;
        }
        if (cmd == "KPROF") {
            runner.profile_kernels();
            continue;
        }

        // DFSET <width|0=auto> [alpha]: retune verification width selection without reloading the model
        if (cmd == "DFSET") {
            iss >> runner.fixed_df_width >> runner.df_alpha;
            continue;
        }

        if (cmd == "DEBUG") {
            runner.reset();
            auto stat = [&](const char* tag, const float* d_ptr, int n) {
                cudaError_t ce = cudaStreamSynchronize(runner.stream);
                cudaError_t le = cudaGetLastError();
                std::vector<float> h(n);
                cudaMemcpy(h.data(), d_ptr, (size_t)n * 4, cudaMemcpyDeviceToHost);
                double sum = 0, sq = 0; float mx = 0; int nans = 0;
                for (int i = 0; i < n; ++i) {
                    if (!std::isfinite(h[i])) { ++nans; continue; }
                    sum += h[i]; sq += (double)h[i] * h[i];
                    if (std::fabs(h[i]) > mx) mx = std::fabs(h[i]);
                }
                std::printf("DBG %-16s sync=%d err=%d nans=%d mean=%.5f rms=%.5f max=%.5f h0=%.5f h1=%.5f\n",
                            tag, (int)ce, (int)le, nans, sum / n, std::sqrt(sq / n), mx, h[0], h[1]);
                std::fflush(stdout);
            };
            int32_t tok = ember::glimmer::kBosToken;
            cudaMemcpy(runner.d_toks, &tok, 4, cudaMemcpyHostToDevice);
            const uint16_t* embd_dev = static_cast<const uint16_t*>(runner.model.d_embd_mapped);
            ember::glimmer::gl_embed_norm_kernel<<<1, 256, 0, runner.stream>>>(embd_dev, runner.d_toks, runner.d_h_m, nullptr);
            stat("embed_norm", runner.d_h_m, ember::glimmer::kH);

            // Step through layer 0 manually (ungraphed) to isolate exact op
            const auto& ly = runner.L[0];
            ember::glimmer::gl_rms_norm_kernel<true><<<1, 256, 0, runner.stream>>>(runner.d_h_m, ly.in_norm, runner.d_xn_m, ember::glimmer::kRmsEps, nullptr);
            stat("L0.in_norm", runner.d_xn_m, ember::glimmer::kH);
            runner.record_exl3_m<1>(ly.q, runner.d_xn_m, runner.d_q_m, ember::glimmer::kH, ember::glimmer::kQDim, 1);
            stat("L0.q_sk1", runner.d_q_m, ember::glimmer::kQDim);
            runner.record_exl3_m<1>(ly.k, runner.d_xn_m, runner.d_k_m, ember::glimmer::kH, ember::glimmer::kKvDim, 8);
            stat("L0.k_sk8", runner.d_k_m, ember::glimmer::kKvDim);
            runner.record_exl3_m<1>(ly.v, runner.d_xn_m, runner.d_v_m, ember::glimmer::kH, ember::glimmer::kKvDim, 8);
            stat("L0.v_sk8", runner.d_v_m, ember::glimmer::kKvDim);

            // Also run full step_token(BOS) and inspect logits
            runner.reset();
            int32_t nt = runner.step_token(tok);
            stat("full.h", runner.d_h_m, ember::glimmer::kH);
            stat("full.logits", runner.d_logits_m, ember::glimmer::kVocab);
            std::printf("DBG next_tok=%d\n", nt);
            std::fflush(stdout);
            continue;
        }

        if (cmd == "SCORE") {
            // SCORE <score_from> <out_path|-> <ref_path|-> ids...
            // Exact binary-compatible format with Qwen4 kl_eval.py & sensitivity_macro.py!
            static FILE* f_out = nullptr;
            static FILE* f_ref = nullptr;
            static std::string out_name, ref_name;
            static float* h_logits = nullptr;
            if (!h_logits) cudaMallocHost(&h_logits, (size_t)ember::glimmer::kVocab * sizeof(float));

            int score_from = 0;
            std::string outp, refp;
            iss >> score_from >> outp >> refp;
            std::vector<int32_t> seq;
            int32_t tid;
            while (iss >> tid) seq.push_back(tid);

            if (outp != "-" && outp != out_name) {
                if (f_out) std::fclose(f_out);
                f_out = std::fopen(outp.c_str(), "ab");
                out_name = outp;
            }
            if (refp != "-" && refp != ref_name) {
                if (f_ref) std::fclose(f_ref);
                f_ref = std::fopen(refp.c_str(), "rb");
                ref_name = refp;
            }

            runner.snap_prefill = {};
            runner.snap_postgen = {};
            runner.reset();

            double kl_sum = 0.0, nll_sum = 0.0;
            long n = 0, top1 = 0;
            std::vector<int> idx(ember::glimmer::kVocab);

            for (size_t p = 0; p + 1 < seq.size(); ++p) {
                runner.step_token(seq[p]);
                if ((int)p < score_from) continue;

                cudaMemcpy(h_logits, runner.d_logits_m, (size_t)ember::glimmer::kVocab * sizeof(float), cudaMemcpyDeviceToHost);
                float mx = -1e30f;
                int am = 0;
                for (int v = 0; v < ember::glimmer::kVocab; ++v) {
                    if (h_logits[v] > mx) { mx = h_logits[v]; am = v; }
                }
                double se = 0.0;
                for (int v = 0; v < ember::glimmer::kVocab; ++v) se += std::exp((double)(h_logits[v] - mx));
                const double lse = mx + std::log(se);
                nll_sum += lse - h_logits[seq[p + 1]];

                if (f_out) {
                    for (int v = 0; v < ember::glimmer::kVocab; ++v) idx[v] = v;
                    std::partial_sort(idx.begin(), idx.begin() + 32, idx.end(),
                                      [&](int a, int b) { return h_logits[a] > h_logits[b]; });
                    int32_t ids[32]; float lp[32];
                    for (int k = 0; k < 32; ++k) {
                        ids[k] = idx[k];
                        lp[k]  = (float)(h_logits[idx[k]] - lse);
                    }
                    std::fwrite(ids, 4, 32, f_out);
                    std::fwrite(lp,  4, 32, f_out);
                }
                if (f_ref) {
                    int32_t ids[32]; float lp[32];
                    if (std::fread(ids, 4, 32, f_ref) != 32 || std::fread(lp, 4, 32, f_ref) != 32) {
                        std::fprintf(stderr, "[score] ref file too short\n");
                        break;
                    }
                    double ps = 0.0, qs = 0.0, kl = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const double pp = std::exp((double)lp[k]);
                        const double lq = h_logits[ids[k]] - lse;
                        kl += pp * (lp[k] - lq);
                        ps += pp;
                        qs += std::exp(lq);
                    }
                    const double pt = std::max(1e-12, 1.0 - ps);
                    const double qt = std::max(1e-12, 1.0 - qs);
                    kl += pt * std::log(pt / qt);
                    kl_sum += kl;
                    top1 += (am == ids[0]);
                }
                ++n;
            }
            if (f_out) std::fflush(f_out);
            std::printf("SCORED %ld %.9f %ld %.9f\n", n, kl_sum, top1, nll_sum);
            std::fflush(stdout);
            continue;
        }

        if (cmd == "GEN" || cmd == "GENS" || cmd == "GENX") {
            int   max_new  = 256;
            float temp     = 0.0f;
            float top_p    = 0.95f;
            int   top_k    = 64;
            float rep_pen  = 1.0f;
            float pres_pen = 0.0f;
            iss >> max_new;
            if (cmd == "GENS") iss >> temp >> top_p;
            else if (cmd == "GENX") iss >> temp >> top_p >> top_k >> rep_pen >> pres_pen;

            std::vector<int32_t> prompt;
            int32_t id;
            while (iss >> id) prompt.push_back(id);
            if (prompt.empty() || (int)prompt.size() >= runner.max_seq - 2 || max_new <= 0) {
                std::printf("DONE 0 0.0\n");
                std::fflush(stdout);
                continue;
            }

            size_t pi = runner.try_restore_prefix(prompt);
            if (pi == 0) runner.reset();

            int32_t next_tok = runner.prefill_prompt_exact(prompt, pi);

            const bool penalties  = (rep_pen != 1.0f || pres_pen != 0.0f);
            const bool stochastic = (temp > 1e-4f && top_k != 1);
            if (penalties) {
                cudaMemsetAsync(runner.d_last, 0xff, (size_t)ember::glimmer::kVocab * sizeof(int), runner.stream);
            }
            if (stochastic) {
                runner.fetch_topk_candidates(runner.d_logits_m, 1, top_k);
                next_tok = runner.sample_from_candidates(0, temp, top_p, top_k);
            }

            std::vector<int32_t> executed = prompt;
            std::vector<int32_t> gen_toks;
            gen_toks.reserve(std::min(max_new, 16384));

            auto has_deathloop = [&]() -> int {
                int n = (int)gen_toks.size();
                if (n < 40) return 0;
                for (int L = 8; L <= 128; ++L) {
                    const int reps = std::max(5, (192 + L - 1) / L);
                    if (L * reps > n) continue;
                    bool match = true;
                    const int base_off = n - L;
                    for (int rep = 1; rep < reps && match; ++rep) {
                        const int cmp_off = n - (rep + 1) * L;
                        for (int j = 0; j < L; ++j) {
                            if (gen_toks[base_off + j] != gen_toks[cmp_off + j]) { match = false; break; }
                        }
                    }
                    if (match) return L;
                }
                return 0;
            };

            auto g0 = std::chrono::steady_clock::now();
            int n_gen = 0, n_rounds = 0, sum_acc = 0;

            if (runner.use_df) {
                runner.df_bias = 0.0f;
                while (n_gen < max_new) {
                    if (is_glimmer_stop(next_tok)) break;
                    if (n_gen == 0) {
                        std::printf("T %d\n", next_tok);
                        std::fflush(stdout);
                    }
                    if (n_gen + 1 >= max_new || runner.pos >= runner.max_seq - ember::glimmer::kDfB - 1) {
                        if (n_gen != 0) { std::printf("T %d\n", next_tok); std::fflush(stdout); }
                        ++n_gen;
                        break;
                    }
                    int32_t acc[ember::glimmer::GlimmerRunner::kMaxVer];
                    int32_t bonus_tok = 0;
                    int n_acc = runner.spec_round_df(
                        next_tok, temp, top_p, top_k, rep_pen, pres_pen,
                        n_gen, max_new - n_gen, acc, bonus_tok);
                    for (int k = 0; k < n_acc; ++k) executed.push_back(acc[k]);
                    ++n_rounds;
                    sum_acc += n_acc;

                    bool hit_eos = false;
                    for (int k = 0; k < n_acc && n_gen < max_new; ++k) {
                        const int32_t t = acc[k];
                        if (is_glimmer_stop(t)) { hit_eos = true; break; }
                        if (n_gen != 0) std::printf("T %d\n", t);
                        gen_toks.push_back(t);
                        ++n_gen;
                    }
                    std::fflush(stdout);
                    if (hit_eos) break;
                    if ((n_rounds & 3) == 0 && has_deathloop() > 0) {
                        std::fprintf(stderr, "[LOOP-GUARD] broke repetition cycle at n_gen=%d\n", n_gen);
                        break;
                    }
                    next_tok = bonus_tok;
                }
            } else {
                for (int step = 0; step < max_new; ++step) {
                    if (is_glimmer_stop(next_tok)) break;
                    std::printf("T %d\n", next_tok);
                    std::fflush(stdout);
                    gen_toks.push_back(next_tok);
                    ++n_gen;
                    if (n_gen >= max_new || runner.pos >= runner.max_seq - 1) break;
                    executed.push_back(next_tok);
                    const int32_t prev = next_tok;
                    next_tok = runner.step_token(prev);
                    if (penalties) {
                        using namespace ember::glimmer;
                        cudaMemcpyAsync(runner.d_toks, &prev, sizeof(int32_t), cudaMemcpyHostToDevice, runner.stream);
                        gl_penalize_kernel<<<dim3((kVocab + 255) / 256, 1), 256, 0, runner.stream>>>(
                            runner.d_logits_m, runner.d_last, runner.d_toks, n_gen - 1, rep_pen, pres_pen, runner.lm_head_n);
                        gl_commit_history_kernel<<<1, 1, 0, runner.stream>>>(runner.d_last, runner.d_toks, n_gen - 1, 1);
                    }
                    if (penalties || stochastic) {
                        runner.fetch_topk_candidates(runner.d_logits_m, 1, stochastic ? top_k : 1);
                        next_tok = runner.sample_from_candidates(0, temp, top_p, stochastic ? top_k : 1);
                    }
                    if ((n_gen & 31) == 0 && has_deathloop() > 0) {
                        std::fprintf(stderr, "[LOOP-GUARD] broke repetition cycle at n_gen=%d\n", n_gen);
                        break;
                    }
                }
            }

            auto g1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(g1 - g0).count();
            if (executed.size() >= 64) runner.save_snapshot(runner.snap_postgen, executed);
            std::printf("DONE %d %.2f (rounds=%d avg_acc=%.2f)\n",
                        n_gen, n_gen / (sec + 1e-9), n_rounds,
                        n_rounds ? (double)sum_acc / n_rounds : 1.0);
            std::fflush(stdout);
        }
    }
    return 0;
}
