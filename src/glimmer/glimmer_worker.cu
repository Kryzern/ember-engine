// Ember Muse-Glimmer-1.5-30B EXL3 CUDA-Graphed Streaming Worker (v2.2.0)
//
// Features:
//   - All 52 dense layers + lm_head in one contiguous VRAM arena; embed_tokens (2.51 GiB BF16)
//     in CUDA-mapped pinned host RAM (0 VRAM); vision tower skipped (lazy vision)
//   - Hybrid KV cache: 39 lossless FP16 sliding-window rings (2048 + one prefill chunk) + 13 global NoPE Q4_0, in VRAM as far
//     as it fits (the tail of very long contexts goes to mapped host RAM instead of spilling the whole engine)
//   - Native EXL3 DFlash-2 block-16 speculative decoding (0.91 GiB VRAM + 197 MiB host codebooks): INT8 drafter, best-first
//     speculative tree, throughput-optimal verification widths (2, 4, 8, 12, 16), exact greedy + stochastic sampling
//   - Wide INT8 Tensor Core (m16n8k32) EXL3 batched prefill (256 rows per graph) with FP16 Tensor Core attention
//   - Native GPU Top-64 sampler (matches Glimmer's default top_k=64) + exact host fallback
//   - Commands: GEN, GENS, GENX, SCORE, PROFILE, KPROF, DFSET, QUIT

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
#include <functional>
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
__global__ void gl_commit_round_kernel(int32_t* d_pos, int pos, int32_t* d_df_pos, int df_pos, int* d_df_valid, int* d_row_map, GlPath path) {
    *d_pos = pos; *d_df_pos = df_pos; *d_df_valid = path.n;
    for (int k = 0; k < kTreeDepth; ++k) d_row_map[k] = path.node[k];
}
__global__ void gl_begin_draft_kernel(int32_t* d_df_toks, int32_t tok0, int32_t* d_df_pos, int df_pos, float* d_beta, float beta) {
    d_df_toks[0] = tok0; *d_df_pos = df_pos; *d_beta = beta;
}

// What the host needs to know about a draft, read back in one copy
struct GlDraft {
    int32_t toks[kMaxVer];
    float   prob[kMaxVer];
    GlTree  tree;
};
__global__ void gl_pack_draft_kernel(const int32_t* toks, const float* prob, const GlTree* tree, GlDraft* out) {
    for (int m = 0; m < kMaxVer; ++m) { out->toks[m] = toks[m]; out->prob[m] = prob[m]; }
    out->tree = *tree;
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
    // Selector score -> P(the target picks this child) = softmax(beta * score). Fitted on 14K draft positions of 12 prompts:
    // the predicted number of accepted tokens is within 3% of the real one for every tree size from 4 to 32 nodes.
    // df_bias tracks how predictable the current text is.
    float df_beta        = 3.75f;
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

    // Activation & workspace buffers (shared between decode/verify and wide prefill!)
    std::vector<void*> allocs;
    size_t scratch_vram = 0;

    // d_overlay is one arena shared by every stage; everything marked (ov) lives inside it (see bind_overlay).
    float   *d_overlay  = nullptr;
    size_t   ov_front   = 0;       // floats in front of d_logits_m: decode scratch or DFlash2 scratch
    float   *d_h_m      = nullptr; // [kWideM, kH]     residual stream
    float   *d_logits_m = nullptr; // (ov) [kMaxVer, lm_head_n]
    // decode / verify
    float   *d_q_m      = nullptr; // (ov) [kMaxVer, kQDim]
    float   *d_part     = nullptr; // (ov) [kPartFloats]    split-K partials
    float   *d_part_o   = nullptr; // (ov) [kMaxVer, kHeads, kTcSplits, kHeadDim] attention partials
    float   *d_part_ml  = nullptr; // (ov) [kMaxVer, kHeads, kTcSplits, 2]
    half    *d_xrot_h   = nullptr; // [max(kMaxVer*kI, 4*kMaxVer*kH)] FP16 rotated input (holds 4x [16,6656]!)
    int8_t  *d_xq_wide  = nullptr; // [kWideM, kI]     INT8 rotated input for wide prefill
    float   *d_xs_wide  = nullptr; // [kXsRows, kWideM] INT8 scale tables
    float   *d_taps_m   = nullptr; // [kMaxVer, 5 * kH] taps (verify) or [kWideM, kH] accumulated fc output (wide prefill)

    int sm_count = 70;

    // Left free by the KV cache: graph instantiation, WDDM headroom and fluctuations of the desktop
    static constexpr size_t kVramReserve = 280ull << 20;

    static constexpr int    kXs13 = 2 * 13 + 1; // rows of one kH-wide scale table (13 segments)
    static constexpr int    kXsRows = 5 * kXs13;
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

    GlTree  *d_tree     = nullptr; // tree of the next verify pass; linear unless a draft wrote it
    int     *d_row_map  = nullptr; // [kTreeDepth] accepted path of the last round (rows of d_taps_m)
    GlDraft *d_draft    = nullptr;

    // Pinned host staging for fast syncs
    int32_t *h_pred_id  = nullptr;
    GlDraft *h_draft    = nullptr;
    GlTree  *h_linear   = nullptr;
    float   *h_tk_v     = nullptr;
    int32_t *h_tk_i     = nullptr;

    // CUDA Graphs
    // A forward pass has one graph per context range, so that no layer launches an attention kernel without work:
    //   kNear: all rows in front of kTcMinPos (FP32 attention), kFar: all behind it (Tensor Cores), kMixed: both kernels,
    //   kCold: kFar + streaming of the global KV's host part. Prefill only knows kFar and kCold.
    // One is captured at startup, the others when a context first gets there.
    enum Range { kNear, kMixed, kFar, kCold, kNumRange };
    struct Pass {
        std::function<void()> record;
        cudaGraphExec_t ex[kNumRange] = {};
    };
    Pass ex_step1;
    Pass ex_ver[kNumVer];   // kVerWidths
    Pass ex_wide;           // kWideM rows
    Pass ex_wide_tap;       // kWideM rows + DFlash2 context K/V
    cudaStream_t cold_stream = nullptr;  // only used to record the parallel branch of kCold graphs
    cudaEvent_t  ev_stage_free = nullptr, ev_stage_full = nullptr;
    Range        range = kMixed;         // of the graph being recorded; kMixed is always right outside of graphs
    cudaGraphExec_t ex_df_draft     = nullptr;
    cudaGraphExec_t ex_df_ctx[kNumCtx] = {};    // kCtxWidths

    std::mt19937 rng{42};

    // Host-RAM prefix snapshot for instant Turn 2+ restore
    struct PrefixSnapshot {
        std::vector<int32_t> tokens;
        int                  pos = 0;
        std::vector<half>    swa_k, swa_v;
        std::vector<uint8_t> full;           // see GlimmerHybridKv::copy_full
        std::vector<uint8_t> df_kv;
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

    // Overlay layout (floats):
    //   decode:       | q | split-K partials | attention partials | logits |      DFlash2 scratch | logits |
    //   wide prefill: see the offsets in record_wide_prefill (logits never outlive the next wide prefill)
    static constexpr size_t kAttnSlots = (size_t)kMaxVer * kHeads * kTcSplits;
    size_t overlay_front() const {
        const size_t dec = (size_t)kMaxVer * kQDim + kPartFloats + kAttnSlots * (kHeadDim + 2);
        return (std::max(dec, use_df ? GlimmerDFlash2::scratch_floats() : 0) + 255) & ~(size_t)255;
    }
    size_t overlay_floats() const {
        const size_t wide = std::max((size_t)kWideM * kI, use_df ? GlimmerDFlash2::kWideCtxFloats : 0);
        return std::max(wide, overlay_front() + (size_t)kMaxVer * lm_head_n);
    }
    void bind_overlay() {
        ov_front   = overlay_front();
        d_q_m      = d_overlay;
        d_part     = d_q_m + (size_t)kMaxVer * kQDim;
        d_part_o   = d_part + kPartFloats;
        d_part_ml  = d_part_o + kAttnSlots * kHeadDim;
        d_logits_m = d_overlay + ov_front;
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
        max_seq = (max_ctx + 15) & ~15; // attention reads whole 16-key tiles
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
        if (const char* be = std::getenv("EMBER_DFLASH2_BETA")) df_beta = (float)std::atof(be);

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

        // Allocate scratch buffers
        bool ok =
            dev_alloc(d_h_m,      (size_t)kWideM * kH) &&
            dev_alloc(d_overlay,  overlay_floats()) &&
            dev_alloc(d_xrot_h,   (size_t)kMaxVer * 4 * kH) && // 4*6656=26624 >= kI=19968 (852 KB total!)
            dev_alloc(d_xq_wide,  (size_t)kWideM * kI) &&
            dev_alloc(d_xs_wide,  (size_t)kWideM * kXsRows) &&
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
            dev_alloc(d_df_toks,  kMaxVer) &&
            dev_alloc(d_tree,     1) &&
            dev_alloc(d_row_map,  kTreeDepth) &&
            dev_alloc(d_draft,    1);
        if (ok) bind_overlay();
        // DFlash2 scratch lives in the front of the overlay: never live across graphs, and disjoint from d_logits_m
        if (ok && use_df) ok = dev_alloc(d_taps_m, std::max((size_t)kMaxVer * kDfTapDim, (size_t)kWideM * kDfH)) &&
                               df.bind_scratch(d_overlay, ov_front, static_cast<const uint16_t*>(model.host_embd_pinned), sm_count);
        if (!ok) {
            std::fprintf(stderr, "[GLIMMER] Scratch allocation failed (%.1f MiB requested)\n", scratch_vram / 1048576.0);
            return false;
        }

        cudaHostAlloc(&h_pred_id, kMaxVer * sizeof(int32_t), cudaHostAllocDefault);
        cudaHostAlloc(&h_draft,   sizeof(GlDraft),           cudaHostAllocDefault);
        cudaHostAlloc(&h_linear,  sizeof(GlTree),            cudaHostAllocDefault);
        h_linear->set_linear();
        cudaHostAlloc(&h_tk_v,    kMaxVer * kTopKMax * sizeof(float),   cudaHostAllocDefault);
        cudaHostAlloc(&h_tk_i,    kMaxVer * kTopKMax * sizeof(int32_t), cudaHostAllocDefault);

        // The KV cache comes last and takes what is left
        if (!kv.init(max_seq, kVramReserve)) {
            std::fprintf(stderr, "[GLIMMER] KV allocation failed\n");
            return false;
        }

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
        a.tree  = d_tree;
        prep_launch(ly, a, M);
    }
    void prep_launch(const LayerPtrs& ly, GlQkvPrep& a, int rows) {
        const dim3 grid(kHeads + kKvHeads, rows);
        if (!ly.is_full) {
            const size_t off = (size_t)ly.swa_i * kSwaRing * kKvHeads * kHeadDim;
            a.swa_k = kv.d_swa_k + off; a.swa_v = kv.d_swa_v + off; a.ring = kSwaRing;
            gl_qkv_prep_kernel<false><<<grid, 32, 0, stream>>>(a);
        } else {
            a.full = kv.full(ly.full_i);
            gl_qkv_prep_kernel<true><<<grid, 32, 0, stream>>>(a);
        }
    }

    // Tensor Core attention for any number of rows; `rows` is also the stride of the partials
    void launch_attn_tc(const LayerPtrs& ly, const float* q, float* po, float* pml, int rows, int splits, const int* valid) {
        GlAttnTc a{};
        a.q = q; a.part_o = po; a.part_ml = pml; a.d_pos = d_pos; a.valid_rows = valid; a.rows = rows; a.splits = splits;
        a.min_pos = valid ? 0 : kTcMinPos;
        a.tree    = valid ? nullptr : d_tree;
        const dim3 grid((rows + 7) / 8 * kKvHeads, splits);
        if (!ly.is_full) {
            const size_t off = (size_t)ly.swa_i * kSwaRing * kKvHeads * kHeadDim;
            a.swa_k = kv.d_swa_k + off; a.swa_v = kv.d_swa_v + off;
            if (valid) gl_attn_tc_kernel<false><<<grid, 256, 0, stream>>>(a);       // wide prefill
            else       gl_attn_tc_kernel<false, true><<<grid, 256, 0, stream>>>(a); // decode
        } else {
            a.full = kv.full(ly.full_i);
            if (valid) gl_attn_tc_kernel<true><<<grid, 256, 0, stream>>>(a);       // wide prefill
            else       gl_attn_tc_kernel<true, true><<<grid, 256, 0, stream>>>(a); // decode
        }
    }

    // Split-K FlashDecoding, at most 4 query rows per block; rows from kTcMinPos on switch to Tensor Cores
    template <int M>
    void step_attn(const LayerPtrs& ly) {
        constexpr int kTile = (M > 4) ? 4 : M;
        GlAttnFp a{};
        a.q = d_q_m; a.part_o = d_part_o; a.part_ml = d_part_ml; a.d_pos = d_pos; a.tree = d_tree; a.rows = M;
        const dim3 grid(kHeads * kAttnSplits, (M + kTile - 1) / kTile);
        if (ly.is_full) a.full = kv.full(ly.full_i);
        else {
            const size_t off = (size_t)ly.swa_i * kSwaRing * kKvHeads * kHeadDim;
            a.swa_k = kv.d_swa_k + off; a.swa_v = kv.d_swa_v + off;
        }
        if (range <= kMixed) {
            if (ly.is_full) gl_attn_fp32_kernel<true,  kTile><<<grid, 256, 0, stream>>>(a);
            else            gl_attn_fp32_kernel<false, kTile><<<grid, 256, 0, stream>>>(a);
        }
        if (range >= kMixed) launch_attn_tc(ly, d_q_m, d_part_o, d_part_ml, M, kTcSplits, nullptr);
    }

    // Attention merge * sigmoid(gate) -> o_proj partials
    template <int M>
    void step_gate_rot(const LayerPtrs& ly) {
        const int sp = split_attn();
        gl_attn_merge_gate_rot_kernel<<<dim3(kHeads, M), 32, 0, stream>>>(
            d_part_o, d_part_ml, d_part + (size_t)sp * M * (kQDim + 2 * kKvDim),
            ly.attn_gate.svh, ly.o.suh, d_xrot_h, kTcSplits, range == kNear ? kAttnSplits : kTcSplits, sp, M);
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
        stage_layer(0);

        const Exl3Linear* prev = nullptr; // projection whose partials the next residual step consumes
        const uint16_t* prev_norm = nullptr;
        for (int l = 0; l < kLayers; ++l) {
            const LayerPtrs& ly = L[l];
            step_residual<M, 4>(prev, prev_norm, DO_TAPS ? tap_slot_of(l) : -1, ly.in_norm, true,
                                {&ly.q, &ly.k, &ly.v, &ly.attn_gate});
            step_qkvg<M>(ly);
            wait_stage(ly);
            step_prep<M>(ly);
            step_attn<M>(ly);
            if (ly.is_full) stage_layer(ly.full_i + 1);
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
    // Wide Batched INT8 Tensor-Core Prefill Recording (kWideM rows, *d_valid of them used)
    // -------------------------------------------------------------------------
    // Overlay offsets in units of kWideM floats. Stages overlap wherever the older data is already consumed:
    //   qkvg: | gate 4096 | Q 4096 | q k v partials 4608 | .. | x[4] INT8 (6656) |     attention partials reuse q k v + x
    //   o:    | partials 6656 |      MLP: | gate, up partials (half) 19968 |      down: | partials 2 * 6656 |
    static constexpr size_t kOvGate = 0, kOvQ = kQDim, kOvQkv = 2 * kQDim, kOvX4 = 2 * kH;
    static_assert(kOvQkv + kQDim + 2 * kKvDim <= kOvX4 && kOvX4 + kH <= kI && kOvQkv + kWideSplits * (kQDim + 2 * kHeads) <= kI);
    static constexpr int kWideSplitO = 1, kWideSplitDown = 2;
    static_assert(kWideSplitO * kH <= kOvX4 && kWideSplitDown * kH <= kOvX4);
    float* ovw(size_t off) const { return d_overlay + off * kWideM; }
    int8_t* wide_x4(int i) const { return reinterpret_cast<int8_t*>(ovw(kOvX4)) + (size_t)i * kWideM * kH; }
    float*  wide_xs(int i) const { return d_xs_wide + (size_t)i * kXs13 * kWideM; }

    template <int N_ROT>
    void wide_residual(const Exl3Linear* sub, int split, const uint16_t* post_w, const uint16_t* pre_w, const Exl3Linear* const (&next)[N_ROT]) {
        GlResidualStep a;
        a.h = d_h_m; a.rows = kWideM; a.pre_w = pre_w; a.valid_rows = d_valid;
        for (int i = 0; i < N_ROT; ++i) {
            a.suh[i] = next[i]->suh;
            a.xq[i]  = (N_ROT == 4) ? wide_x4(i) : d_xq_wide + (size_t)i * kWideM * kH;
            a.xs[i]  = wide_xs(i);
        }
        if (sub) {
            a.part = d_overlay; a.svh = sub->svh; a.post_w = post_w; a.split = split;
            gl_residual_step_kernel<N_ROT, true, true><<<kWideM, kResThreads, 0, stream>>>(a);
        } else {
            gl_residual_step_kernel<N_ROT, false, true><<<kWideM, kResThreads, 0, stream>>>(a);
        }
    }
    void wide_qkvg(const LayerPtrs& ly) {
        GlWideBatch<> b;
        b.valid_rows = d_valid;
        b.add(ly.q,         wide_x4(0), wide_xs(0), ovw(kOvQkv),                  kH, kQDim,  1);
        b.add(ly.k,         wide_x4(1), wide_xs(1), ovw(kOvQkv + kQDim),          kH, kKvDim, 1);
        b.add(ly.v,         wide_x4(2), wide_xs(2), ovw(kOvQkv + kQDim + kKvDim), kH, kKvDim, 1);
        b.add(ly.attn_gate, wide_x4(3), wide_xs(3), ovw(kOvGate),                 kH, kQDim,  1);
        launch_gl_wide_batch(stream, b);
    }
    void wide_prep(const LayerPtrs& ly) {
        GlQkvPrep a{};
        a.pq = ovw(kOvQkv); a.pk = ovw(kOvQkv + kQDim); a.pv = ovw(kOvQkv + kQDim + kKvDim);
        a.svq = ly.q.svh; a.svk = ly.k.svh; a.svv = ly.v.svh;
        a.split = 1; a.rows = kWideM; a.q_out = ovw(kOvQ); a.d_pos = d_pos; a.valid_rows = d_valid;
        prep_launch(ly, a, kWideM);
    }
    void wide_attn(const LayerPtrs& ly) {
        float* po = ovw(kOvQkv);
        launch_attn_tc(ly, ovw(kOvQ), po, po + (size_t)kWideM * kHeads * kWideSplits * kHeadDim, kWideM, kWideSplits, d_valid);
    }
    void wide_gate_rot(const LayerPtrs& ly) {
        const float* po = ovw(kOvQkv);
        gl_attn_merge_gate_rot_q8_kernel<<<kWideM, 256, 0, stream>>>(
            po, po + (size_t)kWideM * kHeads * kWideSplits * kHeadDim, ovw(kOvGate), ly.attn_gate.svh, ly.o.suh,
            d_xq_wide, d_xs_wide, kWideSplits, 1, d_valid);
    }
    void wide_o(const LayerPtrs& ly) {
        GlWideBatch<> b;
        b.valid_rows = d_valid;
        b.add(ly.o, d_xq_wide, d_xs_wide, d_overlay, kQDim, kH, kWideSplitO);
        launch_gl_wide_batch(stream, b);
    }
    void wide_gate_up(const LayerPtrs& ly) {
        half* part = reinterpret_cast<half*>(d_overlay);
        GlWideBatch<> b;
        b.valid_rows = d_valid;
        b.add(ly.mlp_gate, d_xq_wide,                       wide_xs(0), part,                       kH, kI, 1, true);
        b.add(ly.mlp_up,   d_xq_wide + (size_t)kWideM * kH, wide_xs(1), part + (size_t)kWideM * kI, kH, kI, 1, true);
        launch_gl_wide_batch(stream, b);
    }
    void wide_swiglu(const LayerPtrs& ly) {
        const half* part = reinterpret_cast<const half*>(d_overlay);
        gl_swiglu_rot_q8_kernel<<<kWideM, kResThreads, 0, stream>>>(
            part, part + (size_t)kWideM * kI, wide_xs(0) + (size_t)26 * kWideM, wide_xs(1) + (size_t)26 * kWideM,
            ly.mlp_gate.svh, ly.mlp_up.svh, ly.mlp_down.suh, d_xq_wide, wide_xs(2), d_valid);
    }
    void wide_down(const LayerPtrs& ly) {
        GlWideBatch<> b;
        b.valid_rows = d_valid;
        b.add(ly.mlp_down, d_xq_wide, wide_xs(2), d_overlay, kI, kH, kWideSplitDown);
        launch_gl_wide_batch(stream, b);
    }

    template <bool DO_TAPS>
    void record_wide_prefill() {
        gl_embed_norm_kernel<<<kWideM, 256, 0, stream>>>(static_cast<const uint16_t*>(model.d_embd_mapped), d_toks, d_h_m, d_valid);
        stage_layer(0);
        const Exl3Linear* prev = nullptr;
        const uint16_t* prev_norm = nullptr;
        for (int l = 0; l < kLayers; ++l) {
            const LayerPtrs& ly = L[l];
            wide_residual<4>(prev, kWideSplitDown, prev_norm, ly.in_norm, {&ly.q, &ly.k, &ly.v, &ly.attn_gate});
            if constexpr (DO_TAPS) {
                const int slot = tap_slot_of(l);
                if (slot >= 0) df.record_tap_wide(stream, d_h_m, slot, d_xq_wide, wide_xs(4), d_taps_m, d_valid);
            }
            wide_qkvg(ly);
            wait_stage(ly);
            wide_prep(ly);
            if (l == kLayers - 1) break; // only the last layer's K/V are needed
            wide_attn(ly);
            if (ly.is_full) stage_layer(ly.full_i + 1);
            wide_gate_rot(ly);
            wide_o(ly);
            wide_residual<2>(&ly.o, kWideSplitO, ly.post_attn, ly.pre_ffn, {&ly.mlp_gate, &ly.mlp_up});
            wide_gate_up(ly);
            wide_swiglu(ly);
            wide_down(ly);
            prev = &ly.mlp_down;
            prev_norm = ly.post_ffn;
        }
        if constexpr (DO_TAPS) df.record_context_wide(stream, d_taps_m, d_overlay, d_xs_wide, d_pos, d_valid);
        gl_add_pos_kernel<<<1, 1, 0, stream>>>(d_pos, d_valid);
    }

    // -------------------------------------------------------------------------
    // CUDA Graph Capture
    // -------------------------------------------------------------------------
    // Cold passes: the copy of global layer `f` starts as soon as the one before has been read, and runs next to the layers in
    // between. Layer f's K/V store waits for it, because it adds this pass's keys to the staging buffer.
    void stage_layer(int f) {
        if (range != kCold || f >= kFullLayers) return;
        cudaEventRecord(ev_stage_free, stream);
        cudaStreamWaitEvent(cold_stream, ev_stage_free, 0);
        gl_kv_stage_kernel<<<kStageBlocks, 256, 0, cold_stream>>>(kv.full(f), d_pos);
        cudaEventRecord(ev_stage_full, cold_stream);
    }
    void wait_stage(const LayerPtrs& ly) {
        if (range == kCold && ly.is_full) cudaStreamWaitEvent(stream, ev_stage_full, 0);
    }

    cudaGraphExec_t graph(Pass& p, Range r) {
        if (p.ex[r]) return p.ex[r];
        if (r == kCold && !cold_stream) {
            cudaStreamCreate(&cold_stream);
            cudaEventCreateWithFlags(&ev_stage_free, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_stage_full, cudaEventDisableTiming);
        }
        range = r;
        p.ex[r] = capture(p.record);
        range = kMixed;
        if (!p.ex[r]) { // no other graph gives the right result
            std::fprintf(stderr, "[GLIMMER] Capturing a graph failed (out of VRAM?)\n");
            std::exit(1);
        }
        return p.ex[r];
    }

    // Queue the pass for tokens [at, at + rows)
    void launch_pass(Pass& p, int at, int rows) {
        const bool wide = &p == &ex_wide || &p == &ex_wide_tap;
        const Range r = at + rows > kv.dev_ctx          ? kCold
                      : wide || at >= kTcMinPos         ? kFar
                      : at + rows <= kTcMinPos          ? kNear : kMixed;
        cudaGraphLaunch(graph(p, r), stream);
    }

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

    // DFlash2 draft = 5-layer block -> shared lm_head on slots 1..15 (row = slot - 1) -> top-16 -> selector tree
    void record_df_block() {
        df.record_block(stream, static_cast<const uint16_t*>(model.d_embd_mapped), d_df_toks, d_df_pos, lm_head.suh,
                        reinterpret_cast<int8_t*>(d_xrot_h), d_xs_wide);
    }
    void record_df_head() {
        launch_gl_exl3_mma<kDfSlots, true>(stream, lm_head, d_xrot_h, d_logits_m, kH, lm_head_n, d_xs_wide);
    }
    void record_df_select() {
        gl_topk_tile_kernel<<<dim3(kSampleTiles, kDfSlots), 256, 0, stream>>>(d_logits_m, lm_head_n, kDfTop, d_tk_tile_v, d_tk_tile_i);
        gl_topk_merge_kernel<<<kDfSlots, 256, 0, stream>>>(d_tk_tile_v, d_tk_tile_i, kDfTop, d_tk_v, d_tk_i);
        df.record_tree(stream, d_tk_i, d_tk_v, d_df_toks, d_tree);
        gl_pack_draft_kernel<<<1, 1, 0, stream>>>(d_df_toks, df.prob, d_tree, d_draft);
    }

    // Verify passes read consecutive tokens unless a draft wrote a tree after this
    void set_linear_tree() { cudaMemcpyAsync(d_tree, h_linear, sizeof(GlTree), cudaMemcpyHostToDevice, stream); }

    // Position after a verify pass at p0 and the accepted path, whose taps (rows of d_taps_m) go to the drafter next
    void commit_round(int p0, const GlPath& path) {
        gl_commit_round_kernel<<<1, 1, 0, stream>>>(d_pos, p0 + path.n, d_df_pos, p0, d_df_valid, d_row_map, path);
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
        set_linear_tree();
        const int at = std::min(512, max_seq / 2);
        GlPath four; four.n = 4;
        for (int k = 0; k < 4; ++k) four.node[k] = (uint8_t)k;
        auto best_ms = [&](cudaGraphExec_t ex, int iters) {
            float best = 1e9f;
            for (int i = 0; i < iters; ++i) {
                // Mid-sized context, so attention (which M > 8 runs twice) is part of the cost
                commit_round(at, four);
                cudaEventRecord(e0, stream);
                cudaGraphLaunch(ex, stream);
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess && ms > 0.0f) best = std::min(best, ms);
            }
            return best;
        };
        best_ms(ex_ver[2].ex[kNear], 1); // clocks up, first-touch
        const float d = best_ms(ex_df_draft, 4), c = best_ms(ex_df_ctx[0], 4);
        const float v8 = best_ms(ex_ver[2].ex[kNear], 2), v12 = best_ms(ex_ver[3].ex[kNear], 2), v16 = best_ms(ex_ver[4].ex[kNear], 2);
        if (std::max({d, c, v8, v12, v16}) < 1e8f) { // else keep the calibrated defaults
            t_fixed = d + c + 0.1f; // + host turnaround
            t_ver[0] = t_ver[1] = t_ver[2] = v8; t_ver[3] = v12; t_ver[4] = v16;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        reset();
        std::fprintf(stderr, "[glimmer-df2] round cost (ms): draft+ctx=%.2f | verify M=8: %.2f, M=12: %.2f, M=16: %.2f | beta=%.2f width=%s tree=%d\n",
                     t_fixed, t_ver[2], t_ver[3], t_ver[4], df_beta, fixed_df_width > 0 ? std::to_string(fixed_df_width).c_str() : "auto", (int)!df.linear);
    }

    void capture_graphs() {
        auto define = [&](Pass& p, std::function<void()> record) {
            p.record = std::move(record);
            graph(p, &p == &ex_wide || &p == &ex_wide_tap ? kFar : kNear);
        };
        define(ex_step1, [this]() { record_forward_m<1, true, false>(); });
        if (use_df) {
            define(ex_ver[0], [this]() { record_forward_m<2,  true, true>(); });
            define(ex_ver[1], [this]() { record_forward_m<4,  true, true>(); });
            define(ex_ver[2], [this]() { record_forward_m<8,  true, true>(); });
            define(ex_ver[3], [this]() { record_forward_m<12, true, true>(); });
            define(ex_ver[4], [this]() { record_forward_m<16, true, true>(); });

            ex_df_draft = capture([this]() { record_df_block(); record_df_head(); record_df_select(); });
            ex_df_ctx[0] = capture([&]() { df.record_context<4>(stream, d_taps_m, d_df_pos, d_df_valid, d_row_map); });
            ex_df_ctx[1] = capture([&]() { df.record_context<8>(stream, d_taps_m, d_df_pos, d_df_valid, d_row_map); });
            ex_df_ctx[2] = capture([&]() { df.record_context<16>(stream, d_taps_m, d_df_pos, d_df_valid, d_row_map); });
            define(ex_wide_tap, [this]() { record_wide_prefill<true>(); });
        }
        define(ex_wide, [this]() { record_wide_prefill<false>(); });
    }

    // -------------------------------------------------------------------------
    // Reset & Host-RAM Prefix Cache Snapshots
    // -------------------------------------------------------------------------
    void reset() {
        pos = 0;
        draft_queued = false;
        cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream);
        set_linear_tree();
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

        snap.full.resize((size_t)kFullLayers * GlimmerHybridKv::kFullBytes * pos);
        kv.copy_full(snap.full.data(), pos, true, stream);
        cudaStreamSynchronize(stream);
        if (use_df) {
            snap.df_kv.resize(kDfLayers * kDfKvBytes);
            for (int i = 0; i < kDfLayers; ++i)
                cudaMemcpy(snap.df_kv.data() + i * kDfKvBytes, df.L[i].kv, kDfKvBytes, cudaMemcpyDeviceToHost);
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

        cudaStreamSynchronize(stream); // copy_full writes mapped host memory directly
        pos = best->pos;
        draft_queued = false;
        cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream);

        const size_t swa_n = (size_t)kSwaLayers * kSwaRing * kKvHeads * kHeadDim;
        cudaMemcpyAsync(kv.d_swa_k, best->swa_k.data(), swa_n * sizeof(half), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(kv.d_swa_v, best->swa_v.data(), swa_n * sizeof(half), cudaMemcpyHostToDevice, stream);

        kv.copy_full(const_cast<uint8_t*>(best->full.data()), pos, false, stream);
        if (use_df && !best->df_kv.empty()) {
            for (int i = 0; i < kDfLayers; ++i)
                cudaMemcpyAsync(df.L[i].kv, best->df_kv.data() + i * kDfKvBytes, kDfKvBytes, cudaMemcpyHostToDevice, stream);
            df.set_min_pos(best->df_min_pos, stream);
        }
        return best_len;
    }

    // -------------------------------------------------------------------------
    // Stepping, Prefill, Sampling, and DFlash2 Speculative Decoding
    // -------------------------------------------------------------------------
    int32_t step_token(int32_t tok) {
        cudaMemcpyAsync(d_toks, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        launch_pass(ex_step1, pos, 1);
        cudaMemcpyAsync(h_pred_id, d_pred_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        ++pos;
        return h_pred_id[0];
    }

    // Prefill prompt[pi .. end), leave the last row's logits in d_logits_m[0] and return its greedy token.
    // Everything but the last 2 tokens runs in kWideM-row INT8 chunks; those 2 run in FP16. With DFlash2, the chunks that
    // reach into its 2048-token window also fill the drafter's K/V rings.
    int32_t prefill_prompt_exact(const std::vector<int32_t>& prompt, size_t pi) {
        const size_t total = prompt.size(), bulk_end = (total > 2) ? (total - 2) : 0;
        const size_t df_warm_start = (use_df && total > (size_t)kDfWindow) ? (total - kDfWindow) : pi;
        if (use_df && pi == 0) df.set_min_pos((int)df_warm_start, stream);

        while (pi < bulk_end) {
            const int n = (int)std::min<size_t>(kWideM, bulk_end - pi);
            cudaMemcpyAsync(d_toks, &prompt[pi], (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_valid, &n, sizeof(int), cudaMemcpyHostToDevice, stream);
            launch_pass(use_df && pi + n > df_warm_start ? ex_wide_tap : ex_wide, pos, n);
            pi += n;
            pos += n;
        }

        // Save prefill prefix snapshot right before the final tokens if the prompt is long enough
        if (pi >= 64) {
            std::vector<int32_t> pfx(prompt.begin(), prompt.begin() + pi);
            save_snapshot(snap_prefill, pfx);
        }

        if (!use_df || total - pi != 2) {
            int32_t next_tok = 0;
            for (; pi < total; ++pi) next_tok = step_token(prompt[pi]);
            return next_tok;
        }

        // Last 2 prompt tokens via ex_ver[0] (M=2): computes taps for BOTH tokens + exact logits for final token!
        const int p0 = pos;
        int32_t tail2[2] = {prompt[total - 2], prompt[total - 1]};
        cudaMemcpyAsync(d_toks, tail2, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        set_linear_tree();
        launch_pass(ex_ver[0], p0, 2);
        GlPath two;
        two.n = 2; two.node[1] = 1;
        commit_round(p0, two);
        launch_df_ctx(two.n);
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
        gl_begin_draft_kernel<<<1, 1, 0, stream>>>(d_df_toks, tok0, d_df_pos, p0, df.d_beta, df_beta);
        cudaGraphLaunch(ex_df_draft, stream);
        cudaMemcpyAsync(h_draft, d_draft, sizeof(GlDraft), cudaMemcpyDeviceToHost, stream);
        cudaStreamQuery(stream); // WDDM: submit the batch now instead of at the next synchronize
        draft_queued = true; queued_tok = tok0; queued_pos = p0;
    }

    // Verification width (index into kVerWidths) that maximizes expected accepted tokens per millisecond. The first W nodes
    // are the best W-node tree, and a node is accepted with probability prob[m] (cumulative along its path), so
    //   rate(W) = sum_{m < W} prob[m]^exp(-df_bias) / (t_draft + t_ctx + t_ver[W])
    int pick_width(int max_rem) {
        auto fits = [&](int wi) { return kVerWidths[wi] <= max_rem && pos + kVerWidths[wi] < max_seq - 1; };
        int best = 0;
        if (fixed_df_width > 0) {
            while (best < kNumVer - 1 && kVerWidths[best] < fixed_df_width) ++best;
            while (best > 0 && !fits(best)) --best;
            return best;
        }
        const float gamma = std::exp(-df_bias);
        float best_rate = 0.0f, expect = 0.0f;
        int m = 0;
        for (int wi = 0; wi < kNumVer && (wi == 0 || fits(wi)); ++wi) {
            for (; m < kVerWidths[wi]; ++m) expect += std::pow(std::min(1.0f, std::max(1e-6f, h_draft->prob[m])), gamma);
            const float rate = expect / (t_fixed + t_ver[wi]);
            if (rate > best_rate) { best_rate = rate; best = wi; df_expect = expect; }
        }
        return best;
    }

    // One DFlash-2 speculative round:
    //   1. Draft a tree of 16 nodes behind anchor `tok0` at `pos` (normally already queued by the previous round)
    //   2. Pick the verification width with the best expected throughput
    //   3. Verify the first W nodes in 1 CUDA-graphed 52-layer forward pass
    //   4. Walk down the tree with the target's own tokens (greedy or sampled: the output distribution is exactly that of
    //      M = 1 decoding), move the K/V of the path together, then queue context injection and the next draft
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
        launch_pass(ex_ver[wi], p0, W);

        const bool penalties  = (rep_pen != 1.0f || pres_pen != 0.0f);
        const bool stochastic = (temp > 1e-4f && top_k != 1);
        if (penalties) {
            gl_penalize_kernel<<<dim3((kVocab + 255) / 256, W), 256, 0, stream>>>(
                d_logits_m, d_last, d_toks, d_tree, rep_pen, pres_pen, lm_head_n);
        }

        if (stochastic || penalties) {
            fetch_topk_candidates(d_logits_m, W, stochastic ? top_k : 1);
        } else {
            cudaMemcpyAsync(h_pred_id, d_pred_id, (size_t)W * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
        }

        // out_acc[0] = tok0 (already verified); follow the child that carries the target's token as long as there is one
        const GlDraft& dr = *h_draft;
        GlPath path;
        bool   moved = false;
        for (int cur = 0; cur >= 0;) {
            const int k = path.n++;
            path.node[k] = (uint8_t)cur;
            out_acc[k]   = dr.toks[cur];
            moved |= cur != k;
            out_bonus = (stochastic || penalties) ? sample_from_candidates(cur, temp, top_p, stochastic ? top_k : 1) : h_pred_id[cur];
            int next = -1;
            for (int m = cur + 1; m < W && next < 0; ++m)
                if (dr.tree.depth[m] == k + 1 && dr.tree.anc[m][k] == cur && dr.toks[m] == out_bonus) next = m;
            cur = next;
        }
        const int n_acc = path.n;

        if (fixed_df_width <= 0) df_bias = std::min(1.2f, std::max(-1.2f, df_bias + 0.05f * ((float)n_acc - df_expect)));

        // Slots p0 + n_acc .. p0 + W - 1 are simply overwritten by the next pass
        pos = p0 + n_acc;
        if (moved) gl_kv_compact_kernel<<<kLayers, 128, 0, stream>>>(GlCompact{kv.d_swa_k, kv.d_swa_v, kv.full(0), kv.full(1)}, path, p0);
        commit_round(p0, path);
        launch_df_ctx(n_acc);
        if (penalties) gl_commit_history_kernel<<<1, 1, 0, stream>>>(d_last, d_toks, step0, path);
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

    // Wide prefill per component, and how prefill / decode scale with context length (KV contents do not matter here)
    template <typename Bench>
    void profile_wide(Bench&& bench_ms) {
        const int full = kWideM;
        cudaMemcpyAsync(d_valid, &full, sizeof(int), cudaMemcpyHostToDevice, stream);
        const LayerPtrs& ls = L[0];
        const LayerPtrs& lf = L[3];
        auto at = [&](int p) { cudaMemcpyAsync(d_pos, &p, sizeof(int), cudaMemcpyHostToDevice, stream); };
        at(std::min(2048, max_seq - kWideM));
        // Order matters: every step finds the outputs of the one before it.
        const double t_ra = bench_ms([&]() { wide_residual<4>(&ls.mlp_down, kWideSplitDown, ls.post_ffn, ls.in_norm, {&ls.q, &ls.k, &ls.v, &ls.attn_gate}); }, 8) * 52;
        const double t_qk = bench_ms([&]() { wide_qkvg(ls); }, 8) * 52;
        const double t_pr = bench_ms([&]() { wide_prep(ls); }, 8) * 52;
        const double t_sw = bench_ms([&]() { wide_attn(ls); }, 8) * 39;
        const double t_fu = bench_ms([&]() { wide_attn(lf); }, 8) * 13;
        const double t_gr = bench_ms([&]() { wide_gate_rot(ls); }, 8) * 52;
        const double t_o  = bench_ms([&]() { wide_o(ls); }, 8) * 52;
        const double t_rm = bench_ms([&]() { wide_residual<2>(&ls.o, kWideSplitO, ls.post_attn, ls.pre_ffn, {&ls.mlp_gate, &ls.mlp_up}); }, 8) * 52;
        const double t_gu = bench_ms([&]() { wide_gate_up(ls); }, 8) * 52;
        const double t_si = bench_ms([&]() { wide_swiglu(ls); }, 8) * 52;
        const double t_dn = bench_ms([&]() { wide_down(ls); }, 8) * 52;
        std::printf("KPROF wide W=%d ctx=2K (ms x52L): res_attn=%.2f qkvg=%.2f prep=%.2f swa=%.2f full=%.2f gate_rot=%.2f o=%.2f res_mlp=%.2f mlp_gu=%.2f swiglu=%.2f mlp_dn=%.2f | sum=%.2f\n",
                    kWideM, t_ra, t_qk, t_pr, t_sw, t_fu, t_gr, t_o, t_rm, t_gu, t_si, t_dn,
                    t_ra + t_qk + t_pr + t_sw + t_fu + t_gr + t_o + t_rm + t_gu + t_si + t_dn);
        for (int ctx : {2048, 32768, 65536, 120000}) {
            if (ctx + kWideM > max_seq) break;
            const double w = bench_ms([&]() { at(ctx); launch_pass(ex_wide, ctx, kWideM); }, 3);
            const double g = bench_ms([&]() { at(ctx); launch_pass(ex_step1, ctx, 1); }, 3);
            std::printf("KPROF ctx=%d: wide%d=%.2f ms (%.0f tok/s)", ctx, kWideM, w, 1000.0 * kWideM / w);
            if (use_df) {
                const double wt = bench_ms([&]() { at(ctx); launch_pass(ex_wide_tap, ctx, kWideM); }, 3);
                const double v8 = bench_ms([&]() { at(ctx); launch_pass(ex_ver[2], ctx, 8); }, 3);
                const double v16 = bench_ms([&]() { at(ctx); launch_pass(ex_ver[4], ctx, 16); }, 3);
                std::printf(" | wide+taps=%.2f ms | M8=%.2f ms M16=%.2f ms", wt, v8, v16);
            }
            std::printf(" | M1=%.2f ms\n", g);
        }
        std::fflush(stdout);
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
        double g1 = bench_ms([&]() { restore_p(); launch_pass(ex_step1, pos, 1); }, 20);
        std::printf("KPROF graph_M1=%.3f ms (%.2f tok/s)\n", g1, 1000.0 / g1);
        if (use_df) {
            for (int wi = 0; wi < kNumVer; ++wi) {
                double gm = bench_ms([&]() { restore_p(); launch_pass(ex_ver[wi], pos, kVerWidths[wi]); }, 12);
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
        profile_wide(bench_ms);
        restore_p();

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

        // DFSET <width|0=auto> [beta]: retune verification width selection without reloading the model
        if (cmd == "DFSET") {
            iss >> runner.fixed_df_width >> runner.df_beta;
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
                    int32_t acc[ember::glimmer::kMaxVer];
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
                            runner.d_logits_m, runner.d_last, runner.d_toks, runner.d_tree, rep_pen, pres_pen, runner.lm_head_n);
                        GlPath one; one.n = 1;
                        gl_commit_history_kernel<<<1, 1, 0, runner.stream>>>(runner.d_last, runner.d_toks, n_gen - 1, one);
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
