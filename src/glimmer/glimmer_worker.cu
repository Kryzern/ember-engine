// Ember Muse-Glimmer-1.5-30B EXL3 CUDA-Graphed Streaming Worker (v2.2.0)
//
// Features:
//   - All 52 dense layers + lm_head in one contiguous VRAM arena; embed_tokens (2.51 GiB BF16)
//     in CUDA-mapped pinned host RAM (0 VRAM); vision tower skipped (lazy vision)
//   - Hybrid KV cache: 39 lossless FP16 sliding-window rings (2048 + one prefill chunk) + 13 global NoPE Q4_0, in VRAM as far
//     as it fits (the tail of very long contexts goes to mapped host RAM instead of spilling the whole engine)
//   - Native EXL3 DFlash-2 block-16 speculative decoding (0.91 GiB VRAM + 197 MiB host codebooks): INT8 drafter, best-first
//     speculative tree, 16-row verification, exact greedy + stochastic (rejection sampling) decoding
//   - Wide INT8 Tensor Core (m16n8k32) EXL3 batched prefill (256 rows per graph) with FP16 Tensor Core attention
//   - Exact temperature / top_k / top_p sampling over the whole vocabulary (GPU candidate lists + tail mass, host fallback)
//   - Commands: GEN, GENS, GENX, SCORE, PROFILE, KPROF, DFSET, QUIT

#include "glimmer_loader.hpp"
#include "glimmer_kernels.cuh"
#include "glimmer_thinkingless.cuh"
#include "glimmer_kv.cuh"
#include "glimmer_dflash2.cuh"
#include "glimmer_lmq.cuh"
#include "glimmer_vision.cuh"
#include "../worker/command_reader.hpp"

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
#include <unordered_map>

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
__global__ void gl_begin_draft_kernel(int32_t* d_df_toks, int32_t tok0, int32_t* d_df_pos, int df_pos, GlDraftCtl* d_ctl, GlDraftCtl ctl) {
    d_df_toks[0] = tok0; *d_df_pos = df_pos; *d_ctl = ctl;
}

// Distribution a token is sampled from: temperature, then top_k, then top_p. Weights are not normalized: `mass` is their sum
// and includes `rest`, the mass of tokens that are part of the distribution but not listed.
struct GlTarget {
    std::vector<int32_t> id;
    std::vector<double>  p;
    double mass = 0.0, rest = 0.0;
};

// Total variation distance between the top_p nuclei (temp = 1) of a reference and of `logits`. The reference is only known by its
// `n` best log-probabilities (ids / lp, descending): tokens outside of them count as one lump. If they do not reach top_p, both
// nuclei are normalized by top_p itself, which is off by less than the probability of one of those tokens.
static double top_p_tv(const float* logits, double lse, const int32_t* ids, const float* lp, int n, double top_p) {
    double cum = 0.0;
    int keep = 0;
    while (keep < n && cum < top_p) cum += std::exp((double)lp[keep++]);
    const bool   closed = cum >= top_p;
    const double pz = closed ? cum : top_p;
    // Student nucleus: a token is in it if the tokens in front of it hold less than top_p
    static std::vector<std::pair<float, int32_t>> top;
    size_t m = 0;
    double qz = 0.0;
    std::vector<double> q(n, 0.0);
    auto better = [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    for (size_t want = 256; qz < top_p; want *= 8) {
        top.resize(kVocab);
        for (int v = 0; v < kVocab; ++v) top[v] = {logits[v], v};
        want = std::min<size_t>(want, kVocab);
        std::partial_sort(top.begin(), top.begin() + want, top.end(), better);
        for (m = 0, qz = 0.0; m < want && qz < top_p; ++m) qz += std::exp((double)(float)(top[m].first - lse));
        if (want == (size_t)kVocab) break;
    }
    if (!closed) qz = top_p;
    double p_in = 0.0, q_in = 0.0, d = 0.0;
    for (int k = 0; k < n; ++k) {
        const auto it = std::find_if(top.begin(), top.begin() + m, [&](const auto& e) { return e.second == ids[k]; });
        const double qk = it != top.begin() + m ? std::exp((double)(float)(it->first - lse)) / qz : 0.0;
        const double pk = k < keep ? std::exp((double)lp[k]) / pz : 0.0;
        d += std::fabs(pk - qk); p_in += pk; q_in += qk;
    }
    return 0.5 * (d + std::fabs(p_in - q_in)); // the lumps are 1 - p_in and 1 - q_in
}

struct GlGenParams {
    float temp     = 0.0f;
    float top_p    = 0.95f;
    int   top_k    = 0;     // <= 0: off
    float rep_pen  = 1.0f;
    float pres_pen = 0.0f;
    bool penalties()  const { return rep_pen != 1.0f || pres_pen != 0.0f; }
    bool stochastic() const { return temp > 1e-4f && top_k != 1; }
};

struct GlimmerRunner {
    std::string          model_dir_path;
    GlimmerExl3Model     model;
    GlimmerHybridKv      kv;
    GlimmerDFlash2       df;
    GlDraftLmQ           df_lmq;
    GlimmerVisionEncoder vision;
    int                  df_lm_bits = -1;     // -1=auto (3-bit if full max_ctx KV + 560 MiB fit), 0=exact 6-bit, 2/3=force
    int              df_lm_rescore = 0;   // EMBER_DF_LM_RESCORE: 0=off, 1..32=top_b 128-col blocks per slot rescored in exact EXL3
    int              split_gu_override = 0; // EMBER_SPLIT_GU: 0=auto(gl_pick_split), 1..4=force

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
    int   df_width       = 16;            // nodes to verify, see kVerWidths
    // Selector score -> P(the target picks this child) = softmax(beta * score). Fitted on 14K draft positions of 12 prompts:
    // the predicted number of accepted tokens is within 3% of the real one for every tree size from 4 to 32 nodes.
    float df_beta        = 4.0f;          // optimal across 17 prompts (P12 + P5) vs 5.0/3.5/6.0
    float df_beta_slope  = 0.0f;          // EMBER_DFLASH2_BETA_SLOPE: beta(d) = max(0.1, df_beta + df_beta_slope * d)
    // Stochastic targets: children are drawn from softmax(df_q_beta * score). Sharp, so that only near ties are really random.
    float df_q_beta      = 9.0f;

    // Supported verify widths (set via EMBER_DFLASH2_WIDTH or DFSET)
    static constexpr int kVerWidths[]  = {2, 8, 16, kMaxVer}; // the last one is for copy rounds only
    static constexpr int kNumVer       = 4;
    static constexpr int kCtxWidths[]  = {4, 8, 16};
    static constexpr int kNumCtx       = 3;
    bool    fast_attn     = true;         // 1-part INT8-QK/FP16-PV TC decode attention (EMBER_ATTN_FAST=0 for 2-part PRECISE)
    bool    round_queued = false;         // the round for (queued_tok, queued_pos) is already on the stream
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

    // Optional runtime directional ablation (EMBER_ABL=<file.bin|live>)
    float     *d_abl_dirs  = nullptr; // [abl_dir_cap, kH]
    GlAblSlot *d_abl_cfg   = nullptr; // [kAblSlots]
    int       *d_abl_votes = nullptr; // [1 + kWideM]: [0]=turn latched flag, [1+m]=per-token vote count
    int        abl_dir_cap = 0;
    bool       use_abl     = false;
    float     *d_probe_h   = nullptr; // lazy [kAblSlots, kH] for PROBE_ACT

    // Optional rank-1 Thinkingless LoRA (EMBER_THINKINGLESS=<dir|adapter_model.safetensors>)
    ThinkinglessAdapter tl;
    float     *d_tl_in     = nullptr; // [kWideM, kH]
    float     *d_tl_x      = nullptr; // [kWideM, kQDim]
    float     *d_tl_z      = nullptr; // [kWideM]

    int sm_count = 70;

    // Left free by the KV cache: 180 MiB headroom for WDDM + 40 MiB for CUDA graphs (keeps ~0.18 GiB free, unlocks dev_ctx=65K @ 128K!)
    static constexpr size_t kVramReserve = 256ull << 20;

    static constexpr int    kXs13 = 2 * 13 + 1; // rows of one kH-wide scale table (13 segments)
    static constexpr int    kXsRows = 5 * kXs13;
    // Partials of one stage at a time: {q,k,v,gate} | o | {gate,up} | down
    static constexpr int    kMaxSplitGu = 4;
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
    float   *d_tk_tile_v = nullptr; // [kDfSlots, kSampleTiles, kDfTop]
    int32_t *d_tk_tile_i = nullptr; // [kDfSlots, kSampleTiles, kDfTop]
    float   *d_tk_v     = nullptr; // [kDfSlots, kDfTop]
    int32_t *d_tk_i     = nullptr; // [kDfSlots, kDfTop]
    int     *d_hist     = nullptr; // [kMaxVer, kCandBins] all zero between uses
    GlCand  *d_cand     = nullptr; // [kMaxVer]
    int     *d_last     = nullptr; // [kVocab] penalty history
    int32_t *d_df_toks  = nullptr; // [kMaxVer]

    GlTree  *d_tree     = nullptr; // tree of the next verify pass; linear unless a draft wrote it
    int     *d_row_map  = nullptr; // [kTreeDepth] accepted path of the last round (rows of d_taps_m)
    GlDraft *d_draft    = nullptr;

    // Pinned host staging for fast syncs
    int32_t *h_pred_id  = nullptr;
    GlDraft *h_draft    = nullptr;
    GlTree  *h_linear   = nullptr;
    GlCand  *h_cand     = nullptr;
    float   *h_row      = nullptr; // [kVocab] logits of one row, for the rare distribution kCandMax tokens do not cover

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

    std::mt19937 rng{std::random_device{}()};
    bool         fixed_seed = false;

    // Zero-VRAM multimodal image embedding storage (mapped pinned host RAM; fixed device pointer for CUDA graphs)
    const uint16_t** d_img_ptr         = nullptr; // 8-byte device slot holding d_img_embs_mapped
    uint16_t*        h_img_embs_pin    = nullptr;
    const uint16_t*  d_img_embs_mapped = nullptr;
    size_t           img_embs_cap_rows = 0;
    size_t           img_embs_rows     = 0;
    std::vector<std::string> pending_img_hashes;
    std::vector<size_t>      pending_img_ntoks;
    std::unordered_map<std::string, std::vector<uint16_t>> img_cache;
    std::vector<std::string>                               img_cache_lru;

    // Host-RAM prefix snapshot for instant Turn 2+ restore
    struct PrefixSnapshot {
        std::vector<int32_t>     tokens;
        std::vector<std::string> img_hashes;
        int                      pos = 0;
        std::vector<half>        swa_k, swa_v;
        std::vector<uint8_t>     full;           // see GlimmerHybridKv::copy_full
        std::vector<uint8_t>     df_kv;
        int                      df_min_pos = 0;
    };
    PrefixSnapshot snap_prefill, snap_postgen;

    void clear_images() {
        pending_img_hashes.clear();
        pending_img_ntoks.clear();
        img_embs_rows = 0;
    }

    bool append_image_embs(const std::vector<uint16_t>& emb, const std::string& hash) {
        const size_t nrows = emb.size() / kH;
        if (nrows == 0 || emb.size() != nrows * kH) return false;
        const size_t need = img_embs_rows + nrows;
        if (need > img_embs_cap_rows) {
            const size_t new_cap = std::max(need, std::max<size_t>(2048, img_embs_cap_rows * 2));
            uint16_t* new_h = nullptr;
            if (cudaHostAlloc(&new_h, new_cap * kH * sizeof(uint16_t), cudaHostAllocMapped) != cudaSuccess) return false;
            if (h_img_embs_pin && img_embs_rows > 0) {
                std::memcpy(new_h, h_img_embs_pin, img_embs_rows * kH * sizeof(uint16_t));
            }
            if (h_img_embs_pin) cudaFreeHost(h_img_embs_pin);
            h_img_embs_pin = new_h;
            void* dp = nullptr;
            cudaHostGetDevicePointer(&dp, h_img_embs_pin, 0);
            d_img_embs_mapped = static_cast<const uint16_t*>(dp);
            img_embs_cap_rows = new_cap;
            cudaMemcpyAsync(d_img_ptr, &d_img_embs_mapped, sizeof(const uint16_t*), cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);
        }
        std::memcpy(h_img_embs_pin + img_embs_rows * kH, emb.data(), emb.size() * sizeof(uint16_t));
        img_embs_rows += nrows;
        pending_img_hashes.push_back(hash);
        pending_img_ntoks.push_back(nrows);
        return true;
    }

    int encode_image_file(int H, int W, const std::string& path, const std::string& hash) {
        if (!hash.empty()) {
            auto it = img_cache.find(hash);
            if (it != img_cache.end()) {
                if (!append_image_embs(it->second, hash)) return -1;
                return (int)(it->second.size() / kH);
            }
        }
        const size_t nfloats = (size_t)3 * H * W;
        std::vector<float> rgb(nfloats);
        std::ifstream f(path, std::ios::binary);
        if (!f.read(reinterpret_cast<char*>(rgb.data()), (std::streamsize)(nfloats * sizeof(float)))) {
            std::fprintf(stderr, "[GLIMMER-VISION] Failed to read raw RGB file %s (%dx%d)\n", path.c_str(), W, H);
            return -1;
        }
        cudaStreamSynchronize(stream); // ensure d_overlay is idle before staging vision weights
        std::vector<uint16_t> emb;
        if (!vision.encode_image(model_dir_path, rgb.data(), H, W, d_overlay, overlay_floats() * sizeof(float), emb, stream)) {
            return -1;
        }
        if (!hash.empty()) {
            if (img_cache_lru.size() >= 16) {
                img_cache.erase(img_cache_lru.front());
                img_cache_lru.erase(img_cache_lru.begin());
            }
            img_cache[hash] = emb;
            img_cache_lru.push_back(hash);
        }
        if (!append_image_embs(emb, hash)) return -1;
        return (int)(emb.size() / kH);
    }

    std::vector<std::string> img_hashes_in_prefix(const std::vector<int32_t>& toks) const {
        size_t pads = 0;
        for (int32_t t : toks) if (t == kImagePatchTok) ++pads;
        std::vector<std::string> out;
        size_t rows = 0;
        for (size_t k = 0; k < pending_img_hashes.size() && rows < pads; ++k) {
            rows += pending_img_ntoks[k];
            out.push_back(pending_img_hashes[k]);
        }
        return (rows == pads) ? out : std::vector<std::string>{};
    }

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

    // Fails before the multi-GiB load when the GPU is missing, too old (the kernels need mma.sync / cp.async, sm_80+),
    // or when the binary carries no cubin/PTX for it (e.g. built for sm_120a only and run on an L4 = sm_89).
    static bool check_device() {
        int n_dev = 0, dev = 0, rt = 0, drv = 0;
        cudaError_t err = cudaGetDeviceCount(&n_dev);
        if (err != cudaSuccess || n_dev == 0) {
            std::fprintf(stderr, "[GLIMMER] No CUDA device: %s\n", err != cudaSuccess ? cudaGetErrorString(err) : "0 devices");
            return false;
        }
        cudaGetDevice(&dev);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, dev);
        cudaRuntimeGetVersion(&rt);
        cudaDriverGetVersion(&drv);
        std::fprintf(stderr, "[GLIMMER] Device %d: %s sm_%d%d, %.2f GiB, %d SMs | CUDA runtime %d.%d, driver %d.%d\n",
                     dev, prop.name, prop.major, prop.minor, prop.totalGlobalMem / (double)(1ULL << 30),
                     prop.multiProcessorCount, rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
        if (prop.major < 8) {
            std::fprintf(stderr, "[GLIMMER] sm_%d%d is not supported: Ampere (sm_80) or newer is required\n", prop.major, prop.minor);
            return false;
        }
        cudaFuncAttributes fa{};
        err = cudaFuncGetAttributes(&fa, gl_add_pos_const_kernel);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[GLIMMER] This build has no kernel image for sm_%d%d (%s). Rebuild with "
                         "-gencode arch=compute_%d%d,code=sm_%d%d (Linux: EMBER_CUDA_ARCH=%d%d build_glimmer.sh)\n",
                         prop.major, prop.minor, cudaGetErrorString(err),
                         prop.major, prop.minor, prop.major, prop.minor, prop.major, prop.minor);
            return false;
        }
        return true;
    }

    bool init(const std::string& model_dir, int max_ctx) {
        if (const char* sd = std::getenv("EMBER_SEED")) {
            rng.seed((uint32_t)std::strtoul(sd, nullptr, 10));
            fixed_seed = true;
            std::fprintf(stderr, "[GLIMMER] RNG seed fixed via EMBER_SEED=%s\n", sd);
        } else {
            std::random_device rd;
            const uint64_t ns = (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count();
            std::seed_seq ss{rd(), rd(), rd(), rd(), (uint32_t)ns, (uint32_t)(ns >> 32)};
            rng.seed(ss);
        }
        model_dir_path = model_dir;
        max_seq = (max_ctx + 15) & ~15; // attention reads whole 16-key tiles
        if (!check_device()) return false;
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
        if (const char* fw = std::getenv("EMBER_DFLASH2_WIDTH")) df_width = std::atoi(fw) > 0 ? std::atoi(fw) : kDraftRows;
        if (const char* be = std::getenv("EMBER_DFLASH2_BETA")) df_beta = (float)std::atof(be);
        if (const char* bs = std::getenv("EMBER_DFLASH2_BETA_SLOPE")) df_beta_slope = (float)std::atof(bs);
        if (const char* qb = std::getenv("EMBER_DFLASH2_QBETA")) df_q_beta = std::max(0.01f, (float)std::atof(qb));
        if (const char* lb = std::getenv("EMBER_DF_LM_BITS")) df_lm_bits = std::atoi(lb);
        if (const char* lr = std::getenv("EMBER_DF_LM_RESCORE")) df_lm_rescore = std::max(0, std::min(32, std::atoi(lr)));
        if (const char* sg = std::getenv("EMBER_SPLIT_GU")) split_gu_override = std::max(0, std::min(kMaxSplitGu, std::atoi(sg)));
        if (const char* fa = std::getenv("EMBER_ATTN_FAST")) fast_attn = (fa[0] != '0');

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
            dev_alloc(d_tk_tile_v, (size_t)kDfSlots * kSampleTiles * kDfTop) &&
            dev_alloc(d_tk_tile_i, (size_t)kDfSlots * kSampleTiles * kDfTop) &&
            dev_alloc(d_tk_v,     (size_t)kDfSlots * kDfTop) &&
            dev_alloc(d_tk_i,     (size_t)kDfSlots * kDfTop) &&
            dev_alloc(d_hist,     (size_t)kMaxVer * kCandBins) &&
            dev_alloc(d_cand,     kMaxVer) &&
            dev_alloc(d_last,     kVocab) &&
            dev_alloc(d_df_toks,  kMaxVer) &&
            dev_alloc(d_tree,     1) &&
            dev_alloc(d_row_map,  kTreeDepth) &&
            dev_alloc(d_draft,    1) &&
            dev_alloc(d_img_ptr,  1);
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
        cudaHostAlloc(&h_cand,    kMaxVer * sizeof(GlCand),  cudaHostAllocDefault);
        cudaHostAlloc(&h_row,     kVocab * sizeof(float),    cudaHostAllocDefault);

        // Optional draft-only 1-bit block-screen + exact EXL3 rescore of lm_head (161.1 MiB VRAM, 100% lossless verify).
        // Auto-enables 1b_r24 when full max_ctx KV + 200 MiB fit cleanly in VRAM (e.g. kfc-3.35 on 16GB, King-v2 on 24GB+).
        if (use_df && df_lm_bits != 0) {
            int want = df_lm_bits;
            if (want < 0) {
                const size_t free_b = GlimmerHybridKv::free_vram();
                const size_t kv_need = (92ull << 20) + (size_t)kFullLayers * GlimmerHybridKv::kFullBytes * (size_t)max_seq;
                want = (free_b > kVramReserve + kv_need + (200ull << 20)) ? 1 : 0;
                if (want == 1 && df_lm_rescore <= 0) df_lm_rescore = 24;
            }
            if (want == 1 || want == 2 || want == 3) build_draft_lmq(df_lmq, lm_head, kH, lm_head_n, want, stream);
        }

        // Optional runtime directional ablation (EMBER_ABL=<path.bin|live>)
        if (const char* ab = std::getenv("EMBER_ABL")) {
            if (ab[0] != '\0' && std::strcmp(ab, "0") != 0) {
                if (std::strcmp(ab, "live") == 0) {
                    abl_dir_cap = kAblSlots * kAblMaxRank; // 420 dirs = ~11.18 MiB for live sweeping
                    if (dev_alloc(d_abl_dirs, (size_t)abl_dir_cap * kH) && dev_alloc(d_abl_cfg, kAblSlots) && dev_alloc(d_abl_votes, 1 + kWideM)) {
                        use_abl = true;
                        std::fprintf(stderr, "[GLIMMER-ABL] Live runtime ablation arena ready (cap=%d dirs, %.2f MiB)\n",
                                     abl_dir_cap, ((size_t)abl_dir_cap * kH * sizeof(float)) / 1048576.0);
                    }
                } else {
                    if (!load_ablation_file(ab, true)) return false;
                }
            }
        }

        // Optional rank-1 Thinkingless LoRA (EMBER_THINKINGLESS=<dir|adapter_model.safetensors>)
        if (const char* tlp = std::getenv("EMBER_THINKINGLESS")) {
            if (tlp[0] != '\0' && std::strcmp(tlp, "0") != 0) {
                float tl_scale = 1.0f;
                if (const char* sc = std::getenv("EMBER_THINKINGLESS_SCALE")) {
                    if (sc[0] != '\0') tl_scale = (float)std::atof(sc);
                }
                if (!tl.load(tlp, tl_scale)) return false;
                if (!dev_alloc(d_tl_in, (size_t)kWideM * kH) ||
                    !dev_alloc(d_tl_x,  (size_t)kWideM * kQDim) ||
                    !dev_alloc(d_tl_z,  (size_t)kWideM)) {
                    std::fprintf(stderr, "[GLIMMER-TL] Scratch allocation failed\n");
                    return false;
                }
            }
        }

        // The KV cache comes last and takes what is left
        if (!kv.init(max_seq, kVramReserve)) {
            std::fprintf(stderr, "[GLIMMER] KV allocation failed\n");
            return false;
        }

        capture_graphs();
        if (graph_failed) return false;
        if (cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            std::fprintf(stderr, "[GLIMMER] CUDA error during init: %s\n", cudaGetErrorString(err));
            return false;
        }

        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        std::fprintf(stderr,
                     "[GLIMMER] Engine READY: lm_head_n=%d (w16=%d) | scratch=%.1f MiB | dflash2=%s (df_lm=%db,res=%d) | free_vram=%.2f / %.2f GiB\n",
                     lm_head_n, lm_head.w16, scratch_vram / 1048576.0,
                     use_df ? "ON" : "OFF", df_lmq.bits > 0 ? df_lmq.bits : 6, df_lmq.bits > 0 ? df_lm_rescore : 0,
                     fb / (double)(1ULL << 30), tb / (double)(1ULL << 30));
        return true;
    }

    // -------------------------------------------------------------------------
    // Core Forward Pass Recording (M = 1, 2, 8, 16)
    // -------------------------------------------------------------------------
    int split_attn() const { return gl_pick_split(2 * kQDim + 2 * kKvDim, sm_count); }
    int split_sub()  const { return gl_pick_split(kH, sm_count); }
    int split_gu()   const { return split_gu_override > 0 ? split_gu_override : gl_pick_split(2 * kI, sm_count, 2); }

    template <int M> half* xrot_slot(int i) const { return d_xrot_h + (size_t)i * M * kH; }

    // Load EABL v1 runtime ablation file. When `initial` is true, allocates exact GPU capacity (or at least kAblSlots);
    // when false (ABL_LOAD command), updates device buffers in-place without recapturing CUDA graphs.
    bool load_ablation_file(const std::string& path, bool initial) {
        if (path == "-" || path == "off" || path == "0") {
            if (use_abl && d_abl_cfg) {
                cudaMemsetAsync(d_abl_cfg, 0, kAblSlots * sizeof(GlAblSlot), stream);
                cudaStreamSynchronize(stream);
            }
            return true;
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "[GLIMMER-ABL] Cannot open %s\n", path.c_str());
            return false;
        }
        uint32_t hdr[8] = {};
        if (!f.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) || std::memcmp(hdr, "EABL", 4) != 0) {
            std::fprintf(stderr, "[GLIMMER-ABL] Bad magic in %s\n", path.c_str());
            return false;
        }
        const uint32_t ver = hdr[1], nslots = hdr[2], ndirs = hdr[3], hid = hdr[4];
        if (ver != 1 || nslots != (uint32_t)kAblSlots || hid != (uint32_t)kH) {
            std::fprintf(stderr, "[GLIMMER-ABL] Incompatible header (ver=%u slots=%u hid=%u)\n", ver, nslots, hid);
            return false;
        }
        std::vector<GlAblSlot> slots(kAblSlots);
        if (!f.read(reinterpret_cast<char*>(slots.data()), (std::streamsize)(kAblSlots * sizeof(GlAblSlot)))) return false;
        std::vector<float> dirs((size_t)ndirs * kH);
        if (ndirs > 0 && !f.read(reinterpret_cast<char*>(dirs.data()), (std::streamsize)(dirs.size() * sizeof(float)))) return false;

        if (initial) {
            abl_dir_cap = std::max<int>((int)ndirs, 1);
            if (!dev_alloc(d_abl_dirs, (size_t)abl_dir_cap * kH) || !dev_alloc(d_abl_cfg, kAblSlots) || !dev_alloc(d_abl_votes, 1 + kWideM)) return false;
            use_abl = true;
        } else {
            if (!use_abl || (int)ndirs > abl_dir_cap) {
                std::fprintf(stderr, "[GLIMMER-ABL] Live reload requires EMBER_ABL=live (ndirs=%u cap=%d)\n", ndirs, abl_dir_cap);
                return false;
            }
        }
        if (ndirs > 0) cudaMemcpyAsync(d_abl_dirs, dirs.data(), dirs.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_abl_cfg, slots.data(), kAblSlots * sizeof(GlAblSlot), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        int active = 0;
        for (const auto& s : slots) if (s.rank > 0) ++active;
        std::fprintf(stderr, "[GLIMMER-ABL] Loaded %s: %u dirs (%.2f MiB), %d/%d active slots\n",
                     path.c_str(), ndirs, (dirs.size() * sizeof(float)) / 1048576.0, active, kAblSlots);
        return true;
    }

    // Residual update from `sub`'s partials (nullptr right after embedding), optional DFlash2 tap, then pre-norm +
    // input rotation for the listed projections.
    template <int M, int N_ROT>
    void step_residual(const Exl3Linear* sub, const uint16_t* post_w, int tap_slot,
                       const uint16_t* pre_w, bool centered, const Exl3Linear* const (&next)[N_ROT], int abl_slot = 0,
                       const float* tl_o_B = nullptr, float* tl_save_in = nullptr) {
        GlResidualStep a;
        a.h        = d_h_m;
        a.rows     = M;
        a.taps     = tap_slot >= 0 ? d_taps_m : nullptr;
        a.tap_slot = tap_slot;
        a.pre_w    = pre_w;
        a.pre_bias = centered ? 1.0f : 0.0f;
        if (use_abl) { a.abl_dir = d_abl_dirs; a.abl_cfg = d_abl_cfg; a.abl_votes = d_abl_votes; a.abl_slot = abl_slot; }
        if (tl_o_B) { a.tl_o_B = tl_o_B; a.tl_z = d_tl_z; }
        a.tl_save_in = tl_save_in;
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
        launch_gl_exl3_batch<M>(stream, b);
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
            if (valid)          gl_attn_tc_kernel<false, false, false><<<grid, 256, 0, stream>>>(a); // wide prefill
            else if (fast_attn) gl_attn_tc_kernel<false, false, true ><<<grid, 256, 0, stream>>>(a); // fast 1-part TC decode
            else                gl_attn_tc_kernel<false, true,  true ><<<grid, 256, 0, stream>>>(a); // precise decode
        } else {
            a.full = kv.full(ly.full_i);
            if (valid)          gl_attn_tc_kernel<true,  false, false><<<grid, 256, 0, stream>>>(a); // wide prefill
            else if (fast_attn) gl_attn_tc_kernel<true,  false, true ><<<grid, 256, 0, stream>>>(a); // fast INT8-QK 1-part TC decode
            else                gl_attn_tc_kernel<true,  true,  true ><<<grid, 256, 0, stream>>>(a); // precise decode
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
        if (range >= kMixed) launch_attn_tc(ly, d_q_m, d_part_o, d_part_ml, M, ly.is_full ? kTcSplits : kSwaTcSplits, nullptr);
    }

    // Attention merge * sigmoid(gate) -> o_proj partials
    template <int M>
    void step_gate_rot(const LayerPtrs& ly, float* tl_x = nullptr, const float* tl_gate_B = nullptr) {
        const int sp = split_attn();
        const int asp = range == kNear ? kAttnSplits : (ly.is_full ? kTcSplits : kSwaTcSplits);
        gl_attn_merge_gate_rot_kernel<<<dim3(kHeads, M), 32, 0, stream>>>(
            d_part_o, d_part_ml, d_part + (size_t)sp * M * (kQDim + 2 * kKvDim),
            ly.attn_gate.svh, ly.o.suh, d_xrot_h, asp, asp, sp, M,
            tl_x, tl_gate_B, tl_gate_B ? d_tl_z : nullptr);
    }

    template <int M>
    void step_sub(const Exl3Linear& W, int K) {
        GlExl3Batch<> b;
        b.add(W, d_xrot_h, d_part, K, kH, split_sub());
        launch_gl_exl3_batch<M>(stream, b);
    }

    template <int M>
    void step_gate_up(const LayerPtrs& ly) {
        const int sp = split_gu();
        GlExl3Batch<> b;
        b.add(ly.mlp_gate, xrot_slot<M>(0), d_part,                       kH, kI, sp);
        b.add(ly.mlp_up,   xrot_slot<M>(1), d_part + (size_t)sp * M * kI, kH, kI, sp);
        launch_gl_exl3_batch<M>(stream, b);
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
        gl_embed_norm_kernel<<<M, 256, 0, stream>>>(embd_dev, d_toks, d_h_m, nullptr, d_img_ptr);
        stage_layer(0);

        const Exl3Linear* prev = nullptr; // projection whose partials the next residual step consumes
        const uint16_t* prev_norm = nullptr;
        for (int l = 0; l < kLayers; ++l) {
            const LayerPtrs& ly = L[l];
            const bool tl_g = tl.enabled && tl.d_gate_A[l] != nullptr;
            const bool tl_o = tl.enabled && tl.d_o_A[l] != nullptr;
            step_residual<M, 4>(prev, prev_norm, DO_TAPS ? tap_slot_of(l) : -1, ly.in_norm, true,
                                {&ly.q, &ly.k, &ly.v, &ly.attn_gate}, 2 * l,
                                nullptr, tl_g ? d_tl_in : nullptr);
            step_qkvg<M>(ly);
            wait_stage(ly);
            step_prep<M>(ly);
            step_attn<M>(ly);
            if (ly.is_full) stage_layer(ly.full_i + 1);
            if (tl_g) gl_tl_dot_kernel<<<M, 256, 0, stream>>>(d_tl_in, tl.d_gate_A[l], tl.scale, d_tl_z, kH, nullptr);
            step_gate_rot<M>(ly, tl_o ? d_tl_x : nullptr, tl_g ? tl.d_gate_B[l] : nullptr);
            step_sub<M>(ly.o, kQDim);
            if (tl_o) gl_tl_dot_kernel<<<M, 256, 0, stream>>>(d_tl_x, tl.d_o_A[l], tl.scale, d_tl_z, kQDim, nullptr);
            step_residual<M, 2>(&ly.o, ly.post_attn, -1, ly.pre_ffn, true, {&ly.mlp_gate, &ly.mlp_up}, 2 * l + 1,
                                tl_o ? tl.d_o_B[l] : nullptr, nullptr);
            step_gate_up<M>(ly);
            step_swiglu<M>(ly);
            step_sub<M>(ly.mlp_down, kI);
            prev = &ly.mlp_down;
            prev_norm = ly.post_ffn;
        }
        // Final norm: standard RMSNorm (w, NO +1!), eps=1e-5 -> lm_head -> output_multiplier + tanh softcap -> argmax
        step_residual<M, 1>(prev, prev_norm, -1, final_norm, false, {&lm_head}, 2 * kLayers);
        launch_gl_exl3_mma<M, false, true>(stream, lm_head, d_xrot_h, d_logits_m, kH, lm_head_n);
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
    void wide_residual(const Exl3Linear* sub, int split, const uint16_t* post_w, const uint16_t* pre_w, const Exl3Linear* const (&next)[N_ROT], int abl_slot = 0,
                       const float* tl_o_B = nullptr, float* tl_save_in = nullptr) {
        GlResidualStep a;
        a.h = d_h_m; a.rows = kWideM; a.pre_w = pre_w; a.valid_rows = d_valid;
        if (use_abl) { a.abl_dir = d_abl_dirs; a.abl_cfg = d_abl_cfg; a.abl_votes = d_abl_votes; a.abl_slot = abl_slot; }
        if (tl_o_B) { a.tl_o_B = tl_o_B; a.tl_z = d_tl_z; }
        a.tl_save_in = tl_save_in;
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
    void wide_gate_rot(const LayerPtrs& ly, float* tl_x = nullptr) {
        const float* po = ovw(kOvQkv);
        gl_attn_merge_gate_rot_q8_kernel<<<kWideM, 256, 0, stream>>>(
            po, po + (size_t)kWideM * kHeads * kWideSplits * kHeadDim, ovw(kOvGate), ly.attn_gate.svh, ly.o.suh,
            d_xq_wide, d_xs_wide, kWideSplits, 1, d_valid, tl_x);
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
        gl_embed_norm_kernel<<<kWideM, 256, 0, stream>>>(static_cast<const uint16_t*>(model.d_embd_mapped), d_toks, d_h_m, d_valid, d_img_ptr);
        stage_layer(0);
        const Exl3Linear* prev = nullptr;
        const uint16_t* prev_norm = nullptr;
        for (int l = 0; l < kLayers; ++l) {
            const LayerPtrs& ly = L[l];
            wide_residual<4>(prev, kWideSplitDown, prev_norm, ly.in_norm, {&ly.q, &ly.k, &ly.v, &ly.attn_gate}, 2 * l);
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
            const bool tl_o = tl.enabled && tl.d_o_A[l] != nullptr;
            wide_gate_rot(ly, tl_o ? d_tl_x : nullptr);
            wide_o(ly);
            if (tl_o) gl_tl_dot_kernel<<<kWideM, 256, 0, stream>>>(d_tl_x, tl.d_o_A[l], tl.scale, d_tl_z, kQDim, d_valid);
            wide_residual<2>(&ly.o, kWideSplitO, ly.post_attn, ly.pre_ffn, {&ly.mlp_gate, &ly.mlp_up}, 2 * l + 1,
                             tl_o ? tl.d_o_B[l] : nullptr, nullptr);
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

    // A failed capture used to leave a null graph that later launches silently skip (garbage tokens, no error).
    bool graph_failed = false;

    template <typename Fn>
    cudaGraphExec_t capture(Fn&& fn) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        if (err == cudaSuccess) {
            fn();
            err = cudaStreamEndCapture(stream, &g);
        }
        if (err == cudaSuccess) err = cudaGraphInstantiate(&ex, g, 0ull); // CUDA 12+ signature (C++20 needs nvcc 12)
        if (g) cudaGraphDestroy(g);
        if (err != cudaSuccess || !ex) {
            if (!graph_failed)
                std::fprintf(stderr, "[GLIMMER] CUDA graph capture failed: %s\n", cudaGetErrorString(err));
            graph_failed = true;
            cudaGetLastError(); // clear the sticky launch error so the message above stays the first one
        }
        return ex;
    }

    // DFlash2 draft = 5-layer block -> shared lm_head on slots 1..15 (row = slot - 1) -> top-16 -> selector tree
    void record_df_block() {
        df.record_block(stream, static_cast<const uint16_t*>(model.d_embd_mapped), d_df_toks, d_df_pos, lm_head.suh,
                        reinterpret_cast<int8_t*>(d_xrot_h), d_xs_wide);
    }
    void record_df_head() {
        if (df_lmq.bits > 0 && df_lm_rescore > 0)
            launch_gl_lmq_screen_rescore(stream, df_lmq, lm_head, reinterpret_cast<const int8_t*>(d_xrot_h), d_xs_wide, d_logits_m, d_tk_v, d_tk_i, kH, lm_head_n, df_lm_rescore);
        else if (df_lmq.bits > 0)
            launch_gl_lmq_mma(stream, df_lmq, reinterpret_cast<const int8_t*>(d_xrot_h), d_xs_wide, lm_head.svh, d_logits_m, kH, lm_head_n);
        else
            launch_gl_exl3_mma<kDfSlots, true, false>(stream, lm_head, d_xrot_h, d_logits_m, kH, lm_head_n, d_xs_wide);
    }
    void record_df_select() {
        if (!(df_lmq.bits > 0 && df_lm_rescore > 0)) {
            gl_topk_tile_kernel<<<dim3(kSampleTiles, kDfSlots), 256, 0, stream>>>(d_logits_m, lm_head_n, d_tk_tile_v, d_tk_tile_i);
            gl_topk_merge_kernel<<<kDfSlots, 256, 0, stream>>>(d_tk_tile_v, d_tk_tile_i, d_tk_v, d_tk_i);
        }
        df.record_tree(stream, d_tk_i, d_tk_v, d_df_toks, d_tree, d_draft);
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

    void capture_graphs() {
        auto define = [&](Pass& p, std::function<void()> record) {
            p.record = std::move(record);
            graph(p, &p == &ex_wide || &p == &ex_wide_tap ? kFar : kNear);
        };
        define(ex_step1, [this]() { record_forward_m<1, true, false>(); });
        if (use_df) {
            define(ex_ver[0], [this]() { record_forward_m<2,  true, true>(); });
            define(ex_ver[1], [this]() { record_forward_m<8,  true, true>(); });
            define(ex_ver[2], [this]() { record_forward_m<16, true, true>(); });
            if (copy_min > 0) define(ex_ver[3], [this]() { record_forward_m<kMaxVer, true, true>(); });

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
        round_queued = false;
        if (d_abl_votes) cudaMemsetAsync(d_abl_votes, 0, sizeof(int), stream);
        cudaMemcpyAsync(d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream);
        set_linear_tree();
        kv.clear(stream);
        if (use_df) df.set_min_pos(0, stream);
        cudaStreamSynchronize(stream);
    }

    void save_snapshot(PrefixSnapshot& snap, const std::vector<int32_t>& tokens) {
        if (pos <= 0 || tokens.empty()) return;
        cudaStreamSynchronize(stream);
        snap.tokens     = tokens;
        snap.img_hashes = img_hashes_in_prefix(tokens);
        snap.pos        = pos;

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

    size_t try_restore_prefix(const std::vector<int32_t>& prompt, size_t& img_rows_done) {
        img_rows_done = 0;
        const PrefixSnapshot* best = nullptr;
        size_t best_len = 0;
        for (const PrefixSnapshot* cand : {&snap_postgen, &snap_prefill}) {
            if (cand->pos <= 0 || cand->tokens.size() >= prompt.size()) continue;
            size_t pads = 0;
            for (int32_t t : cand->tokens) if (t == kImagePatchTok) ++pads;
            if (cand->img_hashes.size() > pending_img_hashes.size()) continue;
            size_t rows = 0;
            bool img_ok = true;
            for (size_t k = 0; k < cand->img_hashes.size(); ++k) {
                if (cand->img_hashes[k] != pending_img_hashes[k]) { img_ok = false; break; }
                rows += pending_img_ntoks[k];
            }
            if (!img_ok || rows != pads) continue;
            size_t n = cand->tokens.size();
            if (std::equal(cand->tokens.begin(), cand->tokens.end(), prompt.begin())) {
                if (n > best_len) { best = cand; best_len = n; }
            }
        }
        if (!best || best_len < 32) return 0;
        for (size_t k = 0; k < best->img_hashes.size(); ++k) img_rows_done += pending_img_ntoks[k];

        cudaStreamSynchronize(stream); // copy_full writes mapped host memory directly
        pos = best->pos;
        round_queued = false;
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

    // Eager M=1 forward step that captures the exact residual stream h[slot] at all kAblSlots (0..104).
    int32_t probe_step_token(int32_t tok, std::vector<float>& h_slots) {
        if (!d_probe_h && !dev_alloc(d_probe_h, (size_t)kAblSlots * kH)) return -1;
        h_slots.resize((size_t)kAblSlots * kH);
        range = (pos + 1 > kv.dev_ctx) ? kCold : (pos >= kTcMinPos ? kFar : kNear);
        cudaMemcpyAsync(d_toks, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        set_linear_tree();
        const uint16_t* embd_dev = static_cast<const uint16_t*>(model.d_embd_mapped);
        gl_embed_norm_kernel<<<1, 256, 0, stream>>>(embd_dev, d_toks, d_h_m, nullptr, d_img_ptr);
        stage_layer(0);

        const Exl3Linear* prev = nullptr;
        const uint16_t* prev_norm = nullptr;
        for (int l = 0; l < kLayers; ++l) {
            const LayerPtrs& ly = L[l];
            const bool tl_g = tl.enabled && tl.d_gate_A[l] != nullptr;
            const bool tl_o = tl.enabled && tl.d_o_A[l] != nullptr;
            step_residual<1, 4>(prev, prev_norm, -1, ly.in_norm, true, {&ly.q, &ly.k, &ly.v, &ly.attn_gate}, 2 * l,
                                nullptr, tl_g ? d_tl_in : nullptr);
            cudaMemcpyAsync(d_probe_h + (size_t)(2 * l) * kH, d_h_m, kH * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            step_qkvg<1>(ly);
            wait_stage(ly);
            step_prep<1>(ly);
            step_attn<1>(ly);
            if (ly.is_full) stage_layer(ly.full_i + 1);
            if (tl_g) gl_tl_dot_kernel<<<1, 256, 0, stream>>>(d_tl_in, tl.d_gate_A[l], tl.scale, d_tl_z, kH, nullptr);
            step_gate_rot<1>(ly, tl_o ? d_tl_x : nullptr, tl_g ? tl.d_gate_B[l] : nullptr);
            step_sub<1>(ly.o, kQDim);
            if (tl_o) gl_tl_dot_kernel<<<1, 256, 0, stream>>>(d_tl_x, tl.d_o_A[l], tl.scale, d_tl_z, kQDim, nullptr);
            step_residual<1, 2>(&ly.o, ly.post_attn, -1, ly.pre_ffn, true, {&ly.mlp_gate, &ly.mlp_up}, 2 * l + 1,
                                tl_o ? tl.d_o_B[l] : nullptr, nullptr);
            cudaMemcpyAsync(d_probe_h + (size_t)(2 * l + 1) * kH, d_h_m, kH * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            step_gate_up<1>(ly);
            step_swiglu<1>(ly);
            step_sub<1>(ly.mlp_down, kI);
            prev = &ly.mlp_down;
            prev_norm = ly.post_ffn;
        }
        step_residual<1, 1>(prev, prev_norm, -1, final_norm, false, {&lm_head}, 2 * kLayers);
        cudaMemcpyAsync(d_probe_h + (size_t)(2 * kLayers) * kH, d_h_m, kH * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        launch_gl_exl3_mma<1, false, true>(stream, lm_head, d_xrot_h, d_logits_m, kH, lm_head_n);
        gl_argmax_stage1_kernel<<<dim3(kSampleTiles, 1), 256, 0, stream>>>(d_logits_m, lm_head_n, d_am_v, d_am_i);
        gl_argmax_stage2_kernel<<<1, 256, 0, stream>>>(d_am_v, d_am_i, d_pred_id);
        gl_add_pos_const_kernel<<<1, 1, 0, stream>>>(d_pos, 1);
        cudaMemcpyAsync(h_slots.data(), d_probe_h, (size_t)kAblSlots * kH * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_pred_id, d_pred_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        ++pos;
        return h_pred_id[0];
    }

    // Prefill prompt[pi .. end), leave the last row's logits in d_logits_m[0] and return its greedy token.
    // Everything but the last 2 tokens runs in kWideM-row INT8 chunks; those 2 run in FP16. With DFlash2, the chunks that
    // reach into its 2048-token window also fill the drafter's K/V rings.
    int32_t prefill_prompt_exact(const std::vector<int32_t>& prompt, size_t pi, size_t img_cursor = 0) {
        std::vector<int32_t> exec_prompt(prompt.begin(), prompt.end());
        if (img_embs_rows > 0) {
            for (size_t i = pi; i < exec_prompt.size(); ++i) {
                if (exec_prompt[i] == kImagePatchTok && img_cursor < img_embs_rows) {
                    exec_prompt[i] = -(int32_t)(img_cursor++ + 1);
                }
            }
        }
        const size_t total = exec_prompt.size(), bulk_end = (total > 2) ? (total - 2) : 0;
        const size_t df_warm_start = (use_df && total > (size_t)kDfWindow) ? (total - kDfWindow) : pi;
        if (use_df && pi == 0) df.set_min_pos((int)df_warm_start, stream);

        while (pi < bulk_end) {
            const int n = (int)std::min<size_t>(kWideM, bulk_end - pi);
            cudaMemcpyAsync(d_toks, &exec_prompt[pi], (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_valid, &n, sizeof(int), cudaMemcpyHostToDevice, stream);
            launch_pass(use_df && pi + n > df_warm_start ? ex_wide_tap : ex_wide, pos, n);
            pi += n;
            pos += n;
        }

        // Save prefill prefix snapshot right before the final tokens if the prompt is long enough
        // (uses original prompt IDs with kImagePatchTok so multi-turn prefix cache matches!)
        if (pi >= 64) {
            std::vector<int32_t> pfx(prompt.begin(), prompt.begin() + pi);
            save_snapshot(snap_prefill, pfx);
        }

        if (!use_df || total - pi != 2) {
            int32_t next_tok = 0;
            for (; pi < total; ++pi) next_tok = step_token(exec_prompt[pi]);
            return next_tok;
        }

        // Last 2 prompt tokens via ex_ver[0] (M=2): computes taps for BOTH tokens + exact logits for final token!
        const int p0 = pos;
        int32_t tail2[2] = {exec_prompt[total - 2], exec_prompt[total - 1]};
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

    // After a pass over `rows` rows: penalties, then queue the readback of what decides the next tokens: sampling candidates
    // (h_cand) or greedy tokens (h_pred_id). Never blocks.
    void queue_choice(int rows, const GlGenParams& g) {
        if (g.penalties()) {
            gl_penalize_kernel<<<dim3((kVocab + 255) / 256, rows), 256, 0, stream>>>(
                d_logits_m, d_last, d_toks, d_tree, g.rep_pen, g.pres_pen, lm_head_n);
        }
        if (g.stochastic()) {
            gl_cand_hist_kernel<<<dim3(kSampleTiles, rows), 256, 0, stream>>>(d_logits_m, lm_head_n, d_hist);
            gl_cand_cut_kernel<<<rows, 256, 0, stream>>>(d_hist, d_cand);
            gl_cand_emit_kernel<<<dim3(kSampleTiles, rows), 256, 0, stream>>>(d_logits_m, lm_head_n, 1.0f / g.temp, d_cand);
            cudaMemcpyAsync(h_cand, d_cand, (size_t)rows * sizeof(GlCand), cudaMemcpyDeviceToHost, stream);
            return;
        }
        if (g.penalties()) {
            gl_argmax_stage1_kernel<<<dim3(kSampleTiles, rows), 256, 0, stream>>>(d_logits_m, lm_head_n, d_am_v, d_am_i);
            gl_argmax_stage2_kernel<<<rows, 256, 0, stream>>>(d_am_v, d_am_i, d_pred_id);
        }
        cudaMemcpyAsync(h_pred_id, d_pred_id, (size_t)rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    }

    // How many of the sorted weights w[0, n) belong to the nucleus of a distribution with mass z; -1: more than n
    static int nucleus(const std::vector<double>& w, int n, double z, float top_p) {
        if (!(top_p > 0.0f && top_p < 1.0f)) return -1;
        const double need = (double)top_p * z;
        double cum = 0.0;
        for (int i = 0; i < n; ++i) if ((cum += w[i]) >= need) return i + 1;
        return -1;
    }

    // Distribution of `row`, whose candidates are in h_cand. With `list_all` every token of it is listed (rest = 0).
    void target_distribution(int row, const GlGenParams& g, bool list_all, GlTarget& t) {
        const float temp = g.temp, top_p = g.top_p;
        const int   top_k = g.top_k;
        const GlCand& c = h_cand[row];
        const bool all_k = top_k <= 0 || top_k >= kVocab;
        const bool use_p = top_p > 0.0f && top_p < 1.0f;
        order.resize(c.n);
        for (int i = 0; i < c.n; ++i) order[i] = {c.v[i], c.id[i]};
        std::sort(order.begin(), order.end(), by_logit);
        int keep = -1;
        t.rest = 0.0;
        if (c.n > 0) {
            double listed = 0.0, tail = 0.0;
            weigh(order.size(), temp, t);
            for (double w : t.p) listed += w;
            for (float x : c.tail) tail += x;
            tail *= std::exp(((double)c.ref - order[0].first) / temp);
            if (!all_k && top_k <= c.n) {
                double z = 0.0;
                for (int i = 0; i < top_k; ++i) z += t.p[i];
                keep = nucleus(t.p, top_k, z, top_p);
                if (keep < 0) keep = top_k;
            } else if (use_p) {
                // top_k > n: its mass lies between `listed` and listed + tail. Equal cuts for both bounds are the exact cut.
                keep = nucleus(t.p, c.n, listed + tail, top_p);
                if (!all_k && keep != nucleus(t.p, c.n, listed, top_p)) keep = -1;
            } else if (all_k && !list_all) {
                keep = c.n;
                t.rest = tail;
            }
        }
        if (keep < 0) { // sort as much of the whole row as it takes
            load_row(row);
            order.resize(kVocab);
            for (int v = 0; v < kVocab; ++v) order[v] = {h_row[v], v};
            const int limit = all_k ? kVocab : top_k;
            if (limit < kVocab) std::nth_element(order.begin(), order.begin() + limit, order.end(), by_logit);
            order.resize(limit);
            keep = limit;
            if (use_p) {
                std::sort(order.begin(), order.end(), by_logit);
                weigh(limit, temp, t);
                double z = 0.0;
                for (double w : t.p) z += w;
                const int k = nucleus(t.p, limit, z, top_p);
                if (k > 0) keep = k;
            } else {
                std::iter_swap(order.begin(), std::min_element(order.begin(), order.end(), by_logit));
                weigh(limit, temp, t);
            }
        }
        t.p.resize(keep);
        t.id.resize(keep);
        t.mass = t.rest;
        for (int i = 0; i < keep; ++i) { t.id[i] = order[i].second; t.mass += t.p[i]; }
    }
    std::vector<std::pair<float, int32_t>> order; // {logit, token}; [0] is the best one
    static bool by_logit(const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    }
    void weigh(size_t n, float temp, GlTarget& t) const {
        t.p.resize(n);
        for (size_t i = 0; i < n; ++i) t.p[i] = std::exp(((double)order[i].first - order[0].first) / temp);
    }
    void load_row(int row) {
        cudaMemcpyAsync(h_row, d_logits_m + (size_t)row * lm_head_n, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }

    double uniform() { // [0, 1), 53 bits
        const uint32_t a = rng() >> 5, b = rng() >> 6;
        return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
    }

    int32_t sample(int row, float temp, GlTarget& t) {
        double r = uniform() * t.mass;
        int last = 0;
        for (int i = 0; i < (int)t.p.size(); ++i) {
            if (t.p[i] <= 0.0) continue;
            if (r < t.p[i]) return t.id[i];
            r -= t.p[i];
            last = i;
        }
        if (t.rest <= 0.0) return t.id[last]; // rounding
        load_row(row);
        const double top = h_cand[row].ref;
        for (int32_t v : t.id) h_row[v] = -1e30f;
        double z = 0.0;
        for (int v = 0; v < kVocab; ++v) z += std::exp((h_row[v] - top) / temp);
        r = uniform() * z;
        int32_t pick = t.id[last];
        for (int v = 0; v < kVocab; ++v) {
            const double w = std::exp((h_row[v] - top) / temp);
            if (w <= 0.0) continue;
            pick = v;
            if (r < w) break;
            r -= w;
        }
        return pick;
    }
    // Next token after an M = 1 pass
    int32_t choose_next(const GlGenParams& g) {
        queue_choice(1, g);
        cudaStreamSynchronize(stream);
        if (!g.stochastic()) return h_pred_id[0];
        target_distribution(0, g, false, target);
        return sample(0, g.temp, target);
    }
    GlTarget target;

    // Queue a whole round for anchor `tok0` at `p0`: draft a tree of 16 nodes, verify it, read both back. Never blocks. The
    // width is fixed beforehand, so the GPU goes from draft to verification without the host. (It also has to be: a width that
    // depends on the tokens of a sampled tree would change their distribution.)
    // Copy mode: when the text so far ends like an earlier passage, the tokens behind that passage are the draft and
    // the drafter is skipped. The verify pass is the same one, so the output cannot change. EMBER_COPY = shortest match (0: off).
    struct CopyIndex {
        static constexpr int K = 8, kLook = 64, kMaxMatch = 512;
        std::vector<int32_t> h; std::vector<int> prev; std::unordered_map<uint64_t, int> head;
        static uint64_t mix(uint64_t k, int32_t t) { return (k ^ (uint32_t)t) * 0x9E3779B97F4A7C15ull + 0x7F4A7C15ull; }
        void clear() { h.clear(); prev.clear(); head.clear(); }
        void push(int32_t t) {
            h.push_back(t); prev.push_back(-1);
            if ((int)h.size() < K) return;
            uint64_t k = 0; for (size_t i = h.size() - K; i < h.size(); ++i) k = mix(k, h[i]);
            auto [it, fresh] = head.try_emplace(k, (int)h.size() - 1);
            if (!fresh) { prev.back() = it->second; it->second = (int)h.size() - 1; }
        }
        // Longest earlier match of (h, next): returns the position behind it and its length
        int find(int32_t next, int& len) const {
            len = 0; const int n = (int)h.size(); if (n < K) return -1;
            uint64_t k = 0; for (int i = n - K + 1; i < n; ++i) k = mix(k, h[i]);
            const auto it = head.find(mix(k, next)); int at = -1, e = it == head.end() ? -1 : it->second;
            for (int look = 0; e >= 0 && look < kLook; ++look, e = prev[e]) {
                if (h[e] != next || e + 1 >= n) continue;
                int l = 1; while (l < kMaxMatch && l <= e && h[e - l] == h[n - l]) ++l;
                if (l > len) { len = l; at = e + 1; }
            }
            return at;
        }
    } copy_ix;
    int copy_min = std::getenv("EMBER_COPY") ? std::atoi(std::getenv("EMBER_COPY")) : 0, copy_rounds = 0, copy_kept = 0;
    int copy_need = 0; // match length asked for right now: doubles after a poor copy round, falls back to copy_min after a good one
    bool copy_live = false;
    // Queue a verify pass on a copied draft. h_draft is free here: the host has already walked the last round.
    bool queue_copy_round(int32_t tok0, int p0, const GlGenParams& g) {
        copy_live = false;
        if (copy_min <= 0 || g.penalties()) return false;
        int len; const int at = copy_ix.find(tok0, len);
        if (at < 0 || len < std::max(copy_min, copy_need)) return false;
        const int wi = kNumVer - 1, W = kVerWidths[wi];
        h_draft->tree.set_linear(); h_draft->toks[0] = tok0;
        for (int k = 1; k < W; ++k) h_draft->toks[k] = at + k - 1 < (int)copy_ix.h.size() ? copy_ix.h[at + k - 1] : 0;
        cudaMemcpyAsync(d_toks, h_draft->toks, (size_t)W * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        set_linear_tree();
        launch_pass(ex_ver[wi], p0, W);
        queue_choice(W, g);
        cudaStreamQuery(stream);
        round_queued = true; queued_tok = tok0; queued_pos = p0; copy_live = true;
        return true;
    }
    void queue_round(int32_t tok0, int p0, const GlGenParams& g) {
        if (queue_copy_round(tok0, p0, g)) return;
        GlDraftCtl ctl{df_beta, df_beta_slope, 0.0f, 0};
        if (g.stochastic()) { ctl.q_beta = df_q_beta; ctl.seed = (uint64_t)rng() << 32; ctl.seed |= rng(); }
        gl_begin_draft_kernel<<<1, 1, 0, stream>>>(d_df_toks, tok0, d_df_pos, p0, df.d_ctl, ctl);
        cudaGraphLaunch(ex_df_draft, stream);
        cudaMemcpyAsync(h_draft, d_draft, sizeof(GlDraft), cudaMemcpyDeviceToHost, stream);
        const int wi = width_index(), W = kVerWidths[wi];
        cudaMemcpyAsync(d_toks, d_df_toks, (size_t)W * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
        launch_pass(ex_ver[wi], p0, W);
        queue_choice(W, g);
        cudaStreamQuery(stream); // WDDM: submit the batch now instead of at the next synchronize
        round_queued = true; queued_tok = tok0; queued_pos = p0;
    }
    int width_index() const {
        int wi = 0;
        while (wi < kNumVer - 2 && kVerWidths[wi] < df_width) ++wi;
        return wi;
    }

    // Where the walk through the tree goes from node `cur` when the target is sampled: a child (its index) or -1, and the token.
    // Multi-round rejection sampling: the children were drawn from q one after another without replacement. Child x is accepted
    // with probability min(1, p(x) / q(x)); a rejection leaves the residual max(0, p - q) for the next child and in the end for
    // the bonus token. The result is distributed exactly like a sample from p, whatever q is.
    int sample_child(int cur, int W, const GlGenParams& g, int32_t& tok) {
        const GlDraft& dr = *h_draft;
        const int d = dr.tree.depth[cur];
        auto next_child = [&](int m) {
            for (++m; m < W; ++m) if (dr.tree.depth[m] == d + 1 && dr.tree.anc[m][d] == cur) return m;
            return -1;
        };
        GlTarget& t = target;
        target_distribution(cur, g, false, t);
        int m = next_child(cur);
        if (m >= 0) {
            double q[kDfTop];
            int    at[kDfTop];
            auto locate = [&]() { // candidates within t; false: one of them may be among the tokens that are not listed
                std::fill(at, at + kDfTop, -1);
                int found = 0;
                for (int i = 0; i < (int)t.id.size() && found < kDfTop; ++i)
                    for (int k = 0; k < kDfTop; ++k) if (t.id[i] == dr.cand[d][k]) { at[k] = i; ++found; }
                return found == kDfTop || t.rest <= 0.0;
            };
            if (!locate()) { target_distribution(cur, g, true, t); locate(); }
            for (int k = 0; k < kDfTop; ++k) q[k] = dr.q[cur][k];
            for (; m >= 0; m = next_child(m)) {
                double z = 0.0;
                for (double w : q) z += w;
                const int    x  = dr.pick[m];
                const double px = at[x] >= 0 ? t.p[at[x]] : 0.0;
                if (uniform() * t.mass * q[x] < px * z) { tok = dr.toks[m]; return m; }
                for (int k = 0; k < kDfTop; ++k) if (at[k] >= 0) t.p[at[k]] = std::max(0.0, t.p[at[k]] - t.mass * q[k] / z);
                double mass = t.rest;
                for (double w : t.p) mass += w;
                if (mass <= 0.0) { tok = dr.toks[m]; return m; } // p = q up to rounding
                t.mass = mass;
                q[x] = 0.0;
            }
        }
        tok = sample(cur, g.temp, t);
        return -1;
    }

    // One DFlash-2 speculative round:
    //   1. Wait for the round of anchor `tok0` at `pos` (normally queued at the end of the previous one, see queue_round)
    //   2. Walk down the tree, along the target's own tokens (greedy) or by rejection sampling: the output (distribution) is
    //      exactly that of M = 1 decoding
    //   3. Move the K/V of the path together, queue context injection and the next round
    // Returns the number of tokens in out_acc (at most max_rem), out_acc[0] = tok0; out_bonus is the token after them.
    int spec_round_df(int32_t tok0, const GlGenParams& g, int step0, int max_rem, int32_t* out_acc, int32_t& out_bonus) {
        const int p0 = pos;
        if (!round_queued || queued_tok != tok0 || queued_pos != p0) queue_round(tok0, p0, g);
        cudaStreamSynchronize(stream);
        round_queued = false;

        const int W = copy_live ? kVerWidths[kNumVer - 1] : kVerWidths[width_index()];
        const GlDraft& dr = *h_draft;
        GlPath path;
        bool   moved = false, stop = false;
        for (int cur = 0; cur >= 0 && path.n < max_rem;) {
            const int k = path.n++;
            path.node[k] = (uint8_t)cur;
            out_acc[k]   = dr.toks[cur];
            moved |= cur != k;
            stop  |= is_stop(dr.toks[cur]);
            int next = -1;
            if (g.stochastic() && copy_live) { // fixed proposal: go on only if the target's own sample is the copied token
                target_distribution(cur, g, false, target);
                out_bonus = sample(cur, g.temp, target);
                if (cur + 1 < W && dr.toks[cur + 1] == out_bonus) next = cur + 1;
            } else if (g.stochastic()) {
                next = sample_child(cur, W, g, out_bonus);
            } else {
                out_bonus = h_pred_id[cur];
                for (int m = cur + 1; m < W && next < 0; ++m)
                    if (dr.tree.depth[m] == k + 1 && dr.tree.anc[m][k] == cur && dr.toks[m] == out_bonus) next = m;
            }
            cur = next;
        }
        const int n_acc = path.n;
        if (copy_min > 0) { for (int k = 0; k < n_acc; ++k) copy_ix.push(out_acc[k]); if (copy_live) { ++copy_rounds; copy_kept += n_acc; if (n_acc < 14) copy_need = std::min(96, std::max(copy_min, copy_need) * 2); else if (n_acc >= 20) copy_need = copy_min; } }

        // Slots p0 + n_acc .. p0 + W - 1 are simply overwritten by the next pass
        pos = p0 + n_acc;
        if (moved) gl_kv_compact_kernel<<<kLayers, 128, 0, stream>>>(GlCompact{kv.d_swa_k, kv.d_swa_v, kv.full(0), kv.full(1)}, path, p0);
        for (int at = 0; at < n_acc; at += kDraftRows) { // the drafter takes its context 16 rows at a time
            GlPath part; part.n = std::min(kDraftRows, n_acc - at);
            for (int k = 0; k < part.n; ++k) part.node[k] = path.node[at + k];
            commit_round(p0 + at, part);
            launch_df_ctx(part.n);
        }
        if (g.penalties()) gl_commit_history_kernel<<<1, 1, 0, stream>>>(d_last, d_toks, step0, path);
        // The next anchor is known: keep the GPU busy while the host streams this round's tokens.
        if (max_rem - n_acc > 1 && !stop && !is_stop(out_bonus) && round_fits()) queue_round(out_bonus, pos, g);
        return n_acc;
    }
    static bool is_stop(int32_t t) { return t == kEosToken0 || t == kEosToken1; }
    bool round_fits() const { return pos < max_seq - kMaxVer - 1; }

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
            launch_gl_exl3_mma<M, false, true>(stream, lm_head, d_xrot_h, d_logits_m, kH, lm_head_n);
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
        for (int ctx : {256, 512, 1024, 2048, 32768, 65536, 120000}) {
            if (ctx + kWideM > max_seq) break;
            const double w = bench_ms([&]() { at(ctx); launch_pass(ex_wide, ctx, kWideM); }, 3);
            const double g = bench_ms([&]() { at(ctx); launch_pass(ex_step1, ctx, 1); }, 3);
            std::printf("KPROF ctx=%d: wide%d=%.2f ms (%.0f tok/s)", ctx, kWideM, w, 1000.0 * kWideM / w);
            if (use_df) {
                const double wt = bench_ms([&]() { at(ctx); launch_pass(ex_wide_tap, ctx, kWideM); }, 3);
                const double v8 = bench_ms([&]() { at(ctx); launch_pass(ex_ver[1], ctx, 8); }, 3);
                const double v16 = bench_ms([&]() { at(ctx); launch_pass(ex_ver[2], ctx, 16); }, 3);
                std::printf(" | wide+taps=%.2f ms | M8=%.2f ms M16=%.2f ms", wt, v8, v16);
            }
            std::printf(" | M1=%.2f ms\n", g);
        }
        std::fflush(stdout);
    }

    // Detailed CUDA-event per-component microsecond profiler (M=1, M=8, M=16 + DFlash-2)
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

        // 1. Full graph timings for M=1 and M=2,8,16
        double g1 = bench_ms([&]() { restore_p(); launch_pass(ex_step1, pos, 1); }, 20);
        std::printf("KPROF graph_M1=%.3f ms (%.2f tok/s)\n", g1, 1000.0 / g1);
        if (use_df) {
            for (int wi = 0; wi < (copy_min > 0 ? kNumVer : kNumVer - 1); ++wi) {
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

    // Fine-grained DFlash-2 5L_block (ctx=256 & 2048) + per-round GPU vs wall timing
    void profile_df_fine() {
        if (!use_df) { std::printf("KPROF2 no df2\n"); std::fflush(stdout); return; }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        auto bench_ms = [&](auto&& fn, int iters) -> double {
            fn();
            cudaStreamSynchronize(stream);
            cudaEventRecord(e0, stream);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            return (double)ms / iters;
        };
        for (int ctx : {256, 2048}) {
            reset();
            std::vector<int32_t> warm(ctx, kBosToken);
            prefill_prompt_exact(warm, 0);
            const int p_save = pos;
            cudaMemcpyAsync(d_df_pos, &p_save, sizeof(int), cudaMemcpyHostToDevice, stream);
            GlDraftCtl ctl{df_beta, df_beta_slope, 0.0f, 0};
            cudaMemcpyAsync(df.d_ctl, &ctl, sizeof(GlDraftCtl), cudaMemcpyHostToDevice, stream);
            cudaStreamSynchronize(stream);

            constexpr int B = kDfB;
            const int sq = gl_pick_split(kDfQDim + 2 * kDfKvDim, sm_count), sg = gl_pick_split(2 * kDfI, sm_count, 2),
                      sh = gl_pick_split(kDfH, sm_count), sd = std::max(sh, 3);
            float* pk = df.part + (size_t)sq * B * kDfQDim;
            float* pv = pk + (size_t)sq * B * kDfKvDim;
            float* pu = df.part + (size_t)sg * B * kDfI;
            const auto& l = df.L[0];
            double t_emb = bench_ms([&](){ gl_df_embed_kernel<<<dim3(kDfH/256,B),256,0,stream>>>(static_cast<const uint16_t*>(model.d_embd_mapped), df.mask_emb, d_df_toks, df.h); }, 40);
            double t_st1 = bench_ms([&](){ df.step(stream, &l.down, l.mbase, l.n1, nullptr, nullptr, nullptr, sd); }, 40) * 5;
            double t_q8c = bench_ms([&](){ df.q8_mul<true>(stream, l.acoef, df.coef); }, 40) * 10;
            double t_cv3 = bench_ms([&](){ gl_df_conv_rot_kernel<3><<<dim3(3*sq,B),256,0,stream>>>(GlDfConvRot<3>{df.x,df.coef,l.abase,{l.q.suh,l.k.suh,l.v.suh},{df.xq(0),df.xq(1),df.xq(2)},{df.xsc(0),df.xsc(1),df.xsc(2)},sq}); }, 40) * 5;
            double t_qkv = bench_ms([&](){ GlExl3Batch<> b; b.add(l.q,df.xq(0),df.part,kDfH,kDfQDim,sq,df.xsc(0)); b.add(l.k,df.xq(1),pk,kDfH,kDfKvDim,sq,df.xsc(1)); b.add(l.v,df.xq(2),pv,kDfH,kDfKvDim,sq,df.xsc(2)); launch_gl_exl3_batch<B,true>(stream,b); }, 40) * 5;
            double t_prp = bench_ms([&](){ gl_df_qkv_prep_kernel<<<dim3(kDfHeads+kDfKv,B),32,0,stream>>>(df.part,l.q.svh,l.qn,df.q,GlDfKv{pk,pv,l.k.svh,l.v.svh,l.kn,{l.kv}},sq,d_df_pos); }, 40) * 5;
            double t_att = bench_ms([&](){ gl_df_attn8_kernel<<<kDfKv*kDfAttnSplit,128,0,stream>>>(df.q,GlDfRing{l.kv},df.po,df.pml,d_df_pos,df.d_min,df.is_causal); }, 40) * 5;
            double t_mrg = bench_ms([&](){ gl_df_attn_merge_rot_kernel<<<dim3(sh,B),256,0,stream>>>(df.po,df.pml,l.o.suh,df.xq(0),df.xsc(0),sh); }, 40) * 5;
            double t_o   = bench_ms([&](){ df.sub_mul(stream, l.o, kDfQDim, sh); }, 40) * 5;
            double t_st2 = bench_ms([&](){ df.step(stream, &l.o, l.abase, l.n2, nullptr, nullptr, nullptr, sh); }, 40) * 5;
            double t_cv2 = bench_ms([&](){ gl_df_conv_rot_kernel<2><<<dim3(2*sg,B),256,0,stream>>>(GlDfConvRot<2>{df.x,df.coef,l.mbase,{l.gate.suh,l.up.suh},{df.xq(0),df.xq(1)},{df.xsc(0),df.xsc(1)},sg}); }, 40) * 5;
            double t_mgu = bench_ms([&](){ GlExl3Batch<> b; b.add(l.gate,df.xq(0),df.part,kDfH,kDfI,sg,df.xsc(0)); b.add(l.up,df.xq(1),pu,kDfH,kDfI,sg,df.xsc(1)); launch_gl_exl3_batch<B,true>(stream,b); }, 40) * 5;
            double t_swi = bench_ms([&](){ gl_df_swiglu_rot_kernel<<<dim3(sd,B),256,0,stream>>>(df.part,pu,l.gate.svh,l.up.svh,l.down.suh,df.xq(0),df.xsc(0),sg,sd); }, 40) * 5;
            double t_dn  = bench_ms([&](){ df.sub_mul(stream, l.down, kDfI, sd); }, 40) * 5;
            double t_hp  = bench_ms([&](){ df.q8_mul<false>(stream, df.hp, df.hproj); }, 40);
            double t_tot = bench_ms([&](){ record_df_block(); }, 30);
            double t_all = bench_ms([&](){ cudaGraphLaunch(ex_df_draft, stream); }, 30);
            double t_sel = bench_ms([&](){ record_df_select(); }, 30);
            std::printf("KPROF2 DF ctx=%d: full_graph=%.3f | 5L_block=%.3f sel=%.3f | emb=%.3f st1=%.3f q8c=%.3f cv3=%.3f qkv=%.3f prp=%.3f att=%.3f mrg=%.3f o=%.3f st2=%.3f cv2=%.3f mgu=%.3f swi=%.3f dn=%.3f hp=%.3f | sum=%.3f\n",
                        ctx, t_all, t_tot, t_sel, t_emb, t_st1, t_q8c, t_cv3, t_qkv, t_prp, t_att, t_mrg, t_o, t_st2, t_cv2, t_mgu, t_swi, t_dn, t_hp,
                        t_emb+t_st1+t_q8c+t_cv3+t_qkv+t_prp+t_att+t_mrg+t_o+t_st2+t_cv2+t_mgu+t_swi+t_dn+t_hp);
        }
        // Per-round GPU vs wall timing on 40 rounds
        reset();
        std::vector<int32_t> p(16, kBosToken);
        int32_t nxt = prefill_prompt_exact(p, 0);
        GlGenParams gp;
        double sum_wall = 0, sum_df = 0, sum_ver = 0, sum_ch = 0, sum_cc = 0;
        cudaEvent_t ea, eb, ec, ed, ee;
        cudaEventCreate(&ea); cudaEventCreate(&eb); cudaEventCreate(&ec); cudaEventCreate(&ed); cudaEventCreate(&ee);
        int n_acc_sum = 0;
        for (int r = 0; r < 40; ++r) {
            auto tw0 = std::chrono::steady_clock::now();
            const int p0 = pos;
            GlDraftCtl ctl{df_beta, df_beta_slope, 0.0f, 0};
            cudaEventRecord(ea, stream);
            gl_begin_draft_kernel<<<1,1,0,stream>>>(d_df_toks, nxt, d_df_pos, p0, df.d_ctl, ctl);
            cudaGraphLaunch(ex_df_draft, stream);
            cudaMemcpyAsync(h_draft, d_draft, sizeof(GlDraft), cudaMemcpyDeviceToHost, stream);
            cudaEventRecord(eb, stream);
            cudaMemcpyAsync(d_toks, d_df_toks, 16 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
            launch_pass(ex_ver[2], p0, 16);
            cudaEventRecord(ec, stream);
            queue_choice(16, gp);
            cudaEventRecord(ed, stream);
            cudaStreamSynchronize(stream);
            GlPath path; bool moved = false;
            for (int cur = 0; cur >= 0;) {
                const int k = path.n++; path.node[k] = (uint8_t)cur; moved |= cur != k;
                nxt = h_pred_id[cur]; int nx = -1;
                for (int m = cur + 1; m < 16 && nx < 0; ++m)
                    if (h_draft->tree.depth[m] == k + 1 && h_draft->tree.anc[m][k] == cur && h_draft->toks[m] == nxt) nx = m;
                cur = nx;
            }
            pos = p0 + path.n;
            if (moved) gl_kv_compact_kernel<<<kLayers, 128, 0, stream>>>(GlCompact{kv.d_swa_k, kv.d_swa_v, kv.full(0), kv.full(1)}, path, p0);
            commit_round(p0, path);
            launch_df_ctx(path.n);
            cudaEventRecord(ee, stream);
            cudaStreamSynchronize(stream);
            double tw1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
            float f1=0, f2=0, f3=0, f4=0;
            cudaEventElapsedTime(&f1, ea, eb); cudaEventElapsedTime(&f2, eb, ec);
            cudaEventElapsedTime(&f3, ec, ed); cudaEventElapsedTime(&f4, ed, ee);
            if (r >= 5) { sum_wall += tw1; sum_df += f1; sum_ver += f2; sum_ch += f3; sum_cc += f4; n_acc_sum += path.n; }
        }
        std::printf("KPROF2 ROUND (35 avg): wall=%.3f ms | df=%.3f ver16=%.3f choice=%.3f ctx+cmp=%.3f | gpu_sum=%.3f wddm_gap=%.3f | avg_acc=%.2f\n",
                    sum_wall/35, sum_df/35, sum_ver/35, sum_ch/35, sum_cc/35,
                    (sum_df+sum_ver+sum_ch+sum_cc)/35, (sum_wall - (sum_df+sum_ver+sum_ch+sum_cc))/35, n_acc_sum/35.0);
        cudaEventDestroy(ea); cudaEventDestroy(eb); cudaEventDestroy(ec); cudaEventDestroy(ed); cudaEventDestroy(ee);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        std::fflush(stdout);
    }
};

} // namespace ember::glimmer

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: glimmer_worker <model_dir> [max_ctx=131072]\n");
        return 1;
    }
    const std::string model_dir = argv[1];
    int max_ctx = 131072;
    if (argc >= 3) {
        char* end = nullptr;
        const long v = std::strtol(argv[2], &end, 10);
        if (end == argv[2] || *end != '\0' || v < 64 || v > (1L << 30)) {
            std::fprintf(stderr, "[GLIMMER] Invalid max_ctx '%s' (expected an integer >= 64)\n", argv[2]);
            return 1;
        }
        max_ctx = (int)v;
    }

    ember::glimmer::GlimmerRunner runner;
    if (!runner.init(model_dir, max_ctx)) {
        std::fprintf(stderr, "[GLIMMER] Initialization failed!\n");
        return 1;
    }
    std::printf("READY\n");
    std::fflush(stdout);

    ember::worker::CommandReader commands;
    std::string line;
    while (commands.next(line)) {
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
        if (cmd == "KPROF2") {
            runner.profile_df_fine();
            continue;
        }

        // DFSET <width: 2|8|16, 0 = default> [beta] [q_beta] [beta_slope]: retune speculation without reloading the model
        if (cmd == "DFSET") {
            float beta = 0.0f, q_beta = 0.0f, bslope = 0.0f;
            runner.df_width = 0;
            iss >> runner.df_width;
            if (runner.df_width <= 0) runner.df_width = ember::glimmer::kDraftRows;
            if (iss >> beta && beta > 0.0f) runner.df_beta = beta;
            if (iss >> q_beta && q_beta > 0.0f) runner.df_q_beta = q_beta;
            if (iss >> bslope) runner.df_beta_slope = bslope;
            continue;
        }

        // ABL_LOAD <path|off>: update runtime directional ablation buffers in-place without reloading model
        if (cmd == "ABL_LOAD") {
            std::string path;
            iss >> path;
            bool ok = runner.load_ablation_file(path, false);
            runner.snap_prefill = {};
            runner.snap_postgen = {};
            std::printf("%s\n", ok ? "ABL_OK" : "ABL_ERR");
            std::fflush(stdout);
            continue;
        }

        // PROBE_ACT <out_bin> <tok0> <tok1> ... : dump residual stream [kAblSlots, kH] float32 at final token
        if (cmd == "PROBE_ACT") {
            std::string outp;
            iss >> outp;
            std::vector<int32_t> seq;
            int32_t tid;
            while (iss >> tid) seq.push_back(tid);
            if (seq.empty()) { std::printf("PROBE_ERR\n"); std::fflush(stdout); continue; }
            runner.snap_prefill = {};
            runner.snap_postgen = {};
            runner.reset();
            for (size_t p = 0; p + 1 < seq.size(); ++p) runner.step_token(seq[p]);
            std::vector<float> h_slots;
            int32_t pred = runner.probe_step_token(seq.back(), h_slots);
            FILE* fp = std::fopen(outp.c_str(), "ab");
            if (fp && pred >= 0) {
                std::fwrite(h_slots.data(), sizeof(float), h_slots.size(), fp);
                std::fclose(fp);
                std::printf("PROBED %d\n", pred);
            } else {
                if (fp) std::fclose(fp);
                std::printf("PROBE_ERR\n");
            }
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
            // top_p = 0.95, temp = 1 total variation distance; argmax flips where the teacher leads by more than 0.25 nats
            double tv_sum = 0.0;
            long n = 0, top1 = 0, conf_n = 0, conf_flips = 0;
            std::vector<float> kls;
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
                    kls.push_back((float)kl);
                    top1 += (am == ids[0]);
                    if (lp[0] - lp[1] > 0.25f) { ++conf_n; conf_flips += (am != ids[0]); }
                    tv_sum += ember::glimmer::top_p_tv(h_logits, lse, ids, lp, 32, 0.95);
                }
                ++n;
            }
            if (f_out) std::fflush(f_out);
            if (f_ref) {
                // Per-token KLs go first, on their own line, for the median over all sequences (kl_eval.py)
                std::printf("SCOREKL");
                for (float k : kls) std::printf(" %.6g", k);
                double med = 0.0;
                if (!kls.empty()) {
                    std::sort(kls.begin(), kls.end());
                    med = 0.5 * ((double)kls[(kls.size() - 1) / 2] + kls[kls.size() / 2]);
                }
                std::printf("\nSCORED %ld %.9f %ld %.9f %.9f %ld %ld %.9f\n", n, kl_sum, top1, nll_sum, tv_sum, conf_n, conf_flips, med);
            } else {
                std::printf("SCORED %ld %.9f %ld %.9f\n", n, kl_sum, top1, nll_sum);
            }
            std::fflush(stdout);
            continue;
        }

        if (cmd == "CLEAR_IMGS") {
            runner.clear_images();
            std::printf("IMG_CLEARED\n");
            std::fflush(stdout);
            continue;
        }
        if (cmd == "IMG") {
            int H = 0, W = 0;
            std::string path, hash;
            iss >> H >> W >> path >> hash;
            int n_tok = runner.encode_image_file(H, W, path, hash);
            if (n_tok > 0) std::printf("IMG_OK %d\n", n_tok);
            else           std::printf("IMG_ERR\n");
            std::fflush(stdout);
            continue;
        }

        if (cmd == "GEN" || cmd == "GENS" || cmd == "GENX") {
            int max_new = 256;
            ember::glimmer::GlGenParams g;
            iss >> max_new;
            if (cmd == "GENS") iss >> g.temp >> g.top_p;
            else if (cmd == "GENX") iss >> g.temp >> g.top_p >> g.top_k >> g.rep_pen >> g.pres_pen;

            std::vector<int32_t> prompt;
            int32_t id;
            while (iss >> id) prompt.push_back(id);
            if (prompt.empty() || (int)prompt.size() >= runner.max_seq - 2 || max_new <= 0) {
                std::fprintf(stderr, "[GLIMMER] Rejected %s: prompt=%zu tokens, max_new=%d, max_ctx=%d\n",
                             cmd.c_str(), prompt.size(), max_new, runner.max_seq);
                std::printf("DONE 0 0.0 stop=invalid\n");
                std::fflush(stdout);
                continue;
            }

            size_t img_cursor = 0;
            size_t pi = runner.try_restore_prefix(prompt, img_cursor);
            if (pi == 0) runner.reset();
            else if (runner.d_abl_votes) cudaMemsetAsync(runner.d_abl_votes, 0, sizeof(int), runner.stream);

            int32_t next_tok = runner.prefill_prompt_exact(prompt, pi, img_cursor);

            if (g.penalties()) {
                cudaMemsetAsync(runner.d_last, 0xff, (size_t)ember::glimmer::kVocab * sizeof(int), runner.stream);
            }
            if (g.stochastic()) next_tok = runner.choose_next(g); // penalties have nothing to act on yet

            if (runner.copy_min > 0) { runner.copy_ix.clear(); for (int32_t t : prompt) runner.copy_ix.push(t); runner.copy_rounds = runner.copy_kept = 0; runner.copy_need = runner.copy_min; }
            std::vector<int32_t> executed = prompt;
            std::vector<int32_t> gen_toks;
            gen_toks.reserve(std::min(max_new, 16384));

            auto has_deathloop = [&]() -> int {
                int n = (int)gen_toks.size();
                if (n < 40) return 0;
                for (int L = 8; L <= 512; ++L) {
                    const int reps = (L > 128) ? 3 : std::max(5, (192 + L - 1) / L);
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
            // Why generation ended, last field of DONE: eos | length (max_new) | ctx (max_ctx reached) | loop (guard)
            // | cancel (CANCEL from the server) | error (CUDA fault, set below)
            const char* stop_reason = "length";

            if (runner.use_df) {
                while (n_gen < max_new) {
                    if (runner.is_stop(next_tok)) { stop_reason = "eos"; break; }
                    if (commands.cancelled()) { stop_reason = "cancel"; break; }
                    if (n_gen == 0) {
                        std::printf("T %d\n", next_tok);
                        std::fflush(stdout);
                    }
                    if (n_gen + 1 >= max_new || !runner.round_fits()) {
                        if (n_gen != 0) { std::printf("T %d\n", next_tok); std::fflush(stdout); }
                        ++n_gen;
                        stop_reason = n_gen >= max_new ? "length" : "ctx";
                        break;
                    }
                    int32_t acc[ember::glimmer::kMaxVer];
                    int32_t bonus_tok = 0;
                    int n_acc = runner.spec_round_df(next_tok, g, n_gen, max_new - n_gen, acc, bonus_tok);
                    for (int k = 0; k < n_acc; ++k) executed.push_back(acc[k]);
                    ++n_rounds;
                    sum_acc += n_acc;

                    bool hit_eos = false;
                    for (int k = 0; k < n_acc && n_gen < max_new; ++k) {
                        const int32_t t = acc[k];
                        if (runner.is_stop(t)) { hit_eos = true; stop_reason = "eos"; break; }
                        if (n_gen != 0) std::printf("T %d\n", t);
                        gen_toks.push_back(t);
                        ++n_gen;
                    }
                    std::fflush(stdout);
                    if (hit_eos) break;
                    if ((n_rounds & 3) == 0 && has_deathloop() > 0) {
                        std::fprintf(stderr, "[LOOP-GUARD] broke repetition cycle at n_gen=%d\n", n_gen);
                        stop_reason = "loop";
                        break;
                    }
                    next_tok = bonus_tok;
                }
            } else {
                for (int step = 0; step < max_new; ++step) {
                    if (runner.is_stop(next_tok)) { stop_reason = "eos"; break; }
                    if (commands.cancelled()) { stop_reason = "cancel"; break; }
                    std::printf("T %d\n", next_tok);
                    std::fflush(stdout);
                    gen_toks.push_back(next_tok);
                    ++n_gen;
                    if (n_gen >= max_new) { stop_reason = "length"; break; }
                    if (runner.pos >= runner.max_seq - 1) { stop_reason = "ctx"; break; }
                    executed.push_back(next_tok);
                    const int32_t prev = next_tok;
                    next_tok = runner.step_token(prev);
                    if (g.penalties()) { // the token just read counts as history for its own logits
                        using namespace ember::glimmer;
                        cudaMemcpyAsync(runner.d_toks, &prev, sizeof(int32_t), cudaMemcpyHostToDevice, runner.stream);
                        GlPath one; one.n = 1;
                        gl_commit_history_kernel<<<1, 1, 0, runner.stream>>>(runner.d_last, runner.d_toks, n_gen - 1, one);
                    }
                    if (g.penalties() || g.stochastic()) next_tok = runner.choose_next(g);
                    if ((n_gen & 31) == 0 && has_deathloop() > 0) {
                        std::fprintf(stderr, "[LOOP-GUARD] broke repetition cycle at n_gen=%d\n", n_gen);
                        stop_reason = "loop";
                        break;
                    }
                }
            }
            // Asynchronous faults of this generation's kernels (illegal address, launch failure); not earlier handled errors
            if (cudaError_t err = cudaStreamSynchronize(runner.stream); err != cudaSuccess) {
                std::fprintf(stderr, "[GLIMMER] CUDA error during generation: %s\n", cudaGetErrorString(err));
                stop_reason = "error";
            }

            auto g1 = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(g1 - g0).count();
            if (executed.size() >= 64) runner.save_snapshot(runner.snap_postgen, executed);
            if (runner.copy_min > 0) std::fprintf(stderr, "[COPY] rounds %d of %d, kept %.2f per copy round\n", runner.copy_rounds, n_rounds, runner.copy_rounds ? (double)runner.copy_kept / runner.copy_rounds : 0.0);
            std::printf("DONE %d %.2f (rounds=%d avg_acc=%.2f) stop=%s\n",
                        n_gen, n_gen / (sec + 1e-9), n_rounds,
                        n_rounds ? (double)sum_acc / n_rounds : 1.0, stop_reason);
            std::fflush(stdout);
        }
    }
    return 0;
}
