// Inkling2/Inkling2-loop logical model extraction from a parsed GGUF.
//
// Expands the physical-layer/loop structure into the exact per-token visit tape:
// 24 physical layers execute as n_layer_phys + (loop_count-1)*(loop_end-loop_start)
// cache-slot visits. Physical weights are shared across loop passes; KV ring/scan
// state, convolution state and residual-block structure are per cache slot.
// Reference for the expansion order (read-only): src/models/inkling2-loop.cpp
// of llama.cpp commit 33aeb17; architecture constants validated against the
// AtomicChat/Inkling-2-Mini-Uncensored AD-IQ3_S GGUF header.
//
// The extraction is purely logical: it never reads weight payloads, only the
// metadata KV and the tensor table. Every expected tensor is validated for
// presence, shape and type-category, so a malformed or foreign GGUF fails here
// rather than at tape compile time.

#pragma once

#include "gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ember::inkling2 {

enum class attn_kind : uint32_t { swa = 0, global_attn = 1 };

struct hparams {
    // scalar metadata (arch prefix inkling2_loop.)
    uint32_t n_layer_phys = 0;     // block_count
    uint64_t context_length = 0;
    uint32_t n_embd = 0;           // embedding_length
    uint32_t n_ff = 0;             // feed_forward_length (present but unused by the moe graph)
    uint32_t n_head = 0;           // attention.head_count (uniform array required)
    uint32_t n_head_kv = 0;        // attention.head_count_kv (uniform array required)
    uint32_t n_embd_head_k = 0;    // attention.key_length
    uint32_t n_embd_head_v = 0;    // attention.value_length
    uint32_t n_expert = 0;         // expert_count
    uint32_t n_expert_used = 0;    // expert_used_count
    uint32_t n_ff_exp = 0;         // expert_feed_forward_length
    uint32_t n_vocab_padded = 0;   // vocab_size
    uint32_t n_vocab_unpadded = 0; // vocab_size_unpadded
    uint32_t n_swa = 0;            // attention.sliding_window
    uint32_t n_rel = 0;            // attention.relative_length
    uint32_t n_rel_extent = 0;     // attention.relative_extent
    uint32_t n_conv = 0;           // shortconv.l_cache
    uint32_t attn_res_block = 0;   // attn_res.block_size
    uint32_t rope_dim_count = 0;   // rope.dimension_count (expected 0)

    uint32_t loop_start = 0;
    uint32_t loop_end = 0;
    uint32_t loop_count = 0;
    uint32_t loop_gate_rank = 0;
    bool     loop_varying = false;

    float rms_eps = 0;
    float qk_clip = 0;
    float rel_clip = 0;
    float log_scale_alpha = 0;
    float situ_beta = 0;
    float situ_linear_beta = 0;
    float expert_weights_scale = 0;
    float final_logit_softcapping = 0;
    uint32_t log_scale_floor = 0;

    // sliding_window_pattern bool array, length n_layer_phys: true = swa, false = global
    std::vector<bool> swa_pattern;

    bool is_swa(uint32_t phys) const { return phys < swa_pattern.size() && swa_pattern[phys]; }

    // derived dimensions
    uint32_t q_rows() const { return n_embd_head_k * n_head; }       // 3072 for the target
    uint32_t kv_rows() const { return n_embd_head_k * n_head_kv; }   // 1024
    uint32_t rel_rows() const { return n_rel * n_head; }             // 384
    uint32_t conv_channels() const { return 2 * kv_rows() + 2 * n_embd; } // 6656
    uint32_t cache_slots() const {
        return n_layer_phys + (loop_count ? (loop_count - 1) * (loop_end - loop_start) : 0);
    }
};

struct visit {
    uint32_t index = 0;          // execution order 0..cache_slots-1
    uint32_t physical_layer = 0; // weight donor layer
    uint32_t cache_slot = 0;     // kv/conv state slot, unique per visit
    int32_t  pass = -1;          // -1 unlooped (pre/postlude), 0..loop_count-1 core passes
    attn_kind attention = attn_kind::swa;
    bool     controller = false; // loop pass >= 1: ctrl messages applied to q/k/v/ffn inputs
    bool     pushes_block = false; // physical_layer % attn_res_block == 0
    uint32_t attn_blocks = 0;    // residual blocks visible at the attention mix (B_a)
    uint32_t ffn_blocks = 0;     // residual blocks visible at the ffn mix (B_f)
};

// Logical op kinds of one layer visit, in dependency order. The op list is the
// exact expansion of src/models/inkling2.cpp build_layer for one token, with all
// shape constants resolved. Layout/view nodes of the reference graph are implicit.
enum class op_kind : uint32_t {
    attn_res_mix,     // residual-block mix with attn_res_query; slices feed q/k/v branches
    ctrl,             // loop controller gate on one input branch (pass >= 1 only)
    input_norm,       // rms norm + norm weight for one branch
    project,          // dense weight projection (weight ref in params)
    conv_k,           // causal short conv on K channels, static taps
    conv_v,           // causal short conv on V channels, static taps
    conv_k_dyn,       // same plus input-dependent taps from attn_k_conv_proj (global only)
    conv_v_dyn,
    qkv_condition,    // clip/l2norm/scale/rmsnorm conditioning of q/k/v/rel heads
    sink_rel_bias,    // attention sink logits + relative-position bias construction
    attention,        // exact-K attention over the visit's kv state (swa ring or global scan)
    attn_gate_out,    // sigmoid gate + output projection
    conv_attn_post,   // post-attention conv on n_embd channels
    block_push,       // push layer input onto the residual-block list
    block_add,        // add attention output into the residual stream
    ffn_res_mix,      // residual-block mix with ffn_res_query
    ctrl_ffn,         // loop controller on the ffn input (pass >= 1 only)
    ffn_norm,         // rms norm + ffn_norm weight
    router,           // expert router: gate_inp, sigmoid, bias, exact top-k, normalize, scale
    experts,          // selected-expert gate_up, situ activation, down proj, weighted combine
    conv_ffn_post,    // post-ffn conv on n_embd channels
    ffn_add,          // add ffn result into the residual stream
};

const char* op_kind_name(op_kind k);

// A logical op with resolved constants. Weights are referenced by exact GGUF tensor
// name, in the order the op consumes them (documented per op kind in LOGICAL-OPS.md).
// Sizes are in elements unless the field name says bytes.
struct logical_op {
    op_kind kind;
    std::vector<std::string> weights;
    uint32_t rows = 0;       // output rows for projections; channel count for convs
    uint32_t cols = 0;       // input columns for projections
    uint32_t branch = 0;     // ctrl/input_norm branch: 0=q,1=k,2=v
    uint32_t misc = 0;       // op-specific: block count for mixes, head count, etc.
};

struct tensor_role {
    std::string name;
    uint32_t    type = 0;
    uint64_t    ne[4] = {1, 1, 1, 1};
    uint32_t    n_dims = 0;
    uint64_t    bytes = 0;
    int32_t     physical_layer = -1; // -1 for model-scope tensors
    std::string role;                // e.g. "attn_q", "ffn_gate_up_exps", "loop_q_ctrl_down"
};

struct logical_model {
    hparams hp;

    // visits in execution order, size == hp.cache_slots()
    std::vector<visit> visits;
    // per-visit op program, parallel to visits
    std::vector<std::vector<logical_op>> programs;
    // all weight tensors with roles, sorted by name
    std::vector<tensor_role> tensors;

    // byte accounting per token, filled by the extractor
    uint64_t weight_bytes_unlooped_swa = 0;    // per-visit totals by class
    uint64_t weight_bytes_unlooped_global = 0;
    uint64_t weight_bytes_looped_swa = 0;
    uint64_t weight_bytes_looped_global = 0;
    uint64_t weight_bytes_total_per_token = 0; // all 48 visits + input/output rows
    uint64_t expert_bytes_per_visit = 0;       // selected experts only
    uint64_t lm_head_bytes = 0;
    uint64_t kv_values_per_token_visit = 0;    // K or V element count per cell (1024)
    uint64_t conv_state_bytes_per_slot = 0;    // f32, (n_conv-1) columns of conv_channels
    uint64_t weight_bytes_resident = 0;        // physical tensors, deduplicated across loop passes

    std::string arch;         // general.architecture
    std::string model_name;   // general.name when present
    std::string tokenizer_pre; // tokenizer.ggml.pre when present (passthrough info for E11)
};

enum class xerr {
    ok = 0,
    not_inkling,       // architecture mismatch
    missing_kv,        // required metadata key absent or wrong type
    bad_hparams,       // inconsistent/impossible hyperparameters
    missing_tensor,    // expected weight tensor absent
    bad_tensor_shape,  // weight tensor shape/type mismatch
};

const char* xerr_name(xerr c);

struct xerror {
    xerr code = xerr::ok;
    std::string detail;
    explicit operator bool() const { return code != xerr::ok; }
};

// Validates metadata + tensor table and expands the logical model.
logical_model extract(const gguf::file& f, xerror& err);

} // namespace ember::inkling2

// [pf-SWA] SWA KV ring = window + headroom, so a prefill chunk (or spec verify batch) of up to
// kSwaRingExtra rows never overwrites keys that earlier rows of the same chunk still need. Every kernel indexes
// the ring as pos % capacity, so any capacity >= window is valid; prefill, decode and checkpoints must agree.
inline unsigned long long ember_swa_ring_capacity(unsigned long long n_swa, unsigned long long max_context) {
    const unsigned long long kSwaRingExtra = 1024ull;
    const unsigned long long c = n_swa + kSwaRingExtra;
    return c < max_context ? c : max_context;
}
