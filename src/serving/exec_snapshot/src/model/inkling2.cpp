#include "inkling2.h"

#include <algorithm>
#include <cmath>

namespace ember::inkling2 {

const char* xerr_name(xerr c) {
    switch (c) {
        case xerr::ok:               return "ok";
        case xerr::not_inkling:      return "not_inkling";
        case xerr::missing_kv:       return "missing_kv";
        case xerr::bad_hparams:      return "bad_hparams";
        case xerr::missing_tensor:   return "missing_tensor";
        case xerr::bad_tensor_shape: return "bad_tensor_shape";
    }
    return "?";
}

const char* op_kind_name(op_kind k) {
    switch (k) {
        case op_kind::attn_res_mix:   return "attn_res_mix";
        case op_kind::ctrl:           return "ctrl";
        case op_kind::input_norm:     return "input_norm";
        case op_kind::project:        return "project";
        case op_kind::conv_k:         return "conv_k";
        case op_kind::conv_v:         return "conv_v";
        case op_kind::conv_k_dyn:     return "conv_k_dyn";
        case op_kind::conv_v_dyn:     return "conv_v_dyn";
        case op_kind::qkv_condition:  return "qkv_condition";
        case op_kind::sink_rel_bias:  return "sink_rel_bias";
        case op_kind::attention:      return "attention";
        case op_kind::attn_gate_out:  return "attn_gate_out";
        case op_kind::conv_attn_post: return "conv_attn_post";
        case op_kind::block_push:     return "block_push";
        case op_kind::block_add:      return "block_add";
        case op_kind::ffn_res_mix:    return "ffn_res_mix";
        case op_kind::ctrl_ffn:       return "ctrl_ffn";
        case op_kind::ffn_norm:       return "ffn_norm";
        case op_kind::router:         return "router";
        case op_kind::experts:        return "experts";
        case op_kind::conv_ffn_post:  return "conv_ffn_post";
        case op_kind::ffn_add:        return "ffn_add";
    }
    return "?";
}

namespace {

constexpr const char* ARCH = "inkling2_loop";

std::string key(const char* suffix) {
    return std::string(ARCH) + "." + suffix;
}

bool get_u32_kv(const gguf::file& f, const char* suffix, uint32_t& out) {
    return f.get_u32(key(suffix), out);
}

bool get_f32_kv(const gguf::file& f, const char* suffix, float& out) {
    if (f.get_f32(key(suffix), out)) return true;
    // some writers store scalars as f64
    double d;
    if (f.get_f64(key(suffix), d)) {
        out = static_cast<float>(d);
        return true;
    }
    return false;
}

// Uniform u32 array metadata (head counts): returns the shared value or 0 when absent/mixed.
bool get_uniform_u32_arr(const gguf::file& f, const char* suffix, uint32_t expect_len, uint32_t& out) {
    const gguf::value* v = f.find_kv(key(suffix));
    if (!v || !v->is_array || v->count != expect_len) return false;
    uint64_t first = 0;
    if (!v->arr_elem_u64(0, first)) return false;
    for (uint64_t i = 1; i < v->count; ++i) {
        uint64_t x = 0;
        if (!v->arr_elem_u64(i, x) || x != first) return false;
    }
    if (first > UINT32_MAX) return false;
    out = static_cast<uint32_t>(first);
    return true;
}

// Element-count comparison tolerant of trailing size-1 dims: GGUF writers elide them.
bool dims_match(const gguf::tensor_info& t, std::initializer_list<uint64_t> expect) {
    uint64_t want[4] = {1, 1, 1, 1};
    uint32_t n_want = 0;
    for (uint64_t e : expect) want[n_want++] = e;
    // compare element counts of the leading (non-one) dims exactly
    auto trim = [](const uint64_t ne[4], uint32_t n) {
        while (n > 1 && ne[n - 1] == 1) --n;
        return n;
    };
    uint64_t have[4] = {t.ne[0], t.ne[1], t.ne[2], t.ne[3]};
    const uint32_t nt_have = trim(have, t.n_dims);
    const uint32_t nt_want = trim(want, n_want);
    if (nt_have != nt_want) return false;
    for (uint32_t i = 0; i < nt_have; ++i) {
        if (have[i] != want[i]) return false;
    }
    return true;
}

std::string dims_str(const gguf::tensor_info& t) {
    std::string s = "[";
    for (uint32_t i = 0; i < t.n_dims; ++i) {
        if (i) s += ",";
        s += std::to_string(t.ne[i]);
    }
    return s + "]";
}

struct layer_inventory {
    // validated tensor pointers for one physical layer, null where absent by design
    const gguf::tensor_info* attn_q = nullptr;
    const gguf::tensor_info* attn_k = nullptr;
    const gguf::tensor_info* attn_v = nullptr;
    const gguf::tensor_info* attn_output = nullptr;
    const gguf::tensor_info* attn_gate = nullptr;
    const gguf::tensor_info* attn_rel = nullptr;
    const gguf::tensor_info* attn_rel_bias = nullptr;
    const gguf::tensor_info* attn_rel_clip = nullptr;
    const gguf::tensor_info* attn_q_clip = nullptr;
    const gguf::tensor_info* attn_sink_proj = nullptr;
    const gguf::tensor_info* attn_k_conv = nullptr;
    const gguf::tensor_info* attn_v_conv = nullptr;
    const gguf::tensor_info* attn_post_conv = nullptr;
    const gguf::tensor_info* ffn_post_conv = nullptr;
    const gguf::tensor_info* attn_norm = nullptr;      // swa only
    const gguf::tensor_info* attn_q_inp_norm = nullptr; // global only
    const gguf::tensor_info* attn_k_inp_norm = nullptr;
    const gguf::tensor_info* attn_v_inp_norm = nullptr;
    const gguf::tensor_info* attn_k_conv_proj = nullptr;
    const gguf::tensor_info* attn_v_conv_proj = nullptr;
    const gguf::tensor_info* attn_res_query = nullptr;  // absent at physical layer 0
    const gguf::tensor_info* ffn_res_query = nullptr;
    const gguf::tensor_info* ffn_norm = nullptr;
    const gguf::tensor_info* ffn_gate_inp = nullptr;
    const gguf::tensor_info* exp_probs_b = nullptr;
    const gguf::tensor_info* ffn_gate_up_exps = nullptr;
    const gguf::tensor_info* ffn_down_exps = nullptr;
    const gguf::tensor_info* loop_msg_query = nullptr;  // looped physical layers only
    const gguf::tensor_info* loop_ctrl_down[4] = {};
    const gguf::tensor_info* loop_ctrl_gain[4] = {};
    const gguf::tensor_info* loop_ctrl_forget[4] = {};
};

} // namespace

logical_model extract(const gguf::file& f, xerror& err) {
    logical_model m;
    err = {};

    auto fail = [&](xerr c, const std::string& detail) {
        err.code = c;
        err.detail = detail;
    };

    std::string arch;
    if (!f.get_string("general.architecture", arch) || arch != ARCH) {
        fail(xerr::not_inkling, "general.architecture is not inkling2_loop");
        return m;
    }
    m.arch = arch;
    f.get_string("general.name", m.model_name);
    f.get_string("tokenizer.ggml.pre", m.tokenizer_pre);

    hparams& hp = m.hp;

    // required scalar metadata
    const std::pair<const char*, uint32_t*> required_u32[] = {
        {"block_count", &hp.n_layer_phys},
        {"embedding_length", &hp.n_embd},
        {"attention.key_length", &hp.n_embd_head_k},
        {"attention.value_length", &hp.n_embd_head_v},
        {"expert_count", &hp.n_expert},
        {"expert_used_count", &hp.n_expert_used},
        {"expert_feed_forward_length", &hp.n_ff_exp},
        {"vocab_size", &hp.n_vocab_padded},
        {"vocab_size_unpadded", &hp.n_vocab_unpadded},
        {"attention.sliding_window", &hp.n_swa},
        {"attention.relative_length", &hp.n_rel},
        {"attention.relative_extent", &hp.n_rel_extent},
        {"shortconv.l_cache", &hp.n_conv},
        {"attn_res.block_size", &hp.attn_res_block},
        {"loop.start", &hp.loop_start},
        {"loop.end", &hp.loop_end},
        {"loop.count", &hp.loop_count},
        {"loop.gate_rank", &hp.loop_gate_rank},
    };
    for (const auto& [k, dst] : required_u32) {
        if (!get_u32_kv(f, k, *dst)) {
            fail(xerr::missing_kv, "missing or non-u32 metadata key " + key(k));
            return m;
        }
    }
    if (!f.get_u64(key("context_length"), hp.context_length)) {
        fail(xerr::missing_kv, "missing metadata key " + key("context_length"));
        return m;
    }
    // feed_forward_length is required by gguf writers but unused by the moe graph
    if (!get_u32_kv(f, "feed_forward_length", hp.n_ff)) hp.n_ff = 0;
    if (!get_u32_kv(f, "rope.dimension_count", hp.rope_dim_count)) hp.rope_dim_count = 0;

    const std::pair<const char*, float*> required_f32[] = {
        {"attention.layer_norm_rms_epsilon", &hp.rms_eps},
        {"attention.qk_clip", &hp.qk_clip},
        {"attention.relative_clip", &hp.rel_clip},
        {"attention.log_scale_alpha", &hp.log_scale_alpha},
        {"activation.situ_beta", &hp.situ_beta},
        {"activation.situ_linear_beta", &hp.situ_linear_beta},
    };
    for (const auto& [k, dst] : required_f32) {
        if (!get_f32_kv(f, k, *dst)) {
            fail(xerr::missing_kv, "missing or non-float metadata key " + key(k));
            return m;
        }
    }
    if (!get_f32_kv(f, "expert_weights_scale", hp.expert_weights_scale)) hp.expert_weights_scale = 1.0f;
    if (!get_f32_kv(f, "final_logit_softcapping", hp.final_logit_softcapping)) hp.final_logit_softcapping = 0.0f;
    if (!get_u32_kv(f, "attention.log_scale_floor", hp.log_scale_floor)) {
        fail(xerr::missing_kv, "missing metadata key " + key("attention.log_scale_floor"));
        return m;
    }
    {
        const gguf::value* v = f.find_kv(key("loop.varying"));
        if (v) {
            bool b = false;
            if (v->as_bool(b)) hp.loop_varying = b;
        }
    }

    // uniform head arrays
    if (!get_uniform_u32_arr(f, "attention.head_count", hp.n_layer_phys, hp.n_head) ||
        !get_uniform_u32_arr(f, "attention.head_count_kv", hp.n_layer_phys, hp.n_head_kv)) {
        fail(xerr::missing_kv, "attention.head_count/head_count_kv must be uniform u32 arrays of length block_count");
        return m;
    }

    // sliding window pattern
    {
        const gguf::value* v = f.find_kv(key("attention.sliding_window_pattern"));
        if (!v || !v->is_array || v->type != gguf::value_type::boolean || v->count != hp.n_layer_phys) {
            fail(xerr::missing_kv, "attention.sliding_window_pattern must be a bool array of length block_count");
            return m;
        }
        hp.swa_pattern.resize(hp.n_layer_phys);
        for (uint64_t i = 0; i < v->count; ++i) {
            bool b = false;
            v->arr_elem_bool(i, b);
            hp.swa_pattern[i] = b;
        }
    }

    // hyperparameter consistency, mirroring the reference loader's rejections
    {
        const uint32_t block = hp.attn_res_block;
        const bool loop_ok = hp.loop_count >= (hp.loop_varying ? 1u : 2u) && hp.loop_gate_rank != 0 && hp.loop_start != 0 &&
                             hp.loop_start < hp.loop_end && hp.loop_end <= hp.n_layer_phys && hp.loop_start % block == 0 &&
                             hp.loop_end % block == 0;
        if (!loop_ok) {
            fail(xerr::bad_hparams, "invalid loop core or block size");
            return m;
        }
        if (!hp.n_embd || !hp.n_head || !hp.n_head_kv || (hp.n_head % hp.n_head_kv) != 0 || !hp.n_embd_head_k ||
            hp.n_embd_head_k != hp.n_embd_head_v || !hp.n_expert || !hp.n_expert_used || hp.n_expert_used > hp.n_expert ||
            !hp.n_ff_exp || !hp.n_rel || !hp.n_rel_extent || !hp.n_swa || hp.n_conv < 2 || hp.n_conv > 64 ||
            !hp.n_vocab_unpadded || hp.n_vocab_unpadded > hp.n_vocab_padded) {
            fail(xerr::bad_hparams, "invalid attention/expert/vocabulary dimensions");
            return m;
        }
        for (float x : {hp.rms_eps, hp.qk_clip, hp.rel_clip, hp.situ_beta, hp.situ_linear_beta}) {
            if (!std::isfinite(x) || x <= 0.0f) {
                fail(xerr::bad_hparams, "normalization/clip/activation constants must be finite and positive");
                return m;
            }
        }
        if (!std::isfinite(hp.log_scale_alpha) || hp.log_scale_alpha < 0.0f || !hp.log_scale_floor) {
            fail(xerr::bad_hparams, "invalid logarithmic position scale");
            return m;
        }
    }

    // tensor inventory validation -------------------------------------------------

    const uint64_t E = hp.n_embd;
    const uint64_t H = hp.n_head;
    const uint64_t KH = hp.n_head_kv;
    const uint64_t D = hp.n_embd_head_k;
    const uint64_t R = hp.n_rel;
    const uint64_t C = hp.n_conv;
    const uint64_t X = hp.n_expert;
    const uint64_t FE = hp.n_ff_exp;
    const uint64_t VP = hp.n_vocab_padded;
    const uint64_t RANK = hp.loop_gate_rank;

    auto need = [&](const char* name, std::initializer_list<uint64_t> dims, const gguf::tensor_info*& out) -> bool {
        const gguf::tensor_info* t = f.find_tensor(name);
        if (!t) {
            fail(xerr::missing_tensor, std::string("missing tensor ") + name);
            return false;
        }
        if (!dims_match(*t, dims)) {
            fail(xerr::bad_tensor_shape, "tensor " + std::string(name) + " has shape " + dims_str(*t) +
                                             " inconsistent with metadata");
            return false;
        }
        out = t;
        return true;
    };

    auto want_float = [&](const char* name, const gguf::tensor_info* t, bool strict_f32) -> bool {
        const uint32_t ty = t->type;
        const bool fp = ty == static_cast<uint32_t>(ggml_type::f32) || ty == static_cast<uint32_t>(ggml_type::f16) ||
                        ty == static_cast<uint32_t>(ggml_type::bf16);
        const bool ok = strict_f32 ? ty == static_cast<uint32_t>(ggml_type::f32) : fp;
        if (!ok) {
            fail(xerr::bad_tensor_shape, std::string("tensor ") + name + " must be " +
                                             (strict_f32 ? "f32" : "an unquantized float type"));
            return false;
        }
        return true;
    };

    std::vector<layer_inventory> layers(hp.n_layer_phys);
    const gguf::tensor_info* token_embd = nullptr;
    const gguf::tensor_info* output_w = nullptr;
    const gguf::tensor_info* tok_norm = nullptr;
    const gguf::tensor_info* out_norm = nullptr;
    const gguf::tensor_info* out_resq = nullptr;

    if (!need("token_embd.weight", {E, VP}, token_embd)) return m;
    if (!need("output.weight", {E, VP}, output_w)) return m;
    if (!need("token_embd_norm.weight", {E}, tok_norm) || !want_float("token_embd_norm.weight", tok_norm, false)) return m;
    if (!need("output_norm.weight", {E}, out_norm) || !want_float("output_norm.weight", out_norm, false)) return m;
    if (!need("output_res_query.weight", {E}, out_resq) || !want_float("output_res_query.weight", out_resq, false)) return m;

    static const char* ctrl_names[4] = {"q", "k", "v", "ffn"};

    for (uint32_t p = 0; p < hp.n_layer_phys; ++p) {
        layer_inventory& li = layers[p];
        const std::string base = "blk." + std::to_string(p) + ".";
        auto nm = [&](const char* suffix) { return base + suffix; };
        const bool swa = hp.is_swa(p);
        const uint64_t extent = swa ? hp.n_swa : hp.n_rel_extent;

        bool ok = true;
        ok = ok && need(nm("attn_q.weight").c_str(), {E, D * H}, li.attn_q);
        ok = ok && need(nm("attn_k.weight").c_str(), {E, D * KH}, li.attn_k);
        ok = ok && need(nm("attn_v.weight").c_str(), {E, D * KH}, li.attn_v);
        ok = ok && need(nm("attn_output.weight").c_str(), {D * H, E}, li.attn_output);
        ok = ok && need(nm("attn_gate.weight").c_str(), {E, D * H}, li.attn_gate);
        ok = ok && need(nm("attn_rel.weight").c_str(), {E, R * H}, li.attn_rel);
        ok = ok && need(nm("attn_rel_bias.weight").c_str(), {R, extent}, li.attn_rel_bias);
        ok = ok && need(nm("attn_rel_clip.weight").c_str(), {R, H}, li.attn_rel_clip);
        ok = ok && need(nm("attn_q_clip.weight").c_str(), {D, H}, li.attn_q_clip);
        ok = ok && need(nm("attn_sink_proj.weight").c_str(), {E, H}, li.attn_sink_proj);
        ok = ok && need(nm("attn_k_conv.weight").c_str(), {C, D * KH}, li.attn_k_conv);
        ok = ok && need(nm("attn_v_conv.weight").c_str(), {C, D * KH}, li.attn_v_conv);
        ok = ok && need(nm("attn_post_conv.weight").c_str(), {C, E}, li.attn_post_conv);
        ok = ok && need(nm("ffn_post_conv.weight").c_str(), {C, E}, li.ffn_post_conv);
        if (!ok) return m;
        ok = want_float(nm("attn_rel_bias.weight").c_str(), li.attn_rel_bias, false) &&
             want_float(nm("attn_rel_clip.weight").c_str(), li.attn_rel_clip, false) &&
             want_float(nm("attn_q_clip.weight").c_str(), li.attn_q_clip, false) &&
             want_float(nm("attn_k_conv.weight").c_str(), li.attn_k_conv, false) &&
             want_float(nm("attn_v_conv.weight").c_str(), li.attn_v_conv, false) &&
             want_float(nm("attn_post_conv.weight").c_str(), li.attn_post_conv, false) &&
             want_float(nm("ffn_post_conv.weight").c_str(), li.ffn_post_conv, false);
        if (!ok) return m;

        if (swa) {
            if (!need(nm("attn_norm.weight").c_str(), {E}, li.attn_norm)) return m;
            if (!want_float(nm("attn_norm.weight").c_str(), li.attn_norm, false)) return m;
        } else {
            if (!need(nm("attn_q_inp_norm.weight").c_str(), {E}, li.attn_q_inp_norm) ||
                !need(nm("attn_k_inp_norm.weight").c_str(), {E}, li.attn_k_inp_norm) ||
                !need(nm("attn_v_inp_norm.weight").c_str(), {E}, li.attn_v_inp_norm) ||
                !need(nm("attn_k_conv_proj.weight").c_str(), {E, C * KH}, li.attn_k_conv_proj) ||
                !need(nm("attn_v_conv_proj.weight").c_str(), {E, C * KH}, li.attn_v_conv_proj)) {
                return m;
            }
        }

        if (p > 0) {
            if (!need(nm("attn_res_query.weight").c_str(), {E, swa ? 1ull : 3ull}, li.attn_res_query)) return m;
        } else if (f.find_tensor(nm("attn_res_query.weight"))) {
            fail(xerr::bad_tensor_shape, "physical layer 0 must not carry attn_res_query");
            return m;
        }
        if (!need(nm("ffn_res_query.weight").c_str(), {E}, li.ffn_res_query)) return m;
        if (!need(nm("ffn_norm.weight").c_str(), {E}, li.ffn_norm)) return m;
        if (!need(nm("ffn_gate_inp.weight").c_str(), {E, X}, li.ffn_gate_inp)) return m;
        if (!want_float(nm("ffn_gate_inp.weight").c_str(), li.ffn_gate_inp, true)) return m;
        // exp_probs_b.bias is optional upstream; required here because exact routing depends on it
        if (!need(nm("exp_probs_b.bias").c_str(), {X}, li.exp_probs_b)) return m;
        if (!want_float(nm("exp_probs_b.bias").c_str(), li.exp_probs_b, true)) return m;
        if (!need(nm("ffn_gate_up_exps.weight").c_str(), {E, 2 * FE, X}, li.ffn_gate_up_exps)) return m;
        if (!need(nm("ffn_down_exps.weight").c_str(), {FE, E, X}, li.ffn_down_exps)) return m;

        const bool looped = p >= hp.loop_start && p < hp.loop_end;
        if (looped) {
            if (!need(nm("loop_msg_query.weight").c_str(), {E, 4}, li.loop_msg_query)) return m;
            for (int c = 0; c < 4; ++c) {
                const std::string dn = nm((std::string("loop_") + ctrl_names[c] + "_ctrl_down.weight").c_str());
                const std::string gn = nm((std::string("loop_") + ctrl_names[c] + "_ctrl_gain.weight").c_str());
                const std::string fn = nm((std::string("loop_") + ctrl_names[c] + "_ctrl_forget.weight").c_str());
                if (!need(dn.c_str(), {2 * E, RANK}, li.loop_ctrl_down[c])) return m;
                if (!need(gn.c_str(), {RANK, E}, li.loop_ctrl_gain[c])) return m;
                if (!need(fn.c_str(), {RANK, E}, li.loop_ctrl_forget[c])) return m;
            }
        } else {
            // loop control tensors outside the core range would be dead weight: reject as foreign
            if (f.find_tensor(nm("loop_msg_query.weight"))) {
                fail(xerr::bad_tensor_shape, "loop tensors present outside the loop core range");
                return m;
            }
        }
    }

    // reject foreign tensors: every tensor in the file must be part of the inventory
    {
        // expected names were all validated above; anything else is unknown
        for (const gguf::tensor_info& t : f.tensors) {
            bool known = false;
            if (!t.name.compare(0, 4, "blk.")) {
                // parse physical index and re-validate membership by scanning inventory pointers
                for (uint32_t p = 0; p < hp.n_layer_phys && !known; ++p) {
                    const layer_inventory& li = layers[p];
                    const gguf::tensor_info* all[] = {
                        li.attn_q,       li.attn_k,         li.attn_v,        li.attn_output, li.attn_gate,
                        li.attn_rel,     li.attn_rel_bias,  li.attn_rel_clip, li.attn_q_clip, li.attn_sink_proj,
                        li.attn_k_conv,  li.attn_v_conv,    li.attn_post_conv, li.ffn_post_conv,
                        li.attn_norm,    li.attn_q_inp_norm, li.attn_k_inp_norm, li.attn_v_inp_norm,
                        li.attn_k_conv_proj, li.attn_v_conv_proj,
                        li.attn_res_query, li.ffn_res_query, li.ffn_norm,     li.ffn_gate_inp,
                        li.exp_probs_b,  li.ffn_gate_up_exps, li.ffn_down_exps, li.loop_msg_query,
                        li.loop_ctrl_down[0], li.loop_ctrl_down[1], li.loop_ctrl_down[2], li.loop_ctrl_down[3],
                        li.loop_ctrl_gain[0], li.loop_ctrl_gain[1], li.loop_ctrl_gain[2], li.loop_ctrl_gain[3],
                        li.loop_ctrl_forget[0], li.loop_ctrl_forget[1], li.loop_ctrl_forget[2], li.loop_ctrl_forget[3],
                    };
                    for (const gguf::tensor_info* pti : all) {
                        if (pti == &t) {
                            known = true;
                            break;
                        }
                    }
                }
            } else if (&t == token_embd || &t == output_w || &t == tok_norm || &t == out_norm || &t == out_resq) {
                known = true;
            }
            if (!known) {
                fail(xerr::bad_tensor_shape, "unexpected tensor in inkling2_loop file: " + t.name);
                return m;
            }
        }
    }

    // loop expansion --------------------------------------------------------------

    const uint32_t n_slot = hp.cache_slots();
    m.visits.reserve(n_slot);
    {
        uint32_t index = 0;
        // residual-block bookkeeping: blocks accumulate across prelude+pass0+postlude,
        // passes >= 1 restart from the single prelude block
        uint32_t blocks = 0;
        auto emit = [&](uint32_t phys, uint32_t slot, int32_t pass) {
            visit v;
            v.index = index++;
            v.physical_layer = phys;
            v.cache_slot = slot;
            v.pass = pass;
            v.attention = hp.is_swa(phys) ? attn_kind::swa : attn_kind::global_attn;
            v.controller = pass >= 1;
            v.pushes_block = (phys % hp.attn_res_block) == 0;
            v.attn_blocks = phys == 0 ? 0 : blocks;
            v.ffn_blocks = v.pushes_block ? blocks + 1 : blocks;
            if (v.pushes_block) ++blocks;
            m.visits.push_back(v);
        };

        for (uint32_t p = 0; p < hp.loop_start; ++p) emit(p, p, -1);
        for (uint32_t pass = 0; pass < hp.loop_count; ++pass) {
            if (pass > 0) blocks = 1; // reset to the prelude block
            for (uint32_t ip = hp.loop_start; ip < hp.loop_end; ++ip) {
                const uint32_t slot = pass == 0 ? ip : hp.n_layer_phys + (pass - 1) * (hp.loop_end - hp.loop_start) + (ip - hp.loop_start);
                emit(ip, slot, static_cast<int32_t>(pass));
            }
        }
        for (uint32_t p = hp.loop_end; p < hp.n_layer_phys; ++p) emit(p, p, -1);
    }

    // per-visit logical programs ----------------------------------------------------

    m.programs.resize(m.visits.size());
    for (const visit& v : m.visits) {
        std::vector<logical_op>& prog = m.programs[v.index];
        const uint32_t p = v.physical_layer;
        const std::string base = "blk." + std::to_string(p) + ".";
        const bool swa = v.attention == attn_kind::swa;

        auto op = [&](op_kind k, std::initializer_list<const char*> ws, uint32_t rows, uint32_t cols, uint32_t branch,
                      uint32_t misc) {
            logical_op o;
            o.kind = k;
            for (const char* w : ws) o.weights.emplace_back(w);
            o.rows = rows;
            o.cols = cols;
            o.branch = branch;
            o.misc = misc;
            prog.push_back(std::move(o));
        };

        if (p > 0) {
            op(op_kind::attn_res_mix, {(base + "attn_res_query.weight").c_str()}, hp.n_embd, swa ? 1 : 3, 0, v.attn_blocks);
        }
        if (v.controller) {
            for (uint32_t b = 0; b < 3; ++b) {
                const std::string dn = base + "loop_" + ctrl_names[b] + "_ctrl_down.weight";
                const std::string gn = base + "loop_" + ctrl_names[b] + "_ctrl_gain.weight";
                const std::string fn = base + "loop_" + ctrl_names[b] + "_ctrl_forget.weight";
                op(op_kind::ctrl, {dn.c_str(), gn.c_str(), fn.c_str()}, hp.n_embd, hp.loop_gate_rank, b, 0);
            }
        }
        if (swa) {
            // one shared norm weight; applied once unlooped, to each diverged branch when controlled
            const uint32_t n_norms = v.controller ? 3 : 1;
            for (uint32_t b = 0; b < n_norms; ++b) {
                op(op_kind::input_norm, {(base + "attn_norm.weight").c_str()}, hp.n_embd, 0, b, 0);
            }
        } else {
            op(op_kind::input_norm, {(base + "attn_q_inp_norm.weight").c_str()}, hp.n_embd, 0, 0, 0);
            op(op_kind::input_norm, {(base + "attn_k_inp_norm.weight").c_str()}, hp.n_embd, 0, 1, 0);
            op(op_kind::input_norm, {(base + "attn_v_inp_norm.weight").c_str()}, hp.n_embd, 0, 2, 0);
        }

        op(op_kind::project, {(base + "attn_q.weight").c_str()}, hp.q_rows(), hp.n_embd, 0, 0);
        op(op_kind::project, {(base + "attn_k.weight").c_str()}, hp.kv_rows(), hp.n_embd, 1, 0);
        op(op_kind::project, {(base + "attn_v.weight").c_str()}, hp.kv_rows(), hp.n_embd, 2, 0);
        op(op_kind::project, {(base + "attn_rel.weight").c_str()}, hp.rel_rows(), hp.n_embd, 0, 0);
        if (!swa) {
            op(op_kind::project, {(base + "attn_k_conv_proj.weight").c_str()}, hp.n_conv * hp.n_head_kv, hp.n_embd, 1, 0);
            op(op_kind::project, {(base + "attn_v_conv_proj.weight").c_str()}, hp.n_conv * hp.n_head_kv, hp.n_embd, 2, 0);
            op(op_kind::conv_k_dyn, {(base + "attn_k_conv.weight").c_str(), (base + "attn_k_conv_proj.weight").c_str()},
               hp.kv_rows(), hp.n_conv, 0, 0);
            op(op_kind::conv_v_dyn, {(base + "attn_v_conv.weight").c_str(), (base + "attn_v_conv_proj.weight").c_str()},
               hp.kv_rows(), hp.n_conv, 0, 1);
        } else {
            op(op_kind::conv_k, {(base + "attn_k_conv.weight").c_str()}, hp.kv_rows(), hp.n_conv, 0, 0);
            op(op_kind::conv_v, {(base + "attn_v_conv.weight").c_str()}, hp.kv_rows(), hp.n_conv, 0, 1);
        }
        op(op_kind::qkv_condition, {(base + "attn_q_clip.weight").c_str(), (base + "attn_rel_clip.weight").c_str()},
           hp.q_rows(), hp.kv_rows(), 0, swa ? 0 : 1);
        op(op_kind::sink_rel_bias, {(base + "attn_sink_proj.weight").c_str(), (base + "attn_rel_bias.weight").c_str()},
           hp.n_rel, swa ? hp.n_swa : hp.n_rel_extent, 0, hp.n_head);
        op(op_kind::attention, {}, hp.n_embd_head_k, hp.n_head_kv, 0, swa ? hp.n_swa : 0);
        op(op_kind::attn_gate_out, {(base + "attn_gate.weight").c_str(), (base + "attn_output.weight").c_str()},
           hp.n_embd, hp.q_rows(), 0, 0);
        op(op_kind::conv_attn_post, {(base + "attn_post_conv.weight").c_str()}, hp.n_embd, hp.n_conv, 0, 2);

        if (v.pushes_block) {
            op(op_kind::block_push, {}, 0, 0, 0, v.attn_blocks);
        } else {
            op(op_kind::block_add, {}, 0, 0, 0, v.attn_blocks);
        }

        op(op_kind::ffn_res_mix, {(base + "ffn_res_query.weight").c_str()}, hp.n_embd, 1, 0, v.ffn_blocks);
        if (v.controller) {
            const std::string dn = base + "loop_ffn_ctrl_down.weight";
            const std::string gn = base + "loop_ffn_ctrl_gain.weight";
            const std::string fn = base + "loop_ffn_ctrl_forget.weight";
            op(op_kind::ctrl_ffn, {dn.c_str(), gn.c_str(), fn.c_str()}, hp.n_embd, hp.loop_gate_rank, 3, 0);
        }
        op(op_kind::ffn_norm, {(base + "ffn_norm.weight").c_str()}, hp.n_embd, 0, 0, 0);
        op(op_kind::router, {(base + "ffn_gate_inp.weight").c_str(), (base + "exp_probs_b.bias").c_str()}, hp.n_expert,
           hp.n_embd, 0, hp.n_expert_used);
        op(op_kind::experts, {(base + "ffn_gate_up_exps.weight").c_str(), (base + "ffn_down_exps.weight").c_str()},
           hp.n_embd, hp.n_ff_exp, 0, hp.n_expert_used);
        op(op_kind::conv_ffn_post, {(base + "ffn_post_conv.weight").c_str()}, hp.n_embd, hp.n_conv, 0, 3);
        op(op_kind::ffn_add, {}, 0, 0, 0, 0);
    }

    // tensor roles ------------------------------------------------------------------

    auto add_role = [&](const gguf::tensor_info* t, int32_t phys, const std::string& role) {
        tensor_role tr;
        tr.name = t->name;
        tr.type = t->type;
        tr.n_dims = t->n_dims;
        for (int i = 0; i < 4; ++i) tr.ne[i] = t->ne[i];
        tr.bytes = t->payload_bytes;
        tr.physical_layer = phys;
        tr.role = role;
        m.tensors.push_back(std::move(tr));
    };
    add_role(token_embd, -1, "token_embd");
    add_role(output_w, -1, "output");
    add_role(tok_norm, -1, "token_embd_norm");
    add_role(out_norm, -1, "output_norm");
    add_role(out_resq, -1, "output_res_query");
    for (uint32_t p = 0; p < hp.n_layer_phys; ++p) {
        const layer_inventory& li = layers[p];
        const std::string base = "blk." + std::to_string(p) + ".";
        auto r = [&](const gguf::tensor_info* t, const char* role) {
            if (t) add_role(t, static_cast<int32_t>(p), role);
        };
        r(li.attn_q, "attn_q");
        r(li.attn_k, "attn_k");
        r(li.attn_v, "attn_v");
        r(li.attn_output, "attn_output");
        r(li.attn_gate, "attn_gate");
        r(li.attn_rel, "attn_rel");
        r(li.attn_rel_bias, "attn_rel_bias");
        r(li.attn_rel_clip, "attn_rel_clip");
        r(li.attn_q_clip, "attn_q_clip");
        r(li.attn_sink_proj, "attn_sink_proj");
        r(li.attn_k_conv, "attn_k_conv");
        r(li.attn_v_conv, "attn_v_conv");
        r(li.attn_post_conv, "attn_post_conv");
        r(li.ffn_post_conv, "ffn_post_conv");
        r(li.attn_norm, "attn_norm");
        r(li.attn_q_inp_norm, "attn_q_inp_norm");
        r(li.attn_k_inp_norm, "attn_k_inp_norm");
        r(li.attn_v_inp_norm, "attn_v_inp_norm");
        r(li.attn_k_conv_proj, "attn_k_conv_proj");
        r(li.attn_v_conv_proj, "attn_v_conv_proj");
        r(li.attn_res_query, "attn_res_query");
        r(li.ffn_res_query, "ffn_res_query");
        r(li.ffn_norm, "ffn_norm");
        r(li.ffn_gate_inp, "ffn_gate_inp");
        r(li.exp_probs_b, "exp_probs_b");
        r(li.ffn_gate_up_exps, "ffn_gate_up_exps");
        r(li.ffn_down_exps, "ffn_down_exps");
        r(li.loop_msg_query, "loop_msg_query");
        for (int c = 0; c < 4; ++c) {
            r(li.loop_ctrl_down[c], (std::string("loop_") + ctrl_names[c] + "_ctrl_down").c_str());
            r(li.loop_ctrl_gain[c], (std::string("loop_") + ctrl_names[c] + "_ctrl_gain").c_str());
            r(li.loop_ctrl_forget[c], (std::string("loop_") + ctrl_names[c] + "_ctrl_forget").c_str());
        }
    }
    std::sort(m.tensors.begin(), m.tensors.end(), [](const tensor_role& a, const tensor_role& b) { return a.name < b.name; });

    // byte accounting -----------------------------------------------------------------

    // per-visit weight bytes: physical layer tensors actually read. expert slices are
    // contiguous per expert in ne[2], so the per-visit read is n_used/n_expert of the tensor.
    auto per_layer_bytes = [&](const layer_inventory& li, bool looped_pass) -> uint64_t {
        uint64_t bytes = 0;
        auto add = [&](const gguf::tensor_info* t) {
            if (t) bytes += t->payload_bytes;
        };
        add(li.attn_q);
        add(li.attn_k);
        add(li.attn_v);
        add(li.attn_output);
        add(li.attn_gate);
        add(li.attn_rel);
        add(li.attn_rel_bias);
        add(li.attn_rel_clip);
        add(li.attn_q_clip);
        add(li.attn_sink_proj);
        add(li.attn_k_conv);
        add(li.attn_v_conv);
        add(li.attn_post_conv);
        add(li.ffn_post_conv);
        add(li.attn_norm);
        if (looped_pass && li.attn_norm) {
            // controlled SWA layers normalize three diverged q/k/v branches with the same
            // weight: the tensor is streamed three times per visit, not once
            bytes += 2 * li.attn_norm->payload_bytes;
        }
        add(li.attn_q_inp_norm);
        add(li.attn_k_inp_norm);
        add(li.attn_v_inp_norm);
        add(li.attn_k_conv_proj);
        add(li.attn_v_conv_proj);
        add(li.attn_res_query);
        add(li.ffn_res_query);
        add(li.ffn_norm);
        add(li.ffn_gate_inp);
        add(li.exp_probs_b);
        // experts: only the selected slices
        const uint64_t gu = li.ffn_gate_up_exps->payload_bytes / hp.n_expert;
        const uint64_t dn = li.ffn_down_exps->payload_bytes / hp.n_expert;
        bytes += hp.n_expert_used * (gu + dn);
        if (looped_pass) {
            add(li.loop_msg_query);
            for (int c = 0; c < 4; ++c) {
                add(li.loop_ctrl_down[c]);
                add(li.loop_ctrl_gain[c]);
                add(li.loop_ctrl_forget[c]);
            }
        }
        return bytes;
    };

    m.expert_bytes_per_visit =
        hp.n_expert_used * (layers[0].ffn_gate_up_exps->payload_bytes / hp.n_expert + layers[0].ffn_down_exps->payload_bytes / hp.n_expert);

    uint64_t total = 0;
    uint64_t first_unlooped_swa = 0, first_unlooped_global = 0, first_looped_swa = 0, first_looped_global = 0;
    for (const visit& v : m.visits) {
        const uint64_t bytes = per_layer_bytes(layers[v.physical_layer], v.controller);
        total += bytes;
        const bool swa = v.attention == attn_kind::swa;
        if (v.controller) {
            if (swa && !first_looped_swa) first_looped_swa = bytes;
            if (!swa && !first_looped_global) first_looped_global = bytes;
        } else {
            // physical layer 0 lacks attn_res_query and is not class-representative
            if (swa && !first_unlooped_swa && v.physical_layer != 0) first_unlooped_swa = bytes;
            if (!swa && !first_unlooped_global) first_unlooped_global = bytes;
        }
    }
    m.weight_bytes_unlooped_swa = first_unlooped_swa;
    m.weight_bytes_unlooped_global = first_unlooped_global;
    m.weight_bytes_looped_swa = first_looped_swa;
    m.weight_bytes_looped_global = first_looped_global;

    // input/output: one embedding row + the three small io tensors + the full lm head
    const ggml_type_traits& emb_tr = ggml_type_info(token_embd->type);
    const uint64_t emb_row_bytes = (hp.n_embd / emb_tr.block_elems) * emb_tr.block_bytes;
    m.lm_head_bytes = output_w->payload_bytes;
    m.weight_bytes_total_per_token = total + emb_row_bytes + tok_norm->payload_bytes + out_norm->payload_bytes +
                                     out_resq->payload_bytes + m.lm_head_bytes;

    // state requirements per token/visit
    m.kv_values_per_token_visit = hp.kv_rows(); // K or V elements per cell; K+V is 2x
    m.conv_state_bytes_per_slot = uint64_t(hp.conv_channels()) * (hp.n_conv - 1) * 4; // f32 state

    // physically resident weights: deduplicated across loop passes, all experts included
    {
        uint64_t resident = token_embd->payload_bytes + output_w->payload_bytes + tok_norm->payload_bytes +
                            out_norm->payload_bytes + out_resq->payload_bytes;
        for (uint32_t p = 0; p < hp.n_layer_phys; ++p) {
            const layer_inventory& li = layers[p];
            const gguf::tensor_info* all[] = {
                li.attn_q,       li.attn_k,         li.attn_v,        li.attn_output, li.attn_gate,
                li.attn_rel,     li.attn_rel_bias,  li.attn_rel_clip, li.attn_q_clip, li.attn_sink_proj,
                li.attn_k_conv,  li.attn_v_conv,    li.attn_post_conv, li.ffn_post_conv,
                li.attn_norm,    li.attn_q_inp_norm, li.attn_k_inp_norm, li.attn_v_inp_norm,
                li.attn_k_conv_proj, li.attn_v_conv_proj,
                li.attn_res_query, li.ffn_res_query, li.ffn_norm,     li.ffn_gate_inp,
                li.exp_probs_b,  li.ffn_gate_up_exps, li.ffn_down_exps, li.loop_msg_query,
                li.loop_ctrl_down[0], li.loop_ctrl_down[1], li.loop_ctrl_down[2], li.loop_ctrl_down[3],
                li.loop_ctrl_gain[0], li.loop_ctrl_gain[1], li.loop_ctrl_gain[2], li.loop_ctrl_gain[3],
                li.loop_ctrl_forget[0], li.loop_ctrl_forget[1], li.loop_ctrl_forget[2], li.loop_ctrl_forget[3],
            };
            for (const gguf::tensor_info* t : all) {
                if (t) resident += t->payload_bytes;
            }
        }
        m.weight_bytes_resident = resident;
    }

    return m;
}

} // namespace ember::inkling2
