#pragma once

#include <cstdint>
#include <cuda_runtime.h>

// CUDA glue kernels for Inkling activation-space mathematics. These interfaces intentionally
// operate on fp32 activations and fp32 small weights. Quantized weight decoding and large GEMV
// weight streaming belong to the quant/GEMV lanes; integration can either dequantize the small
// controller weights once or replace the fp32 weight readers with exact-format readers later.
namespace ember::ops::cuda {

constexpr int max_mix_states = 8;
constexpr int max_router_experts = 128;
constexpr int max_router_k = 16;

// All logical layouts follow ggml column-major order: first dimension contiguous.
// rows means independent decode/verify rows, except in convolution where tokens is time.

cudaError_t rms_norm_columns(const float * x, const float * weight, float * out,
                             int64_t rows, int64_t cols, float eps, cudaStream_t stream);

cudaError_t l2_clip_columns(const float * x, const float * scale, float * out,
                            int64_t rows, int64_t cols, float threshold, cudaStream_t stream);

// Fused Q/K/V/R conditioning. q/k/v/r and outputs use one flat vector per row, as in the host API.
cudaError_t attention_conditioning(const float * q, const float * k, const float * v, const float * r,
                                   const float * q_clip, const float * rel_clip,
                                   float * q_out, float * k_out, float * v_out, float * r_out,
                                   int64_t head_dim, int64_t n_head, int64_t n_head_kv, int64_t n_rel,
                                   int64_t rows, float qk_threshold, float rel_threshold,
                                   float rms_eps, bool is_global, float tau, cudaStream_t stream);

cudaError_t situ(const float * gate, const float * up, float * out, int64_t n,
                 float beta, float lb, cudaStream_t stream);

// out = a * sigmoid(b), used after the attention-gate GEMV.
cudaError_t sigmoid_gate_mul(const float * a, const float * gate_logits, float * out, int64_t n,
                             cudaStream_t stream);

// Elementwise tape glue. out may alias one input for add/mul; sigmoid_array permits in-place use.
cudaError_t elementwise_add(const float * a, const float * b, float * out, int64_t n,
                            cudaStream_t stream);
cudaError_t elementwise_mul(const float * a, const float * b, float * out, int64_t n,
                            cudaStream_t stream);
cudaError_t sigmoid_array(const float * x, float * out, int64_t n, cudaStream_t stream);

// Dynamic position control glue. positions is a device array of int64 positions, one per row.
cudaError_t position_tau_array(const int64_t * positions, float floor, float alpha, float * out,
                               int64_t rows, cudaStream_t stream);

// One query row of relative-position mapping. Invalid or out-of-range cells map to extent.
cudaError_t relative_positions(const int64_t * cell_pos, const bool * valid, int64_t query_pos,
                               int32_t * out, int64_t n_kv, int32_t extent, cudaStream_t stream);

cudaError_t weighted_expert_sum(const float * experts, const float * weights, float * out,
                                int64_t n_embd, int k, int64_t rows, cudaStream_t stream);

// Reads padded logits and writes softcapped unpadded logits. Padding rows need not be read.
cudaError_t shape_output_logits(const float * logits_padded, float * out, int64_t n_vocab_unpadded,
                                float cap, cudaStream_t stream);

cudaError_t softmax_logits(const float * logits, float * probs, int64_t n, cudaStream_t stream);

// Deterministic low-index argmax contract used by Ember; exact fp32 ties are explicitly defined here.
cudaError_t argmax_low_index(const float * x, int32_t * out, int64_t n, cudaStream_t stream);

// Embedding row gather plus RMS norm for fp32/dequantized tables. Production q8 row decode is E15's interface.
cudaError_t embedding_input(const float * table, int64_t token_id, const float * norm_weight,
                            float * out, int64_t n_embd, float rms_eps, cudaStream_t stream);

// Depth MIX. states_host is a host array of device pointers, one per canonical state
// (newest block first, current last). Each state is [n_embd, rows]. query/out are
// [n_embd, n_queries, rows]. The implementation supports at most max_mix_states states.
cudaError_t mix_depth(const float * const * states_host, int n_states,
                      const float * query, float * out, int64_t n_embd, int64_t n_queries,
                      int64_t rows, cudaStream_t stream);

// Loop controller for fp32-dequantized small weights. cur/message/out are [n_embd, rows].
cudaError_t control_gate(const float * cur, const float * message, const float * ctrl_down,
                         const float * ctrl_gain, const float * ctrl_forget, float * out,
                         int64_t n_embd, int64_t rank, float norm_eps, int64_t rows,
                         cudaStream_t stream);

// Static/dynamic causal convolution. cur/out are [channels, tokens, rows],
// past is [n_conv-1, channels, rows], dynamic is [n_conv*n_heads, tokens, rows] or null.
// This kernel does not update state; launch conv_state_update after it in the same stream.
cudaError_t convolve_causal(const float * cur, const float * past, const float * weight,
                            const float * dynamic, int64_t n_heads, float * out,
                            int64_t channels, int64_t tokens, int64_t n_conv, int64_t rows,
                            cudaStream_t stream);

cudaError_t conv_state_update(const float * cur, const float * past, float * state,
                              int64_t channels, int64_t tokens, int64_t n_conv, int64_t rows,
                              cudaStream_t stream);

// Router for at most max_router_experts experts. logits is [n_expert, rows]. ids/weights are
// [topk, rows]. Ties deterministically choose the lower expert id.
cudaError_t router_sigmoid_topk(const float * logits, const float * selection_bias,
                                int64_t n_expert, int topk, float norm_eps, float weight_scale,
                                int64_t rows, int32_t * ids, float * weights,
                                cudaStream_t stream);

// Fused sink projection, padded relative-bias projection, and per-cell gather.
// rel_bias is unpadded [n_rel, extent], r_conditioned [n_rel, n_head], rel_pos [n_kv],
// out [n_kv, n_head]. sink_proj is fp32 logical [n_embd, n_head] in this reference kernel.
cudaError_t attention_bias(const float * q_input, const float * sink_proj,
                           const float * rel_bias, const float * r_conditioned,
                           const int32_t * rel_pos, float * out,
                           int64_t n_embd, int64_t n_rel, int32_t extent,
                           int64_t n_head, int64_t n_kv, cudaStream_t stream);

} // namespace ember::ops::cuda
