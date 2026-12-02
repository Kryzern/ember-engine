// Batched-position exact prefill kernels.
//
// Row means a prompt position in this interface. Every kernel keeps the
// per-position/per-output arithmetic order of the serial deviceexec kernels;
// batching changes only data parallelism and weight reuse.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace ember::prefill::kernels {

struct q8_rows_seg {
    const uint8_t* weights;
    const uint8_t* act;
    float* out;
    int weight_rows;
    int64_t act_stride_bytes;
    int64_t out_stride;
};

cudaError_t copy_rows_f32(const float* src, int64_t src_row_stride,
                          float* dst, int64_t dst_row_stride,
                          int64_t n, int rows, cudaStream_t stream);
cudaError_t broadcast3_rows_f32(const float* src, float* dst, int64_t n, int rows,
                                cudaStream_t stream);
cudaError_t control_apply_rows(const float* cur, const float* message,
                               const float* gain, const float* forget,
                               float* out, int64_t n, cudaStream_t stream);

cudaError_t dequant_embedding_rows_q8_0(const uint8_t* weights, int64_t row_bytes,
                                        const int32_t* token_ids, float* out,
                                        int64_t n_embd, int rows, cudaStream_t stream);
cudaError_t dequant_embedding_rows_q6_k(const uint8_t* weights, int64_t row_bytes,
                                        const int32_t* token_ids, float* out,
                                        int64_t n_embd, int rows, cudaStream_t stream);
cudaError_t rms_norm_rows(const float* x, const float* weight, float* out,
                          int64_t n, int rows, float eps, cudaStream_t stream);
cudaError_t rms_norm3_multiw_rows(const float* x3, const float* w0,
                                  const float* w1, const float* w2,
                                  float* out3, int64_t width, int rows,
                                  float eps, cudaStream_t stream);
cudaError_t rms_norm_dual_rows(const float* x, float* xout,
                               const float* m, float* mout,
                               int64_t width, int branch_count, int rows,
                               float eps, cudaStream_t stream);
cudaError_t quantize_q8_rows(const float* x, int64_t n, int rows, uint8_t* out,
                             cudaStream_t stream);
cudaError_t quantize_q8_pairs_rows(const float* xn, const float* mn, int64_t width,
                                   int branch_count, int rows, uint8_t* out,
                                   cudaStream_t stream);

cudaError_t mix_depth_rows(const float* const* states_host, int n_states,
                           int64_t state_row_stride, const float* query,
                           float* out, int64_t n_embd, int64_t n_queries,
                           int rows, cudaStream_t stream);

// Committing multi-row causal convolution. Each channel thread walks the row
// chain in order and writes the final shifted state back to `past`; this is the
// exact serial recurrence, not a reassociating scan. Specialized to n_conv=4.
cudaError_t conv_state_rows_commit(const float* cur, float* past,
                                   const float* weight, const float* dynamic,
                                   int64_t dynamic_row_stride, int64_t n_heads,
                                   float* out, const float* residual,
                                   float* residual_out, const float* snapshot_src,
                                   float* snapshot_dst, float* final_out,
                                   int64_t channels, int64_t n_conv, int rows,
                                   cudaStream_t stream,
                                   float* past_hist = nullptr, int64_t hist_stride = 0,
                                   int64_t stream_conv_stride = 0);
cudaError_t conv_state_rows_commit_pair(const float* cur0, float* past0,
                                        const float* cur1, float* past1,
                                        const float* weight0, const float* dynamic0,
                                        const float* weight1, const float* dynamic1,
                                        int64_t dynamic_row_stride,
                                        float* out0, float* out1,
                                        int64_t n_heads, int64_t channels,
                                        int64_t n_conv, int rows,
                                        cudaStream_t stream,
                                        float* past_hist0 = nullptr, float* past_hist1 = nullptr,
                                        int64_t hist_stride = 0,
                                        int64_t stream_conv_stride = 0);

cudaError_t attention_conditioning_rows(const float* q, const float* k,
                                        const float* v, const float* r,
                                        const float* q_clip, const float* rel_clip,
                                        float* q_out, float* k_out, float* v_out,
                                        float* r_out, int64_t head_dim,
                                        int64_t n_head, int64_t n_head_kv,
                                        int64_t n_rel, float qk_threshold,
                                        float rel_threshold, float rms_eps,
                                        bool is_global, const int64_t* base_pos,
                                        float log_floor, float log_alpha,
                                        uint8_t* k_state, uint8_t* v_state,
                                        int64_t* pos_state, int64_t ring_capacity,
                                        int rows, cudaStream_t stream,
                                        int64_t stream_kv_stride = 0,
                                        int64_t stream_pos_stride = 0);
cudaError_t attention_bias_table_rows(const float* rel_bias, const float* r,
                                      const float* sinks, float* table,
                                      int64_t n_rel, int32_t extent,
                                      int64_t n_head, const int64_t* base_pos,
                                      int rows, cudaStream_t stream,
                                      bool multi_stream = false);
cudaError_t attention_scan_rows(const float* q, const uint8_t* k_state,
                                const uint8_t* v_state, const float* bias_table,
                                float* scores_scratch, float* out,
                                const float* gate, uint8_t* q8_out,
                                const int64_t* base_pos, bool swa,
                                int64_t ring_capacity, int64_t window,
                                int32_t extent, int64_t head_dim,
                                int64_t n_head, int64_t n_head_kv,
                                int64_t score_stride, int rows,
                                cudaStream_t stream,
                                int64_t stream_kv_stride = 0);

// Weight-row-shared dense q8 GEMM. `rows` is the prompt-position width. The
// weight row is loaded once per warp; each position keeps the serial lane-strided
// integer unit chain and fp32 xor reduction exactly.
cudaError_t gemv_q8_rows(const q8_rows_seg* segs, int nsegs, int64_t row_bytes,
                         int64_t K, bool split_layout, int rows,
                         cudaStream_t stream);
cudaError_t gemv_q6_k_rows(const uint8_t* weights, int64_t row_bytes,
                           const uint8_t* act, int64_t act_stride_bytes,
                           int64_t K, int64_t weight_rows,
                           float* out, int64_t out_stride, int batch,
                           cudaStream_t stream);
cudaError_t gemv_iq4nl_rows(const q8_rows_seg* segs, int nsegs, int64_t row_bytes,
                            int64_t K, int rows, cudaStream_t stream);

cudaError_t router_matvec_rows(const float* weights, const float* x,
                               float* logits, int64_t in, int64_t out,
                               int rows, cudaStream_t stream);
cudaError_t router_topk_rows(const float* logits, const float* selection_bias,
                             int64_t n_expert, int topk, float norm_eps,
                             float weight_scale, int32_t* ids, float* weights,
                             int rows, cudaStream_t stream);

// Builds a device-resident union of routed experts plus a compact list of
// (position,slot) uses per expert. Union order is irrelevant to numerics because
// every output is scattered back to its deterministic router slot.
cudaError_t build_expert_uses(const int32_t* ids, int topk, int rows,
                              int32_t* union_ids, int32_t* union_count,
                              int32_t* use_list, int32_t* use_counts,
                              int max_rows, cudaStream_t stream);
cudaError_t router_topk_and_uses(const float* logits, const float* selection_bias,
                                 int64_t n_expert, int topk, float norm_eps,
                                 float weight_scale, int32_t* ids, float* weights,
                                 int32_t* union_ids, int32_t* union_count,
                                 int32_t* use_list, int32_t* use_counts,
                                 int max_rows, int rows, cudaStream_t stream);

// Union-wide MoE GEMMs. Outputs are scattered to slot-major serving layout:
// gateup/down element [row-position][router-slot][feature]. Weight rows for a
// union expert are read once per chunk regardless of how many positions use them.
cudaError_t gemv_iq3s_gateup_union(const uint8_t* weights, int64_t row_stride,
                                   int64_t rows_per_expert,
                                   const int32_t* union_ids,
                                   const int32_t* union_count,
                                   const int32_t* use_list,
                                   const int32_t* use_counts,
                                   int topk, const uint8_t* aq8,
                                   int64_t act_stride_bytes, int64_t K,
                                   float* gateup_out, int grid_blocks,
                                   cudaStream_t stream);
cudaError_t situ_quantize_q8_slots(const float* gateup, int64_t n_ff,
                                   int slots, int rows, float beta, float lb,
                                   uint8_t* q8_out, cudaStream_t stream);
cudaError_t gemv_iq4nl_down_union(const uint8_t* weights, int64_t row_stride,
                                  int64_t rows_per_expert,
                                  const int32_t* union_ids,
                                  const int32_t* union_count,
                                  const int32_t* use_list,
                                  const int32_t* use_counts,
                                  int topk, const uint8_t* aq8,
                                  int64_t act_stride_bytes, int64_t K,
                                  float* down_out, int grid_blocks,
                                  cudaStream_t stream);
cudaError_t gemv_iq4nl_gateup_union(const uint8_t* weights, int64_t row_stride,
                                    int64_t rows_per_expert,
                                    const int32_t* union_ids,
                                    const int32_t* union_count,
                                    const int32_t* use_list,
                                    const int32_t* use_counts,
                                    int topk, const uint8_t* aq8,
                                    int64_t act_stride_bytes, int64_t K,
                                    float* gateup_out, int grid_blocks,
                                    cudaStream_t stream);
cudaError_t gemv_mxfp4_union(const uint8_t* weights, int64_t row_stride,
                             int64_t rows_per_expert,
                             const int32_t* union_ids,
                             const int32_t* union_count,
                             const int32_t* use_list,
                             const int32_t* use_counts,
                             int topk, const uint8_t* aq8,
                             int64_t act_stride_bytes, int64_t K,
                             bool act_per_slot, float* out, int grid_blocks,
                             cudaStream_t stream);
cudaError_t weighted_expert_sum_rows(const float* experts, const float* router_weights,
                                     float* out, int64_t n_embd, int topk,
                                     int rows, cudaStream_t stream);

cudaError_t checksum_f32_exact(const float* x, int64_t n, uint64_t* out, cudaStream_t stream);
cudaError_t add_position(int64_t* pos, int64_t delta, cudaStream_t stream);
cudaError_t shape_output_logits_row(const float* padded, float* out,
                                    int64_t n_vocab_unpadded, float cap,
                                    cudaStream_t stream);
cudaError_t argmax_low_index_row(const float* x, int32_t* out,
                                 int64_t n, cudaStream_t stream);
cudaError_t argmax_batched_rows(const float* padded, int64_t row_stride,
                                int64_t n_unpadded, int rows, int32_t* out,
                                cudaStream_t stream);
// GPU stochastic sampler + exact speculative rejection sampling over softcapped FP32 logits.
// Rows r < rows - 1 evaluate draft_tokens[r]. When sparse draft distributions are supplied,
// acceptance uses min(1, p(x)/q(x)) and rejection samples norm(max(0, p-q)); without them
// the exact deterministic-draft fallback decomposes p into draft-vs-rest. The final row is
// the bonus token and samples the full target distribution.
cudaError_t sample_spec_logits_rows(const float* logits, int64_t row_stride,
                                    int64_t n_unpadded, int rows, float softcap,
                                    const int32_t* draft_tokens,
                                    const int32_t* draft_q_ids, const float* draft_q_probs,
                                    int q_width, float temperature,
                                    float min_p, uint64_t seed, int32_t* out_tokens,
                                    cudaStream_t stream);

} // namespace ember::prefill::kernels
