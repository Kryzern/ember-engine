// Device-side small kernels used by the E26 correctness-first vertical slice.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace ember::deviceexec::kernels {

cudaError_t copy_f32(const float* src, float* dst, int64_t n, cudaStream_t stream);
cudaError_t broadcast3_f32(const float* src, float* dst, int64_t n, cudaStream_t stream);
cudaError_t copy_bytes(const uint8_t* src, uint8_t* dst, int64_t n, cudaStream_t stream);
cudaError_t checksum_f32(const float* x, int64_t n, uint64_t* out, cudaStream_t stream);
cudaError_t dequant_embedding_row_q8_0(const uint8_t* weights, int64_t row_bytes,
                                       const int32_t* token_id, float* out, int64_t n_embd,
                                       cudaStream_t stream);
cudaError_t dequant_embedding_row_q6_k(const uint8_t* weights, int64_t row_bytes,
                                       const int32_t* token_id, float* out, int64_t n_embd,
                                       cudaStream_t stream);
cudaError_t embedding_row_q8_rms(const uint8_t* weights, int64_t row_bytes,
                                 const int32_t* token_id, const float* norm_weight,
                                 float* out, int64_t n_embd, float eps, cudaStream_t stream);
cudaError_t control_apply(const float* cur, const float* message, const float* gain,
                          const float* forget, float* out, int64_t n, cudaStream_t stream);
// Single-token causal convolution fused with its destructive state roll. One
// thread owns one channel's state slice, so no grid sync or snapshot copy is
// needed; per-element arithmetic matches convolve_causal + conv_state_update.
cudaError_t conv_state_fused(const float* cur, float* past, const float* weight,
                             const float* dynamic, int64_t n_heads, float* out,
                             const float* residual, float* residual_out,
                             int64_t channels, int64_t n_conv, cudaStream_t stream);
// Batched form for two independent same-shape convolution regions (K and V).
// Side 0 and side 1 each keep the exact per-channel arithmetic of conv_state_fused.
cudaError_t conv_state_fused_pair(const float* cur0, float* past0, const float* weight0,
                                  const float* dynamic0, float* out0,
                                  const float* cur1, float* past1, const float* weight1,
                                  const float* dynamic1, float* out1,
                                  int64_t n_heads, int64_t channels, int64_t n_conv,
                                  cudaStream_t stream);
// Three-column rms-norm with per-column inputs and weights; outputs are written
// as one contiguous triple out + col*rows. Bitwise identical per column to the
// glue rms_norm_columns kernel.
cudaError_t rms_norm3_multiw(const float* x0, const float* x1, const float* x2,
                             const float* w0, const float* w1, const float* w2,
                             float* out, int64_t rows, float eps, cudaStream_t stream);
// Batched two-source q8_1 quantization: per branch the logical input is
// [xn + branch*rows .. +rows) concatenated with the matching mn slice.
// Bitwise identical to quantizing contiguous concatenations per branch.
cudaError_t rms_quantize_q8_multi(const float* x0, const float* x1, const float* x2,
                                  const float* w0, const float* w1, const float* w2,
                                  float* norm_out, int64_t rows, int cols, float eps,
                                  uint8_t* out, cudaStream_t stream);
cudaError_t quantize_q8_1_pairs(const float* xn, const float* mn, int64_t rows, int nbranch,
                                uint8_t* out, cudaStream_t stream);
// Batched unweighted RMS norm over two independent same-width sources. Each
// block reproduces one rms_norm_columns column exactly; batching only removes
// serialization between independent columns.
cudaError_t rms_norm_dual(const float* x, float* xout, const float* m, float* mout,
                          int64_t rows, int cols, float eps, cudaStream_t stream);
// E48 fused dual-RMS + q8_1 pair quantization. Bitwise identical to
// rms_norm_dual followed by quantize_q8_1_pairs over the same inputs; the dead
// fp32 normed outputs are not written. Saves one launch per controller batch.
cudaError_t rms_norm_dual_quantize_pairs(const float* x, const float* m, int64_t rows, int cols,
                                         float eps, uint8_t* out, cudaStream_t stream);
// Same per-element/state arithmetic as glue mix_depth. Output-independent score
// scalars are recomputed bit-identically in each output slice so independent
// element writes can use more than one block per query.
cudaError_t mix_depth_sliced(const float* const* states_host, int n_states,
                             const float* query, float* out, int64_t n_embd,
                             int64_t n_queries, int64_t rows, cudaStream_t stream);
cudaError_t f32_matvec(const float* weights, const float* x, float* y,
                       int64_t in, int64_t out, cudaStream_t stream);
cudaError_t append_kv_f32(const float* k, const float* v, float* k_state, float* v_state,
                          int64_t* pos_state, const int64_t* pos_ctrl, int64_t kv_rows,
                          int64_t capacity, cudaStream_t stream);
cudaError_t attention_bias_table(const float* rel_bias, const float* r, const float* sinks,
                                 float* table, int64_t n_rel, int32_t extent, int64_t n_head,
                                 const int64_t* pos_ctrl, cudaStream_t stream);
cudaError_t exact_attention_scan(const float* q, const uint8_t* k_state, const uint8_t* v_state,
                                 const float* bias_table, float* scores_scratch, float* out,
                                 const float* gate, uint8_t* q8_out,
                                 const int64_t* pos_ctrl, bool swa, int64_t ring_capacity,
                                 int64_t window, int32_t extent, int64_t head_dim,
                                 int64_t n_head, int64_t n_head_kv, int64_t score_stride,
                                 cudaStream_t stream);
// Same mathematics as the E13 conditioning kernel, with tau computed from the
// device-resident position so CUDA graph replay does not bake positions into
// launch parameters.
cudaError_t attention_conditioning_pos(const float* q, const float* k, const float* v,
                                       const float* r, const float* q_clip,
                                       const float* rel_clip, float* q_out, float* k_out,
                                       float* v_out, float* r_out, int64_t head_dim,
                                       int64_t n_head, int64_t n_head_kv, int64_t n_rel,
                                       float qk_threshold, float rel_threshold,
                                       float rms_eps, bool is_global,
                                       const int64_t* pos, float log_floor, float log_alpha,
                                       uint8_t* k_state, uint8_t* v_state, int64_t* pos_state,
                                       int64_t ring_capacity, cudaStream_t stream);
cudaError_t expert_sum_conv_state_fused(const float* experts, const float* expert_weights, int k,
                                        float* past, const float* weight,
                                        const float* residual, float* residual_out,
                                        int64_t channels, int64_t n_conv, cudaStream_t stream);
cudaError_t situ_batched(const float* gate_up, float* act, int64_t n_ff, int slots,
                         float beta, float lb, cudaStream_t stream);
// Producer+quantization fusions. These keep quantize_q8_1's warp-per-32-block
// mapping exactly; the fp32 producer value is computed with the same operation
// sequence as the unfused elementwise kernel and is not otherwise consumed.
cudaError_t sigmoid_gate_mul_quantize_q8(const float* a, const float* gate_logits,
                                         int64_t n, uint8_t* q8_out, cudaStream_t stream);
cudaError_t situ_quantize_q8_batched(const float* gate_up, int64_t n_ff, int slots,
                                     float beta, float lb, uint8_t* q8_out,
                                     cudaStream_t stream);
// Same router selection arithmetic and lower-id tie semantics as
// router_sigmoid_topk, with the eight selection scans kept in warp zero to
// avoid eight block-wide reduction/synchronization rounds.
cudaError_t router_sigmoid_topk_warp(const float* logits, const float* selection_bias,
                                     int64_t n_expert, int topk, float norm_eps,
                                     float weight_scale, int32_t* ids, float* weights,
                                     cudaStream_t stream);
// Router matvec plus top-k in one kernel. The matvec keeps f32_matvec_kernel's
// block-per-row fp64 reduction shape exactly; after all row blocks complete, the
// final block executes the same warp selection arithmetic as router_sigmoid_topk_warp.
cudaError_t router_matvec_sigmoid_topk_fused(const float* weights, const float* x,
                                             const float* norm_weight, float rms_eps,
                                             const float* selection_bias, float* logits,
                                             int64_t in, int64_t out, int topk,
                                             float norm_eps, float weight_scale,
                                             int32_t* ids, float* weights_out,
                                             uint8_t* q8_x, uint32_t* completion,
                                             cudaStream_t stream);
cudaError_t increment_position(int64_t* pos, cudaStream_t stream);
cudaError_t shape_argmax_increment(const float* padded, float* logits, int32_t* out, int64_t n,
                                   float cap, int64_t* pos, cudaStream_t stream);

// Fused multi-segment Q8_0 GEMV: one launch covering several independent
// projections that share input length K and row_bytes. Per-row arithmetic is
// bitwise identical to the E15 prototype kernel. Every segment row count must
// be a multiple of 8 (the kernel's rows-per-block) and every weight/activation
// base must be 4-byte aligned.
struct q8fuse_host_seg {
    const uint8_t* weights;
    const uint8_t* act;
    float* out;
    int rows;
};
cudaError_t gemv_q8_0_fused(const q8fuse_host_seg* segs, int nsegs, int64_t row_bytes,
                            int64_t K, bool split_layout, cudaStream_t stream);
cudaError_t gemv_q6_k(const uint8_t* weights, int64_t row_bytes,
                      const uint8_t* aq8, int64_t K, int64_t rows, float* out,
                      cudaStream_t stream);
// Single q8 projection whose row epilogue is the exact per-channel causal
// convolution state update normally run as conv_state_fused. The projection
// row value is the convolution current element; arithmetic order is unchanged.
cudaError_t gemv_q8_0_conv_post(const uint8_t* weights, int64_t row_bytes,
                                const uint8_t* aq8, int64_t K, int64_t rows,
                                const float* conv_weight, float* past,
                                float* conv_out, const float* residual, float* residual_out,
                                const float* snapshot_src, float* snapshot_dst, float* final_out,
                                int64_t n_conv, bool split_layout, cudaStream_t stream);

// Fixed-grid MoE grouped GEMVs. Each blockIdx.y is one router-selected slot;
// the expert row base is read from device memory at execution time, making the
// node capture/replay safe when expert IDs change across tokens.
cudaError_t gemv_iq3_s_selected(const uint8_t* weights, int64_t row_bytes,
                                int64_t rows_per_expert, const int32_t* expert_ids,
                                int slots, const uint8_t* aq8, int64_t K, float* out,
                                cudaStream_t stream);
cudaError_t gemv_iq4_nl_selected(const uint8_t* weights, int64_t row_bytes,
                                 int64_t rows_per_expert, const int32_t* expert_ids,
                                 int slots, const uint8_t* aq8, int64_t K, float* out,
                                 cudaStream_t stream);
cudaError_t gemv_iq4_nl_gateup_selected(const uint8_t* weights, int64_t row_bytes,
                                        int64_t rows_per_expert, const int32_t* expert_ids,
                                        int slots, const uint8_t* aq8, int64_t K, float* out,
                                        cudaStream_t stream);
cudaError_t gemv_mxfp4_selected(const uint8_t* weights, int64_t row_bytes,
                                int64_t rows_per_expert, const int32_t* expert_ids,
                                int slots, const uint8_t* aq8, int64_t K, bool act_per_slot,
                                float* out, cudaStream_t stream);

} // namespace ember::deviceexec::kernels

namespace ember::deviceexec::kernels {

// Host launch wrappers around E15's unmodified GGUF-native exact kernels. The
// wrappers live in the same CUDA translation unit as the kernel definitions to
// avoid cross-TU kernel-stub linkage problems.
cudaError_t quantize_q8_1(const float* x, int64_t n, uint8_t* out, cudaStream_t stream);
cudaError_t gemv_q8_0_exact(const uint8_t* weights, int64_t row_bytes,
                            const uint8_t* aq8, int64_t K, float* y, int64_t rows,
                            cudaStream_t stream);
int64_t gemv_q8_0_shared_bytes(int64_t row_bytes, int64_t K);

} // namespace ember::deviceexec::kernels
