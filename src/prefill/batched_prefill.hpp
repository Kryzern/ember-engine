// Batched-position exact prefill engine for Inkling2.
// Internal E47 lane interface; not the public Ember ABI.
#pragma once

#include "../serving/exec_snapshot/src/model/gguf.h"
#include "../serving/exec_snapshot/src/model/inkling2.h"
#include "../serving/exec_snapshot/src/deviceexec/device_exec.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::prefill {

struct batch_options {
    uint64_t max_context = 4096;
    int width = 64;                    // maximum positions per chunk: 32, 64 or 128
    bool verbose_loading = false;
    int moe_grid_blocks = 256;         // persistent-warp grid for union expert GEMMs
    bool debug_visit_checksums = false;

    // Serving integration: borrow the decode engine's already-repacked weight arena and
    // persistent sequence state instead of owning a second copy. The pointed-to memory is
    // owned by ember::deviceexec::gpu_engine and must outlive this engine. Weight bytes are
    // immutable in both executors; state memory follows the exact append-only layout in
    // state_handoff.h, so writing through the shared view is the zero-copy prefill->decode
    // handoff. Host bookkeeping remains per-engine and is synchronized explicitly.
    bool use_shared_weights = false;
    std::vector<deviceexec::weight_tensor_view> shared_weight_tensors;
    bool use_shared_state = false;
    deviceexec::state_view shared_state;
    // Speculative verification mode: allocates per-row conv history and multi-row
    // output logits so verify_spec(tokens, M) can evaluate up to 8 rows in one pass
    // and roll back conv/position state in O(1) on partial acceptance.
    bool spec_mode = false;
    int max_spec_rows = 8;
    // Multi-stream independent batched decode mode (num_streams > 1).
    // Allocates `num_streams` independent KV + conv states so `step_streams` can
    // decode `num_streams` concurrent sequences in lockstep sharing MoE weights.
    int num_streams = 1;
};

struct batch_memory_report {
    uint64_t weight_bytes = 0;
    uint64_t shared_weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t kv_position_bytes = 0;
    uint64_t conv_bytes = 0;
    uint64_t activation_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t total_device_bytes = 0;
    uint64_t free_bytes_before_weights = 0;
    uint64_t total_bytes_device = 0;
};

struct chunk_times {
    std::vector<float> chunk_ms;
    double total_ms = 0.0;
};

struct batch_prefill_result {
    int64_t first_position = 0;
    int64_t positions = 0;
    uint32_t seed_token = 0;
    chunk_times times;
    uint64_t conv_state_checksum = 0;
    uint64_t kv_state_checksum = 0;
    uint64_t logits_checksum = 0;
    std::vector<uint64_t> visit_row_checksums; // debug: [position-row][visit]
};

// Independent exact executor used to validate and benchmark chunked prefill.
// State layout and state-transition semantics mirror deviceexec::gpu_engine:
// fp32 KV/conv state, SWA rings, append-only global arenas, device position.
class batched_engine {
  public:
    batched_engine(const inkling2::logical_model& model,
                   const gguf::file& file,
                   const gguf::source& src,
                   batch_options opt = {});
    ~batched_engine();

    batched_engine(const batched_engine&) = delete;
    batched_engine& operator=(const batched_engine&) = delete;

    // Feeds tokens in chunks of at most options.width. Only the final position's
    // output tail runs; its argmax is the generation seed. If collect_checksums,
    // the result includes the same state/logical FNV channels as the serial path.
    batch_prefill_result prefill(const uint32_t* tokens, size_t n,
                                 bool collect_checksums = false,
                                 bool collect_times = true);
    batch_prefill_result prefill_with_taps(const uint32_t* tokens, size_t n,
                                           float* out_taps4_tail, int tail_n,
                                           float temperature = 0.0f, float min_p = 0.0f,
                                           uint64_t seed = 0, bool collect_times = true);
    batch_prefill_result prefill_embeddings_with_taps(const float* host_embd, size_t n,
                                                      float* out_taps4_tail, int tail_n,
                                                      float temperature = 0.0f, float min_p = 0.0f,
                                                      uint64_t seed = 0, bool collect_times = true);

    const batch_memory_report& memory() const;
    std::string build_summary() const;
    int64_t position() const;

    // Host-only position mirror used when state is shared with decode. The device position
    // cell itself is authoritative and is not written here; serving sets this mirror to the
    // number of committed tokens before each continuation prefill.
    void set_position(int64_t position);

    // Speculative verification API (requires opt.spec_mode == true):
    // Evaluates `M` tokens (1 <= M <= max_spec_rows) starting at current position,
    // writes per-row greedy argmax tokens to `out_argmax[0..M-1]`, and optionally
    // copies the 4 tapped hidden states ([5, 23, 41, 48]) into `out_taps4_dev`
    // (device layout [4][M][2304] fp32). Advances conv_state and d_pos by M; call
    // rollback_spec(accepted_rows, start_pos) if accepted_rows < M.
    void verify_spec(const uint32_t* tokens, int M, uint32_t* out_argmax,
                     float* out_taps4_dev = nullptr, double* out_device_ms = nullptr,
                     float temperature = 0.0f, float min_p = 0.0f, uint64_t seed = 0,
                     const uint32_t* draft_q_ids = nullptr, const float* draft_q_probs = nullptr,
                     int draft_q_width = 0);
    void rollback_spec(int accepted_rows, int64_t start_pos);
    const float* spec_taps4_device() const;

    // Multi-stream batched decode API (requires opt.num_streams > 1):
    // Evaluates 1 token per stream across all `opt.num_streams` independent sequences
    // in a single CUDA-graphed forward pass, returning per-stream greedy argmax tokens.
    void step_streams(const uint32_t* in_tokens, uint32_t* out_argmax,
                      double* out_device_ms = nullptr);
    // Pure device-resident feedback step: feeds previous step's argmax back as input
    // for all `num_streams` streams with zero host upload (for high-throughput decode).
    void step_streams_feedback(uint32_t* out_argmax, double* out_device_ms = nullptr);

    // Zero-copy accessors for DSpark drafter (shares target embedding & LM head).
    const uint8_t* weight_ptr(const std::string& name, int64_t* row_bytes_out = nullptr,
                              bool* q8_split_out = nullptr, bool* is_q6k_out = nullptr) const;
    void* cuda_stream() const;
    void* scratch_arena() const;
    size_t scratch_arena_bytes() const;

    // Validation channels, computed with the same host algorithms as deviceexec.
    uint64_t conv_checksum_host() const;
    uint64_t kv_checksum_host() const;
    uint64_t final_logits_checksum_host();
    uint32_t final_argmax_host();

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace ember::prefill
