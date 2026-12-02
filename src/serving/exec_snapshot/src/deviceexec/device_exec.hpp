// First-device-token vertical slice for Inkling2 GGUF decode.
// Internal lane interface; not the public Ember ABI.
#pragma once

#include "../model/gguf.h"
#include "../model/inkling2.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::deviceexec {

struct options {
    // fp32 exact-value KV/convolution correctness state. Global KV capacity is
    // max_context positions per global visit; SWA rings always use the model window.
    uint64_t max_context = 4096;
    bool use_graph = false;
    bool collect_visit_checksums = false;
    bool collect_state_checksums = true;
    bool verbose_loading = false;
};

struct memory_report {
    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t kv_position_bytes = 0;
    uint64_t conv_bytes = 0;
    uint64_t activation_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t total_device_bytes = 0;
    uint64_t free_bytes_before_weights = 0;
    uint64_t total_bytes_device = 0;
};

struct step_result {
    int64_t position = 0;
    uint32_t input_token = 0;
    uint32_t next_token = 0;
    std::vector<float> logits; // unpadded vocabulary, after softcap/crop
    uint64_t logits_checksum = 0;
    uint64_t conv_state_checksum = 0;
    uint64_t kv_state_checksum = 0;
    uint64_t weight_reads = 0;
    uint64_t weight_bytes = 0;
    uint64_t weight_checksum = 0;
    std::vector<uint64_t> visit_cur_checksums;
    double device_ms = 0.0;
    bool graph_replay = false;
};

// E46 production fast-path result: everything the serving loop actually needs per step.
// No logits vector, no checksums — those are validation channels, not production data.
struct fast_step_result {
    int64_t position = 0;
    uint32_t next_token = 0;
    double device_ms = 0.0;
};

// Validation-only final-state readback. These checksums are host-computed copies of the
// persistent conv/KV state, final logits, and token cell; they do not affect device execution.
struct state_checksum_report {
    uint64_t conv = 0;
    uint64_t kv = 0;
    uint64_t logits = 0;
    uint32_t token = 0;
};

// Host synchronization policy for the fast path. The device execution is identical either
// way; this selects how the host learns that the in-stream token readback has landed.
enum class fast_sync_mode : uint8_t {
    spin_poll = 0,  // spin on the pinned readback slot (lowest latency, burns one core in bursts)
    stream_sync = 1 // cudaStreamSynchronize (blocking-sync latency class, no spin)
};

// Borrowed-device-memory views used by the serving-owned batched-prefill engine.
// The gpu_engine retains ownership of every pointer; consumers must not free them and
// must not outlive the exporting engine. These are internal serving integration types,
// not public ABI types.
struct weight_tensor_view {
    std::string name;
    const gguf::tensor_info* info = nullptr;
    uint8_t* ptr = nullptr;
    uint64_t device_bytes = 0;
    bool planar_moe = false;
    bool q8_split = false;
};

struct weight_table_view {
    uint8_t* arena = nullptr;
    uint64_t arena_bytes = 0;
    std::vector<weight_tensor_view> tensors;
};

struct state_view {
    float* conv_state = nullptr;
    uint8_t* kv_k = nullptr;
    uint8_t* kv_v = nullptr;
    int64_t* kv_pos = nullptr;
    int32_t* d_token = nullptr;
    int64_t* d_pos = nullptr;
    uint64_t conv_slot_stride = 0;
    uint64_t conv_total_floats = 0;
    uint64_t kv_total_values_each = 0;
    uint64_t kv_total_positions = 0;
};

uint64_t fnv1a64_bytes(const void* data, uint64_t len, uint64_t seed = 1469598103934665603ull);
uint64_t fnv1a64_floats(const float* data, uint64_t count, uint64_t seed = 1469598103934665603ull);
uint64_t checksum_mix(uint64_t x);

class gpu_engine {
  public:
    gpu_engine(const inkling2::logical_model& model,
               const gguf::file& file,
               const gguf::source& src,
               options opt = {});
    ~gpu_engine();

    gpu_engine(const gpu_engine&) = delete;
    gpu_engine& operator=(const gpu_engine&) = delete;

    // Executes one decode step. The token is uploaded into the device-resident
    // input cell, then either the eager command sequence or the captured CUDA
    // graph is launched. The call synchronizes before returning logits/state.
    step_result step(uint32_t token);

    // ---- E46 production fast path -------------------------------------------------
    // These variants execute exactly the same device work as step() — the captured
    // graph (or eager sequence) is byte-identical, and the input token bytes placed
    // in d_token are the same ones the validation path uploads. Only host-side
    // synchronization and readback policy differ: no logits copy, no host FNV, no
    // state checksums, and the next-token id returns through pinned memory. Because
    // the checksum/readback never influenced device execution, fast-path output is
    // bitwise the same trajectory; the serving lane validates token-stream equality
    // against the classic path on every build.
    //
    // step_fast: explicit token upload (same semantics as step() minus validation).
    // step_feedback: no upload at all — the input is whatever the previous step's
    //   on-device argmax left in d_token, which in a greedy loop is exactly the
    //   correct next input. This is the device-resident feedback form of greedy
    //   decode: the host never transports token ids in the decode loop.
    fast_step_result step_fast(uint32_t token);
    fast_step_result step_feedback();

    // Pipelined exact prefill: feeds n tokens back-to-back with no per-step host
    // synchronization. Tokens are staged to a device array in one copy, then each
    // step's 4-byte feed is an in-stream device-to-device copy ordered before that
    // step's graph launch, so the device never waits on the host between steps.
    // One synchronization at the end returns the final step's output token (the
    // generation seed). Per-step device-boundary times are written to
    // per_step_device_ms when non-null (boundary events include the inter-step
    // feed copies; unlike the validation bracket they therefore measure true
    // pipelined device occupancy per step).
    fast_step_result prefill_batch(const uint32_t* tokens, size_t n,
                                   std::vector<float>* per_step_device_ms = nullptr,
                                   bool skip_dead_tail = true);

    // Sync policy for the fast path; spin_poll is the default. Pure host behavior.
    void set_fast_sync_mode(fast_sync_mode m);

    // Borrowed weight/state views for the batched prefill engine. Exporting is host-only
    // metadata access; device memory ownership and mutability rules are unchanged.
    weight_table_view export_weight_table() const;
    state_view export_state_view() const;

    // Host position bookkeeping. A shared-state external prefill executor advances the
    // same device position cell; adopt_external_position makes the decode engine's host
    // mirror exactly match that committed external work. It performs no device operation.
    int64_t position() const;
    void adopt_external_position(int64_t position);
    // [hybrid] device pointer to the last decode step's 4 x E drafter taps (layout [slot][E]).
    const float* decode_taps() const;
    void restore_position(int64_t position);

    // Validation-only final-state checksum channel (expensive host readback; never used in
    // production measurement runs).
    state_checksum_report state_checksums_host() const;

    const memory_report& memory() const;
    uint64_t logical_weight_bytes_per_step() const;
    uint64_t logical_weight_reads_per_step() const;
    bool graph_active() const;
    std::string build_summary() const;

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace ember::deviceexec
