// ember::serving — the end-to-end serving driver core.
//
// This is the glue the overnight war is missing: text prompt -> token ids -> device executor
// -> detokenized output. It owns the GGUF artifact handles, the wave-1 tokenizer/template, and
// the deviceexec gpu_engine (invoked as a library — the frozen exec_snapshot copy of the
// committed bitwise-validated baseline, because the live tree is concurrently edited).
//
// Correctness contract of the generation state machine:
//
//   * Decode is single-token-step. Production prefill is E47's exact chunked row executor;
//     it writes the decode engine's shared KV/convolution/position state directly and is
//     bitwise-equivalent to sequential feeding. A serial pipelined-prefill fallback remains
//     available for A/B attribution.
//   * Autoregressive convention (mirrors apps/ember-gpu): feeding the last prompt token at
//     position n-1 produces the first generated candidate; each generated token is fed back
//     at the next position unless the consumer halts on it. A token the consumer halts on is
//     never fed, so it forms a one-token "unfed tail" that a continuation must feed first.
//   * The executor has no cache reset/rollback (E26 known gap). The only correct reset is
//     reconstructing the gpu_engine. Continuation is exact because the token stream is
//     append-only by construction and never re-rendered from text.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Model/GGUF types are included exclusively through the exec_snapshot mirror so no
// translation unit ever sees both the live and the snapshot copy of the same header
// (they are byte-identical content, but #pragma once is per-file).
#include "exec_snapshot/src/model/gguf.h"
#include "exec_snapshot/src/model/inkling2.h"
#include "../text/jinja.hpp"
#include "../text/tokenizer.hpp"

#include "exec_snapshot/src/deviceexec/device_exec.hpp"
#include "../prefill/batched_prefill.hpp"
#include "../spec/dspark.hpp"
#include "../vision/inkling2_vision.hpp"

namespace ember::serving {

// One fed-token record: input at `position` produced output `next_token`.
// `feed_wall_ms` is the host wall-clock of the whole gpu_engine.step() call (device work +
// synchronization + the unconditional logits readback + host FNV); `device_ms` is the
// executor's CUDA-event bracket. Their difference is the per-step host overhead this lane
// is charged to measure honestly.
struct StepRecord {
    int64_t position = 0;
    uint32_t input_token = 0;
    uint32_t next_token = 0;
    uint64_t logits_fnv = 0;
    uint64_t conv_fnv = 0;
    uint64_t kv_fnv = 0;
    double device_ms = 0.0;
    double feed_wall_ms = 0.0;
};

struct GenerationResult {
    // Generated tokens in order, including the final token generation halted on.
    // tokens[0] is the seed (output of the last prefill feed).
    std::vector<uint32_t> tokens;
    // Feed records for tokens[0 .. size-2]; the halting token is never fed.
    std::vector<StepRecord> steps;
    bool halted_by_consumer = false;  // false means the token budget ended generation
    double wall_ms = 0.0;             // whole generate_greedy call
    double device_ms_sum = 0.0;
    double feed_wall_ms_sum = 0.0;
    double callback_wall_ms_sum = 0.0;
};

class ServeEngine {
  public:
    struct Options {
        uint64_t max_context = 4096;
        bool use_graph = true;
        bool verbose_loading = false;
        // Validation mode feeds through the classic executor step(): full logits
        // readback + host FNV per step (~1 ms/token of pure validation cost).
        // Production mode (default) uses the E46 fast path: identical device
        // execution, but no logits copy/checksum, pinned-memory token readback,
        // device-resident greedy feedback, and pipelined prefill. Token-stream
        // equality between the modes is validated on every build (see report).
        bool validation_mode = false;
        // fast-path host synchronization: spin on pinned memory (default) vs
        // cudaStreamSynchronize. Pure host behavior, no numerics impact.
        bool fast_sync_stream = false;
        // pipelined prefill drops the dead output-head tail for unobserved positions.
        // State-bitwise either way; the flag exists for A/B attribution only.
        bool prefill_skip_dead_tail = true;
        // Production prefill uses E47's exact chunked row-batched executor through a
        // zero-copy shared-state handoff into the decode engine. Disable only for
        // serial-prefill A/B attribution. Validation mode always uses the classic serial
        // channel regardless of this flag because its per-step logits are the oracle.
        bool batched_prefill = true;
        int prefill_width = 256;  // 32, 64, 128, 256 or 512 positions per exact chunk
        // Validation-only composition: use batched prefill, collect its final state/logits
        // checksums, then decode through the classic step() channel so every generated-step
        // logits FNV remains observable. Never enable in production measurement runs.
        bool validate_batched_handoff = false;
        // Validation-only: collect final prefill conv/KV/logits checksums once per prefill.
        // This is used for serial-vs-batched state equality evidence and never in timing runs.
        bool prefill_state_check = false;
        // Optional DSpark parallel speculative drafter GGUF path (production mode only).
        std::string draft_model_path;
        int draft_k = 4;
        // Optional Inkling2V vision projector GGUF path (0 MiB VRAM, host-mapped CUDA).
        std::string mmproj_path;
    };

    ServeEngine();
    ~ServeEngine();

    ServeEngine(const ServeEngine&) = delete;
    ServeEngine& operator=(const ServeEngine&) = delete;

    // Host-side artifact load: GGUF parse, Inkling2 extraction, tokenizer and template
    // construction. Fast relative to start(); no CUDA work.
    void open(const std::string& model_path, Options opt);

    // Constructs the device engine: weight upload + state allocation + graph capture.
    // Any previous token stream is discarded — this is the only correct state reset.
    void start();

    // Destroys and reconstructs the device engine. The token stream resets to empty.
    void reset();

    bool started() const { return engine_ != nullptr; }

    // Feeds one token through the executor; appends to the stream. Wall time measured
    // around the library call. Throws std::runtime_error on executor failure.
    StepRecord feed(uint32_t token);

    // Exact serial prefill: feeds ids in order, returning per-step records. The final
    // record's next_token is the first generated candidate. Empty input is an error:
    // the autoregressive seed would be undefined.
    std::vector<StepRecord> prefill(const std::vector<int32_t>& ids,
                                    float temperature = 0.0f, float min_p = 0.0f,
                                    uint64_t rng_seed = 0);
    std::vector<StepRecord> prefill_multimodal(const std::vector<int32_t>& ids,
                                               const std::vector<std::string>& image_urls,
                                               float temperature = 0.0f, float min_p = 0.0f,
                                               uint64_t rng_seed = 0);
    bool vision_active() const { return vision_ != nullptr; }

    // Greedy generation feedback loop. `seed` is the first candidate (the next_token of the
    // last prefill/feed step). For each generated token in order the consumer is invoked
    // BEFORE the token is fed back; the consumer returning false halts generation and the
    // halting token is never fed (it becomes the continuation's unfed tail). At most
    // max_tokens tokens are produced.
    GenerationResult generate_greedy(uint32_t seed, int max_tokens,
                                     const std::function<bool(uint32_t)>& consumer,
                                     float temperature = 0.0f, float min_p = 0.0f,
                                     uint64_t rng_seed = 0);

    // Every token fed since the last start/reset, in order. stream().size() == position.
    const std::vector<uint32_t>& stream() const { return fed_; }

    // The next_token output of the most recent feed, valid when stream() is non-empty:
    // the model's prediction for the position right after the fed stream. This is the seed
    // that makes exact re-use of an identical fully-fed prompt possible without a reset.
    uint32_t last_output() const { return last_output_; }
    bool has_output() const { return has_output_; }

    // Longest-common-prefix length of `ids` against the fed stream (text-only; stops before any fed image).
    size_t stream_lcp(const std::vector<int32_t>& ids) const;

    // Checks whether the current fed stream (including any committed image spans) is an exact
    // prefix of the multimodal prompt `(ids, image_urls)`. Uses 64-bit FNV-1a hashes of image URLs
    // (zero image decoding/CUDA work). On match, sets `out_prompt_idx` and `out_img_idx` to the
    // start of the unfed suffix and returns true.
    bool match_multimodal_prefix(const std::vector<int32_t>& ids,
                                 const std::vector<std::string>& image_urls,
                                 size_t& out_prompt_idx,
                                 size_t& out_img_idx) const;
    bool has_fed_images() const { return !fed_images_.empty(); }

    // Zero-VRAM host-RAM multi-checkpoint prefix ring (saves conv_state + SWA KV slots;
    // global KV slots are append-only and remain intact for rollback).
    void save_prefix_checkpoint();
    bool can_restore_checkpoint(const std::vector<int32_t>& ids) const;
    size_t restore_prefix_checkpoint(const std::vector<int32_t>& ids);
    size_t latest_checkpoint_pos() const;

    const ember::text::ITokenizer& tokenizer() const { return *tokenizer_; }
    const ember::text::JinjaTemplate& chat_template() const { return template_; }
    bool has_chat_template() const { return !template_.empty(); }

    const ember::inkling2::logical_model& model() const { return logical_; }
    const Options& options() const { return opt_; }

    // lifecycle measurements (host wall clock)
    double artifact_load_ms() const { return artifact_load_ms_; }
    double tokenizer_build_ms() const { return tokenizer_build_ms_; }
    double last_engine_construct_ms() const { return engine_construct_ms_; }
    int engine_construct_count() const { return engine_construct_count_; }

    // device memory report of the live engine (zeros before start)
    ember::deviceexec::memory_report device_memory() const;
    // Incremental memory owned by the batched prefill engine. Weights and persistent
    // sequence state are borrowed from the decode engine and therefore intentionally
    // absent from total_device_bytes.
    ember::prefill::batch_memory_report batched_prefill_memory() const;
    bool batched_prefill_active() const { return prefill_engine_ != nullptr; }
    bool dspark_active() const { return drafter_ != nullptr; }
    uint64_t dspark_device_bytes() const { return drafter_ ? drafter_->device_bytes() : 0; }

  private:
    Options opt_;
    std::string model_path_;

    std::unique_ptr<ember::gguf::file_source> src_;
    std::unique_ptr<ember::gguf::file> gf_;
    ember::inkling2::logical_model logical_;
    bool has_model_ = false;

    std::unique_ptr<ember::text::ITokenizer> tokenizer_;
    ember::text::JinjaTemplate template_;

    std::unique_ptr<ember::deviceexec::gpu_engine> engine_;
    // Declared after engine_ so automatic destruction tears the borrower down before the
    // owner; start()/reset() also reset it explicitly. It shares, never owns, decode state.
    std::unique_ptr<ember::prefill::batched_engine> prefill_engine_;
    std::unique_ptr<ember::spec::dspark_drafter> drafter_;
    std::unique_ptr<ember::vision::Inkling2Vision> vision_;
    float* d_taps4_ = nullptr;
    std::vector<uint32_t> fed_;
    struct FedImageSpan {
        size_t start_pos = 0;
        size_t n_tokens = 0;
        uint64_t url_hash = 0;
    };
    std::vector<FedImageSpan> fed_images_;
    uint32_t last_output_ = 0;
    bool has_output_ = false;

    // Host-RAM multi-checkpoint prefix ring (up to 8 checkpoints, conv_state + SWA KV only; 0 VRAM).
    struct SwaSlotSnap {
        uint64_t elem_offset = 0;
        uint64_t elem_count = 0;
        uint64_t pos_offset = 0;
        uint64_t pos_count = 0;
        std::vector<uint8_t> k;
        std::vector<uint8_t> v;
        std::vector<int64_t> pos;
    };
    struct PrefixCheckpoint {
        std::vector<uint32_t> tokens;
        uint32_t last_output = 0;
        std::vector<float> conv;
        std::vector<SwaSlotSnap> swa;
    };
    static constexpr size_t kMaxCheckpoints = 8;
    std::vector<PrefixCheckpoint> ckpts_;

    double artifact_load_ms_ = 0.0;
    double tokenizer_build_ms_ = 0.0;
    double engine_construct_ms_ = 0.0;
    int engine_construct_count_ = 0;
};

// Wall-clock helper (milliseconds, steady_clock).
double now_ms();

} // namespace ember::serving
