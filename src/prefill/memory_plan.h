#ifndef EMBER_PREFILL_MEMORY_PLAN_H
#define EMBER_PREFILL_MEMORY_PLAN_H

// Ember prefill: workspace/memory arithmetic in the shape the E05 static planner consumes.
//
// The prefill workspace is ephemeral activation memory plus a small number of prefill-specific
// staging buffers. Everything is a compile-time function of (geometry, chunk rows); nothing
// scales with fill. The concurrency rule matches the planner contract: phases are maxima of
// concurrent lifetimes, never sums over mutually exclusive uses. Prefill and decode never run
// concurrently in single-stream serving, but prefill workspace and the persistent decode-time
// state coexist for the whole prefill, so the planner must account both simultaneously.
//
// NO-SPILL PROOF OBLIGATION: if the plan does not fit, creation fails. This lane adds no host
// memory mechanism of any kind; the only host memory in the whole prefill/prefix design is the
// bounded disk-snapshot bounce buffer (prefix.h, kMaxBounceBytes), which is scratch I/O memory
// and never shared GPU memory.

#include "chunk_schedule.h"

#include <cstdint>

namespace ember::prefill {

// Workspace consumers of one chunk, in bytes, parameterized so the tape compiler can replace
// estimates with exact slot sizes once activation layouts land. The concurrency notes are part
// of the contract: entries marked [shared] share one arena by lifetime, entries marked [xN]
// count N concurrent copies.
struct WorkspaceInputs {
    std::uint32_t chunk = 512;        // rows per chunk (tape-compile-time constant)
    std::uint32_t hidden = 2304;
    std::uint32_t q_rows = 3072;      // query projection rows per position
    std::uint32_t kv_rows = 1024;     // K (and separately V) projection rows per position
    std::uint32_t rel_rows = 384;     // rel feature rows per position
    std::uint32_t heads = 24;
    std::uint32_t kv_heads = 8;
    std::uint32_t head_dim = 128;
    std::uint32_t rel_features = 16;
    std::uint32_t experts_used = 8;
    std::uint32_t expert_ffn = 1152;
    std::uint32_t vocab = 201024;
    std::uint32_t logit_rows = 1;     // output positions scored per chunk (1 for plain prefill)
    // Activation widths: fp32 unless noted. The tape may choose bf16/f16 activations; the
    // formula exposes the element size so the planner sees the difference.
    std::uint32_t activation_bytes_per_elem = 4;
    std::uint32_t residual_streams = 6;  // concurrent residual-block stream copies (blocks+cur)
    // KV staging row bytes in ring storage format (both planes, one position, all kv heads).
    std::uint32_t ring_stage_row_bytes = 4096;  // F16 rings: 2 * 8 * 128 * 2
    std::uint32_t full_stage_row_bytes = 0;     // default: no full-visit staging (encoded direct)
};

// NOTE on full_stage_row_bytes: full-visit rows are encoded directly into the persistent planes
// before the scan (append-only, no hazard), so no staging exists for them. The field is retained
// only so a codec whose encoder needs an f16 intermediate can budget it; default 0 in estimates.
// SWA rows are the ones that need staging (deferred writeback).

struct WorkspaceEstimate {
    std::uint64_t stream_activations = 0;   // residual streams + branch inputs [shared arena]
    std::uint64_t projections = 0;          // Q/K/V/R/sink projection outputs for the chunk
    std::uint64_t kv_staging = 0;           // quantized-format SWA rows of the chunk
    std::uint64_t attention_partials = 0;   // split/merge partials + output rows
    std::uint64_t expert_scratch = 0;       // routing + expert inputs/outputs
    std::uint64_t logits = 0;               // output rows only
    std::uint64_t total_estimated = 0;      // concurrent-lifetime maximum (not a sum)
};

// Per-position byte helpers.
inline constexpr std::uint64_t per_row_bytes(std::uint32_t elems, std::uint32_t bytes_per_elem) noexcept {
    return static_cast<std::uint64_t>(elems) * bytes_per_elem;
}

// The estimate is deliberately conservative-simple: every category is sized for the full chunk
// and the total is the sum of the categories that can be simultaneously live inside one visit's
// processing. Visits are processed layer-major, so per-visit buffers reuse the same arena; the
// arena peak is the maximum over visits, and every visit has the same shape, so the per-visit
// peak IS the arena peak. Residual streams live across visits and are counted once.
inline constexpr WorkspaceEstimate estimate_workspace(const WorkspaceInputs& w) noexcept {
    WorkspaceEstimate out;
    const std::uint64_t c = w.chunk;
    const std::uint64_t elem = w.activation_bytes_per_elem;

    // Residual stream copies: `residual_streams` concurrent [chunk][hidden] planes. The mix
    // machinery reads up to 5 blocks + cur; input/message/raw buffers are the dominant fans.
    out.stream_activations = c * w.hidden * elem * w.residual_streams;

    // Projection outputs live simultaneously right before attention_inputs: Q, K, V, R, sinks.
    out.projections = c * elem *
        (static_cast<std::uint64_t>(w.q_rows) + 2 * w.kv_rows + w.rel_rows + w.heads);

    // SWA staging rows of the chunk in ring storage format (quantized/f16). One visit at a time;
    // the same arena is reused across the 40 SWA visits.
    out.kv_staging = c * w.ring_stage_row_bytes;

    // Attention partials: split-KV is unnecessary within a chunk for SWA; full visits at long
    // fill split along positions. Budget: heads * 130 floats * splits with splits bounded by the
    // decode planner's shape; 64 splits is a generous prefill ceiling (chunks are compute bound,
    // not scan-parallelism bound).
    out.attention_partials =
        static_cast<std::uint64_t>(w.heads) * 130 * 4 * 64 + c * w.heads * w.head_dim * 4;

    // Expert scratch: router logits + top-k ids/weights + expert inputs/outputs.
    out.expert_scratch = c * (128 + w.experts_used * 2) * 4 +
                         c * w.experts_used * w.expert_ffn * elem;

    out.logits = static_cast<std::uint64_t>(w.logit_rows) * w.vocab * 4;

    // Concurrent-lifetime maximum: streams + the peak of the per-visit chain. Inside a visit,
    // projections, staging, attention and expert scratch overlap in a pipeline; the conservative
    // bound treats them as additive within the visit.
    const std::uint64_t per_visit = out.projections + out.kv_staging + out.attention_partials +
                                    out.expert_scratch;
    out.total_estimated = out.stream_activations + per_visit + out.logits;
    return out;
}

// MiB-rounded report value for the planner's workspace phase named "prefill_chunk".
inline constexpr std::uint64_t estimate_workspace_mib_ceil(const WorkspaceInputs& w) noexcept {
    const std::uint64_t bytes = estimate_workspace(w).total_estimated;
    const std::uint64_t mib = 1024ull * 1024ull;
    return (bytes + mib - 1) / mib;
}

}  // namespace ember::prefill

#endif  // EMBER_PREFILL_MEMORY_PLAN_H
