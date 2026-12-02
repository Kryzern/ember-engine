#ifndef EMBER_PREFILL_STATE_HANDOFF_H
#define EMBER_PREFILL_STATE_HANDOFF_H

// Ember prefill: exact state layout and the prefill -> decode handoff contract.
//
// The persistent sequence state of one batch-1 sequence is, per layer visit v of the 48:
//
//   * full-attention visits (8): K and V planes, contiguous append-only arenas. Position p of
//     head h lives at plane offset (h * capacity + p) * row_bytes within each of the four planes
//     (K codes, K scales, V codes, V scales). Row byte widths come from the KV codec lane (E04);
//     this lane treats them as parameters.
//   * sliding-window visits (40): K and V rings of ring_capacity slots per head, F16 or codec
//     rows, slot = position % ring_capacity.
//   * convolution state: four sites per visit (K, V, attention-output, FFN) sharing one ring
//     allocation of conv_slots position-indexed slots of conv_channels floats
//     (2*kv_dim + 2*hidden = 6656 for the target), slot = position % conv_slots. Contents are
//     raw pre-conv inputs in fp32.
//
// Plus the fill scalar (positions written so far) and, for prefix reuse, the token-hash chain
// state (prefix.h).
//
// HANDOFF CONTRACT (the exact state a decode tape may assume after a prefill of length P from
// fill0, or after any decode/verify step):
//
//   H1  fill == fill0 + P.
//   H2  Full visits: planes hold the storage-format K/V rows of every position in [0, fill),
//       each exactly once, at slot == position. Rows are the quantized/f16 encodings of the
//       conditioned (clipped/normed, convolved) K/V values; no position is encoded in two
//       different precisions depending on which chunk or call produced it.
//   H3  SWA rings: for every position p in [fill+1>window ? fill+1-window : 0, fill), the ring
//       slot p % ring_capacity holds the storage-format row of position p (the tight floor is the
//       next row's scan floor). Slots of older positions may hold stale data; scans never read
//       them because scan windows never include them.
//   H4  Conv rings: for every position p in [fill >= depth-1 ? fill-(depth-1) : 0, fill), the
//       slot p % conv_slots holds the raw pre-conv input column of position p. Older slots may
//       hold stale or future-speculative data; conv reads never touch them because lags never
//       exceed depth-1 and writes are append-ordered.
//   H5  No slots of any ring hold data of positions >= fill that a future scan could mistake
//       for committed content: scans derive every read position from the fill scalar and the
//       window math, never from slot contents, so this is trivially satisfied by construction.
//
// Decode/verify steps preserve H1-H5 inductively: decode writes one row per position in
// position order; verify writes at most max_verify_rows rows then commits a prefix of them, and
// rejected positions are rewritten before any scan can cover them (the ring margins of
// check_geometry make the overwrite-before-read order sufficient; see DESIGN.md section 6).

#include "chunk_schedule.h"

#include <cstdint>

namespace ember::prefill {

// ---- Byte-layout arithmetic -----------------------------------------------------------------------
//
// Row byte widths are parameters, not hard-coded, so the same arithmetic serves the F16 rings,
// the quantized full-KV planes, and any future ring codec decision (see the INTEGRATION.md note
// on quantized rings).

struct StateLayout {
    // Full-attention planes, per visit per head.
    std::uint32_t full_capacity = 0;     // positions per head arena (padded allocation stride)
    std::uint32_t full_k_row_bytes = 0;  // codec row bytes, one head one position, K
    std::uint32_t full_k_scale_bytes = 0;
    std::uint32_t full_v_row_bytes = 0;
    std::uint32_t full_v_scale_bytes = 0;
    // SWA rings, per visit per head.
    std::uint32_t ring_capacity = 0;
    std::uint32_t ring_k_row_bytes = 0;  // F16: 256 B; quantized alternatives smaller
    std::uint32_t ring_v_row_bytes = 0;
    // Conv rings, per visit (all four sites share one channel-interleaved ring).
    std::uint32_t conv_slots = 0;
    std::uint32_t conv_channels = 6656;  // 2*kv_heads*head_dim + 2*hidden for Inkling 2 Mini
    std::uint32_t kv_heads = 8;
    std::uint32_t full_visits = 8;
    std::uint32_t swa_visits = 40;
    std::uint32_t total_visits = 48;
};

// Byte offset of position p of head h within one full-attention plane whose per-head arena
// stride is full_capacity * row_bytes. Plane base selection is the runtime's pointer arithmetic;
// this is the relative offset.
inline constexpr std::uint64_t full_plane_offset(const StateLayout& l, std::uint32_t head,
                                                 std::uint32_t position,
                                                 std::uint32_t row_bytes) noexcept {
    return (static_cast<std::uint64_t>(head) * l.full_capacity + position) * row_bytes;
}

inline constexpr std::uint64_t ring_plane_offset(const StateLayout& l, std::uint32_t head,
                                                 std::uint32_t position,
                                                 std::uint32_t row_bytes) noexcept {
    return (static_cast<std::uint64_t>(head) * l.ring_capacity + position % l.ring_capacity) *
           row_bytes;
}

// Conv ring slot byte offset of one position within one visit's ring, fp32 slots of
// conv_channels. Ring layout: [visit][slot][channel] contiguous per visit.
inline constexpr std::uint64_t conv_slot_offset(const StateLayout& l, std::uint32_t visit,
                                                std::uint32_t position) noexcept {
    return (static_cast<std::uint64_t>(visit) * l.conv_slots + position % l.conv_slots) *
           l.conv_channels * sizeof(float);
}

// ---- Aggregate byte sizes (memory-proof inputs) -----------------------------------------------------

inline constexpr std::uint64_t full_kv_bytes_per_visit(const StateLayout& l) noexcept {
    const std::uint64_t per_head = static_cast<std::uint64_t>(l.full_capacity) *
        (l.full_k_row_bytes + l.full_k_scale_bytes + l.full_v_row_bytes + l.full_v_scale_bytes);
    return per_head * l.kv_heads;
}

inline constexpr std::uint64_t ring_bytes_per_visit(const StateLayout& l) noexcept {
    return static_cast<std::uint64_t>(l.ring_capacity) * l.kv_heads *
           (l.ring_k_row_bytes + l.ring_v_row_bytes);
}

inline constexpr std::uint64_t conv_bytes_total(const StateLayout& l) noexcept {
    return static_cast<std::uint64_t>(l.total_visits) * l.conv_slots * l.conv_channels *
           sizeof(float);
}

inline constexpr std::uint64_t full_kv_bytes_total(const StateLayout& l) noexcept {
    return full_kv_bytes_per_visit(l) * l.full_visits;
}

inline constexpr std::uint64_t ring_bytes_total(const StateLayout& l) noexcept {
    return ring_bytes_per_visit(l) * l.swa_visits;
}

// ---- Handoff validation ----------------------------------------------------------------------------
//
// The host-side checkable part of H1-H5, evaluated against a logical description of state
// contents. The host tests use this after simulating chunk processing; the runtime may use it in
// debug builds when state is dumped for truth harness comparison.

// The positions whose ring slots MUST hold exact content at a given fill.
struct RequiredWindow {
    std::uint32_t first;   // first position that must be present
    std::uint32_t count;   // number of positions
};

// The tight form uses the scan floor of the NEXT row (position fill): positions older than
// fill + 1 - window are never scanned again. Positions in [fill-window, fill + 1 - window) are
// still physically present (never evicted yet, since ring_capacity > window) but not required.
inline constexpr RequiredWindow required_ring_window(std::uint32_t fill, std::uint32_t window) noexcept {
    const std::uint32_t first = fill + 1 > window ? fill + 1 - window : 0;
    return {first, fill - first};
}

inline constexpr RequiredWindow required_conv_window(std::uint32_t fill, std::uint32_t depth) noexcept {
    const std::uint32_t keep = depth - 1;
    const std::uint32_t first = fill > keep ? fill - keep : 0;
    return {first, fill - first};
}

// Position p's required presence check for one position-indexed ring: at fill, position p is
// either required (inside the window) or irrelevant. When required, the slot it must occupy.
inline constexpr bool ring_position_required(std::uint32_t fill, std::uint32_t window,
                                             std::uint32_t p) noexcept {
    const RequiredWindow w = required_ring_window(fill, window);
    return p >= w.first && p < w.first + w.count;
}

}  // namespace ember::prefill

#endif  // EMBER_PREFILL_STATE_HANDOFF_H
