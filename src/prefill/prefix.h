#ifndef EMBER_PREFILL_PREFIX_H
#define EMBER_PREFILL_PREFIX_H

// Ember prefill: exact-prefix reuse — identity, integrity, invalidation, and memory proof.
//
// DESIGN RULE (from PLAN.md M9 / V04 red team): prefix reuse is device-resident or explicit
// disk snapshots only. There is no host-memory mirror of KV state anywhere in this design, so
// there is nothing that can silently grow into WDDM shared-memory backing. Re-enabling anything
// like NInfer's hybrid host-image cache is forbidden (it created an 8 GiB host image accounted
// as shared GPU memory; measured by X01).
//
// Three reuse mechanisms, in increasing cost:
//
//   1. CONTINUE-IN-PLACE (zero memory, zero copies): the live sequence state is append-only in
//      the positions that matter. If the new prompt's first fill tokens equal the tokens that
//      produced the current state AND generation continues from position fill, nothing is
//      copied and nothing is restored: the state IS the correct state at fill. This covers the
//      dominant single-stream workload (multi-turn chat extends the same context).
//   2. DEVICE SNAPSHOT (explicitly budgeted device memory): a copy of the state at a pause
//      point, taken on explicit request, carved from a planner-accounted allocation. Creation
//      fails if the budget does not fit; there is no fallback.
//   3. DISK SNAPSHOT (explicit file I/O): state dumped to a user-named file through a bounded
//      host bounce buffer (never more than a few MiB of host memory, freed after the transfer).
//      Reload is symmetric. Files are integrity-protected; see below.
//
// EXACTNESS: reuse is exact-prefix only, never shifted. Position p's state was computed with
// the absolute position p baked in (the log-position tau scaling of Q/R on full visits depends
// on the absolute position), so reuse at any other position is numerically wrong. Consequently
// the identity of a prefix is the exact token-id sequence, position by position, and the reuse
// length T is a position: state at [0, T) is reused, positions [T, prompt_len) are prefilled.
//
// INTEGRITY: token identity is a rolling 64-bit hash chain over token ids (splitmix64-style
// finalizer per token, order-dependent). A reuse decision compares the chain value at T; the
// full token ids are always re-compared for the device-resident path when they are available
// (the hash is a fast negative filter and a corruption tripwire for disk snapshots, where the
// token ids themselves are stored in the file and re-verified after load). 64-bit accidental
// collision probability is ~2^-64 per compared pair; a malicious or corrupted file is detected
// either by the token comparison or by the state checksum below.
//
// Disk snapshots additionally carry a xxh64-style checksum computed over every state byte
// range written, plus a manifest of (region, offset, length) so a truncated or torn file fails
// before any byte reaches device memory.
//
// INVALIDATION: a reuse record is valid only while the state it names is unmutated. Mutation
// is append-only, so:
//   * continuing generation never invalidates prefix state at positions < fill;
//   * SWA ring slots and conv slots of positions older than the windows DO mutate (overwritten
//     by newer positions) — which is exactly why reuse must copy or re-derive them: a snapshot
//     taken at T restores the ring/conv content of positions [T-window, T) and [T-3, T) as they
//     were at T. Full-KV arenas at [0, T) are append-only and need no protection.
//   * a device snapshot is invalidated explicitly (freed) or implicitly only by destruction of
//     the owning context; nothing else writes its memory because it is a separate allocation.
//
// MEMORY PROOF: every byte of prefix-reuse memory is one of:
//   (a) the live state itself — already in the static plan (no incremental cost);
//   (b) a device snapshot allocation — explicit planner category, sized by formula below,
//       creation fails closed;
//   (c) the disk staging bounce buffer — host memory, bounded by kMaxBounceBytes, never device
//       memory, never mapped as shared GPU memory;
//   (d) the disk file itself — not memory at all.
// The sum of (a)+(b) is compile-time bounded by the memory plan; there is no mechanism by which
// prefix reuse can allocate host memory behind WDDM's back.

#include <cstdint>
#include <vector>

namespace ember::prefill {

// ---- Token hash chain ------------------------------------------------------------------------------
//
// Order-dependent rolling hash over token ids. H_0 = fixed seed; H_{i+1} = mix(H_i, token[i]).
// The chain value at length T commits to the exact ordered token sequence. splitmix64 finalizer
// per step; constants are public-domain hash folklore, reimplemented here.

inline constexpr std::uint64_t kTokenHashSeed = 0x9e3779b97f4a7c15ull;

inline constexpr std::uint64_t token_hash_step(std::uint64_t h, std::uint32_t token) noexcept {
    h ^= static_cast<std::uint64_t>(token) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31;
    return h;
}

// Chain over tokens[0, n) starting from the seed. tokens may be null when n == 0.
inline constexpr std::uint64_t token_hash_chain(const std::uint32_t* tokens, std::uint64_t n) noexcept {
    std::uint64_t h = kTokenHashSeed;
    for (std::uint64_t i = 0; i < n; ++i) { h = token_hash_step(h, tokens[i]); }
    return h;
}

// Incremental chain state: a runtime keeps the chain value at the current fill and advances it
// per appended token, so reuse matching never re-scans the token history.
struct TokenChain {
    std::uint64_t hash = kTokenHashSeed;
    std::uint32_t length = 0;
    void append(std::uint32_t token) noexcept {
        hash = token_hash_step(hash, token);
        ++length;
    }
};

// ---- Reuse matching ----------------------------------------------------------------------------------

// Result of matching a new prompt against available reuse sources.
struct ReuseMatch {
    std::uint32_t reuse_len = 0;   // positions reused; prefill starts at this position
    std::uint32_t source_id = 0;   // 0 = continue-in-place; 1..n = snapshot index + 1
    bool exact = false;            // token ids verified exactly (not just hash-filtered)
};

// Longest common prefix length of two token arrays, exact comparison.
inline constexpr std::uint32_t common_prefix_len(const std::uint32_t* a, std::uint32_t na,
                                                 const std::uint32_t* b, std::uint32_t nb) noexcept {
    const std::uint32_t n = na < nb ? na : nb;
    std::uint32_t i = 0;
    while (i < n && a[i] == b[i]) { ++i; }
    return i;
}

// Continue-in-place reuse is possible exactly when the new prompt extends the live sequence:
// the first `fill` tokens of the prompt equal the sequence's tokens. The runtime knows the
// answer exactly because it either still holds the prompt tokens or keeps the hash chain per
// position. This function is the arithmetic; the runtime supplies the comparison result.
inline constexpr bool continue_in_place_possible(std::uint32_t prompt_common_prefix,
                                                 std::uint32_t fill) noexcept {
    return prompt_common_prefix >= fill;
}

// ---- Snapshot manifest arithmetic ----------------------------------------------------------------------
//
// A snapshot at fill T of one sequence contains, in a canonical order:
//   1. header: version, geometry, fill T, token hash chain value, token count, checksum seed;
//   2. token ids [0, T) (needed for exact re-verification on load and for LCP matching);
//   3. per full-attention visit: K codes/scales, V codes/scales for positions [0, T) — the
//      live planes beyond T are irrelevant, so snapshots are fill-sized, not capacity-sized;
//   4. per SWA visit: the ring slots of positions [T >= window ? T-window : 0, T) — NOTE: the
//      tight scan-floor form is used for what must be RESTORED, but the physically present
//      window is what gets SAVED (saving extra positions is harmless; they are restored into
//      the same slots and never scanned);
//   5. conv rings: slots of positions [T >= depth-1 ? T-(depth-1) : 0, T) per visit;
//   6. trailing checksum over all state bytes (3)-(5).
//
// Positions are stored in slot order of their destination rings so a load is a linear write per
// region. The manifest is the list of (region, byte offset in file, byte length): the host test
// validates that the regions exactly cover the required positions with no overlap and no holes.

enum class SnapRegionKind : std::uint8_t {
    kHeader = 0,
    kTokens = 1,
    kFullKCodes = 2,
    kFullKScales = 3,
    kFullVCodes = 4,
    kFullVScales = 5,
    kSwaKRing = 6,
    kSwaVRing = 7,
    kConvRing = 8,
    kChecksumTrailer = 9,
};

struct SnapRegion {
    SnapRegionKind kind = SnapRegionKind::kHeader;
    std::uint32_t visit = 0;       // layer visit index for per-visit regions
    std::uint32_t head = 0;        // kv head for per-head regions
    std::uint64_t file_offset = 0;
    std::uint64_t bytes = 0;
    std::uint32_t first_position = 0;  // first position covered (state regions)
    std::uint32_t position_count = 0;
};

inline constexpr std::uint64_t kSnapMagic = 0x3150534542504d45ull;  // "EMBSP1" endian tag
inline constexpr std::uint32_t kSnapVersion = 1;

// Bounded host bounce buffer for disk transfers. Never device memory, never shared GPU memory.
inline constexpr std::uint64_t kMaxBounceBytes = 8ull * 1024 * 1024;

// xxh64-style rolling checksum primitive over 8-byte lanes, reimplemented; used both for file
// integrity and as a device-state corruption tripwire when state is dumped for the truth lane.
inline constexpr std::uint64_t checksum_step(std::uint64_t acc, std::uint64_t lane) noexcept {
    // order-sensitive: the accumulated state is mixed BEFORE the lane is absorbed, so
    // checksum_step(a, b) != checksum_step(b, a) even for small values.
    acc = (acc << 27) | (acc >> 37);
    acc *= 0xc2b2ae3d27d4eb4full;
    acc ^= lane + 0x9e3779b97f4a7c15ull;
    acc *= 0x9e3779b185ebca87ull;
    acc ^= acc >> 29;
    return acc;
}

// Manifest sizing arithmetic, independent of any particular layout: the snapshot byte total is
// what the memory planner needs for device-snapshot budgeting and what the user needs for disk
// footprint honesty. All row widths are explicit parameters (same as StateLayout).
struct SnapshotSizing {
    std::uint32_t fill = 0;
    std::uint32_t window = 1024;
    std::uint32_t conv_depth = 4;
    std::uint32_t full_visits = 8;
    std::uint32_t swa_visits = 40;
    std::uint32_t total_visits = 48;
    std::uint32_t kv_heads = 8;
    std::uint32_t full_k_row_bytes = 0;   // per position per head, codes + scales combined
    std::uint32_t full_v_row_bytes = 0;
    std::uint32_t ring_row_bytes = 0;     // K and V combined, per position per head
    std::uint32_t conv_slots_bytes = 0;   // one conv slot's bytes per visit (fp32 channels)
};

struct SnapshotBytes {
    std::uint64_t token_bytes = 0;
    std::uint64_t full_kv_bytes = 0;
    std::uint64_t ring_bytes = 0;
    std::uint64_t conv_bytes = 0;
    std::uint64_t total_bytes = 0;   // includes a fixed-size header and the checksum trailer
    // Positions actually covered per category, for manifest validation.
    std::uint32_t ring_positions = 0;
    std::uint32_t conv_positions = 0;
};

inline constexpr std::uint64_t kSnapHeaderBytes = 256;
inline constexpr std::uint64_t kSnapTrailerBytes = 32;

inline constexpr SnapshotBytes snapshot_bytes(const SnapshotSizing& s) noexcept {
    SnapshotBytes out;
    out.token_bytes = static_cast<std::uint64_t>(s.fill) * 4;
    const std::uint64_t kv_row =
        static_cast<std::uint64_t>(s.full_k_row_bytes + s.full_v_row_bytes) * s.kv_heads;
    out.full_kv_bytes = kv_row * s.full_visits * s.fill;
    out.ring_positions = s.fill < s.window ? s.fill : s.window;
    out.ring_bytes = static_cast<std::uint64_t>(s.ring_row_bytes) * s.kv_heads * s.swa_visits *
                     out.ring_positions;
    out.conv_positions = s.fill < s.conv_depth - 1 ? s.fill : s.conv_depth - 1;
    out.conv_bytes =
        static_cast<std::uint64_t>(s.conv_slots_bytes) * s.total_visits * out.conv_positions;
    out.total_bytes = kSnapHeaderBytes + out.token_bytes + out.full_kv_bytes + out.ring_bytes +
                      out.conv_bytes + kSnapTrailerBytes;
    return out;
}

// ---- Device snapshot budgeting -------------------------------------------------------------------------

// Device-resident snapshot memory is a planner-visible allocation of exactly snapshot_bytes
// rounded up to the planner alignment, per snapshot slot. The memory proof obligation: the sum
// over live snapshot slots is a compile-time constant of the configuration, never a function of
// workload or time.
inline constexpr std::uint64_t device_snapshot_budget_bytes(const SnapshotSizing& s,
                                                            std::uint32_t slots,
                                                            std::uint64_t alignment) noexcept {
    const SnapshotBytes one = snapshot_bytes(s);
    const std::uint64_t rounded = (one.total_bytes + alignment - 1) / alignment * alignment;
    return rounded * slots;
}

}  // namespace ember::prefill

#endif  // EMBER_PREFILL_PREFIX_H
