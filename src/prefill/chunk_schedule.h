#ifndef EMBER_PREFILL_CHUNK_SCHEDULE_H
#define EMBER_PREFILL_CHUNK_SCHEDULE_H

// Ember prefill chunk-schedule arithmetic: pure host-side position/slot math for chunked
// prompt processing over Inkling2's looped hybrid attention/convolution state.
//
// The exactness arguments behind every function here are documented in
// docs/prefill/DESIGN.md. In short:
//
//   * Full-attention visits use append-only arenas: position p lives at slot p, writes never
//     destroy anything, and a chunk's rows may be written before the scan with causal masking.
//   * Sliding-window visits use position-indexed rings (slot = position % ring_capacity).
//     Because a prefill chunk is wider than the ring margin, chunk K/V rows CANNOT be written
//     into the ring before the scan (they would evict history positions the scan still needs).
//     The scan is therefore two-source: history positions come from the ring, in-chunk
//     positions come from a staging area holding rows in the same storage format as the ring.
//     Ring writeback is deferred until after the scan of the whole chunk for that visit.
//   * Convolution state is a position-indexed ring of raw pre-conv inputs
//     (slot = position % conv_slots). Chunked conv reads in-chunk lags from the chunk rows and
//     pre-chunk lags from the ring; writeback of the last conv_depth-1 positions is deferred
//     until after the chunk's compute for the same eviction reason.
//
// Everything in this file is value arithmetic: no CUDA, no allocation, no mutation. The same
// functions are shared by the tape compiler (launch parameters), the host tests (which run a
// byte-level state simulation), and the validation of handoff postconditions.

#include <cstdint>

namespace ember::prefill {

// ---- Geometry -----------------------------------------------------------------------------------

struct Geometry {
    std::uint32_t window = 1024;        // sliding window length in positions
    std::uint32_t ring_capacity = 0;    // SWA ring slots per visit; must satisfy invariants below
    std::uint32_t conv_slots = 0;       // conv history ring slots per site; position % conv_slots
    std::uint32_t conv_depth = 4;       // conv taps; history depth is conv_depth - 1
    std::uint32_t max_context = 0;      // tape-compiled maximum positions
    std::uint32_t max_verify_rows = 1;  // widest multi-row decode/verify call (W)
    std::uint32_t rel_extent = 1024;    // relative-distance table extent; distances clamp at this
};

// Invariants required for exact multi-row operation, derived in DESIGN.md sections 3-5:
//
//   (R1) ring_capacity >= window + max_verify_rows - 1
//        Decode/verify calls write rows inline and scan them through the ring. A call of W rows
//        ending at position q writes positions up to q and scans down to q - window + 1; the
//        write of position j evicts j - ring_capacity, which must be older than every scan floor.
//   (R2) ring_capacity >= window - 1
//        Prefill deferred writeback: positions written after chunk scans may only evict positions
//        older than any future scan floor. Strictly weaker than (R1) for W >= 1, so (R1) dominates.
//   (R3) conv_slots >= max_verify_rows + conv_depth - 1
//        Verify/decode rows write conv inputs inline. The write of position j evicts
//        j - conv_slots; committed history positions fill-1 .. fill-(conv_depth-1) must survive.
//   (R4) ring scans never span more positions than ring_capacity (window <= ring_capacity + 1 is
//        implied by R1), so a position window maps to at most two contiguous slot spans.
//
// Returns true when all invariants hold. `violation` receives a static string naming the first
// violated invariant, for diagnostics.
bool check_geometry(const Geometry& g, const char** violation = nullptr) noexcept;

// ---- Chunking -----------------------------------------------------------------------------------

// Number of chunks covering prompt_len positions with rows-per-chunk `chunk` (a tape-compile-time
// constant). The last chunk may be short. prompt_len may be zero (no chunks).
inline constexpr std::uint32_t chunk_count(std::uint32_t prompt_len, std::uint32_t chunk) noexcept {
    return chunk == 0 ? 0 : (prompt_len + chunk - 1) / chunk;
}

struct ChunkSpan {
    std::uint32_t first;  // first absolute position of the chunk (== fill at chunk start)
    std::uint32_t rows;   // rows in this chunk, 1..chunk
};

// Absolute position span of chunk index i of a prompt starting at fill0 (0 for a fresh sequence,
// or the reused-prefix length when prefill continues from a prefix). Chunks tile
// [fill0, fill0 + prompt_len) contiguously in order.
inline constexpr ChunkSpan chunk_span(std::uint32_t fill0, std::uint32_t prompt_len,
                                      std::uint32_t chunk, std::uint32_t index) noexcept {
    const std::uint32_t first = fill0 + index * chunk;
    const std::uint32_t end0 = fill0 + prompt_len;
    const std::uint32_t end = first + chunk < end0 ? first + chunk : end0;
    return {first, end > first ? end - first : 0};
}

// ---- Sliding-window scan decomposition ----------------------------------------------------------
//
// For a row at absolute position q inside a chunk covering [first, first+rows), the causal sliding
// window is the inclusive position range [q+1-window, q] intersected with [0, fill_so_far). It
// splits into:
//   * history: positions < first, read from the sequence ring (written by earlier chunks/decode);
//   * in-chunk: positions in [first, q], read from the chunk staging rows in ring storage format.
// Both parts are additionally clipped by the window, which matters when rows > window or when the
// window edge falls inside the chunk.

struct ScanSplit {
    // History positions [hist_lo, hist_hi] inclusive, read from the ring. Empty when hist_len == 0.
    std::uint32_t hist_lo = 0;
    std::uint32_t hist_len = 0;
    // In-chunk positions [chunk_lo, q]: chunk_lo is the first in-chunk position the row scans.
    // The row scans in-chunk positions [chunk_lo, q] inclusive; count = q - chunk_lo + 1 (>= 1,
    // because position q itself is always in-chunk for a prefill row).
    std::uint32_t chunk_lo = 0;
};

inline constexpr ScanSplit swa_scan_split(std::uint32_t q, std::uint32_t first,
                                          std::uint32_t window) noexcept {
    ScanSplit out;
    const std::uint32_t floor = q + 1 >= window ? q + 1 - window : 0;
    // In-chunk part: [max(first, floor), q]; history part: [floor, first) clipped below at 0.
    out.chunk_lo = first > floor ? first : floor;
    if (floor < first) {
        out.hist_lo = floor;
        out.hist_len = first - floor;
    }
    return out;
}

// Full-attention scan decomposition is trivially [0, q] with the causal in-chunk part [first, q];
// the arena is append-only so the scan is single-source. This function exists for symmetry and
// tape-generation uniformity: history [0, first) is in the arena, in-chunk [first, q] is also in
// the arena (rows are encoded into the planes before the scan).
struct FullScanRange {
    std::uint32_t hi;  // inclusive last position == q
};

// ---- Ring slot spans ----------------------------------------------------------------------------
//
// A contiguous inclusive position range [lo, lo+len) maps to at most two contiguous slot ranges
// in a position-indexed ring. Precondition: len <= capacity (guaranteed for window scans by R4).
// Returns the number of spans written to out (0 for empty ranges, 1 or 2 otherwise).

struct SlotSpan {
    std::uint32_t first_slot;
    std::uint32_t length;
};

inline constexpr std::uint32_t slot_of(std::uint32_t capacity, std::uint32_t position) noexcept {
    return position % capacity;
}

inline constexpr int ring_spans(std::uint32_t capacity, std::uint32_t lo, std::uint32_t len,
                                SlotSpan* out) noexcept {
    if (len == 0) { return 0; }
    const std::uint32_t first = lo % capacity;
    const std::uint32_t room = capacity - first;
    if (len <= room) {
        out[0] = {first, len};
        return 1;
    }
    out[0] = {first, room};
    out[1] = {0u, len - room};
    return 2;
}

// ---- Eviction-safety predicates ------------------------------------------------------------------
//
// These are the executable form of the DESIGN.md exactness proofs. The host tests evaluate them
// exhaustively over small geometries and over the Inkling production geometry; the tape compiler
// may assert them per chunk.

// Deferred SWA ring writeback safety for one chunk: after scanning all rows of the chunk covering
// [first, end), writing positions [first, end) into the ring must not evict any position a future
// row could still need. The strongest future demand is the scan floor of the next unprocessed row,
// end: positions down to end + 1 - window (clipped at 0). Write of position j evicts j - capacity
// (when j >= capacity). Exactness requires every evicted position to be strictly older than that
// floor. Because both evicted positions and floors are monotone, checking the extreme corners
// (j = end - 1 against the floor of position end) is necessary and sufficient.
inline constexpr bool swa_writeback_safe(std::uint32_t capacity, std::uint32_t window,
                                         std::uint32_t end) noexcept {
    if (end == 0) { return true; }
    const std::uint32_t newest_evicted = end - 1 >= capacity ? end - 1 - capacity : 0;
    if (end - 1 < capacity) { return true; }  // nothing written so far can evict anything
    const std::uint32_t floor = end + 1 >= window ? end + 1 - window : 0;
    return newest_evicted < floor || floor == 0;
}

// Inline-write safety for a decode/verify call of width w whose rows end at position q_end:
// rows are written into the ring BEFORE the scan and the scan reads in-call positions through the
// ring. Exactness requires that no write of the call evicts a position inside any row's scan
// window. Corner check: the newest write q_end against the oldest scan floor of the call,
// q_end - (w - 1) + 1 - window clipped at 0.
inline constexpr bool inline_write_scan_safe(std::uint32_t capacity, std::uint32_t window,
                                             std::uint32_t w) noexcept {
    // Independent of absolute positions: write of j evicts j - capacity; the oldest position any
    // row of the call needs is (q_end - w + 1) + 1 - window. The worst collision spread is
    // q_end - (q_end - w + 2 - window) = w + window - 2, so capacity must exceed it.
    return capacity >= window + w - 1;
}

// Conv inline-write safety for a decode/verify call of width w: committed history positions
// fill-1 .. fill-(depth-1) must survive every write of the call. Worst spread between the newest
// write and the oldest needed history position is w + depth - 2.
inline constexpr bool conv_inline_write_safe(std::uint32_t conv_slots, std::uint32_t depth,
                                             std::uint32_t w) noexcept {
    return conv_slots >= w + depth - 1;
}

// ---- Convolution lag resolution ------------------------------------------------------------------
//
// For a row at absolute position q in a chunk starting at `first`, the conv input at lag `lag`
// (0 = the row itself, depth-1 = oldest) is:
//   * the chunk row at position q - lag when q - lag >= first (read from workspace rows);
//   * the conv history ring slot (q - lag) % conv_slots when 0 <= q - lag < first;
//   * exactly zero when q - lag underflows position 0 (the sequence start).
// This mirrors the reference semantics (history_source) exactly, without branches.

enum class ConvSource : std::uint8_t {
    kInChunk = 0,   // read chunk row `row` of the chunk workspace
    kHistory = 1,   // read conv ring slot `slot` (position % conv_slots)
    kZero = 2,      // before position 0: contributes exactly 0.0f
};

struct ConvLag {
    ConvSource source = ConvSource::kZero;
    std::uint32_t row = 0;    // valid for kInChunk: chunk-local row index (q - lag - first)
    std::uint32_t slot = 0;   // valid for kHistory: ring slot (q - lag) % conv_slots
    std::uint32_t position = 0;  // the absolute position, for diagnostics
};

inline constexpr ConvLag conv_lag(std::uint32_t q, std::uint32_t first, std::uint32_t lag,
                                  std::uint32_t conv_slots) noexcept {
    ConvLag out;
    if (lag > q) {
        out.source = ConvSource::kZero;
        out.position = 0;
        return out;
    }
    const std::uint32_t p = q - lag;
    out.position = p;
    if (lag == 0) {
        out.source = ConvSource::kInChunk;
        out.row = q - first;
        return out;
    }
    if (p >= first) {
        out.source = ConvSource::kInChunk;
        out.row = p - first;
        return out;
    }
    out.source = ConvSource::kHistory;
    out.slot = p % conv_slots;
    return out;
}

// Conv writeback span of a chunk covering rows [first, end): the last depth-1 positions of the
// chunk, clipped to the chunk itself. Positions in this span are written from chunk workspace rows
// into ring slots position % conv_slots AFTER the chunk's compute. Inductive exactness argument in
// DESIGN.md section 5: after every chunk's writeback, slots hold correct raw inputs for all
// positions in [end-(depth-1), end), and every future lag read hits either the ring or in-chunk
// rows, never a stale slot.
struct WritebackSpan {
    std::uint32_t first_position;  // first absolute position written back
    std::uint32_t count;           // number of positions, 0..depth-1 (fewer for short chunks)
};

inline constexpr WritebackSpan conv_writeback_span(std::uint32_t first, std::uint32_t rows,
                                                   std::uint32_t depth) noexcept {
    const std::uint32_t end = first + rows;
    const std::uint32_t keep = depth - 1;
    const std::uint32_t back = rows < keep ? rows : keep;
    return {end - back, back};
}

// KV ring writeback span of a chunk: every row of the chunk is written back (the ring must hold
// the newest window for future scans). This is the whole chunk [first, end).
inline constexpr WritebackSpan kv_writeback_span(std::uint32_t first, std::uint32_t rows) noexcept {
    return {first, rows};
}

// ---- Position/fill accounting ---------------------------------------------------------------------

// Positions a finished prefill leaves behind, i.e. the fill scalar the decode tape inherits.
inline constexpr std::uint32_t fill_after(std::uint32_t fill0, std::uint32_t prompt_len) noexcept {
    return fill0 + prompt_len;
}

}  // namespace ember::prefill

#endif  // EMBER_PREFILL_CHUNK_SCHEDULE_H
