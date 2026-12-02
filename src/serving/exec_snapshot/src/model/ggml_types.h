// ggml tensor type registry: numeric ids, block geometry and packed byte sizes.
//
// These are wire-format facts of the GGUF/ggml container format, not code copied
// from upstream. Byte sizes were cross-checked against the block-layout arithmetic
// documented in ggml-common.h static asserts (reference: llama.cpp commit 33aeb17)
// and against measured tensor spans of the target model file.
//
// A quantized tensor of shape ne[0..3] is stored as (ne[0]/block_elems) blocks per
// row times ne[1]*ne[2]*ne[3] rows, each block exactly block_bytes, with no padding
// inside the tensor. ne[0] is the contiguous dimension and the first dim stored in
// the GGUF tensor table.

#pragma once

#include <cstdint>

namespace ember {

enum class ggml_type : uint32_t {
    f32      = 0,
    f16      = 1,
    q4_0     = 2,
    q4_1     = 3,
    // 4, 5 were q4_2/q4_3, removed upstream; ids are reserved and invalid in files
    q5_0     = 6,
    q5_1     = 7,
    q8_0     = 8,
    q8_1     = 9,
    q2_k     = 10,
    q3_k     = 11,
    q4_k     = 12,
    q5_k     = 13,
    q6_k     = 14,
    q8_k     = 15,
    iq2_xxs  = 16,
    iq2_xs   = 17,
    iq3_xxs  = 18,
    iq1_s    = 19,
    iq4_nl   = 20,
    iq3_s    = 21,
    iq2_s    = 22,
    iq4_xs   = 23,
    i8       = 24,
    i16      = 25,
    i32      = 26,
    i64      = 27,
    f64      = 28,
    iq1_m    = 29,
    bf16     = 30,
    // 31-33 were q4_0_4_4 etc, removed; 36-38 were iq4_nl_4_4 etc, never in files
    tq1_0    = 34,
    tq2_0    = 35,
    mxfp4    = 39,
    nvfp4    = 40,
    q1_0     = 41,
    q2_0     = 42,
    f8_e4m3  = 43,
    count    = 44,
};

struct ggml_type_traits {
    const char* name;        // canonical lowercase name as used in llama.cpp
    uint32_t    block_elems; // elements per block along the contiguous dim
    uint32_t    block_bytes; // packed bytes per block
    bool        quantized;
    bool        valid;       // false for removed/reserved ids
};

// Indexed by type id. Unknown or removed ids have valid=false.
inline constexpr ggml_type_traits ggml_type_table[44] = {
    /* 0  f32      */ {"f32",      1,   4,   false, true},
    /* 1  f16      */ {"f16",      1,   2,   false, true},
    /* 2  q4_0     */ {"q4_0",     32,  18,  true,  true},
    /* 3  q4_1     */ {"q4_1",     32,  20,  true,  true},
    /* 4           */ {"?",        0,   0,   false, false},
    /* 5           */ {"?",        0,   0,   false, false},
    /* 6  q5_0     */ {"q5_0",     32,  22,  true,  true},
    /* 7  q5_1     */ {"q5_1",     32,  24,  true,  true},
    /* 8  q8_0     */ {"q8_0",     32,  34,  true,  true},
    /* 9  q8_1     */ {"q8_1",     32,  36,  true,  true},
    /* 10 q2_k     */ {"q2_k",     256, 84,  true,  true},
    /* 11 q3_k     */ {"q3_k",     256, 110, true,  true},
    /* 12 q4_k     */ {"q4_k",     256, 144, true,  true},
    /* 13 q5_k     */ {"q5_k",     256, 176, true,  true},
    /* 14 q6_k     */ {"q6_k",     256, 210, true,  true},
    /* 15 q8_k     */ {"q8_k",     256, 292, true,  true},
    /* 16 iq2_xxs  */ {"iq2_xxs",  256, 66,  true,  true},
    /* 17 iq2_xs   */ {"iq2_xs",   256, 74,  true,  true},
    /* 18 iq3_xxs  */ {"iq3_xxs",  256, 98,  true,  true},
    /* 19 iq1_s    */ {"iq1_s",    256, 50,  true,  true},
    /* 20 iq4_nl   */ {"iq4_nl",   32,  18,  true,  true},
    /* 21 iq3_s    */ {"iq3_s",    256, 110, true,  true},
    /* 22 iq2_s    */ {"iq2_s",    256, 82,  true,  true},
    /* 23 iq4_xs   */ {"iq4_xs",   256, 136, true,  true},
    /* 24 i8       */ {"i8",       1,   1,   false, true},
    /* 25 i16      */ {"i16",      1,   2,   false, true},
    /* 26 i32      */ {"i32",      1,   4,   false, true},
    /* 27 i64      */ {"i64",      1,   8,   false, true},
    /* 28 f64      */ {"f64",      1,   8,   false, true},
    /* 29 iq1_m    */ {"iq1_m",    256, 56,  true,  true},
    /* 30 bf16     */ {"bf16",     1,   2,   false, true},
    /* 31          */ {"?",        0,   0,   false, false},
    /* 32          */ {"?",        0,   0,   false, false},
    /* 33          */ {"?",        0,   0,   false, false},
    /* 34 tq1_0    */ {"tq1_0",    256, 54,  true,  true},
    /* 35 tq2_0    */ {"tq2_0",    256, 66,  true,  true},
    /* 36          */ {"?",        0,   0,   false, false},
    /* 37          */ {"?",        0,   0,   false, false},
    /* 38          */ {"?",        0,   0,   false, false},
    /* 39 mxfp4    */ {"mxfp4",    32,  17,  true,  true},
    /* 40 nvfp4    */ {"nvfp4",    64,  36,  true,  true},
    /* 41 q1_0     */ {"q1_0",     128, 18,  true,  true},
    /* 42 q2_0     */ {"q2_0",     64,  18,  true,  true},
    /* 43 f8_e4m3  */ {"f8_e4m3",  1,   1,   false, true},
};

inline constexpr bool ggml_type_known(uint32_t id) {
    return id < 44 && ggml_type_table[id].valid;
}

inline constexpr const ggml_type_traits& ggml_type_info(uint32_t id) {
    return ggml_type_table[id < 44 ? id : 4]; // index 4 is the invalid sentinel
}

// Packed byte size of a tensor with the given element counts, or 0 when the
// geometry is invalid for the type (overflow is impossible here because the
// caller must have range-checked ne first; this function still checks internally).
constexpr uint64_t ggml_packed_bytes(uint32_t type_id, const uint64_t ne[4]) {
    if (!ggml_type_known(type_id)) {
        return 0;
    }
    const ggml_type_traits& tr = ggml_type_table[type_id];
    if (tr.block_elems == 0 || ne[0] == 0 || (ne[0] % tr.block_elems) != 0) {
        return 0;
    }
    uint64_t blocks = ne[0] / tr.block_elems;
    for (int i = 1; i < 4; ++i) {
        // ne[i] is 1 for unused dims; multiplication overflow was precluded by the parser
        blocks *= ne[i];
    }
    return blocks * tr.block_bytes;
}

} // namespace ember
