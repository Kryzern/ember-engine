// ember::gguf - exact GGML quantization block layouts for the AD-IQ3_S target model.
//
// This header is the normative bit-layout documentation for the three block formats
// present in Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf:
//
//   Q8_0   - dense projections, embedding, LM head      (34 bytes / 32 weights, 8.5 bpw)
//   IQ3_S  - MoE gate_up experts                        (110 bytes / 256 weights, 3.4375 bpw)
//   IQ4_NL - MoE down experts                           (18 bytes / 32 weights, 4.5 bpw)
//
// Semantics were re-derived from the ggml type definitions and reference decoders in
// the read-only llama.cpp tree (ggml-common.h, ggml-cpu/quants.c, ggml-cuda/vecdotq.cuh,
// revision 33aeb17). All multi-byte integer fields are little-endian, matching the GGUF
// file format and the in-memory layout on every supported ggml target. Blocks in a
// tensor row are packed contiguously with no inter-block padding; GGUF tensor data
// sections are 32-byte aligned but individual blocks after the first are NOT aligned
// to anything but their own size (e.g. the second Q8_0 block starts at offset 34).
// All decode code in this lane must therefore tolerate 1-byte alignment and must not
// cast block pointers to wider-than-byte scalar types.
//
// Weight-value formulas (w = dequantized weight):
//
//   Q8_0:   w[i]    = fp16_to_fp32(d) * qs[i]                                   i in [0,32)
//   IQ4_NL: w[i]    = fp16_to_fp32(d) * kvalues_iq4nl[nibble(i)]                i in [0,32)
//           nibble(i) = qs[i % 16] low half if i < 16 else high half of qs[i-16]
//           (byte j low nibble -> element j, high nibble -> element j+16)
//   IQ3_S:  w[i]    = fp16_to_fp32(d) * ls(g) * sign(i) * grid_byte(i)          i in [0,256)
//           g        = i / 32             32-weight group index in [0,8)
//           ls(g)    = 1 + 2*nibble(g)    odd integer in {1,3,...,31}
//           nibble(g)= scales[g/2] low half if g even else high half
//           sign(i)  = -1 if bit (i%8) of signs[g*4 + (i%32)/8] set else +1
//           grid     = iq3s_grid[idx]     4 positive odd bytes in {1,3,...,15}
//           idx      = qs[g*8 + e] | bit e of qh[g] as bit 8 (9-bit index)
//           e        = 2*((i%32)/8) + ((i%8) >= 4 ? 1 : 0)   grid entry in group
//           lane     = i % 4                             byte lane inside entry
//
// The IQ3_S element-to-bit mapping above was verified three ways: against the CPU
// reference decoder ggml_vec_dot_iq3_s_q8_K_generic (quants.c:1142-1196), against the
// CUDA decoder vec_dot_iq3_s_q8_1 (vecdotq.cuh:1274-1311), and against the encoder
// side effect that every produced block must decode. See FORMAT-NOTES.md.

#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>

namespace ember::gguf {

// ---- format constants ----------------------------------------------------

inline constexpr int QK8_0   = 32;   // weights per Q8_0 block
inline constexpr int QK4_NL  = 32;   // weights per IQ4_NL block
inline constexpr int QK_K    = 256;  // weights per IQ3_S superblock

inline constexpr int Q8_0_BLOCK_BYTES   = 34;   // 2 fp16 scale + 32 int8
inline constexpr int IQ4_NL_BLOCK_BYTES = 18;   // 2 fp16 scale + 16 nibble bytes
inline constexpr int IQ3_S_BLOCK_BYTES  = 110;  // 2 + 64 + 8 + 32 + 4

inline constexpr double Q8_0_BPW   = 8.5;      // bits per weight
inline constexpr double IQ4_NL_BPW = 4.5;
inline constexpr double IQ3_S_BPW  = 3.4375;

// ---- fp16 (IEEE binary16) bit-exact conversion ----------------------------
//
// fp16 -> fp32 is exact (every binary16 value is representable in binary32).
// fp32 -> fp16 uses round-to-nearest-even with correct subnormal/overflow handling,
// matching ggml's GGML_FP32_TO_FP16 table/compute semantics for finite inputs.
// These are pure bit manipulations; no floating-point rounding ambiguity exists.

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    const uint32_t exp  = (h >> 10) & 0x1F;
    const uint32_t mant = h & 0x03FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign; // +-0
        } else {
            // subnormal fp16: value = mant * 2^-24. Normalize: highest set bit of
            // mant at position p (0..9) gives value 1.f * 2^(p-24); fp32 exponent
            // field is 127 + (p-24) = 103 + p.
            int p = 9;
            while (((mant >> p) & 1u) == 0) --p;
            const uint32_t exp32 = (uint32_t)(103 + p);
            // fraction: mant bits below bit p, aligned to the fp32 mantissa top
            const uint32_t frac = (mant & ((1u << p) - 1u)) << (10 - p);
            bits = sign | (exp32 << 23) | (frac << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13); // inf/nan
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    static_assert(sizeof(f) == sizeof(bits));
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    const int exp32 = (int)((x >> 23) & 0xFF) - 127 + 15;
    const uint32_t mant = x & 0x007FFFFFu;
    if ((x & 0x7FFFFFFFu) == 0) return (uint16_t)sign;            // +-0
    if (exp32 >= 31) {
        // overflow: inf (ggml's table-based conversion also saturates to inf)
        if (((x >> 23) & 0xFF) == 0xFF && mant != 0) {
            return (uint16_t)(sign | 0x7E00u);                    // nan payload flattened
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp32 <= 0) {
        // subnormal fp16 or zero; shift mantissa with round-to-nearest-even
        if (exp32 < -10) return (uint16_t)sign;                   // too small
        const uint32_t full = mant | 0x00800000u;                 // restore hidden bit
        const int shift = 14 - exp32;                             // 13..24
        uint32_t m = full >> shift;
        const uint32_t rem = full & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1))) ++m;
        return (uint16_t)(sign | m);
    }
    // normal fp16, round-to-nearest-even on the 13 dropped bits
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1))) {
        ++m;
        if (m == 0x0400u) {                                       // mantissa carry
            m = 0;
            return (uint16_t)(sign | ((uint32_t)(exp32 + 1) << 10));
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp32 << 10) | m);
}

// ---- block layouts ---------------------------------------------------------
//
// The structs below document the byte order. They are never used for direct
// reinterpret casts in decode code (alignment); accessors read bytes explicitly.

// Q8_0: offset 0: fp16 scale d; offset 2: 32 signed int8 quants, element order.
struct alignas(1) block_q8_0_layout {
    uint8_t d[2];      // little-endian fp16
    int8_t  qs[32];    // w[i] = fp16(d) * qs[i]
};
static_assert(sizeof(block_q8_0_layout) == Q8_0_BLOCK_BYTES);

// IQ4_NL: offset 0: fp16 scale d; offset 2: 16 bytes, each holding two nibbles.
// byte j bits 0-3 -> element j; byte j bits 4-7 -> element j+16.
struct alignas(1) block_iq4_nl_layout {
    uint8_t d[2];
    uint8_t qs[16];
};
static_assert(sizeof(block_iq4_nl_layout) == IQ4_NL_BLOCK_BYTES);

// IQ3_S superblock, 256 weights, offsets:
//   0      fp16 super scale d
//   2..65  qs[64]    low 8 bits of the 9-bit grid index, one byte per 4 weights,
//                    group g consumes qs[g*8 .. g*8+7]
//   66..73 qh[8]     bit e of qh[g] is the 9th bit of grid index (g*8+e)
//   74..105 signs[32] bit (i%8) of byte g*4+(i%32)/8 set => weight i negative
//   106..109 scales[4] byte g/2 low nibble g even / high nibble g odd,
//                    group multiplier ls = 1+2*nibble in {1..31 odd}
struct alignas(1) block_iq3_s_layout {
    uint8_t d[2];
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
static_assert(sizeof(block_iq3_s_layout) == IQ3_S_BLOCK_BYTES);
static_assert(offsetof(block_iq3_s_layout, qs)     == 2);
static_assert(offsetof(block_iq3_s_layout, qh)     == 66);
static_assert(offsetof(block_iq3_s_layout, signs)  == 74);
static_assert(offsetof(block_iq3_s_layout, scales) == 106);

// ---- geometry helpers ------------------------------------------------------

// number of blocks in a row of n elements; n must be a multiple of the block size
// (GGUF rows of the target model always are: 2304 = 9*256 = 72*32, 1152 = 36*32).

inline constexpr int64_t blocks_per_row(int64_t n, int qk) {
    return n / qk;
}

inline constexpr int64_t row_bytes_q8_0(int64_t n)   { return n / QK8_0  * Q8_0_BLOCK_BYTES; }
inline constexpr int64_t row_bytes_iq4_nl(int64_t n) { return n / QK4_NL * IQ4_NL_BLOCK_BYTES; }
inline constexpr int64_t row_bytes_iq3_s(int64_t n)  { return n / QK_K   * IQ3_S_BLOCK_BYTES; }

} // namespace ember::gguf
