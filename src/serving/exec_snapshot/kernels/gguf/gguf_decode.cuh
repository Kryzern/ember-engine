// ember::gguf device decode - sm_120a inline decode primitives for Q8_0, IQ4_NL, IQ3_S.
//
// These are fresh implementations written from the format specification in
// src/formats/gguf/gguf_types.hpp. They compute the SAME integer arithmetic as the
// host reference of record (src/formats/gguf/vecdot.cpp): integer products are
// exact in int32; per-block/group fp32 scale application uses the pinned operation
// order scale_product * (float)integer_sum.
//
// ALIGNMENT CONTRACT (same as host): block bytes are only guaranteed byte-aligned.
// Inside a contiguous row, block N of a Q8_0 row starts at byte 34*N (2-aligned,
// not 4-aligned). All decode functions here take a pointer to the block's first
// byte in SHARED MEMORY, where byte-granular access is free, or in global memory
// accessed through alignment-safe u16 assembly. The GEMV kernels stage row bytes
// in shared memory with aligned wide cooperative loads; decode then runs from
// shared memory with no alignment constraints.
//
// COST DOCUMENTATION (per 32 weights, sm_120a, prototype design targets):
//
//   Q8_0 (34 bytes):
//     traffic 34 B; dp4a count 8; decode arithmetic ~zero (raw int8 lanes).
//     Per-lane cost when processing one block: 1 u16 scale load + 8 u32 shared
//     reads + 8 dp4a + 2 fp16/fp32 converts + 2 fp32 mults ~= 21 instructions
//     plus loop indexing. bytes/instruction ratio is the best of the three
//     formats (A40 measured llama.cpp at 36 instr/16B for its kernel).
//
//   IQ4_NL (18 bytes):
//     traffic 18 B; dp4a count 8; decode = 16-entry register-resident codebook.
//     Prototype uses a 16-byte LUT in one u32x4 register set gathered by PRMT:
//     8 PRMT per int32 of nibbles (covers 8 weights), x4 int32 per block
//     = 32 PRMT + 8 dp4a + scale ops per 32 weights. A40's floor estimate
//     ~45-50 instr/16B including loads.
//
//   IQ3_S (13.75 bytes per 32 weights):
//     traffic 13.75 B; dp4a count 8 per 32 weights; decode = 512-entry grid LUT
//     (2 KB, staged in shared memory) + 9th-bit merge + per-lane sign injection.
//     Per grid entry (4 weights): 1 LDS lookup + index merge (~3 ops) + sign mask
//     construction (~4 ops) + xor/sub sign application (2 ops) + 1 dp4a.
//     A40 floor estimate 55-60 instr/32 weights; measured llama.cpp production
//     kernel is 185. The xor/sub sign application replaces the vcmpne4/vsub4
//     emulation (which compiles to longer LOP3/IADD sequences on sm_120).
//
// ACTIVATION FORMAT: all three GEMV kernels consume activations in the ggml q8_1
// block format (36 B per 32 elements: fp16 scale d, fp16 row-sum s, 32 int8).
// The quantization kernel in gguf_gemv.cu reproduces the reference semantics
// exactly (amax/127 with fp32 division, roundf half-away-from-zero).

#pragma once

#include <cstdint>
#ifdef EMBER_GGUF_HOST_TESTING
#include "cuda_host_shims.hpp"   // test-only host emulations of the CUDA intrinsics
#else
#include <cuda_fp16.h>
#endif

namespace ember::gguf::dev {

// ---- small device helpers -----------------------------------------------------

__device__ __forceinline__ uint32_t ldg_u32(const uint8_t* p) {
    // alignment-safe assembly of 4 bytes; used only where 4-byte alignment is not
    // guaranteed. compiles to byte or u16 loads depending on static knowledge.
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ float fp16_bits_to_fp32(uint16_t h) {
    // exact bit expansion; identical result to __half2float on all inputs
    __half hh = *reinterpret_cast<__half*>(&h);
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t load_le16_sh(const uint8_t* p) {
    return (uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

// shared-memory u32 read at arbitrary byte offset. Two implementations:
//
// rd32_sh_unaligned: byte-wise assembly (4 LDS.U8 + 3-4 SHF/OR). Always safe.
// rd32_sh: aligned-word extraction - reads the two aligned u32 words covering
//   the 4 bytes and funnel-shifts. Cost 2 LDS.32 + 1 SHF plus the align
//   computation, and in the unrolled decode loops the overlapping aligned words
//   of consecutive reads are CSE'd by the compiler, approaching 1 LDS + 1 SHF
//   per word. Reads up to 3 bytes past the end of the logical span, always
//   inside the padded shared staging buffer (the staging contract reserves
//   +3 slop bytes; allocation adds more).
// Both are exercised by the host validation test; results are bit-identical.

__device__ __forceinline__ uint32_t rd32_sh_unaligned(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ uint32_t funnelshift_r(uint32_t lo, uint32_t hi, uint32_t shift) {
#ifdef EMBER_GGUF_HOST_TESTING
    // host emulation of the funnel shift semantics used below (shift in [0,32))
    if (shift == 0) return lo;
    return (uint32_t)((((uint64_t)hi << 32) | lo) >> shift);
#else
    return __funnelshift_r(lo, hi, shift);
#endif
}

__device__ __forceinline__ uint32_t rd32_sh(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~(uintptr_t)3;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(a);
    const uint32_t shift = (uint32_t)((reinterpret_cast<uintptr_t>(p) - a) * 8);
    return funnelshift_r(w[0], w[1], shift);
}

// ---- q8_1 activation access ---------------------------------------------------
// layout: bytes 0-1 fp16 d, 2-3 fp16 s, 4..35 int8 quants.

__device__ __forceinline__ float q8_1_scale(const uint8_t* a) {
    return fp16_bits_to_fp32(load_le16_sh(a));
}

__device__ __forceinline__ uint32_t q8_1_quants_word(const uint8_t* a, int word) {
    // word in [0,8): 4 activation quants as packed bytes, lane 0 = element 4*word
    return rd32_sh(a + 4 + 4*word);
}

// ---- Q8_0 ---------------------------------------------------------------------
// One lane decodes+dot one full block (32 weights). Returns the fp32 block
// contribution scale_product * integer_sum, bit-identical to the host reference
// dot_q8_0_q8_1_block. wblock: block bytes (34) in shared memory.
// aq8: activation q8_1 block (36 B) in shared memory.

// exactness note (E22, measured): the per-block contribution must round dw*da
// and (dw*da)*sumi as two separate fp32 multiplies before the accumulator add.
// Written with __fmul_rn so nvcc -fmad cannot contract the final multiply into
// the caller's accumulator FMA (which changes bits and broke bitwise parity in
// the first GPU conformance run). Never contract these.
__device__ __forceinline__ float scaled_contrib(float dw, float da, int32_t sumi) {
    return __fmul_rn(__fmul_rn(dw, da), (float)sumi);
}

__device__ __forceinline__ float dot_q8_0_block_sh(const uint8_t* wblock, const uint8_t* aq8) {
    int32_t sumi = 0;
#pragma unroll
    for (int word = 0; word < 8; ++word) {
        const uint32_t wv = rd32_sh(wblock + 2 + 4*word);
        const uint32_t av = q8_1_quants_word(aq8, word);
        sumi = __dp4a((int)wv, (int)av, sumi);
    }
    const float dw = fp16_bits_to_fp32(load_le16_sh(wblock));
    const float da = q8_1_scale(aq8);
    return scaled_contrib(dw, da, sumi);
}

// ---- IQ4_NL -------------------------------------------------------------------
// Codebook in registers: the 16 int8 values packed into 4 u32 words passed as a
// struct so the compiler keeps them in registers. Lookup: PRMT-based gather.
// kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}

struct iq4nl_lut {
    uint32_t w0, w1, w2, w3;
};

__device__ __forceinline__ constexpr iq4nl_lut make_iq4nl_lut() {
    // bytes 0-3, 4-7, 8-11, 12-15 of the codebook in little-endian lane order
    const int8_t kv[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    iq4nl_lut t;
    uint32_t w[4] = {0,0,0,0};
    for (int i = 0; i < 16; ++i) {
        w[i/4] |= (uint32_t)(uint8_t)kv[i] << (8*(i%4));
    }
    t.w0 = w[0]; t.w1 = w[1]; t.w2 = w[2]; t.w3 = w[3];
    return t;
}

// Gather 4 codebook bytes for 4 table indices held in the low 16 bits of sel16
// as four 4-bit fields (index i at bits 4i..4i+3). The nibble positions line up
// with PRMT selector positions exactly, but index bit 3 must not leak into the
// PRMT replicate-mode bit, so the lookup proceeds in two table halves with a
// final select: 3 PRMT per 4 indices.
__device__ __forceinline__ uint32_t iq4nl_gather4x16(iq4nl_lut t, uint32_t sel16) {
    const uint32_t safe = sel16 & 0x00007777u;          // clear replicate-mode bits
    const uint32_t lo = __byte_perm(t.w0, t.w1, safe);  // entries 0-7 by low 3 bits
    const uint32_t hi = __byte_perm(t.w2, t.w3, safe);  // entries 8-15 by low 3 bits
    // select hi where index bit3 set: bit3 of nibble i -> the 4's bit of nibble i
    const uint32_t bit3 = (sel16 >> 3) & 0x00001111u;
    const uint32_t sel2 = 0x00003210u + bit3*4u;        // nibble i becomes i+4 (hi byte i)
    return __byte_perm(lo, hi, sel2);
}

// one lane decodes+dot one full 32-weight block from shared memory.
// Element mapping: byte j low nibble -> element j; high nibble -> element j+16.
// A u32 of 4 nibble bytes holds 8 indices as 8 consecutive hex digits in the
// interleaved order [lo(4w), hi(4w), lo(4w+1), hi(4w+1), ...]. The table lookup
// is order-agnostic; pairing with activations is fixed by a final permutation
// that separates the interleaving into contiguous element order.
__device__ __forceinline__ float dot_iq4_nl_block_sh(const uint8_t* wblock, const uint8_t* aq8, iq4nl_lut lut) {
    int32_t sumi = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t nb = rd32_sh(wblock + 2 + 4*w); // 4 bytes = 8 nibbles
        // hex digits of nb: [lo0,hi0,lo1,hi1,lo2,hi2,lo3,hi3] for elements
        // 4w+0..3 (lo) and 16+4w+0..3 (hi)
        const uint32_t g0 = iq4nl_gather4x16(lut, nb);        // lanes: lo0,hi0,lo1,hi1
        const uint32_t g1 = iq4nl_gather4x16(lut, nb >> 16);  // lanes: lo2,hi2,lo3,hi3
        // separate interleaving: vlo = elements 4w+0..3 in byte lanes 0..3,
        // vhi = elements 16+4w+0..3. selector nibbles count source bytes 0-7
        // across {g0,g1}: lo bytes at 0,2,4,6 and hi bytes at 1,3,5,7.
        const uint32_t vlo = __byte_perm(g0, g1, 0x6420);
        const uint32_t vhi = __byte_perm(g0, g1, 0x7531);
        const uint32_t alo = q8_1_quants_word(aq8, w);       // elements 4w..4w+3
        const uint32_t ahi = q8_1_quants_word(aq8, w + 4);   // elements 16+4w..
        sumi = __dp4a((int)vlo, (int)alo, sumi);
        sumi = __dp4a((int)vhi, (int)ahi, sumi);
    }
    const float dw = fp16_bits_to_fp32(load_le16_sh(wblock));
    const float da = q8_1_scale(aq8);
    return scaled_contrib(dw, da, sumi);
}

// ---- IQ3_S ---------------------------------------------------------------------
// Grid table: 512 entries x 4 positive odd bytes, staged in shared memory by the
// kernel (2 KB). Decode unit for one lane: one grid entry (4 weights).
// Inputs: qs byte (low 8 bits of index), qh bit for this entry (0/1 as bit 8),
// the 4 sign bits for lanes 0-3 in bits 0-3 of signs4, the grid table in shared,
// and the 4 activation quants packed in av.
// Returns dp4a-added integer dot contribution of the 4 weights.

__device__ __forceinline__ int32_t iq3_s_entry_dot(
        const uint32_t* grid_sh, uint32_t qs_byte, uint32_t qh_bit8,
        uint32_t signs4, uint32_t av, int32_t sumi) {
    const uint32_t idx = (qs_byte & 0xFFu) | qh_bit8;
    const uint32_t grid = grid_sh[idx];                 // 4 positive bytes in lanes
    // Per-lane sign injection without the (emulated on sm_120) SIMD byte
    // instructions. Per lane: -v == (v ^ 0xFF) + 1 in two's complement byte
    // arithmetic, and +v == v ^ 0x00 + 0. So with m = 0xFF in negative lanes:
    //   signed = (grid ^ m) + (m & 0x01010101)
    // The increment never carries across lanes: negative lanes hold grid bytes
    // v in [1,15] so (v^0xFF) in [240,254], +1 stays < 256; positive lanes add 0.
    // Cost: 1 XOR + 1 AND + 1 IADD (plus mask construction), versus the longer
    // LOP3/IADD expansion the compiler emits for __vsub4 on this arch.
    uint32_t m = 0;
    m |= (signs4 & 1u) ? 0x000000FFu : 0u;
    m |= (signs4 & 2u) ? 0x0000FF00u : 0u;
    m |= (signs4 & 4u) ? 0x00FF0000u : 0u;
    m |= (signs4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t signed_grid = (grid ^ m) + (m & 0x01010101u);
    return __dp4a((int)signed_grid, (int)av, sumi);
}

__device__ __forceinline__ float dot_iq3_s_group_sh(
        const uint8_t* sb,      // superblock base (110 B) in shared memory
        int g,                  // group index inside superblock [0,8)
        const uint8_t* aq8g,    // activation q8_1 block for this group
        const uint32_t* grid_sh) {
    // group g covers entries e in [0,8): entries map to qs bytes sb[2 + g*8 + e],
    // qh bits of sb[66+g], sign byte sb[74+g*4+l] per 8-weight chunk l.
    const uint8_t* qsbase = sb + 2 + g*8;
    const uint32_t qhb = sb[66 + g];
    int32_t gsum = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t signbyte = sb[74 + g*4 + l];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int e = 2*l + half;
            const uint32_t idxlo = qsbase[e];
            const uint32_t qhi = ((qhb >> e) & 1u) << 8;
            // sign bits for this entry's 4 lanes: bits half*4 .. half*4+3 of signbyte
            const uint32_t signs4 = (signbyte >> (half*4)) & 0xFu;
            const uint32_t av = q8_1_quants_word(aq8g, l*2 + half);
            gsum = iq3_s_entry_dot(grid_sh, idxlo, qhi, signs4, av, gsum);
        }
    }
    // odd integer multiplier for this group
    const uint32_t nib = (g & 1) ? (sb[106 + g/2] >> 4) : (sb[106 + g/2] & 0x0F);
    const int ls = 1 + 2*(int)nib;
    const float dw = fp16_bits_to_fp32(load_le16_sh(sb));
    const float da = q8_1_scale(aq8g);
    return scaled_contrib(dw, da, gsum * ls);
}


// copy [src, src+bytes) into dst (shared) using aligned u32 loads on both sides.
// To keep both sides word-aligned, the copy covers the padded global span
// [src - head_pad, src + bytes) where head_pad = src & 3; the requested bytes
// then live at dst + head_pad. Returns head_pad.
// Memory-safety contract:
//   - no read ever goes past src + bytes: full words are entirely inside the
//     padded span and the tail is copied byte-wise;
//   - reads up to 3 bytes before src must be valid memory. This holds when the
//     weights base pointer is 4-byte aligned (GGUF tensor data is 32-byte
//     aligned in the file format, and the artifact must preserve at least
//     4-byte alignment): for row 0 the aligned-down start coincides with or
//     follows the base, and for later rows the head bytes belong to the
//     previous row of the same tensor.
//   - dst must be 4-byte aligned (extern shared memory is 16-byte aligned) and
//     have room for bytes + head_pad + 3 slop bytes.
__device__ __forceinline__ int stage_bytes(
        uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, int64_t bytes) {
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int head_pad = (int)(reinterpret_cast<uintptr_t>(src) & 3);
    const uint8_t* asrc = src - head_pad;
    const int64_t total = bytes + head_pad;
    const int64_t nwords = total / 4;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(asrc);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = tid; i < nwords; i += nt) dst32[i] = src32[i];
    for (int64_t i = nwords*4 + tid; i < total; i += nt) dst[i] = asrc[i];
    return head_pad;
}


} // namespace ember::gguf::dev
