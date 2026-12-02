// E29 shared device helpers for exact GGUF GEMV experiments.
// Integer arithmetic and the pinned fp32 scale-application order are the same as
// E15/E22: round dw*da first, then multiply by the integer sum. All fast-path
// kernels keep the lane-strided unit assignment and xor-butterfly reduction order.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "../../gguf/cuda/gguf_decode_opt.cuh"

namespace ember::gemv2 {

using ember::gguf::e22::fp16b_to_fp32;
using ember::gguf::e22::rd32_shf;
using ember::gguf::e22::scaled_contrib;

__device__ __forceinline__ float warp_reduce_f32(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    return v;
}

// Read four bytes beginning at an even byte address without reading outside those
// four bytes. GGUF row/block starts in the target formats are always even, but not
// always 4-aligned. The two-halfword path costs one extra load only when needed.
__device__ __forceinline__ uint32_t ldg32_even(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if ((a & 3u) == 0) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    const uint32_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return lo | (hi << 16);
}

__device__ __forceinline__ uint16_t ldg16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t act_qword(const uint8_t* aq8, int unit, int word) {
    // q8_1 blocks are 36 bytes and the quant payload starts at byte 4, so every
    // 4-byte quant word here is naturally aligned when aq8 itself is 4-aligned.
    return *reinterpret_cast<const uint32_t*>(aq8 + unit*36 + 4 + 4*word);
}

__device__ __forceinline__ float act_scale(const uint8_t* aq8, int unit) {
    return fp16b_to_fp32(ldg16(aq8 + unit*36));
}

// iq4_nl codebook in four packed registers. Values are exactly the GGUF table.
struct iq4nl_lut { uint32_t w0, w1, w2, w3; };

__device__ __forceinline__ constexpr iq4nl_lut make_iq4nl_lut() {
    const int8_t kv[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    iq4nl_lut t;
    uint32_t w[4] = {0,0,0,0};
    for (int i = 0; i < 16; ++i) w[i/4] |= (uint32_t)(uint8_t)kv[i] << (8*(i%4));
    t.w0 = w[0]; t.w1 = w[1]; t.w2 = w[2]; t.w3 = w[3];
    return t;
}

// MXFP4 E2M1 codebook scaled by 2x (exact integers: {0, 0.5, 1, 1.5, 2, 3, 4, 6} * +-2).
__device__ __forceinline__ constexpr iq4nl_lut make_mxfp4_lut() {
    const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    iq4nl_lut t;
    uint32_t w[4] = {0,0,0,0};
    for (int i = 0; i < 16; ++i) w[i/4] |= (uint32_t)(uint8_t)kv[i] << (8*(i%4));
    t.w0 = w[0]; t.w1 = w[1]; t.w2 = w[2]; t.w3 = w[3];
    return t;
}

// Exact GGML E8M0 scale divided by 2 (cancels the 2x factor in make_mxfp4_lut).
__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = (uint32_t)(x - 1) << 23;
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t iq4nl_gather4x16(iq4nl_lut t, uint32_t sel16) {
    const uint32_t safe = sel16 & 0x00007777u;
    const uint32_t lo = __byte_perm(t.w0, t.w1, safe);
    const uint32_t hi = __byte_perm(t.w2, t.w3, safe);
    const uint32_t bit3 = (sel16 >> 3) & 0x00001111u;
    const uint32_t sel2 = 0x00003210u + bit3*4u;
    return __byte_perm(lo, hi, sel2);
}

// Exact iq3_s sign injection. Bit positions 7/15/23/31 receive exactly one
// contribution in the spread multiply, so there are no carries; this is the same
// integer value as the lane-wise conditional negation.
__device__ __forceinline__ int32_t iq3s_entry_dot_v3(const uint32_t* grid_base, uint32_t idx,
                                                     uint32_t signs4, uint32_t av, int32_t sumi) {
    const uint32_t grid = grid_base[idx];
    const uint32_t t = (signs4 * 0x10204080u) & 0x80808080u;
    const uint32_t c = t >> 7;
    const uint32_t m = c * 0xFFu;
    const uint32_t signed_grid = (grid ^ m) + c;
    return __dp4a((int)signed_grid, (int)av, sumi);
}

// Coalesced u32 copy of a contiguous span into shared memory. Source must be
// 4-aligned; row-block batched GGUF spans satisfy that in the target geometry.
__device__ __forceinline__ void stage_span_u32(uint32_t* __restrict__ dst32, const uint8_t* __restrict__ src, int64_t bytes) {
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int64_t nwords = bytes >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
    int64_t i = tid;
    for (; i + 3*nt < nwords; i += 4*nt) {
        const uint32_t a = src32[i];
        const uint32_t b = src32[i + nt];
        const uint32_t c = src32[i + 2*nt];
        const uint32_t d = src32[i + 3*nt];
        dst32[i] = a; dst32[i + nt] = b; dst32[i + 2*nt] = c; dst32[i + 3*nt] = d;
    }
    for (; i < nwords; i += nt) dst32[i] = src32[i];
    for (int64_t t = (nwords << 2) + tid; t < bytes; t += nt) {
        reinterpret_cast<uint8_t*>(dst32)[t] = src[t];
    }
}

} // namespace ember::gemv2
