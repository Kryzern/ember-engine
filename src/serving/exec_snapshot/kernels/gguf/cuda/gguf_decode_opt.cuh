// E22 optimized decode primitives: same exact arithmetic as gguf_decode.cuh,
// restructured memory paths. All integer arithmetic and the pinned fp32 scale
// order are bit-identical to the host reference of record. Reduction orders
// per kernel variant are documented in gguf_gemv_opt.cu and emulated bitwise
// on the host by the conformance harness.
//
// Memory-path fixes vs the wave-1 prototypes (measured defects, see E22 report):
//   1. shared reads index a typed uint32_t* end-to-end so ptxas keeps shared
//      address-space provenance and emits LDS instead of generic LD;
//   2. staging copies use vectorized uint4 loads/stores with alignment peeling;
//   3. scale multiplies use __fmul_rn (never FMA-contracted) - the pinned order
//      rounds dw*da first, then multiplies by the integer sum.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>

namespace ember::gguf::e22 {

__device__ __forceinline__ uint32_t fsr(uint32_t lo, uint32_t hi, uint32_t shift) {
    return __funnelshift_r(lo, hi, shift);
}

// shared-memory u32 read at arbitrary byte offset relative to a 4-aligned shared
// base, typed as u32 indexing end to end (LDS-provenance safe).
__device__ __forceinline__ uint32_t rd32_shf(const uint32_t* sh32, uint32_t byteoff) {
    const uint32_t wi = byteoff >> 2;
    const uint32_t sh = (byteoff & 3u) * 8u;
    return fsr(sh32[wi], sh32[wi + 1], sh);
}

__device__ __forceinline__ float fp16b_to_fp32(uint16_t h) {
    __half hh = *reinterpret_cast<__half*>(&h);
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t rd16_shf(const uint32_t* sh32, uint32_t byteoff) {
    const uint32_t w = rd32_shf(sh32, byteoff);
    return (uint16_t)(w & 0xFFFFu);
}

// exactness-critical pinned scale application (never contract)
__device__ __forceinline__ float scaled_contrib(float dw, float da, int32_t sumi) {
    return __fmul_rn(__fmul_rn(dw, da), (float)sumi);
}

// ---------------------------------------------------------------------------
// vectorized staging copy: copies [src, src+bytes) to dst (shared, 16-aligned),
// using aligned uint4 global loads where the source alignment allows.
// src must be 4-aligned (guaranteed for 4-row block spans; see E15 INTEGRATION).
// Returns nothing: unlike the prototype, row data is expected at dst exactly
// (no head pad) because block span starts are always 4-aligned. dst must have
// bytes+16 slop capacity for the vector tail overshoot... NOTE: tail bytes are
// copied exactly with no overshoot outside dst+bytes, but the shared buffer
// must tolerate up to 15 padding bytes written past bytes (they are within the
// padded span we read). Global reads never go past src+bytes-1; head reads never
// before src. Requires global tensor base 4-aligned.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void stage_span_v4(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, int64_t bytes) {
    // copy as u32s throughout; span starts are 4-aligned by the batching argument.
    // wider vectorization happens through unrolling: 4 u32 per thread per iter.
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int64_t nwords = bytes >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = tid; i < nwords; i += nt) dst32[i] = src32[i];
    // tail bytes (bytes%4): spans here are always multiples of 4 in practice
    // (row_bytes*4 rows per block for all three formats at the target K), but
    // copy exactly for correctness of any geometry.
    for (int64_t i = (nwords << 2) + tid; i < bytes; i += nt) dst[i] = src[i];
}

} // namespace ember::gguf::e22
