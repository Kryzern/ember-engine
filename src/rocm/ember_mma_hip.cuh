#pragma once
// AMD lacks the mma.sync instructions the kernels rely on. WMMA's 16x16x16 tiles do not match their fragment
// layouts, so these stand-ins use ordinary ALUs.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#define EMBER_HD __device__ __forceinline__
#include "ember_mma_layout.h"

namespace ember::rocm {

__device__ __forceinline__ uint32_t wave_read(uint32_t v, int src) { return __shfl(v, src, 32); }

__device__ __forceinline__ float half_lo(uint32_t v) { return __half2float(__ushort_as_half((uint16_t)(v & 0xFFFFu))); }
__device__ __forceinline__ float half_hi(uint32_t v) { return __half2float(__ushort_as_half((uint16_t)(v >> 16))); }

// mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int sa = mma_a_lane(lane, t), s0 = mma_b_lane(lane, t, 0), s1 = mma_b_lane(lane, t, 1);
        const uint32_t ra0 = wave_read(a0, sa), ra1 = wave_read(a1, sa);
        const uint32_t ra2 = wave_read(a2, sa), ra3 = wave_read(a3, sa);
        const uint32_t x0 = wave_read(b0, s0), x1 = wave_read(b1, s0);
        const uint32_t y0 = wave_read(b0, s1), y1 = wave_read(b1, s1);
        // k = {2t, 2t+1} from a0/a1 and x0; k = {2t+8, 2t+9} from a2/a3 and x1
        d0 += half_lo(ra0) * half_lo(x0) + half_hi(ra0) * half_hi(x0) + half_lo(ra2) * half_lo(x1) + half_hi(ra2) * half_hi(x1);
        d1 += half_lo(ra0) * half_lo(y0) + half_hi(ra0) * half_hi(y0) + half_lo(ra2) * half_lo(y1) + half_hi(ra2) * half_hi(y1);
        d2 += half_lo(ra1) * half_lo(x0) + half_hi(ra1) * half_hi(x0) + half_lo(ra3) * half_lo(x1) + half_hi(ra3) * half_hi(x1);
        d3 += half_lo(ra1) * half_lo(y0) + half_hi(ra1) * half_hi(y0) + half_lo(ra3) * half_lo(y1) + half_hi(ra3) * half_hi(y1);
    }
}

// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
__device__ __forceinline__ void mma_m16n8k32_s8(
    int (&c)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    const int lane = threadIdx.x & 31;
    auto dot = [](uint32_t a, uint32_t b) {
        int sum = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) sum += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
        return sum;
    };
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int sa = mma_a_lane(lane, t), s0 = mma_b_lane(lane, t, 0), s1 = mma_b_lane(lane, t, 1);
        const uint32_t ra0 = wave_read(a0, sa), ra1 = wave_read(a1, sa);
        const uint32_t ra2 = wave_read(a2, sa), ra3 = wave_read(a3, sa);
        const uint32_t x0 = wave_read(b0, s0), x1 = wave_read(b1, s0);
        const uint32_t y0 = wave_read(b0, s1), y1 = wave_read(b1, s1);
        c[0] += dot(ra0, x0) + dot(ra2, x1);
        c[1] += dot(ra0, y0) + dot(ra2, y1);
        c[2] += dot(ra1, x0) + dot(ra3, x1);
        c[3] += dot(ra1, y0) + dot(ra3, y1);
    }
}

} // namespace ember::rocm
