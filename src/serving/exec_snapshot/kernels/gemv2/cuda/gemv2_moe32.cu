// E32 grouped-MoE bandwidth experiments (sm_120a).
//
// All kernels keep the E15/E22/E29 arithmetic contract: integer dp4a decode is
// exact, each row keeps the same lane-strided fp32 unit order, and the same
// xor-butterfly reduction order. Multi-row variants only give one warp several
// independent row accumulators; they do not change the per-row order.

#include <cstdint>
#include <cuda_runtime.h>

#include "gemv2_common.cuh"
#include "../../gguf/gguf_tables_device.cuh"

namespace ember::gemv2 {

constexpr int MOE32_WARPS = 4;

template <int R>
__device__ __forceinline__ void reduce_rows_xor(float (&acc)[R], float* __restrict__ y, int64_t row0, int lane) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
#pragma unroll
        for (int j = 0; j < R; ++j) acc[j] += __shfl_xor_sync(0xFFFFFFFFu, acc[j], mask);
    }
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < R; ++j) y[row0 + j] = acc[j];
    }
}

template <int R>
__device__ __forceinline__ void row_offsets(int64_t (&roff)[R], int64_t stride) {
#pragma unroll
    for (int j = 0; j < R; ++j) roff[j] = (int64_t)j*stride;
}

// ---------------------------------------------------------------------------
// IQ4_NL native GGUF layout, R adjacent rows per warp.
// rows_per_expert must be divisible by R; the production value 2304 is.
// ---------------------------------------------------------------------------

template <int R>
__global__ void gemv_iq4nl_grouped_native_mr(const uint8_t* __restrict__ weights, int64_t row_bytes,
                                             const uint8_t* __restrict__ aq8, int64_t act_stride,
                                             int64_t K, float* __restrict__ y,
                                             int64_t rows_per_expert,
                                             const int* __restrict__ expert_ids, int nexp) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int64_t wid = (int64_t)blockIdx.x*(blockDim.x/32) + warp;
    const int64_t nwarp = (int64_t)gridDim.x*(blockDim.x/32);
    const int64_t groups_per_expert = rows_per_expert/R;
    const int64_t total_groups = groups_per_expert*nexp;
    const int units = (int)(K/32);
    constexpr iq4nl_lut lut = make_iq4nl_lut();

    int64_t roff[R];
    row_offsets<R>(roff, row_bytes);

    for (int64_t rg = wid; rg < total_groups; rg += nwarp) {
        const int eslot = (int)(rg / groups_per_expert);
        const int64_t eg = rg - (int64_t)eslot*groups_per_expert;
        const int64_t row_in = eg*R;
        const int64_t row0 = (int64_t)eslot*rows_per_expert + row_in;
        const int expert = expert_ids[eslot];
        const uint8_t* wbase = weights + (int64_t)expert*rows_per_expert*row_bytes + row_in*row_bytes;
        const uint8_t* act = aq8 + (int64_t)eslot*act_stride;

        float acc[R];
#pragma unroll
        for (int j = 0; j < R; ++j) acc[j] = 0.0f;

        for (int u = lane; u < units; u += 32) {
            int32_t sumi[R];
#pragma unroll
            for (int j = 0; j < R; ++j) sumi[j] = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t alo = act_qword(act, u, w);
                const uint32_t ahi = act_qword(act, u, w + 4);
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    const uint8_t* wb = wbase + roff[j] + u*18;
                    const uint32_t nb = ldg32_even(wb + 2 + 4*w);
                    const uint32_t g0 = iq4nl_gather4x16(lut, nb);
                    const uint32_t g1 = iq4nl_gather4x16(lut, nb >> 16);
                    const uint32_t vlo = __byte_perm(g0, g1, 0x6420);
                    const uint32_t vhi = __byte_perm(g0, g1, 0x7531);
                    sumi[j] = __dp4a((int)vlo, (int)alo, sumi[j]);
                    sumi[j] = __dp4a((int)vhi, (int)ahi, sumi[j]);
                }
            }
            const float da = act_scale(act, u);
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const uint8_t* wb = wbase + roff[j] + u*18;
                const float dw = fp16b_to_fp32(ldg16(wb));
                acc[j] += scaled_contrib(dw, da, sumi[j]);
            }
        }
        reduce_rows_xor<R>(acc, y, row0, lane);
    }
}

// ---------------------------------------------------------------------------
// IQ4_NL planar layout. Per row: all 16 quant bytes per unit contiguous first,
// then all fp16 scales. Row stride is supplied by the caller. The linear-nibble
// variant stores nibble order [lo0..lo3, hi0..hi3] per 4-byte group, which is a
// bit permutation of the GGUF order and removes the two final reorder PRMTs.
// LOADV: 0 = aligned u32 words, 1 = uint4, 2 = 2 x uint2.
// ---------------------------------------------------------------------------

template <typename QV, int W>
__device__ __forceinline__ uint32_t qv_word(const QV& qv, int w);

template <>
__device__ __forceinline__ uint32_t qv_word<uint4, 1>(const uint4& qv, int w) {
    return w == 0 ? qv.x : (w == 1 ? qv.y : (w == 2 ? qv.z : qv.w));
}

struct qv2pair { uint2 a, b; };
template <>
__device__ __forceinline__ uint32_t qv_word<qv2pair, 2>(const qv2pair& qv, int w) {
    return w == 0 ? qv.a.x : (w == 1 ? qv.a.y : (w == 2 ? qv.b.x : qv.b.y));
}

template <int R, bool LINEAR, int LOADV>
__global__ void gemv_iq4nl_grouped_planar_mr(const uint8_t* __restrict__ weights, int64_t row_stride,
                                             const uint8_t* __restrict__ aq8, int64_t act_stride,
                                             int64_t K, float* __restrict__ y,
                                             int64_t rows_per_expert,
                                             const int* __restrict__ expert_ids, int nexp) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int64_t wid = (int64_t)blockIdx.x*(blockDim.x/32) + warp;
    const int64_t nwarp = (int64_t)gridDim.x*(blockDim.x/32);
    const int64_t groups_per_expert = rows_per_expert/R;
    const int64_t total_groups = groups_per_expert*nexp;
    const int units = (int)(K/32);
    const int64_t scale_off = (int64_t)units*16;
    constexpr iq4nl_lut lut = make_iq4nl_lut();

    int64_t roff[R];
    row_offsets<R>(roff, row_stride);

    for (int64_t rg = wid; rg < total_groups; rg += nwarp) {
        const int eslot = (int)(rg / groups_per_expert);
        const int64_t eg = rg - (int64_t)eslot*groups_per_expert;
        const int64_t row_in = eg*R;
        const int64_t row0 = (int64_t)eslot*rows_per_expert + row_in;
        const int expert = expert_ids[eslot];
        const uint8_t* wbase = weights + (int64_t)expert*rows_per_expert*row_stride + row_in*row_stride;
        const uint8_t* act = aq8 + (int64_t)eslot*act_stride;

        float acc[R];
#pragma unroll
        for (int j = 0; j < R; ++j) acc[j] = 0.0f;

        for (int u = lane; u < units; u += 32) {
            int32_t sumi[R];
#pragma unroll
            for (int j = 0; j < R; ++j) sumi[j] = 0;
            uint32_t aw[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) aw[w] = act_qword(act, u, w);

            if constexpr (LOADV == 0) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const uint8_t* qb = wbase + roff[j] + u*16 + 4*w;
                        const uint32_t nb = *reinterpret_cast<const uint32_t*>(qb);
                        const uint32_t g0 = iq4nl_gather4x16(lut, nb);
                        const uint32_t g1 = iq4nl_gather4x16(lut, nb >> 16);
                        uint32_t vlo, vhi;
                        if constexpr (LINEAR) {
                            vlo = g0; vhi = g1;
                        } else {
                            vlo = __byte_perm(g0, g1, 0x6420);
                            vhi = __byte_perm(g0, g1, 0x7531);
                        }
                        sumi[j] = __dp4a((int)vlo, (int)aw[w], sumi[j]);
                        sumi[j] = __dp4a((int)vhi, (int)aw[w + 4], sumi[j]);
                    }
                }
        
            } else {
                // Vector forms load each row's 16 quant bytes once, then decode the
                // four compile-time words. R stays small enough that the array is
                // fully register-resident after unrolling.
                if constexpr (LOADV == 1) {
                    uint4 qv[R];
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        qv[j] = *reinterpret_cast<const uint4*>(wbase + roff[j] + u*16);
                    }
#pragma unroll
                    for (int j = 0; j < R; ++j) {
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t nb = qv_word<uint4, 1>(qv[j], w);
                            const uint32_t g0 = iq4nl_gather4x16(lut, nb);
                            const uint32_t g1 = iq4nl_gather4x16(lut, nb >> 16);
                            uint32_t vlo, vhi;
                            if constexpr (LINEAR) {
                                vlo = g0; vhi = g1;
                            } else {
                                vlo = __byte_perm(g0, g1, 0x6420);
                                vhi = __byte_perm(g0, g1, 0x7531);
                            }
                            sumi[j] = __dp4a((int)vlo, (int)aw[w], sumi[j]);
                            sumi[j] = __dp4a((int)vhi, (int)aw[w + 4], sumi[j]);
                        }
                    }
                } else {
                    qv2pair qv[R];
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const uint8_t* qb = wbase + roff[j] + u*16;
                        qv[j].a = *reinterpret_cast<const uint2*>(qb);
                        qv[j].b = *reinterpret_cast<const uint2*>(qb + 8);
                    }
#pragma unroll
                    for (int j = 0; j < R; ++j) {
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const uint32_t nb = qv_word<qv2pair, 2>(qv[j], w);
                            const uint32_t g0 = iq4nl_gather4x16(lut, nb);
                            const uint32_t g1 = iq4nl_gather4x16(lut, nb >> 16);
                            uint32_t vlo, vhi;
                            if constexpr (LINEAR) {
                                vlo = g0; vhi = g1;
                            } else {
                                vlo = __byte_perm(g0, g1, 0x6420);
                                vhi = __byte_perm(g0, g1, 0x7531);
                            }
                            sumi[j] = __dp4a((int)vlo, (int)aw[w], sumi[j]);
                            sumi[j] = __dp4a((int)vhi, (int)aw[w + 4], sumi[j]);
                        }
                    }
                }
            }

            const float da = act_scale(act, u);
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const uint16_t sw = *reinterpret_cast<const uint16_t*>(wbase + roff[j] + scale_off + 2*u);
                const float dw = fp16b_to_fp32(sw);
                acc[j] += scaled_contrib(dw, da, sumi[j]);
            }
        }
        reduce_rows_xor<R>(acc, y, row0, lane);
    }
}

// ---------------------------------------------------------------------------
// IQ3_S shared setup and native grouped multi-row kernel.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void init_iq3_moe_shared(uint8_t* sh, const uint8_t* aq8, int64_t act_bytes) {
    uint32_t* grid = reinterpret_cast<uint32_t*>(sh);
    uint8_t* sh_a8 = sh + 2048 + 16;
    uint32_t* sh_a = reinterpret_cast<uint32_t*>(sh_a8);
    const int tid = (int)threadIdx.x;
    const int nt = (int)blockDim.x;
    for (int i = tid; i < 512; i += nt) grid[i] = iq3s_grid_ct[i];
    const int64_t nwords = act_bytes >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(aq8);
    for (int64_t i = tid; i < nwords; i += nt) sh_a[i] = src32[i];
    for (int64_t t = (nwords << 2) + tid; t < act_bytes; t += nt) sh_a8[t] = aq8[t];
}

template <int R>
__global__ void gemv_iq3s_grouped_native_mr(const uint8_t* __restrict__ weights, int64_t row_bytes,
                                            const uint8_t* __restrict__ aq8,
                                            int64_t K, float* __restrict__ y,
                                            int64_t rows_per_expert,
                                            const int* __restrict__ expert_ids, int nexp) {
    extern __shared__ uint8_t sh[];
    const int64_t act_bytes = (K/32)*36;
    init_iq3_moe_shared(sh, aq8, act_bytes);
    __syncthreads();
    const uint32_t* grid = reinterpret_cast<const uint32_t*>(sh);
    const uint32_t* sh_a = reinterpret_cast<const uint32_t*>(sh + 2048 + 16);

    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int64_t wid = (int64_t)blockIdx.x*(blockDim.x/32) + warp;
    const int64_t nwarp = (int64_t)gridDim.x*(blockDim.x/32);
    const int64_t groups_per_expert = rows_per_expert/R;
    const int64_t total_groups = groups_per_expert*nexp;
    const int units = (int)(K/32);

    int64_t roff[R];
    row_offsets<R>(roff, row_bytes);

    for (int64_t rg = wid; rg < total_groups; rg += nwarp) {
        const int eslot = (int)(rg / groups_per_expert);
        const int64_t eg = rg - (int64_t)eslot*groups_per_expert;
        const int64_t row_in = eg*R;
        const int64_t row0 = (int64_t)eslot*rows_per_expert + row_in;
        const int expert = expert_ids[eslot];
        const uint8_t* wbase = weights + (int64_t)expert*rows_per_expert*row_bytes + row_in*row_bytes;

        float acc[R];
#pragma unroll
        for (int j = 0; j < R; ++j) acc[j] = 0.0f;

        for (int u = lane; u < units; u += 32) {
            const int sb = u/8;
            const int g = u - sb*8;
            uint32_t qs01[R], qs23[R], signw[R], qhb[R];
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const uint8_t* sbp = wbase + roff[j] + sb*110;
                qhb[j] = (uint32_t)sbp[66 + g];
                qs01[j] = ldg32_even(sbp + 2 + g*8);
                qs23[j] = ldg32_even(sbp + 6 + g*8);
                signw[j] = ldg32_even(sbp + 74 + g*4);
            }
            int32_t gsum[R];
#pragma unroll
            for (int j = 0; j < R; ++j) gsum[j] = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int e = 2*l + half;
                    const uint32_t av = rd32_shf(sh_a, (uint32_t)(u*36 + 4 + 4*e));
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const uint32_t signbyte = (signw[j] >> (8*l)) & 0xFFu;
                        const uint32_t qsbyte = (e < 4) ? (qs01[j] >> (8*e)) : (qs23[j] >> (8*(e-4)));
                        const uint32_t idx = (qsbyte & 0xFFu) | (((qhb[j] >> e) & 1u) << 8);
                        const uint32_t signs4 = (signbyte >> (half*4)) & 0xFu;
                        gsum[j] = iq3s_entry_dot_v3(grid, idx, signs4, av, gsum[j]);
                    }
                }
            }
            const float da = fp16b_to_fp32((uint16_t)(rd32_shf(sh_a, (uint32_t)(u*36)) & 0xFFFFu));
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const uint8_t* sbp = wbase + roff[j] + sb*110;
                const uint32_t nibbyte = (uint32_t)sbp[106 + (g/2)];
                const uint32_t nib = (g & 1) ? (nibbyte >> 4) : (nibbyte & 0x0F);
                const int ls = 1 + 2*(int)nib;
                const float dw = fp16b_to_fp32((uint16_t)(ldg32_even(sbp) & 0xFFFFu));
                acc[j] += scaled_contrib(dw, da, gsum[j]*ls);
            }
        }
        reduce_rows_xor<R>(acc, y, row0, lane);
    }
}

// IQ3_S planar layout, production row stride normally 992 bytes:
// [qs: 8B/group][signs: 4B/group][qh: 1B/group][packed nibbles: 1B/2 groups]
// [superblock fp16 scales][2 bytes pad at K=2304]. Group order is the unit order u.
template <int R>
__global__ void gemv_iq3s_grouped_planar_mr(const uint8_t* __restrict__ weights, int64_t row_stride,
                                            const uint8_t* __restrict__ aq8,
                                            int64_t K, float* __restrict__ y,
                                            int64_t rows_per_expert,
                                            const int* __restrict__ expert_ids, int nexp) {
    extern __shared__ uint8_t sh[];
    const int64_t act_bytes = (K/32)*36;
    init_iq3_moe_shared(sh, aq8, act_bytes);
    __syncthreads();
    const uint32_t* grid = reinterpret_cast<const uint32_t*>(sh);
    const uint32_t* sh_a = reinterpret_cast<const uint32_t*>(sh + 2048 + 16);

    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int64_t wid = (int64_t)blockIdx.x*(blockDim.x/32) + warp;
    const int64_t nwarp = (int64_t)gridDim.x*(blockDim.x/32);
    const int64_t groups_per_expert = rows_per_expert/R;
    const int64_t total_groups = groups_per_expert*nexp;
    const int units = (int)(K/32);
    const int64_t sign_off = (int64_t)units*8;
    const int64_t qh_off = sign_off + (int64_t)units*4;
    const int64_t nib_off = qh_off + units;
    const int64_t sbscale_off = nib_off + units/2;

    int64_t roff[R];
    row_offsets<R>(roff, row_stride);

    for (int64_t rg = wid; rg < total_groups; rg += nwarp) {
        const int eslot = (int)(rg / groups_per_expert);
        const int64_t eg = rg - (int64_t)eslot*groups_per_expert;
        const int64_t row_in = eg*R;
        const int64_t row0 = (int64_t)eslot*rows_per_expert + row_in;
        const int expert = expert_ids[eslot];
        const uint8_t* wbase = weights + (int64_t)expert*rows_per_expert*row_stride + row_in*row_stride;

        float acc[R];
#pragma unroll
        for (int j = 0; j < R; ++j) acc[j] = 0.0f;

        for (int u = lane; u < units; u += 32) {
            uint2 qs[R];
            uint32_t signw[R], qhb[R];
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const uint8_t* rb = wbase + roff[j];
                qs[j] = *reinterpret_cast<const uint2*>(rb + u*8);
                signw[j] = *reinterpret_cast<const uint32_t*>(rb + sign_off + u*4);
                qhb[j] = (uint32_t)rb[qh_off + u];
            }
            int32_t gsum[R];
#pragma unroll
            for (int j = 0; j < R; ++j) gsum[j] = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int e = 2*l + half;
                    const uint32_t av = rd32_shf(sh_a, (uint32_t)(u*36 + 4 + 4*e));
#pragma unroll
                    for (int j = 0; j < R; ++j) {
                        const uint32_t signbyte = (signw[j] >> (8*l)) & 0xFFu;
                        const uint32_t qsbyte = (e < 4) ? (qs[j].x >> (8*e)) : (qs[j].y >> (8*(e-4)));
                        const uint32_t idx = (qsbyte & 0xFFu) | (((qhb[j] >> e) & 1u) << 8);
                        const uint32_t signs4 = (signbyte >> (half*4)) & 0xFu;
                        gsum[j] = iq3s_entry_dot_v3(grid, idx, signs4, av, gsum[j]);
                    }
                }
            }
            const float da = fp16b_to_fp32((uint16_t)(rd32_shf(sh_a, (uint32_t)(u*36)) & 0xFFFFu));
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const uint8_t* rb = wbase + roff[j];
                const uint32_t nibbyte = (uint32_t)rb[nib_off + (u/2)];
                const uint32_t nib = (u & 1) ? (nibbyte >> 4) : (nibbyte & 0x0F);
                const int ls = 1 + 2*(int)nib;
                const uint16_t sw = *reinterpret_cast<const uint16_t*>(rb + sbscale_off + 2*(u/8));
                const float dw = fp16b_to_fp32(sw);
                acc[j] += scaled_contrib(dw, da, gsum[j]*ls);
            }
        }
        reduce_rows_xor<R>(acc, y, row0, lane);
    }
}

#include "gemv2_moe32_helper.inc"

// ---------------------------------------------------------------------------
// launch helpers
// ---------------------------------------------------------------------------

inline int64_t ceil_div_i64(int64_t a, int64_t b) { return (a + b - 1)/b; }

template <int R>
void launch_iq4_native_r(const uint8_t* w, int64_t rb, const uint8_t* aq8, int64_t act_stride,
                         int64_t K, float* y, int64_t rows_per_expert, const int* ids, int nexp,
                         int grid_blocks, cudaStream_t stream) {
    const int64_t groups = (rows_per_expert/R)*(int64_t)nexp;
    int64_t grid = grid_blocks > 0 ? grid_blocks : ceil_div_i64(groups, MOE32_WARPS);
    if (grid < 1) grid = 1;
    gemv_iq4nl_grouped_native_mr<R><<<(unsigned)grid, MOE32_WARPS*32, 0, stream>>>(
        w, rb, aq8, act_stride, K, y, rows_per_expert, ids, nexp);
}

template <int R, bool LINEAR, int LOADV>
void launch_iq4_planar_one(const uint8_t* w, int64_t rs, const uint8_t* aq8, int64_t act_stride,
                           int64_t K, float* y, int64_t rows_per_expert, const int* ids, int nexp,
                           int grid_blocks, cudaStream_t stream) {
    const int64_t groups = (rows_per_expert/R)*(int64_t)nexp;
    int64_t grid = grid_blocks > 0 ? grid_blocks : ceil_div_i64(groups, MOE32_WARPS);
    if (grid < 1) grid = 1;
    gemv_iq4nl_grouped_planar_mr<R, LINEAR, LOADV><<<(unsigned)grid, MOE32_WARPS*32, 0, stream>>>(
        w, rs, aq8, act_stride, K, y, rows_per_expert, ids, nexp);
}

template <int R>
void launch_iq4_planar_r(const uint8_t* w, int64_t rs, const uint8_t* aq8, int64_t act_stride,
                         int64_t K, float* y, int64_t rows_per_expert, const int* ids, int nexp,
                         int linear, int loadv, int grid_blocks, cudaStream_t stream) {
    if (loadv == 1) {
        if (linear) launch_iq4_planar_one<R, true, 1>(w, rs, aq8, act_stride, K, y, rows_per_expert, ids, nexp, grid_blocks, stream);
        else launch_iq4_planar_one<R, false, 1>(w, rs, aq8, act_stride, K, y, rows_per_expert, ids, nexp, grid_blocks, stream);
    } else if (loadv == 2) {
        if (linear) launch_iq4_planar_one<R, true, 2>(w, rs, aq8, act_stride, K, y, rows_per_expert, ids, nexp, grid_blocks, stream);
        else launch_iq4_planar_one<R, false, 2>(w, rs, aq8, act_stride, K, y, rows_per_expert, ids, nexp, grid_blocks, stream);
    } else {
        if (linear) launch_iq4_planar_one<R, true, 0>(w, rs, aq8, act_stride, K, y, rows_per_expert, ids, nexp, grid_blocks, stream);
        else launch_iq4_planar_one<R, false, 0>(w, rs, aq8, act_stride, K, y, rows_per_expert, ids, nexp, grid_blocks, stream);
    }
}

inline size_t iq3_shared_bytes(int64_t K) {
    const int64_t act_bytes = (K/32)*36;
    return (size_t)(2048 + 16 + ((act_bytes + 15) & ~(int64_t)15) + 64);
}

template <int R>
void launch_iq3_native_r(const uint8_t* w, int64_t rb, const uint8_t* aq8,
                         int64_t K, float* y, int64_t rows_per_expert, const int* ids, int nexp,
                         int grid_blocks, cudaStream_t stream) {
    const int64_t groups = (rows_per_expert/R)*(int64_t)nexp;
    int64_t grid = grid_blocks > 0 ? grid_blocks : ceil_div_i64(groups, MOE32_WARPS);
    if (grid < 1) grid = 1;
    gemv_iq3s_grouped_native_mr<R><<<(unsigned)grid, MOE32_WARPS*32, iq3_shared_bytes(K), stream>>>(
        w, rb, aq8, K, y, rows_per_expert, ids, nexp);
}

template <int R>
void launch_iq3_planar_r(const uint8_t* w, int64_t rs, const uint8_t* aq8,
                         int64_t K, float* y, int64_t rows_per_expert, const int* ids, int nexp,
                         int grid_blocks, cudaStream_t stream) {
    const int64_t groups = (rows_per_expert/R)*(int64_t)nexp;
    int64_t grid = grid_blocks > 0 ? grid_blocks : ceil_div_i64(groups, MOE32_WARPS);
    if (grid < 1) grid = 1;
    gemv_iq3s_grouped_planar_mr<R><<<(unsigned)grid, MOE32_WARPS*32, iq3_shared_bytes(K), stream>>>(
        w, rs, aq8, K, y, rows_per_expert, ids, nexp);
}

} // namespace ember::gemv2

extern "C" {

void e32_grouped_iq4nl_native(const uint8_t* w, int64_t row_bytes, const uint8_t* aq8, int64_t act_stride,
                              int64_t K, float* y, int64_t rows_per_expert, const int* expert_ids, int nexp,
                              int rows_per_warp, int grid_blocks, cudaStream_t stream) {
    using namespace ember::gemv2;
    if (rows_per_warp == 8 && rows_per_expert % 8 == 0) launch_iq4_native_r<8>(w, row_bytes, aq8, act_stride, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
    else if (rows_per_warp == 4 && rows_per_expert % 4 == 0) launch_iq4_native_r<4>(w, row_bytes, aq8, act_stride, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
    else if (rows_per_warp == 2 && rows_per_expert % 2 == 0) launch_iq4_native_r<2>(w, row_bytes, aq8, act_stride, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
    else launch_iq4_native_r<1>(w, row_bytes, aq8, act_stride, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
}

void e32_grouped_iq4nl_planar(const uint8_t* w, int64_t row_stride, const uint8_t* aq8, int64_t act_stride,
                              int64_t K, float* y, int64_t rows_per_expert, const int* expert_ids, int nexp,
                              int rows_per_warp, int grid_blocks, int linear, int loadv, cudaStream_t stream) {
    using namespace ember::gemv2;
    if (rows_per_warp == 8 && rows_per_expert % 8 == 0) launch_iq4_planar_r<8>(w, row_stride, aq8, act_stride, K, y, rows_per_expert, expert_ids, nexp, linear, loadv, grid_blocks, stream);
    else if (rows_per_warp == 4 && rows_per_expert % 4 == 0) launch_iq4_planar_r<4>(w, row_stride, aq8, act_stride, K, y, rows_per_expert, expert_ids, nexp, linear, loadv, grid_blocks, stream);
    else if (rows_per_warp == 2 && rows_per_expert % 2 == 0) launch_iq4_planar_r<2>(w, row_stride, aq8, act_stride, K, y, rows_per_expert, expert_ids, nexp, linear, loadv, grid_blocks, stream);
    else launch_iq4_planar_r<1>(w, row_stride, aq8, act_stride, K, y, rows_per_expert, expert_ids, nexp, linear, loadv, grid_blocks, stream);
}

void e32_grouped_iq3s_native(const uint8_t* w, int64_t row_bytes, const uint8_t* aq8,
                             int64_t K, float* y, int64_t rows_per_expert, const int* expert_ids, int nexp,
                             int rows_per_warp, int grid_blocks, cudaStream_t stream) {
    using namespace ember::gemv2;
    if (rows_per_warp == 4 && rows_per_expert % 4 == 0) launch_iq3_native_r<4>(w, row_bytes, aq8, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
    else if (rows_per_warp == 2 && rows_per_expert % 2 == 0) launch_iq3_native_r<2>(w, row_bytes, aq8, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
    else launch_iq3_native_r<1>(w, row_bytes, aq8, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
}

void e32_grouped_iq3s_planar(const uint8_t* w, int64_t row_stride, const uint8_t* aq8,
                             int64_t K, float* y, int64_t rows_per_expert, const int* expert_ids, int nexp,
                             int rows_per_warp, int grid_blocks, cudaStream_t stream) {
    using namespace ember::gemv2;
    if (rows_per_warp == 4 && rows_per_expert % 4 == 0) launch_iq3_planar_r<4>(w, row_stride, aq8, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
    else if (rows_per_warp == 2 && rows_per_expert % 2 == 0) launch_iq3_planar_r<2>(w, row_stride, aq8, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
    else launch_iq3_planar_r<1>(w, row_stride, aq8, K, y, rows_per_expert, expert_ids, nexp, grid_blocks, stream);
}

void e32_grouped_iq4nl_planar_help36(const uint8_t* w, int64_t row_stride, const uint8_t* aq8, int64_t act_stride,
                                     float* y, const int* expert_ids, int nexp, int grid_blocks, cudaStream_t stream) {
    using namespace ember::gemv2;
    int64_t grid = grid_blocks > 0 ? grid_blocks : (2304ll*nexp + MOE32_WARPS - 1)/MOE32_WARPS;
    gemv_iq4nl_grouped_planar_help36<true><<<(unsigned)grid, MOE32_WARPS*32, 0, stream>>>(
        w, row_stride, aq8, act_stride, y, expert_ids, nexp);
}

void e32_grouped_iq3s_planar_help72(const uint8_t* w, int64_t row_stride, const uint8_t* aq8,
                                    float* y, const int* expert_ids, int nexp, int grid_blocks, cudaStream_t stream) {
    using namespace ember::gemv2;
    int64_t grid = grid_blocks > 0 ? grid_blocks : (2304ll*nexp + MOE32_WARPS - 1)/MOE32_WARPS;
    gemv_iq3s_grouped_planar_help72<<<(unsigned)grid, MOE32_WARPS*32, iq3_shared_bytes(2304), stream>>>(
        w, row_stride, aq8, y, expert_ids, nexp);
}

void e32_grouped_iq4nl_planar_help36_cpasync(const uint8_t* w, int64_t row_stride, const uint8_t* aq8, int64_t act_stride,
                                             float* y, const int* expert_ids, int nexp, int grid_blocks, cudaStream_t stream) {
    using namespace ember::gemv2;
    int64_t grid = grid_blocks > 0 ? grid_blocks : (2304ll*nexp + MOE32_WARPS - 1)/MOE32_WARPS;
    constexpr size_t shbytes = MOE32_WARPS*2*656;
    gemv_iq4nl_grouped_planar_help36_cpasync<true><<<(unsigned)grid, MOE32_WARPS*32, shbytes, stream>>>(
        w, row_stride, aq8, act_stride, y, expert_ids, nexp);
}

void e32_grouped_iq3s_planar_help72_cpasync(const uint8_t* w, int64_t row_stride, const uint8_t* aq8,
                                            float* y, const int* expert_ids, int nexp, int grid_blocks, cudaStream_t stream) {
    using namespace ember::gemv2;
    int64_t grid = grid_blocks > 0 ? grid_blocks : (2304ll*nexp + MOE32_WARPS - 1)/MOE32_WARPS;
    const size_t shbytes = iq3_shared_bytes(2304) + MOE32_WARPS*2*992;
    gemv_iq3s_grouped_planar_help72_cpasync<<<(unsigned)grid, MOE32_WARPS*32, shbytes, stream>>>(
        w, row_stride, aq8, y, expert_ids, nexp);
}

size_t e32_iq3_grouped_shared_bytes(int64_t K) {
    return ember::gemv2::iq3_shared_bytes(K);
}

} // extern "C"
