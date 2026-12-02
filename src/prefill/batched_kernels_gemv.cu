#include <cstdlib>
// Weight-sharing batched-position GEMV/MoE kernels for exact prefill.
#include "batched_kernels.cuh"

#include "../serving/exec_snapshot/kernels/gemv2/cuda/gemv2_common.cuh"
#include "../serving/exec_snapshot/kernels/glue/glue_device.cuh"
#include "../serving/exec_snapshot/kernels/gguf/gguf_tables_device.cuh"

#include <math.h>

namespace ember::prefill::kernels {
namespace {
using ember::gemv2::act_qword;
using ember::gemv2::act_scale;
using ember::gemv2::fp16b_to_fp32;
using ember::gemv2::ldg32_even;
using ember::gemv2::scaled_contrib;
using ember::gemv2::warp_reduce_f32;

constexpr int threads = 256;
constexpr int SEGS = 10;
constexpr int RPB = 8;

struct q8p {
    const uint8_t* w[SEGS]; const uint8_t* a[SEGS]; float* o[SEGS];
    int rows[SEGS], row0[SEGS]; int64_t as[SEGS], os[SEGS];
    int nsegs; int64_t rb, K; int batch;
};

// Blackwell sm_120a True PTX PDL primitives.
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Native INT8 Tensor Core MMA: D[16x8 s32] = A[16x32 s8 row] * B[32x8 s8 col].
// Exact 32-element K-tile matches Q8_0 / Q8_1 / IQ4_NL / IQ3_S block size 1:1.
__device__ __forceinline__ void mma_m16n8k32_s8(
        int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}

// INT8 Tensor Core Q8_0 x Q8_1 GEMM: 64 rows x 64 batch tokens per CTA (4 warps), KU=2 tiling, direct L2 weight loads.
// [pf-S1] BN = batch tokens per CTA (64 default; 16 when the output has few rows -> 4x more CTAs).
// Per-output arithmetic (K-units ascending, per-unit fmaf) is independent of BN -> bit-identical.
template<bool SPLIT, int BN = 64>
__global__ void q8_mma_m16n8k32_kernel(const uint8_t* __restrict__ W,
                                       const uint8_t* __restrict__ A,
                                       float* __restrict__ O,
                                       int rows, int64_t rb, int64_t K,
                                       int64_t act_stride, int64_t out_stride, int batch) {
    constexpr int NT = BN / 8;
    __shared__ uint32_t sm_a[2][BN][8];
    __shared__ float sm_da[2][BN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;

    const int m0 = (int)blockIdx.x * 64 + warp * 16;
    const int n0 = (int)blockIdx.y * BN;
    const int r0 = m0 + grp;
    const int r1 = m0 + grp + 8;
    const bool vr0 = (r0 < rows);
    const bool vr1 = (r1 < rows);
    const uint8_t* w0 = vr0 ? (W + (int64_t)r0 * rb) : nullptr;
    const uint8_t* w1 = vr1 ? (W + (int64_t)r1 * rb) : nullptr;
    const int nvalid = (batch - n0 < BN) ? (batch - n0) : BN;

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int units = (int)(K >> 5);
    pdl_wait();
    for (int u0 = 0; u0 < units; u0 += 2) {
        const int ku = (units - u0 < 2) ? 1 : 2;
#pragma unroll
        for (int ui = 0; ui < 2; ++ui) {
            if (ui >= ku) break;
            const int u = u0 + ui;
            const int tok = tid >> 1;
            const int woff = (tid & 1) << 2;
            if (tok >= BN) {
            } else if (tok < nvalid) {
                const uint8_t* ap = A + (int64_t)(n0 + tok) * act_stride + (int64_t)u * 36;
                const uint32_t* a32 = reinterpret_cast<const uint32_t*>(ap + 4 + woff * 4);
                sm_a[ui][tok][woff + 0] = a32[0];
                sm_a[ui][tok][woff + 1] = a32[1];
                sm_a[ui][tok][woff + 2] = a32[2];
                sm_a[ui][tok][woff + 3] = a32[3];
                if (woff == 0) sm_da[ui][tok] = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(ap));
            } else {
                sm_a[ui][tok][woff + 0] = 0u;
                sm_a[ui][tok][woff + 1] = 0u;
                sm_a[ui][tok][woff + 2] = 0u;
                sm_a[ui][tok][woff + 3] = 0u;
                if (woff == 0) sm_da[ui][tok] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int ui = 0; ui < 2; ++ui) {
            if (ui >= ku) break;
            const int u = u0 + ui;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (vr0) {
                if constexpr (SPLIT) {
                    a0 = *reinterpret_cast<const uint32_t*>(w0 + u * 32 + tg * 4);
                    a2 = *reinterpret_cast<const uint32_t*>(w0 + u * 32 + 16 + tg * 4);
                    dw0 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(w0 + K + u * 2));
                } else {
                    const uint8_t* wb = w0 + u * 34;
                    a0 = ldg32_even(wb + 2 + tg * 4);
                    a2 = ldg32_even(wb + 2 + 16 + tg * 4);
                    dw0 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wb));
                }
            }
            if (vr1) {
                if constexpr (SPLIT) {
                    a1 = *reinterpret_cast<const uint32_t*>(w1 + u * 32 + tg * 4);
                    a3 = *reinterpret_cast<const uint32_t*>(w1 + u * 32 + 16 + tg * 4);
                    dw1 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(w1 + K + u * 2));
                } else {
                    const uint8_t* wb = w1 + u * 34;
                    a1 = ldg32_even(wb + 2 + tg * 4);
                    a3 = ldg32_even(wb + 2 + 16 + tg * 4);
                    dw1 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wb));
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (nt * 8 >= nvalid) break;
                const int nb = nt * 8;
                const uint32_t b0 = sm_a[ui][nb + grp][tg];
                const uint32_t b1 = sm_a[ui][nb + grp][tg + 4];
                int32_t d0, d1, d2, d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float da0 = sm_da[ui][nb + tg * 2];
                const float da1 = sm_da[ui][nb + tg * 2 + 1];
                acc[nt][0] = fmaf(dw0 * da0, (float)d0, acc[nt][0]);
                acc[nt][1] = fmaf(dw0 * da1, (float)d1, acc[nt][1]);
                acc[nt][2] = fmaf(dw1 * da0, (float)d2, acc[nt][2]);
                acc[nt][3] = fmaf(dw1 * da1, (float)d3, acc[nt][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int c0 = n0 + nt * 8 + tg * 2;
        const int c1 = c0 + 1;
        if (vr0) {
            if (c0 < batch) O[(int64_t)c0 * out_stride + r0] = acc[nt][0];
            if (c1 < batch) O[(int64_t)c1 * out_stride + r0] = acc[nt][1];
        }
        if (vr1) {
            if (c0 < batch) O[(int64_t)c0 * out_stride + r1] = acc[nt][2];
            if (c1 < batch) O[(int64_t)c1 * out_stride + r1] = acc[nt][3];
        }
    }
    pdl_trigger();
}

// Dedicated M <= 8 free-column INT8 Tensor Core Q8_0 x Q8_1 GEMM:
// 64 output rows x up to 8 batch tokens per CTA (4 warps, single m16n8k32 per warp per K-unit),
// 576 bytes SMEM, 4 accumulators/thread, zero wasted N-columns.
template<bool SPLIT>
__global__ void q8_mma_m8_kernel(const uint8_t* __restrict__ W,
                                 const uint8_t* __restrict__ A,
                                 float* __restrict__ O,
                                 int rows, int64_t rb, int64_t K,
                                 int64_t act_stride, int64_t out_stride, int batch) {
    __shared__ uint32_t sm_a[2][8][8];
    __shared__ float sm_da[2][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;

    const int m0 = (int)blockIdx.x * 64 + warp * 16;
    const int r0 = m0 + grp;
    const int r1 = m0 + grp + 8;
    const bool vr0 = (r0 < rows);
    const bool vr1 = (r1 < rows);
    const uint8_t* w0 = vr0 ? (W + (int64_t)r0 * rb) : nullptr;
    const uint8_t* w1 = vr1 ? (W + (int64_t)r1 * rb) : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int units = (int)(K >> 5);
    const int load_ui = tid >> 6;         // 0..1
    const int load_tok = (tid >> 3) & 7;  // 0..7
    const int load_w = tid & 7;           // 0..7

    pdl_wait();
    for (int u0 = 0; u0 < units; u0 += 2) {
        const int ku = (units - u0 < 2) ? 1 : 2;
        if (load_ui < ku && load_tok < batch) {
            const uint8_t* ap = A + (int64_t)load_tok * act_stride + (int64_t)(u0 + load_ui) * 36;
            sm_a[load_ui][load_tok][load_w] = *reinterpret_cast<const uint32_t*>(ap + 4 + load_w * 4);
            if (load_w == 0) sm_da[load_ui][load_tok] = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(ap));
        } else {
            sm_a[load_ui][load_tok][load_w] = 0u;
            if (load_w == 0) sm_da[load_ui][load_tok] = 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int ui = 0; ui < 2; ++ui) {
            if (ui >= ku) break;
            const int u = u0 + ui;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (vr0) {
                if constexpr (SPLIT) {
                    a0 = *reinterpret_cast<const uint32_t*>(w0 + u * 32 + tg * 4);
                    a2 = *reinterpret_cast<const uint32_t*>(w0 + u * 32 + 16 + tg * 4);
                    dw0 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(w0 + K + u * 2));
                } else {
                    const uint8_t* wb = w0 + u * 34;
                    a0 = ldg32_even(wb + 2 + tg * 4);
                    a2 = ldg32_even(wb + 2 + 16 + tg * 4);
                    dw0 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wb));
                }
            }
            if (vr1) {
                if constexpr (SPLIT) {
                    a1 = *reinterpret_cast<const uint32_t*>(w1 + u * 32 + tg * 4);
                    a3 = *reinterpret_cast<const uint32_t*>(w1 + u * 32 + 16 + tg * 4);
                    dw1 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(w1 + K + u * 2));
                } else {
                    const uint8_t* wb = w1 + u * 34;
                    a1 = ldg32_even(wb + 2 + tg * 4);
                    a3 = ldg32_even(wb + 2 + 16 + tg * 4);
                    dw1 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wb));
                }
            }
            const uint32_t b0 = sm_a[ui][grp][tg];
            const uint32_t b1 = sm_a[ui][grp][tg + 4];
            int32_t d0, d1, d2, d3;
            mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            const float da0 = sm_da[ui][tg * 2];
            const float da1 = sm_da[ui][tg * 2 + 1];
            acc0 = fmaf(dw0 * da0, (float)d0, acc0);
            acc1 = fmaf(dw0 * da1, (float)d1, acc1);
            acc2 = fmaf(dw1 * da0, (float)d2, acc2);
            acc3 = fmaf(dw1 * da1, (float)d3, acc3);
        }
        __syncthreads();
    }

    const int c0 = tg * 2;
    const int c1 = c0 + 1;
    if (vr0) {
        if (c0 < batch) O[(int64_t)c0 * out_stride + r0] = acc0;
        if (c1 < batch) O[(int64_t)c1 * out_stride + r0] = acc1;
    }
    if (vr1) {
        if (c0 < batch) O[(int64_t)c0 * out_stride + r1] = acc2;
        if (c1 < batch) O[(int64_t)c1 * out_stride + r1] = acc3;
    }
    pdl_trigger();
}

// One warp owns one output weight row. Quant weight units owned by a lane are
// preloaded once (the only weight traffic), overlapping with upstream activation
// quantization via Blackwell True PTX PDL (griddepcontrol.wait).
template<bool SPLIT, int MU = 5>
__global__ void q8_rows_kernel(q8p p) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t grow0 = (int64_t)blockIdx.x*RPB;
    int seg = 0;
    while (seg + 1 < p.nsegs && grow0 >= (int64_t)p.row0[seg + 1]) ++seg;
    const int64_t myrow = grow0 - p.row0[seg] + warp;
    if (warp >= RPB || myrow >= p.rows[seg]) return;
    const uint8_t* wr = p.w[seg] + myrow*p.rb;
    const int units = (int)(p.K/32);
    uint4 q0[MU], q1[MU]; uint32_t nq[MU][8]; uint16_t sc[MU];
#pragma unroll
    for (int ui = 0; ui < MU; ++ui) {
        const int u = lane + 32*ui;
        if (u < units) {
            if constexpr (SPLIT) {
                q0[ui] = *reinterpret_cast<const uint4*>(wr + u*32);
                q1[ui] = *reinterpret_cast<const uint4*>(wr + u*32 + 16);
                sc[ui] = *reinterpret_cast<const uint16_t*>(wr + p.K + 2*u);
            } else {
                const uint8_t* wb = wr + u*34;
#pragma unroll
                for (int z = 0; z < 8; ++z) nq[ui][z] = ldg32_even(wb + 2 + 4*z);
                sc[ui] = *reinterpret_cast<const uint16_t*>(wb);
            }
        }
    }
    pdl_wait();
    for (int r = 0; r < p.batch; ++r) {
        const uint8_t* act = p.a[seg] + (int64_t)r*p.as[seg];
        float acc = 0.0f;
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            const int u = lane + 32*ui;
            if (u < units) {
                int32_t sumi = 0;
                if constexpr (SPLIT) {
                    sumi = __dp4a((int)q0[ui].x, (int)act_qword(act, u, 0), sumi);
                    sumi = __dp4a((int)q0[ui].y, (int)act_qword(act, u, 1), sumi);
                    sumi = __dp4a((int)q0[ui].z, (int)act_qword(act, u, 2), sumi);
                    sumi = __dp4a((int)q0[ui].w, (int)act_qword(act, u, 3), sumi);
                    sumi = __dp4a((int)q1[ui].x, (int)act_qword(act, u, 4), sumi);
                    sumi = __dp4a((int)q1[ui].y, (int)act_qword(act, u, 5), sumi);
                    sumi = __dp4a((int)q1[ui].z, (int)act_qword(act, u, 6), sumi);
                    sumi = __dp4a((int)q1[ui].w, (int)act_qword(act, u, 7), sumi);
                } else {
#pragma unroll
                    for (int z = 0; z < 8; ++z) sumi = __dp4a((int)nq[ui][z], (int)act_qword(act, u, z), sumi);
                }
                const float dw = fp16b_to_fp32(sc[ui]);
                const float da = act_scale(act, u);
                acc += scaled_contrib(dw, da, sumi);
            }
        }
        acc = warp_reduce_f32(acc);
        if (lane == 0) p.o[seg][(int64_t)r*p.os[seg] + myrow] = acc;
    }
    pdl_trigger();
}

template<int MU>
__global__ void iq4nl_rows_kernel(q8p p) {
    constexpr ember::gemv2::iq4nl_lut lut = ember::gemv2::make_iq4nl_lut();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t grow0 = (int64_t)blockIdx.x * RPB;
    int seg = 0;
    while (seg + 1 < p.nsegs && grow0 >= (int64_t)p.row0[seg + 1]) ++seg;
    const int64_t myrow = grow0 - p.row0[seg] + warp;
    if (warp >= RPB || myrow >= p.rows[seg]) return;
    const uint8_t* wr = p.w[seg] + myrow * p.rb;
    const int units = (int)(p.K / 32);
    const int64_t scale_off = (int64_t)units * 16;
    uint4 qv[MU];
    uint16_t sc[MU];
#pragma unroll
    for (int ui = 0; ui < MU; ++ui) {
        const int u = lane + 32 * ui;
        if (u < units) {
            qv[ui] = *reinterpret_cast<const uint4*>(wr + u * 16);
            sc[ui] = *reinterpret_cast<const uint16_t*>(wr + scale_off + 2 * u);
        }
    }
    pdl_wait();
    int r = 0;
    for (; r + 3 < p.batch; r += 4) {
        const uint8_t* a0 = p.a[seg] + (int64_t)(r + 0) * p.as[seg];
        const uint8_t* a1 = p.a[seg] + (int64_t)(r + 1) * p.as[seg];
        const uint8_t* a2 = p.a[seg] + (int64_t)(r + 2) * p.as[seg];
        const uint8_t* a3 = p.a[seg] + (int64_t)(r + 3) * p.as[seg];
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            const int u = lane + 32 * ui;
            if (u < units) {
                const uint32_t words[4] = {qv[ui].x, qv[ui].y, qv[ui].z, qv[ui].w};
                int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int g0 = (int)ember::gemv2::iq4nl_gather4x16(lut, words[w]);
                    const int g1 = (int)ember::gemv2::iq4nl_gather4x16(lut, words[w] >> 16);
                    s0 = __dp4a(g0, (int)act_qword(a0, u, w), s0);
                    s0 = __dp4a(g1, (int)act_qword(a0, u, w + 4), s0);
                    s1 = __dp4a(g0, (int)act_qword(a1, u, w), s1);
                    s1 = __dp4a(g1, (int)act_qword(a1, u, w + 4), s1);
                    s2 = __dp4a(g0, (int)act_qword(a2, u, w), s2);
                    s2 = __dp4a(g1, (int)act_qword(a2, u, w + 4), s2);
                    s3 = __dp4a(g0, (int)act_qword(a3, u, w), s3);
                    s3 = __dp4a(g1, (int)act_qword(a3, u, w + 4), s3);
                }
                const float dw = fp16b_to_fp32(sc[ui]);
                acc0 += scaled_contrib(dw, act_scale(a0, u), s0);
                acc1 += scaled_contrib(dw, act_scale(a1, u), s1);
                acc2 += scaled_contrib(dw, act_scale(a2, u), s2);
                acc3 += scaled_contrib(dw, act_scale(a3, u), s3);
            }
        }
        acc0 = warp_reduce_f32(acc0);
        acc1 = warp_reduce_f32(acc1);
        acc2 = warp_reduce_f32(acc2);
        acc3 = warp_reduce_f32(acc3);
        if (lane == 0) {
            p.o[seg][(int64_t)(r + 0) * p.os[seg] + myrow] = acc0;
            p.o[seg][(int64_t)(r + 1) * p.os[seg] + myrow] = acc1;
            p.o[seg][(int64_t)(r + 2) * p.os[seg] + myrow] = acc2;
            p.o[seg][(int64_t)(r + 3) * p.os[seg] + myrow] = acc3;
        }
    }
    for (; r + 1 < p.batch; r += 2) {
        const uint8_t* a0 = p.a[seg] + (int64_t)(r + 0) * p.as[seg];
        const uint8_t* a1 = p.a[seg] + (int64_t)(r + 1) * p.as[seg];
        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            const int u = lane + 32 * ui;
            if (u < units) {
                const uint32_t words[4] = {qv[ui].x, qv[ui].y, qv[ui].z, qv[ui].w};
                int32_t s0 = 0, s1 = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int g0 = (int)ember::gemv2::iq4nl_gather4x16(lut, words[w]);
                    const int g1 = (int)ember::gemv2::iq4nl_gather4x16(lut, words[w] >> 16);
                    s0 = __dp4a(g0, (int)act_qword(a0, u, w), s0);
                    s0 = __dp4a(g1, (int)act_qword(a0, u, w + 4), s0);
                    s1 = __dp4a(g0, (int)act_qword(a1, u, w), s1);
                    s1 = __dp4a(g1, (int)act_qword(a1, u, w + 4), s1);
                }
                const float dw = fp16b_to_fp32(sc[ui]);
                acc0 += scaled_contrib(dw, act_scale(a0, u), s0);
                acc1 += scaled_contrib(dw, act_scale(a1, u), s1);
            }
        }
        acc0 = warp_reduce_f32(acc0);
        acc1 = warp_reduce_f32(acc1);
        if (lane == 0) {
            p.o[seg][(int64_t)(r + 0) * p.os[seg] + myrow] = acc0;
            p.o[seg][(int64_t)(r + 1) * p.os[seg] + myrow] = acc1;
        }
    }
    for (; r < p.batch; ++r) {
        const uint8_t* act = p.a[seg] + (int64_t)r * p.as[seg];
        float acc = 0.0f;
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            const int u = lane + 32 * ui;
            if (u < units) {
                const uint32_t words[4] = {qv[ui].x, qv[ui].y, qv[ui].z, qv[ui].w};
                int32_t sumi = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int g0 = (int)ember::gemv2::iq4nl_gather4x16(lut, words[w]);
                    const int g1 = (int)ember::gemv2::iq4nl_gather4x16(lut, words[w] >> 16);
                    sumi = __dp4a(g0, (int)act_qword(act, u, w), sumi);
                    sumi = __dp4a(g1, (int)act_qword(act, u, w + 4), sumi);
                }
                acc += scaled_contrib(fp16b_to_fp32(sc[ui]), act_scale(act, u), sumi);
            }
        }
        acc = warp_reduce_f32(acc);
        if (lane == 0) p.o[seg][(int64_t)r * p.os[seg] + myrow] = acc;
    }
    pdl_trigger();
}

// Fast K=128 (4 Q8_0 units) unsplit GEMV: 8 rows per warp, 4 lanes per row (100% warp
// utilization vs 12.5% in generic 1-row/warp), 64 rows/block, plus True PTX PDL.
constexpr int K128_RPB = 64;

__global__ void q8_k128_kernel(q8p p) {
    const int tid = threadIdx.x;
    const int row_in_blk = tid >> 2;  // 0..63
    const int u = tid & 3;            // 0..3 (4 Q8 units for K=128)
    const int64_t grow = (int64_t)blockIdx.x * K128_RPB + row_in_blk;
    int seg = 0;
    while (seg + 1 < p.nsegs && grow >= (int64_t)p.row0[seg + 1]) ++seg;
    const int64_t myrow = grow - p.row0[seg];
    const bool valid = (myrow < p.rows[seg]);
    uint32_t nq[8];
    uint16_t sc = 0;
    if (valid) {
        const uint8_t* wb = p.w[seg] + myrow * p.rb + u * 34;
#pragma unroll
        for (int z = 0; z < 8; ++z) nq[z] = ldg32_even(wb + 2 + 4 * z);
        sc = *reinterpret_cast<const uint16_t*>(wb);
    }
    pdl_wait();
    if (!valid) return;
    const float dw = fp16b_to_fp32(sc);
    for (int r = 0; r < p.batch; ++r) {
        const uint8_t* act = p.a[seg] + (int64_t)r * p.as[seg];
        int32_t sumi = 0;
#pragma unroll
        for (int z = 0; z < 8; ++z) sumi = __dp4a((int)nq[z], (int)act_qword(act, u, z), sumi);
        float acc = scaled_contrib(dw, act_scale(act, u), sumi);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (u == 0) p.o[seg][(int64_t)r * p.os[seg] + myrow] = acc;
    }
    pdl_trigger();
}

static bool q8_bn64_forced() {  // EMBER_Q8_BN64=1 -> always 64-token tiles (A/B and fallback)
    static const bool v = std::getenv("EMBER_Q8_BN64") != nullptr;
    return v;
}
cudaError_t launch_q8(const q8_rows_seg* segs, int nsegs, int64_t rb, int64_t K,
                      bool split, int batch, cudaStream_t stream) {
    if (nsegs <= 0 || nsegs > SEGS || (rb%4) || batch <= 0) return cudaErrorInvalidValue;
    // Use INT8 Tensor Core m16n8k32 GEMM for batched prefill (batch >= 16; coalesced uint4 DP4A is faster for M <= 8)
    if (batch >= 16 && (K % 32) == 0) {
        for (int i = 0; i < nsegs; ++i) {
            if (segs[i].weight_rows <= 0) continue;
            const unsigned rtiles = (unsigned)((segs[i].weight_rows + 63) / 64);
            if (rtiles * (unsigned)((batch + 63) / 64) < 64u && !q8_bn64_forced()) {  // [pf-S1] too few CTAs: 16-token tiles
                dim3 g16(rtiles, (unsigned)((batch + 15) / 16));
                if (split) q8_mma_m16n8k32_kernel<true, 16><<<g16, 128, 0, stream>>>(
                    segs[i].weights, segs[i].act, segs[i].out, segs[i].weight_rows, rb, K,
                    segs[i].act_stride_bytes, segs[i].out_stride, batch);
                else q8_mma_m16n8k32_kernel<false, 16><<<g16, 128, 0, stream>>>(
                    segs[i].weights, segs[i].act, segs[i].out, segs[i].weight_rows, rb, K,
                    segs[i].act_stride_bytes, segs[i].out_stride, batch);
                continue;
            }
            dim3 grid(rtiles, (unsigned)((batch + 63) / 64));
            if (split) {
                q8_mma_m16n8k32_kernel<true><<<grid, 128, 0, stream>>>(
                    segs[i].weights, segs[i].act, segs[i].out,
                    segs[i].weight_rows, rb, K,
                    segs[i].act_stride_bytes, segs[i].out_stride, batch);
            } else {
                q8_mma_m16n8k32_kernel<false><<<grid, 128, 0, stream>>>(
                    segs[i].weights, segs[i].act, segs[i].out,
                    segs[i].weight_rows, rb, K,
                    segs[i].act_stride_bytes, segs[i].out_stride, batch);
            }
        }
        return cudaGetLastError();
    }
    static const bool m8_mma_on = []{ const char* v = std::getenv("EMBER_Q8_MMA_M8"); return v && std::atoi(v) != 0; }();
    if (m8_mma_on && batch >= 4 && batch <= 8 && (K % 32) == 0 && K >= 2304) {
        bool all_big = true;
        for (int i = 0; i < nsegs; ++i) {
            if (segs[i].weight_rows < 256) { all_big = false; break; }
        }
        if (all_big) {
            for (int i = 0; i < nsegs; ++i) {
                if (segs[i].weight_rows <= 0) continue;
                const unsigned rtiles = (unsigned)((segs[i].weight_rows + 63) / 64);
                if (split) {
                    q8_mma_m8_kernel<true><<<rtiles, 128, 0, stream>>>(
                        segs[i].weights, segs[i].act, segs[i].out,
                        segs[i].weight_rows, rb, K,
                        segs[i].act_stride_bytes, segs[i].out_stride, batch);
                } else {
                    q8_mma_m8_kernel<false><<<rtiles, 128, 0, stream>>>(
                        segs[i].weights, segs[i].act, segs[i].out,
                        segs[i].weight_rows, rb, K,
                        segs[i].act_stride_bytes, segs[i].out_stride, batch);
                }
            }
            return cudaGetLastError();
        }
    }
    q8p p{}; p.nsegs = nsegs; p.rb = rb; p.K = K; p.batch = batch;
    int64_t total = 0;
    for (int i = 0; i < nsegs; ++i) {
        p.w[i]=segs[i].weights; p.a[i]=segs[i].act; p.o[i]=segs[i].out;
        p.rows[i]=segs[i].weight_rows; p.row0[i]=(int)total; p.as[i]=segs[i].act_stride_bytes; p.os[i]=segs[i].out_stride;
        total += p.rows[i];
    }
    if (!split && K == 128) {
        const unsigned grid = (unsigned)((total + K128_RPB - 1) / K128_RPB);
        q8_k128_kernel<<<grid, 256, 0, stream>>>(p);
        return cudaGetLastError();
    }
    const unsigned grid = (unsigned)((total + RPB - 1)/RPB);
    if (K > 5120) {
        if (split) q8_rows_kernel<true, 9><<<grid, RPB*32, 0, stream>>>(p);
        else q8_rows_kernel<false, 9><<<grid, RPB*32, 0, stream>>>(p);
    } else {
        if (split) q8_rows_kernel<true, 5><<<grid, RPB*32, 0, stream>>>(p);
        else q8_rows_kernel<false, 5><<<grid, RPB*32, 0, stream>>>(p);
    }
    return cudaGetLastError();
}

__device__ __forceinline__ double fma32pair(float a, float b, double acc) {
    return __fma_rn((double)a, (double)b, acc);
}

// Fast 4-row-batched float4 FP32 router matvec across batch rows + True PTX PDL.
// Cuts __syncthreads() barriers by 4x compared to 1-row-per-iteration reduction.
__global__ void router_matvec_rows_kernel(const float* weights, const float* x, float* logits,
                                          int64_t in, int64_t out, int batch) {
    constexpr int MT4 = 4; // 4 * 256 * 4 = 4096 floats max (in = 2304 -> 576 float4s -> 3 iters)
    __shared__ float red[4][32];
    const int64_t row = blockIdx.x;
    if (row >= out) return;
    const int64_t in4 = in >> 2;
    const float4* wr4 = reinterpret_cast<const float4*>(weights + row*in);
    float4 wv[MT4];
#pragma unroll
    for (int j = 0; j < MT4; ++j) {
        const int64_t idx = threadIdx.x + (int64_t)j*blockDim.x;
        if (idx < in4) wv[j] = wr4[idx];
    }
    pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    for (int r0 = 0; r0 < batch; r0 += 4) {
        const int nr = (batch - r0 < 4) ? (batch - r0) : 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < MT4; ++j) {
            const int64_t idx = threadIdx.x + (int64_t)j*blockDim.x;
            if (idx < in4) {
                const float4 w = wv[j];
                for (int ri = 0; ri < nr; ++ri) {
                    const float4 xv = reinterpret_cast<const float4*>(x + (int64_t)(r0 + ri)*in)[idx];
                    acc[ri] = fmaf(w.x, xv.x, fmaf(w.y, xv.y, fmaf(w.z, xv.z, fmaf(w.w, xv.w, acc[ri]))));
                }
            }
        }
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            if (ri >= nr) break;
            float a = acc[ri];
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) red[ri][warp] = a;
        }
        __syncthreads();
        if (warp < nr) {
            float v = (lane < nw) ? red[warp][lane] : 0.0f;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
            if (lane == 0) logits[(int64_t)(r0 + warp)*out + row] = v;
        }
        __syncthreads();
    }
    pdl_trigger();
}

__global__ void router_topk_rows_kernel(const float* logits, const float* bias,
                                        int64_t nexp, int topk, float norm_eps,
                                        float weight_scale, int32_t* ids, float* weights) {
    __shared__ float probs[128], selection[128], selected[16];
    const int row = blockIdx.x;
    const float* lp = logits + (int64_t)row*nexp;
    for (int64_t e = threadIdx.x; e < nexp; e += blockDim.x) {
        const float p = 1.0f/(1.0f + expf(-lp[e]));
        probs[e] = p;
        selection[e] = p + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    for (int slot = 0; slot < topk; ++slot) {
        float best = -INFINITY; int best_id = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t e = lane + 32*j;
            if (e < nexp) {
                const float v = selection[e];
                if (v > best || (v == best && (int)e < best_id)) { best = v; best_id = (int)e; }
            }
        }
        ember::ops::cuda::detail::warp_max_index(best, best_id);
        if (lane == 0) {
            ids[row*topk + slot] = best_id;
            selected[slot] = probs[best_id];
            selection[best_id] = -INFINITY;
        }
        __syncwarp();
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int s = 0; s < topk; ++s) sum += selected[s];
        const float denom = sum + norm_eps;
        for (int s = 0; s < topk; ++s) weights[row*topk + s] = selected[s]/denom*weight_scale;
    }
}

__global__ void build_uses_kernel(const int32_t* ids, int topk, int rows,
                                  int32_t* union_ids, int32_t* union_count,
                                  int32_t* use_list, int32_t* use_counts, int max_rows) {
    // 256-thread parallel SMEM atomic histogram + compact union builder (eliminates 2048-iter serial bottleneck).
    __shared__ int map[128], counts[128], nunion;
    const int tid = threadIdx.x;
    if (tid < 128) { map[tid] = -1; counts[tid] = 0; }
    if (tid == 0) nunion = 0;
    __syncthreads();

    const int total = rows * topk;
    // Pass 1: count uses per expert in parallel across all 256 threads
    for (int i = tid; i < total; i += blockDim.x) {
        const int expert = ids[i];
        atomicAdd(&counts[expert], 1);
    }
    __syncthreads();

    // Pass 2: assign compact union indices for active experts (only 128 entries)
    if (tid == 0) {
        int nu = 0;
        for (int e = 0; e < 128; ++e) {
            if (counts[e] > 0) {
                map[e] = nu;
                union_ids[nu] = e;
                use_counts[nu] = counts[e];
                counts[e] = 0; // reset to use as atomic scatter cursor
                ++nu;
            }
        }
        for (int u = nu; u < 128; ++u) use_counts[u] = 0;
        *union_count = nu;
        nunion = nu;
    }
    __syncthreads();

    // Pass 3: scatter (position, slot) indices into compact per-expert use lists in parallel
    for (int i = tid; i < total; i += blockDim.x) {
        const int expert = ids[i];
        const int u = map[expert];
        const int at = atomicAdd(&counts[expert], 1);
        use_list[u * max_rows + at] = i;
    }
}

// Fused 1-block router top-k + expert union builder for rows <= 16 (DSpark verify).
// 1 warp per row selects top-k in registers (zero SMEM roundtrip for probs/selection),
// writes ids into SMEM, then thread 0 builds the compact union/use list in the same block!
__global__ void router_topk_and_uses_kernel(const float* logits, const float* bias,
                                            int64_t nexp, int topk, float norm_eps,
                                            float weight_scale, int32_t* ids, float* weights,
                                            int32_t* union_ids, int32_t* union_count,
                                            int32_t* use_list, int32_t* use_counts,
                                            int max_rows, int rows) {
    __shared__ int32_t sm_ids[256];
    __shared__ int map[128], counts[128];
    const int lane = threadIdx.x & 31;
    const int row = threadIdx.x >> 5;
    pdl_wait();
    if (row < rows) {
        const float* lp = logits + (int64_t)row * nexp;
        float prob[4], sel[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = lane + 32 * j;
            if (e < nexp) {
                const float p = 1.0f / (1.0f + __expf(-lp[e]));
                prob[j] = p;
                sel[j] = p + (bias ? bias[e] : 0.0f);
            } else {
                prob[j] = 0.0f;
                sel[j] = -INFINITY;
            }
        }
        float selected[16];
        for (int slot = 0; slot < topk; ++slot) {
            float best = -INFINITY;
            int best_id = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e = lane + 32 * j;
                const float v = sel[j];
                if (v > best || (v == best && e < best_id)) { best = v; best_id = e; }
            }
            ember::ops::cuda::detail::warp_max_index(best, best_id);
            const int win_id = __shfl_sync(0xffffffffu, best_id, 0);
            float win_prob = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (lane + 32 * j == win_id) {
                    win_prob = prob[j];
                    sel[j] = -INFINITY;
                }
            }
            win_prob = __shfl_sync(0xffffffffu, win_prob, win_id & 31);
            if (lane == 0) {
                const int flat_idx = row * topk + slot;
                ids[flat_idx] = win_id;
                sm_ids[flat_idx] = win_id;
                selected[slot] = win_prob;
            }
        }
        if (lane == 0) {
            float sum = 0.0f;
            for (int s = 0; s < topk; ++s) sum += selected[s];
            const float inv = weight_scale / (sum + norm_eps);
            for (int s = 0; s < topk; ++s) weights[row * topk + s] = selected[s] * inv;
        }
    }
    if (threadIdx.x < 128) { map[threadIdx.x] = -1; counts[threadIdx.x] = 0; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nunion = 0;
        const int total = rows * topk;
        for (int i = 0; i < total; ++i) {
            const int expert = sm_ids[i];
            int u = map[expert];
            if (u < 0) {
                u = nunion++;
                union_ids[u] = expert;
                map[expert] = u;
            }
            const int at = counts[u]++;
            use_list[u * max_rows + at] = i;
        }
        *union_count = nunion;
    }
    __syncthreads();
    if (threadIdx.x < 128) use_counts[threadIdx.x] = counts[threadIdx.x];
    pdl_trigger();
}

// IQ3_S planar rows, K=2304 target shape. Weight units owned by a lane are
// preloaded; positions using the expert come from the compact use list.
__global__ void iq3_gateup_kernel(
        const uint8_t* weights, int64_t row_stride, int64_t rows_per_expert,
        const int32_t* union_ids, const int32_t* union_count, const int32_t* use_list,
        const int32_t* use_counts, int topk, const uint8_t* aq8, int64_t act_stride,
        float* out, int max_rows) {
    constexpr int UNITS = 72, MU = 3;
    constexpr int64_t SIGN_OFF = UNITS*8, QH_OFF = SIGN_OFF + UNITS*4;
    constexpr int64_t NIB_OFF = QH_OFF + UNITS, SB_OFF = NIB_OFF + UNITS/2;
    __shared__ uint32_t grid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = iq3s_grid_ct[i];
    __syncthreads();
    pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t wid = (int64_t)blockIdx.x*(blockDim.x/32) + warp;
    const int64_t nw = (int64_t)gridDim.x*(blockDim.x/32);
    const int64_t total = rows_per_expert*(int64_t)*union_count;
    for (int64_t flat = wid; flat < total; flat += nw) {
        const int es = (int)(flat/rows_per_expert);
        const int64_t row = flat - (int64_t)es*rows_per_expert;
        const int expert = union_ids[es];
        const uint8_t* rb = weights + (int64_t)expert*rows_per_expert*row_stride + row*row_stride;
        uint2 qs[MU]; uint32_t sg[MU], qh[MU], nib[MU]; uint16_t sc[MU];
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            const int u = lane + 32*ui;
            if (u < UNITS) {
                qs[ui] = *reinterpret_cast<const uint2*>(rb + u*8);
                sg[ui] = *reinterpret_cast<const uint32_t*>(rb + SIGN_OFF + u*4);
                qh[ui] = rb[QH_OFF + u];
                const uint32_t nb = rb[NIB_OFF + u/2];
                nib[ui] = (u & 1) ? (nb >> 4) : (nb & 15);
                sc[ui] = *reinterpret_cast<const uint16_t*>(rb + SB_OFF + 2*(u/8));
            }
        }
        const int nu = use_counts[es];
        const int32_t* uses = use_list + es*max_rows;
        if (nu == 1) {
            const int use = uses[0], br = use / topk, slot = use - br * topk;
            const uint8_t* act = aq8 + (int64_t)br * act_stride;
            float acc = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32 * ui;
                if (u < UNITS) {
                    int32_t gsum = 0;
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t signbyte = (sg[ui] >> (8 * l)) & 0xffu;
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int e = 2 * l + half;
                            const uint32_t qsbyte = (e < 4) ? (qs[ui].x >> (8 * e)) : (qs[ui].y >> (8 * (e - 4)));
                            const uint32_t idx = (qsbyte & 0xffu) | (((qh[ui] >> e) & 1u) << 8);
                            const uint32_t signs4 = (signbyte >> (half * 4)) & 0xfu;
                            const uint32_t gridw = grid[idx];
                            const uint32_t t = (signs4 * 0x10204080u) & 0x80808080u;
                            const uint32_t cm = t >> 7, m = cm * 0xffu;
                            gsum = __dp4a((int)((gridw ^ m) + cm), (int)act_qword(act, u, e), gsum);
                        }
                    }
                    const int ls = 1 + 2 * (int)nib[ui];
                    acc += scaled_contrib(fp16b_to_fp32(sc[ui]), act_scale(act, u), gsum * ls);
                }
            }
            acc = warp_reduce_f32(acc);
            if (lane == 0) out[((int64_t)br * topk + slot) * rows_per_expert + row] = acc;
            continue;
        }
        uint32_t sgrid[MU][8];
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            const int u = lane + 32*ui;
            if (u < UNITS) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int e = 2*l + half;
                        const uint32_t signbyte = (sg[ui] >> (8*l)) & 0xffu;
                        const uint32_t qsbyte = (e < 4) ? (qs[ui].x >> (8*e)) : (qs[ui].y >> (8*(e - 4)));
                        const uint32_t idx = (qsbyte & 0xffu) | (((qh[ui] >> e) & 1u) << 8);
                        const uint32_t signs4 = (signbyte >> (half*4)) & 0xfu;
                        const uint32_t gridw = grid[idx];
                        const uint32_t t = (signs4*0x10204080u) & 0x80808080u;
                        const uint32_t cm = t >> 7, m = cm*0xffu;
                        sgrid[ui][e] = (gridw ^ m) + cm;
                    }
                }
            }
        }
        int z = 0;
        for (; z + 1 < nu; z += 2) {
            const int u0 = uses[z], br0 = u0/topk, sl0 = u0 - br0*topk;
            const int u1 = uses[z+1], br1 = u1/topk, sl1 = u1 - br1*topk;
            const uint8_t* a0 = aq8 + (int64_t)br0*act_stride;
            const uint8_t* a1 = aq8 + (int64_t)br1*act_stride;
            float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32*ui;
                if (u < UNITS) {
                    int32_t gsum0 = 0, gsum1 = 0;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int sgw = (int)sgrid[ui][e];
                        gsum0 = __dp4a(sgw, (int)act_qword(a0, u, e), gsum0);
                        gsum1 = __dp4a(sgw, (int)act_qword(a1, u, e), gsum1);
                    }
                    const float dw = fp16b_to_fp32(sc[ui]);
                    const int ls = 1 + 2*(int)nib[ui];
                    acc0 += scaled_contrib(dw, act_scale(a0, u), gsum0*ls);
                    acc1 += scaled_contrib(dw, act_scale(a1, u), gsum1*ls);
                }
            }
            acc0 = warp_reduce_f32(acc0);
            acc1 = warp_reduce_f32(acc1);
            if (lane == 0) {
                out[((int64_t)br0*topk + sl0)*rows_per_expert + row] = acc0;
                out[((int64_t)br1*topk + sl1)*rows_per_expert + row] = acc1;
            }
        }
        for (; z < nu; ++z) {
            const int use = uses[z], br = use/topk, slot = use - br*topk;
            const uint8_t* act = aq8 + (int64_t)br*act_stride;
            float acc = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32*ui;
                if (u < UNITS) {
                    int32_t gsum = 0;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        gsum = __dp4a((int)sgrid[ui][e], (int)act_qword(act, u, e), gsum);
                    }
                    const int ls = 1 + 2*(int)nib[ui];
                    acc += scaled_contrib(fp16b_to_fp32(sc[ui]), act_scale(act, u), gsum*ls);
                }
            }
            acc = warp_reduce_f32(acc);
            if (lane == 0) out[((int64_t)br*topk + slot)*rows_per_expert + row] = acc;
        }
    }
    pdl_trigger();
}

__global__ void situ_q8_slots_kernel(const float* gateup, int64_t nff, int slots,
                                     int rows, float beta, float lb, uint8_t* out) {
    extern __shared__ float dummy[]; (void)dummy;
    const int lane = threadIdx.x & 31;
    const int64_t warp = ((int64_t)blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int64_t units = nff/32, per = units*slots;
    if (warp >= per*rows) return;
    const int row = (int)(warp/per);
    const int64_t rw = warp - (int64_t)row*per;
    const int slot = (int)(rw/units);
    const int64_t unit = rw - (int64_t)slot*units;
    const int64_t base = ((int64_t)row*slots + slot)*2*nff;
    const int64_t i = unit*32 + lane;
    const float gate = gateup[base + i];
    const float up = gateup[base + nff + i];
    float a = tanhf(gate*(1.0f/beta));
    a = a*beta;
    a = a*(1.0f/(1.0f + expf(-gate)));
    float u = up;
    if (lb > 0.0f) { u = tanhf(u*(1.0f/lb)); u = u*lb; }
    // Same emission arithmetic as quantize_q8_1.
    float xv = a*u, amax = fabsf(xv);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float d = amax/127.0f;
    const int q = amax == 0.0f ? 0 : (int)roundf(xv/d);
    uint8_t* ob = out + ((int64_t)row*slots + slot)*units*36 + unit*36;
    ob[4 + lane] = (uint8_t)(int8_t)q;
    int sum = q;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    if (lane == 0) {
        const __half hd = __float2half_rn(d), hs = __float2half_rn(d*(float)sum);
        const uint16_t ud = *reinterpret_cast<const uint16_t*>(&hd), us = *reinterpret_cast<const uint16_t*>(&hs);
        ob[0]=ud&255; ob[1]=ud>>8; ob[2]=us&255; ob[3]=us>>8;
    }
}

template<int MU, bool ACT_PER_SLOT>
__global__ void iq4_union_kernel(
        const uint8_t* weights, int64_t row_stride, int64_t rows_per_expert,
        const int32_t* union_ids, const int32_t* union_count, const int32_t* use_list,
        const int32_t* use_counts, int topk, const uint8_t* aq8, int64_t act_stride,
        int64_t K, float* out, int max_rows) {
    constexpr ember::gemv2::iq4nl_lut lut = ember::gemv2::make_iq4nl_lut();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t wid = (int64_t)blockIdx.x*(blockDim.x/32) + warp;
    const int64_t nw = (int64_t)gridDim.x*(blockDim.x/32);
    pdl_wait();
    const int64_t total = rows_per_expert*(int64_t)*union_count;
    const int units = (int)(K/32);
    const int64_t scale_off = (int64_t)units*16;
    for (int64_t flat = wid; flat < total; flat += nw) {
        const int es = (int)(flat/rows_per_expert);
        const int64_t row = flat - (int64_t)es*rows_per_expert;
        const int expert = union_ids[es];
        const uint8_t* wr = weights + (int64_t)expert*rows_per_expert*row_stride + row*row_stride;
        uint4 qv[MU]; uint16_t sc[MU];
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            const int u = lane + 32*ui;
            if (u < units) {
                qv[ui] = *reinterpret_cast<const uint4*>(wr + u*16);
                sc[ui] = *reinterpret_cast<const uint16_t*>(wr + scale_off + 2*u);
            }
        }
        const int nu = use_counts[es];
        const int32_t* uses = use_list + es*max_rows;
        if (nu == 1) {
            const int use = uses[0], br = use / topk, slot = use - br * topk;
            const uint8_t* act = ACT_PER_SLOT ? (aq8 + ((int64_t)br * topk + slot) * act_stride)
                                              : (aq8 + (int64_t)br * act_stride);
            float acc = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32 * ui;
                if (u < units) {
                    const uint32_t words[4] = {qv[ui].x, qv[ui].y, qv[ui].z, qv[ui].w};
                    int32_t sumi = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t g0 = ember::gemv2::iq4nl_gather4x16(lut, words[w]);
                        const uint32_t g1 = ember::gemv2::iq4nl_gather4x16(lut, words[w] >> 16);
                        sumi = __dp4a((int)g0, (int)act_qword(act, u, w), sumi);
                        sumi = __dp4a((int)g1, (int)act_qword(act, u, w + 4), sumi);
                    }
                    acc += scaled_contrib(fp16b_to_fp32(sc[ui]), act_scale(act, u), sumi);
                }
            }
            acc = warp_reduce_f32(acc);
            if (lane == 0) out[((int64_t)br * topk + slot) * rows_per_expert + row] = acc;
            continue;
        }
        uint32_t gathered[MU][8];
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            if (lane + 32 * ui < units) {
                const uint32_t words[4] = {qv[ui].x, qv[ui].y, qv[ui].z, qv[ui].w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    gathered[ui][w] = ember::gemv2::iq4nl_gather4x16(lut, words[w]);
                    gathered[ui][w + 4] = ember::gemv2::iq4nl_gather4x16(lut, words[w] >> 16);
                }
            }
        }
        int z = 0;
        for (; z + 1 < nu; z += 2) {
            const int u0 = uses[z], br0 = u0/topk, sl0 = u0 - br0*topk;
            const int u1 = uses[z+1], br1 = u1/topk, sl1 = u1 - br1*topk;
            const uint8_t* a0 = ACT_PER_SLOT ? (aq8 + ((int64_t)br0*topk + sl0)*act_stride) : (aq8 + (int64_t)br0*act_stride);
            const uint8_t* a1 = ACT_PER_SLOT ? (aq8 + ((int64_t)br1*topk + sl1)*act_stride) : (aq8 + (int64_t)br1*act_stride);
            float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32*ui;
                if (u < units) {
                    int32_t sumi0 = 0, sumi1 = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const int gw0 = (int)gathered[ui][w], gw1 = (int)gathered[ui][w + 4];
                        sumi0 = __dp4a(gw0, (int)act_qword(a0, u, w), sumi0);
                        sumi0 = __dp4a(gw1, (int)act_qword(a0, u, w + 4), sumi0);
                        sumi1 = __dp4a(gw0, (int)act_qword(a1, u, w), sumi1);
                        sumi1 = __dp4a(gw1, (int)act_qword(a1, u, w + 4), sumi1);
                    }
                    const float dw = fp16b_to_fp32(sc[ui]);
                    acc0 += scaled_contrib(dw, act_scale(a0, u), sumi0);
                    acc1 += scaled_contrib(dw, act_scale(a1, u), sumi1);
                }
            }
            acc0 = warp_reduce_f32(acc0);
            acc1 = warp_reduce_f32(acc1);
            if (lane == 0) {
                out[((int64_t)br0*topk + sl0)*rows_per_expert + row] = acc0;
                out[((int64_t)br1*topk + sl1)*rows_per_expert + row] = acc1;
            }
        }
        for (; z < nu; ++z) {
            const int use = uses[z], br = use/topk, slot = use - br*topk;
            const uint8_t* act = ACT_PER_SLOT ? (aq8 + ((int64_t)br*topk + slot)*act_stride)
                                              : (aq8 + (int64_t)br*act_stride);
            float acc = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32*ui;
                if (u < units) {
                    int32_t sumi = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        sumi = __dp4a((int)gathered[ui][w], (int)act_qword(act, u, w), sumi);
                        sumi = __dp4a((int)gathered[ui][w + 4], (int)act_qword(act, u, w + 4), sumi);
                    }
                    acc += scaled_contrib(fp16b_to_fp32(sc[ui]), act_scale(act, u), sumi);
                }
            }
            acc = warp_reduce_f32(acc);
            if (lane == 0) out[((int64_t)br*topk + slot)*rows_per_expert + row] = acc;
        }
    }
    pdl_trigger();
}

template <int MU, bool ACT_PER_SLOT>
__global__ void mxfp4_union_kernel(
        const uint8_t* weights, int64_t row_stride, int64_t rows_per_expert,
        const int32_t* union_ids, const int32_t* union_count, const int32_t* use_list,
        const int32_t* use_counts, int topk, const uint8_t* aq8, int64_t act_stride,
        int64_t K, float* out, int max_rows) {
    constexpr ember::gemv2::iq4nl_lut lut = ember::gemv2::make_mxfp4_lut();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t wid = (int64_t)blockIdx.x*(blockDim.x/32) + warp;
    const int64_t nw = (int64_t)gridDim.x*(blockDim.x/32);
    pdl_wait();
    const int64_t total = rows_per_expert*(int64_t)*union_count;
    const int units = (int)(K/32);
    const int64_t scale_off = (int64_t)units*16;
    for (int64_t flat = wid; flat < total; flat += nw) {
        const int es = (int)(flat/rows_per_expert);
        const int64_t row = flat - (int64_t)es*rows_per_expert;
        const int expert = union_ids[es];
        const uint8_t* wr = weights + (int64_t)expert*rows_per_expert*row_stride + row*row_stride;
        uint4 qv[MU]; uint8_t sc[MU];
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            const int u = lane + 32*ui;
            if (u < units) {
                qv[ui] = *reinterpret_cast<const uint4*>(wr + u*16);
                sc[ui] = wr[scale_off + u];
            }
        }
        const int nu = use_counts[es];
        const int32_t* uses = use_list + es*max_rows;
        if (nu == 1) {
            const int use = uses[0], br = use / topk, slot = use - br * topk;
            const uint8_t* act = ACT_PER_SLOT ? (aq8 + ((int64_t)br * topk + slot) * act_stride)
                                              : (aq8 + (int64_t)br * act_stride);
            float acc = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32 * ui;
                if (u < units) {
                    const uint32_t words[4] = {qv[ui].x, qv[ui].y, qv[ui].z, qv[ui].w};
                    int32_t sumi = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t g0 = ember::gemv2::iq4nl_gather4x16(lut, words[w]);
                        const uint32_t g1 = ember::gemv2::iq4nl_gather4x16(lut, words[w] >> 16);
                        sumi = __dp4a((int)g0, (int)act_qword(act, u, w), sumi);
                        sumi = __dp4a((int)g1, (int)act_qword(act, u, w + 4), sumi);
                    }
                    acc += scaled_contrib(ember::gemv2::e8m0_to_fp32_half(sc[ui]), act_scale(act, u), sumi);
                }
            }
            acc = warp_reduce_f32(acc);
            if (lane == 0) out[((int64_t)br * topk + slot) * rows_per_expert + row] = acc;
            continue;
        }
        uint32_t gathered[MU][8];
#pragma unroll
        for (int ui = 0; ui < MU; ++ui) {
            if (lane + 32 * ui < units) {
                const uint32_t words[4] = {qv[ui].x, qv[ui].y, qv[ui].z, qv[ui].w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    gathered[ui][w] = ember::gemv2::iq4nl_gather4x16(lut, words[w]);
                    gathered[ui][w + 4] = ember::gemv2::iq4nl_gather4x16(lut, words[w] >> 16);
                }
            }
        }
        int z = 0;
        for (; z + 1 < nu; z += 2) {
            const int u0 = uses[z], br0 = u0/topk, sl0 = u0 - br0*topk;
            const int u1 = uses[z+1], br1 = u1/topk, sl1 = u1 - br1*topk;
            const uint8_t* a0 = ACT_PER_SLOT ? (aq8 + ((int64_t)br0*topk + sl0)*act_stride) : (aq8 + (int64_t)br0*act_stride);
            const uint8_t* a1 = ACT_PER_SLOT ? (aq8 + ((int64_t)br1*topk + sl1)*act_stride) : (aq8 + (int64_t)br1*act_stride);
            float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32*ui;
                if (u < units) {
                    int32_t sumi0 = 0, sumi1 = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const int gw0 = (int)gathered[ui][w], gw1 = (int)gathered[ui][w + 4];
                        sumi0 = __dp4a(gw0, (int)act_qword(a0, u, w), sumi0);
                        sumi0 = __dp4a(gw1, (int)act_qword(a0, u, w + 4), sumi0);
                        sumi1 = __dp4a(gw0, (int)act_qword(a1, u, w), sumi1);
                        sumi1 = __dp4a(gw1, (int)act_qword(a1, u, w + 4), sumi1);
                    }
                    const float dw = ember::gemv2::e8m0_to_fp32_half(sc[ui]);
                    acc0 += scaled_contrib(dw, act_scale(a0, u), sumi0);
                    acc1 += scaled_contrib(dw, act_scale(a1, u), sumi1);
                }
            }
            acc0 = warp_reduce_f32(acc0);
            acc1 = warp_reduce_f32(acc1);
            if (lane == 0) {
                out[((int64_t)br0*topk + sl0)*rows_per_expert + row] = acc0;
                out[((int64_t)br1*topk + sl1)*rows_per_expert + row] = acc1;
            }
        }
        for (; z < nu; ++z) {
            const int use = uses[z], br = use/topk, slot = use - br*topk;
            const uint8_t* act = ACT_PER_SLOT
                ? (aq8 + ((int64_t)br*topk + slot)*act_stride)
                : (aq8 + (int64_t)br*act_stride);
            float acc = 0.0f;
#pragma unroll
            for (int ui = 0; ui < MU; ++ui) {
                const int u = lane + 32*ui;
                if (u < units) {
                    int32_t sumi = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        sumi = __dp4a((int)gathered[ui][w], (int)act_qword(act, u, w), sumi);
                        sumi = __dp4a((int)gathered[ui][w + 4], (int)act_qword(act, u, w + 4), sumi);
                    }
                    acc += scaled_contrib(ember::gemv2::e8m0_to_fp32_half(sc[ui]), act_scale(act, u), sumi);
                }
            }
            acc = warp_reduce_f32(acc);
            if (lane == 0) out[((int64_t)br*topk + slot)*rows_per_expert + row] = acc;
        }
    }
    pdl_trigger();
}

__global__ void weighted_sum_rows_kernel(const float* experts, const float* weights,
                                         float* out, int64_t n, int topk) {
    const int64_t i = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = blockIdx.y;
    const int64_t base = (int64_t)row*topk*n;
    float sum = experts[base + i]*weights[row*topk];
    for (int e = 1; e < topk; ++e) sum = sum + experts[base + (int64_t)e*n + i]*weights[row*topk + e];
    out[(int64_t)row*n + i] = sum;
}

inline int grid_threads(int64_t warps) { return (int)((warps*32 + threads - 1)/threads); }

} // namespace

cudaError_t gemv_q8_rows(const q8_rows_seg* segs, int nsegs, int64_t rb,
                         int64_t K, bool split, int rows, cudaStream_t stream) {
    return launch_q8(segs, nsegs, rb, K, split, rows, stream);
}
cudaError_t router_matvec_rows(const float* weights, const float* x, float* logits,
                               int64_t in, int64_t out, int rows, cudaStream_t stream) {
    router_matvec_rows_kernel<<<(unsigned)out, threads, 0, stream>>>(weights, x, logits, in, out, rows);
    return cudaGetLastError();
}
cudaError_t router_topk_rows(const float* logits, const float* bias, int64_t nexp,
                             int topk, float norm_eps, float weight_scale,
                             int32_t* ids, float* weights, int rows, cudaStream_t stream) {
    router_topk_rows_kernel<<<rows, 128, 0, stream>>>(logits, bias, nexp, topk, norm_eps, weight_scale, ids, weights);
    return cudaGetLastError();
}
cudaError_t build_expert_uses(const int32_t* ids, int topk, int rows,
                              int32_t* union_ids, int32_t* union_count,
                              int32_t* use_list, int32_t* use_counts,
                              int max_rows, cudaStream_t stream) {
    build_uses_kernel<<<1, 256, 0, stream>>>(ids, topk, rows, union_ids, union_count, use_list, use_counts, max_rows);
    return cudaGetLastError();
}
cudaError_t router_topk_and_uses(const float* logits, const float* bias, int64_t nexp,
                                 int topk, float norm_eps, float weight_scale,
                                 int32_t* ids, float* weights,
                                 int32_t* union_ids, int32_t* union_count,
                                 int32_t* use_list, int32_t* use_counts,
                                 int max_rows, int rows, cudaStream_t stream) {
    const int nt = rows <= 8 ? 256 : 512;
    router_topk_and_uses_kernel<<<1, nt, 0, stream>>>(
        logits, bias, nexp, topk, norm_eps, weight_scale, ids, weights,
        union_ids, union_count, use_list, use_counts, max_rows, rows);
    return cudaGetLastError();
}
// INT8 Tensor Core m16n8k32 IQ3_S MoE union kernel (64 rows x 16 uses per CTA tile).
__device__ __forceinline__ uint32_t iq3s_decode_e(const uint32_t* __restrict__ grid,
                                                  const uint8_t* __restrict__ rb,
                                                  int u, int e) {
    constexpr int UNITS = 72;
    constexpr int64_t SIGN_OFF = UNITS * 8;
    constexpr int64_t QH_OFF = SIGN_OFF + UNITS * 4;
    const uint8_t qsbyte = rb[u * 8 + e];
    const uint8_t qhb = rb[QH_OFF + u];
    const uint32_t idx = (uint32_t)qsbyte | ((((uint32_t)qhb >> e) & 1u) << 8);
    const uint8_t signbyte = rb[SIGN_OFF + u * 4 + (e >> 1)];
    const uint32_t signs4 = ((uint32_t)signbyte >> ((e & 1) * 4)) & 0xfu;
    const uint32_t gridw = grid[idx];
    const uint32_t t = (signs4 * 0x10204080u) & 0x80808080u;
    const uint32_t cm = t >> 7, m = cm * 0xffu;
    return (gridw ^ m) + cm;
}

// Fast direct-L2 INT8 Tensor Core m16n8k32 IQ3_S MoE union kernel (64 rows x 32 uses, KU=2, grid=560).
__device__ __forceinline__ void iq3s_decode_pair(const uint32_t* __restrict__ grid,
                                                 const uint8_t* __restrict__ rb,
                                                 int u, int tg, uint32_t& lo_out, uint32_t& hi_out) {
    constexpr int UNITS = 72;
    constexpr int64_t SIGN_OFF = UNITS * 8;
    constexpr int64_t QH_OFF = SIGN_OFF + UNITS * 4;
    const uint8_t qhb = __ldg(rb + QH_OFF + u);
    const uint8_t qs0 = __ldg(rb + u * 8 + tg);
    const uint8_t qs1 = __ldg(rb + u * 8 + tg + 4);
    const uint32_t idx0 = (uint32_t)qs0 | ((((uint32_t)qhb >> tg) & 1u) << 8);
    const uint32_t idx1 = (uint32_t)qs1 | ((((uint32_t)qhb >> (tg + 4)) & 1u) << 8);
    const uint8_t sg0 = __ldg(rb + SIGN_OFF + u * 4 + (tg >> 1));
    const uint8_t sg1 = __ldg(rb + SIGN_OFF + u * 4 + 2 + (tg >> 1));
    const uint32_t s4_0 = ((uint32_t)sg0 >> ((tg & 1) * 4)) & 0xfu;
    const uint32_t s4_1 = ((uint32_t)sg1 >> ((tg & 1) * 4)) & 0xfu;
    const uint32_t g0 = grid[idx0];
    const uint32_t g1 = grid[idx1];
    const uint32_t t0 = (s4_0 * 0x10204080u) & 0x80808080u;
    const uint32_t t1 = (s4_1 * 0x10204080u) & 0x80808080u;
    const uint32_t cm0 = t0 >> 7, m0 = cm0 * 0xffu;
    const uint32_t cm1 = t1 >> 7, m1 = cm1 * 0xffu;
    lo_out = (g0 ^ m0) + cm0;
    hi_out = (g1 ^ m1) + cm1;
}

__global__ void iq3_gateup_mma_kernel(
        const uint8_t* __restrict__ weights, int64_t row_stride, int64_t rows_per_expert,
        const int32_t* __restrict__ union_ids, const int32_t* __restrict__ union_count,
        const int32_t* __restrict__ use_list, const int32_t* __restrict__ use_counts,
        int topk, const uint8_t* __restrict__ aq8, int64_t act_stride,
        float* __restrict__ out, int max_rows) {
    constexpr int UNITS = 72;
    constexpr int64_t SIGN_OFF = UNITS * 8;
    constexpr int64_t QH_OFF = SIGN_OFF + UNITS * 4;
    constexpr int64_t NIB_OFF = QH_OFF + UNITS;
    constexpr int64_t SB_OFF = NIB_OFF + UNITS / 2;

    __shared__ uint32_t grid[512];
    __shared__ uint32_t sm_a[2][64][8];
    __shared__ float sm_da[2][64];
    __shared__ int sm_br[64];
    __shared__ int sm_use[64];

    const int tid = threadIdx.x;
    for (int i = tid; i < 512; i += 128) grid[i] = iq3s_grid_ct[i];
    __syncthreads();
    pdl_wait();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int64_t tiles_per_exp = (rows_per_expert + 63) >> 6;
    const int64_t total_tiles = tiles_per_exp * (int64_t)(*union_count);

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int es = (int)(tile / tiles_per_exp);
        const int64_t m_tile = (tile - (int64_t)es * tiles_per_exp) << 6;
        const int expert = union_ids[es];
        const int nu = use_counts[es];
        const int32_t* uses = use_list + es * max_rows;
        const int64_t m0 = m_tile + (int64_t)warp * 16;
        const int64_t r0 = m0 + grp;
        const int64_t r1 = m0 + grp + 8;
        const bool vr0 = (r0 < rows_per_expert);
        const bool vr1 = (r1 < rows_per_expert);
        const uint8_t* exp_base = weights + (int64_t)expert * rows_per_expert * row_stride;
        const uint8_t* rb0 = vr0 ? (exp_base + r0 * row_stride) : nullptr;
        const uint8_t* rb1 = vr1 ? (exp_base + r1 * row_stride) : nullptr;

        for (int z0 = 0; z0 < nu; z0 += 64) {
            const int nz = (nu - z0 < 64) ? (nu - z0) : 64;
            if (tid < 64) {
                if (tid < nz) {
                    const int u_id = uses[z0 + tid];
                    sm_use[tid] = u_id;
                    sm_br[tid] = u_id / topk;
                } else {
                    sm_use[tid] = -1;
                    sm_br[tid] = 0;
                }
            }
            __syncthreads();

            float acc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }
            for (int u0 = 0; u0 < UNITS; u0 += 2) {
#pragma unroll
                for (int ui = 0; ui < 2; ++ui) {
                    const int u = u0 + ui;
                    const int tok = tid >> 1;
                    const int woff = (tid & 1) << 2;
                    if (tok < nz) {
                        const uint8_t* ap = aq8 + (int64_t)sm_br[tok] * act_stride + (int64_t)u * 36;
                        const uint32_t* a32 = reinterpret_cast<const uint32_t*>(ap + 4 + woff * 4);
                        sm_a[ui][tok][woff + 0] = a32[0];
                        sm_a[ui][tok][woff + 1] = a32[1];
                        sm_a[ui][tok][woff + 2] = a32[2];
                        sm_a[ui][tok][woff + 3] = a32[3];
                        if (woff == 0) sm_da[ui][tok] = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(ap));
                    } else {
                        sm_a[ui][tok][woff + 0] = 0u;
                        sm_a[ui][tok][woff + 1] = 0u;
                        sm_a[ui][tok][woff + 2] = 0u;
                        sm_a[ui][tok][woff + 3] = 0u;
                        if (woff == 0) sm_da[ui][tok] = 0.0f;
                    }
                }
                __syncthreads();

#pragma unroll
                for (int ui = 0; ui < 2; ++ui) {
                    const int u = u0 + ui;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    float dw0 = 0.0f, dw1 = 0.0f;
                    if (vr0) {
                        iq3s_decode_pair(grid, rb0, u, tg, a0, a2);
                        const uint32_t nb = rb0[NIB_OFF + (u >> 1)];
                        const int ls = 1 + 2 * (int)((u & 1) ? (nb >> 4) : (nb & 15));
                        dw0 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(rb0 + SB_OFF + 2 * (u >> 3))) * (float)ls;
                    }
                    if (vr1) {
                        iq3s_decode_pair(grid, rb1, u, tg, a1, a3);
                        const uint32_t nb = rb1[NIB_OFF + (u >> 1)];
                        const int ls = 1 + 2 * (int)((u & 1) ? (nb >> 4) : (nb & 15));
                        dw1 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(rb1 + SB_OFF + 2 * (u >> 3))) * (float)ls;
                    }
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt * 8 >= nz) break;
                        const int nb = nt * 8;
                        const uint32_t b0 = sm_a[ui][nb + grp][tg];
                        const uint32_t b1 = sm_a[ui][nb + grp][tg + 4];
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        const float da0 = sm_da[ui][nb + tg * 2];
                        const float da1 = sm_da[ui][nb + tg * 2 + 1];
                        acc[nt][0] = fmaf(dw0 * da0, (float)d0, acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * da1, (float)d1, acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * da0, (float)d2, acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * da1, (float)d3, acc[nt][3]);
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tg * 2;
                const int c1 = c0 + 1;
                if (vr0) {
                    if (c0 < nz) out[(int64_t)sm_use[c0] * rows_per_expert + r0] = acc[nt][0];
                    if (c1 < nz) out[(int64_t)sm_use[c1] * rows_per_expert + r0] = acc[nt][1];
                }
                if (vr1) {
                    if (c0 < nz) out[(int64_t)sm_use[c0] * rows_per_expert + r1] = acc[nt][2];
                    if (c1 < nz) out[(int64_t)sm_use[c1] * rows_per_expert + r1] = acc[nt][3];
                }
            }
            __syncthreads();
        }
    }
    pdl_trigger();
}

// Fast direct-L2 INT8 Tensor Core m16n8k32 IQ4_NL MoE union kernel (64 rows x 32 uses, KU=2, grid=560).
template <bool ACT_PER_SLOT>
__global__ void iq4_union_mma_kernel(
        const uint8_t* __restrict__ weights, int64_t row_stride, int64_t rows_per_expert,
        const int32_t* __restrict__ union_ids, const int32_t* __restrict__ union_count,
        const int32_t* __restrict__ use_list, const int32_t* __restrict__ use_counts,
        int topk, const uint8_t* __restrict__ aq8, int64_t act_stride,
        int64_t K, float* __restrict__ out, int max_rows) {
    constexpr ember::gemv2::iq4nl_lut lut = ember::gemv2::make_iq4nl_lut();
    __shared__ uint32_t sm_a[2][64][8];
    __shared__ float sm_da[2][64];
    __shared__ int sm_act_idx[64];
    __shared__ int sm_use[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int units = (int)(K >> 5);
    const int64_t scale_off = (int64_t)units * 16;

    pdl_wait();
    const int64_t tiles_per_exp = (rows_per_expert + 63) >> 6;
    const int64_t total_tiles = tiles_per_exp * (int64_t)(*union_count);

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int es = (int)(tile / tiles_per_exp);
        const int64_t m_tile = (tile - (int64_t)es * tiles_per_exp) << 6;
        const int expert = union_ids[es];
        const int nu = use_counts[es];
        const int32_t* uses = use_list + es * max_rows;
        const int64_t m0 = m_tile + (int64_t)warp * 16;
        const int64_t r0 = m0 + grp;
        const int64_t r1 = m0 + grp + 8;
        const bool vr0 = (r0 < rows_per_expert);
        const bool vr1 = (r1 < rows_per_expert);
        const uint8_t* exp_base = weights + (int64_t)expert * rows_per_expert * row_stride;
        const uint8_t* w0 = vr0 ? (exp_base + r0 * row_stride) : nullptr;
        const uint8_t* w1 = vr1 ? (exp_base + r1 * row_stride) : nullptr;

        for (int z0 = 0; z0 < nu; z0 += 64) {
            const int nz = (nu - z0 < 64) ? (nu - z0) : 64;
            if (tid < 64) {
                if (tid < nz) {
                    const int u_id = uses[z0 + tid];
                    sm_use[tid] = u_id;
                    sm_act_idx[tid] = ACT_PER_SLOT ? u_id : (u_id / topk);
                } else {
                    sm_use[tid] = -1;
                    sm_act_idx[tid] = 0;
                }
            }
            __syncthreads();

            float acc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }
            for (int u0 = 0; u0 < units; u0 += 2) {
#pragma unroll
                for (int ui = 0; ui < 2; ++ui) {
                    const int u = u0 + ui;
                    const int tok = tid >> 1;
                    const int woff = (tid & 1) << 2;
                    if (tok < nz) {
                        const uint8_t* ap = aq8 + (int64_t)sm_act_idx[tok] * act_stride + (int64_t)u * 36;
                        const uint32_t* a32 = reinterpret_cast<const uint32_t*>(ap + 4 + woff * 4);
                        sm_a[ui][tok][woff + 0] = a32[0];
                        sm_a[ui][tok][woff + 1] = a32[1];
                        sm_a[ui][tok][woff + 2] = a32[2];
                        sm_a[ui][tok][woff + 3] = a32[3];
                        if (woff == 0) sm_da[ui][tok] = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(ap));
                    } else {
                        sm_a[ui][tok][woff + 0] = 0u;
                        sm_a[ui][tok][woff + 1] = 0u;
                        sm_a[ui][tok][woff + 2] = 0u;
                        sm_a[ui][tok][woff + 3] = 0u;
                        if (woff == 0) sm_da[ui][tok] = 0.0f;
                    }
                }
                __syncthreads();

#pragma unroll
                for (int ui = 0; ui < 2; ++ui) {
                    const int u = u0 + ui;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    float dw0 = 0.0f, dw1 = 0.0f;
                    if (vr0) {
                        const uint32_t nb0 = *reinterpret_cast<const uint32_t*>(w0 + u * 16 + tg * 4);
                        a0 = ember::gemv2::iq4nl_gather4x16(lut, nb0);
                        a2 = ember::gemv2::iq4nl_gather4x16(lut, nb0 >> 16);
                        dw0 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(w0 + scale_off + 2 * u));
                    }
                    if (vr1) {
                        const uint32_t nb1 = *reinterpret_cast<const uint32_t*>(w1 + u * 16 + tg * 4);
                        a1 = ember::gemv2::iq4nl_gather4x16(lut, nb1);
                        a3 = ember::gemv2::iq4nl_gather4x16(lut, nb1 >> 16);
                        dw1 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(w1 + scale_off + 2 * u));
                    }
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt * 8 >= nz) break;
                        const int nb = nt * 8;
                        const uint32_t b0 = sm_a[ui][nb + grp][tg];
                        const uint32_t b1 = sm_a[ui][nb + grp][tg + 4];
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        const float da0 = sm_da[ui][nb + tg * 2];
                        const float da1 = sm_da[ui][nb + tg * 2 + 1];
                        acc[nt][0] = fmaf(dw0 * da0, (float)d0, acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * da1, (float)d1, acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * da0, (float)d2, acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * da1, (float)d3, acc[nt][3]);
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tg * 2;
                const int c1 = c0 + 1;
                if (vr0) {
                    if (c0 < nz) out[(int64_t)sm_use[c0] * rows_per_expert + r0] = acc[nt][0];
                    if (c1 < nz) out[(int64_t)sm_use[c1] * rows_per_expert + r0] = acc[nt][1];
                }
                if (vr1) {
                    if (c0 < nz) out[(int64_t)sm_use[c0] * rows_per_expert + r1] = acc[nt][2];
                    if (c1 < nz) out[(int64_t)sm_use[c1] * rows_per_expert + r1] = acc[nt][3];
                }
            }
            __syncthreads();
        }
    }
    pdl_trigger();
}

// Vectorized __dp4a batched Q6_K x Q8_1 GEMV (for output.weight / LM head and attn_output).
// 1 warp = 1 output row, 4 groups of 8 lanes process 4 superblocks in parallel, each lane
// unpacks 4 consecutive Q6_K weights into int8x4 and executes __dp4a across up to 8 tokens.
__device__ __forceinline__ uint32_t pack_q6k_4(uint32_t ql4, uint32_t qh4, int ql_shift, int qh_shift) {
    uint32_t out = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t lo = (ql4 >> (8 * k + ql_shift)) & 0xFu;
        const uint32_t hi = ((qh4 >> (8 * k + qh_shift)) & 3u) << 4;
        const int8_t v = (int8_t)((int)(lo | hi) - 32);
        out |= ((uint32_t)(uint8_t)v) << (8 * k);
    }
    return out;
}

__global__ void __launch_bounds__(256, 4) gemv_q6_k_rows_kernel(
        const uint8_t* __restrict__ W, int64_t row_bytes,
        const uint8_t* __restrict__ aq8, int64_t act_stride,
        int64_t K, int64_t rows,
        float* __restrict__ out, int64_t out_stride, int batch) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int64_t myrow = (int64_t)blockIdx.x * 8 + warp;
    const bool valid = (myrow < rows);
    const uint8_t* wr = valid ? (W + myrow * row_bytes) : nullptr;
    const int nb = (int)(K / 256);
    const int grp = lane >> 3;   // 0..3 (4 superblocks in parallel per warp)
    const int z = lane & 7;      // 0..7 (4 elements per lane -> 32 elements = 1 Q8_1 unit)
    const int is = z >> 2;       // 0 for elems 0..15, 1 for elems 16..31
    __shared__ uint32_t sm_aq8[8][72 * 9];
    const bool use_sm = (K == 2304);
    pdl_wait();
    for (int r0 = 0; r0 < batch; r0 += 8) {
        const int nr = (batch - r0 < 8) ? (batch - r0) : 8;
        if (use_sm) {
            const int total_w = nr * (72 * 9);
            for (int idx = (int)threadIdx.x; idx < total_w; idx += 256) {
                const int ri = idx / (72 * 9);
                const int w = idx - ri * (72 * 9);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(aq8 + (int64_t)(r0 + ri) * act_stride);
                sm_aq8[ri][w] = src[w];
            }
            __syncthreads();
        }
        if (valid) {
            float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int sb = grp; sb < nb; sb += 4) {
                const uint8_t* blk = wr + (int64_t)sb * 210;
                const uint16_t dbits = *reinterpret_cast<const uint16_t*>(blk + 208);
                const float d = fp16b_to_fp32(dbits);
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint8_t* ql = blk + h * 64;
                    const uint8_t* qh = blk + 128 + h * 32;
                    const int8_t* sch = sc + h * 8;
                    const uint32_t qla4 = ldg32_even(ql + z * 4);
                    const uint32_t qlb4 = ldg32_even(ql + 32 + z * 4);
                    const uint32_t qhv4 = ldg32_even(qh + z * 4);
                    const uint32_t q1_4 = pack_q6k_4(qla4, qhv4, 0, 0);
                    const uint32_t q2_4 = pack_q6k_4(qlb4, qhv4, 0, 2);
                    const uint32_t q3_4 = pack_q6k_4(qla4, qhv4, 4, 4);
                    const uint32_t q4_4 = pack_q6k_4(qlb4, qhv4, 4, 6);
                    const float ds0 = d * (float)sch[is + 0];
                    const float ds2 = d * (float)sch[is + 2];
                    const float ds4 = d * (float)sch[is + 4];
                    const float ds6 = d * (float)sch[is + 6];
                    const int u = sb * 8 + h * 4;
                    if (use_sm) {
                        for (int ri = 0; ri < nr; ++ri) {
                            const uint32_t* sa = sm_aq8[ri] + u * 9;
                            const int32_t d0 = __dp4a((int)q1_4, (int)sa[0 * 9 + 1 + z], 0);
                            const int32_t d1 = __dp4a((int)q2_4, (int)sa[1 * 9 + 1 + z], 0);
                            const int32_t d2 = __dp4a((int)q3_4, (int)sa[2 * 9 + 1 + z], 0);
                            const int32_t d3 = __dp4a((int)q4_4, (int)sa[3 * 9 + 1 + z], 0);
                            float s = acc[ri];
                            s = fmaf(ds0 * fp16b_to_fp32((uint16_t)(sa[0 * 9] & 0xffffu)), (float)d0, s);
                            s = fmaf(ds2 * fp16b_to_fp32((uint16_t)(sa[1 * 9] & 0xffffu)), (float)d1, s);
                            s = fmaf(ds4 * fp16b_to_fp32((uint16_t)(sa[2 * 9] & 0xffffu)), (float)d2, s);
                            s = fmaf(ds6 * fp16b_to_fp32((uint16_t)(sa[3 * 9] & 0xffffu)), (float)d3, s);
                            acc[ri] = s;
                        }
                    } else {
                        for (int ri = 0; ri < nr; ++ri) {
                            const uint8_t* act = aq8 + (int64_t)(r0 + ri) * act_stride;
                            const int32_t d0 = __dp4a((int)q1_4, (int)act_qword(act, u + 0, z), 0);
                            const int32_t d1 = __dp4a((int)q2_4, (int)act_qword(act, u + 1, z), 0);
                            const int32_t d2 = __dp4a((int)q3_4, (int)act_qword(act, u + 2, z), 0);
                            const int32_t d3 = __dp4a((int)q4_4, (int)act_qword(act, u + 3, z), 0);
                            float s = acc[ri];
                            s = fmaf(ds0 * act_scale(act, u + 0), (float)d0, s);
                            s = fmaf(ds2 * act_scale(act, u + 1), (float)d1, s);
                            s = fmaf(ds4 * act_scale(act, u + 2), (float)d2, s);
                            s = fmaf(ds6 * act_scale(act, u + 3), (float)d3, s);
                            acc[ri] = s;
                        }
                    }
                }
            }
            for (int ri = 0; ri < nr; ++ri) {
                float v = warp_reduce_f32(acc[ri]);
                if (lane == 0) out[(int64_t)(r0 + ri) * out_stride + myrow] = v;
            }
        }
        if (use_sm && r0 + 8 < batch) __syncthreads();
    }
    pdl_trigger();
}

// Fast direct-L2 INT8 Tensor Core m16n8k32 MXFP4 MoE union kernel (64 rows x 64 uses, KU=2, grid=560).
template <bool ACT_PER_SLOT>
__global__ void mxfp4_union_mma_kernel(
        const uint8_t* __restrict__ weights, int64_t row_stride, int64_t rows_per_expert,
        const int32_t* __restrict__ union_ids, const int32_t* __restrict__ union_count,
        const int32_t* __restrict__ use_list, const int32_t* __restrict__ use_counts,
        int topk, const uint8_t* __restrict__ aq8, int64_t act_stride,
        int64_t K, float* __restrict__ out, int max_rows) {
    constexpr ember::gemv2::iq4nl_lut lut = ember::gemv2::make_mxfp4_lut();
    __shared__ uint32_t sm_a[2][64][8];
    __shared__ float sm_da[2][64];
    __shared__ int sm_act_idx[64];
    __shared__ int sm_use[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tg = lane & 3;
    const int units = (int)(K >> 5);
    const int64_t scale_off = (int64_t)units * 16;

    pdl_wait();
    const int64_t tiles_per_exp = (rows_per_expert + 63) >> 6;
    const int64_t total_tiles = tiles_per_exp * (int64_t)(*union_count);

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int es = (int)(tile / tiles_per_exp);
        const int64_t m_tile = (tile - (int64_t)es * tiles_per_exp) << 6;
        const int expert = union_ids[es];
        const int nu = use_counts[es];
        const int32_t* uses = use_list + es * max_rows;
        const int64_t m0 = m_tile + (int64_t)warp * 16;
        const int64_t r0 = m0 + grp;
        const int64_t r1 = m0 + grp + 8;
        const bool vr0 = (r0 < rows_per_expert);
        const bool vr1 = (r1 < rows_per_expert);
        const uint8_t* exp_base = weights + (int64_t)expert * rows_per_expert * row_stride;
        const uint8_t* w0 = vr0 ? (exp_base + r0 * row_stride) : nullptr;
        const uint8_t* w1 = vr1 ? (exp_base + r1 * row_stride) : nullptr;

        for (int z0 = 0; z0 < nu; z0 += 64) {
            const int nz = (nu - z0 < 64) ? (nu - z0) : 64;
            if (tid < 64) {
                if (tid < nz) {
                    const int u_id = uses[z0 + tid];
                    sm_use[tid] = u_id;
                    sm_act_idx[tid] = ACT_PER_SLOT ? u_id : (u_id / topk);
                } else {
                    sm_use[tid] = -1;
                    sm_act_idx[tid] = 0;
                }
            }
            __syncthreads();

            float acc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }
            for (int u0 = 0; u0 < units; u0 += 2) {
#pragma unroll
                for (int ui = 0; ui < 2; ++ui) {
                    const int u = u0 + ui;
                    const int tok = tid >> 1;
                    const int woff = (tid & 1) << 2;
                    if (tok < nz) {
                        const uint8_t* ap = aq8 + (int64_t)sm_act_idx[tok] * act_stride + (int64_t)u * 36;
                        const uint32_t* a32 = reinterpret_cast<const uint32_t*>(ap + 4 + woff * 4);
                        sm_a[ui][tok][woff + 0] = a32[0];
                        sm_a[ui][tok][woff + 1] = a32[1];
                        sm_a[ui][tok][woff + 2] = a32[2];
                        sm_a[ui][tok][woff + 3] = a32[3];
                        if (woff == 0) sm_da[ui][tok] = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(ap));
                    } else {
                        sm_a[ui][tok][woff + 0] = 0u;
                        sm_a[ui][tok][woff + 1] = 0u;
                        sm_a[ui][tok][woff + 2] = 0u;
                        sm_a[ui][tok][woff + 3] = 0u;
                        if (woff == 0) sm_da[ui][tok] = 0.0f;
                    }
                }
                __syncthreads();

#pragma unroll
                for (int ui = 0; ui < 2; ++ui) {
                    const int u = u0 + ui;
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    float dw0 = 0.0f, dw1 = 0.0f;
                    if (vr0) {
                        const uint32_t qword = *reinterpret_cast<const uint32_t*>(w0 + u * 16 + tg * 4);
                        a0 = ember::gemv2::iq4nl_gather4x16(lut, qword);
                        a2 = ember::gemv2::iq4nl_gather4x16(lut, qword >> 16);
                        dw0 = ember::gemv2::e8m0_to_fp32_half(w0[scale_off + u]);
                    }
                    if (vr1) {
                        const uint32_t qword = *reinterpret_cast<const uint32_t*>(w1 + u * 16 + tg * 4);
                        a1 = ember::gemv2::iq4nl_gather4x16(lut, qword);
                        a3 = ember::gemv2::iq4nl_gather4x16(lut, qword >> 16);
                        dw1 = ember::gemv2::e8m0_to_fp32_half(w1[scale_off + u]);
                    }
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt * 8 >= nz) break;
                        const int nb = nt * 8;
                        const uint32_t b0 = sm_a[ui][nb + grp][tg];
                        const uint32_t b1 = sm_a[ui][nb + grp][tg + 4];
                        int32_t d0, d1, d2, d3;
                        mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        const float da0 = sm_da[ui][nb + tg * 2];
                        const float da1 = sm_da[ui][nb + tg * 2 + 1];
                        acc[nt][0] = fmaf(dw0 * da0, (float)d0, acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * da1, (float)d1, acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * da0, (float)d2, acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * da1, (float)d3, acc[nt][3]);
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tg * 2;
                const int c1 = c0 + 1;
                if (vr0) {
                    if (c0 < nz) out[(int64_t)sm_use[c0] * rows_per_expert + r0] = acc[nt][0];
                    if (c1 < nz) out[(int64_t)sm_use[c1] * rows_per_expert + r0] = acc[nt][1];
                }
                if (vr1) {
                    if (c0 < nz) out[(int64_t)sm_use[c0] * rows_per_expert + r1] = acc[nt][2];
                    if (c1 < nz) out[(int64_t)sm_use[c1] * rows_per_expert + r1] = acc[nt][3];
                }
            }
            __syncthreads();
        }
    }
    pdl_trigger();
}

cudaError_t gemv_q6_k_rows(const uint8_t* weights, int64_t row_bytes,
                           const uint8_t* act, int64_t act_stride_bytes,
                           int64_t K, int64_t weight_rows,
                           float* out, int64_t out_stride, int batch,
                           cudaStream_t stream) {
    if (!weights || !act || !out || weight_rows <= 0 || K <= 0 || (K % 256) != 0 || batch <= 0) {
        return cudaErrorInvalidValue;
    }
    const unsigned grid = (unsigned)((weight_rows + 7) / 8);
    gemv_q6_k_rows_kernel<<<grid, 256, 0, stream>>>(
        weights, row_bytes, act, act_stride_bytes, K, weight_rows, out, out_stride, batch);
    return cudaGetLastError();
}

cudaError_t gemv_iq4nl_rows(const q8_rows_seg* segs, int nsegs, int64_t row_bytes,
                            int64_t K, int rows, cudaStream_t stream) {
    if (!segs || nsegs <= 0 || nsegs > SEGS || (row_bytes % 16) != 0 || (K % 32) != 0 || rows <= 0) {
        return cudaErrorInvalidValue;
    }
    const int64_t units = K / 32;
    if (units > 288) return cudaErrorInvalidValue;
    q8p p{};
    p.nsegs = nsegs;
    p.rb = row_bytes;
    p.K = K;
    p.batch = rows;
    int64_t total = 0;
    for (int i = 0; i < nsegs; ++i) {
        p.w[i] = segs[i].weights;
        p.a[i] = segs[i].act;
        p.o[i] = segs[i].out;
        p.rows[i] = segs[i].weight_rows;
        p.row0[i] = (int)total;
        p.as[i] = segs[i].act_stride_bytes;
        p.os[i] = segs[i].out_stride;
        total += p.rows[i];
    }
    const unsigned grid = (unsigned)((total + RPB - 1) / RPB);
    if (units <= 96) {
        iq4nl_rows_kernel<3><<<grid, RPB * 32, 0, stream>>>(p);
    } else if (units <= 128) {
        iq4nl_rows_kernel<4><<<grid, RPB * 32, 0, stream>>>(p);
    } else if (units <= 224) {
        iq4nl_rows_kernel<7><<<grid, RPB * 32, 0, stream>>>(p);
    } else {
        iq4nl_rows_kernel<9><<<grid, RPB * 32, 0, stream>>>(p);
    }
    return cudaGetLastError();
}

cudaError_t gemv_iq3s_gateup_union(const uint8_t* weights, int64_t rs, int64_t rpe,
                                   const int32_t* ui, const int32_t* uc, const int32_t* ul,
                                   const int32_t* ucn, int topk, const uint8_t* aq8,
                                   int64_t as, int64_t K, float* out, int blocks,
                                   cudaStream_t stream) {
    if (K != 2304) return cudaErrorInvalidValue;
    if (blocks < 0) {
        iq3_gateup_kernel<<<560, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, out, 4096);
    } else {
        iq3_gateup_mma_kernel<<<560, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, out, 4096);
    }
    return cudaGetLastError();
}
cudaError_t situ_quantize_q8_slots(const float* gateup, int64_t nff, int slots,
                                   int rows, float beta, float lb, uint8_t* out,
                                   cudaStream_t stream) {
    const int64_t warps = (nff/32)*(int64_t)slots*rows;
    situ_q8_slots_kernel<<<grid_threads(warps), threads, 0, stream>>>(gateup, nff, slots, rows, beta, lb, out);
    return cudaGetLastError();
}
cudaError_t gemv_iq4nl_down_union(const uint8_t* weights, int64_t rs, int64_t rpe,
                                  const int32_t* ui, const int32_t* uc, const int32_t* ul,
                                  const int32_t* ucn, int topk, const uint8_t* aq8,
                                  int64_t as, int64_t K, float* out, int blocks,
                                  cudaStream_t stream) {
    if (K != 1152) return cudaErrorInvalidValue;
    if (blocks < 0) {
        iq4_union_kernel<2, true><<<1120, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, K, out, 4096);
    } else {
        iq4_union_mma_kernel<true><<<560, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, K, out, 4096);
    }
    return cudaGetLastError();
}
cudaError_t gemv_iq4nl_gateup_union(const uint8_t* weights, int64_t rs, int64_t rpe,
                                    const int32_t* ui, const int32_t* uc, const int32_t* ul,
                                    const int32_t* ucn, int topk, const uint8_t* aq8,
                                    int64_t as, int64_t K, float* out, int blocks,
                                    cudaStream_t stream) {
    if (K != 2304) return cudaErrorInvalidValue;
    if (blocks < 0) {
        iq4_union_kernel<3, false><<<560, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, K, out, 4096);
    } else {
        iq4_union_mma_kernel<false><<<560, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, K, out, 4096);
    }
    return cudaGetLastError();
}
cudaError_t gemv_mxfp4_union(const uint8_t* weights, int64_t rs, int64_t rpe,
                             const int32_t* ui, const int32_t* uc, const int32_t* ul,
                             const int32_t* ucn, int topk, const uint8_t* aq8,
                             int64_t as, int64_t K, bool act_per_slot, float* out,
                             int blocks, cudaStream_t stream) {
    if (K == 2304 && !act_per_slot) {
        if (blocks < 0) {
            mxfp4_union_kernel<3, false><<<560, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, K, out, 4096);
        } else {
            mxfp4_union_mma_kernel<false><<<560, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, K, out, 4096);
        }
        return cudaGetLastError();
    }
    if (K == 1152 && act_per_slot) {
        if (blocks < 0) {
            mxfp4_union_kernel<2, true><<<1120, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, K, out, 4096);
        } else {
            mxfp4_union_mma_kernel<true><<<560, 128, 0, stream>>>(weights, rs, rpe, ui, uc, ul, ucn, topk, aq8, as, K, out, 4096);
        }
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}
cudaError_t weighted_expert_sum_rows(const float* experts, const float* rw,
                                     float* out, int64_t n, int topk, int rows,
                                     cudaStream_t stream) {
    dim3 grid((unsigned)((n + threads - 1)/threads), (unsigned)rows);
    weighted_sum_rows_kernel<<<grid, threads, 0, stream>>>(experts, rw, out, n, topk);
    return cudaGetLastError();
}

} // namespace ember::prefill::kernels
