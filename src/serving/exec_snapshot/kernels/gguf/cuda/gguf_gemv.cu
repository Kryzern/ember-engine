// ember::gguf - sm_120a CUDA decode+GEMV prototypes for Q8_0, IQ4_NL, IQ3_S.
//
// COMPILE-ONLY wave-1 deliverable: these kernels compile for sm_120a but have not
// been executed on any GPU in this wave. They implement the exact integer
// arithmetic of the host reference of record (src/formats/gguf/vecdot.cpp).
//
// TILE/REDUCTION DOCUMENTATION (normative for these prototypes):
//
//   Activation quantization kernel (quantize_q8_1_kernel):
//     one warp per 32-element block, lanes stride 1 element each. amax via
//     xor-shuffle tree masks 16..1 (order: butterfly, deterministic). q =
//     roundf(x/d) with d = amax/127.0f computed in fp32 division. Matches the
//     host reference bit-for-bit when run with the same fp32 inputs (the
//     shuffle-max order does not affect the result: max is order-independent).
//
//   GEMV kernels (gemv_<fmt>_kernel):
//     grid.x = ceil(rows / ROWS_PER_BLOCK); block = 128 threads (4 warps).
//     Each warp owns one row (warp w -> row block_row0 + w) - warp-per-row.
//     Phase 1: cooperative copy of the block's rows' contiguous byte span into
//       shared memory with aligned u32 global loads (edge bytes handled singly).
//       Activation q8_1 bytes for the row length are staged the same way.
//       IQ3_S additionally stages the 2 KB grid table from compile-time
//       constants into shared memory.
//     Phase 2: lanes stride over the row's work units in steps of 32 lanes,
//       units in ASCENDING unit index per lane (lane L covers units L, L+32,
//       L+64, ...). Work units:
//         q8_0:   one 32-weight block per unit   (K/32 units per row)
//         iq4_nl: one 32-weight block per unit   (K/32 units per row)
//         iq3_s:  one 32-weight GROUP per unit   (K/32 units per row; 8 groups
//                 per 256-weight superblock, groups globally indexed)
//       Per unit the lane computes the integer dp4a sum exactly as the host
//       reference, applies the per-unit fp32 scale product, and accumulates the
//       fp32 contribution into its lane partial in ascending unit order.
//     Phase 3: xor-shuffle fp32 reduction, masks 16,8,4,2,1 in that order
//       (butterfly order, deterministic for fixed lane count). Lane 0 writes
//       the row result. No cross-warp reduction: one warp per row.
//
//   The per-unit integer arithmetic and fp32 contribution values are
//   bit-identical to the host reference. The final row sum differs from the
//   host reference's ascending-order sum only by fp32 accumulation order; this
//   is the documented reduction-order dependence (see FORMAT-NOTES.md section
//   "What is bit-exact"). A conformance harness can compare per-unit
//   contributions exactly and final sums within the noise floor.
//
// COST DOCUMENTATION: see kernels/gguf/DESIGN.md for the bytes/instruction
// analysis per format.

#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

#include "../gguf_decode.cuh"

// compile-time constant grid shared with the host tables (constexpr, exact)
#include "../gguf_tables_device.cuh"

namespace ember::gguf::dev {

constexpr int ROWS_PER_BLOCK = 4;        // one row per warp

// ---------------------------------------------------------------------------
// activation quantization: exact reference semantics
// ---------------------------------------------------------------------------

// x: fp32 input row of n elements (n multiple of 32). out: q8_1 blocks, 36 B each.
// one warp per block. grid.x * blockDim.x / 32 >= n/32 warps.
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, int64_t n, uint8_t* __restrict__ out) {
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    const int lane = (int)(threadIdx.x % 32);
    const int64_t nblocks = n / 32;
    if (warp >= nblocks) return;

    const float xv = x[warp*32 + lane];
    float amax = fabsf(xv);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int)roundf(xv / d);
    uint8_t* ob = out + (int64_t)warp*36;
    ob[4 + lane] = (uint8_t)(int8_t)q;
    // integer row sum across lanes, butterfly order (exact: integer arithmetic)
    int sum = q;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
    }
    if (lane == 0) {
        // fp16 conversions use the same round-to-nearest-even as the host
        const __half hd = __float2half_rn(d);
        const __half hs = __float2half_rn(d * (float)sum);
        const uint16_t ud = *reinterpret_cast<const uint16_t*>(&hd);
        const uint16_t us = *reinterpret_cast<const uint16_t*>(&hs);
        ob[0] = (uint8_t)(ud & 0xFF); ob[1] = (uint8_t)(ud >> 8);
        ob[2] = (uint8_t)(us & 0xFF); ob[3] = (uint8_t)(us >> 8);
    }
}

// ---------------------------------------------------------------------------
// shared-memory staging helpers are in gguf_decode.cuh

// butterfly fp32 warp reduction, deterministic order masks 16..1
__device__ __forceinline__ float warp_reduce_f32(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Q8_0 GEMV: y[row] = dot(W[row,:], x) for rows of K weights
// ---------------------------------------------------------------------------
// weights: GGUF-contiguous rows, row stride rb bytes (= K/32*34).
// aq8: quantized activations for the row length K (K/32 blocks of 36 B).
// shared memory layout: [rows bytes][activation bytes]

__global__ void gemv_q8_0_kernel(
        const uint8_t* __restrict__ weights, int64_t row_bytes,
        const uint8_t* __restrict__ aq8, int64_t K,
        float* __restrict__ y, int64_t rows) {
    extern __shared__ uint8_t sh[];
    const int64_t row0 = (int64_t)blockIdx.x * ROWS_PER_BLOCK;
    const int64_t myrow = row0 + threadIdx.x / 32;
    const int lane = (int)(threadIdx.x % 32);
    const int warp = (int)(threadIdx.x / 32);
    const int64_t act_bytes = (K/32) * 36;

    // stage weights for all rows of this block (contiguous span) + activations
    int64_t rows_here = rows - row0 < ROWS_PER_BLOCK ? rows - row0 : ROWS_PER_BLOCK;
    if (rows_here < 0) rows_here = 0;
    const int64_t span = rows_here * row_bytes;
    uint8_t* sh_w = sh;
    uint8_t* sh_a = sh + ROWS_PER_BLOCK * row_bytes;
    const int padw = stage_bytes(sh_w, weights + row0*row_bytes, span);
    const int pada = stage_bytes(sh_a, aq8, act_bytes);
    __syncthreads();
    if (warp >= rows_here || myrow >= rows) return;

    const uint8_t* rowp = sh_w + padw + warp*row_bytes;
    const uint8_t* actp = sh_a + pada;
    const int units = (int)(K/32);
    float acc = 0.0f;
    for (int u = lane; u < units; u += 32) {
        acc += dot_q8_0_block_sh(rowp + u*34, actp + u*36);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) y[myrow] = acc;
}

// ---------------------------------------------------------------------------
// IQ4_NL GEMV
// ---------------------------------------------------------------------------

__global__ void gemv_iq4_nl_kernel(
        const uint8_t* __restrict__ weights, int64_t row_bytes,
        const uint8_t* __restrict__ aq8, int64_t K,
        float* __restrict__ y, int64_t rows) {
    extern __shared__ uint8_t sh[];
    const int64_t row0 = (int64_t)blockIdx.x * ROWS_PER_BLOCK;
    const int64_t myrow = row0 + threadIdx.x / 32;
    const int lane = (int)(threadIdx.x % 32);
    const int warp = (int)(threadIdx.x / 32);
    const int64_t act_bytes = (K/32) * 36;

    int64_t rows_here = rows - row0 < ROWS_PER_BLOCK ? rows - row0 : ROWS_PER_BLOCK;
    if (rows_here < 0) rows_here = 0;
    const int64_t span = rows_here * row_bytes;
    uint8_t* sh_w = sh;
    uint8_t* sh_a = sh + ROWS_PER_BLOCK * row_bytes;
    const int padw = stage_bytes(sh_w, weights + row0*row_bytes, span);
    const int pada = stage_bytes(sh_a, aq8, act_bytes);
    __syncthreads();
    if (warp >= rows_here || myrow >= rows) return;

    constexpr iq4nl_lut lut = make_iq4nl_lut();
    const uint8_t* rowp = sh_w + padw + warp*row_bytes;
    const uint8_t* actp = sh_a + pada;
    const int units = (int)(K/32);
    float acc = 0.0f;
    for (int u = lane; u < units; u += 32) {
        acc += dot_iq4_nl_block_sh(rowp + u*18, actp + u*36, lut);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) y[myrow] = acc;
}

// ---------------------------------------------------------------------------
// IQ3_S GEMV
// ---------------------------------------------------------------------------
// unit = one 32-weight group. row of K elements has K/256 superblocks, 8 groups
// each. lane handles groups lane, lane+32, ... where global group g maps to
// superblock g/8, group-in-superblock g%8.
// shared memory: weights | activations | 2 KB grid table

__global__ void gemv_iq3_s_kernel(
        const uint8_t* __restrict__ weights, int64_t row_bytes,
        const uint8_t* __restrict__ aq8, int64_t K,
        float* __restrict__ y, int64_t rows) {
    extern __shared__ uint8_t sh[];
    const int64_t row0 = (int64_t)blockIdx.x * ROWS_PER_BLOCK;
    const int64_t myrow = row0 + threadIdx.x / 32;
    const int lane = (int)(threadIdx.x % 32);
    const int warp = (int)(threadIdx.x / 32);
    const int64_t act_bytes = (K/32) * 36;

    int64_t rows_here = rows - row0 < ROWS_PER_BLOCK ? rows - row0 : ROWS_PER_BLOCK;
    if (rows_here < 0) rows_here = 0;
    const int64_t span = rows_here * row_bytes;
    uint8_t* sh_w = sh;
    uint8_t* sh_a = sh + ROWS_PER_BLOCK * row_bytes;
    uint32_t* grid_sh = reinterpret_cast<uint32_t*>(sh_a + ((act_bytes + 3) & ~3));
    const int padw = stage_bytes(sh_w, weights + row0*row_bytes, span);
    const int pada = stage_bytes(sh_a, aq8, act_bytes);
    // stage the grid table from compile-time constants
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        grid_sh[i] = iq3s_grid_ct[i];
    }
    __syncthreads();
    if (warp >= rows_here || myrow >= rows) return;

    const uint8_t* rowp = sh_w + padw + warp*row_bytes;
    const uint8_t* actp = sh_a + pada;
    const int groups = (int)(K/32);
    float acc = 0.0f;
    for (int u = lane; u < groups; u += 32) {
        const int sb = u / 8;
        const int g = u % 8;
        acc += dot_iq3_s_group_sh(rowp + sb*110, g, actp + u*36, grid_sh);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) y[myrow] = acc;
}

} // namespace ember::gguf::dev

// ---------------------------------------------------------------------------
// host-side launch validation (no CUDA runtime dependency in wave 1 execution;
// these are compile-checked prototypes called by the future executor)
// ---------------------------------------------------------------------------

extern "C" {

// shared memory bytes required for a gemv kernel launch
int64_t ember_gguf_gemv_q8_0_shared_bytes(int64_t row_bytes, int64_t K) {
    return 4*row_bytes + (K/32)*36 + 64;
}
int64_t ember_gguf_gemv_iq4_nl_shared_bytes(int64_t row_bytes, int64_t K) {
    return 4*row_bytes + (K/32)*36 + 64;
}
int64_t ember_gguf_gemv_iq3_s_shared_bytes(int64_t row_bytes, int64_t K) {
    return 4*row_bytes + (K/32)*36 + 2048 + 64;
}

// validation-only launchers: check geometry, compute grid dims; the launch
// itself is compiled but not executed in wave 1. Return 0 on valid config.
int ember_gguf_check_gemv_geometry(int64_t rows, int64_t K, int format) {
    // format: 0 = q8_0, 1 = iq4_nl, 2 = iq3_s
    if (rows <= 0 || K <= 0) return 1;
    const int qk = format == 2 ? 256 : 32;
    if (K % qk != 0) return 2;
    if (K % 32 != 0) return 3;
    return 0;
}

} // extern "C"
