#pragma once
// Wide batched prefill: kWideM tokens per graph launch.
//
// The 64-token graph re-reads most routed-expert weights for every 64 tokens and
// decodes each EXL3 tile for at most 8 tokens. Here an expert tile is read and
// decoded once for up to kWideC tokens, so weight traffic, decode work and launch
// overhead are all spread over a much larger chunk. Routing, sparse attention
// selection and recurrent updates keep the 64-token graph's per-token semantics.

#include "qwen4_prefill32.cuh"

namespace ember::qwen4 {

#ifndef EMBER_WIDE_M
#define EMBER_WIDE_M 1024
#endif
constexpr int kWideM      = EMBER_WIDE_M;
#ifndef EMBER_DENSE_TOK
#define EMBER_DENSE_TOK 64   // 128 leaves one block per SM and is 5-10% slower
#endif
constexpr int kWideDenseTok = EMBER_DENSE_TOK;            // tokens per unpacked dense weight tile
constexpr int kWideHc     = 256;                       // rows per hyper-connection pass, small enough to stay in L2
#ifndef EMBER_WIDE_C
#define EMBER_WIDE_C 64
#endif
#ifndef EMBER_WIDE_EB
#define EMBER_WIDE_EB 4
#endif
#ifndef EMBER_WIDE_AHEAD
#define EMBER_WIDE_AHEAD 2
#endif
constexpr int kWideC      = EMBER_WIDE_C;                        // tokens per expert chunk
constexpr int kWideChunks = 256 + kWideM * 8 / kWideC; // >= sum over experts of ceil(count / kWideC)
constexpr int kWideRoutes = kWideM / kRouteSpan;
constexpr int kWideSplits = 2;                         // attention split-K
static_assert(kWideM % 64 == 0 && kWideM < kLocalAttnLen);

// Drafter context: the attention-block input of five layers, packed [row][slot][2048].
constexpr int kTapLayers = 5;
constexpr int kTapFirst = 20, kTapStep = 4; // inputs of layers 20, 24, 28, 32, 36
inline int tap_slot(int layer) {
    const int d = layer - kTapFirst;
    return (d >= 0 && d % kTapStep == 0 && d / kTapStep < kTapLayers) ? d / kTapStep : -1;
}
// Row *d_steps - 1 of X becomes the current state. Grid: 32, 256 threads.
__global__ void q4w_copy_row_kernel(const float* __restrict__ X_m, float* __restrict__ X, const int* __restrict__ d_steps) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    X[c] = X_m[(size_t)(*d_steps - 1) * 8192 + c];
}
// grid dim3(8, M), 256 threads
__global__ void q4w_tap_kernel(const float* __restrict__ h, float* __restrict__ taps, int slot, const int* __restrict__ valid_rows) {
    const int m = blockIdx.y;
    if (valid_rows && m >= *valid_rows) return;
    const int c = blockIdx.x * 256 + threadIdx.x;
    taps[((size_t)m * kTapLayers + slot) * 2048 + c] = h[(size_t)m * 2048 + c];
}


// Reads one packed row with coalesced, aligned 32-bit loads instead of one thread
// issuing 2-byte reads over PCIe. Only the last two tokens matter for the history.
__global__ void q4w_ple_lookup_kernel(
    const uint8_t* __restrict__ ram_mapped, const PleGpuMeta* __restrict__ meta,
    const int64_t* __restrict__ d_hist, const int32_t* __restrict__ d_toks,
    float* __restrict__ d_ple_m, const int* __restrict__ valid_rows)
{
    const int h = blockIdx.x, m = blockIdx.y, i = threadIdx.x;
    if (m >= *valid_rows) return;
    __shared__ uint32_t raw32[40];
    __shared__ uint32_t sym[128];
    const int kb = meta->kbits, row_bytes = (1 + 8 * kb) * 2, nw = 8 * kb;

    const int64_t eos = meta->eos_token_id;
    int64_t t2 = d_hist[0], t1 = d_hist[1];
    for (int s = max(0, m - 2); s < m; ++s) {
        const int64_t t = d_toks[s];
        if (t == eos) { t2 = t1 = eos; } else { t2 = t1; t1 = t; }
    }
    const int64_t t0 = d_toks[m];
    const int64_t m2 = (t0 * meta->layer_mult[0]) ^ (t1 * meta->layer_mult[1]);
    const int64_t m3 = m2 ^ (t2 * meta->layer_mult[2]);
    const int64_t sz = meta->head_vocab_sizes[h];
    int64_t rem = ((h < 8) ? m2 : m3) % sz;
    if (rem < 0) rem += sz;
    const int64_t gid = rem + meta->head_offsets[h];
    const int64_t sh  = gid / meta->rows_per_shard, loc = gid % meta->rows_per_shard;
    const bool ok = sh >= 0 && sh < 128;
    const uint64_t off = ok ? meta->shard_offsets[sh] + (uint64_t)loc * row_bytes : 0;
    const int lead = (int)(off & 3);
    if (i < 40) {
        raw32[i] = (ok && i * 4 < lead + row_bytes)
                 ? *reinterpret_cast<const uint32_t*>(ram_mapped + (off - lead) + i * 4) : 0u;
    }
    __syncthreads();
    const uint16_t* raw = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(raw32) + lead);

    const int bit = i * kb, w0 = bit >> 4, w1 = (w0 + 1 == nw) ? 0 : (w0 + 1);
    const uint32_t win = (uint32_t)raw[1 + w0] | ((uint32_t)raw[1 + w1] << 16);
    sym[i] = (win >> (bit & 15)) & ((1u << kb) - 1u);
    __syncthreads();
    uint32_t state = 0;
    for (int j = 0; j * kb < 16; ++j) state |= sym[(i - j) & 127] << (j * kb);
    state &= 0xFFFFu;
    uint32_t h2u = ember::exl3::decode_codebook_x2_u32<2>(state, 0u);
    const float val   = __half2float((*reinterpret_cast<half2*>(&h2u)).x);
    const float scale = __half2float(*reinterpret_cast<const half*>(&raw[0]));
    d_ple_m[(size_t)m * 2048 + h * 128 + i] = val * scale + meta->head_bias[h][i];
}

__global__ void q4w_advance_kernel(
    int32_t* __restrict__ d_pos, int64_t* __restrict__ d_hist,
    const int32_t* __restrict__ d_toks, const PleGpuMeta* __restrict__ meta,
    const int* __restrict__ valid_rows)
{
    const int rows = *valid_rows;
    const int64_t eos = meta->eos_token_id;
    int64_t t2 = d_hist[0], t1 = d_hist[1];
    for (int s = max(0, rows - 2); s < rows; ++s) {
        const int64_t t = d_toks[s];
        if (t == eos) { t2 = t1 = eos; } else { t2 = t1; t1 = t; }
    }
    d_hist[0] = t2; d_hist[1] = t1;
    *d_pos += rows;
}

// Two EXL3 input rotations of the same activations. Grid: dim3(K / 128, 2 * M / 8), 256 threads.
__global__ void q4w_pair_rot_in_kernel(
    const float* __restrict__ x_m, const half* __restrict__ suh0, const half* __restrict__ suh1,
    half* __restrict__ rot0, half* __restrict__ rot1, int K_dim, int M, const int* __restrict__ valid_rows)
{
    const int r = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int which = r / M, m = r % M;
    if (m >= *valid_rows) return;
    const int base = blockIdx.x * 128 + lane * 4;
    const half* suh = which ? suh1 : suh0;
    const float* xp = x_m + (size_t)m * K_dim + base;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = xp[i] * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    half* dst = (which ? rot1 : rot0) + (size_t)m * K_dim + base;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half_rn(v[i]);
}

// Shared-expert sigmoid gate, one warp per token. Grid: M / 8, 256 threads.
__global__ void q4w_sh_gate_kernel(
    const float* __restrict__ h_m, const half* __restrict__ W_gate,
    float* __restrict__ gate_m, const int* __restrict__ valid_rows)
{
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    const float* h = h_m + (size_t)m * 2048;
    float acc = 0.0f;
    for (int i = lane * 4; i < 2048; i += 128) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) acc = fmaf(h[i + k], __half2float(W_gate[i + k]), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) gate_m[m] = 1.0f / (1.0f + expf(-acc));
}

// Router logits: y[M, 256] = W[256, 2048] (f16, row major) @ x[M, 2048]. Eight warps split K, so a
// launch uses (rows / 8) * 128 warps instead of a few long ones. Grid: dim3(16, rows / 8), 256 threads.
__global__ void q4w_router_kernel(const half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                  int M, const int* __restrict__ valid_rows)
{
    const int mb = blockIdx.y * 8;
    if (valid_rows && mb >= *valid_rows) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int r0 = blockIdx.x * 16 + group, r1 = r0 + 8;
    const uint32_t* w0 = reinterpret_cast<const uint32_t*>(W + (size_t)r0 * 2048 + warp * 256 + tid4 * 2);
    const uint32_t* w1 = reinterpret_cast<const uint32_t*>(W + (size_t)r1 * 2048 + warp * 256 + tid4 * 2);
    const float* xr = x + (size_t)min(mb + group, M - 1) * 2048 + warp * 256 + tid4 * 2;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll 4
    for (int t = 0; t < 16; ++t) {
        const half2 h0 = __floats2half2_rn(xr[t * 16], xr[t * 16 + 1]), h1 = __floats2half2_rn(xr[t * 16 + 8], xr[t * 16 + 9]);
        p32_mma_m16n8k16(d0, d1, d2, d3, __ldg(w0 + t * 8), __ldg(w1 + t * 8), __ldg(w0 + t * 8 + 4), __ldg(w1 + t * 8 + 4),
                         *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    __shared__ float4 part[8][32];
    part[warp][lane] = make_float4(d0, d1, d2, d3);
    __syncthreads();
    if (warp) return;
    float4 a = part[0][lane];
    #pragma unroll
    for (int i = 1; i < 8; ++i) { const float4 b = part[i][lane]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
    const int m = mb + tid4 * 2;
    if (m < M)     { y[(size_t)m * 256 + r0] = a.x;       y[(size_t)m * 256 + r1] = a.z; }
    if (m + 1 < M) { y[(size_t)(m + 1) * 256 + r0] = a.y; y[(size_t)(m + 1) * 256 + r1] = a.w; }
}

// Gated DeltaNet over the whole batch, 16 tokens per step. With C[j][t] = exp(L_t - L_j) (L: running sum of
// the log decay) the recurrence  S <- g S; d = b (v - S k); S += d k'; y = S q  becomes, inside one step,
//   S_(t-1)-term p_t = G_t S0 k_t + sum_{j<t}  C[j][t] d_j (k_j . k_t)
//                y_t = G_t S0 q_t + sum_{j<=t} C[j][t] d_j (k_j . q_t)
//                S_T = G_T S0     + sum_j      C[j][T] d_j k_j'
// so only 16 small dependent updates remain per step (q4w_gdn_mma_kernel).
constexpr int kGdnT = 16;

__device__ __forceinline__ float4 q4w_load_h4(const half* p) {
    const int2 w = *reinterpret_cast<const int2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&w.x)), b = __half22float2(*reinterpret_cast<const half2*>(&w.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

// int8 inputs of the hyper-connection GEMMs interleave eight tokens every 32 bytes, [m / 8][group][m % 8][32],
// so one warp load is 256 contiguous bytes, not eight cache lines. Scales are [group][m].
// Grouped RMS norm + int8 copy for rows tok0.. of the batch, written to a kWideHc-row buffer. Grid: dim3(4, kWideHc), 256 threads.
__global__ void q4w_hc_norm_kernel(const float* __restrict__ X, const half* __restrict__ w, float* __restrict__ Xn, int8_t* __restrict__ Xq,
                                   float* __restrict__ sc, int tok0, const int* __restrict__ valid_rows)
{
    const int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tok0 + m >= *valid_rows) return;
    __shared__ float sw[8];
    const float4* x = reinterpret_cast<const float4*>(X + ((size_t)(tok0 + m) * 4 + h) * 2048) + tid * 2;
    const float4 a = x[0], b = x[1];
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) sw[warp] = sq;
    const float4 g0 = q4w_load_h4(w + h * 2048 + tid * 8), g1 = q4w_load_h4(w + h * 2048 + tid * 8 + 4);
    __syncthreads();
    sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq += sw[i];
    const float inv = rsqrtf(sq * (1.0f / 2048.0f) + 1e-6f);
    const float v[8] = {a.x * inv * (1.0f + g0.x), a.y * inv * (1.0f + g0.y), a.z * inv * (1.0f + g0.z), a.w * inv * (1.0f + g0.w),
                        b.x * inv * (1.0f + g1.x), b.y * inv * (1.0f + g1.y), b.z * inv * (1.0f + g1.z), b.w * inv * (1.0f + g1.w)};
    float4* o = reinterpret_cast<float4*>(Xn + ((size_t)m * 4 + h) * 2048) + tid * 2;
    o[0] = make_float4(v[0], v[1], v[2], v[3]); o[1] = make_float4(v[4], v[5], v[6], v[7]);
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float s = mx > 1e-8f ? mx / 127.0f : 0.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
    const int g = h * 64 + (tid >> 2);
    if ((tid & 3) == 0) sc[(size_t)g * kWideHc + m] = s;
    uint32_t q[2] = {0u, 0u};
    #pragma unroll
    for (int i = 0; i < 8; ++i) q[i >> 2] |= (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(v[i] * is))) << ((i & 3) * 8);
    reinterpret_cast<uint2*>(Xq + (size_t)(m >> 3) * 65536 + g * 256 + (m & 7) * 32)[tid & 3] = make_uint2(q[0], q[1]);
}

// Past the device ring, a layer's selected old blocks are copied once from the host archive into a one-layer
// mirror at their original positions; routes of the same chunk mostly select the same blocks.
// Grid: kWideRoutes, 256 threads.
__global__ void q4w_cold_mark_kernel(const int32_t* __restrict__ sel, uint8_t* __restrict__ want, const int* __restrict__ d_pos,
                                     const int* __restrict__ rows, int ring_len)
{
    const int cold_end = *d_pos + *rows - ring_len;
    if (cold_end <= 0 || blockIdx.x * kRouteSpan >= *rows) return;
    for (int i = threadIdx.x; i < kIdxTopBlocks; i += 256) {
        const int b = sel[(size_t)blockIdx.x * kIdxTopBlocks + i];
        if (b >= 0 && b * 4 < cold_end) want[b] = 1;
    }
}
// Grid: (cold blocks + 63) / 64, 128 threads: 64 for keys, 64 for values, 16 bytes each.
__global__ void q4w_cold_gather_kernel(const uint8_t* __restrict__ want, int n_blocks,
                                       const uint32_t* __restrict__ rkq, const half* __restrict__ rks, const uint32_t* __restrict__ rvq, const half* __restrict__ rvs,
                                       uint32_t* __restrict__ mkq, half* __restrict__ mks, uint32_t* __restrict__ mvq, half* __restrict__ mvs,
                                       const int* __restrict__ d_pos, const int* __restrict__ rows, int ring_len)
{
    if (*d_pos + *rows <= ring_len) return;
    const bool val = threadIdx.x >= 64;
    const int t = threadIdx.x & 63, first = blockIdx.x * 64, last = min(first + 64, n_blocks);
    const uint4 *q = reinterpret_cast<const uint4*>(val ? rvq : rkq), *s = reinterpret_cast<const uint4*>(val ? rvs : rks);
    uint4 *mq = reinterpret_cast<uint4*>(val ? mvq : mkq), *ms = reinterpret_cast<uint4*>(val ? mvs : mks);
    for (int b = first; b < last; ++b) {
        if (!want[b]) continue;
        mq[(size_t)b * 64 + t] = q[(size_t)b * 64 + t];
        if (t < 8) ms[(size_t)b * 8 + t] = s[(size_t)b * 8 + t];
    }
}

// Hyper-connection down projection, inject gates and quantization of the result for the up projection.
// 32 rows x 32 tokens per block, eight warps split K: half the weight and input traffic per product of the
// 16 x 16 version. Grid: 64 heavy blocks, then 8 for the inject gates (when present), 256 threads. (Order does not matter:
// gates inside the norm kernel, or last in the grid, both measured the same total.)
__global__ __launch_bounds__(256)
void q4w_hc_down_kernel(const int8_t* __restrict__ W, const half* __restrict__ Ws, const half* __restrict__ inject,
                        const float* __restrict__ xf, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                        int8_t* __restrict__ tq, float* __restrict__ tsc, float* __restrict__ post, int tok0, const int* __restrict__ valid_rows)
{
    constexpr int kHeavy = 8 * (kWideHc / 32);
    const bool gates = blockIdx.x >= kHeavy;
    const int col = blockIdx.x & 7, m0 = (gates ? (int)blockIdx.x - kHeavy : (int)blockIdx.x >> 3) * 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (tok0 + m0 >= *valid_rows) return;
    if (gates) {
        float acc[4][4] = {};
        const int mb = m0 + warp * 4;
        #pragma unroll 2
        for (int i = lane; i < 2048; i += 32) {
            float4 x[4];
            #pragma unroll
            for (int m = 0; m < 4; ++m) x[m] = reinterpret_cast<const float4*>(xf + (size_t)(mb + m) * 8192)[i];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float4 w = q4w_load_h4(inject + (size_t)r * 8192 + i * 4);
                #pragma unroll
                for (int m = 0; m < 4; ++m) acc[m][r] += w.x * x[m].x + w.y * x[m].y + w.z * x[m].z + w.w * x[m].w;
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m)
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc[m][r] += __shfl_xor_sync(0xffffffffu, acc[m][r], o);
                if (lane == 0) post[(mb + m) * 4 + r] = 2.0f / (1.0f + expf(-acc[m][r] * 0.25f));
            }
        return;
    }
    __shared__ float part[8][32][32];     // [warp][token][row]
    const int r0 = col * 32, group = lane >> 2, tid4 = lane & 3;
    float f[2][4][4] = {};
    #pragma unroll 2
    for (int g = warp * 32; g < warp * 32 + 32; ++g) {
        uint2 a[2][2], b[4]; float ws[2][2]; float2 xsc[4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int ra = r0 + i * 16 + group, rb = ra + 8;
            a[i][0] = __ldg(reinterpret_cast<const uint2*>(W + (size_t)ra * 8192 + g * 32) + tid4);
            a[i][1] = __ldg(reinterpret_cast<const uint2*>(W + (size_t)rb * 8192 + g * 32) + tid4);
            ws[i][0] = __half2float(__ldg(Ws + (size_t)ra * 256 + g)); ws[i][1] = __half2float(__ldg(Ws + (size_t)rb * 256 + g));
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            b[t]   = __ldg(reinterpret_cast<const uint2*>(xq + (size_t)(m0 / 8 + t) * 65536 + g * 256) + lane);
            xsc[t] = __ldg(reinterpret_cast<const float2*>(xs + (size_t)g * kWideHc + m0 + t * 8) + tid4);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                int c0, c1, c2, c3;
                p32_mma_m16n8k32_s8(c0, c1, c2, c3, a[i][0].x, a[i][1].x, a[i][0].y, a[i][1].y, b[t].x, b[t].y);
                f[i][t][0] += (float)c0 * (ws[i][0] * xsc[t].x); f[i][t][1] += (float)c1 * (ws[i][0] * xsc[t].y);
                f[i][t][2] += (float)c2 * (ws[i][1] * xsc[t].x); f[i][t][3] += (float)c3 * (ws[i][1] * xsc[t].y);
            }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int m = t * 8 + tid4 * 2, r = i * 16 + group;
            part[warp][m][r] = f[i][t][0]; part[warp][m + 1][r] = f[i][t][1];
            part[warp][m][r + 8] = f[i][t][2]; part[warp][m + 1][r + 8] = f[i][t][3];
        }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int m = warp + k * 8;
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) v += part[w][m][lane];
        v *= 0.25f; v = v / (1.0f + expf(-v));
        float mx = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        const float sc = mx > 1e-8f ? mx / 127.0f : 0.0f, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        tq[(size_t)((m0 + m) >> 3) * 2048 + col * 256 + (m & 7) * 32 + lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv)));
        if (lane == 0) tsc[col * kWideHc + m0 + m] = sc;
    }
}

// Up projection and stream mix from the quantized bottleneck. Grid: dim3(128, rows / 64), 128 threads (warp = stream).
__global__ __launch_bounds__(128)
void q4w_hc_up_kernel(const int8_t* __restrict__ W, const half* __restrict__ Ws, const int8_t* __restrict__ tq,
                      const float* __restrict__ tsc, const float* __restrict__ Xn, float* __restrict__ h, int tok0, const int* __restrict__ valid_rows)
{
    if (tok0 + (int)blockIdx.y * 64 >= *valid_rows) return;
    __shared__ float mix[4][64][16];
    const int m0 = blockIdx.y * 64, d0 = blockIdx.x * 16, st = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = lane >> 2, tid4 = lane & 3, r0 = st * 2048 + d0 + group, r1 = r0 + 8;
    float f[8][4] = {};
    #pragma unroll 2
    for (int g = 0; g < 8; ++g) {
        const uint2 a = __ldg(reinterpret_cast<const uint2*>(W + (size_t)r0 * 256 + g * 32) + tid4);
        const uint2 b = __ldg(reinterpret_cast<const uint2*>(W + (size_t)r1 * 256 + g * 32) + tid4);
        const float w0 = __half2float(__ldg(Ws + (size_t)r0 * 8 + g)), w1 = __half2float(__ldg(Ws + (size_t)r1 * 8 + g));
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint2 x = __ldg(reinterpret_cast<const uint2*>(tq + (size_t)(m0 / 8 + t) * 2048 + g * 256) + lane);
            const float2 xsc = __ldg(reinterpret_cast<const float2*>(tsc + g * kWideHc + m0 + t * 8) + tid4);
            const float x0 = xsc.x, x1 = xsc.y;
            int c0, c1, c2, c3;
            p32_mma_m16n8k32_s8(c0, c1, c2, c3, a.x, b.x, a.y, b.y, x.x, x.y);
            f[t][0] += (float)c0 * (w0 * x0); f[t][1] += (float)c1 * (w0 * x1);
            f[t][2] += (float)c2 * (w1 * x0); f[t][3] += (float)c3 * (w1 * x1);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int m = t * 8 + tid4 * 2;
        const float* x = Xn + (size_t)(m0 + m) * 8192 + st * 2048 + d0 + group;
        mix[st][m][group]         = x[0]    / (1.0f + expf(-f[t][0]));
        mix[st][m + 1][group]     = x[8192] / (1.0f + expf(-f[t][1]));
        mix[st][m][group + 8]     = x[8]    / (1.0f + expf(-f[t][2]));
        mix[st][m + 1][group + 8] = x[8200] / (1.0f + expf(-f[t][3]));
    }
    __syncthreads();
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 128) {
        const int m = i >> 4, r = i & 15;
        h[(size_t)(m0 + m) * 2048 + d0 + r] = 0.25f * (mix[0][m][r] + mix[1][m][r] + mix[2][m][r] + mix[3][m][r]);
    }
}

// Verification-size hyper-connection kernels (M <= 8 tokens).
// 1) Norm + int8 copy; each block also holds its slice of the inject dot products. Grid: dim3(4, M), 256 threads.
template <int M>
__global__ void q4v_hc_norm_kernel(const float* __restrict__ x_m, const half* __restrict__ w, const half* __restrict__ inject,
                                   float* __restrict__ out_m, int8_t* __restrict__ out_q, float* __restrict__ out_sc, float* __restrict__ gate_part)
{
    const int h = blockIdx.x, m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sw[8], sg[8][4];
    const float4* x = reinterpret_cast<const float4*>(x_m + ((size_t)m * 4 + h) * 2048) + tid * 2;
    const float4 a = x[0], b = x[1];
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) sw[warp] = sq;
    const float4 g0 = q4w_load_h4(w + h * 2048 + tid * 8), g1 = q4w_load_h4(w + h * 2048 + tid * 8 + 4);
    __syncthreads();
    sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq += sw[i];
    const float inv = rsqrtf(sq * (1.0f / 2048.0f) + 1e-6f);
    const float v[8] = {a.x * inv * (1.0f + g0.x), a.y * inv * (1.0f + g0.y), a.z * inv * (1.0f + g0.z), a.w * inv * (1.0f + g0.w),
                        b.x * inv * (1.0f + g1.x), b.y * inv * (1.0f + g1.y), b.z * inv * (1.0f + g1.z), b.w * inv * (1.0f + g1.w)};
    float4* o = reinterpret_cast<float4*>(out_m + ((size_t)m * 4 + h) * 2048) + tid * 2;
    o[0] = make_float4(v[0], v[1], v[2], v[3]); o[1] = make_float4(v[4], v[5], v[6], v[7]);
    float mx = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float s = mx > 1e-8f ? mx / 127.0f : 0.0f, is = s > 0.0f ? 1.0f / s : 0.0f;
    if ((tid & 3) == 0) out_sc[((size_t)m * 4 + h) * 64 + (tid >> 2)] = s;
    uint32_t q[2] = {0u, 0u};
    #pragma unroll
    for (int i = 0; i < 8; ++i) q[i >> 2] |= (uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(v[i] * is))) << ((i & 3) * 8);
    reinterpret_cast<uint2*>(out_q + ((size_t)m * 4 + h) * 2048)[tid] = make_uint2(q[0], q[1]);
    if (!inject) return;
    float d[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 w0 = q4w_load_h4(inject + (size_t)r * 8192 + h * 2048 + tid * 8), w1 = q4w_load_h4(inject + (size_t)r * 8192 + h * 2048 + tid * 8 + 4);
        d[r] = w0.x * v[0] + w0.y * v[1] + w0.z * v[2] + w0.w * v[3] + w1.x * v[4] + w1.y * v[5] + w1.z * v[6] + w1.w * v[7];
    }
    #pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1)
        #pragma unroll
        for (int r = 0; r < 4; ++r) d[r] += __shfl_xor_sync(0xffffffffu, d[r], o2);
    if (lane == 0) for (int r = 0; r < 4; ++r) sg[warp][r] = d[r];
    __syncthreads();
    if (tid < 4) { float t = 0.0f; for (int i = 0; i < 8; ++i) t += sg[i][tid]; gate_part[(m * 4 + h) * 4 + tid] = t; }
}

// 2) Down projection, one row per block; block 256 closes the inject gates.
// Bottleneck goes out as fp16 [row / 32][m][32], the order the up projection's tensor-core operand needs.
template <int M>
__global__ __launch_bounds__(128, 4)
void q4v_hc_down_kernel(const int8_t* __restrict__ W_q, const half* __restrict__ W_scales, const int8_t* __restrict__ x_q, const float* __restrict__ x_sc,
                        const float* __restrict__ gate_part, half* __restrict__ t_h, float* __restrict__ post_m)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x;
    if (row >= 256) {
        if (threadIdx.x < M * 4) {
            const int m = threadIdx.x >> 2, r = threadIdx.x & 3;
            const float s = gate_part[m * 16 + r] + gate_part[m * 16 + 4 + r] + gate_part[m * 16 + 8 + r] + gate_part[m * 16 + 12 + r];
            post_m[threadIdx.x] = 2.0f / (1.0f + expf(-s * 0.25f));
        }
        return;
    }
    __shared__ float sw[4][M];
    const int4* wrow = reinterpret_cast<const int4*>(W_q + (size_t)row * 8192);
    const half* srow = W_scales + (size_t)row * 256;
    float acc[M] = {};
    #pragma unroll 4
    for (int i = warp * 128 + lane; i < (warp + 1) * 128; i += 32) {
        const int4 wv = __ldg(wrow + i);
        const int g = i >> 1;
        const float wsc = __half2float(__ldg(srow + g));
        #pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m] = fmaf((float)dp4a_16(wv, *reinterpret_cast<const int4*>(x_q + (size_t)m * 8192 + (i << 4))), wsc * x_sc[m * 256 + g], acc[m]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], off);
    if (lane == 0)
        #pragma unroll
        for (int m = 0; m < M; ++m) sw[warp][m] = acc[m];
    __syncthreads();
    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        const float v = (sw[0][m] + sw[1][m] + sw[2][m] + sw[3][m]) * 0.25f;
        t_h[(row >> 5) * 256 + m * 32 + (row & 31)] = __float2half_rn(v / (1.0f + expf(-v)));
    }
}

__device__ __forceinline__ uint32_t q4v_bytes_to_half2(uint32_t biased, uint32_t sel) { // bytes b ^ 0x80 -> two fp16 integers
    uint32_t r; asm("prmt.b32 %0, %1, 0x64646464, %2;" : "=r"(r) : "r"(biased), "r"(sel)); // 0x64bb = 1024 + bb
    const half2 v = __hsub2(*reinterpret_cast<const half2*>(&r), __halves2half2(__float2half(1152.0f), __float2half(1152.0f)));
    return *reinterpret_cast<const uint32_t*>(&v);
}
// 3) Up projection + stream mix, fp16 tensor cores (16 dims x 8 tokens per warp, warp = stream). Grid: 128, 128 threads.
template <int M>
__global__ __launch_bounds__(128)
void q4v_hc_up_kernel(const int8_t* __restrict__ W, const half* __restrict__ Ws, const half* __restrict__ t_h, const float* __restrict__ Xn, float* __restrict__ h_m)
{
    __shared__ float mix[4][8][16];
    const int d0 = blockIdx.x * 16, stream_id = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const int r0 = stream_id * 2048 + d0 + group, r1 = r0 + 8;
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    #pragma unroll 4
    for (int g = 0; g < 8; ++g) {
        const uint2 a = __ldg(reinterpret_cast<const uint2*>(W + (size_t)r0 * 256 + g * 32) + tid4), b = __ldg(reinterpret_cast<const uint2*>(W + (size_t)r1 * 256 + g * 32) + tid4);
        const float w0 = __half2float(__ldg(Ws + (size_t)r0 * 8 + g)), w1 = __half2float(__ldg(Ws + (size_t)r1 * 8 + g));
        const uint4 x = __ldg(reinterpret_cast<const uint4*>(t_h + g * 256) + lane);
        const uint32_t ax = a.x ^ 0x80808080u, ay = a.y ^ 0x80808080u, bx = b.x ^ 0x80808080u, by = b.y ^ 0x80808080u;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        p32_mma_m16n8k16(c0, c1, c2, c3, q4v_bytes_to_half2(ax, 0x4140), q4v_bytes_to_half2(bx, 0x4140), q4v_bytes_to_half2(ax, 0x4342), q4v_bytes_to_half2(bx, 0x4342), x.x, x.y);
        p32_mma_m16n8k16(c0, c1, c2, c3, q4v_bytes_to_half2(ay, 0x4140), q4v_bytes_to_half2(by, 0x4140), q4v_bytes_to_half2(ay, 0x4342), q4v_bytes_to_half2(by, 0x4342), x.z, x.w);
        f0 += c0 * w0; f1 += c1 * w0; f2 += c2 * w1; f3 += c3 * w1;
    }
    const int m = tid4 * 2;
    if (m < M) {
        const float* x = Xn + (size_t)m * 8192 + stream_id * 2048 + d0 + group;
        mix[stream_id][m][group] = x[0] / (1.0f + expf(-f0)); mix[stream_id][m][group + 8] = x[8] / (1.0f + expf(-f2));
        if (m + 1 < M) { mix[stream_id][m + 1][group] = x[8192] / (1.0f + expf(-f1)); mix[stream_id][m + 1][group + 8] = x[8200] / (1.0f + expf(-f3)); }
    }
    __syncthreads();
    if (threadIdx.x < M * 16) {
        const int k = threadIdx.x >> 4, r = threadIdx.x & 15;
        h_m[(size_t)k * 2048 + d0 + r] = 0.25f * (mix[0][k][r] + mix[1][k][r] + mix[2][k][r] + mix[3][k][r]);
    }
}

// Top-8 of 256 with the same tie rule as the 64-token router. Grid: M / 8, 256 threads.
__global__ void q4w_router_topk_kernel(
    const float* __restrict__ logits_m, int32_t* __restrict__ ids_m, float* __restrict__ w_m,
    const int* __restrict__ valid_rows)
{
    const int m = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    const float* row = logits_m + (size_t)m * 256;
    float v[8], mx = -1e30f, sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = row[lane * 8 + i]; mx = fmaxf(mx, v[i]); }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    #pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    const float inv = 1.0f / sum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv;
    float sel_w[8], w_sum = 0.0f;
    int   sel_id[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -1.0f; int bi = -1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float pv = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   pi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (pv > bv || (pv == bv && pi < bi)) { bv = pv; bi = pi; }
        }
        sel_w[k] = bv; sel_id[k] = bi; w_sum += bv;
        if ((bi >> 3) == lane) v[bi & 7] = -2.0f;
    }
    if (lane == 0) {
        const float inv_w = 1.0f / (w_sum + 1e-12f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) { ids_m[m * 8 + k] = sel_id[k]; w_m[m * 8 + k] = sel_w[k] * inv_w; }
    }
}

// Groups the routes by expert into chunks of kWideC. Grid: 1 block, 1024 threads.
__global__ void q4w_dedup_kernel(
    const int32_t* __restrict__ ids_m, int32_t* __restrict__ u_eid, int32_t* __restrict__ u_cnt,
    int32_t* __restrict__ u_flat, int32_t* __restrict__ n_unique, const int* __restrict__ valid_rows)
{
    constexpr int kWords = kWideM / 32;
    __shared__ unsigned members[kWords][256];
    __shared__ int offsets[256], counts[256], totals[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int routes = min(*valid_rows, kWideM) * 8;
    for (int i = tid; i < kWords * 256; i += 1024) members[i >> 8][i & 255] = 0;
    __syncthreads();
    for (int f = tid; f < routes; f += 1024) {
        const int row = f >> 3;
        atomicOr(&members[row >> 5][ids_m[f] & 255], 1u << (row & 31));
    }
    __syncthreads();
    if (tid < 256) {
        int count = 0;
        #pragma unroll
        for (int w = 0; w < kWords; ++w) count += __popc(members[w][tid]);
        counts[tid] = count;
        const int chunks = (count + kWideC - 1) / kWideC;
        int scan = chunks;
        for (int d = 1; d < 32; d <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, scan, d);
            if (lane >= d) scan += x;
        }
        if (lane == 31) totals[warp] = scan;
        offsets[tid] = scan - chunks;
    }
    __syncthreads();
    if (tid < 256) {
        int prefix = 0;
        for (int w = 0; w < warp; ++w) prefix += totals[w];
        offsets[tid] += prefix;
        if (tid == 255) *n_unique = prefix + totals[7];
    }
    __syncthreads();
    for (int f = tid; f < routes; f += 1024) {
        const int row = f >> 3, eid = ids_m[f] & 255;
        int rank = __popc(members[row >> 5][eid] & ((1u << (row & 31)) - 1u));
        for (int w = 0; w < (row >> 5); ++w) rank += __popc(members[w][eid]);
        const int slot = offsets[eid] + rank / kWideC;
        u_flat[slot * kWideC + rank % kWideC] = f;
        if (rank % kWideC == 0) {
            u_eid[slot] = eid;
            u_cnt[slot] = min(kWideC, counts[eid] - rank);
        }
    }
}

// ---- INT8 tensor cores for EXL3 ------------------------------------------------------------------
// The codebook is a 10-bit integer grid, so 8 bits lose far less than the 3-6 bit trellis already has, and
// m16n8k32 int8 products run about four times faster than m16n8k16 fp16 ones. Rotated inputs are int8 with one
// scale per 512 values. Bytes are permuted so a decoded fp16-order fragment is an int8 fragment:
// position 4t + {0,1,2,3} of a 16-wide tile holds input {2t, 2t+1, 2t+8, 2t+9}.
constexpr int kQSeg = 512;

// Four warps of one block hold 512 rotated values: shared scale, permute, store.
template <int SEGS = 1>
__device__ __forceinline__ void q4w_store_q8(const float (&v)[4], int warp, int lane, int8_t* dst, float* sc, int seg = 0) {
    __shared__ float wms[SEGS][4];
    float* wm = wms[seg];
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) wm[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    const float s = mx > 1e-12f ? mx / 127.0f : 0.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (warp == 0 && lane == 0) *sc = s;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int k = warp * 128 + lane * 4 + i, in = k & 15;
        dst[(k & ~15) + ((in & 7) >> 1) * 4 + (in & 1) + ((in >> 3) << 1)] = (int8_t)__float2int_rn(v[i] * inv);
    }
}

// Grid: dim3(K / 512, M), 128 threads.
__global__ void q4w_rot_in_q8_kernel(const float* __restrict__ x, const half* __restrict__ suh, int8_t* __restrict__ q,
                                     float* __restrict__ sc, int K, const int* __restrict__ valid_rows)
{
    const int m = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    const int base = blockIdx.x * kQSeg + warp * 128 + lane * 4;
    const float4 a = *reinterpret_cast<const float4*>(x + (size_t)m * K + base);
    float v[4] = {a.x, a.y, a.z, a.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    q4w_store_q8(v, warp, lane, q + (size_t)m * K + blockIdx.x * kQSeg, sc + m * (K / kQSeg) + blockIdx.x);
}

// Same storage from inputs that are already rotated (fp16).
__global__ void q4w_half_to_q8_kernel(const half* __restrict__ x, int8_t* __restrict__ q, float* __restrict__ sc, int K, const int* __restrict__ valid_rows) {
    const int m = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    const float4 a = q4w_load_h4(x + (size_t)m * K + blockIdx.x * kQSeg + warp * 128 + lane * 4);
    const float v[4] = {a.x, a.y, a.z, a.w};
    q4w_store_q8(v, warp, lane, q + (size_t)m * K + blockIdx.x * kQSeg, sc + m * (K / kQSeg) + blockIdx.x);
}

// Grid: 16 * M, 512 threads (four 512-wide segments).
__global__ void q4w_moe16_rot_in_q8_kernel(
    const float* __restrict__ h_m, const half* const* __restrict__ g_suh, const half* const* __restrict__ u_suh,
    const int32_t* __restrict__ ids_m, int8_t* __restrict__ q, float* __restrict__ sc, const int* __restrict__ valid_rows)
{
    const int flat = blockIdx.x, m = flat >> 4, slot = flat & 15, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (m >= *valid_rows) return;
    const int seg = warp >> 2, base = warp * 128 + lane * 4, eid = ids_m[m * 8 + (slot & 7)] & 255;
    const float4 a = *reinterpret_cast<const float4*>(h_m + (size_t)m * 2048 + base), s = q4w_load_h4((slot < 8 ? g_suh[eid] : u_suh[eid]) + base);
    float v[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
    ember::exl3::warp_hadamard_128(v);
    q4w_store_q8<4>(v, warp & 3, lane, q + (size_t)flat * 2048 + seg * kQSeg, sc + flat * 4 + seg, seg);
}

// Grid: 8 * M, 128 threads.
__global__ void q4w_moe8_swiglu_rot_in_q8_kernel(
    const float* __restrict__ g_m, const float* __restrict__ u_m, const half* const* __restrict__ d_suh,
    const int32_t* __restrict__ ids_m, int8_t* __restrict__ q, float* __restrict__ sc, const int* __restrict__ valid_rows)
{
    const int flat = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, base = warp * 128 + lane * 4;
    if ((flat >> 3) >= *valid_rows) return;
    const half* suh = d_suh[ids_m[flat] & 255];
    const float *gp = g_m + (size_t)flat * 512 + base, *up = u_m + (size_t)flat * 512 + base;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = ((gp[i] / (1.0f + expf(-gp[i]))) * up[i]) * __half2float(suh[base + i]);
    ember::exl3::warp_hadamard_128(v);
    q4w_store_q8(v, warp, lane, q + (size_t)flat * 512, sc + flat);
}

// Shared K loop: 8 warps (one 16-column tile each), up to TOK tokens. `rows[t]` gives the input row of token t (-1 = none).
template <int K_BITS, bool HALF, int TOK, class RowFn>
__device__ __forceinline__ void q4w_q8_accumulate(
    const uint32_t* __restrict__ trellis, const int8_t* __restrict__ xq, const float* __restrict__ xs, int K_dim, int tiles_n, int tn,
    RowFn row_of, int nt, uint32_t (&sx)[2][TOK][8], float (&f)[TOK / 8][4])
{
    using namespace ember::exl3;
    constexpr int tile_u32 = K_BITS * 8 + (HALF ? 4 : 0), NT = TOK / 8, PER = TOK / 32;
    const int tid = threadIdx.x, lane = tid & 31, group = lane >> 2, tid4 = lane & 3, xk = tid & 7;
    const int pairs = K_dim >> 5, segs = K_dim / kQSeg;
    const size_t stride = (size_t)tiles_n * tile_u32;
    const uint32_t* g = trellis + (size_t)tn * tile_u32;
    const uint32_t* xr[PER]; uint32_t px[PER];
    #pragma unroll
    for (int i = 0; i < PER; ++i) {
        const int r = row_of((tid >> 3) + i * 32);
        xr[i] = r >= 0 ? reinterpret_cast<const uint32_t*>(xq + (size_t)r * K_dim) + xk : nullptr;
        sx[0][(tid >> 3) + i * 32][xk] = xr[i] ? __ldg(xr[i]) : 0u;
        px[i] = xr[i] ? __ldg(xr[i] + 8) : 0u;
    }
    int rs[NT][2];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { rs[t][0] = row_of(t * 8 + tid4 * 2); rs[t][1] = row_of(t * 8 + tid4 * 2 + 1); }
    int c[NT][4] = {};
    // Loads for the next tiles stay in flight in registers.
    using Win = ember::exl3::Q4wWindow<K_BITS, HALF>;
    constexpr int A = EMBER_WIDE_AHEAD, NW = Win::NW;
    const Win win(lane);
    const uint32_t* const g_end = g + (size_t)(K_dim >> 4) * stride;
    uint32_t w[A][NW];
    #pragma unroll
    for (int i = 0; i < A; ++i) {
        #pragma unroll
        for (int k = 0; k < NW; ++k) w[i][k] = __ldg(g + win.at[k]);
        g += stride;
    }
    auto decode = [&](uint32_t& lo, uint32_t& hi) {
        uint32_t cur[NW];
        #pragma unroll
        for (int k = 0; k < NW; ++k) cur[k] = w[0][k];
        #pragma unroll
        for (int i = 0; i + 1 < A; ++i)
            #pragma unroll
            for (int k = 0; k < NW; ++k) w[i][k] = w[i + 1][k];
        if (g < g_end) {
            #pragma unroll
            for (int k = 0; k < NW; ++k) w[A - 1][k] = __ldg(g + win.at[k]);
        }
        g += stride;
        win.decode_s8(cur, lo, hi);
    };
    __syncthreads();
    for (int s = 0; s < segs; ++s) {
        for (int k = s * (kQSeg / 32); k < (s + 1) * (kQSeg / 32); ++k) {
            const int cur = k & 1;
            if (k + 1 < pairs) {
                #pragma unroll
                for (int i = 0; i < PER; ++i) {
                    sx[cur ^ 1][(tid >> 3) + i * 32][xk] = px[i];
                    if (k + 2 < pairs && xr[i]) px[i] = __ldg(xr[i] + (k + 2) * 8);
                }
            }
            uint32_t a0, a1, a2, a3;
            decode(a0, a1); decode(a2, a3);
            #pragma unroll
            for (int t = 0; t < NT; ++t) if (t < nt) {
                int d0, d1, d2, d3;
                p32_mma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, sx[cur][t * 8 + group][tid4], sx[cur][t * 8 + group][tid4 + 4]);
                c[t][0] += d0; c[t][1] += d1; c[t][2] += d2; c[t][3] += d3;
            }
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s0 = rs[t][0] >= 0 ? xs[rs[t][0] * segs + s] * kCb8Scale : 0.0f, s1 = rs[t][1] >= 0 ? xs[rs[t][1] * segs + s] * kCb8Scale : 0.0f;
            f[t][0] += (float)c[t][0] * s0; f[t][1] += (float)c[t][1] * s1; f[t][2] += (float)c[t][2] * s0; f[t][3] += (float)c[t][3] * s1;
            c[t][0] = c[t][1] = c[t][2] = c[t][3] = 0;
        }
    }
}

// Dense EXL3 projection for a group of TOK tokens; output rotation and optional residual add fused.
// Grid: dim3(N / 128, 1, rows / TOK), 256 threads.
template <int K_BITS, bool HALF, int TOK>
__global__ __launch_bounds__(256, TOK == 64 ? 2 : 1)
void q4w_exl3_q8_kernel(const int8_t* __restrict__ xq, const float* __restrict__ xs, const uint32_t* __restrict__ trellis,
                        const half* __restrict__ svh, float* __restrict__ y, int K_dim, int N_dim,
                        float* __restrict__ X, const float* __restrict__ post, const int* __restrict__ valid_rows)
{
    const int tok0 = blockIdx.z * TOK, rows = *valid_rows;
    if (tok0 >= rows) return;
    __shared__ uint32_t sx[2][TOK][8];
    __shared__ float sy[8][128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3, col = blockIdx.x * 128 + lane * 4;
    float f[TOK / 8][4] = {};
    q4w_q8_accumulate<K_BITS, HALF, TOK>(trellis, xq, xs, K_dim, N_dim >> 4, blockIdx.x * 8 + warp,
        [=](int t) { return tok0 + t < rows ? tok0 + t : -1; }, TOK / 8, sx, f);
    const int c0 = warp * 16 + group, m0 = tid4 * 2;
    #pragma unroll 1
    for (int t = 0; t < TOK / 8; ++t) {
        sy[m0][c0] = f[t][0]; sy[m0 + 1][c0] = f[t][1]; sy[m0][c0 + 8] = f[t][2]; sy[m0 + 1][c0 + 8] = f[t][3];
        __syncthreads();
        const int m = tok0 + t * 8 + warp;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sy[warp][lane * 4 + i];
        ember::exl3::warp_hadamard_128(v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= __half2float(svh[col + i]);
        if (X) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float4* p = reinterpret_cast<float4*>(X + (size_t)m * 8192 + s * 2048 + col);
                const float w = post[m * 4 + s]; float4 a = *p;
                a.x += w * v[0]; a.y += w * v[1]; a.z += w * v[2]; a.w += w * v[3]; *p = a;
            }
        } else *reinterpret_cast<float4*>(y + (size_t)m * N_dim + col) = make_float4(v[0], v[1], v[2], v[3]);
        __syncthreads();
    }
}

template <int K_BITS, bool HALF, bool DOWN, int TOK>
__device__ __forceinline__ void q4w_expert_q8_run(const uint32_t* trellis, const half* svh, const int8_t* xq, const float* xs,
    const int32_t* flat, int cnt, int which, float* out, uint32_t* sx, float (&sy)[8][128])
{
    constexpr int K_dim = DOWN ? 512 : 2048, N_dim = DOWN ? 2048 : 512;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3, col = blockIdx.x * 128 + lane * 4;
    const int nt = (cnt + 7) >> 3;
    float f[TOK / 8][4] = {};
    q4w_q8_accumulate<K_BITS, HALF, TOK>(trellis, xq, xs, K_dim, N_dim >> 4, blockIdx.x * 8 + warp,
        [=](int t) { if (t >= cnt) return -1; const int r = flat[t]; return DOWN ? r : (r >> 3) * 16 + which * 8 + (r & 7); },
        nt, *reinterpret_cast<uint32_t (*)[2][TOK][8]>(sx), f);
    const int c0 = warp * 16 + group, m0 = tid4 * 2;
    #pragma unroll 1
    for (int t = 0; t < nt; ++t) {
        sy[m0][c0] = f[t][0]; sy[m0 + 1][c0] = f[t][1]; sy[m0][c0 + 8] = f[t][2]; sy[m0 + 1][c0 + 8] = f[t][3];
        __syncthreads();
        const int r = t * 8 + warp;
        if (r < cnt) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sy[warp][lane * 4 + i];
            ember::exl3::warp_hadamard_128(v);
            const float4 s = q4w_load_h4(svh + col);
            const size_t at = (size_t)flat[r] * N_dim + col;
            if constexpr (DOWN) {   // half: eight 2048-wide rows per token are the largest buffer of the pass
                const half2 h[2] = {__floats2half2_rn(v[0] * s.x, v[1] * s.y), __floats2half2_rn(v[2] * s.z, v[3] * s.w)};
                *reinterpret_cast<int2*>(reinterpret_cast<half*>(out) + at) = *reinterpret_cast<const int2*>(h);
            } else *reinterpret_cast<float4*>(out + at) = make_float4(v[0] * s.x, v[1] * s.y, v[2] * s.z, v[3] * s.w);
        }
        __syncthreads();
    }
}

// Grid: gate+up dim3(4, 1, 2 * kWideChunks), down dim3(16, 1, kWideChunks). Block: 256 threads.
// width_tbl holds 2 * bits per (projection, expert); without it every expert uses `width`.
template <bool DOWN>
__global__ __launch_bounds__(256, EMBER_WIDE_EB)
void q4w_expert_q8_kernel(
    const int8_t* __restrict__ xq, const float* __restrict__ xs,
    const uint32_t* const* __restrict__ tr0, const half* const* __restrict__ svh0,
    const uint32_t* const* __restrict__ tr1, const half* const* __restrict__ svh1,
    const int32_t* __restrict__ u_eid, const int32_t* __restrict__ u_cnt, const int32_t* __restrict__ u_flat,
    const int32_t* __restrict__ n_unique, float* __restrict__ out0, float* __restrict__ out1,
    const uint8_t* __restrict__ width_tbl, int width)
{
    const int which = (!DOWN && blockIdx.z >= kWideChunks) ? 1 : 0, u = blockIdx.z - which * kWideChunks;
    if (u >= *n_unique) return;
    __shared__ uint32_t sx[2 * kWideC * 8];
    __shared__ float sy[8][128];
    const int eid = u_eid[u], cnt = u_cnt[u], w = width_tbl ? width_tbl[(DOWN ? 2 : which) * 256 + eid] : width;
    const int32_t* flat = u_flat + u * kWideC;
    #define Q4W_RUN(K, H, TOK) q4w_expert_q8_run<K, H, DOWN, TOK>(which ? tr1[eid] : tr0[eid], which ? svh1[eid] : svh0[eid], \
        xq, xs, flat, cnt, which, which ? out1 : out0, sx, sy)
    #define Q4W_CASE(W, K, H) case W: if (cnt <= 32) Q4W_RUN(K, H, 32); else Q4W_RUN(K, H, kWideC); break;
    switch (w) {
        Q4W_CASE(4, 2, false) Q4W_CASE(5, 2, true) Q4W_CASE(6, 3, false) Q4W_CASE(7, 3, true)
        Q4W_CASE(8, 4, false) Q4W_CASE(10, 5, false) Q4W_CASE(12, 6, false)
        default: break;
    }
    #undef Q4W_CASE
}

// Tensor-core form of the blocked GDN update above. With R = V - P the dependent step is linear in R:
// D = R M, M = (diag(1/beta) + N)^-1 for the strictly upper N, one 16 x 16 matrix per head and step, so every
// product is a 16-wide GEMM. S stays fp32 between steps. Grid: dim3(2, 32) = (64 value rows, head), 128 threads.
__device__ __forceinline__ uint32_t q4w_h2(float a, float b) { const half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<const uint32_t*>(&h); }
__global__ __launch_bounds__(128)
void q4w_gdn_mma_kernel(float* __restrict__ S, const float* __restrict__ qkv, const float* __restrict__ g_log,
                        const float* __restrict__ beta, float* __restrict__ y, const int* __restrict__ valid_rows)
{
    constexpr int T = kGdnT;
    __shared__ half  vh[2 * T][128], kt[128][T], mt[T][T], cq[T][T];   // vectors; keys, M and query terms transposed
    __shared__ float nn[T][T], cum[T], bt[T], grow[2 * T], tail[T];
    const int hv = blockIdx.y, hk = hv >> 1, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rows = *valid_rows;
    const int group = lane >> 2, tid4 = lane & 3, r0 = blockIdx.x * 64 + warp * 16 + group;
    float* Sp = S + ((size_t)hv * 128 + r0) * 128 + tid4 * 2;
    float s[16][4];
    #pragma unroll
    for (int c = 0; c < 16; ++c) { s[c][0] = Sp[c * 8]; s[c][1] = Sp[c * 8 + 1]; s[c][2] = Sp[1024 + c * 8]; s[c][3] = Sp[1024 + c * 8 + 1]; }
    #define Q4W_U32(p) (*reinterpret_cast<const uint32_t*>(p))
    for (int base = 0; base < rows; base += T) {
        const int n = min(T, rows - base);
        float4 a[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = warp * 8 + i, t = v & (T - 1);
            a[i] = reinterpret_cast<const float4*>(qkv + (size_t)(base + min(t, n - 1)) * 8192 + (v >= T ? 0 : 2048) + hk * 128)[lane];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int v = warp * 8 + i, t = v & (T - 1);
            float ss = a[i].x * a[i].x + a[i].y * a[i].y + a[i].z * a[i].z + a[i].w * a[i].w;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float k = t < n ? rsqrtf(ss + 1e-6f) * (v >= T ? 0.08838834764831845f : 1.0f) : 0.0f;
            const half h[4] = {__float2half_rn(a[i].x * k), __float2half_rn(a[i].y * k), __float2half_rn(a[i].z * k), __float2half_rn(a[i].w * k)};
            #pragma unroll
            for (int c = 0; c < 4; ++c) { vh[v][lane * 4 + c] = h[c]; if (v < T) kt[lane * 4 + c][t] = h[c]; }
        }
        if (tid == 0) {
            float gl[T], be[T], l = 0.0f;
            #pragma unroll
            for (int i = 0; i < T; ++i) { gl[i] = i < n ? g_log[(base + i) * 32 + hv] : 0.0f; be[i] = i < n ? beta[(base + i) * 32 + hv] : 0.0f; }
            #pragma unroll
            for (int i = 0; i < T; ++i) { l += gl[i]; cum[i] = l; bt[i] = be[i]; }
        }
        // values for this step, fetched while the products run
        float val[2][4];
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int t = c * 8 + tid4 * 2 + i;
                const float* vp = qkv + (size_t)(base + min(t, n - 1)) * 8192 + 4096 + hv * 128 + r0;
                val[c][i] = t < n ? vp[0] : 0.0f; val[c][i + 2] = t < n ? vp[8] : 0.0f;
            }
        __syncthreads();
        float e[4] = {}, p[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int o = k * 16 + tid4 * 2;
            p32_mma_m16n8k16(e[0], e[1], e[2], e[3], Q4W_U32(&vh[group][o]), Q4W_U32(&vh[group + 8][o]), Q4W_U32(&vh[group][o + 8]), Q4W_U32(&vh[group + 8][o + 8]),
                             Q4W_U32(&vh[warp * 8 + group][o]), Q4W_U32(&vh[warp * 8 + group][o + 8]));
            const uint32_t a0 = q4w_h2(s[2 * k][0], s[2 * k][1]), a1 = q4w_h2(s[2 * k][2], s[2 * k][3]);
            const uint32_t a2 = q4w_h2(s[2 * k + 1][0], s[2 * k + 1][1]), a3 = q4w_h2(s[2 * k + 1][2], s[2 * k + 1][3]);
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                p32_mma_m16n8k16(p[c][0], p[c][1], p[c][2], p[c][3], a0, a1, a2, a3, Q4W_U32(&vh[c * 8 + group][o]), Q4W_U32(&vh[c * 8 + group][o + 8]));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v = warp * 8 + tid4 * 2 + (i & 1), t = v & (T - 1), j = group + (i >> 1) * 8;
            const float f = e[i] * expf(cum[t] - cum[j]);
            if (v < T) nn[j][t] = t > j ? f : 0.0f;
            else cq[t][j] = __float2half_rn(t >= j ? f : 0.0f);
        }
        if (warp == 0) { grow[lane] = expf(cum[lane & (T - 1)]); if (lane < T) tail[lane] = expf(cum[T - 1] - cum[lane]); }
        __syncthreads();
        if (warp == 0 && lane < T) {
            float x[T];
            #pragma unroll
            for (int t = 0; t < T; ++t) x[t] = t == lane ? 1.0f : 0.0f;
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                const float m = x[t] * bt[t];
                mt[t][lane] = __float2half_rn(m);
                #pragma unroll
                for (int u = t + 1; u < T; ++u) x[u] -= m * nn[t][u];
            }
        }
        float gr[4][2];
        #pragma unroll
        for (int c = 0; c < 4; ++c) { gr[c][0] = grow[c * 8 + tid4 * 2]; gr[c][1] = grow[c * 8 + tid4 * 2 + 1]; }
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            #pragma unroll
            for (int i = 0; i < 4; ++i) p[c][i] *= gr[c][i & 1];
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            #pragma unroll
            for (int i = 0; i < 4; ++i) val[c][i] -= p[c][i];
        __syncthreads();
        float d[2][4] = {};
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            p32_mma_m16n8k16(d[c][0], d[c][1], d[c][2], d[c][3], q4w_h2(val[0][0], val[0][1]), q4w_h2(val[0][2], val[0][3]), q4w_h2(val[1][0], val[1][1]), q4w_h2(val[1][2], val[1][3]),
                             Q4W_U32(&mt[c * 8 + group][tid4 * 2]), Q4W_U32(&mt[c * 8 + group][tid4 * 2 + 8]));
        const uint32_t d0 = q4w_h2(d[0][0], d[0][1]), d1 = q4w_h2(d[0][2], d[0][3]), d2 = q4w_h2(d[1][0], d[1][1]), d3 = q4w_h2(d[1][2], d[1][3]);
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            float* o = p[c + 2];
            p32_mma_m16n8k16(o[0], o[1], o[2], o[3], d0, d1, d2, d3, Q4W_U32(&cq[c * 8 + group][tid4 * 2]), Q4W_U32(&cq[c * 8 + group][tid4 * 2 + 8]));
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int t = c * 8 + tid4 * 2 + i;
                if (t < n) { float* yr = y + ((size_t)(base + t) * 32 + hv) * 128 + r0; yr[0] = o[i]; yr[8] = o[i + 2]; }
            }
        }
        const float t0 = tail[tid4 * 2], t1 = tail[tid4 * 2 + 1], t2 = tail[tid4 * 2 + 8], t3 = tail[tid4 * 2 + 9], g = expf(cum[T - 1]);
        const uint32_t e0 = q4w_h2(d[0][0] * t0, d[0][1] * t1), e1 = q4w_h2(d[0][2] * t0, d[0][3] * t1);
        const uint32_t e2 = q4w_h2(d[1][0] * t2, d[1][1] * t3), e3 = q4w_h2(d[1][2] * t2, d[1][3] * t3);
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[c][i] *= g;
            p32_mma_m16n8k16(s[c][0], s[c][1], s[c][2], s[c][3], e0, e1, e2, e3, Q4W_U32(&kt[c * 8 + group][tid4 * 2]), Q4W_U32(&kt[c * 8 + group][tid4 * 2 + 8]));
        }
        __syncthreads();
    }
    #undef Q4W_U32
    #pragma unroll
    for (int c = 0; c < 16; ++c) { Sp[c * 8] = s[c][0]; Sp[c * 8 + 1] = s[c][1]; Sp[1024 + c * 8] = s[c][2]; Sp[1024 + c * 8 + 1] = s[c][3]; }
}

// Four 16-row tiles of an fp16 matrix times 8 tokens, eight warps split K = 2048. out[lane of warp 0] in C order.
template <class RowPtr>
__device__ __forceinline__ bool q4w_f16_tiles(RowPtr w_of, const float* __restrict__ x, int mb, int rows, float (&o)[4][4]) {
    __shared__ float4 part[8][4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tid4 = lane & 3;
    const uint32_t *w0[4], *w1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0[i] = reinterpret_cast<const uint32_t*>(w_of(i, group) + warp * 256 + tid4 * 8);
        w1[i] = reinterpret_cast<const uint32_t*>(w_of(i, group + 8) + warp * 256 + tid4 * 8);
    }
    const float* xr = x + (size_t)min(mb + group, rows - 1) * 2048 + warp * 256 + tid4 * 8;
    float d[4][4] = {};
    #pragma unroll 2
    for (int t = 0; t < 8; ++t) {
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(xr + t * 32)), x1 = __ldg(reinterpret_cast<const float4*>(xr + t * 32) + 1);
        const uint32_t b[4] = {q4w_h2(x0.x, x0.y), q4w_h2(x0.z, x0.w), q4w_h2(x1.x, x1.y), q4w_h2(x1.z, x1.w)};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(w0[i] + t * 16)), v = __ldg(reinterpret_cast<const uint4*>(w1[i] + t * 16));
            p32_mma_m16n8k16(d[i][0], d[i][1], d[i][2], d[i][3], u.x, v.x, u.y, v.y, b[0], b[1]);
            p32_mma_m16n8k16(d[i][0], d[i][1], d[i][2], d[i][3], u.z, v.z, u.w, v.w, b[2], b[3]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) part[warp][i][lane] = make_float4(d[i][0], d[i][1], d[i][2], d[i][3]);
    __syncthreads();
    if (warp >= 4) return false;
    float4 s = part[0][warp][lane];
    #pragma unroll
    for (int k = 1; k < 8; ++k) { const float4 p = part[k][warp][lane]; s.x += p.x; s.y += p.y; s.z += p.z; s.w += p.w; }
    o[0][0] = s.x; o[0][1] = s.y; o[0][2] = s.z; o[0][3] = s.w;
    return true;   // warps 0..3 hold row tiles 0..3
}

// Router logits, 64 rows x 8 tokens per block. Grid: dim3(4, W / 8), 256 threads.
__global__ void q4w_router64_kernel(const half* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, const int* __restrict__ valid_rows) {
    const int mb = blockIdx.y * 8, rows = *valid_rows, r0 = blockIdx.x * 64;
    if (mb >= rows) return;
    float o[4][4];
    if (!q4w_f16_tiles([=](int i, int r) { return W + (size_t)(r0 + i * 16 + r) * 2048; }, x, mb, rows, o)) return;
    const int lane = threadIdx.x & 31, r = r0 + (threadIdx.x >> 5) * 16 + (lane >> 2), m = mb + (lane & 3) * 2;
    y[(size_t)m * 256 + r] = o[0][0]; y[(size_t)(m + 1) * 256 + r] = o[0][1];
    y[(size_t)m * 256 + r + 8] = o[0][2]; y[(size_t)(m + 1) * 256 + r + 8] = o[0][3];
}

// GDN decay and beta gates. Grid: W / 8, 256 threads.
__global__ void q4w_gdn_ab_kernel(const half* __restrict__ Wa, const half* __restrict__ Wb, const float* __restrict__ x,
                                  const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias,
                                  float* __restrict__ g_log, float* __restrict__ beta, const int* __restrict__ valid_rows) {
    const int mb = blockIdx.x * 8, rows = *valid_rows;
    if (mb >= rows) return;
    float o[4][4];
    if (!q4w_f16_tiles([=](int i, int r) { return (i < 2 ? Wa : Wb) + (size_t)((i & 1) * 16 + r) * 2048; }, x, mb, rows, o)) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = (warp & 1) * 16 + (lane >> 2) + (i >> 1) * 8, m = mb + (lane & 3) * 2 + (i & 1);
        if (warp < 2) {
            const float v = o[0][i] + bf16_val(dt_bias[r]);
            g_log[m * 32 + r] = -expf(bf16_val(A_log[r])) * (v > 20.0f ? v : log1pf(expf(v)));
        } else beta[m * 32 + r] = 1.0f / (1.0f + expf(-o[0][i]));
    }
}

// Shared expert + eight routed experts (fp16 rows) -> residual streams. Grid: dim3(4, W), 128 threads.
__global__ void q4w_moe_apply_kernel(const float* __restrict__ part_d, const half* __restrict__ svh, const float* __restrict__ sh_gate,
                                     const half* __restrict__ my, const float* __restrict__ w, const float* __restrict__ post,
                                     float* __restrict__ X, const int* __restrict__ valid_rows) {
    const int m = blockIdx.y, base = blockIdx.x * 512 + threadIdx.x * 4;
    if (m >= *valid_rows) return;
    const float4 a = *reinterpret_cast<const float4*>(part_d + (size_t)m * 2048 + base), s = q4w_load_h4(svh + base);
    float v[4] = {a.x, a.y, a.z, a.w};
    ember::exl3::warp_hadamard_128(v);
    const float g = sh_gate[m];
    float4 y = make_float4(g * v[0] * s.x, g * v[1] * s.y, g * v[2] * s.z, g * v[3] * s.w);
    float4 e[8]; float tw[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) { e[i] = q4w_load_h4(my + ((size_t)m * 8 + i) * 2048 + base); tw[i] = w[m * 8 + i]; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { y.x += tw[i] * e[i].x; y.y += tw[i] * e[i].y; y.z += tw[i] * e[i].z; y.w += tw[i] * e[i].w; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4* p = reinterpret_cast<float4*>(X + ((size_t)m * 4 + i) * 2048 + base);
        const float k = post[m * 4 + i]; float4 x = *p;
        x.x += k * y.x; x.y += k * y.y; x.z += k * y.z; x.w += k * y.w; *p = x;
    }
}

} // namespace ember::qwen4
