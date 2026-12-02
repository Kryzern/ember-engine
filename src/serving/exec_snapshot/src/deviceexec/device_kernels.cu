// Correctness-first device kernels for the E26 vertical slice.
#include "device_kernels.cuh"

#include "../../kernels/gguf/gguf_decode.cuh"
#include "../../kernels/gguf/cuda/gguf_decode_opt.cuh"
#include "../../kernels/gguf/gguf_tables_device.cuh"
#include "../../kernels/glue/glue_device.cuh"

#include <cuda_fp8.h>
#include <math.h>
#include <cstdlib>

extern "C" void e32_grouped_iq3s_planar(const uint8_t* w, int64_t row_stride, const uint8_t* aq8,
                                        int64_t K, float* y, int64_t rows_per_expert,
                                        const int* expert_ids, int nexp, int rows_per_warp,
                                        int grid_blocks, cudaStream_t stream);
extern "C" void e32_grouped_iq4nl_planar_help36(const uint8_t* w, int64_t row_stride,
                                                const uint8_t* aq8, int64_t act_stride,
                                                float* y, const int* expert_ids, int nexp,
                                                int grid_blocks, cudaStream_t stream);

namespace ember::deviceexec::kernels {
namespace {

constexpr int threads = 256;

inline int blocks_for(int64_t n, int block_threads = threads) {
    return static_cast<int>((n + block_threads - 1) / block_threads);
}

// fp32 x fp32 products are exact in fp64: the product significand needs at
// most 48 bits and fp64 carries 53. Fusing the multiply into the fp64 add is
// therefore bit-identical to separate __dmul_rn/__dadd_rn here, not a
// numerical approximation.
__device__ __forceinline__ double fma_f32_pair_f64(float a, float b, double acc) {
    return __fma_rn(static_cast<double>(a), static_cast<double>(b), acc);
}

__device__ __forceinline__ void quantize32_emit(float xv, int lane, uint8_t* ob);

__global__ void copy_f32_kernel(const float* src, float* dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void broadcast3_f32_kernel(const float* src, float* dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = src[i];
    dst[i] = v;
    dst[i + n] = v;
    dst[i + 2*n] = v;
}

__global__ void copy_bytes_kernel(const uint8_t* src, uint8_t* dst, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void checksum_f32_kernel(const float* x, int64_t n, uint64_t* out) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = __float_as_uint(x[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint8_t>(u >> (8*b));
            h *= 1099511628211ull;
        }
    }
    *out = h;
}

__device__ __forceinline__ float fp16le_to_float(const uint8_t* p) {
    const uint16_t u = static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
    return ember::gguf::dev::fp16_bits_to_fp32(u);
}

__device__ __forceinline__ float embedding_q8_value(const uint8_t* rb, int64_t i) {
    const int64_t block = i / 32;
    const int lane = static_cast<int>(i % 32);
    const uint8_t* bp = rb + block * 34;
    const float d = fp16le_to_float(bp);
    const int q = static_cast<int>(static_cast<int8_t>(bp[2 + lane]));
    return d * static_cast<float>(q);
}

// Embedding-row dequant immediately followed by the one-column RMS norm. The
// reduction uses the same 256-thread block_sum shape as rms_norm_columns, and
// each dequantized element is produced by the same fp16-scale multiply.
__global__ void embedding_row_q8_rms_kernel(const uint8_t* weights, int64_t row_bytes,
                                            const int32_t* token_id, const float* norm_weight,
                                            float* out, int64_t n_embd, float eps) {
    __shared__ float red[32];
    const int64_t row = static_cast<int64_t>(*token_id);
    const uint8_t* rb = weights + row*row_bytes;
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float x = embedding_q8_value(rb, i);
        part += x*x;
    }
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    const float inv = 1.0f / sqrtf(sum/(float) n_embd + eps);
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float x = embedding_q8_value(rb, i);
        out[i] = (x*inv)*norm_weight[i];
    }
}

__global__ void dequant_embedding_row_q8_0_kernel(const uint8_t* weights, int64_t row_bytes,
                                                  const int32_t* token_id, float* out,
                                                  int64_t n_embd) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int64_t row = static_cast<int64_t>(*token_id);
    const uint8_t* rb = weights + row * row_bytes;
    const int64_t block = i / 32;
    const int lane = static_cast<int>(i % 32);
    const uint8_t* bp = rb + block * 34;
    const float d = fp16le_to_float(bp);
    const int q = static_cast<int>(static_cast<int8_t>(bp[2 + lane]));
    out[i] = d * static_cast<float>(q);
}

__global__ void dequant_embedding_row_q6_k_kernel(const uint8_t* weights, int64_t row_bytes,
                                                  const int32_t* token_id, float* out,
                                                  int64_t n_embd) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int64_t row = static_cast<int64_t>(*token_id);
    const uint8_t* rb = weights + row * row_bytes;
    const int64_t sb = i >> 8;
    const int idx = static_cast<int>(i & 255);
    const uint8_t* blk = rb + sb * 210;
    const int h = idx >> 7;
    const int r = idx & 127;
    const int l = r & 31;
    const int qg = r >> 5;
    const uint8_t ql_b = blk[h * 64 + (qg & 1) * 32 + l];
    const uint8_t qh_b = blk[128 + h * 32 + l];
    const int ql_n = (qg & 2) ? (ql_b >> 4) : (ql_b & 0xf);
    const int qh_2 = (qh_b >> (qg * 2)) & 3;
    const int q6 = (ql_n | (qh_2 << 4)) - 32;
    const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192)[h * 8 + qg * 2 + (l >> 4)];
    const float d = fp16le_to_float(blk + 208);
    out[i] = d * static_cast<float>(sc) * static_cast<float>(q6);
}

// Three-column rms-norm with per-column inputs and per-column norm weights.
// Per-column arithmetic is the same operation sequence as the glue
// rms_norm_columns kernel (block sum of squares, rsqrt scale, weight multiply),
// so column outputs are bitwise identical to three separate launches.
__global__ void rms_norm3_multiw_kernel(const float* x0, const float* x1, const float* x2,
                                        const float* w0, const float* w1, const float* w2,
                                        float* out, int64_t rows, float eps) {
    __shared__ float red[32];
    const int col = blockIdx.x;
    if (col >= 3) return;
    const float* xc = col == 0 ? x0 : (col == 1 ? x1 : x2);
    const float* w = col == 0 ? w0 : (col == 1 ? w1 : w2);
    float* oc = out + col * rows;
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
        part += xc[i] * xc[i];
    }
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    const float inv = 1.0f / sqrtf(sum / (float) rows + eps);
    for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
        oc[i] = (xc[i] * inv) * w[i];
    }
}


// Fast multi-block float4 RMS + q8_1 quantization (4 blocks per col across SMs).
constexpr int RMSQ_BLOCKS_PER_COL = 4;

__global__ void rms_quantize_q8_multi_kernel(
        const float* x0, const float* x1, const float* x2,
        const float* w0, const float* w1, const float* w2,
        float* norm_out, int64_t rows, int cols, float eps, uint8_t* out) {
    __shared__ float red[32];
    const int col = blockIdx.x / RMSQ_BLOCKS_PER_COL;
    const int sub = blockIdx.x % RMSQ_BLOCKS_PER_COL;
    const float* x = (col == 0 ? x0 : (col == 1 ? x1 : x2));
    const float* w = (col == 0 ? w0 : (col == 1 ? w1 : w2));
    const int64_t n4 = rows >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 xv = x4[i];
        part = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, part))));
    }
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    const float inv = rsqrtf(sum / static_cast<float>(rows) + eps);

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int nwarp = static_cast<int>(blockDim.x >> 5);
    const int64_t total_qblocks = rows >> 5;
    const int64_t qb_begin = (total_qblocks * sub) / RMSQ_BLOCKS_PER_COL;
    const int64_t qb_end = (total_qblocks * (sub + 1)) / RMSQ_BLOCKS_PER_COL;
    for (int64_t qb = qb_begin + wid; qb < qb_end; qb += nwarp) {
        const int64_t local = (qb << 5) + lane;
        const float normalized = x[local] * inv;
        const float xv = w ? normalized * w[local] : normalized;
        const int64_t logical = static_cast<int64_t>(col) * rows + local;
        if (norm_out) norm_out[logical] = xv;
        quantize32_emit(xv, lane, out + (logical >> 5) * 36);
    }
}

// tokens=rows=1 specialization of the glue convolution pair. Channel ownership
// makes the state update race-free: every past element read or written by this
// channel is private to the thread that computes the convolution for that channel.
__device__ __forceinline__ float conv1_x_at(const float* cur, const float* past,
                                            int64_t pos, int64_t channel,
                                            int64_t channels, int64_t n_conv) {
    const int64_t past_len = n_conv - 1;
    if (pos < past_len) return past[pos + channel*past_len];
    return cur[channel + (pos - past_len)*channels];
}

__global__ void conv_state_fused_pair_kernel(const float* cur0, float* past0,
                                             const float* weight0, const float* dynamic0, float* out0,
                                             const float* cur1, float* past1,
                                             const float* weight1, const float* dynamic1, float* out1,
                                             int64_t n_heads, int64_t channels, int64_t n_conv) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= 2*channels) return;
    const bool second = tid >= channels;
    const int64_t c = second ? tid - channels : tid;
    const float* cur = second ? cur1 : cur0;
    float* past = second ? past1 : past0;
    const float* weight = second ? weight1 : weight0;
    const float* dynamic = second ? dynamic1 : dynamic0;
    float* out = second ? out1 : out0;

    const int64_t past_len = n_conv - 1;
    float acc = 0.0f;
    for (int64_t k = 0; k < n_conv; ++k) {
        const float xv = conv1_x_at(cur, past, k, c, channels, n_conv);
        acc += xv*weight[k + c*n_conv];
    }
    if (dynamic) {
        const int64_t channels_per_head = channels/n_heads;
        const int64_t head = c/channels_per_head;
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            const int64_t pos = n_conv - 1 - lag;
            const float xv = conv1_x_at(cur, past, pos, c, channels, n_conv);
            const float tap = dynamic[lag + head*n_conv];
            acc += tap*xv;
        }
    }
    const float scale = 1.0f/sqrtf((float) ((dynamic ? 2 : 1)*n_conv + 1));
    out[c] = (cur[c] + acc)*scale;
    for (int64_t t = 0; t < past_len; ++t) {
        past[t + c*past_len] = conv1_x_at(cur, past, 1 + t, c, channels, n_conv);
    }
}

__global__ void rms_norm_dual_kernel(const float* x, float* xout,
                                     const float* m, float* mout,
                                     int64_t rows, int cols, float eps) {
    __shared__ float red[32];
    const int col = static_cast<int>(blockIdx.x);
    const bool second = col >= cols;
    const int local = second ? col - cols : col;
    const float* xc = (second ? m : x) + static_cast<int64_t>(local)*rows;
    float* oc = (second ? mout : xout) + static_cast<int64_t>(local)*rows;
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
        part += xc[i] * xc[i];
    }
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    const float inv = 1.0f / sqrtf(sum / (float) rows + eps);
    for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
        oc[i] = xc[i] * inv;
    }
}

__global__ void control_apply_kernel(const float* cur, const float* message,
                                     const float* gain, const float* forget,
                                     float* out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = tanhf(gain[i]);
    const float f = tanhf(forget[i]);
    const float retained = cur[i] - f * cur[i];
    const float injected = g * message[i];
    out[i] = retained + injected;
}

// Fast output-sliced vectorized mix_depth (FP32 float4, 4 slices across SMs).
constexpr int MIX_OUT_SLICES = 4;
constexpr int MIX_MAX_STATES = 8;

struct mix_args_local {
    const float* states[MIX_MAX_STATES];
};

__global__ void mix_depth_sliced_kernel(mix_args_local args, int n_states, const float* query,
                                        float* out, int64_t n_embd, int64_t n_queries) {
    __shared__ float inv_rms[MIX_MAX_STATES];
    __shared__ float scores[MIX_MAX_STATES];
    __shared__ float scales[MIX_MAX_STATES];
    __shared__ float square_parts[MIX_MAX_STATES*8];
    __shared__ float dot_parts[MIX_MAX_STATES*8];

    const int64_t row = blockIdx.x / MIX_OUT_SLICES;
    const int slice = static_cast<int>(blockIdx.x % MIX_OUT_SLICES);
    const int64_t qi = blockIdx.y;
    const float* qp = query + row*n_embd*n_queries + qi*n_embd;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int64_t n4 = n_embd >> 2;
    const float4* qp4 = reinterpret_cast<const float4*>(qp);

    const int warps_per_state = (n_warps / n_states) > 0 ? (n_warps / n_states) : 1;
    const int s = warp % n_states;
    const int segment = warp / n_states;
    if (segment < warps_per_state) {
        const float4* x4 = reinterpret_cast<const float4*>(args.states[s] + row*n_embd);
        const int64_t begin = (n4 * segment) / warps_per_state;
        const int64_t end = (n4 * (segment + 1)) / warps_per_state;
        float sq = 0.0f;
        float dt = 0.0f;
        for (int64_t i = begin + lane; i < end; i += 32) {
            const float4 xv = x4[i];
            const float4 qv = qp4[i];
            sq = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, sq))));
            dt = fmaf(xv.x, qv.x, fmaf(xv.y, qv.y, fmaf(xv.z, qv.z, fmaf(xv.w, qv.w, dt))));
        }
        sq = ember::ops::cuda::detail::warp_sum(sq);
        dt = ember::ops::cuda::detail::warp_sum(dt);
        if (lane == 0) {
            square_parts[s*8 + segment] = sq;
            dot_parts[s*8 + segment] = dt;
        }
    }
    __syncthreads();

    if (threadIdx.x < n_states) {
        float square_sum = square_parts[threadIdx.x*8];
        float dot = dot_parts[threadIdx.x*8];
        for (int part = 1; part < warps_per_state; ++part) {
            square_sum += square_parts[threadIdx.x*8 + part];
            dot += dot_parts[threadIdx.x*8 + part];
        }
        const float ir = rsqrtf(square_sum / static_cast<float>(n_embd) + 1e-6f);
        inv_rms[threadIdx.x] = ir;
        scores[threadIdx.x] = (dot * ir) * rsqrtf(static_cast<float>(n_embd));
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float mx = scores[0];
        for (int i = 1; i < n_states; ++i) mx = fmaxf(mx, scores[i]);
        float sum = 0.0f;
        float p[MIX_MAX_STATES];
        for (int i = 0; i < n_states; ++i) {
            p[i] = expf(scores[i] - mx);
            sum += p[i];
        }
        const float inv = 1.0f / sum;
        for (int i = 0; i < n_states; ++i) {
            scales[i] = (p[i] * inv) * inv_rms[i];
        }
    }
    __syncthreads();

    float4* op4 = reinterpret_cast<float4*>(out + row*n_embd*n_queries + qi*n_embd);
    const int64_t obegin = (n4 * slice) / MIX_OUT_SLICES;
    const int64_t oend = (n4 * (slice + 1)) / MIX_OUT_SLICES;
    for (int64_t i = obegin + threadIdx.x; i < oend; i += blockDim.x) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int st = 0; st < n_states; ++st) {
            const float sc = scales[st];
            const float4 xv = reinterpret_cast<const float4*>(args.states[st] + row*n_embd)[i];
            acc.x = fmaf(sc, xv.x, acc.x);
            acc.y = fmaf(sc, xv.y, acc.y);
            acc.z = fmaf(sc, xv.z, acc.z);
            acc.w = fmaf(sc, xv.w, acc.w);
        }
        op4[i] = acc;
    }
}

__global__ void conv_state_fused_kernel(const float* cur, float* past,
                                        const float* weight, const float* dynamic,
                                        int64_t n_heads, float* out,
                                        const float* residual, float* residual_out,
                                        int64_t channels, int64_t n_conv) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int64_t past_len = n_conv - 1;
    float acc = 0.0f;
    for (int64_t k = 0; k < n_conv; ++k) {
        const float xv = conv1_x_at(cur, past, k, c, channels, n_conv);
        acc += xv*weight[k + c*n_conv];
    }
    if (dynamic) {
        const int64_t channels_per_head = channels/n_heads;
        const int64_t head = c/channels_per_head;
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            const int64_t pos = n_conv - 1 - lag;
            const float xv = conv1_x_at(cur, past, pos, c, channels, n_conv);
            const float tap = dynamic[lag + head*n_conv];
            acc += tap*xv;
        }
    }
    const float scale = 1.0f/sqrtf((float) ((dynamic ? 2 : 1)*n_conv + 1));
    const float result = (cur[c] + acc)*scale;
    if (out) out[c] = result;
    if (residual && residual_out) residual_out[c] = residual[c] + result;
    for (int64_t t = 0; t < past_len; ++t) {
        past[t + c*past_len] = conv1_x_at(cur, past, 1 + t, c, channels, n_conv);
    }
}

// fp64 accumulation exactly as the host reference (src/ops/glue.cpp matvec_col_major),
// but parallel: one block per row, thread-strided partial sums, deterministic
// butterfly fp64 reduction. fp32xfp32 products are exact in fp64 and the fp64
// accumulation error is ~2^-52 relative, so the reduction order cannot change the
// fp32-rounded result except for inputs within a fp64-ulp of a fp32 rounding boundary.
__global__ void f32_matvec_kernel(const float* weights, const float* x, float* y,
                                  int64_t in, int64_t out) {
    __shared__ double red[32];
    const int64_t row = blockIdx.x;
    if (row >= out) return;
    const float* wr = weights + row * in;
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < in; i += blockDim.x) {
        acc = fma_f32_pair_f64(wr[i], x[i], acc);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    }
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int warp = static_cast<int>(threadIdx.x / 32);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        const int nwarps = static_cast<int>(blockDim.x / 32);
        double v = lane < nwarps ? red[lane] : 0.0;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        }
        if (lane == 0) y[row] = static_cast<float>(v);
    }
}

__global__ void append_kv_f32_kernel(const float* k, const float* v,
                                     float* k_state, float* v_state, int64_t* pos_state,
                                     const int64_t* pos_ctrl, int64_t kv_rows,
                                     int64_t capacity) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t pos = *pos_ctrl;
    const int64_t slot = pos % capacity;
    if (threadIdx.x == 0 && blockIdx.x == 0) pos_state[slot] = pos;
    if (i >= kv_rows) return;
    k_state[slot * kv_rows + i] = k[i];
    v_state[slot * kv_rows + i] = v[i];
}

__global__ void attention_bias_table_kernel(const float* rel_bias, const float* r,
                                            const float* sinks, float* table,
                                            int64_t n_rel, int32_t extent, int64_t n_head,
                                            const int64_t* pos_ctrl) {
    const int64_t cols = static_cast<int64_t>(extent) + 1;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= cols * n_head) return;
    const int64_t dcol = idx % cols;
    const int64_t h = idx / cols;
    const int64_t pos = *pos_ctrl;
    const int64_t limit = pos < static_cast<int64_t>(extent) ? pos : static_cast<int64_t>(extent);
    if (dcol > limit) return;
    float acc = 0.0f;
    if (dcol < extent) {
        const float* rb = rel_bias + dcol * n_rel;
        const float* rh = r + h * n_rel;
        int64_t i = 0;
        for (; i + 4 <= n_rel; i += 4) {
            const float4 b4 = *reinterpret_cast<const float4*>(rb + i);
            const float4 r4 = *reinterpret_cast<const float4*>(rh + i);
            acc = fmaf(b4.x, r4.x, fmaf(b4.y, r4.y, fmaf(b4.z, r4.z, fmaf(b4.w, r4.w, acc))));
        }
        for (; i < n_rel; ++i) {
            acc = fmaf(rb[i], rh[i], acc);
        }
    }
    table[dcol + h*cols] = acc - sinks[h];
}

// Fast 32-way Split-KV Fused-GQA FP8 online-softmax attention scan.
// Each block processes one KV head and all 6 query heads in its GQA group,
// reading K/V from global memory ONCE instead of 6x (6x less KV bandwidth!).
constexpr int ATTN_SPLITS = 32;
constexpr int ATTN_SPLIT_STRIDE = 132; // [0]=m, [1]=l, [4..131]=acc[128]

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float4 fp8x4_e4m3_to_f32(uint32_t packed) {
    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xFFFFu), __NV_E4M3);
    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Inline Q4_32 global KV record (72 bytes per 128-dim head = [64B nibbles][8B 4xFP16 scales]).
__device__ __forceinline__ float4 q4_32_to_f32(const uint8_t* hp, int lane) {
    const uint16_t nib4 = __ldg(reinterpret_cast<const uint16_t*>(hp) + lane);
    const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(hp + 64) + (lane >> 3))));
    return make_float4(
        static_cast<float>(static_cast<int>(nib4 & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((nib4 >> 4) & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((nib4 >> 8) & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((nib4 >> 12) & 0xFu) - 8) * sc);
}

__global__ void exact_attention_split_gqa6_kernel(const float* __restrict__ q,
                                                  const uint8_t* __restrict__ k_state,
                                                  const uint8_t* __restrict__ v_state,
                                                  const float* __restrict__ bias_table,
                                                  float* __restrict__ partials,
                                                  const int64_t* __restrict__ pos_ctrl,
                                                  bool swa, int64_t ring_capacity,
                                                  int64_t window, int32_t extent,
                                                  int64_t n_head_kv) {
    const int64_t kvh = blockIdx.x;
    const int sp = static_cast<int>(blockIdx.y);
    if (kvh >= n_head_kv) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5); // 0..5 = query head within GQA group
    const int64_t h = kvh * 6 + warp;
    const int64_t kv_rows = 128 * n_head_kv;
    const int64_t pos = *pos_ctrl;
    int64_t count = pos + 1;
    if (swa && count > window) count = window;
    const int64_t first = pos + 1 - count;
    const float scale = 0.08838834764831845f; // rsqrtf(128.0f)
    const float* bias_h = bias_table + h * (static_cast<int64_t>(extent) + 1);

    __shared__ uint32_t sm_k[6][32];
    __shared__ uint32_t sm_v[6][32];

    const float4 qv = reinterpret_cast<const float4*>(q + h * 128)[lane];
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float4 acc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int64_t j_start = (count * sp) / ATTN_SPLITS;
    const int64_t j_end = (count * (sp + 1)) / ATTN_SPLITS;

    for (int64_t j0 = j_start; j0 < j_end; j0 += 6) {
        const int ntile = (j_end - j0 < 6) ? static_cast<int>(j_end - j0) : 6;
        if (warp < ntile) {
            const int64_t cell_pos = first + j0 + warp;
            const int64_t slot = cell_pos % ring_capacity;
            const int64_t kv_off = slot * kv_rows + kvh * 128;
            sm_k[warp][lane] = reinterpret_cast<const uint32_t*>(k_state + kv_off)[lane];
            sm_v[warp][lane] = reinterpret_cast<const uint32_t*>(v_state + kv_off)[lane];
        }
        __syncthreads();

#pragma unroll
        for (int t = 0; t < 6; ++t) {
            if (t >= ntile) break;
            const float4 kv = fp8x4_e4m3_to_f32(sm_k[t][lane]);
            float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
            }
            const int64_t distance = pos - (first + j0 + t);
            const int32_t rel = (distance >= 0 && distance < extent) ? static_cast<int32_t>(distance) : extent;
            const float score = dot * scale + bias_h[rel];
            const float m_new = fmaxf(m_w, score);
            const float alpha = (m_w == -INFINITY) ? 0.0f : __expf(m_w - m_new);
            const float p = __expf(score - m_new);
            l_w = fmaf(l_w, alpha, p);
            const float4 vv = fp8x4_e4m3_to_f32(sm_v[t][lane]);
            acc_w.x = fmaf(acc_w.x, alpha, p * vv.x);
            acc_w.y = fmaf(acc_w.y, alpha, p * vv.y);
            acc_w.z = fmaf(acc_w.z, alpha, p * vv.z);
            acc_w.w = fmaf(acc_w.w, alpha, p * vv.w);
            m_w = m_new;
        }
        __syncthreads();
    }

    float* dst = partials + (h * ATTN_SPLITS + sp) * ATTN_SPLIT_STRIDE;
    if (lane == 0) {
        dst[0] = m_w;
        dst[1] = l_w;
    }
    reinterpret_cast<float4*>(dst + 4)[lane] = acc_w;
}

__global__ void exact_attention_split_kernel(const float* q, const uint8_t* k_state,
                                             const uint8_t* v_state, const float* bias_table,
                                             float* partials,
                                             const int64_t* pos_ctrl, bool swa,
                                             int64_t ring_capacity, int64_t window,
                                             int32_t extent, int64_t head_dim,
                                             int64_t n_head, int64_t n_head_kv) {
    const int64_t h = blockIdx.x;
    const int sp = static_cast<int>(blockIdx.y);
    if (h >= n_head) return;
    const int64_t group = n_head / n_head_kv;
    const int64_t kvh = h / group;
    const int64_t d = head_dim;
    const int64_t kv_rows = d * n_head_kv;
    const int64_t pos = *pos_ctrl;
    int64_t count = pos + 1;
    if (swa && count > window) count = window;
    const int64_t first = pos + 1 - count;
    const float scale = rsqrtf(static_cast<float>(d));
    const float* bias_h = bias_table + h * (static_cast<int64_t>(extent) + 1);

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int nwarps = static_cast<int>(blockDim.x >> 5); // 4 warps/split = 16 warps/head

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float4 sm_acc[4][32];

    const float4 qv = reinterpret_cast<const float4*>(q + h * 128)[lane];
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float4 acc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int64_t stride = static_cast<int64_t>(ATTN_SPLITS) * nwarps;
    for (int64_t j = static_cast<int64_t>(sp) * nwarps + warp; j < count; j += stride) {
        const int64_t cell_pos = first + j;
        const int64_t slot = cell_pos % ring_capacity;
        float4 kv, vv;
        if (!swa && d == 128) {
            const int64_t kv_off = slot * (n_head_kv * 72) + kvh * 72;
            kv = q4_32_to_f32(k_state + kv_off, lane);
            vv = q4_32_to_f32(v_state + kv_off, lane);
        } else {
            const int64_t kv_off = slot * kv_rows + kvh * 128;
            kv = fp8x4_e4m3_to_f32(reinterpret_cast<const uint32_t*>(k_state + kv_off)[lane]);
            vv = fp8x4_e4m3_to_f32(reinterpret_cast<const uint32_t*>(v_state + kv_off)[lane]);
        }
        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        }
        const int64_t distance = pos - cell_pos;
        const int32_t rel = (distance >= 0 && distance < extent) ? static_cast<int32_t>(distance) : extent;
        const float score = dot * scale + bias_h[rel];
        const float m_new = fmaxf(m_w, score);
        const float alpha = (m_w == -INFINITY) ? 0.0f : __expf(m_w - m_new);
        const float p = __expf(score - m_new);
        l_w = fmaf(l_w, alpha, p);
        acc_w.x = fmaf(acc_w.x, alpha, p * vv.x);
        acc_w.y = fmaf(acc_w.y, alpha, p * vv.y);
        acc_w.z = fmaf(acc_w.z, alpha, p * vv.z);
        acc_w.w = fmaf(acc_w.w, alpha, p * vv.w);
        m_w = m_new;
    }

    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    sm_acc[warp][lane] = acc_w;
    __syncthreads();

    if (warp == 0) {
        float bm = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) bm = fmaxf(bm, sm_m[w]);
        float bl = 0.0f;
        float4 bacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_m[w] > -INFINITY) {
                const float sc = __expf(sm_m[w] - bm);
                bl = fmaf(sm_l[w], sc, bl);
                const float4 a = sm_acc[w][lane];
                bacc.x = fmaf(a.x, sc, bacc.x);
                bacc.y = fmaf(a.y, sc, bacc.y);
                bacc.z = fmaf(a.z, sc, bacc.z);
                bacc.w = fmaf(a.w, sc, bacc.w);
            }
        }
        float* dst = partials + (h * ATTN_SPLITS + sp) * ATTN_SPLIT_STRIDE;
        if (lane == 0) {
            dst[0] = bm;
            dst[1] = bl;
        }
        reinterpret_cast<float4*>(dst + 4)[lane] = bacc;
    }
}

__global__ void exact_attention_merge_kernel(const float* partials, float* out,
                                             const float* gate, uint8_t* q8_out,
                                             int64_t n_head) {
    const int64_t h = blockIdx.x;
    if (h >= n_head) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    __shared__ float sm_out[128];

    if (warp == 0) {
        float gm = 0.0f; // implicit sink at score 0.0f
#pragma unroll
        for (int sp = 0; sp < ATTN_SPLITS; ++sp) {
            gm = fmaxf(gm, partials[(h * ATTN_SPLITS + sp) * ATTN_SPLIT_STRIDE]);
        }
        float gl = __expf(-gm);
        float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int sp = 0; sp < ATTN_SPLITS; ++sp) {
            const float* src = partials + (h * ATTN_SPLITS + sp) * ATTN_SPLIT_STRIDE;
            const float sm = src[0];
            if (sm > -INFINITY) {
                const float sc = __expf(sm - gm);
                gl = fmaf(src[1], sc, gl);
                const float4 a = reinterpret_cast<const float4*>(src + 4)[lane];
                gacc.x = fmaf(a.x, sc, gacc.x);
                gacc.y = fmaf(a.y, sc, gacc.y);
                gacc.z = fmaf(a.z, sc, gacc.z);
                gacc.w = fmaf(a.w, sc, gacc.w);
            }
        }
        const float inv_l = 1.0f / gl;
        gacc.x *= inv_l;
        gacc.y *= inv_l;
        gacc.z *= inv_l;
        gacc.w *= inv_l;
        reinterpret_cast<float4*>(out + h * 128)[lane] = gacc;
        reinterpret_cast<float4*>(sm_out)[lane] = gacc;
    }
    __syncthreads();

    if (gate != nullptr && q8_out != nullptr && threadIdx.x < 128) {
        const int64_t i = threadIdx.x;
        const int64_t gi = i + h * 128;
        const float xv = sm_out[i] * (1.0f / (1.0f + __expf(-gate[gi])));
        quantize32_emit(xv, lane, q8_out + (gi >> 5) * 36);
    }
}

// One-row attention conditioning. Blocks cover q heads, k heads, v heads, then r heads.
// tau follows the reference position-scale operation order and is read from device state.
__global__ void attention_conditioning_pos_kernel(
        const float* q, const float* k, const float* v, const float* r,
        const float* q_clip, const float* rel_clip,
        float* q_out, float* k_out, float* v_out, float* r_out,
        int64_t head_dim, int64_t n_head, int64_t n_head_kv, int64_t n_rel,
        float qk_threshold, float rel_threshold, float rms_eps,
        bool is_global, const int64_t* pos_ptr, float log_floor, float log_alpha,
        uint8_t* k_state, uint8_t* v_state, int64_t* pos_state, int64_t ring_capacity) {
    __shared__ float red[32];
    const int64_t cols = 2*n_head + 2*n_head_kv;
    const int64_t rem = blockIdx.x % cols;
    const int64_t q_len = head_dim*n_head;
    const int64_t kv_len = head_dim*n_head_kv;
    const int64_t r_len = n_rel*n_head;

    float tau = 1.0f;
    if (is_global) {
        float x = static_cast<float>(*pos_ptr);
        x = x*1.0f + 1.0f;
        x = x*(1.0f/log_floor);
        x = x < 1.0f ? 1.0f : x;
        x = logf(x);
        tau = x*log_alpha + 1.0f;
    }

    const float* x = nullptr;
    const float* scale = nullptr;
    float* out = nullptr;
    int64_t len = 0;
    float threshold = 0.0f;
    bool clip = true;
    bool apply_tau = false;

    if (rem < n_head) {
        const int64_t h = rem;
        x = q + h*head_dim;
        out = q_out + h*head_dim;
        scale = q_clip ? q_clip + h*head_dim : nullptr;
        len = head_dim;
        threshold = qk_threshold;
        apply_tau = is_global;
    } else if (rem < n_head + n_head_kv) {
        const int64_t h = rem - n_head;
        x = k + h*head_dim;
        out = k_out + h*head_dim;
        len = head_dim;
        threshold = qk_threshold;
    } else if (rem < n_head + 2*n_head_kv) {
        const int64_t h = rem - n_head - n_head_kv;
        x = v + h*head_dim;
        out = v_out + h*head_dim;
        len = head_dim;
        clip = false;
    } else {
        const int64_t h = rem - n_head - 2*n_head_kv;
        x = r + h*n_rel;
        out = r_out + h*n_rel;
        scale = rel_clip ? rel_clip + h*n_rel : nullptr;
        len = n_rel;
        threshold = rel_threshold;
        apply_tau = is_global;
    }

    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
        const float y = scale ? x[i]*scale[i] : x[i];
        part += y*y;
    }
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    if (clip) {
        const float inv = 1.0f / fmaxf(sqrtf(sum), threshold);
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
            float y = scale ? x[i]*scale[i] : x[i];
            y = y*inv;
            y = y*threshold;
            if (apply_tau) y = y*tau;
            out[i] = y;
        }
    } else {
        const float inv = 1.0f / sqrtf(sum/(float)len + rms_eps);
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) out[i] = x[i]*inv;
    }

    if (k_state != nullptr && rem >= n_head && rem < n_head + 2*n_head_kv) {
        const bool is_v = rem >= n_head + n_head_kv;
        const int64_t hh = is_v ? rem - n_head - n_head_kv : rem - n_head;
        const int64_t pos = *pos_ptr;
        const int64_t slot = pos % ring_capacity;
        const int64_t rows = head_dim*n_head_kv;
        uint8_t* state = is_v ? v_state : k_state;
        if (is_global && head_dim == 128) {
            uint8_t* hp = state + slot * (n_head_kv * 72) + hh * 72;
            const float val = out[threadIdx.x];
            float amax = fabsf(val);
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 1.0f;
            const float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int q = __float2int_rn(val * inv_sc);
            q = (q < -7) ? -7 : ((q > 7) ? 7 : q);
            const uint32_t u = static_cast<uint32_t>(q + 8);
            const uint32_t u_hi = __shfl_xor_sync(0xFFFFFFFFu, u, 1);
            const int g32 = static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x & 31);
            if ((lane & 1) == 0) hp[g32 * 16 + (lane >> 1)] = static_cast<uint8_t>(u | (u_hi << 4));
            if (lane == 0) reinterpret_cast<uint16_t*>(hp + 64)[g32] = __half_as_ushort(__float2half(sc));
        } else {
            for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
                state[slot*rows + hh*head_dim + i] = f32_to_fp8_e4m3(out[i]);
            }
        }
        if (!is_v && hh == 0 && threadIdx.x == 0) pos_state[slot] = pos;
    }
}


// Fused expert weighted sum + causal convolution state update + residual add.
// The weighted sum uses the same ascending expert order as weighted_expert_sum;
// the convolution then uses that value as the one current-row element and keeps
// the exact conv_state_fused operation order. The intermediate ffn output is
// internal scratch in the unfused chain, so it does not need a memory round trip.
// Keep this reduction out-of-line so the compiler cannot use the downstream
// convolution consumer to change the contraction/rounding choices made in the
// standalone weighted_expert_sum kernel whose bits must be preserved.
__device__ __noinline__ float expert_weighted_sum_exact_order(
        const float* experts, const float* expert_weights, int k,
        int64_t channels, int64_t c) {
    float sum = experts[c]*expert_weights[0];
    for (int e = 1; e < k; ++e) {
        sum = sum + experts[static_cast<int64_t>(e)*channels + c]*expert_weights[e];
    }
    return sum;
}

__global__ void expert_sum_conv_state_fused_kernel(
        const float* experts, const float* expert_weights, int k,
        float* past, const float* weight, const float* residual, float* residual_out,
        int64_t channels, int64_t n_conv) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float curv = __fmul_rn(experts[c], expert_weights[0]);
    for (int e = 1; e < k; ++e) {
        curv = __fmaf_rn(experts[static_cast<int64_t>(e)*channels + c], expert_weights[e], curv);
    }

    const int64_t past_len = n_conv - 1;
    float acc = 0.0f;
    for (int64_t t = 0; t < n_conv; ++t) {
        const float xv = t < past_len ? past[t + c*past_len] : curv;
        acc = __fmaf_rn(xv, weight[t + c*n_conv], acc);
    }
    const float scale = 1.0f/sqrtf((float) (n_conv + 1));
    // In the unfused conv kernel the result is a named value that may be
    // stored through `out`, so the compiler must round this multiply before
    // the residual add. This kernel has no independent conv-out store; an
    // explicit rn multiply prevents contraction of result+residual into FMA.
    const float result = __fmul_rn(curv + acc, scale);
    residual_out[c] = residual[c] + result;
    for (int64_t t = 0; t < past_len; ++t) {
        past[t + c*past_len] = (1 + t) < past_len ? past[(1 + t) + c*past_len] : curv;
    }
}

__global__ void situ_batched_kernel(const float* gate_up, float* act, int64_t n_ff,
                                    float beta, float lb) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = n_ff * static_cast<int64_t>(gridDim.y);
    if (idx >= n_ff) return;
    (void)total;
    const int slot = blockIdx.y;
    const float gate = gate_up[slot*2*n_ff + idx];
    const float up = gate_up[slot*2*n_ff + n_ff + idx];
    float a = tanhf(gate * (1.0f/beta));
    a = a * beta;
    a = a * (1.0f/(1.0f + expf(-gate)));
    float u = up;
    if (lb > 0.0f) {
        u = tanhf(u * (1.0f/lb));
        u = u * lb;
    }
    act[slot*n_ff + idx] = a * u;
}

// Emit one q8_1 block for the per-lane producer value xv. This is the exact
// arithmetic and byte order of quantize_q8_1_kernel; only the source of xv differs.
__device__ __forceinline__ void quantize32_emit(float xv, int lane, uint8_t* ob) {
    float amax = fabsf(xv);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int)roundf(xv / d);
    ob[4 + lane] = (uint8_t)(int8_t)q;
    int sum = q;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
    }
    if (lane == 0) {
        const __half hd = __float2half_rn(d);
        const __half hs = __float2half_rn(d * (float)sum);
        const uint16_t ud = *reinterpret_cast<const uint16_t*>(&hd);
        const uint16_t us = *reinterpret_cast<const uint16_t*>(&hs);
        ob[0] = (uint8_t)(ud & 0xFF); ob[1] = (uint8_t)(ud >> 8);
        ob[2] = (uint8_t)(us & 0xFF); ob[3] = (uint8_t)(us >> 8);
    }
}

__global__ void sigmoid_gate_mul_quantize_q8_kernel(const float* a, const float* gate_logits,
                                                    int64_t n, uint8_t* out) {
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    const int lane = (int)(threadIdx.x % 32);
    const int64_t nblocks = n / 32;
    if (warp >= nblocks) return;
    const int64_t i = (int64_t)warp*32 + lane;
    const float xv = a[i]*(1.0f/(1.0f + expf(-gate_logits[i])));
    quantize32_emit(xv, lane, out + (int64_t)warp*36);
}

__global__ void situ_quantize_q8_batched_kernel(const float* gate_up, int64_t n_ff,
                                                int slots, float beta, float lb,
                                                uint8_t* out) {
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    const int lane = (int)(threadIdx.x % 32);
    const int64_t total = n_ff * slots;
    const int64_t nblocks = total / 32;
    if (warp >= nblocks) return;
    const int64_t flat = (int64_t)warp*32 + lane;
    const int slot = (int)(flat / n_ff);
    const int64_t idx = flat - (int64_t)slot*n_ff;
    const float gate = gate_up[slot*2*n_ff + idx];
    const float up = gate_up[slot*2*n_ff + n_ff + idx];
    float av = tanhf(gate * (1.0f/beta));
    av = av * beta;
    av = av * (1.0f/(1.0f + expf(-gate)));
    float u = up;
    if (lb > 0.0f) {
        u = tanhf(u * (1.0f/lb));
        u = u * lb;
    }
    quantize32_emit(av * u, lane, out + (int64_t)warp*36);
}

// Inkling router shape is 128 experts, so after the shared probability fill a
// single warp can hold the whole selection array in four lane-strided slices.
// Selection is a comparison-only maximum with a strict lower-id tie break;
// changing reduction shape therefore cannot change the selected order. The
// sigmoid/add operations and the final ascending-slot normalization are the
// same operations as router_sigmoid_topk_kernel.
__global__ void router_sigmoid_topk_warp_kernel(const float* logits,
                                                const float* selection_bias,
                                                int64_t n_expert, int topk,
                                                float norm_eps, float weight_scale,
                                                int32_t* ids, float* weights) {
    __shared__ float probs[128];
    __shared__ float selection[128];
    __shared__ float selected_probs[16];
    const float* lp = logits;
    for (int64_t e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const float p = 1.0f/(1.0f + expf(-lp[e]));
        probs[e] = p;
        selection[e] = p + (selection_bias ? selection_bias[e] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int lane = static_cast<int>(threadIdx.x);

    for (int slot = 0; slot < topk; ++slot) {
        float best = -INFINITY;
        int best_id = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t e = lane + 32*j;
            if (e < n_expert) {
                const float v = selection[e];
                if (v > best || (v == best && (int)e < best_id)) {
                    best = v;
                    best_id = (int)e;
                }
            }
        }
        ember::ops::cuda::detail::warp_max_index(best, best_id);
        if (lane == 0) {
            ids[slot] = best_id;
            selected_probs[slot] = probs[best_id];
            selection[best_id] = -INFINITY;
        }
        __syncwarp();
    }

    if (lane == 0) {
        float sum = 0.0f;
        for (int slot = 0; slot < topk; ++slot) {
            sum += selected_probs[slot];
        }
        const float denom = sum + norm_eps;
        for (int slot = 0; slot < topk; ++slot) {
            weights[slot] = selected_probs[slot]/denom*weight_scale;
        }
    }
}

// Fast FP32 high-occupancy (128 blocks x 256 threads) fused router with register top-k.
__global__ void router_matvec_sigmoid_topk_fused_kernel(
        const float* weights, const float* x, const float* norm_weight, float rms_eps,
        const float* selection_bias,
        float* logits, int64_t in, int64_t out, int topk,
        float norm_eps, float weight_scale, int32_t* ids, float* weights_out,
        uint8_t* q8_x, uint32_t* completion) {
    __shared__ float red[8];
    __shared__ float rms_red[8];
    __shared__ uint32_t last_block;
    const int64_t row = blockIdx.x;
    if (row >= out) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int nwarps = static_cast<int>(blockDim.x >> 5);
    const int64_t in4 = in >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float inv_rms = 1.0f;
    if (norm_weight != nullptr) {
        float part = 0.0f;
        for (int64_t i = threadIdx.x; i < in4; i += blockDim.x) {
            const float4 xv = x4[i];
            part = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, part))));
        }
        part = ember::ops::cuda::detail::warp_sum(part);
        if (lane == 0) rms_red[warp] = part;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nwarps) ? rms_red[lane] : 0.0f;
            v = ember::ops::cuda::detail::warp_sum(v);
            if (lane == 0) rms_red[0] = rsqrtf(v / static_cast<float>(in) + rms_eps);
        }
        __syncthreads();
        inv_rms = rms_red[0];
    }

    const float4* wr4 = reinterpret_cast<const float4*>(weights + row * in);
    const float4* nw4 = norm_weight ? reinterpret_cast<const float4*>(norm_weight) : nullptr;
    float acc = 0.0f;
    if (nw4) {
        for (int64_t i = threadIdx.x; i < in4; i += blockDim.x) {
            const float4 wv = wr4[i];
            const float4 xv = x4[i];
            const float4 nv = nw4[i];
            acc = fmaf(wv.x, (xv.x * inv_rms) * nv.x,
                  fmaf(wv.y, (xv.y * inv_rms) * nv.y,
                  fmaf(wv.z, (xv.z * inv_rms) * nv.z,
                  fmaf(wv.w, (xv.w * inv_rms) * nv.w, acc))));
        }
    } else {
        for (int64_t i = threadIdx.x; i < in4; i += blockDim.x) {
            const float4 wv = wr4[i];
            const float4 xv = x4[i];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
    }
    acc = ember::ops::cuda::detail::warp_sum(acc);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? red[lane] : 0.0f;
        v = ember::ops::cuda::detail::warp_sum(v);
        if (lane == 0) logits[row] = v;
    }
    if (q8_x && warp == 1 && row < (in >> 5)) {
        const int64_t qi = row * 32 + lane;
        const float qxv = norm_weight ? (x[qi] * inv_rms) * norm_weight[qi] : x[qi];
        quantize32_emit(qxv, lane, q8_x + row * 36);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const uint32_t ticket = atomicInc(completion, static_cast<uint32_t>(out - 1));
        last_block = (ticket == static_cast<uint32_t>(out - 1));
    }
    __syncthreads();
    if (!last_block) return;

    if (threadIdx.x >= 32) return;
    float my_prob[4];
    float my_sel[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        if (e < out) {
            const float p = 1.0f / (1.0f + __expf(-logits[e]));
            my_prob[j] = p;
            my_sel[j] = p + (selection_bias ? selection_bias[e] : 0.0f);
        } else {
            my_prob[j] = 0.0f;
            my_sel[j] = -INFINITY;
        }
    }
    float sel_probs[16];
    for (int slot = 0; slot < topk; ++slot) {
        float best = -INFINITY;
        int best_id = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = lane + 32 * j;
            if (my_sel[j] > best || (my_sel[j] == best && e < best_id)) {
                best = my_sel[j];
                best_id = e;
            }
        }
        ember::ops::cuda::detail::warp_max_index(best, best_id);
        float winner_prob = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (lane + 32 * j == best_id) {
                winner_prob = my_prob[j];
                my_sel[j] = -INFINITY;
            }
        }
        winner_prob = ember::ops::cuda::detail::warp_sum(winner_prob);
        if (lane == 0) {
            ids[slot] = best_id;
            sel_probs[slot] = winner_prob;
        }
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int slot = 0; slot < topk; ++slot) sum += sel_probs[slot];
        const float scale = weight_scale / (sum + norm_eps);
        for (int slot = 0; slot < topk; ++slot) weights_out[slot] = sel_probs[slot] * scale;
    }
}

__global__ void increment_position_kernel(int64_t* pos) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *pos += 1;
}

// shape_output_logits immediately followed by argmax_low_index. The logistic
// transform uses the same three fp32 operations per element, and the scan uses
// the same 1024-thread strided order and low-index tie semantics. The position
// update is independent in the unfused stream chain, so performing it in the
// final thread is exact and removes two serial graph nodes.
__global__ void shape_argmax_increment_kernel(const float* padded, float* logits_out, int32_t* out, int64_t n,
                                              float cap, int64_t* pos) {
    __shared__ float shared_values[32];
    __shared__ int shared_indices[32];
    float best = -INFINITY;
    int best_index = 0x7fffffff;
    if (threadIdx.x < n) {
        float x = padded[threadIdx.x]*(1.0f/cap);
        x = tanhf(x);
        best = x*cap;
        logits_out[threadIdx.x] = best;
        best_index = static_cast<int>(threadIdx.x);
    }
    for (int64_t i = threadIdx.x + blockDim.x; i < n; i += blockDim.x) {
        float x = padded[i]*(1.0f/cap);
        x = tanhf(x);
        const float v = x*cap;
        logits_out[i] = v;
        if (v > best) {
            best = v;
            best_index = static_cast<int>(i);
        }
    }
    ember::ops::cuda::detail::block_max_index(best, best_index, shared_values, shared_indices);
    if (threadIdx.x == 0) {
        out[blockIdx.x] = best_index;
        *pos += 1;
    }
}

// Batched two-source q8_1 activation quantization for controller branches.
// Logical input per branch is the concatenation [xnorm(branch) ; mnorm(branch)],
// each half rows long. Quantization is independent per 32-element block and the
// half split is block-aligned (rows is a multiple of 32), so output bytes are
// bitwise identical to quantizing each contiguous concatenation separately.
// One warp per 32-element block, same arithmetic as quantize_q8_1_kernel.
__global__ void quantize_q8_1_pairs_kernel(const float* __restrict__ xn, const float* __restrict__ mn,
                                           int64_t rows, int nbranch, uint8_t* __restrict__ out) {
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    const int lane = (int)(threadIdx.x % 32);
    const int64_t half_blocks = rows / 32;
    const int64_t branch_blocks = 2 * half_blocks;
    if (warp >= nbranch * branch_blocks) return;
    const int64_t branch = warp / branch_blocks;
    const int64_t r = warp % branch_blocks;
    const float* src;
    if (r < half_blocks) src = xn + branch * rows + r * 32;
    else src = mn + branch * rows + (r - half_blocks) * 32;

    const float xv = src[lane];
    float amax = fabsf(xv);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int)roundf(xv / d);
    uint8_t* ob = out + (int64_t)warp*36;
    ob[4 + lane] = (uint8_t)(int8_t)q;
    int sum = q;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
    }
    if (lane == 0) {
        const __half hd = __float2half_rn(d);
        const __half hs = __float2half_rn(d * (float)sum);
        const uint16_t ud = *reinterpret_cast<const uint16_t*>(&hd);
        const uint16_t us = *reinterpret_cast<const uint16_t*>(&hs);
        ob[0] = (uint8_t)(ud & 0xFF); ob[1] = (uint8_t)(ud >> 8);
        ob[2] = (uint8_t)(us & 0xFF); ob[3] = (uint8_t)(us >> 8);
    }
}

// E48: fused controller dual-RMS + q8_1 pair quantization. The rms phase copies
// rms_norm_dual_kernel exactly (same thread count, same block_sum tree, same
// per-element scaling), so inv and every normed value are bitwise identical.
// The quantization phase copies the per-group arithmetic of
// quantize_q8_1_pairs_kernel exactly, reading the normed values straight from
// the input with the identical expression xc[i]*inv. amax is an exact max
// reduction and the tail sum is integer, so group scheduling across warps is
// bitwise irrelevant; the group-to-output byte mapping is identical. The fp32
// normed outputs are dead in production and are not written. Saves one kernel
// launch per controller batch (48 per token).
__global__ void rms_norm_dual_quantize_pairs_kernel(const float* x, const float* m,
                                                    int64_t rows, int cols, float eps,
                                                    uint8_t* out) {
    __shared__ float red[32];
    const int col = static_cast<int>(blockIdx.x);
    const bool second = col >= cols;
    const int local = second ? col - cols : col;
    const float* xc = (second ? m : x) + static_cast<int64_t>(local)*rows;
    const int64_t n4 = rows >> 2;
    const float4* xc4 = reinterpret_cast<const float4*>(xc);
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 xv = xc4[i];
        part = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, part))));
    }
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    const float inv = rsqrtf(sum / static_cast<float>(rows) + eps);

    const int64_t half_blocks = rows / 32;
    const int64_t branch_blocks = 2 * half_blocks;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const int nwarp = static_cast<int>(blockDim.x >> 5);
    for (int64_t g = wid; g < half_blocks; g += nwarp) {
        const int64_t warp_index = static_cast<int64_t>(local)*branch_blocks
                                   + (second ? half_blocks + g : g);
        const float xv = xc[g*32 + lane] * inv;
        float amax = fabsf(xv);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
        }
        const float d = amax / 127.0f;
        const int q = amax == 0.0f ? 0 : (int)roundf(xv / d);
        uint8_t* ob = out + warp_index*36;
        ob[4 + lane] = (uint8_t)(int8_t)q;
        int qsum = q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, mask);
        }
        if (lane == 0) {
            const __half hd = __float2half_rn(d);
            const __half hs = __float2half_rn(d * (float)qsum);
            const uint16_t ud = *reinterpret_cast<const uint16_t*>(&hd);
            const uint16_t us = *reinterpret_cast<const uint16_t*>(&hs);
            ob[0] = (uint8_t)(ud & 0xFF); ob[1] = (uint8_t)(ud >> 8);
            ob[2] = (uint8_t)(us & 0xFF); ob[3] = (uint8_t)(us >> 8);
        }
    }
}

// butterfly fp32 warp reduction, deterministic order masks 16..1
__device__ __forceinline__ float warp_reduce_f32(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Fused multi-segment Q8_0 GEMV. One launch covers several independent
// projections that share the same input length K (q/k/v/rel/sink/gate and the
// controller gates). Every row is computed with the exact per-row arithmetic of
// the E15 prototype kernel (lane-strided ascending units, pinned fp32 scale
// application, butterfly fp32 reduction), so row outputs are bitwise identical
// to the unfused launches; only launch geometry and staging change.
//
// Host contract: every segment's row count is a multiple of FUSE_RPB, so a
// block never straddles two segments and the staged weight span is contiguous
// within one segment. Rows are mapped to segments by a uniform linear scan.
constexpr int FUSE_RPB = 8;
constexpr int FUSE_MAX_SEGS = 10;

struct q8fuse_params {
    const uint8_t* wbase[FUSE_MAX_SEGS];
    const uint8_t* act[FUSE_MAX_SEGS];
    float* out[FUSE_MAX_SEGS];
    int rows[FUSE_MAX_SEGS];
    int row0[FUSE_MAX_SEGS];
    int nsegs;
    int64_t row_bytes;
    int64_t K;
};

__device__ __forceinline__ void stage_coop_u32(uint8_t* dst, const uint8_t* src, int64_t bytes) {
    // cooperative contiguous copy into shared memory with aligned u32 accesses;
    // both endpoints are 4-aligned and the byte count is a multiple of 4 in the
    // uses below (row_bytes and activation block bytes are multiples of 34/36
    // with K a multiple of 32, so spans are even; head/tail bytes handled singly).
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const uintptr_t head = reinterpret_cast<uintptr_t>(src) & 3u;
    int64_t start = 0;
    if (head) {
        start = 4 - static_cast<int64_t>(head);
        for (int64_t t = tid; t < start && t < bytes; t += nt) dst[t] = src[t];
    }
    const int64_t aligned = bytes - start;
    const int64_t nwords = aligned >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src + start);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst + start);
    int64_t i = tid;
    for (; i + 3*nt < nwords; i += 4*nt) {
        const uint32_t a = src32[i];
        const uint32_t b = src32[i + nt];
        const uint32_t c = src32[i + 2*nt];
        const uint32_t d = src32[i + 3*nt];
        dst32[i] = a; dst32[i + nt] = b; dst32[i + 2*nt] = c; dst32[i + 3*nt] = d;
    }
    for (; i < nwords; i += nt) dst32[i] = src32[i];
    for (int64_t t = start + (nwords << 2) + tid; t < bytes; t += nt) dst[t] = src[t];
}

// Same cooperative staging but with evict-first (streaming) loads: used for weight
// spans, which are read exactly once per token and should not displace activation
// or KV data in L2. Pure load-policy hint; the bytes copied are identical.
__device__ __forceinline__ void stage_coop_u32_stream(uint8_t* dst, const uint8_t* src, int64_t bytes) {
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const uintptr_t head = reinterpret_cast<uintptr_t>(src) & 3u;
    int64_t start = 0;
    if (head) {
        start = 4 - static_cast<int64_t>(head);
        for (int64_t t = tid; t < start && t < bytes; t += nt) dst[t] = src[t];
    }
    const int64_t aligned = bytes - start;
    const int64_t nwords = aligned >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src + start);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst + start);
    int64_t i = tid;
    for (; i + 3*nt < nwords; i += 4*nt) {
        const uint32_t a = __ldcs(src32 + i);
        const uint32_t b = __ldcs(src32 + i + nt);
        const uint32_t c = __ldcs(src32 + i + 2*nt);
        const uint32_t d = __ldcs(src32 + i + 3*nt);
        dst32[i] = a; dst32[i + nt] = b; dst32[i + 2*nt] = c; dst32[i + 3*nt] = d;
    }
    for (; i < nwords; i += nt) dst32[i] = __ldcs(src32 + i);
    for (int64_t t = start + (nwords << 2) + tid; t < bytes; t += nt) dst[t] = src[t];
}

__global__ void gemv_q8_0_fused_kernel(const q8fuse_params p) {
    extern __shared__ uint8_t sh[];
    const int64_t grow0 = static_cast<int64_t>(blockIdx.x) * FUSE_RPB;
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int64_t act_bytes = (p.K/32) * 36;

    int seg = 0;
    while (seg + 1 < p.nsegs && grow0 >= static_cast<int64_t>(p.row0[seg+1])) ++seg;
    const int64_t local0 = grow0 - static_cast<int64_t>(p.row0[seg]);
    const int64_t rows_total = p.rows[seg];
    int64_t rows_here = rows_total - local0 < FUSE_RPB ? rows_total - local0 : FUSE_RPB;
    if (rows_here < 0) rows_here = 0;
    const int64_t span = rows_here * p.row_bytes;
    uint8_t* sh_w = sh;
    uint8_t* sh_a = sh + FUSE_RPB * p.row_bytes;
    stage_coop_u32_stream(sh_w, p.wbase[seg] + local0 * p.row_bytes, span);
    stage_coop_u32(sh_a, p.act[seg], act_bytes);
    __syncthreads();

    const int64_t myrow = local0 + warp;
    if (warp >= rows_here || myrow >= rows_total) return;
    const uint8_t* rowp = sh_w + warp * p.row_bytes;
    const uint8_t* actp = sh_a;
    const int units = static_cast<int>(p.K/32);
    float acc = 0.0f;
    for (int u = lane; u < units; u += 32) {
        acc += ember::gguf::dev::dot_q8_0_block_sh(rowp + u*34, actp + u*36);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) p.out[seg][myrow] = acc;
}

// Dynamic expert grouped GEMVs. Structure follows the E15 staging contract but
// selects the row base through device-resident router output.
constexpr int ROWS_PER_BLOCK = 4;

__global__ void gemv_iq3_s_selected_kernel(
        const uint8_t* weights, int64_t row_bytes, int64_t rows_per_expert,
        const int32_t* expert_ids, const uint8_t* aq8, int64_t K, float* out) {
    extern __shared__ uint8_t sh[];
    const int slot = blockIdx.y;
    const int expert = expert_ids[slot];
    const uint8_t* expert_base = weights + static_cast<int64_t>(expert) * rows_per_expert * row_bytes;
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK;
    const int64_t myrow = row0 + threadIdx.x / 32;
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int64_t act_bytes = (K/32) * 36;

    int64_t rows_here = rows_per_expert - row0 < ROWS_PER_BLOCK ? rows_per_expert - row0 : ROWS_PER_BLOCK;
    if (rows_here < 0) rows_here = 0;
    const int64_t span = rows_here * row_bytes;
    uint8_t* sh_w = sh;
    uint8_t* sh_a = sh + ROWS_PER_BLOCK * row_bytes;
    uint32_t* grid_sh = reinterpret_cast<uint32_t*>(sh_a + ((act_bytes + 3) & ~3));
    const int padw = ember::gguf::dev::stage_bytes(sh_w, expert_base + row0*row_bytes, span);
    const int pada = ember::gguf::dev::stage_bytes(sh_a, aq8, act_bytes);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) grid_sh[i] = iq3s_grid_ct[i];
    __syncthreads();
    if (warp >= rows_here || myrow >= rows_per_expert) return;

    const uint8_t* rowp = sh_w + padw + warp*row_bytes;
    const uint8_t* actp = sh_a + pada;
    const int groups = static_cast<int>(K/32);
    float acc = 0.0f;
    for (int u = lane; u < groups; u += 32) {
        const int sb = u / 8;
        const int g = u % 8;
        acc += ember::gguf::dev::dot_iq3_s_group_sh(rowp + sb*110, g, actp + u*36, grid_sh);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) out[slot*rows_per_expert + myrow] = acc;
}

__global__ void gemv_iq4_nl_selected_kernel(
        const uint8_t* weights, int64_t row_bytes, int64_t rows_per_expert,
        const int32_t* expert_ids, const uint8_t* aq8, int64_t K, float* out) {
    extern __shared__ uint8_t sh[];
    const int slot = blockIdx.y;
    const int expert = expert_ids[slot];
    const uint8_t* expert_base = weights + static_cast<int64_t>(expert) * rows_per_expert * row_bytes;
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK;
    const int64_t myrow = row0 + threadIdx.x / 32;
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int warp = static_cast<int>(threadIdx.x / 32);
    const int64_t act_bytes = (K/32) * 36;

    int64_t rows_here = rows_per_expert - row0 < ROWS_PER_BLOCK ? rows_per_expert - row0 : ROWS_PER_BLOCK;
    if (rows_here < 0) rows_here = 0;
    const int64_t span = rows_here * row_bytes;
    uint8_t* sh_w = sh;
    uint8_t* sh_a = sh + ROWS_PER_BLOCK * row_bytes;
    const int padw = ember::gguf::dev::stage_bytes(sh_w, expert_base + row0*row_bytes, span);
    const int pada = ember::gguf::dev::stage_bytes(sh_a, aq8 + slot*act_bytes, act_bytes);
    __syncthreads();
    if (warp >= rows_here || myrow >= rows_per_expert) return;

    constexpr ember::gguf::dev::iq4nl_lut lut = ember::gguf::dev::make_iq4nl_lut();
    const uint8_t* rowp = sh_w + padw + warp*row_bytes;
    const uint8_t* actp = sh_a + pada;
    const int units = static_cast<int>(K/32);
    float acc = 0.0f;
    for (int u = lane; u < units; u += 32) {
        acc += ember::gguf::dev::dot_iq4_nl_block_sh(rowp + u*18, actp + u*36, lut);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) out[slot*rows_per_expert + myrow] = acc;
}


// ---------------------------------------------------------------------------
// E29-composed direct-global persistent grouped iq3_s GEMV (R=1 grid replica).
// Per-row integer arithmetic and fp32 reduction order are bitwise identical to
// gemv_iq3_s_selected_kernel: same lane-strided superblock-group assignment, same
// dp4a chain order, same sign-spread integer injection, same pinned scale
// application, same xor-butterfly fp32 reduction. Only the weight bytes' load
// path changes (direct global ldg instead of shared staging) and the grid table
// is initialized once per persistent block instead of once per four-row block.
// Composed from kernels/gemv2/cuda/gemv2_iq3.cu (E29 lane), whose per-row decode
// was validated 348/348 rows bitwise against the host emulation of this exact
// reduction order (bench/gemv2/results/conf_finalkernels.json); measured 587.3
// GB/s vs 366.7 GB/s staged on the realistic grouped MoE shape (E29 report).
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ldg32_even_local(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if ((a & 3u) == 0) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    const uint32_t lo = *reinterpret_cast<const uint16_t*>(p);
    const uint32_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
    return lo | (hi << 16);
}

using ember::gguf::e22::rd32_shf;
using ember::gguf::e22::fp16b_to_fp32;
using ember::gguf::e22::scaled_contrib;

__device__ __forceinline__ float iq3s_row_dot_direct(const uint8_t* roww,
                                                     const uint32_t* sh_a, const uint32_t* grid_sh,
                                                     int64_t K, int lane) {
    const int groups = static_cast<int>(K/32);
    float acc = 0.0f;
    for (int u = lane; u < groups; u += 32) {
        const int sb = u / 8;
        const int g = u % 8;
        const uint8_t* sbp = roww + sb*110;
        const uint32_t aoff = static_cast<uint32_t>(u*36);
        const uint32_t qhb = static_cast<uint32_t>(sbp[66 + g]);
        const uint32_t qs01 = ldg32_even_local(sbp + 2 + g*8);
        const uint32_t qs23 = ldg32_even_local(sbp + 6 + g*8);
        const uint32_t signw = ldg32_even_local(sbp + 74 + g*4);
        int32_t gsum = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t signbyte = (signw >> (8*l)) & 0xFFu;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int e = 2*l + half;
                const uint32_t qsbyte = (e < 4) ? (qs01 >> (8*e)) : (qs23 >> (8*(e-4)));
                const uint32_t idx = (qsbyte & 0xFFu) | (((qhb >> e) & 1u) << 8);
                const uint32_t signs4 = (signbyte >> (half*4)) & 0xFu;
                const uint32_t av = rd32_shf(sh_a, aoff + 4 + 4*e);
                const uint32_t grid = grid_sh[idx];
                const uint32_t t = (signs4 * 0x10204080u) & 0x80808080u;
                const uint32_t c = t >> 7;
                const uint32_t m = c * 0xFFu;
                const uint32_t signed_grid = (grid ^ m) + c;
                gsum = __dp4a((int)signed_grid, (int)av, gsum);
            }
        }
        const uint32_t nibbyte = static_cast<uint32_t>(sbp[106 + (g/2)]);
        const uint32_t nib = (g & 1) ? (nibbyte >> 4) : (nibbyte & 0x0F);
        const int ls = 1 + 2*(int)nib;
        const float dw = fp16b_to_fp32(static_cast<uint16_t>(ldg32_even_local(sbp) & 0xFFFFu));
        const float da = fp16b_to_fp32(static_cast<uint16_t>(rd32_shf(sh_a, aoff) & 0xFFFFu));
        acc += scaled_contrib(dw, da, gsum * ls);
    }
    return acc;
}

__global__ void gemv_iq3s_direct_grouped_kernel(
        const uint8_t* __restrict__ weights, int64_t row_bytes, int64_t rows_per_expert,
        const int32_t* __restrict__ expert_ids, int nslots,
        const uint8_t* __restrict__ aq8, int64_t K, float* __restrict__ out) {
    extern __shared__ uint8_t sh[];
    const int64_t act_bytes = (K/32)*36;
    uint32_t* grid_sh = reinterpret_cast<uint32_t*>(sh);
    uint8_t* sh_a8 = sh + 2048 + 16;
    uint32_t* sh_a = reinterpret_cast<uint32_t*>(sh_a8);
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    for (int i = tid; i < 512; i += nt) grid_sh[i] = iq3s_grid_ct[i];
    {
        const int64_t nwords = act_bytes >> 2;
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(aq8);
        for (int64_t i = tid; i < nwords; i += nt) sh_a[i] = src32[i];
        for (int64_t t = (nwords << 2) + tid; t < act_bytes; t += nt) sh_a8[t] = aq8[t];
    }
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int64_t wid = static_cast<int64_t>(blockIdx.x)*(blockDim.x/32) + warp;
    const int64_t nwarp = static_cast<int64_t>(gridDim.x)*(blockDim.x/32);
    const int64_t total_rows = rows_per_expert*nslots;
    const int64_t estride = rows_per_expert*row_bytes;
    for (int64_t flat = wid; flat < total_rows; flat += nwarp) {
        const int eslot = static_cast<int>(flat / rows_per_expert);
        const int64_t row = flat - static_cast<int64_t>(eslot)*rows_per_expert;
        const int expert = expert_ids[eslot];
        const uint8_t* roww = weights + static_cast<int64_t>(expert)*estride + row*row_bytes;
        float acc = iq3s_row_dot_direct(roww, sh_a, grid_sh, K, lane);
        acc = warp_reduce_f32(acc);
        if (lane == 0) out[flat] = acc;
    }
}


// ---------------------------------------------------------------------------
// E29-composed direct-global grouped iq4_nl GEMV, extended for per-slot
// activations (the down projection input differs per selected expert slot).
// dp4a integer accumulation is exact and order-independent; the fp32 unit chain
// keeps the same lane-strided order and xor-butterfly reduction as the staged
// kernel, and the decode values are E15-exact in both implementations, so the
// composition is bitwise output-identical. Per-row decode validated 348/348
// rows bitwise by E29 (bench/gemv2/results/conf_finalkernels.json); measured
// 576.0 GB/s vs 407.9 GB/s staged on realistic grouped shapes (E29 report).
// ---------------------------------------------------------------------------

struct iq4nl_lut_local { uint32_t w0, w1, w2, w3; };

__device__ __forceinline__ constexpr iq4nl_lut_local make_iq4nl_lut_local() {
    const int8_t kv[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    iq4nl_lut_local t;
    uint32_t w[4] = {0,0,0,0};
    for (int i = 0; i < 16; ++i) w[i/4] |= (uint32_t)(uint8_t)kv[i] << (8*(i%4));
    t.w0 = w[0]; t.w1 = w[1]; t.w2 = w[2]; t.w3 = w[3];
    return t;
}

__device__ __forceinline__ uint32_t iq4nl_gather4x16_local(iq4nl_lut_local t, uint32_t sel16) {
    const uint32_t safe = sel16 & 0x00007777u;
    const uint32_t lo = __byte_perm(t.w0, t.w1, safe);
    const uint32_t hi = __byte_perm(t.w2, t.w3, safe);
    const uint32_t bit3 = (sel16 >> 3) & 0x00001111u;
    const uint32_t sel2 = 0x00003210u + bit3*4u;
    return __byte_perm(lo, hi, sel2);
}

__global__ void gemv_iq4nl_direct_grouped_kernel(
        const uint8_t* __restrict__ weights, int64_t row_bytes, int64_t rows_per_expert,
        const int32_t* __restrict__ expert_ids, int nslots,
        const uint8_t* __restrict__ aq8, int64_t K, float* __restrict__ out) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int64_t flat = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (flat >= rows_per_expert*nslots) return;
    const int eslot = static_cast<int>(flat / rows_per_expert);
    const int64_t row = flat - static_cast<int64_t>(eslot)*rows_per_expert;
    const int expert = expert_ids[eslot];
    const uint8_t* wrow = weights + static_cast<int64_t>(expert)*rows_per_expert*row_bytes + row*row_bytes;
    const int64_t act_bytes = (K/32)*36;
    const uint8_t* act = aq8 + static_cast<int64_t>(eslot)*act_bytes;
    constexpr iq4nl_lut_local lut = make_iq4nl_lut_local();
    const int units = static_cast<int>(K/32);
    float acc = 0.0f;
    for (int u = lane; u < units; u += 32) {
        const uint8_t* wb = wrow + u*18;
        int32_t sumi = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t nb = ldg32_even_local(wb + 2 + 4*w);
            const uint32_t g0 = iq4nl_gather4x16_local(lut, nb);
            const uint32_t g1 = iq4nl_gather4x16_local(lut, nb >> 16);
            const uint32_t vlo = __byte_perm(g0, g1, 0x6420);
            const uint32_t vhi = __byte_perm(g0, g1, 0x7531);
            const uint32_t av0 = *reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*w);
            const uint32_t av1 = *reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*(w + 4));
            sumi = __dp4a((int)vlo, (int)av0, sumi);
            sumi = __dp4a((int)vhi, (int)av1, sumi);
        }
        const float dw = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wb));
        const float da = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(act + u*36));
        acc += scaled_contrib(dw, da, sumi);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) out[flat] = acc;
}


// ---------------------------------------------------------------------------
// E29-composed direct-global variant of the fused multi-segment q8_0 GEMV.
// Segment/row mapping and launch geometry are identical to the staged kernel;
// only the load path changes (weights and activation read straight from global
// memory instead of staged through shared). dp4a integer sums are exact and
// order-independent, the fp32 unit chain keeps the same lane-strided order and
// xor-butterfly reduction, so outputs are bitwise identical to the staged fused
// kernel. E29 measured the direct fused structure at 718.2 GB/s vs 594.3 GB/s
// staged on real attention projection shapes (bench/gemv2/results/fused_direct.json).
// ---------------------------------------------------------------------------

__global__ void gemv_q8_0_fused_direct_kernel(const q8fuse_params p) {
    const int64_t grow0 = static_cast<int64_t>(blockIdx.x) * FUSE_RPB;
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int warp = static_cast<int>(threadIdx.x / 32);

    int seg = 0;
    while (seg + 1 < p.nsegs && grow0 >= static_cast<int64_t>(p.row0[seg+1])) ++seg;
    const int64_t local0 = grow0 - static_cast<int64_t>(p.row0[seg]);
    const int64_t rows_total = p.rows[seg];
    const int64_t myrow = local0 + warp;
    if (warp >= FUSE_RPB || myrow >= rows_total) return;
    const uint8_t* wrow = p.wbase[seg] + myrow * p.row_bytes;
    const uint8_t* act = p.act[seg];
    const int units = static_cast<int>(p.K/32);
    float acc = 0.0f;
    for (int u = lane; u < units; u += 32) {
        const uint8_t* wb = wrow + u*34;
        int32_t sumi = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wv = ldg32_even_local(wb + 2 + 4*w);
            const uint32_t av = *reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*w);
            sumi = __dp4a((int)wv, (int)av, sumi);
        }
        const float dw = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wb));
        const float da = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(act + u*36));
        acc += scaled_contrib(dw, da, sumi);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) p.out[seg][myrow] = acc;
}

// Split-layout variant of the direct fused q8 kernel. The load-time repack is
// a pure per-row byte permutation: quant bytes occupy the first K bytes and
// fp16 scales occupy the trailing K/16 bytes. Unit ownership, integer dp4a
// order, scale application, and the fp32 xor reduction are unchanged.
// E48: pipelined load structure. The first PIPE_UPL lane-strided rounds of
// weight loads (quant uint4 pairs and fp16 scale words) are issued up front
// before any compute, which hides DRAM latency on latency-bound small launches
// and raises sustained bandwidth on large ones. Per-lane unit order, the dp4a
// chain within each unit, scale application, and the fp32 xor reduction are
// bit-identical to the unpipelined loop; the microbenchmark verifies output
// bitwise equality against the control kernel at every production shape
// (tests/deviceexec/gemv_bench.cu: proj 725.7->779.9 GB/s, ctrlqkv 114.6->
// 147.2 GB/s, lmhead 845.2->889.5 GB/s, all bitwise PASS).
constexpr int SPLIT_PIPE_UPL = 3;

__global__ void gemv_q8_0_fused_direct_split_kernel(const q8fuse_params p) {
    const int64_t grow0 = static_cast<int64_t>(blockIdx.x) * FUSE_RPB;
    const int lane = static_cast<int>(threadIdx.x % 32);
    const int warp = static_cast<int>(threadIdx.x / 32);

    int seg = 0;
    while (seg + 1 < p.nsegs && grow0 >= static_cast<int64_t>(p.row0[seg+1])) ++seg;
    const int64_t local0 = grow0 - static_cast<int64_t>(p.row0[seg]);
    const int64_t rows_total = p.rows[seg];
    const int64_t myrow = local0 + warp;
    if (warp >= FUSE_RPB || myrow >= rows_total) return;
    const uint8_t* wrow = p.wbase[seg] + myrow * p.row_bytes;
    const uint8_t* act = p.act[seg];
    const int units = static_cast<int>(p.K/32);

    uint4 pq0[SPLIT_PIPE_UPL], pq1[SPLIT_PIPE_UPL];
    uint16_t psw[SPLIT_PIPE_UPL];
#pragma unroll
    for (int r = 0; r < SPLIT_PIPE_UPL; ++r) {
        const int u = lane + 32*r;
        if (u < units) {
            pq0[r] = __ldcs(reinterpret_cast<const uint4*>(wrow + u*32));
            pq1[r] = __ldcs(reinterpret_cast<const uint4*>(wrow + u*32 + 16));
            psw[r] = *reinterpret_cast<const uint16_t*>(wrow + p.K + 2*u);
        }
    }
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < SPLIT_PIPE_UPL; ++r) {
        const int u = lane + 32*r;
        if (u < units) {
            int32_t sumi = 0;
            sumi = __dp4a(static_cast<int>(pq0[r].x), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*0)), sumi);
            sumi = __dp4a(static_cast<int>(pq0[r].y), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*1)), sumi);
            sumi = __dp4a(static_cast<int>(pq0[r].z), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*2)), sumi);
            sumi = __dp4a(static_cast<int>(pq0[r].w), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*3)), sumi);
            sumi = __dp4a(static_cast<int>(pq1[r].x), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*4)), sumi);
            sumi = __dp4a(static_cast<int>(pq1[r].y), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*5)), sumi);
            sumi = __dp4a(static_cast<int>(pq1[r].z), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*6)), sumi);
            sumi = __dp4a(static_cast<int>(pq1[r].w), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*7)), sumi);
            const float dw = fp16b_to_fp32(psw[r]);
            const float da = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(act + u*36));
            acc += scaled_contrib(dw, da, sumi);
        }
    }
    for (int u = lane + 32*SPLIT_PIPE_UPL; u < units; u += 32) {
        const uint4 q0 = *reinterpret_cast<const uint4*>(wrow + u*32);
        const uint4 q1 = *reinterpret_cast<const uint4*>(wrow + u*32 + 16);
        int32_t sumi = 0;
        sumi = __dp4a(static_cast<int>(q0.x), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*0)), sumi);
        sumi = __dp4a(static_cast<int>(q0.y), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*1)), sumi);
        sumi = __dp4a(static_cast<int>(q0.z), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*2)), sumi);
        sumi = __dp4a(static_cast<int>(q0.w), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*3)), sumi);
        sumi = __dp4a(static_cast<int>(q1.x), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*4)), sumi);
        sumi = __dp4a(static_cast<int>(q1.y), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*5)), sumi);
        sumi = __dp4a(static_cast<int>(q1.z), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*6)), sumi);
        sumi = __dp4a(static_cast<int>(q1.w), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*7)), sumi);
        const float dw = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wrow + p.K + 2*u));
        const float da = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(act + u*36));
        acc += scaled_contrib(dw, da, sumi);
    }
    acc = warp_reduce_f32(acc);
    if (lane == 0) p.out[seg][myrow] = acc;
}

template <bool SPLIT>
__global__ void gemv_q8_0_conv_post_kernel(
        const uint8_t* __restrict__ weights, int64_t row_bytes,
        const uint8_t* __restrict__ act, int64_t K,
        const float* __restrict__ conv_weight, float* __restrict__ past,
        float* __restrict__ conv_out, const float* __restrict__ residual,
        float* __restrict__ residual_out, const float* __restrict__ snapshot_src,
        float* __restrict__ snapshot_dst, float* __restrict__ final_out,
        int64_t rows, int64_t n_conv) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int64_t row = static_cast<int64_t>(blockIdx.x)*FUSE_RPB + warp;
    if (warp >= FUSE_RPB || row >= rows) return;
    const uint8_t* wrow = weights + row*row_bytes;
    const int units = static_cast<int>(K/32);
    float acc = 0.0f;
    for (int u = lane; u < units; u += 32) {
        int32_t sumi = 0;
        float dw = 0.0f;
        if constexpr (SPLIT) {
            const uint4 q0 = *reinterpret_cast<const uint4*>(wrow + u*32);
            const uint4 q1 = *reinterpret_cast<const uint4*>(wrow + u*32 + 16);
            sumi = __dp4a(static_cast<int>(q0.x), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*0)), sumi);
            sumi = __dp4a(static_cast<int>(q0.y), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*1)), sumi);
            sumi = __dp4a(static_cast<int>(q0.z), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*2)), sumi);
            sumi = __dp4a(static_cast<int>(q0.w), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*3)), sumi);
            sumi = __dp4a(static_cast<int>(q1.x), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*4)), sumi);
            sumi = __dp4a(static_cast<int>(q1.y), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*5)), sumi);
            sumi = __dp4a(static_cast<int>(q1.z), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*6)), sumi);
            sumi = __dp4a(static_cast<int>(q1.w), static_cast<int>(*reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*7)), sumi);
            dw = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wrow + K + 2*u));
        } else {
            const uint8_t* wb = wrow + u*34;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t wv = ldg32_even_local(wb + 2 + 4*w);
                const uint32_t av = *reinterpret_cast<const uint32_t*>(act + u*36 + 4 + 4*w);
                sumi = __dp4a(static_cast<int>(wv), static_cast<int>(av), sumi);
            }
            dw = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wb));
        }
        const float da = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(act + u*36));
        acc += scaled_contrib(dw, da, sumi);
    }
    acc = warp_reduce_f32(acc);
    if (lane != 0) return;

    const int64_t c = row;
    const float curv = acc;
    const int64_t past_len = n_conv - 1;
    float cacc = 0.0f;
    for (int64_t k = 0; k < n_conv; ++k) {
        const float xv = k < past_len ? past[k + c*past_len] : curv;
        cacc += xv*conv_weight[k + c*n_conv];
    }
    const float scale = 1.0f/sqrtf(static_cast<float>(n_conv + 1));
    const float result = (curv + cacc)*scale;
    if (snapshot_src && snapshot_dst) snapshot_dst[c] = snapshot_src[c];
    if (conv_out) conv_out[c] = result;
    if (residual && residual_out) residual_out[c] = residual[c] + result;
    if (final_out) final_out[c] = result;
    for (int64_t t = 0; t < past_len; ++t) {
        past[t + c*past_len] = (1 + t) < past_len ? past[(1 + t) + c*past_len] : curv;
    }
}

// K=64 specialization: the general kernel gives one row to a full warp even
// though only lanes 0 and 1 own the two q8 units. Here a lane pair owns one
// row. For each row the fp32 value is still unit0 + unit1, exactly the only
// nonzero addition visible at lane zero in the original xor-butterfly.
__global__ void gemv_q8_0_fused_direct_k64_kernel(const q8fuse_params p) {
    constexpr int rows_per_warp = 16;
    constexpr int rows_per_block = rows_per_warp*8;
    const int64_t grow0 = static_cast<int64_t>(blockIdx.x)*rows_per_block;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    int seg = 0;
    while (seg + 1 < p.nsegs && grow0 >= static_cast<int64_t>(p.row0[seg+1])) ++seg;
    const int64_t local0 = grow0 - static_cast<int64_t>(p.row0[seg]);
    const int64_t myrow = local0 + warp*rows_per_warp + (lane >> 1);
    if (myrow >= p.rows[seg]) return;
    const int unit = lane & 1;
    const uint8_t* wb = p.wbase[seg] + myrow*p.row_bytes + unit*34;
    const uint8_t* act = p.act[seg] + unit*36;
    int32_t sumi = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const uint32_t wv = ldg32_even_local(wb + 2 + 4*w);
        const uint32_t av = *reinterpret_cast<const uint32_t*>(act + 4 + 4*w);
        sumi = __dp4a((int)wv, (int)av, sumi);
    }
    const float dw = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(wb));
    const float da = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(act));
    float acc = scaled_contrib(dw, da, sumi);
    const float other = __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if ((lane & 1) == 0) {
        p.out[seg][myrow] = acc + other;
    }
}

} // namespace

cudaError_t copy_f32(const float* src, float* dst, int64_t n, cudaStream_t stream) {
    copy_f32_kernel<<<blocks_for(n), threads, 0, stream>>>(src, dst, n);
    return cudaGetLastError();
}

cudaError_t broadcast3_f32(const float* src, float* dst, int64_t n, cudaStream_t stream) {
    broadcast3_f32_kernel<<<blocks_for(n), threads, 0, stream>>>(src, dst, n);
    return cudaGetLastError();
}

cudaError_t copy_bytes(const uint8_t* src, uint8_t* dst, int64_t n, cudaStream_t stream) {
    copy_bytes_kernel<<<blocks_for(n), threads, 0, stream>>>(src, dst, n);
    return cudaGetLastError();
}

cudaError_t checksum_f32(const float* x, int64_t n, uint64_t* out, cudaStream_t stream) {
    checksum_f32_kernel<<<1, 1, 0, stream>>>(x, n, out);
    return cudaGetLastError();
}

cudaError_t dequant_embedding_row_q8_0(const uint8_t* weights, int64_t row_bytes,
                                       const int32_t* token_id, float* out, int64_t n_embd,
                                       cudaStream_t stream) {
    dequant_embedding_row_q8_0_kernel<<<blocks_for(n_embd), threads, 0, stream>>>(
        weights, row_bytes, token_id, out, n_embd);
    return cudaGetLastError();
}

cudaError_t dequant_embedding_row_q6_k(const uint8_t* weights, int64_t row_bytes,
                                       const int32_t* token_id, float* out, int64_t n_embd,
                                       cudaStream_t stream) {
    dequant_embedding_row_q6_k_kernel<<<blocks_for(n_embd), threads, 0, stream>>>(
        weights, row_bytes, token_id, out, n_embd);
    return cudaGetLastError();
}

cudaError_t embedding_row_q8_rms(const uint8_t* weights, int64_t row_bytes,
                                 const int32_t* token_id, const float* norm_weight,
                                 float* out, int64_t n_embd, float eps, cudaStream_t stream) {
    embedding_row_q8_rms_kernel<<<1, threads, 0, stream>>>(
        weights, row_bytes, token_id, norm_weight, out, n_embd, eps);
    return cudaGetLastError();
}

cudaError_t control_apply(const float* cur, const float* message, const float* gain,
                          const float* forget, float* out, int64_t n, cudaStream_t stream) {
    control_apply_kernel<<<blocks_for(n), threads, 0, stream>>>(cur, message, gain, forget, out, n);
    return cudaGetLastError();
}

cudaError_t conv_state_fused(const float* cur, float* past, const float* weight,
                             const float* dynamic, int64_t n_heads, float* out,
                             const float* residual, float* residual_out,
                             int64_t channels, int64_t n_conv, cudaStream_t stream) {
    if (n_conv <= 1 || n_heads <= 0 || channels <= 0 || (channels % n_heads) != 0 ||
        (!out && !(residual && residual_out)) || (residual && !residual_out) ||
        (!residual && residual_out)) {
        return cudaErrorInvalidValue;
    }
    conv_state_fused_kernel<<<blocks_for(channels), threads, 0, stream>>>(
        cur, past, weight, dynamic, n_heads, out, residual, residual_out, channels, n_conv);
    return cudaGetLastError();
}

cudaError_t conv_state_fused_pair(const float* cur0, float* past0, const float* weight0,
                                  const float* dynamic0, float* out0,
                                  const float* cur1, float* past1, const float* weight1,
                                  const float* dynamic1, float* out1,
                                  int64_t n_heads, int64_t channels, int64_t n_conv,
                                  cudaStream_t stream) {
    if (n_conv <= 1 || n_heads <= 0 || channels <= 0 || (channels % n_heads) != 0) {
        return cudaErrorInvalidValue;
    }
    conv_state_fused_pair_kernel<<<blocks_for(2*channels), threads, 0, stream>>>(
        cur0, past0, weight0, dynamic0, out0, cur1, past1, weight1, dynamic1, out1,
        n_heads, channels, n_conv);
    return cudaGetLastError();
}

cudaError_t rms_norm3_multiw(const float* x0, const float* x1, const float* x2,
                             const float* w0, const float* w1, const float* w2,
                             float* out, int64_t rows, float eps, cudaStream_t stream) {
    rms_norm3_multiw_kernel<<<3, threads, 0, stream>>>(x0, x1, x2, w0, w1, w2, out, rows, eps);
    return cudaGetLastError();
}

cudaError_t rms_quantize_q8_multi(const float* x0, const float* x1, const float* x2,
                                  const float* w0, const float* w1, const float* w2,
                                  float* norm_out, int64_t rows, int cols, float eps,
                                  uint8_t* out, cudaStream_t stream) {
    if (!x0 || !out || rows <= 0 || (rows % 256) != 0 || cols < 1 || cols > 3) {
        return cudaErrorInvalidValue;
    }
    const int64_t n = rows*cols;
    (void)n;
    rms_quantize_q8_multi_kernel<<<static_cast<unsigned>(cols * RMSQ_BLOCKS_PER_COL), 256, 0, stream>>>(
        x0, x1, x2, w0, w1, w2, norm_out, rows, cols, eps, out);
    return cudaGetLastError();
}

cudaError_t quantize_q8_1_pairs(const float* xn, const float* mn, int64_t rows, int nbranch,
                                uint8_t* out, cudaStream_t stream) {
    const int64_t blocks_total = static_cast<int64_t>(nbranch) * (2*rows/32);
    const int64_t threads_total = blocks_total * 32;
    const int grid = static_cast<int>((threads_total + 255) / 256);
    quantize_q8_1_pairs_kernel<<<grid, 256, 0, stream>>>(xn, mn, rows, nbranch, out);
    return cudaGetLastError();
}

cudaError_t rms_norm_dual(const float* x, float* xout, const float* m, float* mout,
                          int64_t rows, int cols, float eps, cudaStream_t stream) {
    if (cols < 1 || cols > 3) return cudaErrorInvalidValue;
    rms_norm_dual_kernel<<<static_cast<unsigned>(2*cols), threads, 0, stream>>>(
        x, xout, m, mout, rows, cols, eps);
    return cudaGetLastError();
}

cudaError_t rms_norm_dual_quantize_pairs(const float* x, const float* m, int64_t rows, int cols,
                                         float eps, uint8_t* out, cudaStream_t stream) {
    if (cols < 1 || cols > 3) return cudaErrorInvalidValue;
    rms_norm_dual_quantize_pairs_kernel<<<static_cast<unsigned>(2*cols), 512, 0, stream>>>(
        x, m, rows, cols, eps, out);
    return cudaGetLastError();
}

cudaError_t mix_depth_sliced(const float* const* states_host, int n_states,
                             const float* query, float* out, int64_t n_embd,
                             int64_t n_queries, int64_t rows, cudaStream_t stream) {
    if (!states_host || n_states < 1 || n_states > MIX_MAX_STATES) return cudaErrorInvalidValue;
    mix_args_local args{};
    for (int i = 0; i < n_states; ++i) args.states[i] = states_host[i];
    dim3 grid(static_cast<unsigned>(rows*MIX_OUT_SLICES), static_cast<unsigned>(n_queries));
    mix_depth_sliced_kernel<<<grid, threads, 0, stream>>>(args, n_states, query, out, n_embd, n_queries);
    return cudaGetLastError();
}

cudaError_t f32_matvec(const float* weights, const float* x, float* y,
                       int64_t in, int64_t out, cudaStream_t stream) {
    f32_matvec_kernel<<<static_cast<unsigned>(out), threads, 0, stream>>>(weights, x, y, in, out);
    return cudaGetLastError();
}

cudaError_t append_kv_f32(const float* k, const float* v, float* k_state, float* v_state,
                          int64_t* pos_state, const int64_t* pos_ctrl, int64_t kv_rows,
                          int64_t capacity, cudaStream_t stream) {
    append_kv_f32_kernel<<<blocks_for(kv_rows), threads, 0, stream>>>(
        k, v, k_state, v_state, pos_state, pos_ctrl, kv_rows, capacity);
    return cudaGetLastError();
}

cudaError_t attention_bias_table(const float* rel_bias, const float* r, const float* sinks,
                                 float* table, int64_t n_rel, int32_t extent, int64_t n_head,
                                 const int64_t* pos_ctrl, cudaStream_t stream) {
    const int64_t n = (static_cast<int64_t>(extent) + 1) * n_head;
    attention_bias_table_kernel<<<blocks_for(n), threads, 0, stream>>>(
        rel_bias, r, sinks, table, n_rel, extent, n_head, pos_ctrl);
    return cudaGetLastError();
}

cudaError_t exact_attention_scan(const float* q, const uint8_t* k_state, const uint8_t* v_state,
                                 const float* bias_table, float* scores_scratch, float* out,
                                 const float* gate, uint8_t* q8_out,
                                 const int64_t* pos_ctrl, bool swa, int64_t ring_capacity,
                                 int64_t window, int32_t extent, int64_t head_dim,
                                 int64_t n_head, int64_t n_head_kv, int64_t score_stride,
                                 cudaStream_t stream) {
    if (q8_out != nullptr && (head_dim % 32) != 0) return cudaErrorInvalidValue;
    (void)score_stride;
    if (head_dim == 128 && n_head == n_head_kv * 6) {
        dim3 sgrid(static_cast<unsigned>(n_head_kv), ATTN_SPLITS);
        exact_attention_split_gqa6_kernel<<<sgrid, 192, 0, stream>>>(
            q, k_state, v_state, bias_table, scores_scratch, pos_ctrl, swa,
            ring_capacity, window, extent, n_head_kv);
    } else {
        dim3 sgrid(static_cast<unsigned>(n_head), ATTN_SPLITS);
        exact_attention_split_kernel<<<sgrid, 128, 0, stream>>>(
            q, k_state, v_state, bias_table, scores_scratch, pos_ctrl, swa,
            ring_capacity, window, extent, head_dim, n_head, n_head_kv);
    }
    exact_attention_merge_kernel<<<static_cast<unsigned>(n_head), 128, 0, stream>>>(
        scores_scratch, out, gate, q8_out, n_head);
    return cudaGetLastError();
}

cudaError_t attention_conditioning_pos(const float* q, const float* k, const float* v,
                                       const float* r, const float* q_clip,
                                       const float* rel_clip, float* q_out, float* k_out,
                                       float* v_out, float* r_out, int64_t head_dim,
                                       int64_t n_head, int64_t n_head_kv, int64_t n_rel,
                                       float qk_threshold, float rel_threshold,
                                       float rms_eps, bool is_global,
                                       const int64_t* pos, float log_floor, float log_alpha,
                                       uint8_t* k_state, uint8_t* v_state, int64_t* pos_state,
                                       int64_t ring_capacity, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>(2*n_head + 2*n_head_kv);
    attention_conditioning_pos_kernel<<<blocks, 128, 0, stream>>>(
        q, k, v, r, q_clip, rel_clip, q_out, k_out, v_out, r_out,
        head_dim, n_head, n_head_kv, n_rel, qk_threshold, rel_threshold,
        rms_eps, is_global, pos, log_floor, log_alpha,
        k_state, v_state, pos_state, ring_capacity);
    return cudaGetLastError();
}

cudaError_t expert_sum_conv_state_fused(const float* experts, const float* expert_weights, int k,
                                        float* past, const float* weight,
                                        const float* residual, float* residual_out,
                                        int64_t channels, int64_t n_conv, cudaStream_t stream) {
    if (!experts || !expert_weights || k <= 0 || !past || !weight || !residual || !residual_out ||
        channels <= 0 || n_conv <= 1) return cudaErrorInvalidValue;
    expert_sum_conv_state_fused_kernel<<<blocks_for(channels), threads, 0, stream>>>(
        experts, expert_weights, k, past, weight, residual, residual_out, channels, n_conv);
    return cudaGetLastError();
}

cudaError_t situ_batched(const float* gate_up, float* act, int64_t n_ff, int slots,
                         float beta, float lb, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned>(blocks_for(n_ff)), static_cast<unsigned>(slots));
    situ_batched_kernel<<<grid, threads, 0, stream>>>(gate_up, act, n_ff, beta, lb);
    return cudaGetLastError();
}

cudaError_t sigmoid_gate_mul_quantize_q8(const float* a, const float* gate_logits,
                                         int64_t n, uint8_t* q8_out, cudaStream_t stream) {
    if (n <= 0 || (n % 32) != 0) return cudaErrorInvalidValue;
    const int grid = static_cast<int>((n + threads - 1) / threads);
    sigmoid_gate_mul_quantize_q8_kernel<<<grid, threads, 0, stream>>>(a, gate_logits, n, q8_out);
    return cudaGetLastError();
}

cudaError_t situ_quantize_q8_batched(const float* gate_up, int64_t n_ff, int slots,
                                     float beta, float lb, uint8_t* q8_out,
                                     cudaStream_t stream) {
    if (n_ff <= 0 || slots <= 0 || (n_ff % 32) != 0) return cudaErrorInvalidValue;
    const int64_t n = n_ff * slots;
    const int grid = static_cast<int>((n + threads - 1) / threads);
    situ_quantize_q8_batched_kernel<<<grid, threads, 0, stream>>>(gate_up, n_ff, slots, beta, lb, q8_out);
    return cudaGetLastError();
}

cudaError_t router_sigmoid_topk_warp(const float* logits, const float* selection_bias,
                                     int64_t n_expert, int topk, float norm_eps,
                                     float weight_scale, int32_t* ids, float* weights,
                                     cudaStream_t stream) {
    if (n_expert <= 0 || n_expert > 128 || topk <= 0 || topk > 16 || topk > n_expert) {
        return cudaErrorInvalidValue;
    }
    router_sigmoid_topk_warp_kernel<<<1, 128, 0, stream>>>(
        logits, selection_bias, n_expert, topk, norm_eps, weight_scale, ids, weights);
    return cudaGetLastError();
}

cudaError_t router_matvec_sigmoid_topk_fused(const float* weights, const float* x,
                                             const float* norm_weight, float rms_eps,
                                             const float* selection_bias, float* logits,
                                             int64_t in, int64_t out, int topk,
                                             float norm_eps, float weight_scale,
                                             int32_t* ids, float* weights_out,
                                             uint8_t* q8_x, uint32_t* completion,
                                             cudaStream_t stream) {
    if (!weights || !x || !logits || !ids || !weights_out || !completion ||
        in <= 0 || (in % 32) != 0 || out <= 0 || out > 128 || topk <= 0 || topk > 16 || topk > out) {
        return cudaErrorInvalidValue;
    }
    router_matvec_sigmoid_topk_fused_kernel<<<static_cast<unsigned>(out), 256, 0, stream>>>(
        weights, x, norm_weight, rms_eps, selection_bias, logits, in, out, topk, norm_eps, weight_scale,
        ids, weights_out, q8_x, completion);
    return cudaGetLastError();
}

cudaError_t increment_position(int64_t* pos, cudaStream_t stream) {
    increment_position_kernel<<<1, 1, 0, stream>>>(pos);
    return cudaGetLastError();
}

cudaError_t shape_argmax_increment(const float* padded, float* logits, int32_t* out, int64_t n,
                                   float cap, int64_t* pos, cudaStream_t stream) {
    if (!padded || !logits || !out || !pos || n <= 0 || cap == 0.0f) return cudaErrorInvalidValue;
    shape_argmax_increment_kernel<<<1, 1024, 0, stream>>>(padded, logits, out, n, cap, pos);
    return cudaGetLastError();
}

cudaError_t gemv_q8_0_conv_post(const uint8_t* weights, int64_t row_bytes,
                                const uint8_t* aq8, int64_t K, int64_t rows,
                                const float* conv_weight, float* past,
                                float* conv_out, const float* residual, float* residual_out,
                                const float* snapshot_src, float* snapshot_dst, float* final_out,
                                int64_t n_conv, bool split_layout, cudaStream_t stream) {
    if (!weights || !aq8 || !conv_weight || !past || rows <= 0 || (rows % FUSE_RPB) != 0 ||
        K <= 0 || (K % 32) != 0 || n_conv <= 1 ||
        (!conv_out && !(residual && residual_out) && !final_out)) {
        return cudaErrorInvalidValue;
    }
    const unsigned grid = static_cast<unsigned>(rows/FUSE_RPB);
    if (split_layout) {
        gemv_q8_0_conv_post_kernel<true><<<grid, FUSE_RPB*32, 0, stream>>>(
            weights, row_bytes, aq8, K, conv_weight, past, conv_out, residual, residual_out,
            snapshot_src, snapshot_dst, final_out, rows, n_conv);
    } else {
        gemv_q8_0_conv_post_kernel<false><<<grid, FUSE_RPB*32, 0, stream>>>(
            weights, row_bytes, aq8, K, conv_weight, past, conv_out, residual, residual_out,
            snapshot_src, snapshot_dst, final_out, rows, n_conv);
    }
    return cudaGetLastError();
}

// E48 sweep knobs: rows_per_warp and grid width are pure work-scheduling
// parameters (each row's per-unit arithmetic and warp reduction are unchanged),
// so they are bitwise-safe to tune. Environment overrides exist so validation
// runs can sweep configurations without recompiling; defaults are the
// production values. Winners get hardcoded after the sweep.
static int moe_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : dflt;
}

cudaError_t gemv_iq3_s_selected(const uint8_t* weights, int64_t row_bytes,
                                int64_t rows_per_expert, const int32_t* expert_ids,
                                int slots, const uint8_t* aq8, int64_t K, float* out,
                                cudaStream_t stream) {
    if (row_bytes != 992 || rows_per_expert != 2304 || slots <= 0 || slots > 8 || K != 2304) {
        return cudaErrorInvalidValue;
    }
    static const int rpw = moe_env_int("EMBER_IQ3_RPW", 2);
    static const int grid = moe_env_int("EMBER_IQ3_GRID", 560);
    e32_grouped_iq3s_planar(weights, row_bytes, aq8, K, out, rows_per_expert,
                            expert_ids, slots, rpw, grid, stream);
    return cudaGetLastError();
}

__device__ __forceinline__ float mxfp4_e8m0_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t mxfp4_gather4x16_dev(uint32_t sel16) {
    // 2x exact E2M1 table: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
    constexpr uint32_t w0 = 0x03020100u;
    constexpr uint32_t w1 = 0x0C080604u;
    constexpr uint32_t w2 = 0xFDFEFF00u;
    constexpr uint32_t w3 = 0xF4F8FAFCu;
    const uint32_t safe = sel16 & 0x00007777u;
    const uint32_t lo = __byte_perm(w0, w1, safe);
    const uint32_t hi = __byte_perm(w2, w3, safe);
    const uint32_t bit3 = (sel16 >> 3) & 0x00001111u;
    const uint32_t sel2 = 0x00003210u + bit3 * 4u;
    return __byte_perm(lo, hi, sel2);
}

template <bool ACT_PER_SLOT>
__global__ void gemv_mxfp4_selected_planar_kernel(
        const uint8_t* __restrict__ weights, int64_t row_stride,
        int64_t rows_per_expert, const int32_t* __restrict__ expert_ids, int slots,
        const uint8_t* __restrict__ aq8, int64_t act_stride, int64_t K,
        float* __restrict__ out) {
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int64_t wid = (int64_t)blockIdx.x * (blockDim.x >> 5) + warp;
    const int64_t nwarp = (int64_t)gridDim.x * (blockDim.x >> 5);
    const int64_t total = rows_per_expert * (int64_t)slots;
    const int units = (int)(K / 32);
    const int64_t scale_off = (int64_t)units * 16;

    for (int64_t flat = wid; flat < total; flat += nwarp) {
        const int slot = (int)(flat / rows_per_expert);
        const int64_t row = flat - (int64_t)slot * rows_per_expert;
        const int expert = expert_ids[slot];
        const uint8_t* wr = weights + (int64_t)expert * rows_per_expert * row_stride + row * row_stride;
        const uint8_t* act = ACT_PER_SLOT ? (aq8 + (int64_t)slot * act_stride) : aq8;
        float acc = 0.0f;
        for (int u = lane; u < units; u += 32) {
            const uint4 qv = *reinterpret_cast<const uint4*>(wr + u * 16);
            const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
            int32_t sumi = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t g0 = mxfp4_gather4x16_dev(words[w]);
                const uint32_t g1 = mxfp4_gather4x16_dev(words[w] >> 16);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(act + u * 36 + 4 + 4 * w);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(act + u * 36 + 4 + 4 * (w + 4));
                sumi = __dp4a((int)g0, (int)a0, sumi);
                sumi = __dp4a((int)g1, (int)a1, sumi);
            }
            const float dw = mxfp4_e8m0_half(wr[scale_off + u]);
            const float da = __half2float(*reinterpret_cast<const __half*>(act + u * 36));
            acc += (dw * da) * (float)sumi;
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
        if (lane == 0) out[(int64_t)slot * rows_per_expert + row] = acc;
    }
}

cudaError_t gemv_iq4_nl_selected(const uint8_t* weights, int64_t row_bytes,
                                 int64_t rows_per_expert, const int32_t* expert_ids,
                                 int slots, const uint8_t* aq8, int64_t K, float* out,
                                 cudaStream_t stream) {
    if (row_bytes != 656 || rows_per_expert != 2304 || slots <= 0 || slots > 8 || K != 1152) {
        return cudaErrorInvalidValue;
    }
    static const int grid = moe_env_int("EMBER_IQ4_GRID", 1536);
    const int64_t act_stride = (K/32)*36;
    e32_grouped_iq4nl_planar_help36(weights, row_bytes, aq8, act_stride, out,
                                    expert_ids, slots, grid, stream);
    return cudaGetLastError();
}

__global__ void gemv_iq4nl_gateup_selected_planar_kernel(
        const uint8_t* __restrict__ weights, int64_t row_stride,
        int64_t rows_per_expert, const int32_t* __restrict__ expert_ids, int slots,
        const uint8_t* __restrict__ aq8, int64_t K,
        float* __restrict__ out) {
    constexpr iq4nl_lut_local lut = make_iq4nl_lut_local();
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int64_t wid = (int64_t)blockIdx.x * (blockDim.x >> 5) + warp;
    const int64_t nwarp = (int64_t)gridDim.x * (blockDim.x >> 5);
    const int64_t total = rows_per_expert * (int64_t)slots;
    const int units = (int)(K / 32);
    const int64_t scale_off = (int64_t)units * 16;

    for (int64_t flat = wid; flat < total; flat += nwarp) {
        const int slot = (int)(flat / rows_per_expert);
        const int64_t row = flat - (int64_t)slot * rows_per_expert;
        const int expert = expert_ids[slot];
        const uint8_t* wr = weights + (int64_t)expert * rows_per_expert * row_stride + row * row_stride;
        float acc = 0.0f;
        for (int u = lane; u < units; u += 32) {
            const uint4 qv = *reinterpret_cast<const uint4*>(wr + u * 16);
            const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
            int32_t sumi = 0;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t g0 = iq4nl_gather4x16_local(lut, words[w]);
                const uint32_t g1 = iq4nl_gather4x16_local(lut, words[w] >> 16);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(aq8 + u * 36 + 4 + 4 * w);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(aq8 + u * 36 + 4 + 4 * (w + 4));
                sumi = __dp4a((int)g0, (int)a0, sumi);
                sumi = __dp4a((int)g1, (int)a1, sumi);
            }
            const float dw = __half2float(*reinterpret_cast<const __half*>(wr + scale_off + 2 * u));
            const float da = __half2float(*reinterpret_cast<const __half*>(aq8 + u * 36));
            acc += (dw * da) * (float)sumi;
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
        if (lane == 0) out[(int64_t)slot * rows_per_expert + row] = acc;
    }
}

__device__ __forceinline__ void iq4_gateup_unit_r2(
        const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, int u,
        const uint32_t* __restrict__ sh_a, const float* __restrict__ sh_da,
        iq4nl_lut_local lut, float& acc0, float& acc1) {
    constexpr int64_t SCALE_OFF = 72 * 16;
    const uint4 q0 = *reinterpret_cast<const uint4*>(w0 + u * 16);
    const uint4 q1 = *reinterpret_cast<const uint4*>(w1 + u * 16);
    const uint32_t* au = sh_a + u * 9 + 1;
    const uint32_t w0s[4] = {q0.x, q0.y, q0.z, q0.w};
    const uint32_t w1s[4] = {q1.x, q1.y, q1.z, q1.w};
    int32_t sumi0 = 0;
    int32_t sumi1 = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t a0 = au[w];
        const uint32_t a1 = au[w + 4];
        const uint32_t g00 = iq4nl_gather4x16_local(lut, w0s[w]);
        const uint32_t g01 = iq4nl_gather4x16_local(lut, w0s[w] >> 16);
        const uint32_t g10 = iq4nl_gather4x16_local(lut, w1s[w]);
        const uint32_t g11 = iq4nl_gather4x16_local(lut, w1s[w] >> 16);
        sumi0 = __dp4a((int)g00, (int)a0, sumi0);
        sumi0 = __dp4a((int)g01, (int)a1, sumi0);
        sumi1 = __dp4a((int)g10, (int)a0, sumi1);
        sumi1 = __dp4a((int)g11, (int)a1, sumi1);
    }
    const float da = sh_da[u];
    const float dw0 = __half2float(*reinterpret_cast<const __half*>(w0 + SCALE_OFF + 2 * u));
    const float dw1 = __half2float(*reinterpret_cast<const __half*>(w1 + SCALE_OFF + 2 * u));
    acc0 = fmaf(dw0 * da, static_cast<float>(sumi0), acc0);
    acc1 = fmaf(dw1 * da, static_cast<float>(sumi1), acc1);
}

__global__ void gemv_iq4nl_gateup_k2304_r2_kernel(
        const uint8_t* __restrict__ weights, int64_t row_stride,
        int64_t rows_per_expert, const int32_t* __restrict__ expert_ids, int slots,
        const uint8_t* __restrict__ aq8, float* __restrict__ out) {
    __shared__ uint32_t sh_a[648]; // 72 * 36 bytes
    __shared__ float sh_da[72];
    const uint32_t* a32 = reinterpret_cast<const uint32_t*>(aq8);
    for (int i = static_cast<int>(threadIdx.x); i < 648; i += 128) {
        sh_a[i] = a32[i];
    }
    if (threadIdx.x < 72) {
        sh_da[threadIdx.x] = __half2float(*reinterpret_cast<const __half*>(aq8 + threadIdx.x * 36));
    }
    __syncthreads();

    constexpr iq4nl_lut_local lut = make_iq4nl_lut_local();
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int64_t nwarp = static_cast<int64_t>(gridDim.x) * 4;
    const int64_t groups_per_expert = rows_per_expert >> 1;
    const int64_t total_groups = groups_per_expert * static_cast<int64_t>(slots);

    for (int64_t rg = wid; rg < total_groups; rg += nwarp) {
        const int slot = static_cast<int>(rg / groups_per_expert);
        const int64_t row = (rg - static_cast<int64_t>(slot) * groups_per_expert) << 1;
        const int expert = expert_ids[slot];
        const uint8_t* w0 = weights + static_cast<int64_t>(expert) * rows_per_expert * row_stride + row * row_stride;
        const uint8_t* w1 = w0 + row_stride;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        iq4_gateup_unit_r2(w0, w1, lane, sh_a, sh_da, lut, acc0, acc1);
        iq4_gateup_unit_r2(w0, w1, lane + 32, sh_a, sh_da, lut, acc0, acc1);
        if (lane < 8) {
            iq4_gateup_unit_r2(w0, w1, lane + 64, sh_a, sh_da, lut, acc0, acc1);
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, m);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, m);
        }
        if (lane == 0) {
            const int64_t base = static_cast<int64_t>(slot) * rows_per_expert + row;
            out[base] = acc0;
            out[base + 1] = acc1;
        }
    }
}

cudaError_t gemv_iq4_nl_gateup_selected(const uint8_t* weights, int64_t row_bytes,
                                        int64_t rows_per_expert, const int32_t* expert_ids,
                                        int slots, const uint8_t* aq8, int64_t K, float* out,
                                        cudaStream_t stream) {
    if (slots <= 0 || (K % 32) != 0) return cudaErrorInvalidValue;
    if (K == 2304 && (rows_per_expert & 1) == 0) {
        static const int grid = moe_env_int("EMBER_IQ4_GU_GRID", 560);
        gemv_iq4nl_gateup_k2304_r2_kernel<<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            weights, row_bytes, rows_per_expert, expert_ids, slots, aq8, out);
        return cudaGetLastError();
    }
    gemv_iq4nl_gateup_selected_planar_kernel<<<1536, 128, 0, stream>>>(
        weights, row_bytes, rows_per_expert, expert_ids, slots, aq8, K, out);
    return cudaGetLastError();
}

cudaError_t gemv_mxfp4_selected(const uint8_t* weights, int64_t row_bytes,
                                int64_t rows_per_expert, const int32_t* expert_ids,
                                int slots, const uint8_t* aq8, int64_t K, bool act_per_slot,
                                float* out, cudaStream_t stream) {
    if (slots <= 0 || (K % 32) != 0) return cudaErrorInvalidValue;
    const int64_t act_stride = (K / 32) * 36;
    const unsigned grid = 1536;
    if (act_per_slot) {
        gemv_mxfp4_selected_planar_kernel<true><<<grid, 128, 0, stream>>>(
            weights, row_bytes, rows_per_expert, expert_ids, slots, aq8, act_stride, K, out);
    } else {
        gemv_mxfp4_selected_planar_kernel<false><<<grid, 128, 0, stream>>>(
            weights, row_bytes, rows_per_expert, expert_ids, slots, aq8, act_stride, K, out);
    }
    return cudaGetLastError();
}

cudaError_t gemv_q8_0_fused(const q8fuse_host_seg* segs, int nsegs, int64_t row_bytes,
                            int64_t K, bool split_layout, cudaStream_t stream) {
    if (nsegs <= 0 || nsegs > FUSE_MAX_SEGS) return cudaErrorInvalidValue;
    if ((row_bytes % 4) != 0) return cudaErrorInvalidValue;
    q8fuse_params p{};
    int64_t total_rows = 0;
    for (int i = 0; i < nsegs; ++i) {
        if (segs[i].rows <= 0 || (segs[i].rows % FUSE_RPB) != 0) return cudaErrorInvalidValue;
        p.wbase[i] = segs[i].weights;
        p.act[i] = segs[i].act;
        p.out[i] = segs[i].out;
        p.rows[i] = segs[i].rows;
        p.row0[i] = static_cast<int>(total_rows);
        total_rows += segs[i].rows;
    }
    p.nsegs = nsegs;
    p.row_bytes = row_bytes;
    p.K = K;
    const int64_t act_bytes = (K/32) * 36;
    const int64_t shared = FUSE_RPB * row_bytes + act_bytes + 64;
    if (total_rows > (1ll << 31)) return cudaErrorInvalidValue;
    const int64_t blocks = (total_rows + FUSE_RPB - 1) / FUSE_RPB;
    (void)shared;
    bool k64_aligned = K == 64;
    if (k64_aligned) {
        for (int i = 0; i < nsegs; ++i) {
            if ((segs[i].rows % 128) != 0) k64_aligned = false;
        }
    }
    if (k64_aligned && !split_layout) {
        gemv_q8_0_fused_direct_k64_kernel<<<static_cast<unsigned>((total_rows + 127)/128), 256,
                                            0, stream>>>(p);
    } else if (split_layout) {
        gemv_q8_0_fused_direct_split_kernel<<<static_cast<unsigned>(blocks), FUSE_RPB * 32,
                                              0, stream>>>(p);
    } else {
        gemv_q8_0_fused_direct_kernel<<<static_cast<unsigned>(blocks), FUSE_RPB * 32,
                                        0, stream>>>(p);
    }
    return cudaGetLastError();
}

__global__ void gemv_q6_k_kernel(const uint8_t* __restrict__ W, int64_t row_bytes,
                                 const uint8_t* __restrict__ aq8, int64_t K,
                                 int64_t rows, float* __restrict__ out) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int64_t myrow = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (myrow >= rows) return;
    const uint8_t* wr = W + myrow * row_bytes;
    const int nb = static_cast<int>(K / 256);
    const int is = lane >> 4;
    float acc = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        const uint8_t* blk = wr + static_cast<int64_t>(sb) * 210;
        const uint16_t dbits = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
        const float d = fp16b_to_fp32(dbits);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = blk + h * 64;
            const uint8_t* qh = blk + 128 + h * 32;
            const int8_t* sch = sc + h * 8;
            const uint8_t qla = ql[lane];
            const uint8_t qlb = ql[lane + 32];
            const uint8_t qhv = qh[lane];
            const int q1 = static_cast<int>((qla & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((qlb & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((qla >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((qlb >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;
            const int u = sb * 8 + h * 4;
            const uint8_t* a0 = aq8 + static_cast<int64_t>(u + 0) * 36;
            const uint8_t* a1 = aq8 + static_cast<int64_t>(u + 1) * 36;
            const uint8_t* a2 = aq8 + static_cast<int64_t>(u + 2) * 36;
            const uint8_t* a3 = aq8 + static_cast<int64_t>(u + 3) * 36;
            const float da0 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(a0));
            const float da1 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(a1));
            const float da2 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(a2));
            const float da3 = fp16b_to_fp32(*reinterpret_cast<const uint16_t*>(a3));
            float s = 0.0f;
            s = fmaf(static_cast<float>(q1 * static_cast<int>(sch[is + 0]) * static_cast<int>(static_cast<int8_t>(a0[4 + lane]))), da0, s);
            s = fmaf(static_cast<float>(q2 * static_cast<int>(sch[is + 2]) * static_cast<int>(static_cast<int8_t>(a1[4 + lane]))), da1, s);
            s = fmaf(static_cast<float>(q3 * static_cast<int>(sch[is + 4]) * static_cast<int>(static_cast<int8_t>(a2[4 + lane]))), da2, s);
            s = fmaf(static_cast<float>(q4 * static_cast<int>(sch[is + 6]) * static_cast<int>(static_cast<int8_t>(a3[4 + lane]))), da3, s);
            acc = fmaf(d, s, acc);
        }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, m);
    if (lane == 0) out[myrow] = acc;
}

cudaError_t gemv_q6_k(const uint8_t* weights, int64_t row_bytes,
                      const uint8_t* aq8, int64_t K, int64_t rows, float* out,
                      cudaStream_t stream) {
    if (!weights || !aq8 || !out || rows <= 0 || K <= 0 || (K % 256) != 0) {
        return cudaErrorInvalidValue;
    }
    const unsigned blocks = static_cast<unsigned>((rows + 7) / 8);
    gemv_q6_k_kernel<<<blocks, 256, 0, stream>>>(weights, row_bytes, aq8, K, rows, out);
    return cudaGetLastError();
}

} // namespace ember::deviceexec::kernels
