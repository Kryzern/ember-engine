#include <cstdlib>
// Row-batched exact glue, convolution and attention kernels for prefill.
#include "batched_kernels.cuh"

#include "../serving/exec_snapshot/kernels/glue/glue_device.cuh"
#include "../serving/exec_snapshot/kernels/gguf/gguf_decode.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>

namespace ember::prefill::kernels {
namespace {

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

__device__ __forceinline__ void q4_32_to_h2x2(const uint8_t* hp, int lane, uint32_t& out0, uint32_t& out1) {
    const uint16_t nib4 = __ldg(reinterpret_cast<const uint16_t*>(hp) + lane);
    const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(hp + 64) + (lane >> 3))));
    const __half2 h0 = __floats2half2_rn(
        static_cast<float>(static_cast<int>(nib4 & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((nib4 >> 4) & 0xFu) - 8) * sc);
    const __half2 h1 = __floats2half2_rn(
        static_cast<float>(static_cast<int>((nib4 >> 8) & 0xFu) - 8) * sc,
        static_cast<float>(static_cast<int>((nib4 >> 12) & 0xFu) - 8) * sc);
    out0 = *reinterpret_cast<const uint32_t*>(&h0);
    out1 = *reinterpret_cast<const uint32_t*>(&h1);
}

constexpr int threads = 256;

inline int blocks_for(int64_t n, int block_threads = threads) {
    return static_cast<int>((n + block_threads - 1) / block_threads);
}

__device__ __forceinline__ double fma_f32_pair_f64(float a, float b, double acc) {
    return __fma_rn(static_cast<double>(a), static_cast<double>(b), acc);
}

__device__ __forceinline__ float fp16le_to_float(const uint8_t* p) {
    const uint16_t u = static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
    return ember::gguf::dev::fp16_bits_to_fp32(u);
}

__device__ __forceinline__ void quantize32_emit(float xv, int lane, uint8_t* ob) {
    float amax = fabsf(xv);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d = amax/127.0f;
    const int q = amax == 0.0f ? 0 : (int)roundf(xv/d);
    ob[4 + lane] = (uint8_t)(int8_t)q;
    int sum = q;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
    }
    if (lane == 0) {
        const __half hd = __float2half_rn(d);
        const __half hs = __float2half_rn(d*(float)sum);
        const uint16_t ud = *reinterpret_cast<const uint16_t*>(&hd);
        const uint16_t us = *reinterpret_cast<const uint16_t*>(&hs);
        ob[0] = (uint8_t)(ud & 0xFF); ob[1] = (uint8_t)(ud >> 8);
        ob[2] = (uint8_t)(us & 0xFF); ob[3] = (uint8_t)(us >> 8);
    }
}

__global__ void copy_rows_kernel(const float* src, int64_t ss, float* dst, int64_t ds,
                                 int64_t n, int rows) {
    const int64_t i = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n*(int64_t)rows) return;
    const int row = (int)(i/n);
    const int64_t col = i - (int64_t)row*n;
    dst[row*ds + col] = src[row*ss + col];
}

__global__ void broadcast3_rows_kernel(const float* src, float* dst, int64_t n, int rows) {
    const int64_t i = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n*(int64_t)rows) return;
    const int row = (int)(i/n);
    const int64_t col = i - (int64_t)row*n;
    const float v = src[row*n + col];
    float* o = dst + (int64_t)row*3*n + col;
    o[0] = v; o[n] = v; o[2*n] = v;
}

__global__ void control_apply_rows_kernel(const float* cur, const float* message,
                                          const float* gain, const float* forget,
                                          float* out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = tanhf(gain[i]);
    const float f = tanhf(forget[i]);
    const float retained = cur[i] - f*cur[i];
    const float injected = g*message[i];
    out[i] = retained + injected;
}

__global__ void dequant_embedding_rows_kernel(const uint8_t* weights, int64_t row_bytes,
                                              const int32_t* token_ids, float* out,
                                              int64_t n_embd, int rows) {
    const int64_t i = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_embd*(int64_t)rows) return;
    const int row = (int)(i/n_embd);
    const int64_t col = i - (int64_t)row*n_embd;
    const uint8_t* rb = weights + (int64_t)token_ids[row]*row_bytes;
    const uint8_t* bp = rb + (col/32)*34;
    const float d = fp16le_to_float(bp);
    const int q = (int)(int8_t)bp[2 + (col%32)];
    out[i] = d*(float)q;
}

__global__ void dequant_embedding_rows_q6_k_kernel(const uint8_t* weights, int64_t row_bytes,
                                                   const int32_t* token_ids, float* out,
                                                   int64_t n_embd, int rows) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd * (int64_t)rows) return;
    const int row = (int)(i / n_embd);
    const int64_t col = i - (int64_t)row * n_embd;
    const uint8_t* rb = weights + (int64_t)token_ids[row] * row_bytes;
    const int64_t sb = col >> 8;
    const int idx = (int)(col & 255);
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
    out[i] = d * (float)sc * (float)q6;
}

__global__ void rms_norm_rows_kernel(const float* x, const float* weight, float* out,
                                     int64_t n, float eps) {
    __shared__ float red[32];
    const int row = blockIdx.x;
    const float* xc = x + (int64_t)row*n;
    float* oc = out + (int64_t)row*n;
    const int64_t n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xc);
    float4* o4 = reinterpret_cast<float4*>(oc);
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = x4[i];
        part = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, part))));
    }
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    const float inv = rsqrtf(sum/(float)n + eps);
    if (weight) {
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const float4 w = w4[i];
            o4[i] = make_float4((v.x*inv)*w.x, (v.y*inv)*w.y, (v.z*inv)*w.z, (v.w*inv)*w.w);
        }
    } else {
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            o4[i] = make_float4(v.x*inv, v.y*inv, v.z*inv, v.w*inv);
        }
    }
}

__global__ void rms_norm3_multiw_rows_kernel(const float* x3, const float* w0,
                                             const float* w1, const float* w2,
                                             float* out3, int64_t width,
                                             int rows, float eps) {
    __shared__ float red[32];
    const int col = blockIdx.x;
    const int row = col/3;
    const int branch = col - row*3;
    if (row >= rows) return;
    const float* w = branch == 0 ? w0 : (branch == 1 ? w1 : w2);
    const float* xc = x3 + ((int64_t)row*3 + branch)*width;
    float* oc = out3 + ((int64_t)row*3 + branch)*width;
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < width; i += blockDim.x) part += xc[i]*xc[i];
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    const float inv = 1.0f/sqrtf(sum/(float)width + eps);
    for (int64_t i = threadIdx.x; i < width; i += blockDim.x) oc[i] = (xc[i]*inv)*w[i];
}

__global__ void rms_norm_dual_rows_kernel(const float* x, float* xout,
                                          const float* m, float* mout,
                                          int64_t width, int branch_count,
                                          int rows, float eps) {
    __shared__ float red[32];
    const int col = blockIdx.x;
    const int pair = col/2;
    const bool second = (col & 1) != 0;
    const int row = pair/branch_count;
    const int branch = pair - row*branch_count;
    if (row >= rows) return;
    const int64_t off = ((int64_t)row*branch_count + branch)*width;
    const float* xc = (second ? m : x) + off;
    float* oc = (second ? mout : xout) + off;
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < width; i += blockDim.x) part += xc[i]*xc[i];
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    const float inv = 1.0f/sqrtf(sum/(float)width + eps);
    for (int64_t i = threadIdx.x; i < width; i += blockDim.x) oc[i] = xc[i]*inv;
}

__global__ void quantize_q8_rows_kernel(const float* x, int64_t n, int rows, uint8_t* out) {
    const int lane = (int)(threadIdx.x & 31);
    const int64_t warp = ((int64_t)blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int64_t units = n/32;
    if (warp >= units*(int64_t)rows) return;
    const int row = (int)(warp/units);
    const int64_t unit = warp - (int64_t)row*units;
    const int64_t act_bytes = units*36;
    const float xv = x[(int64_t)row*n + unit*32 + lane];
    quantize32_emit(xv, lane, out + (int64_t)row*act_bytes + unit*36);
}

__global__ void quantize_q8_pairs_rows_kernel(const float* xn, const float* mn,
                                              int64_t width, int branch_count,
                                              int rows, uint8_t* out) {
    const int lane = (int)(threadIdx.x & 31);
    const int64_t warp = ((int64_t)blockIdx.x*blockDim.x + threadIdx.x) >> 5;
    const int64_t units_per_branch = (2*width)/32;
    const int64_t units_row = units_per_branch*branch_count;
    if (warp >= units_row*(int64_t)rows) return;
    const int row = (int)(warp/units_row);
    const int64_t rw = warp - (int64_t)row*units_row;
    const int branch = (int)(rw/units_per_branch);
    const int64_t unit = rw - (int64_t)branch*units_per_branch;
    const bool second = unit >= width/32;
    const int64_t local_unit = second ? unit - width/32 : unit;
    const int64_t base = ((int64_t)row*branch_count + branch)*width + local_unit*32 + lane;
    const float xv = (second ? mn : xn)[base];
    const int64_t act_branch = units_per_branch*36;
    quantize32_emit(xv, lane, out + ((int64_t)row*branch_count + branch)*act_branch + unit*36);
}

constexpr int MIX_OUT_SLICES = 4;
constexpr int MIX_MAX_STATES = 8;
struct mix_args_rows { const float* states[MIX_MAX_STATES]; };

// Vectorized float4 mix_depth_rows with pre-multiplied scales[s].
__global__ void mix_depth_rows_kernel(mix_args_rows args, int n_states,
                                      int64_t state_row_stride, const float* query,
                                      float* out, int64_t n_embd, int64_t n_queries) {
    __shared__ float inv_rms[MIX_MAX_STATES];
    __shared__ float scores[MIX_MAX_STATES];
    __shared__ float scales[MIX_MAX_STATES];
    __shared__ float square_parts[MIX_MAX_STATES*8];
    __shared__ float dot_parts[MIX_MAX_STATES*8];
    const int64_t row = blockIdx.x/MIX_OUT_SLICES;
    const int slice = (int)(blockIdx.x%MIX_OUT_SLICES);
    const int64_t qi = blockIdx.y;
    const int64_t n4 = n_embd >> 2;
    const float4* qp4 = reinterpret_cast<const float4*>(query + qi*n_embd);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int warps_per_state = n_warps/n_states > 0 ? n_warps/n_states : 1;
    const int s = warp%n_states;
    const int segment = warp/n_states;
    if (segment < warps_per_state) {
        const float4* x4 = reinterpret_cast<const float4*>(args.states[s] + row*(s == n_states - 1 ? n_embd : state_row_stride));
        const int64_t begin = (n4*segment)/warps_per_state;
        const int64_t end = (n4*(segment + 1))/warps_per_state;
        float square_part = 0.0f;
        float dot_part = 0.0f;
        for (int64_t i = begin + lane; i < end; i += 32) {
            const float4 xv = x4[i];
            const float4 qv = qp4[i];
            square_part = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, square_part))));
            dot_part = fmaf(xv.x, qv.x, fmaf(xv.y, qv.y, fmaf(xv.z, qv.z, fmaf(xv.w, qv.w, dot_part))));
        }
        square_part = ember::ops::cuda::detail::warp_sum(square_part);
        dot_part = ember::ops::cuda::detail::warp_sum(dot_part);
        if (lane == 0) {
            square_parts[s*8 + segment] = square_part;
            dot_parts[s*8 + segment] = dot_part;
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
        const float ir = rsqrtf(square_sum/(float)n_embd + 1e-6f);
        inv_rms[threadIdx.x] = ir;
        scores[threadIdx.x] = (dot*ir)*rsqrtf((float)n_embd);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = scores[0];
        for (int s2 = 1; s2 < n_states; ++s2) mx = fmaxf(mx, scores[s2]);
        float sum = 0.0f;
        float p[MIX_MAX_STATES];
        for (int s2 = 0; s2 < n_states; ++s2) {
            p[s2] = expf(scores[s2] - mx);
            sum += p[s2];
        }
        const float inv = 1.0f/sum;
        for (int s2 = 0; s2 < n_states; ++s2) scales[s2] = (p[s2]*inv)*inv_rms[s2];
    }
    __syncthreads();
    float4* op4 = reinterpret_cast<float4*>(out + row*n_embd*n_queries + qi*n_embd);
    const int64_t obegin = (n4*slice)/MIX_OUT_SLICES;
    const int64_t oend = (n4*(slice + 1))/MIX_OUT_SLICES;
    for (int64_t i = obegin + threadIdx.x; i < oend; i += blockDim.x) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s2 = 0; s2 < n_states; ++s2) {
            const float sc = scales[s2];
            const float4 xv = reinterpret_cast<const float4*>(args.states[s2] + row*(s2 == n_states - 1 ? n_embd : state_row_stride))[i];
            acc.x = fmaf(sc, xv.x, acc.x);
            acc.y = fmaf(sc, xv.y, acc.y);
            acc.z = fmaf(sc, xv.z, acc.z);
            acc.w = fmaf(sc, xv.w, acc.w);
        }
        op4[i] = acc;
    }
}

__device__ __forceinline__ void conv_rows_commit_one(
        const float* cur, float* past, const float* weight, const float* dynamic,
        int64_t dynamic_row_stride, int64_t n_heads, float* out,
        const float* residual, float* residual_out, const float* snapshot_src,
        float* snapshot_dst, float* final_out, int64_t channels, int rows, int64_t c,
        float* past_hist, int64_t hist_stride) {
    float p0 = past[0 + c*3];
    float p1 = past[1 + c*3];
    float p2 = past[2 + c*3];
    const float scale = 1.0f/sqrtf((float)((dynamic ? 2 : 1)*4 + 1));
    for (int row = 0; row < rows; ++row) {
        const float x0 = p0;
        const float x1 = p1;
        const float x2 = p2;
        const float x3 = cur[row*channels + c];
        float acc = 0.0f;
        acc += x0*weight[0 + c*4];
        acc += x1*weight[1 + c*4];
        acc += x2*weight[2 + c*4];
        acc += x3*weight[3 + c*4];
        if (dynamic) {
            const int64_t channels_per_head = channels/n_heads;
            const int64_t head = c/channels_per_head;
            const float* dyn = dynamic + row*dynamic_row_stride;
            acc += dyn[0 + head*4]*x3;
            acc += dyn[1 + head*4]*x2;
            acc += dyn[2 + head*4]*x1;
            acc += dyn[3 + head*4]*x0;
        }
        const float result = (x3 + acc)*scale;
        const int64_t oi = row*channels + c;
        if (out) out[oi] = result;
        if (residual && residual_out) residual_out[oi] = residual[oi] + result;
        if (snapshot_src && snapshot_dst) snapshot_dst[oi] = snapshot_src[oi];
        if (final_out) final_out[oi] = result;
        p0 = p1; p1 = p2; p2 = x3;
        if (past_hist) {
            float* ph = past_hist + (int64_t)row * hist_stride;
            ph[0 + c*3] = p0;
            ph[1 + c*3] = p1;
            ph[2 + c*3] = p2;
        }
    }
    past[0 + c*3] = p0;
    past[1 + c*3] = p1;
    past[2 + c*3] = p2;
}

// [pf-S3] Row-parallel short conv. Thread (row, c) rebuilds x[row-3..row] from `past` (for t<0) or `cur`,
// then runs the exact arithmetic of conv_rows_commit_one for that row. `past` is only read here and is
// rewritten afterwards by conv_past_update_kernel (separate launch, so no read/write race).
__device__ __forceinline__ float conv_x_at(const float* cur, const float* past, int64_t channels, int64_t c, int t) {
    return t >= 0 ? cur[(int64_t)t*channels + c] : past[(3 + t) + c*3];
}

__device__ __forceinline__ void conv_row_parallel_one(
        const float* cur, const float* past, const float* weight, const float* dynamic,
        int64_t dynamic_row_stride, int64_t n_heads, float* out,
        const float* residual, float* residual_out, const float* snapshot_src,
        float* snapshot_dst, float* final_out, int64_t channels, int row, int64_t c,
        float* past_hist, int64_t hist_stride) {
    const float scale = 1.0f/sqrtf((float)((dynamic ? 2 : 1)*4 + 1));
    const float x0 = conv_x_at(cur, past, channels, c, row - 3);
    const float x1 = conv_x_at(cur, past, channels, c, row - 2);
    const float x2 = conv_x_at(cur, past, channels, c, row - 1);
    const float x3 = cur[(int64_t)row*channels + c];
    float acc = 0.0f;
    acc += x0*weight[0 + c*4];
    acc += x1*weight[1 + c*4];
    acc += x2*weight[2 + c*4];
    acc += x3*weight[3 + c*4];
    if (dynamic) {
        const int64_t channels_per_head = channels/n_heads;
        const int64_t head = c/channels_per_head;
        const float* dyn = dynamic + row*dynamic_row_stride;
        acc += dyn[0 + head*4]*x3;
        acc += dyn[1 + head*4]*x2;
        acc += dyn[2 + head*4]*x1;
        acc += dyn[3 + head*4]*x0;
    }
    const float result = (x3 + acc)*scale;
    const int64_t oi = (int64_t)row*channels + c;
    if (out) out[oi] = result;
    if (residual && residual_out) residual_out[oi] = residual[oi] + result;
    if (snapshot_src && snapshot_dst) snapshot_dst[oi] = snapshot_src[oi];
    if (final_out) final_out[oi] = result;
    if (past_hist) {
        float* ph = past_hist + (int64_t)row * hist_stride;
        ph[0 + c*3] = x1;
        ph[1 + c*3] = x2;
        ph[2 + c*3] = x3;
    }
}

__global__ void conv_rows_parallel_kernel(
        const float* cur, const float* past, const float* weight, const float* dynamic,
        int64_t dynamic_row_stride, int64_t n_heads, float* out,
        const float* residual, float* residual_out, const float* snapshot_src,
        float* snapshot_dst, float* final_out, int64_t channels,
        float* past_hist, int64_t hist_stride) {
    const int64_t c = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= channels) return;
    conv_row_parallel_one(cur, past, weight, dynamic, dynamic_row_stride, n_heads, out, residual,
                          residual_out, snapshot_src, snapshot_dst, final_out, channels,
                          (int)blockIdx.y, c, past_hist, hist_stride);
}

__global__ void conv_rows_parallel_pair_kernel(
        const float* cur0, const float* past0, const float* cur1, const float* past1,
        const float* weight0, const float* dynamic0, const float* weight1,
        const float* dynamic1, int64_t dynamic_row_stride, float* out0, float* out1,
        int64_t n_heads, int64_t channels,
        float* past_hist0, float* past_hist1, int64_t hist_stride) {
    const int64_t tid = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= 2*channels) return;
    const bool second = tid >= channels;
    const int64_t c = second ? tid - channels : tid;
    conv_row_parallel_one(second ? cur1 : cur0, second ? past1 : past0,
                          second ? weight1 : weight0, second ? dynamic1 : dynamic0,
                          dynamic_row_stride, n_heads, second ? out1 : out0,
                          nullptr, nullptr, nullptr, nullptr, nullptr,
                          channels, (int)blockIdx.y, c, second ? past_hist1 : past_hist0, hist_stride);
}

// past <- x[rows-3], x[rows-2], x[rows-1] (reading the old past for t < 0), one thread per channel.
__global__ void conv_past_update_kernel(const float* cur0, float* past0, const float* cur1, float* past1,
                                        int64_t channels, int rows) {
    const int64_t tid = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t total = cur1 ? 2*channels : channels;
    if (tid >= total) return;
    const bool second = tid >= channels;
    const int64_t c = second ? tid - channels : tid;
    const float* cur = second ? cur1 : cur0;
    float* past = second ? past1 : past0;
    const float n0 = conv_x_at(cur, past, channels, c, rows - 3);
    const float n1 = conv_x_at(cur, past, channels, c, rows - 2);
    const float n2 = conv_x_at(cur, past, channels, c, rows - 1);
    past[0 + c*3] = n0;
    past[1 + c*3] = n1;
    past[2 + c*3] = n2;
}

__global__ void conv_state_rows_commit_kernel(
        const float* cur, float* past, const float* weight, const float* dynamic,
        int64_t dynamic_row_stride, int64_t n_heads, float* out,
        const float* residual, float* residual_out, const float* snapshot_src,
        float* snapshot_dst, float* final_out, int64_t channels, int rows,
        float* past_hist, int64_t hist_stride) {
    const int64_t c = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= channels) return;
    conv_rows_commit_one(cur, past, weight, dynamic, dynamic_row_stride, n_heads,
                         out, residual, residual_out, snapshot_src, snapshot_dst,
                         final_out, channels, rows, c, past_hist, hist_stride);
}

__global__ void conv_state_rows_commit_pair_kernel(
        const float* cur0, float* past0, const float* cur1, float* past1,
        const float* weight0, const float* dynamic0, const float* weight1,
        const float* dynamic1, int64_t dynamic_row_stride, float* out0, float* out1,
        int64_t n_heads, int64_t channels, int rows,
        float* past_hist0, float* past_hist1, int64_t hist_stride) {
    const int64_t tid = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= 2*channels) return;
    const bool second = tid >= channels;
    const int64_t c = second ? tid - channels : tid;
    conv_rows_commit_one(second ? cur1 : cur0, second ? past1 : past0,
                         second ? weight1 : weight0, second ? dynamic1 : dynamic0,
                         dynamic_row_stride, n_heads, second ? out1 : out0,
                         nullptr, nullptr, nullptr, nullptr, nullptr,
                         channels, rows, c, second ? past_hist1 : past_hist0, hist_stride);
}

__global__ void conv_state_streams_kernel(
        const float* cur, float* past, const float* weight, const float* dynamic,
        int64_t dynamic_row_stride, int64_t n_heads, float* out,
        const float* residual, float* residual_out, const float* snapshot_src,
        float* snapshot_dst, float* final_out, int64_t channels, int rows,
        int64_t stream_conv_stride) {
    const int64_t c = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    const int row = (int)blockIdx.y;
    if (c >= channels || row >= rows) return;
    float* p = past + (int64_t)row * stream_conv_stride;
    const float* cur_r = cur + (int64_t)row * channels;
    const float* dyn_r = dynamic ? (dynamic + (int64_t)row * dynamic_row_stride) : nullptr;
    float* out_r = out ? (out + (int64_t)row * channels) : nullptr;
    const float* res_r = residual ? (residual + (int64_t)row * channels) : nullptr;
    float* res_out_r = residual_out ? (residual_out + (int64_t)row * channels) : nullptr;
    const float* snap_src_r = snapshot_src ? (snapshot_src + (int64_t)row * channels) : nullptr;
    float* snap_dst_r = snapshot_dst ? (snapshot_dst + (int64_t)row * channels) : nullptr;
    float* fin_r = final_out ? (final_out + (int64_t)row * channels) : nullptr;
    conv_rows_commit_one(cur_r, p, weight, dyn_r, dynamic_row_stride, n_heads,
                         out_r, res_r, res_out_r, snap_src_r, snap_dst_r,
                         fin_r, channels, 1, c, nullptr, 0);
}

__global__ void conv_state_streams_pair_kernel(
        const float* cur0, float* past0, const float* cur1, float* past1,
        const float* weight0, const float* dynamic0, const float* weight1,
        const float* dynamic1, int64_t dynamic_row_stride, float* out0, float* out1,
        int64_t n_heads, int64_t channels, int rows, int64_t stream_conv_stride) {
    const int64_t tid = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    const int row = (int)blockIdx.y;
    if (tid >= 2*channels || row >= rows) return;
    const bool second = tid >= channels;
    const int64_t c = second ? tid - channels : tid;
    const float* cur_r = (second ? cur1 : cur0) + (int64_t)row * channels;
    float* p = (second ? past1 : past0) + (int64_t)row * stream_conv_stride;
    const float* dyn = second ? dynamic1 : dynamic0;
    const float* dyn_r = dyn ? (dyn + (int64_t)row * dynamic_row_stride) : nullptr;
    float* out_r = (second ? out1 : out0) + (int64_t)row * channels;
    conv_rows_commit_one(cur_r, p, second ? weight1 : weight0, dyn_r,
                         dynamic_row_stride, n_heads, out_r,
                         nullptr, nullptr, nullptr, nullptr, nullptr,
                         channels, 1, c, nullptr, 0);
}

// Multi-row attention conditioning. One block is one (position, q/k/v/r head column).
__global__ void attention_conditioning_rows_kernel(
        const float* q, const float* k, const float* v, const float* r,
        const float* q_clip, const float* rel_clip,
        float* q_out, float* k_out, float* v_out, float* r_out,
        int64_t head_dim, int64_t n_head, int64_t n_head_kv, int64_t n_rel,
        float qk_threshold, float rel_threshold, float rms_eps,
        bool is_global, const int64_t* base_pos, float log_floor, float log_alpha,
        uint8_t* k_state, uint8_t* v_state, int64_t* pos_state, int64_t ring_capacity,
        int rows, int64_t stream_kv_stride, int64_t stream_pos_stride) {
    __shared__ float red[32];
    const int64_t cols = 2*n_head + 2*n_head_kv;
    const int64_t row = blockIdx.x/cols;
    const int64_t rem = blockIdx.x%cols;
    if (row >= rows) return;
    const int64_t q_len = head_dim*n_head;
    const int64_t kv_len = head_dim*n_head_kv;
    const int64_t r_len = n_rel*n_head;
    const int64_t pos = (stream_kv_stride > 0) ? *base_pos : (*base_pos + row);
    float tau = 1.0f;
    if (is_global) {
        float x = (float)pos;
        x = x*1.0f + 1.0f;
        x = x*(1.0f/log_floor);
        x = x < 1.0f ? 1.0f : x;
        x = logf(x);
        tau = x*log_alpha + 1.0f;
    }
    const float* x = nullptr;
    const float* scale = nullptr;
    float* outp = nullptr;
    int64_t len = 0;
    float threshold = 0.0f;
    bool clip = true;
    bool apply_tau = false;
    if (rem < n_head) {
        const int64_t h = rem;
        x = q + row*q_len + h*head_dim;
        outp = q_out + row*q_len + h*head_dim;
        scale = q_clip ? q_clip + h*head_dim : nullptr;
        len = head_dim; threshold = qk_threshold; apply_tau = is_global;
    } else if (rem < n_head + n_head_kv) {
        const int64_t h = rem - n_head;
        x = k + row*kv_len + h*head_dim;
        outp = k_out + row*kv_len + h*head_dim;
        len = head_dim; threshold = qk_threshold;
    } else if (rem < n_head + 2*n_head_kv) {
        const int64_t h = rem - n_head - n_head_kv;
        x = v + row*kv_len + h*head_dim;
        outp = v_out + row*kv_len + h*head_dim;
        len = head_dim; clip = false;
    } else {
        const int64_t h = rem - n_head - 2*n_head_kv;
        x = r + row*r_len + h*n_rel;
        outp = r_out + row*r_len + h*n_rel;
        scale = rel_clip ? rel_clip + h*n_rel : nullptr;
        len = n_rel; threshold = rel_threshold; apply_tau = is_global;
    }
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
        const float y = scale ? x[i]*scale[i] : x[i];
        part += y*y;
    }
    const float sum = ember::ops::cuda::detail::block_sum(part, red);
    if (clip) {
        const float inv = 1.0f/fmaxf(sqrtf(sum), threshold);
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
            float y = scale ? x[i]*scale[i] : x[i];
            y = y*inv;
            y = y*threshold;
            if (apply_tau) y = y*tau;
            outp[i] = y;
        }
    } else {
        const float inv = 1.0f/sqrtf(sum/(float)len + rms_eps);
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) outp[i] = x[i]*inv;
    }
    if (k_state != nullptr && rem >= n_head && rem < n_head + 2*n_head_kv) {
        const bool is_v = rem >= n_head + n_head_kv;
        const int64_t hh = is_v ? rem - n_head - n_head_kv : rem - n_head;
        const int64_t slot = pos%ring_capacity;
        uint8_t* state = (is_v ? v_state : k_state) + row * stream_kv_stride;
        if (is_global && head_dim == 128) {
            uint8_t* hp = state + slot * (n_head_kv * 72) + hh * 72;
            const float val = outp[threadIdx.x];
            float amax = fabsf(val);
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 7.0f)) : 1.0f;
            const float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int q = __float2int_rn(val * inv_sc);
            q = (q < -7) ? -7 : ((q > 7) ? 7 : q);
            const uint32_t u = static_cast<uint32_t>(q + 8);
            const uint32_t u_hi = __shfl_xor_sync(0xFFFFFFFFu, u, 1);
            const int g32 = (int)(threadIdx.x >> 5);
            const int lane = (int)(threadIdx.x & 31);
            if ((lane & 1) == 0) hp[g32 * 16 + (lane >> 1)] = static_cast<uint8_t>(u | (u_hi << 4));
            if (lane == 0) reinterpret_cast<uint16_t*>(hp + 64)[g32] = __half_as_ushort(__float2half(sc));
        } else {
            for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
                state[slot*kv_len + hh*head_dim + i] = f32_to_fp8_e4m3(outp[i]);
            }
        }
        if (!is_v && hh == 0 && threadIdx.x == 0) pos_state[row * stream_pos_stride + slot] = pos;
    }
}

__global__ void attention_bias_table_rows_kernel(const float* rel_bias, const float* r,
                                                 const float* sinks, float* table,
                                                 int64_t n_rel, int32_t extent,
                                                 int64_t n_head, const int64_t* base_pos,
                                                 int rows, bool multi_stream) {
    const int64_t cols = (int64_t)extent + 1;
    const int64_t idx = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= cols*n_head*rows) return;
    const int64_t dcol = idx%cols;
    const int64_t hrow = idx/cols;
    const int64_t h = hrow%n_head;
    const int64_t row = hrow/n_head;
    const int64_t pos = multi_stream ? *base_pos : (*base_pos + row);
    const int64_t limit = pos < (int64_t)extent ? pos : (int64_t)extent;
    if (dcol > limit) return;
    const float* rp = r + row*n_rel*n_head;
    const float* sp = sinks + row*n_head;
    float acc = 0.0f;
    if (dcol < extent) {
        const float* rb = rel_bias + dcol*n_rel;
        const float* rh = rp + h*n_rel;
        int64_t i = 0;
        for (; i + 4 <= n_rel; i += 4) {
            const float4 b4 = *reinterpret_cast<const float4*>(rb + i);
            const float4 r4 = *reinterpret_cast<const float4*>(rh + i);
            acc = fmaf(b4.x, r4.x, fmaf(b4.y, r4.y, fmaf(b4.z, r4.z, fmaf(b4.w, r4.w, acc))));
        }
        for (; i < n_rel; ++i) acc = fmaf(rb[i], rh[i], acc);
    }
    table[(row*n_head + h)*cols + dcol] = acc - sp[h];
}

// Coalesced rel_bias-shared bias table kernel for M <= 16 (verify_spec):
// 1 CTA per dcol loads rel_bias[dcol, 0..n_rel-1] ONCE into SMEM (192x fewer rel_bias DRAM reads!).
__global__ void attention_bias_table_dcol_kernel(const float* __restrict__ rel_bias,
                                                 const float* __restrict__ r,
                                                 const float* __restrict__ sinks,
                                                 float* __restrict__ table,
                                                 int64_t n_rel, int32_t extent,
                                                 int64_t n_head, const int64_t* __restrict__ base_pos,
                                                 int rows, bool multi_stream) {
    const int64_t dcol = blockIdx.x;
    const int64_t cols = (int64_t)extent + 1;
    if (dcol >= cols) return;
    const int64_t bpos = *base_pos;
    const int64_t max_pos = multi_stream ? bpos : (bpos + rows - 1);
    const int64_t max_limit = max_pos < (int64_t)extent ? max_pos : (int64_t)extent;
    if (dcol > max_limit) return;

    __shared__ float sm_rb[128];
    if (dcol < extent) {
        for (int i = threadIdx.x; i < n_rel; i += blockDim.x) {
            sm_rb[i] = rel_bias[dcol * n_rel + i];
        }
    }
    __syncthreads();

    const int total = (int)(rows * n_head);
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int h = idx % (int)n_head;
        const int row = idx / (int)n_head;
        const int64_t pos = multi_stream ? bpos : (bpos + row);
        const int64_t limit = pos < (int64_t)extent ? pos : (int64_t)extent;
        if (dcol > limit) continue;
        float acc = 0.0f;
        if (dcol < extent) {
            const float* rh = r + ((int64_t)row * n_head + h) * n_rel;
            int64_t i = 0;
            for (; i + 4 <= n_rel; i += 4) {
                const float4 r4 = *reinterpret_cast<const float4*>(rh + i);
                acc = fmaf(sm_rb[i + 0], r4.x, fmaf(sm_rb[i + 1], r4.y, fmaf(sm_rb[i + 2], r4.z, fmaf(sm_rb[i + 3], r4.w, acc))));
            }
            for (; i < n_rel; ++i) acc = fmaf(sm_rb[i], rh[i], acc);
        }
        table[((int64_t)row * n_head + h) * cols + dcol] = acc - sinks[(int64_t)row * n_head + h];
    }
}

// Fast FP8-E4M3 KV FP32 single-pass online-softmax attention scan across rows.
__global__ void attention_scan_rows_kernel(
        const float* q, const uint8_t* k_state, const uint8_t* v_state,
        const float* bias_table, float* scores_scratch, float* out,
        const float* gate, uint8_t* q8_out, const int64_t* base_pos, bool swa,
        int64_t ring_capacity, int64_t window, int32_t extent, int64_t head_dim,
        int64_t n_head, int64_t n_head_kv, int64_t score_stride, int rows,
        int64_t stream_kv_stride) {
    (void)scores_scratch;
    (void)score_stride;
    const int64_t h = blockIdx.x % n_head;
    const int64_t row = blockIdx.x / n_head;
    if (row >= rows) return;
    const uint8_t* ks_row = k_state + row * stream_kv_stride;
    const uint8_t* vs_row = v_state + row * stream_kv_stride;
    const int64_t group = n_head / n_head_kv;
    const int64_t kvh = h / group;
    const int64_t d = head_dim;
    const int64_t kv_rows = d * n_head_kv;
    const int64_t pos = (stream_kv_stride > 0) ? *base_pos : (*base_pos + row);
    int64_t count = pos + 1;
    if (swa && count > window) count = window;
    const int64_t first = pos + 1 - count;
    const float scale = rsqrtf((float)d);
    const float* qp = q + row * d * n_head;
    const float* bp = bias_table + (row * n_head + h) * ((int64_t)extent + 1);
    const float* gp = gate + row * d * n_head;
    float* op = out + row * d * n_head;
    uint8_t* q8p = q8_out + row * ((d * n_head / 32) * 36);

    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    const int nwarps = (int)(blockDim.x >> 5);

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float4 sm_acc[8][32];
    __shared__ float sm_out[128];

    const float4 qv = reinterpret_cast<const float4*>(qp + h * 128)[lane];
    float m_w = -INFINITY;
    float l_w = 0.0f;
    float4 acc_w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int64_t j = warp; j < count; j += nwarps) {
        const int64_t cell_pos = first + j;
        const int64_t slot = cell_pos % ring_capacity;
        float4 kv, vv;
        if (!swa && d == 128) {
            const int64_t kv_off = slot * (n_head_kv * 72) + kvh * 72;
            kv = q4_32_to_f32(ks_row + kv_off, lane);
            vv = q4_32_to_f32(vs_row + kv_off, lane);
        } else {
            const int64_t kv_off = slot * kv_rows + kvh * 128;
            kv = fp8x4_e4m3_to_f32(reinterpret_cast<const uint32_t*>(ks_row + kv_off)[lane]);
            vv = fp8x4_e4m3_to_f32(__ldg(reinterpret_cast<const uint32_t*>(vs_row + kv_off) + lane));
        }
        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        const int64_t distance = pos - cell_pos;
        const int32_t rel = (distance >= 0 && distance < extent) ? (int32_t)distance : extent;
        const float score = dot * scale + bp[rel];
        if (score > m_w) {
            const float alpha = (m_w == -INFINITY) ? 0.0f : __expf(m_w - score);
            l_w = fmaf(l_w, alpha, 1.0f);
            acc_w.x = fmaf(acc_w.x, alpha, vv.x);
            acc_w.y = fmaf(acc_w.y, alpha, vv.y);
            acc_w.z = fmaf(acc_w.z, alpha, vv.z);
            acc_w.w = fmaf(acc_w.w, alpha, vv.w);
            m_w = score;
        } else {
            const float p = __expf(score - m_w);
            l_w += p;
            acc_w.x = fmaf(p, vv.x, acc_w.x);
            acc_w.y = fmaf(p, vv.y, acc_w.y);
            acc_w.z = fmaf(p, vv.z, acc_w.z);
            acc_w.w = fmaf(p, vv.w, acc_w.w);
        }
    }

    if (lane == 0) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    sm_acc[warp][lane] = acc_w;
    __syncthreads();

    if (warp == 0) {
        float gm = 0.0f; // implicit sink at score 0.0f
        for (int w = 0; w < nwarps; ++w) gm = fmaxf(gm, sm_m[w]);
        float gl = __expf(-gm);
        float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int w = 0; w < nwarps; ++w) {
            if (sm_m[w] > -INFINITY) {
                const float sc = __expf(sm_m[w] - gm);
                gl = fmaf(sm_l[w], sc, gl);
                const float4 a = sm_acc[w][lane];
                gacc.x = fmaf(a.x, sc, gacc.x);
                gacc.y = fmaf(a.y, sc, gacc.y);
                gacc.z = fmaf(a.z, sc, gacc.z);
                gacc.w = fmaf(a.w, sc, gacc.w);
            }
        }
        const float inv_l = 1.0f / gl;
        gacc.x *= inv_l; gacc.y *= inv_l; gacc.z *= inv_l; gacc.w *= inv_l;
        reinterpret_cast<float4*>(op + h * 128)[lane] = gacc;
        reinterpret_cast<float4*>(sm_out)[lane] = gacc;
    }
    __syncthreads();

    if (threadIdx.x < 128) {
        const int64_t i = threadIdx.x;
        const int64_t gi = i + h * 128;
        const float xv = sm_out[i] * (1.0f / (1.0f + __expf(-gp[gi])));
        quantize32_emit(xv, lane, q8p + (gi >> 5) * 36);
    }
}

// Winning 8-row S=8 Split-K KV-shared FlashDecoding for M <= 8 speculative verification (D=128).
// Stage 1: grid = (n_head, 8 splits) -> 192 CTAs filling all 70 SMs, 8x fewer KV reads + fast score > m_w softmax.
__global__ void attention_scan_m8_splitk_part_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ k_state,
        const uint8_t* __restrict__ v_state, const float* __restrict__ bias_table,
        float* __restrict__ scratch, const int64_t* __restrict__ base_pos, bool swa,
        int64_t ring_capacity, int64_t window, int32_t extent,
        int64_t n_head, int64_t n_head_kv, int rows) {
    constexpr int SPLITS = 8;
    const int64_t h = blockIdx.x;
    const int sp = (int)blockIdx.y;
    if (h >= n_head || sp >= SPLITS) return;
    const int64_t group = n_head / n_head_kv;
    const int64_t kvh = h / group;
    const int64_t kv_rows = 128 * n_head_kv;
    const int64_t bpos = *base_pos;
    const float scale = 0.08838834764831845f; // rsqrtf(128.0f)

    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5);
    constexpr int nwarps = 4;

    int64_t first_global = 0;
    if (swa && (bpos + 1) > window) first_global = bpos + 1 - window;
    const int64_t count_union = (bpos + rows - 1) + 1 - first_global;
    const int64_t count_split = (bpos + 8) - first_global;
    const int64_t chunk = (count_split + SPLITS - 1) / SPLITS;
    const int64_t j_start = (int64_t)sp * chunk;
    const int64_t j_end = (j_start + chunk < count_union) ? (j_start + chunk) : count_union;

    float4 qv[8];
    float m_w[8];
    float l_w[8];
    float4 acc_w[8];
    int64_t pos_r[8];
    int64_t first_r[8];
    const float* bp_r[8];
    const int64_t bias_stride = (int64_t)extent + 1;

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        m_w[r] = -INFINITY;
        l_w[r] = 0.0f;
        acc_w[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < rows) {
            qv[r] = reinterpret_cast<const float4*>(q + ((int64_t)r * n_head + h) * 128)[lane];
            const int64_t pr = bpos + r;
            pos_r[r] = pr;
            int64_t cnt = pr + 1;
            if (swa && cnt > window) cnt = window;
            first_r[r] = pr + 1 - cnt;
            bp_r[r] = bias_table + ((int64_t)r * n_head + h) * bias_stride;
        } else {
            qv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            pos_r[r] = -1;
            first_r[r] = 0;
            bp_r[r] = nullptr;
        }
    }

    const bool pow2_ring = (ring_capacity & (ring_capacity - 1)) == 0;
    const int64_t ring_mask = ring_capacity - 1;
    for (int64_t j = j_start + warp; j < j_end; j += nwarps) {
        const int64_t cell_pos = first_global + j;
        const int64_t slot = !swa ? cell_pos : (pow2_ring ? (cell_pos & ring_mask) : (cell_pos % ring_capacity));
        const int64_t kv_off = slot * kv_rows + kvh * 128;
        const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(k_state + kv_off) + lane);
        const float4 kv = fp8x4_e4m3_to_f32(k4);
        const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(v_state + kv_off) + lane);
        const float4 vv = fp8x4_e4m3_to_f32(v4);

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r >= rows) break;
            if (cell_pos < first_r[r] || cell_pos > pos_r[r]) continue;
            float dot = fmaf(qv[r].x, kv.x, fmaf(qv[r].y, kv.y, fmaf(qv[r].z, kv.z, qv[r].w * kv.w)));
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
            const int64_t dist = pos_r[r] - cell_pos;
            const int32_t rel = (dist >= 0 && dist < extent) ? (int32_t)dist : extent;
            const float score = dot * scale + bp_r[r][rel];
            if (score > m_w[r]) {
                const float alpha = (m_w[r] == -INFINITY) ? 0.0f : __expf(m_w[r] - score);
                l_w[r] = fmaf(l_w[r], alpha, 1.0f);
                acc_w[r].x = fmaf(acc_w[r].x, alpha, vv.x);
                acc_w[r].y = fmaf(acc_w[r].y, alpha, vv.y);
                acc_w[r].z = fmaf(acc_w[r].z, alpha, vv.z);
                acc_w[r].w = fmaf(acc_w[r].w, alpha, vv.w);
                m_w[r] = score;
            } else {
                const float p = __expf(score - m_w[r]);
                l_w[r] += p;
                acc_w[r].x = fmaf(p, vv.x, acc_w[r].x);
                acc_w[r].y = fmaf(p, vv.y, acc_w[r].y);
                acc_w[r].z = fmaf(p, vv.z, acc_w[r].z);
                acc_w[r].w = fmaf(p, vv.w, acc_w[r].w);
            }
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float4 sm_acc[4][32];

    for (int r = 0; r < rows; ++r) {
        if (lane == 0) { sm_m[warp] = m_w[r]; sm_l[warp] = l_w[r]; }
        sm_acc[warp][lane] = acc_w[r];
        __syncthreads();
        if (warp == 0) {
            float gm = -INFINITY;
            for (int w = 0; w < nwarps; ++w) gm = fmaxf(gm, sm_m[w]);
            float gl = 0.0f;
            float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gm > -INFINITY) {
                for (int w = 0; w < nwarps; ++w) {
                    if (sm_m[w] > -INFINITY) {
                        const float sc = __expf(sm_m[w] - gm);
                        gl = fmaf(sm_l[w], sc, gl);
                        const float4 a = sm_acc[w][lane];
                        gacc.x = fmaf(a.x, sc, gacc.x);
                        gacc.y = fmaf(a.y, sc, gacc.y);
                        gacc.z = fmaf(a.z, sc, gacc.z);
                        gacc.w = fmaf(a.w, sc, gacc.w);
                    }
                }
            }
            float* dst = scratch + (((int64_t)r * n_head + h) * SPLITS + sp) * 132;
            if (lane == 0) { dst[0] = gm; dst[1] = gl; }
            reinterpret_cast<float4*>(dst + 4)[lane] = gacc;
        }
        __syncthreads();
    }
}

// Global-only (!swa) GQA-3 Shared-KV Split-K FlashDecoding for M <= 8 (D=128).
// Grid = (n_head_kv=8, SPLITS=32) -> 256 CTAs; Block = 96 (3 warps = 1 per GQA head).
// Stages TILE_K=16 FP8 K/V into 4KB SMEM (3x less KV VRAM traffic).
// Zero per-row metadata arrays (first_r=0, pos_r=bpos+r) -> minimal registers, zero spill!
template <int SPLITS>
__global__ void attention_scan_m8_gqa3_global_part_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ k_state,
        const uint8_t* __restrict__ v_state, const float* __restrict__ bias_table,
        float* __restrict__ scratch, const int64_t* __restrict__ base_pos,
        int32_t extent, int64_t n_head, int64_t n_head_kv, int rows) {
    const int64_t kvh = blockIdx.x;
    const int sp = (int)blockIdx.y;
    if (kvh >= n_head_kv || sp >= SPLITS) return;
    const int lane = (int)(threadIdx.x & 31);
    const int g = (int)(threadIdx.x >> 5); // 0, 1, 2
    const int64_t h = kvh * 3 + g;
    const int64_t kv_rows = 128 * n_head_kv;
    const int64_t bpos = *base_pos;
    const float scale = 0.08838834764831845f; // rsqrtf(128.0f)

    const int64_t count_union = bpos + rows;
    const int64_t chunk = (count_union + SPLITS - 1) / SPLITS;
    const int64_t j_start = (int64_t)sp * chunk;
    const int64_t j_end = (j_start + chunk < count_union) ? (j_start + chunk) : count_union;

    float4 qv[8];
    float m_w[8];
    float l_w[8];
    float4 acc_w[8];
    const int64_t bias_stride = (int64_t)extent + 1;
    const float* bp_h = bias_table + h * bias_stride;
    const int64_t bp_row_step = n_head * bias_stride;

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        m_w[r] = -INFINITY;
        l_w[r] = 0.0f;
        acc_w[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < rows) {
            qv[r] = reinterpret_cast<const float4*>(q + ((int64_t)r * n_head + h) * 128)[lane];
        } else {
            qv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    __shared__ uint32_t sm_k[16][32];
    __shared__ uint32_t sm_v[16][32];

    for (int64_t j0 = j_start; j0 < j_end; j0 += 16) {
        const int tile_n = (int)((j_end - j0 < 16) ? (j_end - j0) : 16);
        for (int t = g; t < tile_n; t += 3) {
            const int64_t kv_off = (j0 + t) * kv_rows + kvh * 128;
            sm_k[t][lane] = __ldg(reinterpret_cast<const uint32_t*>(k_state + kv_off) + lane);
            sm_v[t][lane] = __ldg(reinterpret_cast<const uint32_t*>(v_state + kv_off) + lane);
        }
        __syncthreads();

        for (int t = 0; t < tile_n; ++t) {
            const int64_t cell_pos = j0 + t;
            const float4 kv = fp8x4_e4m3_to_f32(sm_k[t][lane]);
            const float4 vv = fp8x4_e4m3_to_f32(sm_v[t][lane]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r >= rows) break;
                const int64_t dist = (bpos + r) - cell_pos;
                if (dist < 0) continue;
                float dot = fmaf(qv[r].x, kv.x, fmaf(qv[r].y, kv.y, fmaf(qv[r].z, kv.z, qv[r].w * kv.w)));
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
                const int32_t rel = (dist < extent) ? (int32_t)dist : extent;
                const float score = fmaf(dot, scale, __ldg(bp_h + r * bp_row_step + rel));
                if (score > m_w[r]) {
                    const float alpha = (m_w[r] == -INFINITY) ? 0.0f : __expf(m_w[r] - score);
                    l_w[r] = fmaf(l_w[r], alpha, 1.0f);
                    acc_w[r].x = fmaf(acc_w[r].x, alpha, vv.x);
                    acc_w[r].y = fmaf(acc_w[r].y, alpha, vv.y);
                    acc_w[r].z = fmaf(acc_w[r].z, alpha, vv.z);
                    acc_w[r].w = fmaf(acc_w[r].w, alpha, vv.w);
                    m_w[r] = score;
                } else {
                    const float p = __expf(score - m_w[r]);
                    l_w[r] += p;
                    acc_w[r].x = fmaf(p, vv.x, acc_w[r].x);
                    acc_w[r].y = fmaf(p, vv.y, acc_w[r].y);
                    acc_w[r].z = fmaf(p, vv.z, acc_w[r].z);
                    acc_w[r].w = fmaf(p, vv.w, acc_w[r].w);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= rows) break;
        float* dst = scratch + (((int64_t)r * n_head + h) * SPLITS + sp) * 132;
        if (lane == 0) { dst[0] = m_w[r]; dst[1] = l_w[r]; }
        reinterpret_cast<float4*>(dst + 4)[lane] = acc_w[r];
    }
}

// Stage 2: Merge SPLITS splits + implicit sink, write out + gated Q8_1. grid = n_head * rows, block = 128.
template <int SPLITS>
__global__ void attention_scan_m8_splitk_reduce_kernel(
        const float* __restrict__ scratch, float* __restrict__ out,
        const float* __restrict__ gate, uint8_t* __restrict__ q8_out,
        int64_t n_head, int rows) {
    const int64_t h = blockIdx.x % n_head;
    const int64_t r = blockIdx.x / n_head;
    if (r >= rows) return;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    __shared__ float sm_out[128];

    const float* base = scratch + (r * n_head + h) * SPLITS * 132;
    if (tid < 32) {
        float gm = 0.0f; // implicit sink at score 0.0f
#pragma unroll
        for (int sp = 0; sp < SPLITS; ++sp) {
            gm = fmaxf(gm, base[sp * 132 + 0]);
        }
        float gl = __expf(-gm);
        float4 gacc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int sp = 0; sp < SPLITS; ++sp) {
            const float ms = base[sp * 132 + 0];
            if (ms > -INFINITY) {
                const float sc = __expf(ms - gm);
                gl = fmaf(base[sp * 132 + 1], sc, gl);
                const float4 a = reinterpret_cast<const float4*>(base + sp * 132 + 4)[tid];
                gacc.x = fmaf(a.x, sc, gacc.x);
                gacc.y = fmaf(a.y, sc, gacc.y);
                gacc.z = fmaf(a.z, sc, gacc.z);
                gacc.w = fmaf(a.w, sc, gacc.w);
            }
        }
        const float inv_l = 1.0f / gl;
        gacc.x *= inv_l; gacc.y *= inv_l; gacc.z *= inv_l; gacc.w *= inv_l;
        float* op = out + (r * n_head + h) * 128;
        reinterpret_cast<float4*>(op)[tid] = gacc;
        reinterpret_cast<float4*>(sm_out)[tid] = gacc;
    }
    __syncthreads();
    const int64_t gi = tid + h * 128;
    const float* gp = gate + r * 128 * n_head;
    uint8_t* q8p = q8_out + r * ((128 * n_head / 32) * 36);
    const float xv = sm_out[tid] * (1.0f / (1.0f + __expf(-gp[gi])));
    quantize32_emit(xv, lane, q8p + (gi >> 5) * 36);
}

__global__ void add_position_kernel(int64_t* pos, int64_t delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *pos += delta;
}

__global__ void shape_output_logits_row_kernel(const float* padded, float* out, int64_t n, float cap) {
    const int64_t i = (int64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = padded[i]*(1.0f/cap);
    x = tanhf(x);
    out[i] = x*cap;
}

__global__ void argmax_low_index_row_kernel(const float* x, int32_t* out, int64_t n) {
    __shared__ float shared_values[32];
    __shared__ int shared_indices[32];
    float best = -INFINITY;
    int best_index = 0x7fffffff;
    if (threadIdx.x < n) { best = x[threadIdx.x]; best_index = (int)threadIdx.x; }
    for (int64_t i = threadIdx.x + blockDim.x; i < n; i += blockDim.x) {
        const float v = x[i];
        if (v > best) { best = v; best_index = (int)i; }
    }
    ember::ops::cuda::detail::block_max_index(best, best_index, shared_values, shared_indices);
    if (threadIdx.x == 0) out[0] = best_index;
}

__global__ void argmax_batched_rows_kernel(const float* padded, int64_t row_stride,
                                           int64_t n_unpadded, int32_t* out) {
    __shared__ float shared_values[32];
    __shared__ int shared_indices[32];
    const int row = (int)blockIdx.x;
    const float* x = padded + (int64_t)row * row_stride;
    float best = -INFINITY;
    int best_index = 0x7fffffff;
    if (threadIdx.x < n_unpadded) { best = x[threadIdx.x]; best_index = (int)threadIdx.x; }
    for (int64_t i = threadIdx.x + blockDim.x; i < n_unpadded; i += blockDim.x) {
        const float v = x[i];
        if (v > best) { best = v; best_index = (int)i; }
    }
    ember::ops::cuda::detail::block_max_index(best, best_index, shared_values, shared_indices);
    if (threadIdx.x == 0) out[row] = best_index;
}

__device__ __forceinline__ float splitmix_u01(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x = x ^ (x >> 31);
    // (0, 1) strictly open interval to avoid log(0)
    return ((float)(x >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

__global__ void sample_spec_logits_rows_kernel(const float* logits, int64_t row_stride,
                                               int64_t n_unpadded, int rows, float softcap,
                                               const int32_t* draft_tokens,
                                               const int32_t* draft_q_ids, const float* draft_q_probs,
                                               int q_width, float temperature,
                                               float min_p, uint64_t seed, int32_t* out_tokens) {
    __shared__ float sm_val[32];
    __shared__ int sm_idx[32];
    __shared__ float sm_max;
    __shared__ float sm_sum;
    __shared__ int sm_accepted;
    __shared__ int32_t sm_qids[16];
    __shared__ float sm_qprobs[16];

    const int row = (int)blockIdx.x;
    if (row >= rows) return;
    const float* x = logits + (int64_t)row * row_stride;
    const float inv_t = 1.0f / fmaxf(temperature, 1e-5f);
    const bool do_cap = (softcap > 0.0f);
    const float inv_cap = do_cap ? (1.0f / softcap) : 0.0f;
    auto read_logit = [&](int64_t idx) -> float {
        const float raw = x[idx];
        return do_cap ? (softcap * tanhf(raw * inv_cap)) : raw;
    };
    const int32_t draft_tok = (draft_tokens && row < rows - 1) ? draft_tokens[row] : -1;
    const bool has_q = draft_q_ids && draft_q_probs && q_width > 0 && row < rows - 1;
    const int qw = min(q_width, 16);

    if (threadIdx.x < 16) {
        sm_qids[threadIdx.x] = -1;
        sm_qprobs[threadIdx.x] = 0.0f;
        if (has_q && threadIdx.x < qw) {
            sm_qids[threadIdx.x] = draft_q_ids[row * q_width + threadIdx.x];
            sm_qprobs[threadIdx.x] = draft_q_probs[row * q_width + threadIdx.x];
        }
    }

    // Pass 1: find max raw logit (tanh is strictly monotonic, so softcap(max(raw)) == max(softcap(raw)))
    float local_max = -INFINITY;
    for (int64_t i = threadIdx.x; i < n_unpadded; i += blockDim.x) {
        local_max = fmaxf(local_max, x[i]);
    }
    int dummy_idx = 0;
    ember::ops::cuda::detail::block_max_index(local_max, dummy_idx, sm_val, sm_idx);
    if (threadIdx.x == 0) sm_max = do_cap ? (softcap * tanhf(local_max * inv_cap)) : local_max;
    __syncthreads();
    const float mx = sm_max;

    // Min-p threshold in scaled logit space: exp((l - mx)/T) >= min_p  <=>  (l - mx)/T >= log(min_p)
    const float log_min_p = (min_p > 0.0f && min_p < 1.0f) ? logf(min_p) : -1e30f;

    // Pass 2: sum of exp weights passing min_p
    float local_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n_unpadded; i += blockDim.x) {
        const float z = (read_logit(i) - mx) * inv_t;
        if (z >= log_min_p) local_sum += __expf(z);
    }
    const float total_sum = ember::ops::cuda::detail::block_sum(local_sum, sm_val);
    if (threadIdx.x == 0) {
        sm_sum = total_sum;
        sm_accepted = 0;
        if (draft_tok >= 0 && draft_tok < n_unpadded) {
            const float zd = (read_logit(draft_tok) - mx) * inv_t;
            const float p_draft = (zd >= log_min_p && total_sum > 0.0f) ? (__expf(zd) / total_sum) : 0.0f;
            float q_draft = 0.0f;
            if (has_q) {
                for (int j = 0; j < qw; ++j) {
                    if (sm_qids[j] == draft_tok) {
                        q_draft = sm_qprobs[j];
                        break;
                    }
                }
            }
            const float u_acc = splitmix_u01(seed ^ ((uint64_t)row * 0x517cc1b727220a95ull) ^ 0x123456789abcdefull);
            bool accept = false;
            if (has_q) {
                // Exact speculative rejection sampling: x ~ q is accepted with min(1, p(x)/q(x)).
                // Compare in log space to avoid cancellation/division artifacts for close distributions.
                if (q_draft > 0.0f) {
                    if (p_draft >= q_draft) accept = true;
                    else if (p_draft > 0.0f) {
                        const float log_ratio = logf(p_draft) - logf(q_draft);
                        accept = (logf(u_acc) < log_ratio);
                    }
                }
            } else {
                // Deterministic-draft fallback: decompose p into draft-vs-rest. This is exact,
                // but its acceptance rate is only p(draft), unlike stochastic-q rejection sampling.
                accept = (u_acc < p_draft);
            }
            if (accept) {
                sm_accepted = 1;
                out_tokens[row] = draft_tok;
            }
        }
    }
    __syncthreads();
    if (sm_accepted) return;

    // Pass 3: Gumbel-max sample. With stochastic q this samples exactly from
    // norm(max(0, p - q)); for the deterministic fallback it samples p with draft excluded;
    // for the bonus row it samples the full target distribution.
    const uint64_t row_seed = seed ^ ((uint64_t)row * 0x9e3779b97f4a7c15ull);
    float best_g = -INFINITY;
    int best_i = -1;
    for (int64_t i = threadIdx.x; i < n_unpadded; i += blockDim.x) {
        const float z = (read_logit(i) - mx) * inv_t;
        if (z >= log_min_p && total_sum > 0.0f) {
            const float pw = __expf(z) / total_sum;
            float q_prob = 0.0f;
            if (has_q) {
                for (int j = 0; j < qw; ++j) {
                    if (sm_qids[j] == (int32_t)i) {
                        q_prob = sm_qprobs[j];
                        break;
                    }
                }
            }
            float logw = -INFINITY;
            if (has_q) {
                // Stable positive-part residual: log(p * max(0, 1 - q/p)).
                if (pw > q_prob && pw > 0.0f) {
                    if (q_prob <= 0.0f) logw = logf(pw);
                    else {
                        const float ratio = q_prob / pw;
                        if (ratio < 1.0f) logw = logf(pw) + log1pf(-ratio);
                    }
                }
            } else if ((int32_t)i != draft_tok && pw > 0.0f) {
                logw = logf(pw);
            }
            if (logw > -INFINITY) {
                const float u = splitmix_u01(row_seed ^ (uint64_t)i);
                const float g = logw - logf(-logf(u));
                if (g > best_g) { best_g = g; best_i = (int)i; }
            }
        }
    }
    ember::ops::cuda::detail::block_max_index(best_g, best_i, sm_val, sm_idx);
    if (threadIdx.x == 0) {
        out_tokens[row] = (best_i >= 0) ? best_i : (draft_tok >= 0 ? draft_tok : 0);
    }
}

} // namespace

cudaError_t copy_rows_f32(const float* src, int64_t ss, float* dst, int64_t ds,
                          int64_t n, int rows, cudaStream_t stream) {
    copy_rows_kernel<<<blocks_for(n*rows), threads, 0, stream>>>(src, ss, dst, ds, n, rows);
    return cudaGetLastError();
}
cudaError_t broadcast3_rows_f32(const float* src, float* dst, int64_t n, int rows,
                                cudaStream_t stream) {
    broadcast3_rows_kernel<<<blocks_for(n*rows), threads, 0, stream>>>(src, dst, n, rows);
    return cudaGetLastError();
}
cudaError_t control_apply_rows(const float* cur, const float* message,
                               const float* gain, const float* forget,
                               float* out, int64_t n, cudaStream_t stream) {
    control_apply_rows_kernel<<<blocks_for(n), threads, 0, stream>>>(cur, message, gain, forget, out, n);
    return cudaGetLastError();
}
cudaError_t dequant_embedding_rows_q8_0(const uint8_t* weights, int64_t row_bytes,
                                        const int32_t* token_ids, float* out,
                                        int64_t n_embd, int rows, cudaStream_t stream) {
    dequant_embedding_rows_kernel<<<blocks_for(n_embd*rows), threads, 0, stream>>>(
        weights, row_bytes, token_ids, out, n_embd, rows);
    return cudaGetLastError();
}
cudaError_t dequant_embedding_rows_q6_k(const uint8_t* weights, int64_t row_bytes,
                                        const int32_t* token_ids, float* out,
                                        int64_t n_embd, int rows, cudaStream_t stream) {
    dequant_embedding_rows_q6_k_kernel<<<blocks_for(n_embd*rows), threads, 0, stream>>>(
        weights, row_bytes, token_ids, out, n_embd, rows);
    return cudaGetLastError();
}
cudaError_t rms_norm_rows(const float* x, const float* weight, float* out,
                          int64_t n, int rows, float eps, cudaStream_t stream) {
    rms_norm_rows_kernel<<<rows, threads, 0, stream>>>(x, weight, out, n, eps);
    return cudaGetLastError();
}
cudaError_t rms_norm3_multiw_rows(const float* x3, const float* w0, const float* w1,
                                  const float* w2, float* out3, int64_t width,
                                  int rows, float eps, cudaStream_t stream) {
    rms_norm3_multiw_rows_kernel<<<3*rows, threads, 0, stream>>>(x3, w0, w1, w2, out3, width, rows, eps);
    return cudaGetLastError();
}
cudaError_t rms_norm_dual_rows(const float* x, float* xout, const float* m, float* mout,
                               int64_t width, int branch_count, int rows,
                               float eps, cudaStream_t stream) {
    rms_norm_dual_rows_kernel<<<2*branch_count*rows, threads, 0, stream>>>(
        x, xout, m, mout, width, branch_count, rows, eps);
    return cudaGetLastError();
}
cudaError_t quantize_q8_rows(const float* x, int64_t n, int rows, uint8_t* out,
                             cudaStream_t stream) {
    if (n%32) return cudaErrorInvalidValue;
    const int64_t warps = (n/32)*(int64_t)rows;
    quantize_q8_rows_kernel<<<(unsigned)((warps*32 + threads - 1)/threads), threads, 0, stream>>>(x, n, rows, out);
    return cudaGetLastError();
}
cudaError_t quantize_q8_pairs_rows(const float* xn, const float* mn, int64_t width,
                                   int branch_count, int rows, uint8_t* out,
                                   cudaStream_t stream) {
    if ((2*width)%32) return cudaErrorInvalidValue;
    const int64_t warps = ((2*width)/32)*(int64_t)branch_count*rows;
    quantize_q8_pairs_rows_kernel<<<(unsigned)((warps*32 + threads - 1)/threads), threads, 0, stream>>>(
        xn, mn, width, branch_count, rows, out);
    return cudaGetLastError();
}
cudaError_t mix_depth_rows(const float* const* states_host, int n_states,
                           int64_t state_row_stride, const float* query,
                           float* out, int64_t n_embd, int64_t n_queries,
                           int rows, cudaStream_t stream) {
    if (!states_host || n_states < 1 || n_states > MIX_MAX_STATES) return cudaErrorInvalidValue;
    mix_args_rows args{};
    for (int i = 0; i < n_states; ++i) args.states[i] = states_host[i];
    dim3 grid((unsigned)(rows*MIX_OUT_SLICES), (unsigned)n_queries);
    mix_depth_rows_kernel<<<grid, threads, 0, stream>>>(args, n_states, state_row_stride,
                                                        query, out, n_embd, n_queries);
    return cudaGetLastError();
}
static bool conv_serial_forced() {  // EMBER_CONV_SERIAL=1 -> old serial kernel (A/B and fallback)
    static const bool v = std::getenv("EMBER_CONV_SERIAL") != nullptr;
    return v;
}
cudaError_t conv_state_rows_commit(const float* cur, float* past,
                                   const float* weight, const float* dynamic,
                                   int64_t dynamic_row_stride, int64_t n_heads,
                                   float* out, const float* residual,
                                   float* residual_out, const float* snapshot_src,
                                   float* snapshot_dst, float* final_out,
                                   int64_t channels, int64_t n_conv, int rows,
                                   cudaStream_t stream,
                                   float* past_hist, int64_t hist_stride,
                                   int64_t stream_conv_stride) {
    if (n_conv != 4) return cudaErrorInvalidValue;
    if (stream_conv_stride > 0) {
        dim3 grid((unsigned)blocks_for(channels), (unsigned)rows);
        conv_state_streams_kernel<<<grid, threads, 0, stream>>>(
            cur, past, weight, dynamic, dynamic_row_stride, n_heads, out, residual,
            residual_out, snapshot_src, snapshot_dst, final_out, channels, rows,
            stream_conv_stride);
        return cudaGetLastError();
    }
    if (rows >= 16 && !conv_serial_forced()) {  // [pf-S3] row-parallel, bit-identical
        dim3 grid((unsigned)blocks_for(channels), (unsigned)rows);
        conv_rows_parallel_kernel<<<grid, threads, 0, stream>>>(
            cur, past, weight, dynamic, dynamic_row_stride, n_heads, out, residual,
            residual_out, snapshot_src, snapshot_dst, final_out, channels, past_hist, hist_stride);
        conv_past_update_kernel<<<blocks_for(channels), threads, 0, stream>>>(cur, past, nullptr, nullptr, channels, rows);
        return cudaGetLastError();
    }
    conv_state_rows_commit_kernel<<<blocks_for(channels), threads, 0, stream>>>(
        cur, past, weight, dynamic, dynamic_row_stride, n_heads, out, residual,
        residual_out, snapshot_src, snapshot_dst, final_out, channels, rows,
        past_hist, hist_stride);
    return cudaGetLastError();
}
cudaError_t conv_state_rows_commit_pair(const float* cur0, float* past0,
                                        const float* cur1, float* past1,
                                        const float* weight0, const float* dynamic0,
                                        const float* weight1, const float* dynamic1,
                                        int64_t dynamic_row_stride,
                                        float* out0, float* out1,
                                        int64_t n_heads, int64_t channels,
                                        int64_t n_conv, int rows,
                                        cudaStream_t stream,
                                        float* past_hist0, float* past_hist1,
                                        int64_t hist_stride,
                                        int64_t stream_conv_stride) {
    if (n_conv != 4) return cudaErrorInvalidValue;
    if (stream_conv_stride > 0) {
        dim3 grid((unsigned)blocks_for(2*channels), (unsigned)rows);
        conv_state_streams_pair_kernel<<<grid, threads, 0, stream>>>(
            cur0, past0, cur1, past1, weight0, dynamic0, weight1, dynamic1,
            dynamic_row_stride, out0, out1, n_heads, channels, rows, stream_conv_stride);
        return cudaGetLastError();
    }
    if (rows >= 16 && !conv_serial_forced()) {  // [pf-S3] row-parallel, bit-identical
        dim3 grid((unsigned)blocks_for(2*channels), (unsigned)rows);
        conv_rows_parallel_pair_kernel<<<grid, threads, 0, stream>>>(
            cur0, past0, cur1, past1, weight0, dynamic0, weight1, dynamic1,
            dynamic_row_stride, out0, out1, n_heads, channels, past_hist0, past_hist1, hist_stride);
        conv_past_update_kernel<<<blocks_for(2*channels), threads, 0, stream>>>(cur0, past0, cur1, past1, channels, rows);
        return cudaGetLastError();
    }
    conv_state_rows_commit_pair_kernel<<<blocks_for(2*channels), threads, 0, stream>>>(
        cur0, past0, cur1, past1, weight0, dynamic0, weight1, dynamic1,
        dynamic_row_stride, out0, out1, n_heads, channels, rows,
        past_hist0, past_hist1, hist_stride);
    return cudaGetLastError();
}
cudaError_t attention_conditioning_rows(const float* q, const float* k,
                                        const float* v, const float* r,
                                        const float* q_clip, const float* rel_clip,
                                        float* q_out, float* k_out, float* v_out,
                                        float* r_out, int64_t head_dim,
                                        int64_t n_head, int64_t n_head_kv,
                                        int64_t n_rel, float qk_threshold,
                                        float rel_threshold, float rms_eps,
                                        bool is_global, const int64_t* base_pos,
                                        float log_floor, float log_alpha,
                                        uint8_t* k_state, uint8_t* v_state,
                                        int64_t* pos_state, int64_t ring_capacity,
                                        int rows, cudaStream_t stream,
                                        int64_t stream_kv_stride,
                                        int64_t stream_pos_stride) {
    const unsigned blocks = (unsigned)((2*n_head + 2*n_head_kv)*rows);
    attention_conditioning_rows_kernel<<<blocks, 128, 0, stream>>>(
        q, k, v, r, q_clip, rel_clip, q_out, k_out, v_out, r_out,
        head_dim, n_head, n_head_kv, n_rel, qk_threshold, rel_threshold,
        rms_eps, is_global, base_pos, log_floor, log_alpha,
        k_state, v_state, pos_state, ring_capacity, rows,
        stream_kv_stride, stream_pos_stride);
    return cudaGetLastError();
}
cudaError_t attention_bias_table_rows(const float* rel_bias, const float* r,
                                      const float* sinks, float* table,
                                      int64_t n_rel, int32_t extent,
                                      int64_t n_head, const int64_t* base_pos,
                                      int rows, cudaStream_t stream,
                                      bool multi_stream) {
    const int64_t n = ((int64_t)extent + 1)*n_head*rows;
    attention_bias_table_rows_kernel<<<blocks_for(n), threads, 0, stream>>>(
        rel_bias, r, sinks, table, n_rel, extent, n_head, base_pos, rows, multi_stream);
    return cudaGetLastError();
}
// Fast Fused-GQA6 + RQ=4 Query-Tiled FP8-E4M3 KV online-softmax attention scan.
// Each block handles 1 KV head x 6 GQA query heads x 4 consecutive query rows,
// reading K/V from global memory 24x fewer times than unfused per-head scan!
__global__ void attention_scan_rows_gqa6_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ k_state,
        const uint8_t* __restrict__ v_state, const float* __restrict__ bias_table,
        float* __restrict__ out, const float* __restrict__ gate, uint8_t* __restrict__ q8_out,
        const int64_t* __restrict__ base_pos, bool swa,
        int64_t ring_capacity, int64_t window, int32_t extent,
        int64_t n_head_kv, int rows, int64_t stream_kv_stride) {
    constexpr int RQ = 4;
    const int64_t kvh = blockIdx.x % n_head_kv;
    const int64_t row_base = (blockIdx.x / n_head_kv) * RQ;
    if (row_base >= rows) return;
    const int nr = (rows - row_base < RQ) ? (int)(rows - row_base) : RQ;
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5); // 0..5 = query head within GQA group
    const int64_t h = kvh * 6 + warp;
    const int64_t n_head = n_head_kv * 6;
    const int64_t kv_rows = 128 * n_head_kv;
    const int64_t bpos = *base_pos;
    const float scale = 0.08838834764831845f; // rsqrtf(128.0f)

    // Union of KV positions needed by rows [row_base .. row_base + nr - 1]
    const int64_t pos_first_row = bpos + row_base;
    const int64_t pos_last_row = bpos + row_base + nr - 1;
    int64_t first_global = 0;
    if (swa && (pos_first_row + 1) > window) first_global = pos_first_row + 1 - window;
    const int64_t count_union = pos_last_row + 1 - first_global;

    __shared__ uint32_t sm_k[12][32];
    __shared__ uint32_t sm_v[12][32];
    __shared__ float sm_out[6][128];

    float4 qv[RQ];
    const float* bp[RQ];
    int64_t pos_r[RQ];
    int64_t first_r[RQ];
    float m_w[RQ];
    float l_w[RQ];
    float4 acc_w[RQ];
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        if (r < nr) {
            const int64_t rr = row_base + r;
            qv[r] = reinterpret_cast<const float4*>(q + (rr * n_head + h) * 128)[lane];
            bp[r] = bias_table + (rr * n_head + h) * ((int64_t)extent + 1);
            pos_r[r] = bpos + rr;
            int64_t cnt_r = pos_r[r] + 1;
            if (swa && cnt_r > window) cnt_r = window;
            first_r[r] = pos_r[r] + 1 - cnt_r;
        } else {
            qv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            bp[r] = nullptr;
            pos_r[r] = -1;
            first_r[r] = 0;
        }
        m_w[r] = 0.0f; // implicit sink at score 0.0f
        l_w[r] = 1.0f;
        acc_w[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int64_t j0 = 0; j0 < count_union; j0 += 12) {
        const int ntile = (count_union - j0 < 12) ? (int)(count_union - j0) : 12;
        if (warp < ntile) {
            const int64_t cell_pos = first_global + j0 + warp;
            const int64_t slot = cell_pos % ring_capacity;
            const int64_t kv_off = slot * kv_rows + kvh * 128;
            sm_k[warp][lane] = __ldg(reinterpret_cast<const uint32_t*>(k_state + kv_off) + lane);
            sm_v[warp][lane] = __ldg(reinterpret_cast<const uint32_t*>(v_state + kv_off) + lane);
        }
        if (warp + 6 < ntile) {
            const int64_t cell_pos = first_global + j0 + warp + 6;
            const int64_t slot = cell_pos % ring_capacity;
            const int64_t kv_off = slot * kv_rows + kvh * 128;
            sm_k[warp + 6][lane] = __ldg(reinterpret_cast<const uint32_t*>(k_state + kv_off) + lane);
            sm_v[warp + 6][lane] = __ldg(reinterpret_cast<const uint32_t*>(v_state + kv_off) + lane);
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 12; ++t) {
            if (t >= ntile) break;
            const int64_t cell_pos = first_global + j0 + t;
            const float4 kv = fp8x4_e4m3_to_f32(sm_k[t][lane]);
            const float4 vv = fp8x4_e4m3_to_f32(sm_v[t][lane]);
#pragma unroll
            for (int r = 0; r < RQ; ++r) {
                if (r < nr && cell_pos >= first_r[r] && cell_pos <= pos_r[r]) {
                    float dot = fmaf(qv[r].x, kv.x, fmaf(qv[r].y, kv.y, fmaf(qv[r].z, kv.z, qv[r].w * kv.w)));
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
                    const int64_t distance = pos_r[r] - cell_pos;
                    const int32_t rel = (distance >= 0 && distance < extent) ? (int32_t)distance : extent;
                    const float score = dot * scale + bp[r][rel];
                    const float m_new = fmaxf(m_w[r], score);
                    const float alpha = __expf(m_w[r] - m_new);
                    const float p = __expf(score - m_new);
                    l_w[r] = fmaf(l_w[r], alpha, p);
                    acc_w[r].x = fmaf(acc_w[r].x, alpha, p * vv.x);
                    acc_w[r].y = fmaf(acc_w[r].y, alpha, p * vv.y);
                    acc_w[r].z = fmaf(acc_w[r].z, alpha, p * vv.z);
                    acc_w[r].w = fmaf(acc_w[r].w, alpha, p * vv.w);
                    m_w[r] = m_new;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        if (r >= nr) break;
        const int64_t rr = row_base + r;
        const float inv_l = 1.0f / l_w[r];
        acc_w[r].x *= inv_l; acc_w[r].y *= inv_l; acc_w[r].z *= inv_l; acc_w[r].w *= inv_l;
        float* op = out + rr * 128 * n_head;
        const float* gp = gate + rr * 128 * n_head;
        uint8_t* q8p = q8_out + rr * ((128 * n_head / 32) * 36);
        reinterpret_cast<float4*>(op + h * 128)[lane] = acc_w[r];
        reinterpret_cast<float4*>(sm_out[warp])[lane] = acc_w[r];
        __syncwarp();
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int64_t i = blk * 32 + lane;
            const int64_t gi = h * 128 + i;
            const float xv = sm_out[warp][i] * (1.0f / (1.0f + __expf(-gp[gi])));
            quantize32_emit(xv, lane, q8p + (gi >> 5) * 36);
        }
    }
}

// Fast Fused-GQA3 + RQ=4 Query-Tiled FP8-E4M3 KV online-softmax attention scan.
// Each block handles 1 KV head x 3 GQA query heads x 4 consecutive query rows,
// reading K/V from global memory 12x fewer times than unfused per-head scan.
// fp32 ascending-position online softmax with implicit sink at score 0.0, same
// arithmetic as attention_scan_rows_kernel (only the parallel reduction shape differs).
__global__ void attention_scan_rows_gqa3_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ k_state,
        const uint8_t* __restrict__ v_state, const float* __restrict__ bias_table,
        float* __restrict__ out, const float* __restrict__ gate, uint8_t* __restrict__ q8_out,
        const int64_t* __restrict__ base_pos, bool swa,
        int64_t ring_capacity, int64_t window, int32_t extent,
        int64_t n_head_kv, int rows) {
    constexpr int RQ = 4;
    const int64_t kvh = blockIdx.x % n_head_kv;
    const int64_t row_base = (blockIdx.x / n_head_kv) * RQ;
    if (row_base >= rows) return;
    const int nr = (rows - row_base < RQ) ? (int)(rows - row_base) : RQ;
    const int lane = (int)(threadIdx.x & 31);
    const int warp = (int)(threadIdx.x >> 5); // 0..2 = query head within GQA group
    const int64_t h = kvh * 3 + warp;
    const int64_t n_head = n_head_kv * 3;
    const int64_t kv_rows = 128 * n_head_kv;
    const int64_t bpos = *base_pos;
    const float scale = 0.08838834764831845f; // rsqrtf(128.0f)

    // Union of KV positions needed by rows [row_base .. row_base + nr - 1]
    const int64_t pos_first_row = bpos + row_base;
    const int64_t pos_last_row = bpos + row_base + nr - 1;
    int64_t first_global = 0;
    if (swa && (pos_first_row + 1) > window) first_global = pos_first_row + 1 - window;
    const int64_t count_union = pos_last_row + 1 - first_global;

    __shared__ uint32_t sm_k[12][32];
    __shared__ uint32_t sm_v[12][32];
    __shared__ float sm_out[3][128];

    float4 qv[RQ];
    const float* bp[RQ];
    int64_t pos_r[RQ];
    int64_t first_r[RQ];
    float m_w[RQ];
    float l_w[RQ];
    float4 acc_w[RQ];
#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        if (r < nr) {
            const int64_t rr = row_base + r;
            qv[r] = reinterpret_cast<const float4*>(q + (rr * n_head + h) * 128)[lane];
            bp[r] = bias_table + (rr * n_head + h) * ((int64_t)extent + 1);
            pos_r[r] = bpos + rr;
            int64_t cnt_r = pos_r[r] + 1;
            if (swa && cnt_r > window) cnt_r = window;
            first_r[r] = pos_r[r] + 1 - cnt_r;
        } else {
            qv[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            bp[r] = nullptr;
            pos_r[r] = -1;
            first_r[r] = 0;
        }
        m_w[r] = 0.0f; // implicit sink at score 0.0f
        l_w[r] = 1.0f;
        acc_w[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    for (int64_t j0 = 0; j0 < count_union; j0 += 12) {
        const int ntile = (count_union - j0 < 12) ? (int)(count_union - j0) : 12;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int t = warp + sub * 3;
            if (t < ntile) {
                const int64_t cell_pos = first_global + j0 + t;
                const int64_t slot = cell_pos % ring_capacity;
                const int64_t kv_off = slot * kv_rows + kvh * 128;
                sm_k[t][lane] = __ldg(reinterpret_cast<const uint32_t*>(k_state + kv_off) + lane);
                sm_v[t][lane] = __ldg(reinterpret_cast<const uint32_t*>(v_state + kv_off) + lane);
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 12; ++t) {
            if (t >= ntile) break;
            const int64_t cell_pos = first_global + j0 + t;
            const float4 kv = fp8x4_e4m3_to_f32(sm_k[t][lane]);
            const float4 vv = fp8x4_e4m3_to_f32(sm_v[t][lane]);
#pragma unroll
            for (int r = 0; r < RQ; ++r) {
                if (r < nr && cell_pos >= first_r[r] && cell_pos <= pos_r[r]) {
                    float dot = fmaf(qv[r].x, kv.x, fmaf(qv[r].y, kv.y, fmaf(qv[r].z, kv.z, qv[r].w * kv.w)));
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
                    const int64_t distance = pos_r[r] - cell_pos;
                    const int32_t rel = (distance >= 0 && distance < extent) ? (int32_t)distance : extent;
                    const float score = dot * scale + bp[r][rel];
                    const float m_new = fmaxf(m_w[r], score);
                    const float alpha = __expf(m_w[r] - m_new);
                    const float p = __expf(score - m_new);
                    l_w[r] = fmaf(l_w[r], alpha, p);
                    acc_w[r].x = fmaf(acc_w[r].x, alpha, p * vv.x);
                    acc_w[r].y = fmaf(acc_w[r].y, alpha, p * vv.y);
                    acc_w[r].z = fmaf(acc_w[r].z, alpha, p * vv.z);
                    acc_w[r].w = fmaf(acc_w[r].w, alpha, p * vv.w);
                    m_w[r] = m_new;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RQ; ++r) {
        if (r >= nr) break;
        const int64_t rr = row_base + r;
        const float inv_l = 1.0f / l_w[r];
        acc_w[r].x *= inv_l; acc_w[r].y *= inv_l; acc_w[r].z *= inv_l; acc_w[r].w *= inv_l;
        float* op = out + rr * 128 * n_head;
        const float* gp = gate + rr * 128 * n_head;
        uint8_t* q8p = q8_out + rr * ((128 * n_head / 32) * 36);
        reinterpret_cast<float4*>(op + h * 128)[lane] = acc_w[r];
        reinterpret_cast<float4*>(sm_out[warp])[lane] = acc_w[r];
        __syncwarp();
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int64_t i = blk * 32 + lane;
            const int64_t gi = h * 128 + i;
            const float xv = sm_out[warp][i] * (1.0f / (1.0f + __expf(-gp[gi])));
            quantize32_emit(xv, lane, q8p + (gi >> 5) * 36);
        }
    }
}

// Native FP16 Tensor Core MMA: D[16x8 f32] = A[16x16 f16 row] * B[16x8 f16 col] + C[16x8 f32].
__device__ __forceinline__ void mma_m16n8k16_f16(
        float& d0, float& d1, float& d2, float& d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1,
        float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t pack_f32x2_to_h2(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// FP16 Tensor Core FlashAttention-2 for Inkling-2-Mini (D=128, FP8 KV, rel bias + implicit sink).
// 1 warp per CTA (grid = n_head * ceil(rows/16) = 384 blocks on 70 SMs -> 5.5x occupancy,
// ZERO __syncthreads() barriers, bank-conflict-free padded SMEM, L2-shared GQA KV!).
template<int GQA>
__global__ void attention_flash_mma_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ k_state,
        const uint8_t* __restrict__ v_state, const float* __restrict__ bias_table,
        float* __restrict__ out, const float* __restrict__ gate, uint8_t* __restrict__ q8_out,
        const int64_t* __restrict__ base_pos, bool swa,
        int64_t ring_capacity, int64_t window, int32_t extent,
        int64_t n_head_kv, int rows) {
    const int64_t n_head = n_head_kv * GQA;
    const int64_t h = blockIdx.x % n_head;
    const int64_t kvh = h / GQA;
    // [pf-A1] heaviest row tiles (latest positions, most keys) launch first; pure scheduling change.
    const int64_t n_rtiles = (int64_t)gridDim.x / n_head;
    const int64_t row_base = (n_rtiles - 1 - (int64_t)(blockIdx.x / n_head)) * 16;
    if (row_base >= rows) return;
    const int nr = (rows - row_base < 16) ? (int)(rows - row_base) : 16;
    const int lane = (int)(threadIdx.x & 31); // 0..31 (single warp!)
    const int grp = lane >> 2;                // 0..7
    const int tg = lane & 3;                  // 0..3
    const int64_t kv_rows = 128 * n_head_kv;
    const int64_t bpos = *base_pos;
    const float scale = 0.08838834764831845f; // rsqrtf(128.0f)

    // Preload 16 x 128 Q tile into FP16 MMA A-fragments in registers
    uint32_t q_frag[8][4];
    const int r_lo = grp;
    const int r_hi = grp + 8;
    const float* q_lo_ptr = (r_lo < nr) ? (q + ((row_base + r_lo) * n_head + h) * 128) : nullptr;
    const float* q_hi_ptr = (r_hi < nr) ? (q + ((row_base + r_hi) * n_head + h) * 128) : nullptr;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int c0 = kk * 16 + tg * 2;
        const int c1 = c0 + 8;
        if (q_lo_ptr) {
            q_frag[kk][0] = pack_f32x2_to_h2(q_lo_ptr[c0] * scale, q_lo_ptr[c0 + 1] * scale);
            q_frag[kk][2] = pack_f32x2_to_h2(q_lo_ptr[c1] * scale, q_lo_ptr[c1 + 1] * scale);
        } else {
            q_frag[kk][0] = 0u; q_frag[kk][2] = 0u;
        }
        if (q_hi_ptr) {
            q_frag[kk][1] = pack_f32x2_to_h2(q_hi_ptr[c0] * scale, q_hi_ptr[c0 + 1] * scale);
            q_frag[kk][3] = pack_f32x2_to_h2(q_hi_ptr[c1] * scale, q_hi_ptr[c1 + 1] * scale);
        } else {
            q_frag[kk][1] = 0u; q_frag[kk][3] = 0u;
        }
    }

    const int64_t pos_lo = bpos + row_base + r_lo;
    const int64_t pos_hi = bpos + row_base + r_hi;
    int64_t cnt_lo = pos_lo + 1; if (swa && cnt_lo > window) cnt_lo = window;
    int64_t cnt_hi = pos_hi + 1; if (swa && cnt_hi > window) cnt_hi = window;
    const int64_t first_lo = pos_lo + 1 - cnt_lo;
    const int64_t first_hi = pos_hi + 1 - cnt_hi;
    const float* bp_lo = (r_lo < nr) ? (bias_table + ((row_base + r_lo) * n_head + h) * ((int64_t)extent + 1)) : nullptr;
    const float* bp_hi = (r_hi < nr) ? (bias_table + ((row_base + r_hi) * n_head + h) * ((int64_t)extent + 1)) : nullptr;

    const int64_t pos_first_row = bpos + row_base;
    const int64_t pos_last_row = bpos + row_base + nr - 1;
    int64_t first_global = 0;
    if (swa && (pos_first_row + 1) > window) first_global = pos_first_row + 1 - window;
    const int64_t count_union = pos_last_row + 1 - first_global;

    // Padded SMEM: ZERO bank conflicts! (16*68*4 + 16*136*2 = 8704 bytes/CTA -> fits 8+ blocks/SM!)
    __shared__ uint32_t sm_k[16][68];
    __shared__ uint16_t sm_v[16][136];

    float m_lo = 0.0f, l_lo = 1.0f;
    float m_hi = 0.0f, l_hi = 1.0f;
    float o_acc[16][4];
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }

    // [pf-A1] Raw K/V bytes for one 16-token tile live in registers: all 32 global loads of a tile are
    // issued back to back (no serial latency chain), and tile j+16 is fetched while tile j is computed.
    // Q4 (full attention): low 16 bits = 4 nibbles, high 16 bits = fp16 scale bits. FP8 (SWA ring): raw u32.
    // Decoding is arithmetically identical to q4_32_to_h2x2 / the previous FP8 path -> bit-exact.
    constexpr int KG = 8;  // tokens per load group (2 groups per 16-token tile)
    uint32_t kr[KG], vr[KG];
    auto load_group = [&](int64_t jb, int nt, int g0) {
#pragma unroll
        for (int t = 0; t < KG; ++t) {
            const int tok = g0 + t;
            if (tok < nt) {
                const int64_t cell_pos = first_global + jb + tok;
                if (!swa) {
                    const int64_t kv_off = cell_pos * (n_head_kv * 72) + kvh * 72;
                    const uint8_t* kp = k_state + kv_off;
                    const uint8_t* vp = v_state + kv_off;
                    const uint32_t kn = __ldg(reinterpret_cast<const uint16_t*>(kp) + lane);
                    const uint32_t ks = __ldg(reinterpret_cast<const uint16_t*>(kp + 64) + (lane >> 3));
                    const uint32_t vn = __ldg(reinterpret_cast<const uint16_t*>(vp) + lane);
                    const uint32_t vs = __ldg(reinterpret_cast<const uint16_t*>(vp + 64) + (lane >> 3));
                    kr[t] = kn | (ks << 16);
                    vr[t] = vn | (vs << 16);
                } else {
                    const int64_t slot = cell_pos % ring_capacity;
                    const int64_t kv_off = slot * kv_rows + kvh * 128;
                    kr[t] = __ldg(reinterpret_cast<const uint32_t*>(k_state + kv_off) + lane);
                    vr[t] = __ldg(reinterpret_cast<const uint32_t*>(v_state + kv_off) + lane);
                }
            }
        }
    };
    auto q4_dec = [](uint32_t p, uint32_t& o0, uint32_t& o1) {
        const uint32_t nib4 = p & 0xFFFFu;
        const float sc = __half2float(__ushort_as_half(static_cast<unsigned short>(p >> 16)));
        const __half2 h0 = __floats2half2_rn(
            static_cast<float>(static_cast<int>(nib4 & 0xFu) - 8) * sc,
            static_cast<float>(static_cast<int>((nib4 >> 4) & 0xFu) - 8) * sc);
        const __half2 h1 = __floats2half2_rn(
            static_cast<float>(static_cast<int>((nib4 >> 8) & 0xFu) - 8) * sc,
            static_cast<float>(static_cast<int>((nib4 >> 12) & 0xFu) - 8) * sc);
        o0 = *reinterpret_cast<const uint32_t*>(&h0);
        o1 = *reinterpret_cast<const uint32_t*>(&h1);
    };
    // All-far fast path: rel = extent for every (row, key) of the tile -> add the per-row constant bp[extent].
    const float bfar_lo = bp_lo ? bp_lo[extent] : 0.0f;
    const float bfar_hi = bp_hi ? bp_hi[extent] : 0.0f;
    int64_t first_last = 0;
    if (swa && (pos_last_row + 1) > window) first_last = pos_last_row + 1 - window;

    for (int64_t j0 = 0; j0 < count_union; j0 += 16) {
        const int ntile = (count_union - j0 < 16) ? (int)(count_union - j0) : 16;
#pragma unroll 1
        for (int g0 = 0; g0 < 16; g0 += KG) {
        load_group(j0, ntile, g0);
#pragma unroll
        for (int t = 0; t < KG; ++t) {
            const int tok = g0 + t;
            if (tok < ntile) {
                uint32_t kh0, kh1, vh0, vh1;
                if (!swa) {
                    q4_dec(kr[t], kh0, kh1);
                    q4_dec(vr[t], vh0, vh1);
                } else {
                    const uint32_t k4 = kr[t], v4 = vr[t];
                    const __half2_raw a0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(k4 & 0xFFFFu), __NV_E4M3);
                    const __half2_raw a1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(k4 >> 16), __NV_E4M3);
                    const __half2_raw b0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v4 & 0xFFFFu), __NV_E4M3);
                    const __half2_raw b1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v4 >> 16), __NV_E4M3);
                    kh0 = *reinterpret_cast<const uint32_t*>(&a0);
                    kh1 = *reinterpret_cast<const uint32_t*>(&a1);
                    vh0 = *reinterpret_cast<const uint32_t*>(&b0);
                    vh1 = *reinterpret_cast<const uint32_t*>(&b1);
                }
                sm_k[tok][lane * 2 + 0] = kh0;
                sm_k[tok][lane * 2 + 1] = kh1;
                *reinterpret_cast<uint32_t*>(&sm_v[tok][lane * 4 + 0]) = vh0;
                *reinterpret_cast<uint32_t*>(&sm_v[tok][lane * 4 + 2]) = vh1;
            } else {
                sm_k[tok][lane * 2 + 0] = 0u;
                sm_k[tok][lane * 2 + 1] = 0u;
                *reinterpret_cast<uint32_t*>(&sm_v[tok][lane * 4 + 0]) = 0u;
                *reinterpret_cast<uint32_t*>(&sm_v[tok][lane * 4 + 2]) = 0u;
            }
        }
        }
        __syncwarp();

        // 1. Q x K^T: 16x16 scores
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint32_t kb0_0 = sm_k[grp][kk * 8 + tg];
            const uint32_t kb0_1 = sm_k[grp][kk * 8 + 4 + tg];
            const uint32_t kb1_0 = sm_k[grp + 8][kk * 8 + tg];
            const uint32_t kb1_1 = sm_k[grp + 8][kk * 8 + 4 + tg];
            mma_m16n8k16_f16(s0[0], s0[1], s0[2], s0[3],
                             q_frag[kk][0], q_frag[kk][1], q_frag[kk][2], q_frag[kk][3],
                             kb0_0, kb0_1, s0[0], s0[1], s0[2], s0[3]);
            mma_m16n8k16_f16(s1[0], s1[1], s1[2], s1[3],
                             q_frag[kk][0], q_frag[kk][1], q_frag[kk][2], q_frag[kk][3],
                             kb1_0, kb1_1, s1[0], s1[1], s1[2], s1[3]);
        }

        // 2. Apply causal mask + relative position bias
        const int col0 = tg * 2;
        const int col1 = col0 + 1;
        const int col2 = 8 + tg * 2;
        const int col3 = col2 + 1;
        auto apply_bias = [&](float sc, int col, int r_idx, int64_t pos_r, int64_t first_r, const float* bp) -> float {
            if (r_idx >= nr || col >= ntile) return -INFINITY;
            const int64_t cpos = first_global + j0 + col;
            if (cpos < first_r || cpos > pos_r) return -INFINITY;
            const int64_t dist = pos_r - cpos;
            const int32_t rel = (dist >= 0 && dist < extent) ? (int32_t)dist : extent;
            return sc + bp[rel];
        };
        // Warp-uniform: full tile, all 16 rows valid, every key inside every row's window and >= extent away.
        const bool all_far = (nr == 16) && (ntile == 16) &&
                             (first_global + j0 >= first_last) &&
                             (pos_first_row - (first_global + j0 + 15) >= (int64_t)extent);
        if (all_far) {
            s0[0] += bfar_lo; s0[1] += bfar_lo; s1[0] += bfar_lo; s1[1] += bfar_lo;
            s0[2] += bfar_hi; s0[3] += bfar_hi; s1[2] += bfar_hi; s1[3] += bfar_hi;
        } else {
            s0[0] = apply_bias(s0[0], col0, r_lo, pos_lo, first_lo, bp_lo);
            s0[1] = apply_bias(s0[1], col1, r_lo, pos_lo, first_lo, bp_lo);
            s1[0] = apply_bias(s1[0], col2, r_lo, pos_lo, first_lo, bp_lo);
            s1[1] = apply_bias(s1[1], col3, r_lo, pos_lo, first_lo, bp_lo);

            s0[2] = apply_bias(s0[2], col0, r_hi, pos_hi, first_hi, bp_hi);
            s0[3] = apply_bias(s0[3], col1, r_hi, pos_hi, first_hi, bp_hi);
            s1[2] = apply_bias(s1[2], col2, r_hi, pos_hi, first_hi, bp_hi);
            s1[3] = apply_bias(s1[3], col3, r_hi, pos_hi, first_hi, bp_hi);
        }

        // 3. Online softmax
        float rmax_lo = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        float m_lo_new = fmaxf(m_lo, rmax_lo);
        float alpha_lo = __expf(m_lo - m_lo_new);

        float rmax_hi = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));
        float m_hi_new = fmaxf(m_hi, rmax_hi);
        float alpha_hi = __expf(m_hi - m_hi_new);

        const float p00 = (s0[0] > -INFINITY) ? __expf(s0[0] - m_lo_new) : 0.0f;
        const float p01 = (s0[1] > -INFINITY) ? __expf(s0[1] - m_lo_new) : 0.0f;
        const float p10 = (s1[0] > -INFINITY) ? __expf(s1[0] - m_lo_new) : 0.0f;
        const float p11 = (s1[1] > -INFINITY) ? __expf(s1[1] - m_lo_new) : 0.0f;

        const float p02 = (s0[2] > -INFINITY) ? __expf(s0[2] - m_hi_new) : 0.0f;
        const float p03 = (s0[3] > -INFINITY) ? __expf(s0[3] - m_hi_new) : 0.0f;
        const float p12 = (s1[2] > -INFINITY) ? __expf(s1[2] - m_hi_new) : 0.0f;
        const float p13 = (s1[3] > -INFINITY) ? __expf(s1[3] - m_hi_new) : 0.0f;

        float psum_lo = p00 + p01 + p10 + p11;
        psum_lo += __shfl_xor_sync(0xFFFFFFFFu, psum_lo, 1);
        psum_lo += __shfl_xor_sync(0xFFFFFFFFu, psum_lo, 2);
        l_lo = fmaf(l_lo, alpha_lo, psum_lo);
        m_lo = m_lo_new;

        float psum_hi = p02 + p03 + p12 + p13;
        psum_hi += __shfl_xor_sync(0xFFFFFFFFu, psum_hi, 1);
        psum_hi += __shfl_xor_sync(0xFFFFFFFFu, psum_hi, 2);
        l_hi = fmaf(l_hi, alpha_hi, psum_hi);
        m_hi = m_hi_new;

#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o_acc[dn][0] *= alpha_lo;
            o_acc[dn][1] *= alpha_lo;
            o_acc[dn][2] *= alpha_hi;
            o_acc[dn][3] *= alpha_hi;
        }

        // 4. P x V
        const uint32_t pa0 = pack_f32x2_to_h2(p00, p01);
        const uint32_t pa1 = pack_f32x2_to_h2(p02, p03);
        const uint32_t pa2 = pack_f32x2_to_h2(p10, p11);
        const uint32_t pa3 = pack_f32x2_to_h2(p12, p13);
        const int kv_t0 = tg * 2;
        const int kv_t1 = kv_t0 + 1;
        const int kv_t2 = 8 + tg * 2;
        const int kv_t3 = kv_t2 + 1;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int dcol = dn * 8 + grp;
            const uint32_t vb0 = (uint32_t)sm_v[kv_t0][dcol] | ((uint32_t)sm_v[kv_t1][dcol] << 16);
            const uint32_t vb1 = (uint32_t)sm_v[kv_t2][dcol] | ((uint32_t)sm_v[kv_t3][dcol] << 16);
            mma_m16n8k16_f16(o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                             pa0, pa1, pa2, pa3, vb0, vb1,
                             o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3]);
        }
        __syncwarp();
    }

    const float inv_lo = 1.0f / l_lo;
    const float inv_hi = 1.0f / l_hi;
    if (r_lo < nr) {
        float* op = out + ((row_base + r_lo) * n_head + h) * 128;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            op[dn * 8 + tg * 2]     = o_acc[dn][0] * inv_lo;
            op[dn * 8 + tg * 2 + 1] = o_acc[dn][1] * inv_lo;
        }
    }
    if (r_hi < nr) {
        float* op = out + ((row_base + r_hi) * n_head + h) * 128;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            op[dn * 8 + tg * 2]     = o_acc[dn][2] * inv_hi;
            op[dn * 8 + tg * 2 + 1] = o_acc[dn][3] * inv_hi;
        }
    }
    __syncwarp();
    for (int r = 0; r < nr; ++r) {
        const int64_t rr = row_base + r;
        const float* op = out + (rr * n_head + h) * 128;
        const float* gp = gate + (rr * n_head + h) * 128;
        uint8_t* q8p = q8_out + rr * ((128 * n_head / 32) * 36) + (h * 4) * 36;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int i = blk * 32 + lane;
            const float xv = op[i] * (1.0f / (1.0f + __expf(-gp[i])));
            quantize32_emit(xv, lane, q8p + blk * 36);
        }
    }
}

// FP16 Tensor Core GQA-3 Shared-KV Split-K FlashDecoding for M <= 8 global attention (!swa, D=128).
// Grid = (n_head_kv=8, SPLITS=32) -> 256 CTAs; Block = 96 (3 warps = 1 per GQA head).
// All 3 GQA heads cooperatively load & unpack 16 FP8 KV tokens into 8.7KB SMEM (3x less VRAM traffic),
// then blast Q*K^T and P*V via FP16 Tensor Core mma_m16n8k16_f16 (zero dot-product shuffles, 1 softmax/16 tok).
template<int SPLITS>
__global__ void attention_flash_mma_m8_gqa3_global_part_kernel(
        const float* __restrict__ q, const uint8_t* __restrict__ k_state,
        const uint8_t* __restrict__ v_state, const float* __restrict__ bias_table,
        float* __restrict__ scratch, const int64_t* __restrict__ base_pos,
        int32_t extent, int64_t n_head_kv, int rows) {
    const int64_t n_head = n_head_kv * 3;
    const int64_t kvh = blockIdx.x;
    const int sp = (int)blockIdx.y;
    if (kvh >= n_head_kv || sp >= SPLITS) return;
    const int g = (int)(threadIdx.x >> 5); // 0, 1, 2
    const int lane = (int)(threadIdx.x & 31);
    const int64_t h = kvh * 3 + g;
    const int grp = lane >> 2; // 0..7 -> row index r_lo
    const int tg = lane & 3;   // 0..3
    const int64_t kv_rows = 128 * n_head_kv;
    const int64_t bpos = *base_pos;
    const float scale = 0.08838834764831845f;

    const int r_lo = grp;
    const float* q_lo_ptr = (r_lo < rows) ? (q + ((int64_t)r_lo * n_head + h) * 128) : nullptr;
    uint32_t q_frag[8][2];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int c0 = kk * 16 + tg * 2;
        const int c1 = c0 + 8;
        if (q_lo_ptr) {
            q_frag[kk][0] = pack_f32x2_to_h2(q_lo_ptr[c0] * scale, q_lo_ptr[c0 + 1] * scale);
            q_frag[kk][1] = pack_f32x2_to_h2(q_lo_ptr[c1] * scale, q_lo_ptr[c1 + 1] * scale);
        } else {
            q_frag[kk][0] = 0u; q_frag[kk][1] = 0u;
        }
    }

    const int64_t pos_lo = bpos + r_lo;
    const float* bp_lo = (r_lo < rows) ? (bias_table + ((int64_t)r_lo * n_head + h) * ((int64_t)extent + 1)) : nullptr;
    const float far_bias_lo = bp_lo ? bp_lo[extent] : 0.0f;

    const int64_t count_union = bpos + rows;
    const int64_t count_split = bpos + 8;
    const int64_t total_tiles = (count_split + 15) >> 4;
    const int64_t tiles_per_sp = (total_tiles + SPLITS - 1) / SPLITS;
    const int64_t j_start = (int64_t)sp * tiles_per_sp * 16;
    const int64_t j_end = ((int64_t)(sp + 1) * tiles_per_sp * 16 < count_union)
                              ? ((int64_t)(sp + 1) * tiles_per_sp * 16) : count_union;

    __shared__ uint32_t sm_k[16][68];
    __shared__ uint16_t sm_v[16][136];

    float m_lo = -INFINITY, l_lo = 0.0f;
    float o_acc[16][2];
#pragma unroll
    for (int dn = 0; dn < 16; ++dn) { o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; }

    for (int64_t j0 = j_start; j0 < j_end; j0 += 16) {
        const int ntile = (j_end - j0 < 16) ? (int)(j_end - j0) : 16;
        for (int tok = g; tok < 16; tok += 3) {
            if (tok < ntile) {
                const int64_t kv_off = (j0 + tok) * (n_head_kv * 72) + kvh * 72;
                uint32_t kh0, kh1, vh0, vh1;
                q4_32_to_h2x2(k_state + kv_off, lane, kh0, kh1);
                q4_32_to_h2x2(v_state + kv_off, lane, vh0, vh1);
                sm_k[tok][lane * 2 + 0] = kh0;
                sm_k[tok][lane * 2 + 1] = kh1;
                *reinterpret_cast<uint32_t*>(&sm_v[tok][lane * 4 + 0]) = vh0;
                *reinterpret_cast<uint32_t*>(&sm_v[tok][lane * 4 + 2]) = vh1;
            } else {
                sm_k[tok][lane * 2 + 0] = 0u;
                sm_k[tok][lane * 2 + 1] = 0u;
                *reinterpret_cast<uint32_t*>(&sm_v[tok][lane * 4 + 0]) = 0u;
                *reinterpret_cast<uint32_t*>(&sm_v[tok][lane * 4 + 2]) = 0u;
            }
        }
        __syncthreads();

        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint32_t kb0_0 = sm_k[grp][kk * 8 + tg];
            const uint32_t kb0_1 = sm_k[grp][kk * 8 + 4 + tg];
            const uint32_t kb1_0 = sm_k[grp + 8][kk * 8 + tg];
            const uint32_t kb1_1 = sm_k[grp + 8][kk * 8 + 4 + tg];
            mma_m16n8k16_f16(s0_0, s0_1, s0_2, s0_3,
                             q_frag[kk][0], 0u, q_frag[kk][1], 0u,
                             kb0_0, kb0_1, s0_0, s0_1, s0_2, s0_3);
            mma_m16n8k16_f16(s1_0, s1_1, s1_2, s1_3,
                             q_frag[kk][0], 0u, q_frag[kk][1], 0u,
                             kb1_0, kb1_1, s1_0, s1_1, s1_2, s1_3);
        }

        const int col0 = tg * 2, col1 = col0 + 1, col2 = 8 + tg * 2, col3 = col2 + 1;
        const bool all_far = (ntile == 16) && (j0 + 15 <= bpos - extent);
        if (all_far) {
            if (r_lo < rows) {
                s0_0 += far_bias_lo; s0_1 += far_bias_lo; s1_0 += far_bias_lo; s1_1 += far_bias_lo;
            } else {
                s0_0 = -INFINITY; s0_1 = -INFINITY; s1_0 = -INFINITY; s1_1 = -INFINITY;
            }
        } else {
            auto apply_bias = [&](float sc, int col) -> float {
                if (r_lo >= rows || col >= ntile) return -INFINITY;
                const int64_t cpos = j0 + col;
                if (cpos > pos_lo) return -INFINITY;
                const int64_t dist = pos_lo - cpos;
                const int32_t rel = (dist < extent) ? (int32_t)dist : extent;
                return sc + bp_lo[rel];
            };
            s0_0 = apply_bias(s0_0, col0);
            s0_1 = apply_bias(s0_1, col1);
            s1_0 = apply_bias(s1_0, col2);
            s1_1 = apply_bias(s1_1, col3);
        }

        float rmax_lo = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        const float m_lo_new = (rmax_lo > -INFINITY) ? fmaxf(m_lo, rmax_lo) : m_lo;
        const float alpha_lo = (m_lo == -INFINITY) ? 0.0f : ((m_lo_new > m_lo) ? __expf(m_lo - m_lo_new) : 1.0f);
        const float p00 = (s0_0 > -INFINITY) ? __expf(s0_0 - m_lo_new) : 0.0f;
        const float p01 = (s0_1 > -INFINITY) ? __expf(s0_1 - m_lo_new) : 0.0f;
        const float p10 = (s1_0 > -INFINITY) ? __expf(s1_0 - m_lo_new) : 0.0f;
        const float p11 = (s1_1 > -INFINITY) ? __expf(s1_1 - m_lo_new) : 0.0f;
        float psum_lo = p00 + p01 + p10 + p11;
        psum_lo += __shfl_xor_sync(0xFFFFFFFFu, psum_lo, 1);
        psum_lo += __shfl_xor_sync(0xFFFFFFFFu, psum_lo, 2);
        l_lo = fmaf(l_lo, alpha_lo, psum_lo);
        m_lo = m_lo_new;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            o_acc[dn][0] *= alpha_lo;
            o_acc[dn][1] *= alpha_lo;
        }
        const uint32_t pa0 = pack_f32x2_to_h2(p00, p01);
        const uint32_t pa2 = pack_f32x2_to_h2(p10, p11);
        const int kv_t0 = tg * 2, kv_t1 = kv_t0 + 1, kv_t2 = 8 + tg * 2, kv_t3 = kv_t2 + 1;
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            const int dcol = dn * 8 + grp;
            const uint32_t vb0 = (uint32_t)sm_v[kv_t0][dcol] | ((uint32_t)sm_v[kv_t1][dcol] << 16);
            const uint32_t vb1 = (uint32_t)sm_v[kv_t2][dcol] | ((uint32_t)sm_v[kv_t3][dcol] << 16);
            float dummy2 = 0.0f, dummy3 = 0.0f;
            mma_m16n8k16_f16(o_acc[dn][0], o_acc[dn][1], dummy2, dummy3,
                             pa0, 0u, pa2, 0u, vb0, vb1,
                             o_acc[dn][0], o_acc[dn][1], 0.0f, 0.0f);
        }
        __syncthreads();
    }

    if (r_lo < rows) {
        float* dst = scratch + (((int64_t)r_lo * n_head + h) * SPLITS + sp) * 132;
        if (tg == 0) { dst[0] = m_lo; dst[1] = l_lo; }
#pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            dst[4 + dn * 8 + tg * 2]     = o_acc[dn][0];
            dst[4 + dn * 8 + tg * 2 + 1] = o_acc[dn][1];
        }
    }
}

cudaError_t attention_scan_rows(const float* q, const uint8_t* k_state,
                                const uint8_t* v_state, const float* bias_table,
                                float* scores_scratch, float* out,
                                const float* gate, uint8_t* q8_out,
                                const int64_t* base_pos, bool swa,
                                int64_t ring_capacity, int64_t window,
                                int32_t extent, int64_t head_dim,
                                int64_t n_head, int64_t n_head_kv,
                                int64_t score_stride, int rows,
                                cudaStream_t stream,
                                int64_t stream_kv_stride) {
    if (head_dim == 128 && n_head == n_head_kv * 6 && rows >= 16 && stream_kv_stride == 0) {
        const unsigned ntiles = (unsigned)((rows + 15) / 16);
        attention_flash_mma_kernel<6><<<(unsigned)(n_head * ntiles), 32, 0, stream>>>(
            q, k_state, v_state, bias_table, out, gate, q8_out, base_pos,
            swa, ring_capacity, window, extent, n_head_kv, rows);
        return cudaGetLastError();
    }
    if (head_dim == 128 && n_head == n_head_kv * 3 && rows >= 16 && stream_kv_stride == 0) {
        const unsigned ntiles = (unsigned)((rows + 15) / 16);
        attention_flash_mma_kernel<3><<<(unsigned)(n_head * ntiles), 32, 0, stream>>>(
            q, k_state, v_state, bias_table, out, gate, q8_out, base_pos,
            swa, ring_capacity, window, extent, n_head_kv, rows);
        return cudaGetLastError();
    }
    if (head_dim == 128 && rows >= 2 && rows <= 8 && stream_kv_stride == 0 && scores_scratch) {
        if (!swa && n_head == n_head_kv * 3) {
            dim3 part_grid((unsigned)n_head_kv, 32u);
            attention_flash_mma_m8_gqa3_global_part_kernel<32><<<part_grid, 96, 0, stream>>>(
                q, k_state, v_state, bias_table, scores_scratch, base_pos,
                extent, n_head_kv, rows);
            attention_scan_m8_splitk_reduce_kernel<32><<<(unsigned)(n_head * rows), 128, 0, stream>>>(
                scores_scratch, out, gate, q8_out, n_head, rows);
            return cudaGetLastError();
        }
        dim3 part_grid((unsigned)n_head, 8u);
        attention_scan_m8_splitk_part_kernel<<<part_grid, 128, 0, stream>>>(
            q, k_state, v_state, bias_table, scores_scratch, base_pos,
            swa, ring_capacity, window, extent, n_head, n_head_kv, rows);
        attention_scan_m8_splitk_reduce_kernel<8><<<(unsigned)(n_head * rows), 128, 0, stream>>>(
            scores_scratch, out, gate, q8_out, n_head, rows);
        return cudaGetLastError();
    }
    attention_scan_rows_kernel<<<(unsigned)(n_head*rows), 256, 0, stream>>>(
        q, k_state, v_state, bias_table, scores_scratch, out, gate, q8_out, base_pos,
        swa, ring_capacity, window, extent, head_dim, n_head, n_head_kv, score_stride, rows,
        stream_kv_stride);
    return cudaGetLastError();
}
__global__ void checksum_f32_exact_kernel(const float* x, int64_t n, uint64_t* out) {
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
cudaError_t checksum_f32_exact(const float* x, int64_t n, uint64_t* out, cudaStream_t stream) {
    checksum_f32_exact_kernel<<<1, 1, 0, stream>>>(x, n, out);
    return cudaGetLastError();
}
cudaError_t add_position(int64_t* pos, int64_t delta, cudaStream_t stream) {
    add_position_kernel<<<1, 1, 0, stream>>>(pos, delta);
    return cudaGetLastError();
}
cudaError_t shape_output_logits_row(const float* padded, float* out,
                                    int64_t n_vocab_unpadded, float cap,
                                    cudaStream_t stream) {
    shape_output_logits_row_kernel<<<blocks_for(n_vocab_unpadded), threads, 0, stream>>>(
        padded, out, n_vocab_unpadded, cap);
    return cudaGetLastError();
}
cudaError_t argmax_low_index_row(const float* x, int32_t* out, int64_t n,
                                 cudaStream_t stream) {
    argmax_low_index_row_kernel<<<1, 1024, 0, stream>>>(x, out, n);
    return cudaGetLastError();
}
cudaError_t argmax_batched_rows(const float* padded, int64_t row_stride,
                                int64_t n_unpadded, int rows, int32_t* out,
                                cudaStream_t stream) {
    argmax_batched_rows_kernel<<<(unsigned)rows, 1024, 0, stream>>>(
        padded, row_stride, n_unpadded, out);
    return cudaGetLastError();
}
cudaError_t sample_spec_logits_rows(const float* logits, int64_t row_stride,
                                    int64_t n_unpadded, int rows, float softcap,
                                    const int32_t* draft_tokens,
                                    const int32_t* draft_q_ids, const float* draft_q_probs,
                                    int q_width, float temperature,
                                    float min_p, uint64_t seed, int32_t* out_tokens,
                                    cudaStream_t stream) {
    sample_spec_logits_rows_kernel<<<(unsigned)rows, 256, 0, stream>>>(
        logits, row_stride, n_unpadded, rows, softcap, draft_tokens, draft_q_ids, draft_q_probs, q_width,
        temperature, min_p, seed, out_tokens);
    return cudaGetLastError();
}

} // namespace ember::prefill::kernels
