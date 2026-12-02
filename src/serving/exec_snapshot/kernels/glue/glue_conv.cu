#include "ember_glue_cuda.cuh"

#include <math.h>

namespace ember::ops::cuda {
namespace {

constexpr int threads = 256;

__device__ __forceinline__ float conv_x_at(const float * cur, const float * past, int64_t pos,
                                           int64_t channel, int64_t row, int64_t channels,
                                           int64_t tokens, int64_t n_conv) {
    const int64_t past_len = n_conv - 1;
    if (pos < past_len) {
        return past[pos + channel*past_len + row*past_len*channels];
    }
    return cur[channel + (pos - past_len)*channels + row*channels*tokens];
}

__global__ void convolve_causal_kernel(const float * __restrict__ cur, const float * __restrict__ past,
                                       const float * __restrict__ weight, const float * __restrict__ dynamic,
                                       int64_t n_heads, float * __restrict__ out,
                                       int64_t channels, int64_t tokens, int64_t n_conv,
                                       int64_t rows) {
    const int64_t idx = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t total = channels*tokens*rows;
    if (idx >= total) {
        return;
    }

    const int64_t c = idx % channels;
    const int64_t tt = idx / channels;
    const int64_t token = tt % tokens;
    const int64_t row = tt / tokens;

    float acc = 0.0f;
    for (int64_t k = 0; k < n_conv; ++k) {
        const float xv = conv_x_at(cur, past, token + k, c, row, channels, tokens, n_conv);
        acc += xv*weight[k + c*n_conv];
    }

    if (dynamic) {
        const int64_t channels_per_head = channels/n_heads;
        const int64_t head = c/channels_per_head;
        const int64_t dyn_row = n_conv*n_heads*tokens;
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            const int64_t pos = token + (n_conv - 1 - lag);
            const float xv = conv_x_at(cur, past, pos, c, row, channels, tokens, n_conv);
            const float tap = dynamic[lag + head*n_conv + token*n_conv*n_heads + row*dyn_row];
            acc += tap*xv;
        }
    }

    const float scale = 1.0f/sqrtf((float) ((dynamic ? 2 : 1)*n_conv + 1));
    out[idx] = (cur[idx] + acc)*scale;
}

__global__ void conv_state_update_kernel(const float * __restrict__ cur, const float * __restrict__ past,
                                         float * __restrict__ state,
                                         int64_t channels, int64_t tokens, int64_t n_conv,
                                         int64_t rows) {
    const int64_t past_len = n_conv - 1;
    const int64_t idx = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t total = past_len*channels*rows;
    if (idx >= total) {
        return;
    }

    const int64_t t = idx % past_len;
    const int64_t rest = idx / past_len;
    const int64_t c = rest % channels;
    const int64_t row = rest / channels;
    const int64_t pos = tokens + t;
    state[idx] = conv_x_at(cur, past, pos, c, row, channels, tokens, n_conv);
}

int blocks_for(int64_t n) {
    return (int) ((n + threads - 1)/threads);
}

} // namespace

cudaError_t convolve_causal(const float * cur, const float * past, const float * weight,
                            const float * dynamic, int64_t n_heads, float * out,
                            int64_t channels, int64_t tokens, int64_t n_conv, int64_t rows,
                            cudaStream_t stream) {
    const int64_t total = channels*tokens*rows;
    convolve_causal_kernel<<<blocks_for(total), threads, 0, stream>>>(
        cur, past, weight, dynamic, n_heads, out, channels, tokens, n_conv, rows);
    return cudaGetLastError();
}

cudaError_t conv_state_update(const float * cur, const float * past, float * state,
                              int64_t channels, int64_t tokens, int64_t n_conv, int64_t rows,
                              cudaStream_t stream) {
    const int64_t total = (n_conv - 1)*channels*rows;
    conv_state_update_kernel<<<blocks_for(total), threads, 0, stream>>>(
        cur, past, state, channels, tokens, n_conv, rows);
    return cudaGetLastError();
}

} // namespace ember::ops::cuda
