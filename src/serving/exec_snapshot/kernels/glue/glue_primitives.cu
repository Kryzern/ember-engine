#include "ember_glue_cuda.cuh"

#include <math.h>

namespace ember::ops::cuda {
namespace {

constexpr int threads = 256;

__global__ void elementwise_add_kernel(const float * __restrict__ a, const float * __restrict__ b,
                                       float * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

__global__ void elementwise_mul_kernel(const float * __restrict__ a, const float * __restrict__ b,
                                       float * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i]*b[i];
    }
}

__global__ void sigmoid_array_kernel(const float * __restrict__ x, float * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = 1.0f/(1.0f + expf(-x[i]));
    }
}

__global__ void position_tau_kernel(const int64_t * __restrict__ positions, float floor, float alpha,
                                    float * __restrict__ out, int64_t rows) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows) {
        return;
    }
    float x = (float) positions[i];
    x = x*1.0f + 1.0f;
    x = x*(1.0f/floor);
    x = x < 1.0f ? 1.0f : x;
    x = logf(x);
    out[i] = x*alpha + 1.0f;
}

__global__ void relative_positions_kernel(const int64_t * __restrict__ cell_pos,
                                          const bool * __restrict__ valid,
                                          int64_t query_pos, int32_t * __restrict__ out,
                                          int64_t n_kv, int32_t extent) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_kv) {
        return;
    }
    const int64_t distance = (valid && !valid[i]) ? -1 : query_pos - cell_pos[i];
    out[i] = distance >= 0 && distance < extent ? (int32_t) distance : extent;
}

int blocks_for(int64_t n) {
    return (int) ((n + threads - 1)/threads);
}

} // namespace

cudaError_t elementwise_add(const float * a, const float * b, float * out, int64_t n,
                            cudaStream_t stream) {
    elementwise_add_kernel<<<blocks_for(n), threads, 0, stream>>>(a, b, out, n);
    return cudaGetLastError();
}

cudaError_t elementwise_mul(const float * a, const float * b, float * out, int64_t n,
                            cudaStream_t stream) {
    elementwise_mul_kernel<<<blocks_for(n), threads, 0, stream>>>(a, b, out, n);
    return cudaGetLastError();
}

cudaError_t sigmoid_array(const float * x, float * out, int64_t n, cudaStream_t stream) {
    sigmoid_array_kernel<<<blocks_for(n), threads, 0, stream>>>(x, out, n);
    return cudaGetLastError();
}

cudaError_t position_tau_array(const int64_t * positions, float floor, float alpha, float * out,
                               int64_t rows, cudaStream_t stream) {
    position_tau_kernel<<<blocks_for(rows), threads, 0, stream>>>(positions, floor, alpha, out, rows);
    return cudaGetLastError();
}

cudaError_t relative_positions(const int64_t * cell_pos, const bool * valid, int64_t query_pos,
                               int32_t * out, int64_t n_kv, int32_t extent, cudaStream_t stream) {
    relative_positions_kernel<<<blocks_for(n_kv), threads, 0, stream>>>(
        cell_pos, valid, query_pos, out, n_kv, extent);
    return cudaGetLastError();
}

} // namespace ember::ops::cuda
