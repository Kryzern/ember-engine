#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Small block-reduction helpers shared by the glue kernels. Reduction order is a warp tree,
// not the host reference's scalar/double order; OPS.md records that numerical difference.
namespace ember::ops::cuda::detail {

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float * shared) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) {
        shared[warp] = v;
    }
    __syncthreads();
    const int n_warps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        v = lane < n_warps ? shared[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) {
            shared[0] = v;
        }
    }
    __syncthreads();
    const float result = shared[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_max(float v, float * shared) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) {
        shared[warp] = v;
    }
    __syncthreads();
    const int n_warps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        v = lane < n_warps ? shared[lane] : -INFINITY;
        v = warp_max(v);
        if (lane == 0) {
            shared[0] = v;
        }
    }
    __syncthreads();
    const float result = shared[0];
    __syncthreads();
    return result;
}

__device__ __forceinline__ void warp_max_index(float & value, int & index) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value = __shfl_xor_sync(0xffffffffu, value, offset);
        const int other_index = __shfl_xor_sync(0xffffffffu, index, offset);
        const bool take = other_value > value || (other_value == value && other_index >= 0 && other_index < index);
        if (take) {
            value = other_value;
            index = other_index;
        }
    }
}

__device__ __forceinline__ void block_max_index(float & value, int & index, float * shared_values, int * shared_indices) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    warp_max_index(value, index);
    if (lane == 0) {
        shared_values[warp] = value;
        shared_indices[warp] = index;
    }
    __syncthreads();
    const int n_warps = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        value = lane < n_warps ? shared_values[lane] : -INFINITY;
        index = lane < n_warps ? shared_indices[lane] : -1;
        warp_max_index(value, index);
        if (lane == 0) {
            shared_indices[0] = index;
        }
    }
    __syncthreads();
    index = shared_indices[0];
    __syncthreads();
}

} // namespace ember::ops::cuda::detail
