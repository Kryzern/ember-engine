#pragma once
// Env-gated expert routing statistics (EMBER_EXPERT_STATS=<csv path>). Only recorded into the CUDA
// graphs when enabled, so the default build pays nothing.
#include <cuda_runtime.h>
#include <cstdint>

// ids/w: [M, 8]. cnt/wsum: [40, 256].
__global__ void q4_expert_count_kernel(const int32_t* __restrict__ ids, const float* __restrict__ w, int M, int layer,
                                       unsigned int* __restrict__ cnt, float* __restrict__ wsum) {
    int t = threadIdx.x;
    if (t >= M * 8) return;
    int e = ids[t];
    if (e < 0 || e >= 256) return;
    atomicAdd(&cnt[layer * 256 + e], 1u);
    atomicAdd(&wsum[layer * 256 + e], w[t]);
}
