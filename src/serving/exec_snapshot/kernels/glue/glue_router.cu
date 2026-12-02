#include "ember_glue_cuda.cuh"
#include "glue_device.cuh"

#include <math.h>

namespace ember::ops::cuda {
namespace {

constexpr int threads = 128;

// One block per decode/verify row. Expert count is small (128 for Inkling), so the exact
// deterministic selection is intentionally scalar inside the block rather than a parallel
// approximate top-k with a different tie order.
__global__ void router_sigmoid_topk_kernel(const float * __restrict__ logits,
                                           const float * __restrict__ selection_bias,
                                           int64_t n_expert, int topk,
                                           float norm_eps, float weight_scale,
                                           int32_t * __restrict__ ids,
                                           float * __restrict__ weights) {
    __shared__ float probs[max_router_experts];
    __shared__ float selection[max_router_experts];
    __shared__ float selected_probs[max_router_k];
    __shared__ float red_values[32];
    __shared__ int red_indices[32];

    const int64_t row = blockIdx.x;
    const float * lp = logits + row*n_expert;
    for (int64_t e = threadIdx.x; e < n_expert; e += blockDim.x) {
        const float p = 1.0f/(1.0f + expf(-lp[e]));
        probs[e] = p;
        selection[e] = p + (selection_bias ? selection_bias[e] : 0.0f);
    }
    __syncthreads();

    // Parallel max-index reduction, repeated for exactly topk slots. Re-scanning only
    // 128 experts is cheap and preserves the deterministic lower-id tie contract.
    for (int slot = 0; slot < topk; ++slot) {
        float best = -INFINITY;
        int best_id = 0x7fffffff;
        for (int64_t e = threadIdx.x; e < n_expert; e += blockDim.x) {
            const float v = selection[e];
            if (v > best || (v == best && (int) e < best_id)) {
                best = v;
                best_id = (int) e;
            }
        }
        detail::block_max_index(best, best_id, red_values, red_indices);
        if (threadIdx.x == 0) {
            ids[slot + row*topk] = best_id;
            selected_probs[slot] = probs[best_id];
            selection[best_id] = -INFINITY;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int slot = 0; slot < topk; ++slot) {
            sum += selected_probs[slot];
        }
        const float denom = sum + norm_eps;
        for (int slot = 0; slot < topk; ++slot) {
            weights[slot + row*topk] = selected_probs[slot]/denom*weight_scale;
        }
    }
}

} // namespace

cudaError_t router_sigmoid_topk(const float * logits, const float * selection_bias,
                                int64_t n_expert, int topk, float norm_eps, float weight_scale,
                                int64_t rows, int32_t * ids, float * weights,
                                cudaStream_t stream) {
    if (n_expert <= 0 || n_expert > max_router_experts || topk <= 0 || topk > max_router_k || topk > n_expert) {
        return cudaErrorInvalidValue;
    }
    router_sigmoid_topk_kernel<<<(unsigned) rows, threads, 0, stream>>>(
        logits, selection_bias, n_expert, topk, norm_eps, weight_scale, ids, weights);
    return cudaGetLastError();
}

} // namespace ember::ops::cuda
