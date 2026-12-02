#include "ember_glue_cuda.cuh"
#include "glue_device.cuh"

#include <math.h>

namespace ember::ops::cuda {
namespace {

constexpr int threads = 256;
constexpr int max_shared_table_rows = 12288;

// One block per head. Dynamic shared memory is the padded distance table [extent+1].
__global__ void attention_bias_kernel(const float * __restrict__ q_input,
                                      const float * __restrict__ sink_proj,
                                      const float * __restrict__ rel_bias,
                                      const float * __restrict__ r_conditioned,
                                      const int32_t * __restrict__ rel_pos,
                                      float * __restrict__ out,
                                      int64_t n_embd, int64_t n_rel, int32_t extent,
                                      int64_t n_kv) {
    extern __shared__ float table[];
    __shared__ float red[32];
    __shared__ float sink;

    const int64_t h = blockIdx.x;
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        part += q_input[i]*sink_proj[i + h*n_embd];
    }
    const float sink_sum = detail::block_sum(part, red);
    if (threadIdx.x == 0) {
        sink = sink_sum;
    }
    __syncthreads();

    const int rows = extent + 1;
    for (int d = threadIdx.x; d < rows; d += blockDim.x) {
        float acc = 0.0f;
        if (d < extent) {
            for (int64_t i = 0; i < n_rel; ++i) {
                acc += rel_bias[i + (int64_t) d*n_rel]*r_conditioned[i + h*n_rel];
            }
        }
        table[d] = acc - sink;
    }
    __syncthreads();

    for (int64_t j = threadIdx.x; j < n_kv; j += blockDim.x) {
        out[j + h*n_kv] = table[rel_pos[j]];
    }
}

} // namespace

cudaError_t attention_bias(const float * q_input, const float * sink_proj,
                           const float * rel_bias, const float * r_conditioned,
                           const int32_t * rel_pos, float * out,
                           int64_t n_embd, int64_t n_rel, int32_t extent,
                           int64_t n_head, int64_t n_kv, cudaStream_t stream) {
    if (extent < 0 || extent + 1 > max_shared_table_rows) {
        return cudaErrorInvalidValue;
    }
    const size_t shared = (size_t) (extent + 1)*sizeof(float);
    attention_bias_kernel<<<(unsigned) n_head, threads, shared, stream>>>(
        q_input, sink_proj, rel_bias, r_conditioned, rel_pos, out, n_embd, n_rel, extent, n_kv);
    return cudaGetLastError();
}

} // namespace ember::ops::cuda
