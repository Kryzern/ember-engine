#include "ember_glue_cuda.cuh"
#include "glue_device.cuh"

#include <math.h>

namespace ember::ops::cuda {
namespace {

constexpr int threads = 256;
constexpr int reduction_threads = 1024;

__global__ void rms_norm_columns_kernel(const float * __restrict__ x, const float * __restrict__ weight,
                                        float * __restrict__ out, int64_t rows, float eps) {
    __shared__ float red[32];
    const int64_t col = blockIdx.x;
    const float * xc = x + col * rows;
    float * oc = out + col * rows;

    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
        part += xc[i] * xc[i];
    }
    const float sum = detail::block_sum(part, red);
    const float inv = 1.0f / sqrtf(sum / (float) rows + eps);
    for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
        const float normalized = xc[i] * inv;
        oc[i] = weight ? normalized * weight[i] : normalized;
    }
}

__global__ void l2_clip_columns_kernel(const float * __restrict__ x, const float * __restrict__ scale,
                                       float * __restrict__ out, int64_t rows, float threshold) {
    __shared__ float red[32];
    const int64_t col = blockIdx.x;
    const float * xc = x + col * rows;
    const float * sc = scale ? scale + col * rows : nullptr;
    float * oc = out + col * rows;

    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
        const float y = sc ? xc[i] * sc[i] : xc[i];
        part += y * y;
    }
    const float sum = detail::block_sum(part, red);
    const float inv = 1.0f / fmaxf(sqrtf(sum), threshold);
    for (int64_t i = threadIdx.x; i < rows; i += blockDim.x) {
        float y = sc ? xc[i] * sc[i] : xc[i];
        y = y * inv;
        oc[i] = y * threshold;
    }
}

// One block per head-column. The block index space is rows * (2*n_head + 2*n_head_kv).
__global__ void attention_conditioning_kernel(
        const float * __restrict__ q, const float * __restrict__ k,
        const float * __restrict__ v, const float * __restrict__ r,
        const float * __restrict__ q_clip, const float * __restrict__ rel_clip,
        float * __restrict__ q_out, float * __restrict__ k_out,
        float * __restrict__ v_out, float * __restrict__ r_out,
        int64_t head_dim, int64_t n_head, int64_t n_head_kv, int64_t n_rel,
        float qk_threshold, float rel_threshold, float rms_eps,
        bool is_global, float tau) {
    __shared__ float red[32];

    const int64_t cols_per_row = 2*n_head + 2*n_head_kv;
    const int64_t row = blockIdx.x / cols_per_row;
    const int64_t rem = blockIdx.x % cols_per_row;
    const int64_t q_len = head_dim*n_head;
    const int64_t kv_len = head_dim*n_head_kv;
    const int64_t r_len = n_rel*n_head;

    const float * x = nullptr;
    const float * scale = nullptr;
    float * out = nullptr;
    int64_t len = 0;
    float threshold = 0.0f;
    bool clip = true;
    bool apply_tau = false;

    if (rem < n_head) {
        const int64_t h = rem;
        x = q + row*q_len + h*head_dim;
        out = q_out + row*q_len + h*head_dim;
        scale = q_clip ? q_clip + h*head_dim : nullptr;
        len = head_dim;
        threshold = qk_threshold;
        apply_tau = is_global;
    } else if (rem < n_head + n_head_kv) {
        const int64_t h = rem - n_head;
        x = k + row*kv_len + h*head_dim;
        out = k_out + row*kv_len + h*head_dim;
        len = head_dim;
        threshold = qk_threshold;
    } else if (rem < n_head + 2*n_head_kv) {
        const int64_t h = rem - n_head - n_head_kv;
        x = v + row*kv_len + h*head_dim;
        out = v_out + row*kv_len + h*head_dim;
        len = head_dim;
        clip = false;
    } else {
        const int64_t h = rem - n_head - 2*n_head_kv;
        x = r + row*r_len + h*n_rel;
        out = r_out + row*r_len + h*n_rel;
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
    const float sum = detail::block_sum(part, red);

    if (clip) {
        const float inv = 1.0f / fmaxf(sqrtf(sum), threshold);
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
            float y = scale ? x[i]*scale[i] : x[i];
            y = y*inv;
            y = y*threshold;
            if (apply_tau) {
                y = y*tau;
            }
            out[i] = y;
        }
    } else {
        const float inv = 1.0f / sqrtf(sum/(float) len + rms_eps);
        for (int64_t i = threadIdx.x; i < len; i += blockDim.x) {
            out[i] = x[i]*inv;
        }
    }
}

__global__ void situ_kernel(const float * __restrict__ gate, const float * __restrict__ up,
                            float * __restrict__ out, int64_t n, float beta, float lb) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float act = tanhf(gate[i]*(1.0f/beta));
    act = act*beta;
    act = act*(1.0f/(1.0f + expf(-gate[i])));
    float u = up[i];
    if (lb > 0.0f) {
        u = tanhf(u*(1.0f/lb));
        u = u*lb;
    }
    out[i] = act*u;
}

__global__ void sigmoid_gate_mul_kernel(const float * __restrict__ a, const float * __restrict__ gate_logits,
                                        float * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i]*(1.0f/(1.0f + expf(-gate_logits[i])));
    }
}

__global__ void weighted_expert_sum_kernel(const float * __restrict__ experts, const float * __restrict__ weights,
                                           float * __restrict__ out, int64_t n_embd, int k) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_embd) {
        return;
    }
    const int64_t row = blockIdx.y;
    const int64_t base = row*n_embd*(int64_t) k;
    float sum = experts[base + i]*weights[row*k];
    for (int e = 1; e < k; ++e) {
        sum = sum + experts[base + (int64_t) e*n_embd + i]*weights[row*k + e];
    }
    out[row*n_embd + i] = sum;
}

__global__ void shape_output_logits_kernel(const float * __restrict__ logits_padded, float * __restrict__ out,
                                           int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        float x = logits_padded[i]*(1.0f/cap);
        x = tanhf(x);
        out[i] = x*cap;
    }
}

__global__ void softmax_logits_kernel(const float * __restrict__ logits, float * __restrict__ probs, int64_t n) {
    __shared__ float red[32];
    float local = -INFINITY;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        local = fmaxf(local, logits[i]);
    }
    const float mx = detail::block_max(local, red);

    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(logits[i] - mx);
        probs[i] = e;
        part += e;
    }
    const float sum = detail::block_sum(part, red);
    const float inv = 1.0f/sum;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        probs[i] = probs[i]*inv;
    }
}

__global__ void argmax_low_index_kernel(const float * __restrict__ x, int32_t * __restrict__ out, int64_t n) {
    __shared__ float shared_values[32];
    __shared__ int shared_indices[32];
    float best = -INFINITY;
    int best_index = 0x7fffffff;
    if (threadIdx.x < n) {
        best = x[threadIdx.x];
        best_index = (int) threadIdx.x;
    }
    for (int64_t i = threadIdx.x + blockDim.x; i < n; i += blockDim.x) {
        const float v = x[i];
        if (v > best) {
            best = v;
            best_index = (int) i;
        }
    }
    detail::block_max_index(best, best_index, shared_values, shared_indices);
    if (threadIdx.x == 0) {
        out[blockIdx.x] = best_index;
    }
}

__global__ void embedding_input_kernel(const float * __restrict__ table, int64_t token_id,
                                       const float * __restrict__ norm_weight, float * __restrict__ out,
                                       int64_t n_embd, float rms_eps) {
    __shared__ float red[32];
    const float * row = table + token_id*n_embd;
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        part += row[i]*row[i];
    }
    const float sum = detail::block_sum(part, red);
    const float inv = 1.0f/sqrtf(sum/(float) n_embd + rms_eps);
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        out[i] = (row[i]*inv)*norm_weight[i];
    }
}

int blocks_for(int64_t n) {
    return (int) ((n + threads - 1)/threads);
}

} // namespace

cudaError_t rms_norm_columns(const float * x, const float * weight, float * out,
                             int64_t rows, int64_t cols, float eps, cudaStream_t stream) {
    rms_norm_columns_kernel<<<(unsigned) cols, threads, 0, stream>>>(x, weight, out, rows, eps);
    return cudaGetLastError();
}

cudaError_t l2_clip_columns(const float * x, const float * scale, float * out,
                            int64_t rows, int64_t cols, float threshold, cudaStream_t stream) {
    l2_clip_columns_kernel<<<(unsigned) cols, threads, 0, stream>>>(x, scale, out, rows, threshold);
    return cudaGetLastError();
}

cudaError_t attention_conditioning(const float * q, const float * k, const float * v, const float * r,
                                   const float * q_clip, const float * rel_clip,
                                   float * q_out, float * k_out, float * v_out, float * r_out,
                                   int64_t head_dim, int64_t n_head, int64_t n_head_kv, int64_t n_rel,
                                   int64_t rows, float qk_threshold, float rel_threshold,
                                   float rms_eps, bool is_global, float tau, cudaStream_t stream) {
    const int64_t blocks = rows*(2*n_head + 2*n_head_kv);
    attention_conditioning_kernel<<<(unsigned) blocks, 128, 0, stream>>>(
        q, k, v, r, q_clip, rel_clip, q_out, k_out, v_out, r_out,
        head_dim, n_head, n_head_kv, n_rel, qk_threshold, rel_threshold, rms_eps, is_global, tau);
    return cudaGetLastError();
}

cudaError_t situ(const float * gate, const float * up, float * out, int64_t n,
                 float beta, float lb, cudaStream_t stream) {
    situ_kernel<<<blocks_for(n), threads, 0, stream>>>(gate, up, out, n, beta, lb);
    return cudaGetLastError();
}

cudaError_t sigmoid_gate_mul(const float * a, const float * gate_logits, float * out, int64_t n,
                             cudaStream_t stream) {
    sigmoid_gate_mul_kernel<<<blocks_for(n), threads, 0, stream>>>(a, gate_logits, out, n);
    return cudaGetLastError();
}

cudaError_t weighted_expert_sum(const float * experts, const float * weights, float * out,
                                int64_t n_embd, int k, int64_t rows, cudaStream_t stream) {
    dim3 grid((unsigned) blocks_for(n_embd), (unsigned) rows);
    weighted_expert_sum_kernel<<<grid, threads, 0, stream>>>(experts, weights, out, n_embd, k);
    return cudaGetLastError();
}

cudaError_t shape_output_logits(const float * logits_padded, float * out, int64_t n_vocab_unpadded,
                                float cap, cudaStream_t stream) {
    shape_output_logits_kernel<<<blocks_for(n_vocab_unpadded), threads, 0, stream>>>(
        logits_padded, out, n_vocab_unpadded, cap);
    return cudaGetLastError();
}

cudaError_t softmax_logits(const float * logits, float * probs, int64_t n, cudaStream_t stream) {
    softmax_logits_kernel<<<1, reduction_threads, 0, stream>>>(logits, probs, n);
    return cudaGetLastError();
}

cudaError_t argmax_low_index(const float * x, int32_t * out, int64_t n, cudaStream_t stream) {
    argmax_low_index_kernel<<<1, reduction_threads, 0, stream>>>(x, out, n);
    return cudaGetLastError();
}

cudaError_t embedding_input(const float * table, int64_t token_id, const float * norm_weight,
                            float * out, int64_t n_embd, float rms_eps, cudaStream_t stream) {
    embedding_input_kernel<<<1, threads, 0, stream>>>(table, token_id, norm_weight, out, n_embd, rms_eps);
    return cudaGetLastError();
}

} // namespace ember::ops::cuda
