#include "ember_glue_cuda.cuh"
#include "glue_device.cuh"

#include <math.h>
#include <cooperative_groups.h>

namespace ember::ops::cuda {
namespace {

constexpr int threads = 256;
constexpr int control_threads = 1024;
constexpr int max_control_rank = 128;

struct mix_args {
    const float * states[max_mix_states];
};

// grid.x = rows, grid.y = query column. States are canonical: newest block first, current last.
__global__ void mix_depth_kernel(mix_args args, int n_states, const float * __restrict__ query,
                                 float * __restrict__ out, int64_t n_embd, int64_t n_queries) {
    __shared__ float inv_rms[max_mix_states];
    __shared__ float scores[max_mix_states];
    __shared__ float probs[max_mix_states];

    const int64_t row = blockIdx.x;
    const int64_t qi = blockIdx.y;
    const float * qp = query + row*n_embd*n_queries + qi*n_embd;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    // Split states into contiguous segments when few states are present. Partial sums are
    // combined in ascending segment order, keeping the reduction deterministic while using
    // all eight warps for the common one-to-four-state cases.
    __shared__ float square_parts[max_mix_states*8];
    __shared__ float dot_parts[max_mix_states*8];
    const int n_warps = blockDim.x >> 5;
    const int warps_per_state = n_warps/n_states > 0 ? n_warps/n_states : 1;
    const int s = warp % n_states;
    const int segment = warp/n_states;
    if (segment < warps_per_state) {
        const float * x = args.states[s] + row*n_embd;
        const int64_t begin = (n_embd*segment)/warps_per_state;
        const int64_t end = (n_embd*(segment + 1))/warps_per_state;
        float square_part = 0.0f;
        float dot_part = 0.0f;
        for (int64_t i = begin + lane; i < end; i += 32) {
            const float xv = x[i];
            square_part += xv*xv;
            dot_part += xv*qp[i];
        }
        square_part = detail::warp_sum(square_part);
        dot_part = detail::warp_sum(dot_part);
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
        inv_rms[threadIdx.x] = 1.0f/sqrtf(square_sum/(float) n_embd + 1e-6f);
        scores[threadIdx.x] = (dot*inv_rms[threadIdx.x])/sqrtf((float) n_embd);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float mx = scores[0];
        for (int s = 1; s < n_states; ++s) {
            mx = fmaxf(mx, scores[s]);
        }
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            probs[s] = expf(scores[s] - mx);
            sum += probs[s];
        }
        const float inv = 1.0f/sum;
        for (int s = 0; s < n_states; ++s) {
            probs[s] = probs[s]*inv;
        }
    }
    __syncthreads();

    float * op = out + row*n_embd*n_queries + qi*n_embd;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            const float normalized = args.states[s][row*n_embd + i]*inv_rms[s];
            acc += probs[s]*normalized;
        }
        op[i] = acc;
    }
}

__global__ void control_gate_kernel(const float * __restrict__ cur, const float * __restrict__ message,
                                    const float * __restrict__ ctrl_down,
                                    const float * __restrict__ ctrl_gain,
                                    const float * __restrict__ ctrl_forget,
                                    float * __restrict__ out,
                                    int64_t n_embd, int64_t rank, float norm_eps) {
    __shared__ float red[32];
    __shared__ float z[max_control_rank];
    __shared__ float inv_cur;
    __shared__ float inv_msg;

    const int64_t row = blockIdx.x;
    const float * cp = cur + row*n_embd;
    const float * mp = message + row*n_embd;
    float * op = out + row*n_embd;

    float cs = 0.0f;
    float ms = 0.0f;
    for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
        cs += cp[i]*cp[i];
        ms += mp[i]*mp[i];
    }
    cs = detail::block_sum(cs, red);
    ms = detail::block_sum(ms, red);
    if (threadIdx.x == 0) {
        inv_cur = 1.0f/sqrtf(cs/(float) n_embd + norm_eps);
        inv_msg = 1.0f/sqrtf(ms/(float) n_embd + norm_eps);
    }
    __syncthreads();

    const int64_t input_width = 2*n_embd;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;

    // One warp per rank column keeps the down-projection loads coalesced. Rank 64 uses
    // two columns per warp with 32 resident warps.
    for (int64_t r = warp; r < rank; r += n_warps) {
        float acc = 0.0f;
        for (int64_t i = lane; i < n_embd; i += 32) {
            acc += ctrl_down[i + r*input_width]*(cp[i]*inv_cur);
        }
        for (int64_t i = lane; i < n_embd; i += 32) {
            acc += ctrl_down[n_embd + i + r*input_width]*(mp[i]*inv_msg);
        }
        acc = detail::warp_sum(acc);
        if (lane == 0) {
            z[r] = acc;
        }
    }
    __syncthreads();

    // Each output column of gain/forget is contiguous over rank. Assign one warp to an
    // output so those columns are read coalesced instead of striding by rank across lanes.
    for (int64_t i = warp; i < n_embd; i += n_warps) {
        float gain_acc = 0.0f;
        float forget_acc = 0.0f;
        for (int64_t r = lane; r < rank; r += 32) {
            const float zv = z[r];
            gain_acc += ctrl_gain[r + i*rank]*zv;
            forget_acc += ctrl_forget[r + i*rank]*zv;
        }
        gain_acc = detail::warp_sum(gain_acc);
        forget_acc = detail::warp_sum(forget_acc);
        if (lane == 0) {
            const float gain = tanhf(gain_acc);
            const float forget = tanhf(forget_acc);
            const float retained = cp[i] - forget*cp[i];
            const float injected = gain*mp[i];
            op[i] = retained + injected;
        }
    }
}

constexpr int control_coop_blocks = 16;
constexpr int control_coop_threads = 1024;
constexpr int control_down_split = 8;

// Multi-block single-row controller. out[0..rank+1] is temporary scratch before the final
// output overwrite; the host contract does not permit aliasing inputs and outputs.
__global__ void control_gate_coop_kernel(const float * __restrict__ cur,
                                         const float * __restrict__ message,
                                         const float * __restrict__ ctrl_down,
                                         const float * __restrict__ ctrl_gain,
                                         const float * __restrict__ ctrl_forget,
                                         float * __restrict__ out,
                                         int64_t n_embd, int64_t rank, float norm_eps) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    __shared__ float red[32];
    __shared__ float zlocal[max_control_rank];

    const float * cp = cur;
    const float * mp = message;
    float * op = out;

    if (blockIdx.x == 0) {
        float cs = 0.0f;
        float ms = 0.0f;
        for (int64_t i = threadIdx.x; i < n_embd; i += blockDim.x) {
            cs += cp[i]*cp[i];
            ms += mp[i]*mp[i];
        }
        cs = detail::block_sum(cs, red);
        ms = detail::block_sum(ms, red);
        if (threadIdx.x == 0) {
            op[0] = 1.0f/sqrtf(cs/(float) n_embd + norm_eps);
            op[1] = 1.0f/sqrtf(ms/(float) n_embd + norm_eps);
            __threadfence();
        }
    }
    grid.sync();

    const float inv_cur = op[0];
    const float inv_msg = op[1];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int64_t input_width = 2*n_embd;

    // Split every rank column into contiguous input segments. The partials are later
    // added in ascending segment order, keeping the reduction deterministic while using
    // enough warps to spread the weight traffic across the device.
    const int total_work_warps = warps_per_block*gridDim.x;
    for (int item = warp*gridDim.x + blockIdx.x;
         item < rank*control_down_split; item += total_work_warps) {
        const int64_t r = item % rank;
        const int part = item / rank;
        const int64_t begin = (input_width*part)/control_down_split;
        const int64_t end = (input_width*(part + 1))/control_down_split;
        float acc = 0.0f;
        for (int64_t i = begin + lane; i < end; i += 32) {
            const float xv = i < n_embd ? cp[i]*inv_cur : mp[i - n_embd]*inv_msg;
            acc += ctrl_down[i + r*input_width]*xv;
        }
        acc = detail::warp_sum(acc);
        if (lane == 0) {
            op[2 + part*rank + r] = acc;
        }
    }
    __threadfence();
    grid.sync();

    for (int64_t r = threadIdx.x; r < rank; r += blockDim.x) {
        float acc = op[2 + r];
        for (int part = 1; part < control_down_split; ++part) {
            acc += op[2 + part*rank + r];
        }
        zlocal[r] = acc;
    }
    __syncthreads();
    grid.sync();

    const int global_warp = blockIdx.x*warps_per_block + warp;
    const int total_warps = gridDim.x*warps_per_block;
    for (int64_t i = global_warp; i < n_embd; i += total_warps) {
        float gain_acc = 0.0f;
        float forget_acc = 0.0f;
        for (int64_t r = lane; r < rank; r += 32) {
            const float zv = zlocal[r];
            gain_acc += ctrl_gain[r + i*rank]*zv;
            forget_acc += ctrl_forget[r + i*rank]*zv;
        }
        gain_acc = detail::warp_sum(gain_acc);
        forget_acc = detail::warp_sum(forget_acc);
        if (lane == 0) {
            const float gain = tanhf(gain_acc);
            const float forget = tanhf(forget_acc);
            const float retained = cp[i] - forget*cp[i];
            const float injected = gain*mp[i];
            op[i] = retained + injected;
        }
    }
}

} // namespace

cudaError_t mix_depth(const float * const * states_host, int n_states,
                      const float * query, float * out, int64_t n_embd, int64_t n_queries,
                      int64_t rows, cudaStream_t stream) {
    if (!states_host || n_states < 1 || n_states > max_mix_states) {
        return cudaErrorInvalidValue;
    }
    mix_args args{};
    for (int i = 0; i < n_states; ++i) {
        args.states[i] = states_host[i];
    }
    dim3 grid((unsigned) rows, (unsigned) n_queries);
    mix_depth_kernel<<<grid, threads, 0, stream>>>(args, n_states, query, out, n_embd, n_queries);
    return cudaGetLastError();
}

cudaError_t control_gate(const float * cur, const float * message, const float * ctrl_down,
                         const float * ctrl_gain, const float * ctrl_forget, float * out,
                         int64_t n_embd, int64_t rank, float norm_eps, int64_t rows,
                         cudaStream_t stream) {
    if (rank <= 0 || rank > max_control_rank) {
        return cudaErrorInvalidValue;
    }
    if (rows == 1 && n_embd >= control_down_split*rank + 2) {
        void* args[] = {&cur, &message, &ctrl_down, &ctrl_gain, &ctrl_forget, &out,
                        &n_embd, &rank, &norm_eps};
        return cudaLaunchCooperativeKernel((const void*) control_gate_coop_kernel,
                                           dim3(control_coop_blocks), dim3(control_coop_threads),
                                           args, 0, stream);
    }
    control_gate_kernel<<<(unsigned) rows, control_threads, 0, stream>>>(
        cur, message, ctrl_down, ctrl_gain, ctrl_forget, out, n_embd, rank, norm_eps);
    return cudaGetLastError();
}

} // namespace ember::ops::cuda
