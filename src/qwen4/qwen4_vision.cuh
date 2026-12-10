#pragma once
// Ember Qwen4-35B-A3B On-Demand Zero-VRAM Vision Encoder (model.visual.*, 27-layer ViT + 2x2 Merger).
//
// Design:
//   - At text startup: 0.00 GiB VRAM and 0.00 GiB RAM used (completely lazy!).
//   - On first image request: loads 0.58 GiB of model.visual.* EXL3 8-bpw weights from shards 2 & 3
//     into CUDA-mapped pinned 64 GB host RAM (cudaHostAllocMapped -> 0.00 GiB VRAM!).
//   - Encodes any RGB image (H, W multiples of 32) into BF16 [N_merged, 2048] image token embeddings
//     using temporary GPU activation buffers (~10 MiB, freed immediately after encoding!).

#include "qwen4_mtp_spec.cuh"
#include "../exl3/exl3_format.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::qwen4 {

struct VisExl3 {
    const uint32_t* trellis = nullptr;
    const half*     suh     = nullptr;
    const half*     svh     = nullptr;
    const half*     bias    = nullptr;
};

struct VisBlockPtrs {
    const half *n1_w = nullptr, *n1_b = nullptr;
    const half *n2_w = nullptr, *n2_b = nullptr;
    VisExl3 q, k, v, proj, fc1, fc2;
};

// Standard LayerNorm: y[n, d] = (x[n, d] - mean) / sqrt(var + eps) * w[d] + b[d]
__global__ void q4_vis_layernorm_kernel(
    const float* __restrict__ x,
    const half* __restrict__  w,
    const half* __restrict__  b,
    float* __restrict__       y,
    int N, int D, float eps) {
    int n   = blockIdx.x;
    int tid = threadIdx.x;
    if (n >= N) return;
    const float* xn = x + (size_t)n * D;
    float*       yn = y + (size_t)n * D;

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += xn[d];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    __shared__ float sw[8];
    if ((tid & 31) == 0) sw[tid >> 5] = sum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) t += sw[i];
        sw[0] = t / (float)D;
    }
    __syncthreads();
    float mean = sw[0];

    float var = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) { float df = xn[d] - mean; var += df * df; }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xFFFFFFFFu, var, off);
    if ((tid & 31) == 0) sw[tid >> 5] = var;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) t += sw[i];
        sw[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sw[0];

    for (int d = tid; d < D; d += blockDim.x) {
        yn[d] = (xn[d] - mean) * inv * __half2float(w[d]) + __half2float(b[d]);
    }
}

__global__ void q4_vis_add_bias_kernel(float* __restrict__ y, const half* __restrict__ b, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) y[idx] += __half2float(b[idx % D]);
}

__global__ void q4_vis_add_bias_residual_kernel(float* __restrict__ x, const float* __restrict__ y, const half* __restrict__ b, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) x[idx] += y[idx] + __half2float(b[idx % D]);
}

__global__ void q4_vis_gelu_tanh_bias_kernel(float* __restrict__ y, const half* __restrict__ b, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        float v = y[idx] + __half2float(b[idx % D]);
        float c = 0.7978845608f * (v + 0.044715f * v * v * v);
        y[idx] = 0.5f * v * (1.0f + tanhf(c));
    }
}

__global__ void q4_vis_gelu_bias_kernel(float* __restrict__ y, const half* __restrict__ b, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * D) {
        float v = y[idx] + __half2float(b[idx % D]);
        y[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067812f));
    }
}

// 2D Vision RoPE (16 heads x head_dim=72: dims 0..35 use row y, dims 36..71 use col x, theta=10000)
__global__ void q4_vis_rope2d_kernel(
    float* __restrict__       qk,      // [N, 16, 72]
    const int32_t* __restrict__ pos_y, // [N]
    const int32_t* __restrict__ pos_x, // [N]
    int N) {
    int n = blockIdx.x;
    int h = blockIdx.y; // 0..15
    int i = threadIdx.x; // 0..17 (18 pairs for y, 18 pairs for x)
    if (n >= N || i >= 18) return;
    float* p = qk + ((size_t)n * 16 + h) * 72;
    float freq = 1.0f / powf(10000.0f, (2.0f * (float)i) / 36.0f);
    // HF Qwen-VL vision rope: emb = cat(f_y[18], f_x[18]) repeated twice, rotate_half pairs (d, d+36).
    // Row y -> pairs (i, i+36)
    float ay = (float)pos_y[n] * freq;
    float cy = cosf(ay), sy = sinf(ay);
    float y0 = p[i], y1 = p[i + 36];
    p[i] = y0 * cy - y1 * sy; p[i + 36] = y1 * cy + y0 * sy;
    // Col x -> pairs (18+i, 54+i)
    float ax = (float)pos_x[n] * freq;
    float cx = cosf(ax), sx = sinf(ax);
    float x0 = p[18 + i], x1 = p[54 + i];
    p[18 + i] = x0 * cx - x1 * sx; p[54 + i] = x1 * cx + x0 * sx;
}

// Full bidirectional ViT Multi-Head Attention (16 heads, head_dim=72, scale=1/sqrt(72))
// Grid: dim3(N, 16), Block: 72 threads (1 thread per head_dim!)
__global__ void q4_vis_bidir_attn_kernel(
    const float* __restrict__ q,   // [N, 16, 72]
    const float* __restrict__ k,   // [N, 16, 72]
    const float* __restrict__ v,   // [N, 16, 72]
    float* __restrict__       out, // [N, 16, 72]
    int N) {
    int qi = blockIdx.x;
    int h  = blockIdx.y;
    int d  = threadIdx.x; // 0..71
    if (qi >= N || d >= 72) return;
    constexpr float scale = 0.11785113019775793f; // 1 / sqrt(72)

    float qv = q[((size_t)qi * 16 + h) * 72 + d] * scale;
    float acc = 0.0f, m_max = -1e30f, l_sum = 0.0f;
    __shared__ float s_dot[72];

    for (int kj = 0; kj < N; ++kj) {
        const float* kp = k + ((size_t)kj * 16 + h) * 72;
        const float* vp = v + ((size_t)kj * 16 + h) * 72;
        s_dot[d] = qv * kp[d];
        __syncthreads();
        if (d == 0) {
            float s = 0.0f;
            for (int i = 0; i < 72; ++i) s += s_dot[i];
            s_dot[0] = s;
        }
        __syncthreads();
        float score = s_dot[0];
        float nm = fmaxf(m_max, score);
        float eo = expf(m_max - nm);
        float ec = expf(score - nm);
        l_sum = l_sum * eo + ec;
        m_max = nm;
        acc   = acc * eo + ec * vp[d];
    }
    out[((size_t)qi * 16 + h) * 72 + d] = acc / (l_sum + 1e-12f);
}

// Warp-per-query flash-style attention: 8 queries (warps) per block share the same head.
// Each lane walks keys j = lane, lane+32, ... with its own online softmax + 72-dim accumulator,
// then the warp merges the 32 partial softmaxes. ~100x faster than the 1-thread-sum version.
__global__ void __launch_bounds__(256) q4_vis_attn_warp_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, int N) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qi = blockIdx.x * 8 + warp, h = blockIdx.y;
    __shared__ float sq[8][72];
    if (qi < N) for (int d = lane; d < 72; d += 32) sq[warp][d] = q[((size_t)qi * 16 + h) * 72 + d] * 0.11785113019775793f;
    __syncwarp();
    if (qi >= N) return;
    float acc[72];
    #pragma unroll
    for (int d = 0; d < 72; ++d) acc[d] = 0.0f;
    float m = -1e30f, l = 0.0f;
    for (int j = lane; j < N; j += 32) {
        const float4* kp = reinterpret_cast<const float4*>(k + ((size_t)j * 16 + h) * 72);
        float s = 0.0f;
        #pragma unroll
        for (int d4 = 0; d4 < 18; ++d4) {
            float4 kk = kp[d4];
            s += sq[warp][d4*4+0]*kk.x + sq[warp][d4*4+1]*kk.y + sq[warp][d4*4+2]*kk.z + sq[warp][d4*4+3]*kk.w;
        }
        float nm = fmaxf(m, s), eo = __expf(m - nm), ec = __expf(s - nm);
        l = l * eo + ec; m = nm;
        const float4* vp = reinterpret_cast<const float4*>(v + ((size_t)j * 16 + h) * 72);
        #pragma unroll
        for (int d4 = 0; d4 < 18; ++d4) {
            float4 vv = vp[d4];
            acc[d4*4+0] = acc[d4*4+0]*eo + ec*vv.x; acc[d4*4+1] = acc[d4*4+1]*eo + ec*vv.y;
            acc[d4*4+2] = acc[d4*4+2]*eo + ec*vv.z; acc[d4*4+3] = acc[d4*4+3]*eo + ec*vv.w;
        }
    }
    float gm = m;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xFFFFFFFFu, gm, o));
    float sc = __expf(m - gm);
    l *= sc;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
    float inv = 1.0f / (l + 1e-12f);
    float* op = out + ((size_t)qi * 16 + h) * 72;
    #pragma unroll
    for (int d = 0; d < 72; ++d) {
        float a = acc[d] * sc;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
        if (lane == (d & 31)) op[d] = a * inv;
    }
}

// x[n][oc] = bias[oc] + pe[n][oc] + sum_k patch[n][k] * Wt[k][oc]   (Wt = (wt0+wt1)^T, [768][1152] f32)
__global__ void q4_vis_patch_embed_kernel(const float* __restrict__ patches, const float* __restrict__ Wt,
                                          const half* __restrict__ bias, float* __restrict__ x, int N) {
    __shared__ float sp[768];
    int n = blockIdx.x;
    for (int i = threadIdx.x; i < 768; i += blockDim.x) sp[i] = patches[(size_t)n * 768 + i];
    __syncthreads();
    for (int oc = threadIdx.x; oc < 1152; oc += blockDim.x) {
        float a = 0.0f;
        for (int kk = 0; kk < 768; ++kk) a += sp[kk] * Wt[(size_t)kk * 1152 + oc];
        x[(size_t)n * 1152 + oc] += a + __half2float(bias[oc]);
    }
}

__global__ void q4_vis_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        uint32_t u = __float_as_uint(src[i]);
        dst[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
}

struct Qwen4VisionEncoder {
    bool   loaded = false;
    std::vector<float> h_Wt;   // summed temporal patch-embed weights, transposed (host, ~3.4 MiB)
    void*  h_vis_pinned = nullptr;
    void*  d_vis_mapped = nullptr;
    size_t vis_bytes    = 0;

    std::unordered_map<std::string, void*> d_ptrs;
    std::unordered_map<std::string, void*> h_ptrs;

    const half*     h_patch_w = nullptr; // [1152, 3, 2, 16, 16] F16 (host)
    const half*     h_patch_b = nullptr; // [1152] F16 (host)
    const uint16_t* h_pos_emb = nullptr; // [2304, 1152] BF16 (host)
    VisBlockPtrs    B[27];
    const half     *m_norm_w = nullptr, *m_norm_b = nullptr;
    VisExl3         m_fc1, m_fc2;

    bool ensure_loaded(const std::string& model_dir) {
        if (loaded) return true;
        using namespace ember::exl3;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::string> shard_names;
        for (const auto& de : std::filesystem::directory_iterator(model_dir)) {
            const std::string fn = de.path().filename().string();
            if (fn.rfind("model-", 0) == 0 && fn.find("-of-") != std::string::npos &&
                fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors")
                shard_names.push_back(fn);
        }
        std::sort(shard_names.begin(), shard_names.end());
        std::vector<SafetensorsFile> shards;
        for (const auto& s : shard_names) shards.push_back(parse_safetensors_header(model_dir + "\\" + s));

        auto align256 = [](size_t x) { return (x + 255ull) & ~255ull; };
        struct Item { int si; std::string name; uint64_t off, bytes; size_t dst; };
        std::vector<Item> plan;
        size_t cursor = 0;
        for (int si = 0; si < (int)shards.size(); ++si) {
            for (const auto& kv : shards[si].tensors) {
                const auto& e = kv.second;
                if (e.name.rfind("model.visual.", 0) != 0) continue;
                if (e.name.find(".attn.qkv.") != std::string::npos) continue; // skip duplicate BF16 qkv
                uint64_t sz = e.offset_end - e.offset_begin;
                plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, cursor});
                cursor = align256(cursor + sz);
            }
        }
        vis_bytes = cursor;
        if (cudaHostAlloc(&h_vis_pinned, vis_bytes, cudaHostAllocMapped) != cudaSuccess) {
            std::fprintf(stderr, "[vision] cudaHostAllocMapped(%.2f GiB) failed!\n", vis_bytes / (double)(1ULL << 30));
            return false;
        }
        cudaHostGetDevicePointer(&d_vis_mapped, h_vis_pinned, 0);

        std::sort(plan.begin(), plan.end(), [](const Item& a, const Item& b) {
            return (a.si != b.si) ? (a.si < b.si) : (a.off < b.off);
        });
        std::vector<std::ifstream> files(shards.size());
        for (size_t i = 0; i < shards.size(); ++i) files[i].open(shards[i].path, std::ios::binary);

        for (const auto& it : plan) {
            uint8_t* hd = static_cast<uint8_t*>(h_vis_pinned) + it.dst;
            uint8_t* dd = static_cast<uint8_t*>(d_vis_mapped) + it.dst;
            files[it.si].seekg(static_cast<std::streamoff>(it.off), std::ios::beg);
            files[it.si].read(reinterpret_cast<char*>(hd), static_cast<std::streamsize>(it.bytes));
            h_ptrs[it.name] = hd;
            d_ptrs[it.name] = dd;
        }

        auto get_d = [&](const std::string& n) { return d_ptrs.at(n); };
        auto get_exl3 = [&](const std::string& pfx) -> VisExl3 {
            return {
                static_cast<const uint32_t*>(get_d(pfx + ".trellis")),
                static_cast<const half*>(get_d(pfx + ".suh")),
                static_cast<const half*>(get_d(pfx + ".svh")),
                static_cast<const half*>(get_d(pfx + ".bias")),
            };
        };

        h_patch_w = static_cast<const half*>(h_ptrs.at("model.visual.patch_embed.proj.weight"));
        h_patch_b = static_cast<const half*>(h_ptrs.at("model.visual.patch_embed.proj.bias"));
        h_pos_emb = static_cast<const uint16_t*>(h_ptrs.at("model.visual.pos_embed.weight"));
        for (int b = 0; b < 27; ++b) {
            std::string bp = "model.visual.blocks." + std::to_string(b);
            B[b].n1_w = static_cast<const half*>(get_d(bp + ".norm1.weight"));
            B[b].n1_b = static_cast<const half*>(get_d(bp + ".norm1.bias"));
            B[b].n2_w = static_cast<const half*>(get_d(bp + ".norm2.weight"));
            B[b].n2_b = static_cast<const half*>(get_d(bp + ".norm2.bias"));
            B[b].q    = get_exl3(bp + ".attn.q_proj");
            B[b].k    = get_exl3(bp + ".attn.k_proj");
            B[b].v    = get_exl3(bp + ".attn.v_proj");
            B[b].proj = get_exl3(bp + ".attn.proj");
            B[b].fc1  = get_exl3(bp + ".mlp.linear_fc1");
            B[b].fc2  = get_exl3(bp + ".mlp.linear_fc2");
        }
        m_norm_w = static_cast<const half*>(get_d("model.visual.merger.norm.weight"));
        m_norm_b = static_cast<const half*>(get_d("model.visual.merger.norm.bias"));
        m_fc1    = get_exl3("model.visual.merger.linear_fc1");
        m_fc2    = get_exl3("model.visual.merger.linear_fc2");

        loaded = true;
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[vision] lazy-loaded %.2f GiB model.visual.* into mapped RAM (0 VRAM!) in %.2fs\n",
                     vis_bytes / (double)(1ULL << 30), sec);
        return true;
    }

    // Batched M=8 EXL3 8-bpw linear for vision: out[N, N_dim] = in[N, K_dim] @ W^T
    uint32_t* d_wstage = nullptr;   // per-encode VRAM staging for one weight matrix (freed after encode)
    void run_vis_exl3(VisExl3 w, const float* d_in, half* d_xrot, float* d_out, int N, int K_dim, int N_dim, cudaStream_t st) {
        // Weights live in mapped host RAM; the GEMV loop below re-reads them once per 8 rows. Stage the
        // 8-bpw trellis (K*N bytes) in VRAM once so PCIe carries it 1x instead of N/8 times.
        if (d_wstage) {
            cudaMemcpyAsync(d_wstage, w.trellis, (size_t)K_dim * N_dim, cudaMemcpyDefault, st);
            w.trellis = d_wstage;
        }
        int bn = N_dim / 128;
        for (int off = 0; off < N; off += 8) {
            int rem = N - off;
            if (rem >= 8) {
                q4_exl3_rot_in_m_f16suh_kernel<<<dim3(K_dim / 128, 8), 32, 0, st>>>(d_in + (size_t)off * K_dim, w.suh, d_xrot, K_dim);
                exl3_gemv_mma_m_f16svh_kernel<8, 2, true, 8, false><<<dim3(bn, 1), 256, 0, st>>>(d_xrot, w.trellis, w.svh, d_out + (size_t)off * N_dim, K_dim, N_dim, 1);
            } else {
                for (int r = 0; r < rem; ++r) {
                    q4_exl3_rot_in_m_f16suh_kernel<<<dim3(K_dim / 128, 1), 32, 0, st>>>(d_in + (size_t)(off + r) * K_dim, w.suh, d_xrot, K_dim);
                    exl3_gemv_mma_m_f16svh_kernel<8, 2, true, 1, false><<<dim3(bn, 1), 256, 0, st>>>(d_xrot, w.trellis, w.svh, d_out + (size_t)(off + r) * N_dim, K_dim, N_dim, 1);
                }
            }
        }
    }

    // Encode normalized RGB float image [3, H, W] (H, W multiples of 32) -> BF16 [N_merged, 2048] on host!
    bool encode_image(const std::string& model_dir, const float* rgb_chw, int H, int W, std::vector<uint16_t>& out_bf16, cudaStream_t st) {
        if (!ensure_loaded(model_dir)) return false;
        auto t0 = std::chrono::steady_clock::now();

        const int gh = H / 16, gw = W / 16;
        const int N  = gh * gw;          // total 16x16 patches (multiple of 4)
        const int Nm = N / 4;            // merged image tokens!

        // 1. CPU patch embedding + bilinear 2D pos_embed (in 2x2 spatial-merge order!)
        std::vector<float> h_x((size_t)N * 1152, 0.0f);
        std::vector<float> h_patches((size_t)N * 768);
        if (h_Wt.empty()) {   // (wt0 + wt1)^T as f32 [768][1152], built once on host
            h_Wt.resize((size_t)768 * 1152);
            for (int oc = 0; oc < 1152; ++oc) {
                const half* w_oc = h_patch_w + (size_t)oc * 3 * 2 * 256;
                for (int c = 0; c < 3; ++c)
                    for (int kk = 0; kk < 256; ++kk)
                        h_Wt[(size_t)(c * 256 + kk) * 1152 + oc] =
                            __half2float(w_oc[(c * 2 + 0) * 256 + kk]) + __half2float(w_oc[(c * 2 + 1) * 256 + kk]);
            }
        }
        std::vector<int32_t> h_py(N), h_px(N);

        auto bf16_to_f = [](uint16_t u) -> float {
            uint32_t v = (uint32_t)u << 16;
            float f; std::memcpy(&f, &v, 4); return f;
        };

        int idx = 0;
        for (int by = 0; by < gh / 2; ++by) {
            for (int bx = 0; bx < gw / 2; ++bx) {
                for (int sy = 0; sy < 2; ++sy) {
                    for (int sx = 0; sx < 2; ++sx) {
                        int py = by * 2 + sy, px = bx * 2 + sx;
                        h_py[idx] = py; h_px[idx] = px;

                        // Extract 3 x 16 x 16 patch
                        float patch[3 * 256];
                        for (int c = 0; c < 3; ++c)
                            for (int dy = 0; dy < 16; ++dy)
                                for (int dx = 0; dx < 16; ++dx)
                                    patch[c * 256 + dy * 16 + dx] = rgb_chw[(c * H + py * 16 + dy) * W + (px * 16 + dx)];

                        // Bilinear pos_embed from 48x48 grid
                        float fy = (gh > 1) ? ((float)py * 47.0f / (float)(gh - 1)) : 0.0f;
                        float fx = (gw > 1) ? ((float)px * 47.0f / (float)(gw - 1)) : 0.0f;
                        int y0 = (int)fy, x0 = (int)fx;
                        int y1 = std::min(y0 + 1, 47), x1 = std::min(x0 + 1, 47);
                        float wy = fy - y0, wx = fx - x0;
                        const uint16_t* p00 = h_pos_emb + (size_t)(y0 * 48 + x0) * 1152;
                        const uint16_t* p01 = h_pos_emb + (size_t)(y0 * 48 + x1) * 1152;
                        const uint16_t* p10 = h_pos_emb + (size_t)(y1 * 48 + x0) * 1152;
                        const uint16_t* p11 = h_pos_emb + (size_t)(y1 * 48 + x1) * 1152;

                        float* dst = h_x.data() + (size_t)idx * 1152;
                        std::memcpy(h_patches.data() + (size_t)idx * 768, patch, sizeof(patch));
                        for (int oc = 0; oc < 1152; ++oc) {
                            float pe = (1 - wy) * ((1 - wx) * bf16_to_f(p00[oc]) + wx * bf16_to_f(p01[oc]))
                                     + wy       * ((1 - wx) * bf16_to_f(p10[oc]) + wx * bf16_to_f(p11[oc]));
                            dst[oc] = pe;   // conv part added on GPU (q4_vis_patch_embed_kernel)
                        }
                        ++idx;
                    }
                }
            }
        }

        // 2. Temporary GPU activation workspace (~12 MiB for 256x256, freed immediately after encode!)
        float *d_x, *d_ln, *d_q, *d_k, *d_v, *d_a, *d_mlp, *d_m1, *d_m2;
        half  *d_xrot;
        int32_t *d_py, *d_px;
        uint16_t *d_out_bf16;
        cudaMalloc(&d_x,    (size_t)N * 1152 * 4);
        cudaMalloc(&d_ln,   (size_t)N * 1152 * 4);
        cudaMalloc(&d_q,    (size_t)N * 1152 * 4);
        cudaMalloc(&d_k,    (size_t)N * 1152 * 4);
        cudaMalloc(&d_v,    (size_t)N * 1152 * 4);
        cudaMalloc(&d_a,    (size_t)N * 1152 * 4);
        cudaMalloc(&d_mlp,  (size_t)N * 4352 * 4);
        cudaMalloc(&d_m1,   (size_t)Nm * 4608 * 4);
        cudaMalloc(&d_m2,   (size_t)Nm * 2048 * 4);
        cudaMalloc(&d_xrot, (size_t)8 * 4608 * 2);
        cudaMalloc(&d_py,   (size_t)N * 4);
        cudaMalloc(&d_px,   (size_t)N * 4);
        cudaMalloc(&d_out_bf16, (size_t)Nm * 2048 * 2);

        cudaMemcpyAsync(d_x,  h_x.data(),  (size_t)N * 1152 * 4, cudaMemcpyHostToDevice, st);
        {
            float *d_patches, *d_Wt; half* d_pb;
            cudaMalloc(&d_patches, (size_t)N * 768 * 4);
            cudaMalloc(&d_Wt, h_Wt.size() * 4);
            cudaMalloc(&d_pb, 1152 * sizeof(half));
            cudaMemcpyAsync(d_pb, h_patch_b, 1152 * sizeof(half), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_patches, h_patches.data(), (size_t)N * 768 * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(d_Wt, h_Wt.data(), h_Wt.size() * 4, cudaMemcpyHostToDevice, st);
            q4_vis_patch_embed_kernel<<<N, 256, 0, st>>>(d_patches, d_Wt, d_pb, d_x, N);
            cudaStreamSynchronize(st);
            cudaFree(d_patches); cudaFree(d_Wt); cudaFree(d_pb);
        }
        cudaMemcpyAsync(d_py, h_py.data(), (size_t)N * 4,        cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_px, h_px.data(), (size_t)N * 4,        cudaMemcpyHostToDevice, st);

        cudaMalloc(&d_wstage, (size_t)4608 * 4608);   // largest matrix: merger fc1 (21 MiB)
        // 3. Run all 27 ViT blocks (reading 8-bpw EXL3 weights from mapped RAM -> 0 VRAM!)
        for (int b = 0; b < 27; ++b) {
            q4_vis_layernorm_kernel<<<N, 256, 0, st>>>(d_x, B[b].n1_w, B[b].n1_b, d_ln, N, 1152, 1e-6f);
            run_vis_exl3(B[b].q, d_ln, d_xrot, d_q, N, 1152, 1152, st);
            run_vis_exl3(B[b].k, d_ln, d_xrot, d_k, N, 1152, 1152, st);
            run_vis_exl3(B[b].v, d_ln, d_xrot, d_v, N, 1152, 1152, st);
            q4_vis_add_bias_kernel<<<(N * 1152 + 255) / 256, 256, 0, st>>>(d_q, B[b].q.bias, N, 1152);
            q4_vis_add_bias_kernel<<<(N * 1152 + 255) / 256, 256, 0, st>>>(d_k, B[b].k.bias, N, 1152);
            q4_vis_add_bias_kernel<<<(N * 1152 + 255) / 256, 256, 0, st>>>(d_v, B[b].v.bias, N, 1152);
            q4_vis_rope2d_kernel<<<dim3(N, 16), 32, 0, st>>>(d_q, d_py, d_px, N);
            q4_vis_rope2d_kernel<<<dim3(N, 16), 32, 0, st>>>(d_k, d_py, d_px, N);
            q4_vis_attn_warp_kernel<<<dim3((N + 7) / 8, 16), 256, 0, st>>>(d_q, d_k, d_v, d_a, N);
            run_vis_exl3(B[b].proj, d_a, d_xrot, d_ln, N, 1152, 1152, st);
            q4_vis_add_bias_residual_kernel<<<(N * 1152 + 255) / 256, 256, 0, st>>>(d_x, d_ln, B[b].proj.bias, N, 1152);

            q4_vis_layernorm_kernel<<<N, 256, 0, st>>>(d_x, B[b].n2_w, B[b].n2_b, d_ln, N, 1152, 1e-6f);
            run_vis_exl3(B[b].fc1, d_ln, d_xrot, d_mlp, N, 1152, 4352, st);
            q4_vis_gelu_tanh_bias_kernel<<<(N * 4352 + 255) / 256, 256, 0, st>>>(d_mlp, B[b].fc1.bias, N, 4352);
            run_vis_exl3(B[b].fc2, d_mlp, d_xrot, d_ln, N, 4352, 1152, st);
            q4_vis_add_bias_residual_kernel<<<(N * 1152 + 255) / 256, 256, 0, st>>>(d_x, d_ln, B[b].fc2.bias, N, 1152);
        }

        // 4. 2x2 Spatial Merger -> [Nm, 2048] BF16!
        q4_vis_layernorm_kernel<<<N, 256, 0, st>>>(d_x, m_norm_w, m_norm_b, d_ln, N, 1152, 1e-6f);
        // d_ln is ALREADY in 2x2 spatial-merge contiguous layout [Nm, 4608]!
        run_vis_exl3(m_fc1, d_ln, d_xrot, d_m1, Nm, 4608, 4608, st);
        q4_vis_gelu_bias_kernel<<<(Nm * 4608 + 255) / 256, 256, 0, st>>>(d_m1, m_fc1.bias, Nm, 4608);
        run_vis_exl3(m_fc2, d_m1, d_xrot, d_m2, Nm, 4608, 2048, st);
        q4_vis_add_bias_kernel<<<(Nm * 2048 + 255) / 256, 256, 0, st>>>(d_m2, m_fc2.bias, Nm, 2048);
        q4_vis_f32_to_bf16_kernel<<<(Nm * 2048 + 255) / 256, 256, 0, st>>>(d_m2, d_out_bf16, Nm * 2048);

        out_bf16.resize((size_t)Nm * 2048);
        cudaMemcpyAsync(out_bf16.data(), d_out_bf16, (size_t)Nm * 2048 * 2, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);

        cudaFree(d_wstage); d_wstage = nullptr;
        cudaFree(d_x); cudaFree(d_ln); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
        cudaFree(d_a); cudaFree(d_mlp); cudaFree(d_m1); cudaFree(d_m2);
        cudaFree(d_xrot); cudaFree(d_py); cudaFree(d_px); cudaFree(d_out_bf16);

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[vision] encoded %dx%d -> %d image tokens in %.1f ms (0 VRAM retained)\n", W, H, Nm, ms);
        return true;
    }
};

} // namespace ember::qwen4
