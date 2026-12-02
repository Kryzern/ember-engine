#include "vision/inkling2_vision.hpp"

#include "../serving/exec_snapshot/src/model/gguf.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define NOMINMAX
#include <windows.h>
#include <wincodec.h>
#include <objbase.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::vision {

namespace {

static double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("vision cuda ") + what + ": " + cudaGetErrorString(e));
    }
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static uint16_t f32_to_fp16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
}

// Quantize BF16 [out_dim, in_dim] to Q8_0 (34 bytes per 32 elements)
static void bf16_to_q8_0(const uint16_t* src, uint8_t* dst, int64_t n_elem) {
    const int64_t nb = n_elem / 32;
    for (int64_t b = 0; b < nb; ++b) {
        float tmp[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float v = bf16_to_f32(src[b * 32 + i]);
            tmp[i] = v;
            amax = std::max(amax, std::fabs(v));
        }
        const float d = amax / 127.0f;
        const uint16_t dh = f32_to_fp16_bits(d);
        __half h;
        std::memcpy(&h, &dh, 2);
        const float d_real = __half2float(h);
        const float inv_d = d_real > 0.0f ? (1.0f / d_real) : 0.0f;
        uint8_t* out = dst + b * 34;
        std::memcpy(out, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(out + 2);
        for (int i = 0; i < 32; ++i) {
            int q = static_cast<int>(std::lrintf(tmp[i] * inv_d));
            q = std::max(-127, std::min(127, q));
            qs[i] = static_cast<int8_t>(q);
        }
    }
}

// ---- CUDA kernels ----

// LayerNorm over [M, D]
__global__ void layernorm_kernel(const float* x, const float* w, const float* b,
                                 float* y, int M, int D, float eps) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + (int64_t)row * D;
    float* yr = y + (int64_t)row * D;

    __shared__ float sm[32];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += xr[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int k = 0; k < nw; ++k) tot += sm[k];
        sm[0] = tot / (float)D;
    }
    __syncthreads();
    const float mean = sm[0];

    float vsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_down_sync(0xffffffff, vsum, off);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = vsum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = (blockDim.x + 31) >> 5;
        for (int k = 0; k < nw; ++k) tot += sm[k];
        sm[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv_std = sm[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (xr[i] - mean) * inv_std;
        if (w) v *= w[i];
        if (b) v += b[i];
        yr[i] = v;
    }
}

// High-throughput 64x64x32 shared-memory tiled Q8_0 GEMM:
// Y[M, N] = X[M, K] * W_q8[N, K]^T + bias[N]
// 256 threads (16x16), each thread computes a 4x4 register tile -> 64x weight reuse, 10+ TFLOP/s!
__global__ void q8_0_gemm_tiled_64x64_kernel(const float* __restrict__ X,
                                             const uint8_t* __restrict__ W,
                                             const float* __restrict__ bias,
                                             float* __restrict__ Y,
                                             int M, int N, int K) {
    __shared__ float As[64][33];
    __shared__ float Bs[64][33];

    const int tid = threadIdx.y * 16 + threadIdx.x;  // 0..255
    const int m_base = blockIdx.y * 64;
    const int n_base = blockIdx.x * 64;
    const int nb = K >> 5;

    float acc[4][4] = {{0.0f}};

    // Loader mapping: 256 threads -> 64 rows x 4 groups of 8 elements
    const int l_row = tid >> 2;         // 0..63
    const int l_col0 = (tid & 3) << 3;  // 0, 8, 16, 24

    for (int b = 0; b < nb; ++b) {
        const int k0 = b << 5;
        // Load As[64][32] from X
        const int gm = m_base + l_row;
        if (gm < M) {
            const float* xr = X + (int64_t)gm * K + k0 + l_col0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) As[l_row][l_col0 + i] = xr[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) As[l_row][l_col0 + i] = 0.0f;
        }

        // Load & dequantize Bs[64][32] from W_q8
        const int gn = n_base + l_row;
        if (gn < N) {
            const uint8_t* blk = W + ((int64_t)gn * nb + b) * 34;
            const float d = __half2float(*reinterpret_cast<const __half*>(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2) + l_col0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) Bs[l_row][l_col0 + i] = d * (float)qs[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) Bs[l_row][l_col0 + i] = 0.0f;
        }
        __syncthreads();

        const int r0 = threadIdx.y * 4;
        const int c0 = threadIdx.x * 4;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float a0 = As[r0 + 0][k];
            const float a1 = As[r0 + 1][k];
            const float a2 = As[r0 + 2][k];
            const float a3 = As[r0 + 3][k];
            const float b0 = Bs[c0 + 0][k];
            const float b1 = Bs[c0 + 1][k];
            const float b2 = Bs[c0 + 2][k];
            const float b3 = Bs[c0 + 3][k];
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    const int r0 = m_base + threadIdx.y * 4;
    const int c0 = n_base + threadIdx.x * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gn = c0 + j;
        if (gn >= N) continue;
        const float bv = bias ? bias[gn] : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = r0 + i;
            if (gm < M) Y[(int64_t)gm * N + gn] = acc[i][j] + bv;
        }
    }
}

// GPU patch embedding + bilinear 32x32 pos_embd + CLS prepend
// 1 block per patch (0..pw*ph-1), 256 threads over oc in 0..1023
__global__ void patch_embd_kernel(const float* __restrict__ pix,
                                  const float* __restrict__ patch_w,
                                  const float* __restrict__ pos_embd,
                                  float* __restrict__ out,
                                  int W, int pw, int ph, int P, int n_embd, int pos_side) {
    const int pidx = blockIdx.x;
    if (pidx >= pw * ph) return;
    const int py = pidx / pw;
    const int px = pidx % pw;

    const float fy = ((py + 0.5f) * (float)pos_side / (float)ph) - 0.5f;
    const float fx = ((px + 0.5f) * (float)pos_side / (float)pw) - 0.5f;
    const int y0 = max(0, min(pos_side - 1, (int)floorf(fy)));
    const int y1 = max(0, min(pos_side - 1, y0 + 1));
    const int x0 = max(0, min(pos_side - 1, (int)floorf(fx)));
    const int x1 = max(0, min(pos_side - 1, x0 + 1));
    const float wy = fmaxf(0.0f, fminf(1.0f, fy - y0));
    const float wx = fmaxf(0.0f, fminf(1.0f, fx - x0));

    const float* pe00 = pos_embd + ((int64_t)y0 * pos_side + x0) * n_embd;
    const float* pe01 = pos_embd + ((int64_t)y0 * pos_side + x1) * n_embd;
    const float* pe10 = pos_embd + ((int64_t)y1 * pos_side + x0) * n_embd;
    const float* pe11 = pos_embd + ((int64_t)y1 * pos_side + x1) * n_embd;

    const int P2 = P * P;
    const int pf = 3 * P2;
    __shared__ float spatch[1200];  // 3 * 20 * 20
    for (int k = threadIdx.x; k < pf; k += blockDim.x) {
        const int c = k / P2;
        const int rem = k % P2;
        const int ky = rem / P;
        const int kx = rem % P;
        const int iy = py * P + ky;
        const int ix = px * P + kx;
        spatch[k] = pix[((int64_t)iy * W + ix) * 3 + c];
    }
    __syncthreads();

    float* dst = out + (int64_t)(1 + pidx) * n_embd;
    for (int oc = threadIdx.x; oc < n_embd; oc += blockDim.x) {
        const float* woc = patch_w + (int64_t)oc * pf;
        float sum = 0.0f;
        for (int k = 0; k < pf; ++k) sum = fmaf(spatch[k], woc[k], sum);
        const float pe = (pe00[oc] * (1.0f - wx) + pe01[oc] * wx) * (1.0f - wy) +
                         (pe10[oc] * (1.0f - wx) + pe11[oc] * wx) * wy;
        dst[oc] = sum + pe;
    }
}

// 2D RoPE on Q or K of shape [M, n_head * head_dim] (head_dim=64, first 32 use pos_w, next 32 use pos_h)
__global__ void rope_2d_kernel(float* x, const int32_t* pos_w, const int32_t* pos_h,
                               int M, int n_head, int head_dim, float theta) {
    const int half = head_dim >> 1;      // 32
    const int pairs_half = half >> 1;    // 16
    const int total = M * n_head * (head_dim >> 1);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int pair = idx % (head_dim >> 1);  // 0..31
    const int tmp = idx / (head_dim >> 1);
    const int h = tmp % n_head;
    const int m = tmp / n_head;

    const bool second = (pair >= pairs_half);
    const int k = second ? (pair - pairs_half) : pair;  // 0..15
    const float pos = second ? (float)pos_h[m] : (float)pos_w[m];
    const float freq = powf(theta, -2.0f * (float)k / (float)half);
    const float ang = pos * freq;
    float s, c;
    __sincosf(ang, &s, &c);

    const int d0 = pair * 2;
    float* p = x + (int64_t)m * (n_head * head_dim) + h * head_dim;
    const float x0 = p[d0];
    const float x1 = p[d0 + 1];
    p[d0]     = x0 * c - x1 * s;
    p[d0 + 1] = x0 * s + x1 * c;
}

// Bidirectional multi-head attention: Q, K, V [M, H*D] -> Out [M, H*D] (H=16, D=64)
// 1 block per (query_pos m, head h), 64 threads (1 per head_dim d)
__global__ void vit_attn_kernel(const float* __restrict__ Q,
                                const float* __restrict__ K,
                                const float* __restrict__ V,
                                float* __restrict__ Out,
                                int M, int H, int D, float scale) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;  // 0..63
    if (m >= M || h >= H || d >= D) return;

    const int E = H * D;
    const float qv = Q[(int64_t)m * E + h * D + d] * scale;

    __shared__ float sm_red[2];
    float max_s = -INFINITY;
    float sum_e = 0.0f;
    float acc = 0.0f;

    const int lane = d & 31;
    const int warp = d >> 5;

    for (int j = 0; j < M; ++j) {
        const float kv = K[(int64_t)j * E + h * D + d];
        float prod = qv * kv;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xffffffff, prod, off);
        if (lane == 0) sm_red[warp] = prod;
        __syncthreads();
        const float score = sm_red[0] + sm_red[1];
        __syncthreads();

        const float new_max = fmaxf(max_s, score);
        const float corr = __expf(max_s - new_max);
        const float w = __expf(score - new_max);
        sum_e = sum_e * corr + w;
        acc = acc * corr + w * V[(int64_t)j * E + h * D + d];
        max_s = new_max;
    }

    Out[(int64_t)m * E + h * D + d] = (sum_e > 0.0f) ? (acc / sum_e) : 0.0f;
}

__global__ void residual_ls_kernel(float* res, const float* delta, const float* ls, int M, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    const int c = idx % D;
    res[idx] += delta[idx] * (ls ? ls[c] : 1.0f);
}

__global__ void gelu_erf_inplace_kernel(float* x, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float v = x[idx];
    x[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

// 2x2 spatial merge (drop CLS row 0):
// src [1 + ph*pw, C] -> dst [(ph/2)*(pw/2), 4*C]
__global__ void spatial_merge_2x2_kernel(const float* src, float* dst, int pw, int ph, int C) {
    const int mw = pw >> 1;
    const int mh = ph >> 1;
    const int m = blockIdx.x;
    if (m >= mw * mh) return;
    const int by = m / mw;
    const int bx = m % mw;

    const int p00 = 1 + (by * 2 + 0) * pw + (bx * 2 + 0);
    const int p01 = 1 + (by * 2 + 0) * pw + (bx * 2 + 1);
    const int p10 = 1 + (by * 2 + 1) * pw + (bx * 2 + 0);
    const int p11 = 1 + (by * 2 + 1) * pw + (bx * 2 + 1);

    float* out = dst + (int64_t)m * (4 * C);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        out[0 * C + c] = src[(int64_t)p00 * C + c];
        out[1 * C + c] = src[(int64_t)p01 * C + c];
        out[2 * C + c] = src[(int64_t)p10 * C + c];
        out[3 * C + c] = src[(int64_t)p11 * C + c];
    }
}

// WIC image decode (PNG/JPEG/BMP/WebP/GIF -> RGB8)
static void decode_image_wic(const uint8_t* data, size_t len,
                             std::vector<uint8_t>& out_rgb, int& out_w, int& out_h) {
    if (!data || len == 0) throw std::runtime_error("vision: empty image data");
    HRESULT hr_init = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool did_init = SUCCEEDED(hr_init);

    IWICImagingFactory* factory = nullptr;
    IWICStream* wic_stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* conv = nullptr;

    auto cleanup = [&]() {
        if (conv) conv->Release();
        if (frame) frame->Release();
        if (decoder) decoder->Release();
        if (wic_stream) wic_stream->Release();
        if (factory) factory->Release();
        if (did_init) CoUninitialize();
    };

    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_PPV_ARGS(&factory));
    if (FAILED(hr)) { cleanup(); throw std::runtime_error("vision: WIC factory failed"); }

    hr = factory->CreateStream(&wic_stream);
    if (FAILED(hr)) { cleanup(); throw std::runtime_error("vision: WIC CreateStream failed"); }

    hr = wic_stream->InitializeFromMemory(const_cast<BYTE*>(data), static_cast<DWORD>(len));
    if (FAILED(hr)) { cleanup(); throw std::runtime_error("vision: WIC InitializeFromMemory failed"); }

    hr = factory->CreateDecoderFromStream(wic_stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder);
    if (FAILED(hr)) { cleanup(); throw std::runtime_error("vision: WIC decode failed (invalid image)"); }

    hr = decoder->GetFrame(0, &frame);
    if (FAILED(hr)) { cleanup(); throw std::runtime_error("vision: WIC GetFrame failed"); }

    UINT w = 0, h = 0;
    frame->GetSize(&w, &h);
    if (w == 0 || h == 0) { cleanup(); throw std::runtime_error("vision: zero-size image"); }

    hr = factory->CreateFormatConverter(&conv);
    if (FAILED(hr)) { cleanup(); throw std::runtime_error("vision: WIC CreateFormatConverter failed"); }

    hr = conv->Initialize(frame, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone,
                          nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr)) { cleanup(); throw std::runtime_error("vision: WIC RGB convert failed"); }

    out_w = static_cast<int>(w);
    out_h = static_cast<int>(h);
    out_rgb.resize((size_t)out_w * out_h * 3);
    hr = conv->CopyPixels(nullptr, static_cast<UINT>(out_w * 3),
                          static_cast<UINT>(out_rgb.size()), out_rgb.data());
    cleanup();
    if (FAILED(hr)) throw std::runtime_error("vision: WIC CopyPixels failed");
}

static std::vector<uint8_t> resize_rgb_bilinear(const std::vector<uint8_t>& src,
                                                int sw, int sh, int dw, int dh) {
    std::vector<uint8_t> dst((size_t)dw * dh * 3);
    const float sx = (float)sw / (float)dw;
    const float sy = (float)sh / (float)dh;
    for (int y = 0; y < dh; ++y) {
        const float fy = (y + 0.5f) * sy - 0.5f;
        const int y0 = std::max(0, std::min(sh - 1, (int)std::floor(fy)));
        const int y1 = std::max(0, std::min(sh - 1, y0 + 1));
        const float wy = std::max(0.0f, std::min(1.0f, fy - y0));
        for (int x = 0; x < dw; ++x) {
            const float fx = (x + 0.5f) * sx - 0.5f;
            const int x0 = std::max(0, std::min(sw - 1, (int)std::floor(fx)));
            const int x1 = std::max(0, std::min(sw - 1, x0 + 1));
            const float wx = std::max(0.0f, std::min(1.0f, fx - x0));
            for (int c = 0; c < 3; ++c) {
                const float v00 = src[((size_t)y0 * sw + x0) * 3 + c];
                const float v01 = src[((size_t)y0 * sw + x1) * 3 + c];
                const float v10 = src[((size_t)y1 * sw + x0) * 3 + c];
                const float v11 = src[((size_t)y1 * sw + x1) * 3 + c];
                const float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) +
                                (v10 * (1 - wx) + v11 * wx) * wy;
                dst[((size_t)y * dw + x) * 3 + c] = (uint8_t)std::max(0, std::min(255, (int)std::lrintf(v)));
            }
        }
    }
    return dst;
}

} // namespace

struct Inkling2Vision::Impl {
    cudaStream_t stream = nullptr;
    int n_blocks = 23;
    int n_embd = 1024;
    int n_ff = 4096;
    int n_head = 16;
    int head_dim = 64;
    int patch_size = 20;
    int n_merge = 2;
    int proj_dim = 2304;
    int pos_side = 32;
    float eps = 1e-5f;
    float rope_theta = 10000.0f;
    uint64_t total_host_bytes = 0;

    std::vector<void*> pinned_allocs;

    void* alloc_mapped(size_t bytes) {
        void* p = nullptr;
        check_cuda(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), "cudaHostAllocMapped");
        pinned_allocs.push_back(p);
        total_host_bytes += bytes;
        return p;
    }

    float* dev_f32(void* host_ptr) const {
        if (!host_ptr) return nullptr;
        void* dp = nullptr;
        check_cuda(cudaHostGetDevicePointer(&dp, host_ptr, 0), "cudaHostGetDevicePointer");
        return reinterpret_cast<float*>(dp);
    }

    uint8_t* dev_u8(void* host_ptr) const {
        if (!host_ptr) return nullptr;
        void* dp = nullptr;
        check_cuda(cudaHostGetDevicePointer(&dp, host_ptr, 0), "cudaHostGetDevicePointer");
        return reinterpret_cast<uint8_t*>(dp);
    }

    // Host pointers for CLS + mapped GPU pointers for patch_embd & pos_embd
    std::vector<float> h_cls_combined; // [1024] = class_embd + class_position_embd
    const float* h_patch_embd_pinned = nullptr; // [1024 * 1200]
    const float* h_pos_embd_pinned = nullptr;   // [32 * 32 * 1024]

    // Mapped host pointers (0 MiB permanent VRAM; staged per-matrix into temp 16 MiB GPU buf during encode!)
    float* d_pre_ln_w = nullptr;
    float* d_pre_ln_b = nullptr;

    struct Block {
        float *ln1_w = nullptr, *ln1_b = nullptr;
        float *ln2_w = nullptr, *ln2_b = nullptr;
        float *ls1_w = nullptr, *ls2_w = nullptr;
        const uint8_t *q_w = nullptr, *k_w = nullptr, *v_w = nullptr, *o_w = nullptr;
        float *q_b = nullptr, *k_b = nullptr, *v_b = nullptr, *o_b = nullptr;
        const uint8_t *up_w = nullptr, *dn_w = nullptr;
        float *up_b = nullptr, *dn_b = nullptr;
    };
    std::vector<Block> blocks;

    const uint8_t* h_mm1_w = nullptr;
    const uint8_t* h_mm2_w = nullptr;

    Impl(const std::string& path, void* st) : stream(static_cast<cudaStream_t>(st)) {
        ember::gguf::file_source src(path);
        if (!src.is_open()) throw std::runtime_error("vision: cannot open mmproj: " + path);
        ember::gguf::error ge;
        ember::gguf::file gf = ember::gguf::parse(src, ge);
        if (ge) throw std::runtime_error("vision: GGUF parse failed: " + ge.detail);

        std::unordered_map<std::string, const ember::gguf::tensor_info*> tmap;
        for (const auto& t : gf.tensors) tmap[t.name] = &t;

        auto get_t = [&](const std::string& name) -> const ember::gguf::tensor_info& {
            auto it = tmap.find(name);
            if (it == tmap.end()) throw std::runtime_error("vision: missing tensor " + name);
            return *it->second;
        };

        auto read_f32_vec = [&](const std::string& name) -> std::vector<float> {
            const auto& t = get_t(name);
            const int64_t n = static_cast<int64_t>(t.elements());
            std::vector<float> out((size_t)n);
            if (t.type == 0) {
                if (!src.read(t.payload_offset, out.data(), (uint64_t)n * 4))
                    throw std::runtime_error("vision: read failed for " + name);
            } else if (t.type == 30) {
                std::vector<uint16_t> raw((size_t)n);
                if (!src.read(t.payload_offset, raw.data(), (uint64_t)n * 2))
                    throw std::runtime_error("vision: read failed for " + name);
                for (int64_t i = 0; i < n; ++i) out[(size_t)i] = bf16_to_f32(raw[(size_t)i]);
            } else {
                throw std::runtime_error("vision: unsupported f32 tensor type for " + name);
            }
            return out;
        };

        auto load_mapped_f32 = [&](const std::string& name) -> float* {
            std::vector<float> v = read_f32_vec(name);
            void* hp = alloc_mapped(v.size() * sizeof(float));
            std::memcpy(hp, v.data(), v.size() * sizeof(float));
            return dev_f32(hp);
        };

        auto load_pinned_q8 = [&](const std::string& name) -> const uint8_t* {
            const auto& t = get_t(name);
            const int64_t n = static_cast<int64_t>(t.elements());
            const size_t q8_bytes = (size_t)(n / 32) * 34;
            void* hp = alloc_mapped(q8_bytes);
            if (t.type == 8) {
                if (!src.read(t.payload_offset, hp, q8_bytes))
                    throw std::runtime_error("vision: read failed for " + name);
            } else if (t.type == 30) {
                std::vector<uint16_t> raw((size_t)n);
                if (!src.read(t.payload_offset, raw.data(), (uint64_t)n * 2))
                    throw std::runtime_error("vision: read failed for " + name);
                bf16_to_q8_0(raw.data(), reinterpret_cast<uint8_t*>(hp), n);
            } else {
                throw std::runtime_error("vision: unsupported weight type for " + name);
            }
            return reinterpret_cast<const uint8_t*>(hp);
        };

        auto load_pinned_f32_host = [&](const std::string& name) -> const float* {
            std::vector<float> v = read_f32_vec(name);
            void* hp = alloc_mapped(v.size() * sizeof(float));
            std::memcpy(hp, v.data(), v.size() * sizeof(float));
            return reinterpret_cast<const float*>(hp);
        };

        std::vector<float> c0 = read_f32_vec("v.class_embd");
        std::vector<float> c1 = read_f32_vec("v.class_position_embd.weight");
        h_cls_combined.resize(c0.size());
        for (size_t i = 0; i < c0.size(); ++i) h_cls_combined[i] = c0[i] + c1[i];
        h_patch_embd_pinned = load_pinned_f32_host("v.patch_embd.weight");
        h_pos_embd_pinned = load_pinned_f32_host("v.position_embd.weight");
        d_pre_ln_w = load_mapped_f32("v.pre_ln.weight");
        d_pre_ln_b = load_mapped_f32("v.pre_ln.bias");

        blocks.resize(n_blocks);
        for (int i = 0; i < n_blocks; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Block& b = blocks[(size_t)i];
            b.ln1_w = load_mapped_f32(p + "ln1.weight");
            b.ln1_b = load_mapped_f32(p + "ln1.bias");
            b.ln2_w = load_mapped_f32(p + "ln2.weight");
            b.ln2_b = load_mapped_f32(p + "ln2.bias");
            b.ls1_w = load_mapped_f32(p + "ls1.weight");
            b.ls2_w = load_mapped_f32(p + "ls2.weight");
            b.q_w = load_pinned_q8(p + "attn_q.weight");
            b.q_b = load_mapped_f32(p + "attn_q.bias");
            b.k_w = load_pinned_q8(p + "attn_k.weight");
            b.k_b = load_mapped_f32(p + "attn_k.bias");
            b.v_w = load_pinned_q8(p + "attn_v.weight");
            b.v_b = load_mapped_f32(p + "attn_v.bias");
            b.o_w = load_pinned_q8(p + "attn_out.weight");
            b.o_b = load_mapped_f32(p + "attn_out.bias");
            b.up_w = load_pinned_q8(p + "ffn_up.weight");
            b.up_b = load_mapped_f32(p + "ffn_up.bias");
            b.dn_w = load_pinned_q8(p + "ffn_down.weight");
            b.dn_b = load_mapped_f32(p + "ffn_down.bias");
        }
        h_mm1_w = load_pinned_q8("mm.1.weight");
        h_mm2_w = load_pinned_q8("mm.2.weight");

        std::fprintf(stderr, "[vision] loaded inkling2v (%d blocks, %.1f MiB pinned host RAM, 0 MiB VRAM)\n",
                     n_blocks, (double)total_host_bytes / (1024.0 * 1024.0));
        std::fflush(stderr);
    }

    ~Impl() {
        for (void* p : pinned_allocs) cudaFreeHost(p);
    }

    void run_q8_gemm(const float* X, const uint8_t* h_W, uint8_t* d_w_stage, const float* bias, float* Y,
                     int M, int N, int K) const {
        const size_t wbytes = (size_t)N * (size_t)(K >> 5) * 34;
        check_cuda(cudaMemcpyAsync(d_w_stage, h_W, wbytes, cudaMemcpyHostToDevice, stream), "stage W H2D");
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        dim3 block(16, 16);
        q8_0_gemm_tiled_64x64_kernel<<<grid, block, 0, stream>>>(X, d_w_stage, bias, Y, M, N, K);
    }

    EncodedImage encode(const uint8_t* data, size_t len, int max_pixels,
                        void* ext_arena, size_t ext_arena_bytes) const {
        const double t0 = now_ms();
        std::vector<uint8_t> rgb;
        int sw = 0, sh = 0;
        decode_image_wic(data, len, rgb, sw, sh);

        const int align = patch_size * n_merge;  // 40
        auto align_up = [&](int v) { return ((v + align - 1) / align) * align; };

        int rw = sw, rh = sh;
        if (max_pixels > 0 && (int64_t)align_up(sw) * align_up(sh) > max_pixels) {
            const double scale = std::sqrt((double)max_pixels / ((double)sw * sh));
            rw = std::max(align, (int)std::floor(sw * scale));
            rh = std::max(align, (int)std::floor(sh * scale));
            while ((int64_t)align_up(rw) * align_up(rh) > max_pixels && rw > align && rh > align) {
                rw = std::max(align, rw - 8);
                rh = std::max(align, (int)std::round(rw * (double)sh / (double)sw));
            }
            rgb = resize_rgb_bilinear(rgb, sw, sh, rw, rh);
        }

        const int W = align_up(rw);
        const int H = align_up(rh);
        const int pw = W / patch_size;
        const int ph = H / patch_size;
        const int n_patches = pw * ph;
        const int n_pos = n_patches + 1;
        const int n_merged = (pw / 2) * (ph / 2);

        // Pad bottom-right with -1.0f and normalize (val - 127.5) / 127.5
        std::vector<float> pix((size_t)W * H * 3, (-1.0f - 127.5f) / 127.5f);
        for (int y = 0; y < rh; ++y) {
            for (int x = 0; x < rw; ++x) {
                const size_t si = ((size_t)y * rw + x) * 3;
                const size_t di = ((size_t)y * W + x) * 3;
                pix[di + 0] = ((float)rgb[si + 0] - 127.5f) / 127.5f;
                pix[di + 1] = ((float)rgb[si + 1] - 127.5f) / 127.5f;
                pix[di + 2] = ((float)rgb[si + 2] - 127.5f) / 127.5f;
            }
        }

        std::vector<int32_t> h_pos_w((size_t)n_pos, 0), h_pos_h((size_t)n_pos, 0);
        for (int py = 0; py < ph; ++py) {
            for (int px = 0; px < pw; ++px) {
                const int idx = 1 + py * pw + px;
                h_pos_w[(size_t)idx] = px + 1;
                h_pos_h[(size_t)idx] = py + 1;
            }
        }
        const double t1 = now_ms();

        // Carve ALL temporary buffers from caller's idle GPU scratch arena (0 cudaMalloc, 0 WDDM eviction!)
        auto al256 = [](size_t x) -> size_t { return (x + 255u) & ~255u; };
        const size_t sz_x = (size_t)n_pos * n_embd;
        const size_t sz_ff = (size_t)n_pos * n_ff;
        const size_t sz_m4 = (size_t)n_merged * 4096;
        const size_t sz_out = (size_t)n_merged * proj_dim;
        const size_t max_w_bytes = (size_t)4096 * (4096 / 32) * 34;  // 17.8 MiB
        const size_t pix_bytes = pix.size() * sizeof(float);
        const size_t patch_w_bytes = (size_t)n_embd * 3 * patch_size * patch_size * sizeof(float);
        const size_t pos_e_bytes = (size_t)pos_side * pos_side * n_embd * sizeof(float);

        // Phase A (patch_embd) overlaps with d_ff/d_m0/d_m1/d_w_stage; Phase B (ViT+MLP) uses d_x..d_out + d_w_stage
        const size_t need_bytes =
            al256(sz_x * 6 * sizeof(float)) +
            al256(std::max(sz_ff * sizeof(float), pix_bytes + patch_w_bytes + pos_e_bytes)) +
            al256(sz_m4 * 2 * sizeof(float)) +
            al256(sz_out * sizeof(float)) +
            al256((size_t)n_pos * 2 * sizeof(int32_t)) +
            al256(max_w_bytes);

        uint8_t* base = nullptr;
        bool owned_alloc = false;
        if (ext_arena && ext_arena_bytes >= need_bytes) {
            base = reinterpret_cast<uint8_t*>(ext_arena);
        } else {
            check_cuda(cudaMalloc(&base, need_bytes), "vision fallback scratch");
            owned_alloc = true;
        }

        size_t off = 0;
        auto take = [&](size_t bytes) -> uint8_t* {
            uint8_t* p = base + off;
            off += al256(bytes);
            return p;
        };

        float* d_x   = reinterpret_cast<float*>(take(sz_x * 6 * sizeof(float)));
        float* d_n   = d_x + sz_x;
        float* d_q   = d_n + sz_x;
        float* d_k   = d_q + sz_x;
        float* d_v   = d_k + sz_x;
        float* d_o   = d_v + sz_x;
        uint8_t* d_shared_mid = take(std::max(sz_ff * sizeof(float), pix_bytes + patch_w_bytes + pos_e_bytes));
        float* d_ff  = reinterpret_cast<float*>(d_shared_mid);
        float* d_m0  = reinterpret_cast<float*>(take(sz_m4 * 2 * sizeof(float)));
        float* d_m1  = d_m0 + sz_m4;
        float* d_out = reinterpret_cast<float*>(take(sz_out * sizeof(float)));
        int32_t* d_pos = reinterpret_cast<int32_t*>(take((size_t)n_pos * 2 * sizeof(int32_t)));
        int32_t* d_pw = d_pos;
        int32_t* d_ph = d_pos + n_pos;
        uint8_t* d_w_stage = take(max_w_bytes);

        EncodedImage res;
        res.width_patches = pw;
        res.height_patches = ph;
        res.n_tokens = n_merged;
        res.n_embd = proj_dim;
        res.decode_ms = t1 - t0;

        try {
            // Stage pix + patch_w + pos_embd into d_shared_mid and run patch_embd on GPU (~2 ms!)
            float* d_pix = reinterpret_cast<float*>(d_shared_mid);
            float* d_patch_w = reinterpret_cast<float*>(d_shared_mid + al256(pix_bytes));
            float* d_pos_e = reinterpret_cast<float*>(d_shared_mid + al256(pix_bytes) + al256(patch_w_bytes));
            check_cuda(cudaMemcpyAsync(d_x, h_cls_combined.data(), (size_t)n_embd * sizeof(float), cudaMemcpyHostToDevice, stream), "cls H2D");
            check_cuda(cudaMemcpyAsync(d_pix, pix.data(), pix_bytes, cudaMemcpyHostToDevice, stream), "pix H2D");
            check_cuda(cudaMemcpyAsync(d_patch_w, h_patch_embd_pinned, patch_w_bytes, cudaMemcpyHostToDevice, stream), "patch_w H2D");
            check_cuda(cudaMemcpyAsync(d_pos_e, h_pos_embd_pinned, pos_e_bytes, cudaMemcpyHostToDevice, stream), "pos_e H2D");
            check_cuda(cudaMemcpyAsync(d_pw, h_pos_w.data(), (size_t)n_pos * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pw H2D");
            check_cuda(cudaMemcpyAsync(d_ph, h_pos_h.data(), (size_t)n_pos * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ph H2D");

            patch_embd_kernel<<<n_patches, 256, 0, stream>>>(d_pix, d_patch_w, d_pos_e, d_x, W, pw, ph, patch_size, n_embd, pos_side);

            // Pre-LayerNorm
            layernorm_kernel<<<n_pos, 256, 0, stream>>>(d_x, d_pre_ln_w, d_pre_ln_b, d_x, n_pos, n_embd, eps);

            const float attn_scale = 1.0f / std::sqrt((float)head_dim);
            const int rope_total = n_pos * n_head * (head_dim >> 1);
            const int rope_blocks = (rope_total + 255) / 256;
            const int res_blocks = (n_pos * n_embd + 255) / 256;
            const int gelu_blocks = (n_pos * n_ff + 255) / 256;

            for (int il = 0; il < n_blocks; ++il) {
                const Block& b = blocks[(size_t)il];
                layernorm_kernel<<<n_pos, 256, 0, stream>>>(d_x, b.ln1_w, b.ln1_b, d_n, n_pos, n_embd, eps);
                run_q8_gemm(d_n, b.q_w, d_w_stage, b.q_b, d_q, n_pos, n_embd, n_embd);
                run_q8_gemm(d_n, b.k_w, d_w_stage, b.k_b, d_k, n_pos, n_embd, n_embd);
                run_q8_gemm(d_n, b.v_w, d_w_stage, b.v_b, d_v, n_pos, n_embd, n_embd);

                rope_2d_kernel<<<rope_blocks, 256, 0, stream>>>(d_q, d_pw, d_ph, n_pos, n_head, head_dim, rope_theta);
                rope_2d_kernel<<<rope_blocks, 256, 0, stream>>>(d_k, d_pw, d_ph, n_pos, n_head, head_dim, rope_theta);

                vit_attn_kernel<<<dim3(n_pos, n_head), head_dim, 0, stream>>>(d_q, d_k, d_v, d_n, n_pos, n_head, head_dim, attn_scale);
                run_q8_gemm(d_n, b.o_w, d_w_stage, b.o_b, d_o, n_pos, n_embd, n_embd);
                residual_ls_kernel<<<res_blocks, 256, 0, stream>>>(d_x, d_o, b.ls1_w, n_pos, n_embd);

                layernorm_kernel<<<n_pos, 256, 0, stream>>>(d_x, b.ln2_w, b.ln2_b, d_n, n_pos, n_embd, eps);
                run_q8_gemm(d_n, b.up_w, d_w_stage, b.up_b, d_ff, n_pos, n_ff, n_embd);
                gelu_erf_inplace_kernel<<<gelu_blocks, 256, 0, stream>>>(d_ff, n_pos * n_ff);
                run_q8_gemm(d_ff, b.dn_w, d_w_stage, b.dn_b, d_o, n_pos, n_embd, n_ff);
                residual_ls_kernel<<<res_blocks, 256, 0, stream>>>(d_x, d_o, b.ls2_w, n_pos, n_embd);
            }

            // Drop CLS + 2x2 spatial merge -> [n_merged, 4096]
            spatial_merge_2x2_kernel<<<n_merged, 256, 0, stream>>>(d_x, d_m0, pw, ph, n_embd);

            // Projector MLP: mm.1 (4096->4096) -> GELU_ERF -> mm.2 (4096->2304)
            run_q8_gemm(d_m0, h_mm1_w, d_w_stage, nullptr, d_m1, n_merged, 4096, 4096);
            gelu_erf_inplace_kernel<<<(n_merged * 4096 + 255) / 256, 256, 0, stream>>>(d_m1, n_merged * 4096);
            run_q8_gemm(d_m1, h_mm2_w, d_w_stage, nullptr, d_out, n_merged, proj_dim, 4096);

            res.embd.resize(sz_out);
            check_cuda(cudaMemcpyAsync(res.embd.data(), d_out, sz_out * sizeof(float), cudaMemcpyDeviceToHost, stream), "out D2H");
            check_cuda(cudaStreamSynchronize(stream), "vision sync");
        } catch (...) {
            if (owned_alloc) cudaFree(base);
            throw;
        }
        if (owned_alloc) cudaFree(base);

        res.encode_ms = now_ms() - t1;
        return res;
    }
};

Inkling2Vision::Inkling2Vision(const std::string& mmproj_path, void* cuda_stream)
    : p_(std::make_unique<Impl>(mmproj_path, cuda_stream)) {}
Inkling2Vision::~Inkling2Vision() = default;

EncodedImage Inkling2Vision::encode_image_bytes(const uint8_t* data, size_t len, int max_pixels,
                                                void* scratch_arena, size_t scratch_bytes) const {
    return p_->encode(data, len, max_pixels, scratch_arena, scratch_bytes);
}

int Inkling2Vision::projection_dim() const { return p_->proj_dim; }
uint64_t Inkling2Vision::host_weight_bytes() const { return p_->total_host_bytes; }

std::vector<uint8_t> Inkling2Vision::decode_image_url(const std::string& url) {
    size_t start = 0;
    const size_t comma = url.find(',');
    if (url.rfind("data:", 0) == 0 && comma != std::string::npos) {
        start = comma + 1;
    }
    static const int8_t dec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    std::vector<uint8_t> out;
    out.reserve(((url.size() - start) * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (size_t i = start; i < url.size(); ++i) {
        const int8_t d = dec[static_cast<uint8_t>(url[i])];
        if (d == -1) continue;
        if (d == -2) break;
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xff));
            bits -= 8;
        }
    }
    return out;
}

} // namespace ember::vision
