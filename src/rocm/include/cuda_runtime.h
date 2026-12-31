#pragma once
// The kernels pass CUDA's 32-bit lane masks, which HIP's *_sync builtins reject. Replacements are defined below in this
// header, so HIP's own must stay undeclared. The build script also defines this globally.
#ifndef HIP_DISABLE_WARP_SYNC_BUILTINS
#define HIP_DISABLE_WARP_SYNC_BUILTINS
#endif
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#ifdef _WIN32
#include <malloc.h>
#endif

#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeHost ember_hipFreeHost
#define cudaFuncAttributes hipFuncAttributes
#define cudaFuncGetAttributes ember_hipFuncGetAttributes
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphInstantiate ember_hipGraphInstantiate
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraph_t hipGraph_t
#define cudaHostAlloc ember_hipHostAlloc
#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMalloc hipMalloc
#define cudaMallocHost ember_hipMallocHost
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy ember_hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCreate hipStreamCreate
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

// Call sites pass typed pointers and use CUDA's signatures, which HIP's C entry points reject.
template <typename F>
inline hipError_t ember_hipFuncGetAttributes(hipFuncAttributes* attr, F* kernel) {
    return hipFuncGetAttributes(attr, reinterpret_cast<const void*>(kernel));
}
inline hipError_t ember_hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
template <typename T>
inline hipError_t ember_hipMallocHost(T** ptr, size_t size) {
    return hipMallocHost(reinterpret_cast<void**>(ptr), size);
}

// Unsigned 4x8-bit dot product with accumulate, which HIP does not provide.
__device__ __forceinline__ unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
    for (int i = 0; i < 32; i += 8) c += ((a >> i) & 0xFFu) * ((b >> i) & 0xFFu);
    return c;
}

template <typename T> __device__ __forceinline__ T __shfl_sync(unsigned int, T v, int lane) { return __shfl(v, lane, 32); }
template <typename T> __device__ __forceinline__ T __shfl_xor_sync(unsigned int, T v, int mask) { return __shfl_xor(v, mask, 32); }
__device__ __forceinline__ int __any_sync(unsigned int, int pred) { return __any(pred); }
__device__ __forceinline__ void __syncwarp() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

inline hipError_t ember_hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    if (kind != hipMemcpyHostToDevice && kind != hipMemcpyDeviceToHost) return hipMemcpy(dst, src, bytes, kind);
    constexpr size_t kStageBytes = 64ull * 1024 * 1024;
    static void* stage = nullptr;
    if (!stage) {
        const hipError_t err = hipHostAlloc(&stage, kStageBytes, hipHostAllocDefault);
        if (err != hipSuccess) return err;
    }
    char* to = static_cast<char*>(dst);
    const char* from = static_cast<const char*>(src);
    for (size_t done = 0; done < bytes;) {
        const size_t chunk = bytes - done < kStageBytes ? bytes - done : kStageBytes;
        if (kind == hipMemcpyHostToDevice) std::memcpy(stage, from + done, chunk);
        const hipError_t err = kind == hipMemcpyHostToDevice ? hipMemcpy(to + done, stage, chunk, kind)
                                                             : hipMemcpy(stage, from + done, chunk, kind);
        if (err != hipSuccess) return err;
        if (kind == hipMemcpyDeviceToHost) std::memcpy(to + done, stage, chunk);
        done += chunk;
    }
    return hipSuccess;
}

inline std::unordered_set<void*>& ember_registered_blocks() {
    static std::unordered_set<void*> blocks;
    return blocks;
}
inline void ember_page_free(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
template <typename T>
inline hipError_t ember_hipHostAlloc(T** ptr, size_t size, unsigned int flags) {
    void* p = nullptr;
    const hipError_t err = hipHostAlloc(&p, size, flags);
    if (err == hipSuccess) {
        *ptr = static_cast<T*>(p);
        return err;
    }
    constexpr size_t kPage = 4096;
    const size_t rounded = (size + kPage - 1) / kPage * kPage;
#ifdef _WIN32
    p = _aligned_malloc(rounded, kPage);
#else
    p = std::aligned_alloc(kPage, rounded);
#endif
    if (!p) return err;
    const hipError_t reg = hipHostRegister(p, rounded, hipHostRegisterMapped);
    if (reg != hipSuccess) {
        std::fprintf(stderr, "[EMBER-HIP] pinning %.2f GiB failed: %s, and so did registering it: %s\n",
                     size / 1073741824.0, hipGetErrorString(err), hipGetErrorString(reg));
        ember_page_free(p);
        return err;
    }
    std::fprintf(stderr, "[EMBER-HIP] pinning %.2f GiB failed, using registered memory instead\n", size / 1073741824.0);
    ember_registered_blocks().insert(p);
    *ptr = static_cast<T*>(p);
    return hipSuccess;
}
inline hipError_t ember_hipFreeHost(void* p) {
    if (!ember_registered_blocks().erase(p)) return hipFreeHost(p);
    const hipError_t err = hipHostUnregister(p);
    ember_page_free(p);
    return err;
}
