// E26 host-launch shim for E15's exact GGUF-native GEMV prototype.
// This file textually includes the unmodified lane artifact so the kernel
// definitions and their launch stubs are compiled in one CUDA translation unit.
#include "../../kernels/gguf/cuda/gguf_gemv.cu"

#include "device_kernels.cuh"

namespace ember::deviceexec::kernels {

cudaError_t quantize_q8_1(const float* x, int64_t n, uint8_t* out, cudaStream_t stream) {
    if (n <= 0 || (n % 32) != 0) return cudaErrorInvalidValue;
    constexpr int block = 256;
    const int grid = static_cast<int>((n + block - 1) / block);
    ember::gguf::dev::quantize_q8_1_kernel<<<grid, block, 0, stream>>>(x, n, out);
    return cudaGetLastError();
}

cudaError_t gemv_q8_0_exact(const uint8_t* weights, int64_t row_bytes,
                            const uint8_t* aq8, int64_t K, float* y, int64_t rows,
                            cudaStream_t stream) {
    constexpr int rows_per_block = 4;
    const int grid = static_cast<int>((rows + rows_per_block - 1) / rows_per_block);
    const int64_t shared = ember_gguf_gemv_q8_0_shared_bytes(row_bytes, K);
    ember::gguf::dev::gemv_q8_0_kernel<<<grid, 128, static_cast<size_t>(shared), stream>>>(
        weights, row_bytes, aq8, K, y, rows);
    return cudaGetLastError();
}

int64_t gemv_q8_0_shared_bytes(int64_t row_bytes, int64_t K) {
    return ember_gguf_gemv_q8_0_shared_bytes(row_bytes, K);
}

} // namespace ember::deviceexec::kernels
