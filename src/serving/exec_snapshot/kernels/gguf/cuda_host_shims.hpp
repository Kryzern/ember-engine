// Test-only host emulations of the CUDA intrinsics used by gguf_decode.cuh, so
// the device decode algorithms can be validated bit-exactly against the host
// reference of record without a GPU. Included only when EMBER_GGUF_HOST_TESTING
// is defined. Each emulation implements the exact documented semantics of the
// hardware instruction; the PRMT emulation additionally implements the
// replicate-mode bit so misuse in the kernels would be caught by mismatch.

#pragma once

#include <cstdint>
#include "../../src/formats/gguf/gguf_types.hpp"

#define __device__
#define __forceinline__ inline
#ifdef _MSC_VER
#define __restrict__ __restrict
#endif

// __half stand-in: same 16-bit storage, conversion through the exact fp16 bit
// expansion shared with the host reference.
struct __half {
    uint16_t bits;
};

inline float __half2float(__half h) {
    return ember::gguf::fp16_to_fp32(h.bits);
}

// thread geometry emulation: mutable so tests can simulate cooperative copies
struct EmuIdx { int x = 0; };
extern EmuIdx threadIdx;
extern EmuIdx blockDim;
#define EMBER_EMU_INDEX_DEFS EmuIdx threadIdx; EmuIdx blockDim{1};

// IDP4A semantics: c += sum over the 4 byte lanes of (int8)a[i] * (int8)b[i].
inline int __dp4a(int a, int b, int c) {
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t av = (int8_t)((uint32_t)a >> (8*i));
        const int8_t bv = (int8_t)((uint32_t)b >> (8*i));
        acc += (int32_t)av * (int32_t)bv;
    }
    return acc;
}

// PRMT semantics: the 8 source bytes are numbered 0-3 from a (LSB first) and
// 4-7 from b. For output byte lane i, the 4-bit selector at bits 4i..4i+3 of s:
// bits [2:0] choose the source byte; bit 3 is the replicate flag - when set the
// output byte is the MSB of the chosen byte replicated across all 8 bits,
// otherwise the byte is copied unchanged.
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint8_t src[8];
    for (int i = 0; i < 4; ++i) src[i] = (uint8_t)(a >> (8*i));
    for (int i = 0; i < 4; ++i) src[4 + i] = (uint8_t)(b >> (8*i));
    uint32_t r = 0;
    for (int lane = 0; lane < 4; ++lane) {
        const uint32_t sel = (s >> (4*lane)) & 0xF;
        const uint8_t v = src[sel & 7];
        const uint8_t outb = (sel & 8) ? ((v & 0x80) ? 0xFF : 0x00) : v;
        r |= (uint32_t)outb << (8*lane);
    }
    return r;
}
