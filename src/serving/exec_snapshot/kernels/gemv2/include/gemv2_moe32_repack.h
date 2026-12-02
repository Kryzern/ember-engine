#pragma once
// Values-preserving host reference repacks for the E32 planar MoE layouts.
// Input and output tensors are row-major expert-major blobs; row order is unchanged.

#include <cstdint>
#include <cstring>
#include <vector>

namespace ember::gemv2 {

inline std::vector<uint8_t> repack_iq3s_planar_rows(const std::vector<uint8_t>& src, int64_t rows, int64_t K,
                                                    int64_t row_stride) {
    const int64_t units = K/32;
    const int64_t sign_off = units*8;
    const int64_t qh_off = sign_off + units*4;
    const int64_t nib_off = qh_off + units;
    const int64_t sbscale_off = nib_off + units/2;
    std::vector<uint8_t> out((size_t)(rows*row_stride), 0);
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* s = src.data() + r*(K/256)*110;
        uint8_t* d = out.data() + r*row_stride;
        for (int64_t u = 0; u < units; ++u) {
            const int64_t sb = u/8;
            const int g = (int)(u%8);
            const uint8_t* sbp = s + sb*110;
            std::memcpy(d + u*8, sbp + 2 + g*8, 8);
            std::memcpy(d + sign_off + u*4, sbp + 74 + g*4, 4);
            d[qh_off + u] = sbp[66 + g];
        }
        for (int64_t sb = 0; sb < K/256; ++sb) {
            const uint8_t* sbp = s + sb*110;
            std::memcpy(d + nib_off + sb*4, sbp + 106, 4);
            std::memcpy(d + sbscale_off + sb*2, sbp, 2);
        }
    }
    return out;
}

inline std::vector<uint8_t> repack_iq4nl_planar_linear_rows(const std::vector<uint8_t>& src, int64_t rows, int64_t K,
                                                            int64_t row_stride) {
    const int64_t units = K/32;
    const int64_t quant_bytes = units*16;
    std::vector<uint8_t> out((size_t)(rows*row_stride), 0);
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* s = src.data() + r*units*18;
        uint8_t* d = out.data() + r*row_stride;
        for (int64_t u = 0; u < units; ++u) {
            const uint8_t* q = s + u*18 + 2;
            uint8_t* dq = d + u*16;
            for (int w = 0; w < 4; ++w) {
                const uint8_t b0 = q[4*w + 0], b1 = q[4*w + 1], b2 = q[4*w + 2], b3 = q[4*w + 3];
                dq[4*w + 0] = (uint8_t)((b0 & 0x0F) | ((b1 & 0x0F) << 4));
                dq[4*w + 1] = (uint8_t)((b2 & 0x0F) | ((b3 & 0x0F) << 4));
                dq[4*w + 2] = (uint8_t)((b0 >> 4) | ((b1 >> 4) << 4));
                dq[4*w + 3] = (uint8_t)((b2 >> 4) | ((b3 >> 4) << 4));
            }
            d[quant_bytes + 2*u] = s[u*18];
            d[quant_bytes + 2*u + 1] = s[u*18 + 1];
        }
    }
    return out;
}

inline std::vector<uint8_t> repack_mxfp4_planar_linear_rows(const std::vector<uint8_t>& src, int64_t rows, int64_t K,
                                                            int64_t row_stride) {
    const int64_t units = K/32;
    const int64_t quant_bytes = units*16;
    std::vector<uint8_t> out((size_t)(rows*row_stride), 0);
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* s = src.data() + r*units*17;
        uint8_t* d = out.data() + r*row_stride;
        for (int64_t u = 0; u < units; ++u) {
            const uint8_t* q = s + u*17 + 1;
            uint8_t* dq = d + u*16;
            for (int w = 0; w < 4; ++w) {
                const uint8_t b0 = q[4*w + 0], b1 = q[4*w + 1], b2 = q[4*w + 2], b3 = q[4*w + 3];
                dq[4*w + 0] = (uint8_t)((b0 & 0x0F) | ((b1 & 0x0F) << 4));
                dq[4*w + 1] = (uint8_t)((b2 & 0x0F) | ((b3 & 0x0F) << 4));
                dq[4*w + 2] = (uint8_t)((b0 >> 4) | ((b1 >> 4) << 4));
                dq[4*w + 3] = (uint8_t)((b2 >> 4) | ((b3 >> 4) << 4));
            }
            d[quant_bytes + u] = s[u*17];
        }
    }
    return out;
}

} // namespace ember::gemv2
