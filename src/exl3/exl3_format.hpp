#pragma once
// Ember EXL3 format specification, minimal zero-dependency safetensors header parser,
// and bit-exact CPU reference oracle for MUL1 / MCG / 3INST trellis decoding + Hadamard-128.
//
// Attribution: EXL3 trellis format, codebook constants (3INST, MCG=0xCBAC1FED, MUL1=0x83DCD12D),
// 16x16 tensor-core tile permutation, and Hadamard-128 rotation follow turboderp-org/exllamav3 (MIT).

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::exl3 {

enum class Codebook : uint8_t {
    ThreeInst = 0,
    Mcg       = 1,
    Mul1      = 2,
};

constexpr uint32_t kMcgMult  = 0xCBAC1FEDu;
constexpr uint32_t kMul1Mult = 0x83DCD12Du;
constexpr int      kHadSize  = 128;

// FP16 bit conversion helpers (host-only, IEEE 754 binary16)
inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t f32_to_fp16_bits(float v) {
    uint32_t x;
    std::memcpy(&x, &v, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = ((int32_t)((x >> 23) & 0xFFu)) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t half_m = (mant + round_bit) >> shift;
        return (uint16_t)(sign | half_m);
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t half_m = (mant + 0x00001000u) >> 13;
    if (half_m == 0x0400u) {
        half_m = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (half_m & 0x03FFu));
}

// Host bit-exact reference for ExLlamaV3's decode_3inst<cb>
inline float decode_codebook_ref(uint32_t idx16, Codebook cb) {
    uint32_t x = idx16 & 0xFFFFu;
    if (cb == Codebook::ThreeInst) {
        x = x * 89226354u + 64248484u;
        x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
        return fp16_bits_to_f32(f32_to_fp16_bits(
            fp16_bits_to_f32((uint16_t)(x & 0xFFFFu)) + fp16_bits_to_f32((uint16_t)(x >> 16))));
    }
    if (cb == Codebook::Mcg) {
        x = x * kMcgMult;
        x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
        return fp16_bits_to_f32(f32_to_fp16_bits(
            fp16_bits_to_f32((uint16_t)(x & 0xFFFFu)) + fp16_bits_to_f32((uint16_t)(x >> 16))));
    }
    // Codebook::Mul1: __dp4a(x * 0x83DCD12D, 0x01010101, 0x6400) -> fp16 hfma(h, 0x1eee, 0xc931)
    x = x * kMul1Mult;
    uint32_t byte_sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    uint16_t h_bits   = (uint16_t)(0x6400u + byte_sum);
    float    h_val    = fp16_bits_to_f32(h_bits);
    float    k_inv    = fp16_bits_to_f32(0x1EEEu);  // ~0.00677
    float    k_bias   = fp16_bits_to_f32(0xC931u);  // ~-10.39
    return fp16_bits_to_f32(f32_to_fp16_bits(std::fma(h_val, k_inv, k_bias)));
}

// Unpack one 16x16 trellis tile (row-major [16][16] float) from packed uint32 words.
// Integer K in [1..8]: tile has (K * 256 / 32) = 8*K uint32 words.
inline void unpack_tile_16x16_ref(
    const uint32_t* packed_u32,
    int             K,
    Codebook        cb,
    float           out_16x16[256]) {
    const int words = K * 8;
    // Map tensor-core permutation (t in 0..31, elem in 0..7) -> row-major (r, c)
    for (int t = 0; t < 32; ++t) {
        const int r0 = (t % 4) * 2;
        const int r1 = r0 + 1;
        const int r2 = r0 + 8;
        const int r3 = r0 + 9;
        const int c0 = t / 4;
        const int c1 = c0 + 8;
        const int rc[8] = {
            r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0,
            r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1
        };
        for (int e = 0; e < 8; ++e) {
            const int t_offset = t * 8 + e;
            const int b0 = t_offset * K + K - 16 + 256 * K;
            const int b1 = b0 + 16;
            const int i0 = b0 / 32;
            const int i1 = (b1 - 1) / 32;
            const int s0 = (i1 + 1) * 32 - b1;
            const uint32_t a = packed_u32[i0 % words];
            const uint32_t b = packed_u32[i1 % words];
            const uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
            const uint32_t w0 = (uint32_t)((merged >> s0) & 0xFFFFu);
            out_16x16[rc[e]] = decode_codebook_ref(w0, cb);
        }
    }
}

// In-place normalized Walsh-Hadamard transform of length 128 (scale 1/sqrt(128))
inline void hadamard_128_ref(float* v) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += (step << 1)) {
            for (int j = 0; j < step; ++j) {
                float a = v[i + j];
                float b = v[i + j + step];
                v[i + j]        = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    for (int i = 0; i < 128; ++i) v[i] *= inv_sqrt128;
}

// Reference EXL3 matrix-vector product: y[N] = (H_128(W_trellis^T * H_128(x * suh))) * svh
// Note: W_trellis is stored as [K_dim/16, N_dim/16, 16*K] uint16 (or [K_dim/16, N_dim/16, 8*K] uint32).
inline void exl3_gemv_ref(
    const float*    x,          // [K_dim]
    const uint32_t* trellis,    // [K_dim/16 * N_dim/16 * 8 * K]
    const float*    suh,        // [K_dim] sign/scale (nullptr -> 1.0)
    const float*    svh,        // [N_dim] sign/scale (nullptr -> 1.0)
    float*          y,          // [N_dim]
    int             K_dim,
    int             N_dim,
    int             K_bits,
    Codebook        cb) {
    std::vector<float> x_rot(K_dim);
    for (int i = 0; i < K_dim; ++i) x_rot[i] = x[i] * (suh ? suh[i] : 1.0f);
    for (int blk = 0; blk < K_dim; blk += 128) hadamard_128_ref(x_rot.data() + blk);

    std::fill(y, y + N_dim, 0.0f);
    const int tiles_k = K_dim / 16;
    const int tiles_n = N_dim / 16;
    const int tile_u32 = K_bits * 8;
    float tile[256];

    for (int tk = 0; tk < tiles_k; ++tk) {
        for (int tn = 0; tn < tiles_n; ++tn) {
            const uint32_t* ptr = trellis + ((size_t)tk * tiles_n + tn) * tile_u32;
            unpack_tile_16x16_ref(ptr, K_bits, cb, tile);
            for (int r = 0; r < 16; ++r) {
                const float xv = x_rot[tk * 16 + r];
                for (int c = 0; c < 16; ++c) {
                    y[tn * 16 + c] += xv * tile[r * 16 + c];
                }
            }
        }
    }

    for (int blk = 0; blk < N_dim; blk += 128) hadamard_128_ref(y + blk);
    if (svh) {
        for (int i = 0; i < N_dim; ++i) y[i] *= svh[i];
    }
}

// Minimal zero-dependency safetensors header parser
struct SafetensorEntry {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    uint64_t             offset_begin = 0;
    uint64_t             offset_end   = 0;
    uint64_t             file_data_base = 0;
};

struct SafetensorsFile {
    std::string path;
    uint64_t    header_bytes = 0;
    uint64_t    data_base    = 0;
    std::unordered_map<std::string, SafetensorEntry> tensors;
};

namespace detail {
inline void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
}
inline std::string parse_str(const std::string& s, size_t& p) {
    skip_ws(s, p);
    if (p >= s.size() || s[p] != '"') throw std::runtime_error("safetensors: expected '\"'");
    ++p;
    std::string out;
    while (p < s.size() && s[p] != '"') {
        if (s[p] == '\\' && p + 1 < s.size()) { ++p; out.push_back(s[p++]); }
        else out.push_back(s[p++]);
    }
    if (p >= s.size()) throw std::runtime_error("safetensors: unterminated string");
    ++p;
    return out;
}
inline int64_t parse_int(const std::string& s, size_t& p) {
    skip_ws(s, p);
    size_t start = p;
    if (p < s.size() && s[p] == '-') ++p;
    while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    return std::stoll(s.substr(start, p - start));
}
inline void skip_val(const std::string& s, size_t& p) {
    skip_ws(s, p);
    if (p >= s.size()) return;
    if (s[p] == '"') { parse_str(s, p); return; }
    if (s[p] == '{' || s[p] == '[') {
        char open = s[p], close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (p < s.size()) {
            if (s[p] == '"') { parse_str(s, p); continue; }
            if (s[p] == open) ++depth;
            else if (s[p] == close && --depth == 0) { ++p; return; }
            ++p;
        }
        return;
    }
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']') ++p;
}
} // namespace detail

inline SafetensorsFile parse_safetensors_header(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("safetensors: cannot open " + path);
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > (1ull << 28)) {
        throw std::runtime_error("safetensors: invalid header length");
    }
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hlen));
    if (!f) throw std::runtime_error("safetensors: truncated header");

    SafetensorsFile out;
    out.path         = path;
    out.header_bytes = hlen;
    out.data_base    = 8 + hlen;

    size_t p = 0;
    detail::skip_ws(hdr, p);
    if (p >= hdr.size() || hdr[p] != '{') throw std::runtime_error("safetensors: expected '{'");
    ++p;
    while (p < hdr.size()) {
        detail::skip_ws(hdr, p);
        if (p < hdr.size() && hdr[p] == '}') break;
        std::string key = detail::parse_str(hdr, p);
        detail::skip_ws(hdr, p);
        if (p >= hdr.size() || hdr[p] != ':') throw std::runtime_error("safetensors: expected ':'");
        ++p;
        if (key == "__metadata__") {
            detail::skip_val(hdr, p);
        } else {
            detail::skip_ws(hdr, p);
            if (hdr[p] != '{') throw std::runtime_error("safetensors: expected tensor object");
            ++p;
            SafetensorEntry e;
            e.name           = key;
            e.file_data_base = out.data_base;
            while (p < hdr.size()) {
                detail::skip_ws(hdr, p);
                if (hdr[p] == '}') { ++p; break; }
                std::string field = detail::parse_str(hdr, p);
                detail::skip_ws(hdr, p);
                ++p; // ':'
                if (field == "dtype") {
                    e.dtype = detail::parse_str(hdr, p);
                } else if (field == "shape") {
                    detail::skip_ws(hdr, p);
                    ++p; // '['
                    while (p < hdr.size()) {
                        detail::skip_ws(hdr, p);
                        if (hdr[p] == ']') { ++p; break; }
                        e.shape.push_back(detail::parse_int(hdr, p));
                        detail::skip_ws(hdr, p);
                        if (p < hdr.size() && hdr[p] == ',') ++p;
                    }
                } else if (field == "data_offsets") {
                    detail::skip_ws(hdr, p);
                    ++p; // '['
                    e.offset_begin = (uint64_t)detail::parse_int(hdr, p);
                    detail::skip_ws(hdr, p);
                    if (hdr[p] == ',') ++p;
                    e.offset_end = (uint64_t)detail::parse_int(hdr, p);
                    detail::skip_ws(hdr, p);
                    if (hdr[p] == ']') ++p;
                } else {
                    detail::skip_val(hdr, p);
                }
                detail::skip_ws(hdr, p);
                if (p < hdr.size() && hdr[p] == ',') ++p;
            }
            out.tensors.emplace(e.name, std::move(e));
        }
        detail::skip_ws(hdr, p);
        if (p < hdr.size() && hdr[p] == ',') ++p;
    }
    return out;
}

} // namespace ember::exl3
