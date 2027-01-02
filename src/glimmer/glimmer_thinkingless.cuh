#pragma once
// Rank-1 LoRA ("Thinkingless") runtime support for Ember Muse-Glimmer-1.5-30B EXL3.
// Applies y += scale * B * (A . x) as a separate low-rank add on top of EXL3 outputs.
// Active only when EMBER_THINKINGLESS is set; zero overhead when unset.

#include "../exl3/exl3_format.hpp"
#include "glimmer_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::glimmer {

__global__ void gl_tl_dot_kernel(
    const float* __restrict__ x,      // [rows, K]
    const float* __restrict__ a_vec,  // [K]
    float scale,
    float* __restrict__ z_out,        // [rows]
    int K,
    const int* __restrict__ valid_rows) {
    const int m = blockIdx.x;
    if (valid_rows && m >= *valid_rows) return;
    const float* xr = x + (size_t)m * K;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += xr[i] * a_vec[i];
    }
    sum = gl_wsum(sum);
    __shared__ float wsums[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) wsums[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? wsums[lane] : 0.0f;
        tot = gl_wsum(tot);
        if (lane == 0) z_out[m] = tot * scale;
    }
}

struct ThinkinglessAdapter {
    bool   enabled        = false;
    float  scale          = 1.0f;
    float* d_o_A[kLayers] = {};
    float* d_o_B[kLayers] = {};
    float* d_gate_A[kLayers] = {};
    float* d_gate_B[kLayers] = {};
    float* d_arena        = nullptr;
    int    num_o_sites    = 0;
    int    num_gate_sites = 0;

    ~ThinkinglessAdapter() {
        if (d_arena) { cudaFree(d_arena); d_arena = nullptr; }
    }

    static bool read_f32_vec(std::ifstream& f, const ember::exl3::SafetensorEntry& e, size_t expected_n, std::vector<float>& out) {
        const size_t nbytes = (size_t)(e.offset_end - e.offset_begin);
        f.seekg((std::streamoff)(e.file_data_base + e.offset_begin), std::ios::beg);
        if (!f) return false;
        out.resize(expected_n);
        if (e.dtype == "BF16") {
            if (nbytes != expected_n * 2) return false;
            std::vector<uint16_t> raw(expected_n);
            if (!f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)nbytes)) return false;
            for (size_t i = 0; i < expected_n; ++i) {
                uint32_t u = (uint32_t)raw[i] << 16;
                std::memcpy(&out[i], &u, 4);
            }
            return true;
        }
        if (e.dtype == "F16") {
            if (nbytes != expected_n * 2) return false;
            std::vector<uint16_t> raw(expected_n);
            if (!f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)nbytes)) return false;
            for (size_t i = 0; i < expected_n; ++i) {
                half h;
                std::memcpy(&h, &raw[i], 2);
                out[i] = __half2float(h);
            }
            return true;
        }
        if (e.dtype == "F32") {
            if (nbytes != expected_n * 4) return false;
            return (bool)f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)nbytes);
        }
        return false;
    }

    bool load(const std::string& path_in, float scale_mul = 1.0f) {
        namespace fs = std::filesystem;
        fs::path p(path_in);
        fs::path st_path = p;
        fs::path cfg_path;
        if (fs::is_directory(p)) {
            st_path = p / "adapter_model.safetensors";
            cfg_path = p / "adapter_config.json";
        } else {
            cfg_path = p.parent_path() / "adapter_config.json";
        }
        if (!fs::exists(st_path)) {
            std::fprintf(stderr, "[GLIMMER-TL] Adapter file not found: %s\n", st_path.string().c_str());
            return false;
        }

        double cfg_r = 1.0, cfg_alpha = 1.0;
        bool use_rslora = false;
        if (fs::exists(cfg_path)) {
            std::ifstream cf(cfg_path);
            std::string txt((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            std::smatch m;
            if (std::regex_search(txt, m, std::regex(R"("r"\s*:\s*([0-9]+(?:\.[0-9]+)?))"))) cfg_r = std::stod(m[1]);
            if (std::regex_search(txt, m, std::regex(R"("lora_alpha"\s*:\s*([0-9]+(?:\.[0-9]+)?))"))) cfg_alpha = std::stod(m[1]);
            if (std::regex_search(txt, m, std::regex(R"("use_rslora"\s*:\s*true)"))) use_rslora = true;
            if (cfg_r != 1.0) {
                std::fprintf(stderr, "[GLIMMER-TL] Unsupported LoRA rank r=%.0f in %s (only r=1 supported)\n",
                             cfg_r, cfg_path.string().c_str());
                return false;
            }
        }
        scale = (float)((cfg_alpha / (use_rslora ? std::sqrt(cfg_r) : cfg_r)) * (double)scale_mul);

        ember::exl3::SafetensorsFile sf;
        try {
            sf = ember::exl3::parse_safetensors_header(st_path.string());
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[GLIMMER-TL] Failed to parse %s: %s\n", st_path.string().c_str(), ex.what());
            return false;
        }

        struct Pair {
            const ember::exl3::SafetensorEntry* a = nullptr;
            const ember::exl3::SafetensorEntry* b = nullptr;
        };
        Pair o_pairs[kLayers] = {};
        Pair g_pairs[kLayers] = {};

        std::regex re_o(R"((?:^|\.)layers\.([0-9]+)\.self_attn\.o_proj\.lora_([AB])\.weight$)");
        std::regex re_g(R"((?:^|\.)layers\.([0-9]+)\.self_attn\.gate_proj\.lora_([AB])\.weight$)");

        for (const auto& kv : sf.tensors) {
            const std::string& name = kv.first;
            const auto& ent = kv.second;
            std::smatch m;
            if (std::regex_search(name, m, re_o)) {
                int l = std::stoi(m[1]);
                if (l < 0 || l >= kLayers) {
                    std::fprintf(stderr, "[GLIMMER-TL] Layer %d out of range in %s\n", l, name.c_str());
                    return false;
                }
                if (m[2] == "A") o_pairs[l].a = &ent; else o_pairs[l].b = &ent;
            } else if (std::regex_search(name, m, re_g)) {
                int l = std::stoi(m[1]);
                if (l < 0 || l >= kLayers) {
                    std::fprintf(stderr, "[GLIMMER-TL] Layer %d out of range in %s\n", l, name.c_str());
                    return false;
                }
                if (m[2] == "A") g_pairs[l].a = &ent; else g_pairs[l].b = &ent;
            } else {
                std::fprintf(stderr, "[GLIMMER-TL] Unsupported adapter tensor: %s\n", name.c_str());
                return false;
            }
        }

        std::ifstream f(st_path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "[GLIMMER-TL] Cannot open %s\n", st_path.string().c_str());
            return false;
        }

        std::vector<float> host_blob;
        size_t o_off_a[kLayers], o_off_b[kLayers], g_off_a[kLayers], g_off_b[kLayers];
        bool has_o[kLayers] = {}, has_g[kLayers] = {};
        std::string o_list, g_list;

        auto append_vec = [&](const std::vector<float>& v) -> size_t {
            size_t off = host_blob.size();
            host_blob.insert(host_blob.end(), v.begin(), v.end());
            return off;
        };

        for (int l = 0; l < kLayers; ++l) {
            if (o_pairs[l].a || o_pairs[l].b) {
                if (!o_pairs[l].a || !o_pairs[l].b) {
                    std::fprintf(stderr, "[GLIMMER-TL] Incomplete o_proj LoRA pair at layer %d\n", l);
                    return false;
                }
                const auto& sa = o_pairs[l].a->shape;
                const auto& sb = o_pairs[l].b->shape;
                if (sa.size() != 2 || sa[0] != 1 || sa[1] != kQDim || sb.size() != 2 || sb[0] != kH || sb[1] != 1) {
                    std::fprintf(stderr, "[GLIMMER-TL] Bad o_proj LoRA shape at layer %d\n", l);
                    return false;
                }
                std::vector<float> va, vb;
                if (!read_f32_vec(f, *o_pairs[l].a, kQDim, va) || !read_f32_vec(f, *o_pairs[l].b, kH, vb)) {
                    std::fprintf(stderr, "[GLIMMER-TL] Failed reading o_proj LoRA data at layer %d\n", l);
                    return false;
                }
                o_off_a[l] = append_vec(va);
                o_off_b[l] = append_vec(vb);
                has_o[l] = true;
                ++num_o_sites;
                if (!o_list.empty()) o_list += ",";
                o_list += std::to_string(l);
            }
            if (g_pairs[l].a || g_pairs[l].b) {
                if (!g_pairs[l].a || !g_pairs[l].b) {
                    std::fprintf(stderr, "[GLIMMER-TL] Incomplete gate_proj LoRA pair at layer %d\n", l);
                    return false;
                }
                const auto& sa = g_pairs[l].a->shape;
                const auto& sb = g_pairs[l].b->shape;
                if (sa.size() != 2 || sa[0] != 1 || sa[1] != kH || sb.size() != 2 || sb[0] != kQDim || sb[1] != 1) {
                    std::fprintf(stderr, "[GLIMMER-TL] Bad gate_proj LoRA shape at layer %d\n", l);
                    return false;
                }
                std::vector<float> va, vb;
                if (!read_f32_vec(f, *g_pairs[l].a, kH, va) || !read_f32_vec(f, *g_pairs[l].b, kQDim, vb)) {
                    std::fprintf(stderr, "[GLIMMER-TL] Failed reading gate_proj LoRA data at layer %d\n", l);
                    return false;
                }
                g_off_a[l] = append_vec(va);
                g_off_b[l] = append_vec(vb);
                has_g[l] = true;
                ++num_gate_sites;
                if (!g_list.empty()) g_list += ",";
                g_list += std::to_string(l);
            }
        }

        if (num_o_sites + num_gate_sites == 0) {
            std::fprintf(stderr, "[GLIMMER-TL] No LoRA sites found in %s\n", st_path.string().c_str());
            return false;
        }

        const size_t bytes = host_blob.size() * sizeof(float);
        if (cudaMalloc(&d_arena, bytes) != cudaSuccess) {
            std::fprintf(stderr, "[GLIMMER-TL] cudaMalloc failed (%.2f MiB)\n", bytes / 1048576.0);
            return false;
        }
        if (cudaMemcpy(d_arena, host_blob.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "[GLIMMER-TL] cudaMemcpy failed\n");
            return false;
        }
        for (int l = 0; l < kLayers; ++l) {
            if (has_o[l]) { d_o_A[l] = d_arena + o_off_a[l]; d_o_B[l] = d_arena + o_off_b[l]; }
            if (has_g[l]) { d_gate_A[l] = d_arena + g_off_a[l]; d_gate_B[l] = d_arena + g_off_b[l]; }
        }
        enabled = true;
        std::fprintf(stderr, "[GLIMMER-TL] Loaded %s: %d sites (o_proj=[%s], attn_gate=[%s]), scale=%.4f, %.2f MiB VRAM\n",
                     st_path.string().c_str(), num_o_sites + num_gate_sites,
                     o_list.c_str(), g_list.c_str(), scale, bytes / 1048576.0);
        return true;
    }
};

} // namespace ember::glimmer
