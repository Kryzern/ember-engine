#pragma once
#include <filesystem>
#include <cstdlib>
#include <algorithm>
// Ember Qwen4-35B-A3B Multi-Shard EXL3 Safetensors Loader (zero external dependencies).
// Places:
//   - Routed experts (11.49 GiB) + Dense spine (1.88 GiB) + LM head (0.47 GiB) -> single contiguous GPU VRAM arena
//   - embed_tokens (0.95 GiB) + ngram_embedding.safetensors (14.60 GiB) -> pinned 64 GB host RAM (CUDA-mapped, 0 VRAM)
//   - vision (0.63 GiB) & mtp_blk40 (0.63 GiB) -> optional / offloaded so 16 GB VRAM stays 0-spill!

#include "../exl3/exl3_format.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::qwen4 {

struct LoadedTensor {
    void*                ptr   = nullptr; // GPU pointer if on_gpu, else pinned host pointer
    uint64_t             bytes = 0;
    std::string          dtype;
    std::vector<int64_t> shape;
    bool                 on_gpu = false;
};

struct Qwen4Exl3Model {
    void*  vram_arena       = nullptr;
    size_t vram_arena_bytes = 0;

    void*  host_embd_pinned = nullptr;
    void*  d_embd_mapped    = nullptr; // GPU UVA alias to embed_tokens (enables zero-sync GPU MTP chaining!)
    size_t host_embd_bytes  = 0;

    void*  host_ple_pinned  = nullptr;
    void*  d_ple_mapped     = nullptr; // GPU UVA alias to pinned host RAM (0 VRAM!)
    size_t host_ple_bytes   = 0;

    void*  host_mtp_exp_pinned = nullptr;
    void*  d_mtp_exp_mapped    = nullptr; // GPU UVA alias to 0.576 GiB MTP experts (0 VRAM, zero WDDM spill!)
    size_t host_mtp_exp_bytes  = 0;

    std::unordered_map<std::string, LoadedTensor> tensors;

    void free_all() {
        if (vram_arena)          { cudaFree(vram_arena);                vram_arena = nullptr; }
        if (host_embd_pinned)    { cudaFreeHost(host_embd_pinned);      host_embd_pinned = nullptr; }
        if (host_ple_pinned)     { cudaFreeHost(host_ple_pinned);       host_ple_pinned = nullptr; d_ple_mapped = nullptr; }
        if (host_mtp_exp_pinned) { cudaFreeHost(host_mtp_exp_pinned);   host_mtp_exp_pinned = nullptr; d_mtp_exp_mapped = nullptr; }
        tensors.clear();
    }

    const LoadedTensor* get(const std::string& name) const {
        auto it = tensors.find(name);
        return (it != tensors.end()) ? &it->second : nullptr;
    }
};

inline bool is_hc_mix_weight(const std::string& name) {
    return name.find(".input_mix_weight_down.weight") != std::string::npos ||
           name.find(".input_mix_weight_up.weight") != std::string::npos;
}

// Quantize F16 [N, K] (K multiple of 32) -> HC8: [int8_t q[N*K] (256-aligned) | half scales[N*(K/32)]]
inline void quantize_f16_to_hc8_cpu(const uint16_t* src_f16, size_t n_elems, uint8_t* dst_buf) {
    using namespace ember::exl3;
    const size_t q_bytes = (n_elems + 255ull) & ~255ull;
    int8_t* q_out = reinterpret_cast<int8_t*>(dst_buf);
    uint16_t* sc_out = reinterpret_cast<uint16_t*>(dst_buf + q_bytes);
    const size_t n_groups = n_elems >> 5;
    for (size_t g = 0; g < n_groups; ++g) {
        const uint16_t* p = src_f16 + (g << 5);
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float v = fp16_bits_to_f32(p[i]);
            vals[i] = v;
            float av = v < 0.0f ? -v : v;
            if (av > amax) amax = av;
        }
        float scale = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
        float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        half hs = __float2half_rn(scale);
        std::memcpy(&sc_out[g], &hs, 2);
        int8_t* qp = q_out + (g << 5);
        for (int i = 0; i < 32; ++i) {
            int iv = (int)std::lrintf(vals[i] * inv_s);
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            qp[i] = static_cast<int8_t>(iv);
        }
    }
}

inline size_t hc8_packed_bytes(size_t n_elems) {
    const size_t q_bytes  = (n_elems + 255ull) & ~255ull;
    const size_t sc_bytes = (n_elems >> 5) * 2ull;
    return q_bytes + sc_bytes;
}

inline bool load_qwen4_exl3_model(
    const std::string& model_dir,
    Qwen4Exl3Model&    out,
    bool               load_ple_to_ram = false,
    bool               quantize_hc8    = false,
    bool               load_mtp        = false) {
    using namespace ember::exl3;
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::string> shard_names;
    std::string mtp_override_fn;
    for (const auto& de : std::filesystem::directory_iterator(model_dir)) {
        const std::string fn = de.path().filename().string();
        if (fn.rfind("model-", 0) == 0 && fn.find("-of-") != std::string::npos &&
            fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors")
            shard_names.push_back(fn);
        else if (fn.rfind("mtp", 0) == 0 && fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors")
            mtp_override_fn = fn;
    }
    std::sort(shard_names.begin(), shard_names.end());
    int mtp_override_si = -1;
    if (load_mtp && !mtp_override_fn.empty()) {
        mtp_override_si = (int)shard_names.size();
        shard_names.push_back(mtp_override_fn);
        std::fprintf(stderr, "[LOADER] Using standalone MTP override: %s\n", mtp_override_fn.c_str());
    }
    // EMBER_EXPERTS_HOST=1: routed experts live in CUDA-mapped pinned RAM (teacher / reference runs of
    // quants that do not fit in VRAM; slow, PCIe-bound).
    const char* eh = std::getenv("EMBER_EXPERTS_HOST");
    const bool experts_host = eh && eh[0] == '1';

    std::vector<SafetensorsFile> shards;
    shards.reserve(shard_names.size());
    for (const auto& sname : shard_names) {
        shards.push_back(parse_safetensors_header(model_dir + "\\" + sname));
    }

    // 1. Plan exact byte offsets in the single contiguous GPU VRAM arena (256-byte aligned)
    auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };

    struct CopyItem {
        int         shard_idx;
        std::string name;
        uint64_t    file_off;
        uint64_t    bytes;
        uint64_t    vram_bytes;
        size_t      dst_off;
        int         dst_kind; // 0=host_embd, 1=vram_arena, 2=host_mtp_exp_mapped
        bool        as_hc8;
        std::string dtype;
        std::vector<int64_t> shape;
    };

    std::vector<CopyItem> plan;
    size_t vram_cursor    = 0;
    size_t embd_cursor    = 0;
    size_t mtp_exp_cursor = 0;
    size_t skipped_vis_mtp = 0;

    for (int si = 0; si < (int)shards.size(); ++si) {
        for (const auto& kv : shards[si].tensors) {
            const auto& e = kv.second;
            const uint64_t sz = e.offset_end - e.offset_begin;
            // Always skip vision; optionally skip MTP; skip stale mtp.* in main shards when standalone mtp*.safetensors exists!
            if (e.name.rfind("model.visual.", 0) == 0 ||
                (!load_mtp && e.name.rfind("mtp.", 0) == 0) ||
                (mtp_override_si >= 0 && si != mtp_override_si && e.name.rfind("mtp.", 0) == 0) ||
                (e.name.rfind("mtp.", 0) == 0 && e.name.find(".self_attn.indexer.") != std::string::npos)) {
                skipped_vis_mtp += sz;
                continue;
            }
            if (e.name == "model.language_model.embed_tokens.weight") {
                plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, sz, embd_cursor, 0, false, e.dtype, e.shape});
                embd_cursor = align256(embd_cursor + sz);
                continue;
            }
            // Place 0.576 GiB mtp.layers.0.mlp.experts.* in CUDA-mapped pinned RAM so 16 GB VRAM stays 0-spill!
            if (e.name.rfind("mtp.layers.0.mlp.experts.", 0) == 0 ||
                (experts_host && e.name.rfind("model.language_model.layers.", 0) == 0 && e.name.find(".mlp.experts.") != std::string::npos)) {
                plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, sz, mtp_exp_cursor, 2, false, e.dtype, e.shape});
                mtp_exp_cursor = align256(mtp_exp_cursor + sz);
                continue;
            }
            bool do_hc8 = quantize_hc8 && (e.dtype == "F16") && is_hc_mix_weight(e.name);
            uint64_t vbytes = do_hc8 ? hc8_packed_bytes(sz / 2) : sz;
            plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, vbytes, vram_cursor, 1, do_hc8, do_hc8 ? "HC8" : e.dtype, e.shape});
            vram_cursor = align256(vram_cursor + vbytes);
        }
    }

    out.vram_arena_bytes   = vram_cursor;
    out.host_embd_bytes    = embd_cursor;
    out.host_mtp_exp_bytes = mtp_exp_cursor;

    cudaError_t err = cudaMalloc(&out.vram_arena, out.vram_arena_bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc(%.2f GiB) failed: %s\n",
                     out.vram_arena_bytes / (double)(1ULL << 30), cudaGetErrorString(err));
        return false;
    }
    err = cudaHostAlloc(&out.host_embd_pinned, out.host_embd_bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaHostAlloc(embd) failed: %s\n", cudaGetErrorString(err));
        out.free_all();
        return false;
    }
    cudaHostGetDevicePointer(&out.d_embd_mapped, out.host_embd_pinned, 0);
    if (out.host_mtp_exp_bytes > 0) {
        err = cudaHostAlloc(&out.host_mtp_exp_pinned, out.host_mtp_exp_bytes, cudaHostAllocMapped);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "cudaHostAllocMapped(mtp_exp) failed: %s\n", cudaGetErrorString(err));
            out.free_all();
            return false;
        }
        cudaHostGetDevicePointer(&out.d_mtp_exp_mapped, out.host_mtp_exp_pinned, 0);
    }

    // 2. Stream shards sequentially using a 64 MiB pinned staging buffer (fast NVMe -> PCIe!)
    const size_t kStageBytes = 64ULL * 1024 * 1024;
    void* stage_pinned = nullptr;
    cudaHostAlloc(&stage_pinned, kStageBytes, cudaHostAllocDefault);
    std::vector<uint8_t> hc8_tmp;

    // Sort plan by (shard_idx, file_off) for sequential SSD reads
    std::sort(plan.begin(), plan.end(), [](const CopyItem& a, const CopyItem& b) {
        return (a.shard_idx != b.shard_idx) ? (a.shard_idx < b.shard_idx) : (a.file_off < b.file_off);
    });

    std::vector<std::ifstream> files(shards.size());
    for (size_t i = 0; i < shards.size(); ++i) {
        files[i].open(shards[i].path, std::ios::binary);
        if (!files[i]) {
            std::fprintf(stderr, "Failed to open shard: %s\n", shards[i].path.c_str());
            cudaFreeHost(stage_pinned);
            out.free_all();
            return false;
        }
    }

    size_t total_loaded_bytes = 0;
    for (const auto& item : plan) {
        auto& f = files[item.shard_idx];
        f.seekg(static_cast<std::streamoff>(item.file_off), std::ios::beg);
        if (item.dst_kind == 1) {
            uint8_t* dst_gpu = static_cast<uint8_t*>(out.vram_arena) + item.dst_off;
            if (item.as_hc8) {
                f.read(static_cast<char*>(stage_pinned), static_cast<std::streamsize>(item.bytes));
                hc8_tmp.resize(item.vram_bytes);
                quantize_f16_to_hc8_cpu(reinterpret_cast<const uint16_t*>(stage_pinned), item.bytes / 2, hc8_tmp.data());
                cudaMemcpy(dst_gpu, hc8_tmp.data(), item.vram_bytes, cudaMemcpyHostToDevice);
            } else {
                uint64_t rem = item.bytes;
                uint64_t off = 0;
                while (rem > 0) {
                    size_t chunk = (rem > kStageBytes) ? kStageBytes : (size_t)rem;
                    f.read(static_cast<char*>(stage_pinned), static_cast<std::streamsize>(chunk));
                    cudaMemcpy(dst_gpu + off, stage_pinned, chunk, cudaMemcpyHostToDevice);
                    rem -= chunk;
                    off += chunk;
                }
            }
            out.tensors.emplace(item.name, LoadedTensor{dst_gpu, item.vram_bytes, item.dtype, item.shape, true});
        } else if (item.dst_kind == 2) {
            uint8_t* dst_host = static_cast<uint8_t*>(out.host_mtp_exp_pinned) + item.dst_off;
            uint8_t* dst_dev  = static_cast<uint8_t*>(out.d_mtp_exp_mapped) + item.dst_off;
            f.read(reinterpret_cast<char*>(dst_host), static_cast<std::streamsize>(item.bytes));
            out.tensors.emplace(item.name, LoadedTensor{dst_dev, item.bytes, item.dtype, item.shape, true});
        } else {
            uint8_t* dst_host = static_cast<uint8_t*>(out.host_embd_pinned) + item.dst_off;
            f.read(reinterpret_cast<char*>(dst_host), static_cast<std::streamsize>(item.bytes));
            out.tensors.emplace(item.name, LoadedTensor{dst_host, item.bytes, item.dtype, item.shape, false});
        }
        total_loaded_bytes += item.bytes;
    }
    cudaFreeHost(stage_pinned);

    // 3. Optionally load 14.60 GiB ngram_embedding.safetensors into CUDA-mapped pinned 64 GB RAM (0 VRAM!)
    if (load_ple_to_ram) {
        std::string ple_path = model_dir + "\\ngram_embedding.safetensors";
        SafetensorsFile ple_f = parse_safetensors_header(ple_path);
        size_t ple_total = 0;
        for (const auto& kv : ple_f.tensors) ple_total += (kv.second.offset_end - kv.second.offset_begin);
        out.host_ple_bytes = ple_total;
        err = cudaHostAlloc(&out.host_ple_pinned, out.host_ple_bytes, cudaHostAllocMapped);
        if (err == cudaSuccess) {
            cudaHostGetDevicePointer(&out.d_ple_mapped, out.host_ple_pinned, 0);
            std::ifstream pf(ple_path, std::ios::binary);
            pf.seekg(static_cast<std::streamoff>(ple_f.data_base), std::ios::beg);
            pf.read(static_cast<char*>(out.host_ple_pinned), static_cast<std::streamsize>(ple_total));
            total_loaded_bytes += ple_total;
        } else {
            std::fprintf(stderr, "Warning: cudaHostAllocMapped(%.2f GiB PLE) failed: %s\n",
                         ple_total / (double)(1ULL << 30), cudaGetErrorString(err));
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[LOADER] Loaded %zu tensors: %.3f GiB VRAM + %.3f GiB pinned RAM (skipped %.2f GiB vis/mtp) in %.2f s (%.2f GB/s)\n",
                out.tensors.size(),
                out.vram_arena_bytes / (double)(1ULL << 30),
                (out.host_embd_bytes + out.host_ple_bytes) / (double)(1ULL << 30),
                skipped_vis_mtp / (double)(1ULL << 30),
                sec,
                (total_loaded_bytes / 1e9) / (sec + 1e-9));
    return true;
}

} // namespace ember::qwen4
