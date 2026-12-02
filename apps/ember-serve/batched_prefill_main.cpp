// ember-serve batched-prefill extension executable.
// Exercises the production serving artifact/tokenizer path and the E47 exact chunked
// prefill executor without editing the frozen ember-serve main/server translation units.
#include "batched_prefill_adapter.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {
double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

void usage() {
    std::fprintf(stderr,
        "usage: ember-serve-batched-prefill --model PATH [--text TEXT | --tokens N] "
        "[--width 32|64|128] [--checksums]\n");
}
} // namespace

int main(int argc, char** argv) {
    std::string model = "D:/models_hdd/Inkling-2-Mini-Uncensored/Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf";
    std::string text;
    int synthetic_tokens = 0;
    bool checksums = false;
    ember::prefill::batch_options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (++i >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(2); }
            return argv[i];
        };
        if (a == "--model") model = need("--model");
        else if (a == "--text") text = need("--text");
        else if (a == "--tokens") synthetic_tokens = std::atoi(need("--tokens").c_str());
        else if (a == "--width") opt.width = std::atoi(need("--width").c_str());
        else if (a == "--checksums") checksums = true;
        else { usage(); return 2; }
    }

    try {
        ember::serving_ext::BatchedPrefillAdapter adapter;
        adapter.open(model, opt);
        adapter.start();

        std::vector<int32_t> ids;
        if (synthetic_tokens > 0) {
            ids.reserve(static_cast<size_t>(synthetic_tokens));
            uint32_t x = 123456789u;
            for (int i = 0; i < synthetic_tokens; ++i) {
                x = x*1664525u + 1013904223u;
                ids.push_back(static_cast<int32_t>(1 + (x % 151936u)));
            }
        } else {
            if (text.empty()) {
                text = "The serving frontend tokenizes this prompt once, then the exact "
                       "batched prefill executor ingests all positions in chunks.";
            }
            ids = adapter.tokenizer().encode(text, {});
        }

        const double t0 = now_ms();
        ember::prefill::batch_prefill_result r = adapter.prefill(ids, checksums);
        const double wall = now_ms() - t0;
        std::printf("batched-serving tokens=%zu width=%d wall=%.3f ms device=%.3f ms (%.4f ms/token) seed=%u\n",
                    ids.size(), opt.width, wall, r.times.total_ms,
                    ids.empty() ? 0.0 : r.times.total_ms/static_cast<double>(ids.size()), r.seed_token);
        std::printf("chunks:");
        for (float ms : r.times.chunk_ms) std::printf(" %.3f", ms);
        std::printf("\n");
        if (checksums) {
            std::printf("conv=%016llx kv=%016llx logits=%016llx\n",
                        (unsigned long long)r.conv_state_checksum,
                        (unsigned long long)r.kv_state_checksum,
                        (unsigned long long)r.logits_checksum);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
