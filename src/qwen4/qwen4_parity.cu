// Build with the worker flags. Stdin: a tokenized document.
#define main ember_worker_main
#include "qwen4_worker.cu"
#undef main

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

using namespace ember::qwen4;

static void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

static std::vector<float> readback(GraphedQwen4Runner& r, const float* data, size_t n) {
    std::vector<float> result(n);
    require(cudaMemcpyAsync(result.data(), data, n * sizeof(float), cudaMemcpyDeviceToHost, r.stream)
            == cudaSuccess, "readback");
    require(cudaStreamSynchronize(r.stream) == cudaSuccess, "sync");
    return result;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    const int capacity = argc == 3 ? std::atoi(argv[2]) : 131072;
    require(capacity >= 1024 && capacity <= 131072 && capacity % 64 == 0, "capacity");
    GraphedQwen4Runner r;
    require(r.init(argv[1], capacity) && r.has_mtp, "load worker");
    std::vector<int> text;
    int id;
    while (std::cin >> id) text.push_back(id);
    require(!text.empty(), "missing tokens");
    std::vector<int> doc(capacity - 256 + 4);
    for (int i = 0; i < int(doc.size()); ++i) doc[i] = text[i % text.size()];
    r.reset();
    r.setup_mrope(doc, capacity);
    size_t cursor = 0;
    for (int p : {64, 16384, 49152, 65536, 98304, capacity - 256}) {
        if (p > capacity - 256 || p <= r.base.pos) continue;
        int64_t hist[2] = {r.base.hist_t2, r.base.hist_t1};
        cudaMemcpyAsync(r.d_ple_hist, hist, sizeof(hist), cudaMemcpyHostToDevice, r.stream);
        while (r.base.pos < p) r.prefill_m32_gpu_async(doc.data() + r.base.pos);
        cudaMemcpyAsync(r.base.d_X, r.d_X_m + 63 * 8192, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, r.stream);
        r.save_snapshot(r.snap_prefill, std::vector<int>(doc.begin(), doc.begin() + p));
        r.peak_pos_since_reset = p + 4;
        auto restore = [&] { require(r.try_restore_prefix(doc, cursor) == p, "restore"); };
        int trial[3] = {doc[p], 12345, 54321}, pred[3];
        require(r.verify_m5(trial, pred) == 1, "expected reject at first draft");
        auto first = readback(r, r.d_logits_m, kVocab);
        trial[1] = pred[0];
        trial[2] = 23456;
        restore();
        require(r.verify_m5(trial, pred) == 2, "expected reject at second draft");
        auto pair = readback(r, r.d_logits_m, 2 * kVocab);
        require(std::equal(first.begin(), first.end(), pair.begin()), "future draft changed logits");
        auto state = readback(r, r.base.d_gdn_S, 30 * 32 * 128 * 128);
        auto conv = readback(r, r.base.d_gdn_conv, 30 * 8192 * 4);
        auto ple = readback(r, r.base.d_ple_conv, 8192 * 10);
        auto hidden = readback(r, r.base.d_X, 8192);
        restore();
        // Same M=3 target, but force one committed row at a time.
        for (int m = 0; m < 2; ++m) {
            int single[3] = {trial[m], 54321, 77777};
            require(r.verify_m5(single, pred) == 1, "forced single-row commit");
            auto row = readback(r, r.d_logits_m, kVocab);
            require(std::equal(row.begin(), row.end(), pair.begin() + m * kVocab), "serial verify logits");
        }
        require(state == readback(r, r.base.d_gdn_S, state.size()), "GDN state");
        require(conv == readback(r, r.base.d_gdn_conv, conv.size()), "conv state");
        require(ple == readback(r, r.base.d_ple_conv, ple.size()), "PLE state");
        require(hidden == readback(r, r.base.d_X, hidden.size()), "hidden state");
        restore();
        int hits = 0;
        float worst = 0;
        for (int m = 0; m < 2; ++m) {
            int top = r.step_token(trial[m], true);
            auto row = readback(r, r.base.d_logits, kVocab);
            auto start = pair.begin() + m * kVocab;
            hits += top == std::max_element(start, start + kVocab) - start;
            for (int t = 0; t < kVocab; ++t) worst = std::max(worst, std::abs(row[t] - start[t]));
        }
        std::printf("ctx=%d M3 serial and suffix invariance PASS; independent M1 top1=%d/2 max_abs=%g\n",
                    p, hits, worst);
        std::fflush(stdout);
        restore();
    }
}
