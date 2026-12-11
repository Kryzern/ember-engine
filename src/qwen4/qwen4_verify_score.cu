// Build with the worker flags.
// Arguments: model directory and reference SCORE file. Stdin: "score_from ids...".
#define main ember_worker_main
#include "qwen4_worker.cu"
#undef main
#include <map>
#include <stdexcept>

using namespace ember::qwen4;

using Distribution = std::map<int, double>;
static Distribution nucleus(const float* logits, const int* ids) {
    double z = 0;
    for (int i = 0; i < 20; ++i) z += std::exp(double(logits[i] - logits[0]));
    double mass = 0;
    Distribution p;
    for (int i = 0; i < 20 && mass < .95 * z; ++i) {
        double w = std::exp(double(logits[i] - logits[0]));
        mass += w;
        p[ids[i]] = w;
    }
    for (auto& item : p) item.second /= mass;
    return p;
}

static double tv(const Distribution& a, const Distribution& b) {
    double overlap = 0;
    for (const auto& [id, p] : a) {
        auto it = b.find(id);
        if (it != b.end()) overlap += std::min(p, it->second);
    }
    return 1 - overlap;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    GraphedQwen4Runner r;
    std::ifstream teacher(argv[2], std::ios::binary);
    if (!teacher || !r.init(argv[1], 131072) || !r.has_mtp) return 1;
    int count = 0, correct = 0, lost = 0;
    double old_tv = 0, new_tv = 0, nll = 0;
    std::vector<float> logits(3 * kVocab);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        int first, token;
        input >> first;
        std::vector<int> seq;
        while (input >> token) seq.push_back(token);
        r.reset();
        size_t cursor = 0;
        int pos = 0;
        while (pos + 64 <= first) {
            r.prefill_m8(seq.data() + pos, cursor);
            pos += 64;
        }
        for (; pos + 1 < int(seq.size()); pos += 3) {
            int chunk[3] = {};
            int valid = std::min(3, int(seq.size()) - 1 - pos);
            std::copy_n(seq.data() + pos, valid, chunk);
            r.prefill_mver(chunk, nullptr, 0, cursor);
            r.queue_candidates(r.d_logits_m, valid, 20);
            cudaMemcpyAsync(logits.data(), r.d_logits_m, valid * kVocab * sizeof(float), cudaMemcpyDeviceToHost, r.stream);
            if (cudaStreamSynchronize(r.stream) != cudaSuccess) return 3;
            for (int m = 0; m < valid; ++m) {
                if (pos + m < first) continue;
                float* x = logits.data() + m * kVocab;
                int ids[32]; float lp[32];
                teacher.read(reinterpret_cast<char*>(ids), sizeof(ids));
                teacher.read(reinterpret_cast<char*>(lp), sizeof(lp));
                if (!teacher) throw std::runtime_error("teacher misalignment");
                auto ref = nucleus(lp, ids);
                auto exact = nucleus(r.h_top_val_pin + m * 32, r.h_top_idx_pin + m * 32);

                // Same logits and prefix on both sides. Reproduce the released
                // 256-CTA winner filter, then compare both distributions to teacher.
                int best[256];
                for (int b = 0; b < 256; ++b) best[b] = b * 256;
                float mx = r.h_top_val_pin[m * 32];
                double z = 0;
                for (int t = 0; t < kVocab; ++t) {
                    int& winner = best[(t / 256) % 256];
                    if (x[t] > x[winner]) winner = t;
                    z += std::exp(double(x[t] - mx));
                }
                std::partial_sort(best, best + 20, best + 256, [&](int a, int b) {
                    return x[a] == x[b] ? a < b : x[a] > x[b];
                });
                float old[20];
                for (int i = 0; i < 20; ++i) old[i] = x[best[i]];
                auto approx = nucleus(old, best);
                for (const auto& [id, p] : exact) {
                    if (!approx.count(id)) { ++lost; break; }
                }
                old_tv += tv(approx, ref);
                new_tv += tv(exact, ref);
                nll += std::log(z) + mx - x[seq[pos + m + 1]];
                correct += ids[0] == r.h_top_idx_pin[m * 32];
                ++count;
            }
        }
    }
    if (!count || teacher.peek() != EOF) return 4;
    std::printf("M3 n=%d old_missing=%d teacher_TV_old=%.7f teacher_TV_new=%.7f top1=%.6f PPL=%.6f\n",
                count, lost, old_tv / count, new_tv / count, double(correct) / count, std::exp(nll / count));
}
