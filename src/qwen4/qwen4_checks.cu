// Compile with the worker flags. Optional argument: SCORE teacher top-32 binary.
#include "qwen4_128k_kv.cuh"
#include "qwen4_prefill32.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

using namespace ember::qwen4;

static void check(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg); std::exit(1); }
}
static void gpu(cudaError_t result) { check(result == cudaSuccess, cudaGetErrorString(result)); }

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { gpu(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    void upload(const T* src, size_t n) { gpu(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
    void read(T* dst, size_t n) { gpu(cudaMemcpy(dst, p, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};

static void test_sampling(const char* path) {
    constexpr int rows = 3;
    Buffer<float> logits(rows * kVocab), tile(rows * kSampleTiles * 32), vals(rows * 32);
    Buffer<int> tile_ids(rows * kSampleTiles * 32), ids(rows * 32), last(kVocab), toks(rows);
    std::vector<float> full(rows * kVocab, -1000.f);
    // All 32 winners in one tile, full ties, and the last partial tile.
    for (int i = 0; i < 64; ++i) {
        full[i] = float(i);
        full[3 * kVocab - 1 - i] = float(64 - i);
    }
    logits.upload(full.data(), full.size());
    auto sample = [&](int n) {
        q4_top32_tiles<<<dim3(kSampleTiles, n), 256>>>(logits.p, tile.p, tile_ids.p);
        q4_top32_merge<<<n, 256>>>(tile.p, tile_ids.p, vals.p, ids.p);
        gpu(cudaGetLastError());
    };
    sample(rows);
    int got[rows * 32];
    ids.read(got, rows * 32);
    for (int i = 0; i < 32; ++i)
        check(got[i] == 63 - i && got[32 + i] == i && got[64 + i] == kVocab - 1 - i, "top32 collisions/ties");
    const int history[] = {63, 62, 61};
    toks.upload(history, 3);
    gpu(cudaMemset(last.p, 0xff, kVocab * sizeof(int)));
    q4_penalize<<<dim3((kVocab + 255) / 256, rows), 256>>>(logits.p, last.p, toks.p, 0, 1.f, 80.f);
    sample(rows);
    ids.read(got, rows * 32);
    check(got[0] == 62 && got[31] == 31, "penalties before top-k and no future drafts");
    std::mt19937 rng(52);
    std::vector<int> ref(kVocab);
    for (int test = 0; test < 8; ++test) {
        for (float& value : full)
            value = test & 1 ? float(int(rng() % 10000) - 5000) : std::normal_distribution<float>()(rng);
        logits.upload(full.data(), full.size());
        sample(rows);
        ids.read(got, rows * 32);
        for (int m = 0; m < rows; ++m) {
            const float* row = full.data() + m * kVocab;
            std::iota(ref.begin(), ref.end(), 0);
            std::partial_sort(ref.begin(), ref.begin() + 32, ref.end(), [&](int a, int b) {
                return row[a] == row[b] ? a < b : row[a] > row[b];
            });
            check(std::equal(ref.begin(), ref.begin() + 32, got + m * 32), "full-vocabulary top32");
        }
    }
    if (!path) return;

    struct Row { int id[32]; float logp[32]; };
    std::ifstream file(path, std::ios::binary);
    check(file.is_open(), "teacher file");
    Row batch[rows];
    int nrows = 0, lost_before = 0, lost_after = 0;
    while (file.read(reinterpret_cast<char*>(batch), sizeof(batch)) || file.gcount()) {
        check(file.gcount() % sizeof(Row) == 0, "truncated teacher row");
        int n = int(file.gcount() / sizeof(Row));
        std::fill(full.begin(), full.end(), -1000.f);
        for (int m = 0; m < n; ++m) for (int i = 0; i < 32; ++i) {
            int t = batch[m].id[i];
            check(t >= 0 && t < kVocab, "teacher ID");
            full[m * kVocab + t] = batch[m].logp[i];
        }
        logits.upload(full.data(), n * kVocab);
        sample(n);
        ids.read(got, n * 32);
        float v[rows * 32];
        vals.read(v, n * 32);
        for (int m = 0; m < n; ++m) {
            const auto& r = batch[m];
            for (int i = 0; i < 32; ++i) {
                int j = 32 * m + i;
                check(v[j] == r.logp[i] && v[j] == full[m * kVocab + got[j]], "teacher top32");
                check(std::find(got + m * 32, got + j, got[j]) == got + j, "duplicate ID");
            }
            bool seen[256] = {}, before = false, after = false;
            double total = 0, mass = 0;
            for (int i = 0; i < 20; ++i) total += std::exp(double(r.logp[i]));
            for (int i = 0; i < 20 && mass < .95 * total; ++i) {
                int b = (r.id[i] / 256) % 256;
                before |= seen[b];
                seen[b] = true;
                int* start = got + m * 32;
                after |= std::find(start, start + 20, r.id[i]) == start + 20;
                mass += std::exp(double(r.logp[i]));
            }
            ++nrows; lost_before += before; lost_after += after;
        }
    }
    check(nrows > 0, "empty teacher");
    std::printf("Teacher rows %d, lost nucleus candidate before=%d after=%d\n", nrows, lost_before, lost_after);
}

static void test_sparse() {
    constexpr int N = kMaxIdxBlocks;
    Buffer<float> scores(3 * N);
    Buffer<int> pos(1), sel(3 * kIdxTopBlocks);
    std::mt19937 rng(137);
    std::vector<float> host(3 * N);
    for (int i = 0; i < N; ++i) {
        host[i] = float(rng() % 4096) * 0.000001f;
        host[N + i] = float(rng() % 7);
        host[2 * N + i] = 0.f;
    }
    scores.upload(host.data(), host.size());
    for (int p : {5632, 8191, 65535, 131069}) {
        pos.upload(&p, 1);
        q4_qsa_idx_select_top_m_kernel<3><<<3, 256>>>(scores.p, sel.p, pos.p, N);
        std::vector<int> got(3 * kIdxTopBlocks);
        sel.read(got.data(), got.size());
        for (int m = 0; m < 3; ++m) {
            int count = (p + m + 1 - kLocalAttnLen + 3) / 4;
            std::vector<int> ref(count);
            std::iota(ref.begin(), ref.end(), 0);
            std::stable_sort(ref.begin() + 16, ref.end(), [&](int i, int j) {
                return host[m * N + i] > host[m * N + j];
            });
            ref.resize(kIdxTopBlocks);
            std::sort(ref.begin(), ref.end());
            auto begin = got.begin() + m * kIdxTopBlocks;
            std::sort(begin, begin + kIdxTopBlocks);
            check(std::equal(ref.begin(), ref.end(), begin), "sparse score ranking");
        }
    }
}

template<int M> static void test_router() {
    Buffer<float> logits(M * 256), weights(M * 8);
    Buffer<int> ids(M * 8), expert(kMaxMoeChunks), cnt(kMaxMoeChunks), flat(kMaxMoeChunks * 8), num(1);
    std::vector<float> x(M * 256);
    std::mt19937 rng(88);
    for (int mode : {0, 1, 2}) {
        for (int i = 0; i < M * 256; ++i)
            x[i] = mode == 0 ? 0.f : mode == 1 ? float(rng() % 50) : float((i + (i / 256) * 8) % 256) / 10;
        logits.upload(x.data(), x.size());
        if constexpr (M == 3)
            q4_router_topk_dedup_m_kernel<M><<<1, 96>>>(logits.p, ids.p, weights.p, expert.p, cnt.p, flat.p, num.p);
        else
            q4_router_topk_dedup_m64_kernel<<<1, 1024>>>(logits.p, ids.p, weights.p, expert.p, cnt.p, flat.p, num.p);
        int n, routes[M * 8], experts[kMaxMoeChunks], counts[kMaxMoeChunks], slots[kMaxMoeChunks * 8];
        num.read(&n, 1);
        check(n > 0 && n <= kMaxMoeChunks, "router count");
        constexpr int width = M == 3 ? 3 : 8;
        ids.read(routes, M * 8); expert.read(experts, n); cnt.read(counts, n); flat.read(slots, n * width);
        int seen[M * 8] = {};
        for (int i = 0; i < n; ++i) {
            check(counts[i] >= 1 && counts[i] <= width, "expert group");
            for (int j = 0; j < counts[i]; ++j) {
                int f = slots[i * width + j];
                check(f >= 0 && f < M * 8 && routes[f] == experts[i], "wrong expert");
                ++seen[f];
            }
        }
        for (int v : seen) check(v == 1, "missing or duplicate expert route");
    }
}

static void test_prefill() {
    constexpr int hot = 8192, p = hot + 4096, length = p + 64;
    constexpr int slots = kRouteGroups * kIdxTopBlocks * 4;
    constexpr int parts = 64 * 16 * kPrefillKvSplits;
    Buffer<uint32_t> archive(length * 64), ring(hot * 64), stage(slots * 64), stage_v(slots * 64);
    Buffer<half> scales(length * 16), staged_k(slots * 16), staged_v(slots * 16);
    Buffer<float> query(64 * 4096), partial(parts * 256), stats(parts * 2);
    Buffer<int> pos(1), valid(1), selected(slots / 4), tokens(slots);
    std::mt19937 rng(11);
    std::vector<uint32_t> kv(length * 64);
    std::generate(kv.begin(), kv.end(), [&] { return rng(); });
    archive.upload(kv.data(), kv.size());
    std::vector<half> sc(length * 16, __float2half(0.125f));
    scales.upload(sc.data(), sc.size());
    std::vector<float> q(64 * 4096);
    for (float& x : q) x = std::uniform_real_distribution<float>(-1, 1)(rng);
    query.upload(q.data(), q.size());
    std::vector<int> blocks(slots / 4);
    for (int i = 0; i < int(blocks.size()); ++i) blocks[i] = (i * 19) % 2641;
    selected.upload(blocks.data(), blocks.size());
    pos.upload(&p, 1);
    auto fill_ring = [&](int end) {
        for (int i = end - hot; i < end; ++i)
            std::copy_n(kv.begin() + i * 64, 64, kv.begin() + (i % hot) * 64);
        ring.upload(kv.data(), hot * 64);
    };
    fill_ring(p);
    q4_gather_sparse_kv_stage_kernel<64, hot, hot - 1><<<dim3(kIdxTopBlocks, 2, kRouteGroups), 128>>>(
        ring.p, scales.p, ring.p, scales.p, archive.p, scales.p, archive.p, scales.p, selected.p,
        stage.p, staged_k.p, stage_v.p, staged_v.p, tokens.p, pos.p);
    fill_ring(length);
    auto run = [&](bool staged, int rows) {
        valid.upload(&rows, 1);
        auto data = staged ? ring.p : archive.p;
        q4_qsa_attn_q4_tc_prefill64_kernel<hot, hot - 1><<<dim3(2 * kPrefillKvSplits, 8), 512>>>(
            query.p, data, scales.p, data, scales.p, stage.p, staged_k.p, stage_v.p, staged_v.p,
            staged ? tokens.p : nullptr, partial.p, stats.p, pos.p, selected.p, valid.p);
        size_t n = rows * 16 * kPrefillKvSplits;
        std::vector<float> out(n * 258);
        partial.read(out.data(), n * 256);
        stats.read(out.data() + n * 256, n * 2);
        return out;
    };
    auto full = run(false, 64);
    check(full == run(true, 64), "linear vs staged QSA");
    auto tail = run(false, 13);
    constexpr int n = 13 * 16 * kPrefillKvSplits;
    check(std::equal(tail.begin(), tail.begin() + n * 256, full.begin()) &&
          std::equal(tail.begin() + n * 256, tail.end(), full.begin() + parts * 256),
          "padded tail changed causal attention");
}

template<int Accepted> static void test_rollback() {
    constexpr int size = 32 * 128 * 128;
    std::mt19937 rng(100 + Accepted);
    auto fill = [&](Buffer<float>& buf, int n) {
        std::vector<float> h(n);
        for (float& v : h) v = std::uniform_real_distribution<float>(-.5f, .5f)(rng);
        buf.upload(h.data(), n);
    };
    Buffer<float> raw(3 * 8192), post(3 * 8192), qkv(3 * 8192), conv(4 * 8192), restored(4 * 8192);
    Buffer<float> state(size), replay(size), gl(96), beta(96), y(3 * 4096);
    Buffer<uint16_t> weights(4 * 8192);
    std::vector<uint16_t> w(4 * 8192, 0x3f00); // BF16 0.5
    weights.upload(w.data(), w.size());
    fill(state, size); fill(qkv, 3 * 8192); fill(conv, 4 * 8192); fill(gl, 96); fill(beta, 96);
    gpu(cudaMemcpy(replay.p, state.p, size * sizeof(float), cudaMemcpyDeviceToDevice));
    gpu(cudaMemcpy(restored.p, conv.p, 4 * 8192 * sizeof(float), cudaMemcpyDeviceToDevice));
    q4_gdn_conv1d_silu_m_kernel<3><<<32, 256>>>(conv.p, weights.p, qkv.p, raw.p, post.p);
    q4_gdn_conv_replay_all30_kernel<<<dim3(32, 1), 256>>>(restored.p, raw.p, 3, Accepted);
    q4_gdn_replay_all30_kernel<<<dim3(16, 32, 1), 128>>>(replay.p, post.p, gl.p, beta.p, 3, Accepted);
    q4_gdn_step_m_strided_kernel<Accepted><<<dim3(16, 32), 128>>>(state.p, qkv.p, gl.p, beta.p, y.p);
    std::vector<float> ref(size), got(size);
    state.read(ref.data(), size); replay.read(got.data(), size);
    check(ref == got, "GDN rejected suffix leaked into replay");
    raw.read(ref.data(), 3 * 8192); restored.read(got.data(), 4 * 8192);
    for (int i = 0; i < 8192; ++i) for (int j = 0; j < Accepted; ++j)
        check(got[4 * i + 4 - Accepted + j] == ref[j * 8192 + i], "conv replay rounding");
}

int main(int argc, char** argv) {
    test_prefill();
    test_rollback<1>();
    test_rollback<2>();
    test_router<3>();
    test_router<64>();
    test_sparse();
    test_sampling(argc > 1 ? argv[1] : nullptr);
    std::puts("Qwen4 GPU checks passed");
}
