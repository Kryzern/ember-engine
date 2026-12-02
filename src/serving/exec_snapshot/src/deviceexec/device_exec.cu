// E26 first-device-token executor: correctness-first Inkling2 decode vertical slice.
#include "device_exec.hpp"
#include "device_kernels.cuh"

#include "../../kernels/glue/ember_glue_cuda.cuh"
#include "../../kernels/gemv2/include/gemv2_moe32_repack.h"
#include "../model/ggml_types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ember::deviceexec {

namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("deviceexec: " + what);
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fail(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1) / a * a;
}

enum class alloc_category : uint8_t {
    weights = 0,
    kv_state,
    conv_state,
    state_control,
    activation,
    workspace,
    control_input,
};

} // namespace

uint64_t fnv1a64_bytes(const void* data, uint64_t len, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (uint64_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t fnv1a64_floats(const float* data, uint64_t count, uint64_t seed) {
    uint64_t h = seed;
    for (uint64_t i = 0; i < count; ++i) {
        uint32_t u;
        static_assert(sizeof(u) == sizeof(float));
        std::memcpy(&u, data + i, 4);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint8_t>(u >> (8*b));
            h *= 1099511628211ull;
        }
    }
    return h;
}

uint64_t checksum_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

struct gpu_engine::impl {
    struct dev_tensor {
        const gguf::tensor_info* info = nullptr;
        uint8_t* ptr = nullptr;
        uint64_t arena_offset = 0;
        uint64_t device_bytes = 0;
        bool planar_moe = false;
        bool q8_split = false;
    };

    struct kv_slot_state {
        bool swa = true;
        uint64_t capacity = 0;
        uint64_t element_offset = 0;
        uint64_t position_offset = 0;
    };

    impl(const inkling2::logical_model& m, const gguf::file& f, const gguf::source& s, options o)
        : model(m), file(f), src(s), opt(o) {
        validate_model();
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
        check_cuda(cudaEventCreateWithFlags(&ev_start, cudaEventDefault), "event create");
        check_cuda(cudaEventCreateWithFlags(&ev_stop, cudaEventDefault), "event create");
        allocate_fastpath_host();
        size_t free_b = 0, total_b = 0;
        check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        mem.free_bytes_before_weights = free_b;
        mem.total_bytes_device = total_b;
        load_weights();
        allocate_state();
        allocate_activations();
        prepare_loop_msg_concat();
        initialize_state();
        if (opt.use_graph) build_graph();
    }

    ~impl() {
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph_prefill_exec) cudaGraphExecDestroy(graph_prefill_exec);
        if (graph_prefill) cudaGraphDestroy(graph_prefill);
        if (graph) cudaGraphDestroy(graph);
        for (auto it = allocations.rbegin(); it != allocations.rend(); ++it) {
            cudaFree(*it);
        }
        if (weight_arena) cudaFree(weight_arena);
        if (host_token_embd) cudaFreeHost(host_token_embd);
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        if (h_pin) cudaFreeHost(h_pin);
        if (h_prefill_pin) cudaFreeHost(h_prefill_pin);
        if (stream) cudaStreamDestroy(stream);
    }

    // ---- E46 fast-path host state -------------------------------------------------
    // Pinned host memory for the low-latency token channel. h_pin is one page:
    //   offset 0    — token readback slot (device writes the argmax here after a step)
    //   offset 128  — upload staging for explicit feeds (separate cache line so the
    //                 readback DMA and the upload staging never share one)
    // h_prefill_pin is max_context uint32s of staging for pipelined prefill uploads.
    // The sentinel protocol: the host writes k_token_sentinel into the readback slot
    // before enqueueing a step; the in-stream D2H copy overwrites it with the token
    // id after the graph completes. Token ids are < n_vocab (201024), far below the
    // sentinel, so the flip is unambiguous. x86/PCIe DMA is cache-coherent, so a
    // volatile host poll observes the landing within microseconds — this replaces
    // cudaStreamSynchronize in the hot loop.
    static constexpr uint32_t k_token_sentinel = 0xffffffffu;
    uint32_t* h_pin = nullptr;
    uint32_t* h_prefill_pin = nullptr;
    uint32_t* h_token_slot = nullptr;   // h_pin
    uint32_t* h_upload_slot = nullptr;  // h_pin + 32
    uint32_t* d_prefill_stage = nullptr;
    fast_sync_mode fast_sync = fast_sync_mode::spin_poll;

    void allocate_fastpath_host() {
        check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_pin), 4096, cudaHostAllocDefault),
                   "cudaHostAlloc fast-path page");
        h_token_slot = h_pin;
        h_upload_slot = h_pin + 32;
        *h_token_slot = k_token_sentinel;
        check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&h_prefill_pin),
                                 static_cast<size_t>(opt.max_context) * sizeof(uint32_t),
                                 cudaHostAllocDefault),
                   "cudaHostAlloc prefill staging");
    }

    // Waits until the in-stream token readback is visible on the host. The readback copy
    // is ordered after ev_stop in-stream, so its completion implies the step's events
    // have complete timestamps.
    void wait_token_readback() {
        if (fast_sync == fast_sync_mode::stream_sync) {
            check_cuda(cudaStreamSynchronize(stream), "fast-path stream synchronize");
            return;
        }
        volatile uint32_t* slot = h_token_slot;
        const auto t0 = std::chrono::steady_clock::now();
        while (*slot == k_token_sentinel) {
            // time-checked fallback: a catastrophic async fault would otherwise spin
            // forever; after a few seconds synchronize (which surfaces the error or
            // completes the copy). Step time is ~8 ms, so this bound is enormous.
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
                check_cuda(cudaStreamSynchronize(stream), "fast-path fallback synchronize");
                if (*slot == k_token_sentinel) fail("fast-path token readback never landed");
                return;
            }
        }
    }

    void enqueue_fast_step() {
        *h_token_slot = k_token_sentinel;
        check_cuda(cudaEventRecord(ev_start, stream), "event start");
        if (graph_exec) {
            check_cuda(cudaGraphLaunch(graph_exec, stream), "graph launch");
        } else {
            encode_step_commands();
        }
        check_cuda(cudaEventRecord(ev_stop, stream), "event stop");
        check_cuda(cudaMemcpyAsync(h_token_slot, d_token, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream), "fast-path token readback");
    }

    fast_step_result finish_fast_step() {
        wait_token_readback();
        fast_step_result r;
        r.position = host_position;
        r.next_token = *h_token_slot;
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev_start, ev_stop), "event elapsed");
        r.device_ms = ms;
        ++host_position;
        return r;
    }

    fast_step_result step_fast(uint32_t token) {
        if (token >= model.hp.n_vocab_unpadded) fail("input token outside unpadded vocabulary");
        if (static_cast<uint64_t>(host_position) >= opt.max_context) fail("max_context exhausted by global fp32 KV slice");
        // pinned-source upload: truly asynchronous, host buffer reusable after the step syncs
        *h_upload_slot = token;
        check_cuda(cudaMemcpyAsync(d_token, h_upload_slot, sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream), "fast-path token upload");
        enqueue_fast_step();
        return finish_fast_step();
    }

    fast_step_result step_feedback() {
        if (static_cast<uint64_t>(host_position) >= opt.max_context) fail("max_context exhausted by global fp32 KV slice");
        // no upload: the input is the on-device argmax of the previous step, which in
        // greedy decode is exactly the token the validation path would upload.
        enqueue_fast_step();
        return finish_fast_step();
    }

    fast_step_result prefill_batch(const uint32_t* tokens, size_t n,
                                   std::vector<float>* per_step_device_ms,
                                   bool skip_dead_tail) {
        if (n == 0) fail("prefill_batch with zero tokens");
        if (static_cast<uint64_t>(host_position) + n > opt.max_context) {
            fail("max_context exhausted by global fp32 KV slice");
        }
        for (size_t i = 0; i < n; ++i) {
            if (tokens[i] >= model.hp.n_vocab_unpadded) fail("prefill token outside unpadded vocabulary");
        }
        std::memcpy(h_prefill_pin, tokens, n * sizeof(uint32_t));
        *h_token_slot = k_token_sentinel;
        check_cuda(cudaMemcpyAsync(d_prefill_stage, h_prefill_pin, n * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, stream), "prefill staging upload");

        // boundary events: evs[i] -> evs[i+1] brackets step i including its feed copy,
        // i.e. true per-step device occupancy in pipelined mode.
        std::vector<cudaEvent_t> evs;
        if (per_step_device_ms) {
            evs.resize(n + 1, nullptr);
            for (size_t i = 0; i <= n; ++i) {
                check_cuda(cudaEventCreateWithFlags(&evs[i], cudaEventDefault), "prefill event create");
            }
            check_cuda(cudaEventRecord(evs[0], stream), "prefill boundary event");
        }
        for (size_t i = 0; i < n; ++i) {
            check_cuda(cudaMemcpyAsync(d_token, d_prefill_stage + i, sizeof(uint32_t),
                                       cudaMemcpyDeviceToDevice, stream), "prefill feed copy");
            // Only the final prefill position's logits are observed (it produces the
            // generation seed). Every earlier position runs the tail-less prefill graph:
            // bitwise-identical state trajectory without the dead output-head traffic.
            const bool observed = (i + 1 == n) || !skip_dead_tail;
            if (graph_exec) {
                cudaGraphExec_t ge = observed ? graph_exec : graph_prefill_exec;
                check_cuda(cudaGraphLaunch(ge, stream), "graph launch");
            } else {
                encode_step_commands(observed);
            }
            if (per_step_device_ms) {
                check_cuda(cudaEventRecord(evs[i + 1], stream), "prefill boundary event");
            }
        }
        check_cuda(cudaMemcpyAsync(h_token_slot, d_token, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream), "prefill seed readback");
        wait_token_readback();

        fast_step_result r;
        r.position = host_position + static_cast<int64_t>(n) - 1;
        r.next_token = *h_token_slot;
        r.device_ms = 0.0;
        if (per_step_device_ms) {
            per_step_device_ms->resize(n);
            for (size_t i = 0; i < n; ++i) {
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, evs[i], evs[i + 1]), "prefill event elapsed");
                (*per_step_device_ms)[i] = ms;
                r.device_ms += ms;
                cudaEventDestroy(evs[i]);
            }
            cudaEventDestroy(evs[n]);
            r.device_ms /= static_cast<double>(n);
        }
        host_position += static_cast<int64_t>(n);
        return r;
    }

    const inkling2::logical_model& model;
    const gguf::file& file;
    const gguf::source& src;
    options opt;
    memory_report mem;

    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraph_t graph_prefill = nullptr;
    cudaGraphExec_t graph_prefill_exec = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    uint8_t* weight_arena = nullptr;
    uint64_t weight_arena_bytes = 0;
    void* host_token_embd = nullptr;
    std::unordered_map<std::string, dev_tensor> tensors;
    std::vector<void*> allocations;

    // Device control.
    int32_t* d_token = nullptr;
    int64_t* d_pos = nullptr;
    uint64_t* d_visit_sums = nullptr;

    // State.
    float* conv_state = nullptr;
    float* conv_update_scratch = nullptr;
    uint8_t* kv_k = nullptr;
    uint8_t* kv_v = nullptr;
    int64_t* kv_pos = nullptr;
    std::vector<kv_slot_state> slots;
    uint64_t conv_slot_stride = 0;
    uint64_t conv_total_floats = 0;
    uint64_t kv_total_values_each = 0;
    uint64_t kv_total_positions = 0;

    // Activations/workspaces.
    float *embed_raw=nullptr, *cur=nullptr, *prelude=nullptr, *bank_out=nullptr;
    float *inp_sa=nullptr, *ffn_inp=nullptr, *messages=nullptr, *mixed3=nullptr;
    float *msg_query_concat=nullptr;
    float *input0=nullptr, *input1=nullptr, *input2=nullptr;
    float *norm0=nullptr, *norm1=nullptr, *norm2=nullptr;
    float *ctrl_gate_in=nullptr, *ctrl_z=nullptr, *ctrl_gain=nullptr, *ctrl_forget=nullptr, *ctrl_out=nullptr;
    float *ctrl_x3=nullptr, *ctrl_m3=nullptr, *ctrl_z3=nullptr, *ctrl_gain3=nullptr, *ctrl_forget3=nullptr;
    uint8_t *q8_ctrl3=nullptr, *q8_ctrlz3=nullptr;
    float *q=nullptr, *kk=nullptr, *vv=nullptr, *rel=nullptr, *kdyn=nullptr, *vdyn=nullptr;
    float *kconv=nullptr, *vconv=nullptr, *qc=nullptr, *kc=nullptr, *vc=nullptr, *rc=nullptr;
    float *sinks=nullptr, *bias_table=nullptr, *attn=nullptr, *gate=nullptr, *gated=nullptr;
    float *attn_proj=nullptr, *attn_post=nullptr;
    float *ffn_mixed=nullptr, *ffn_x=nullptr, *normed=nullptr, *router_logits=nullptr;
    float *expert_gateup=nullptr, *expert_act=nullptr, *expert_cols=nullptr, *ffn_out=nullptr, *ffn_post=nullptr;
    float *mixed_out=nullptr, *hidden=nullptr, *padded_logits=nullptr, *logits=nullptr;
    float *dec_taps4=nullptr; // [hybrid] 4 x E hidden taps per decode step (visits 5/23/41 + final hidden) for the drafter
    float *blocks=nullptr, *prelude_blocks=nullptr, *bank=nullptr;
    float *scores=nullptr;
    int32_t* router_ids=nullptr;
    float* router_weights=nullptr;
    uint32_t* router_done=nullptr;
    uint8_t *q8_in0=nullptr, *q8_in1=nullptr, *q8_in2=nullptr, *q8_gated=nullptr;
    uint8_t *q8_normed=nullptr, *q8_expert_act=nullptr, *q8_ctrl=nullptr, *q8_ctrl_z=nullptr, *q8_hidden=nullptr;

    static constexpr uint32_t max_blocks = 7;
    uint64_t max_q8_bytes = 0;
    uint64_t q8_scratch_limit = 0;
    uint64_t bias_cols_max = 0;
    int64_t host_position = 0;

    uint64_t run_weight_reads = 0;
    uint64_t run_weight_bytes = 0;

    int64_t E() const { return model.hp.n_embd; }
    int64_t H() const { return model.hp.n_head; }
    int64_t KH() const { return model.hp.n_head_kv; }
    int64_t D() const { return model.hp.n_embd_head_k; }
    int64_t R() const { return model.hp.n_rel; }
    int64_t C() const { return model.hp.n_conv; }
    int64_t X() const { return model.hp.n_expert; }
    int64_t XU() const { return model.hp.n_expert_used; }
    int64_t FE() const { return model.hp.n_ff_exp; }
    int64_t qrows() const { return D()*H(); }
    int64_t kvrows() const { return D()*KH(); }
    int64_t rrows() const { return R()*H(); }

    void validate_model() {
        if (model.visits.empty() || model.visits.size() != model.hp.cache_slots()) fail("logical model visit/cache count mismatch");
        if (E() <= 0 || (E() % 32) != 0) fail("embedding width is not q8-compatible");
        if ((2*E() % 32) != 0 || (model.hp.loop_gate_rank % 32) != 0) fail("controller widths are not q8-compatible");
        if (qrows() <= 0 || kvrows() <= 0 || rrows() <= 0) fail("bad attention geometry");
        if (X() <= 0 || XU() <= 0 || XU() > 16 || FE() <= 0) fail("bad MoE geometry");
        if (opt.max_context == 0) fail("max_context must be nonzero");
        if (model.hp.n_swa == 0) fail("zero SWA window");
    }

    void* alloc_bytes(uint64_t bytes, alloc_category category) {
        if (bytes == 0) fail("zero-size device allocation");
        void* p = nullptr;
        cudaError_t err = cudaMalloc(&p, static_cast<size_t>(bytes));
        if (err != cudaSuccess) {
            std::ostringstream ss;
            ss << "cudaMalloc(" << bytes << ") failed: " << cudaGetErrorString(err);
            fail(ss.str());
        }
        allocations.push_back(p);
        switch (category) {
            case alloc_category::kv_state: mem.kv_bytes += bytes; break;
            case alloc_category::conv_state: mem.conv_bytes += bytes; break;
            case alloc_category::activation: mem.activation_bytes += bytes; break;
            case alloc_category::workspace: mem.workspace_bytes += bytes; break;
            case alloc_category::state_control: mem.kv_position_bytes += bytes; break;
            default: mem.workspace_bytes += bytes; break;
        }
        mem.total_device_bytes += bytes;
        return p;
    }

    float* alloc_floats(uint64_t n, alloc_category category = alloc_category::activation) {
        return static_cast<float*>(alloc_bytes(n * 4, category));
    }

    uint64_t row_count(const gguf::tensor_info& t) const {
        return t.ne[1] * t.ne[2] * t.ne[3];
    }

    // Source-format row bytes. This is also the exact logical weight-traffic
    // accounting unit; planar MoE padding is resident layout only and is not
    // counted as useful weight traffic.
    uint64_t row_bytes(const gguf::tensor_info& t) const {
        const uint64_t rows = row_count(t);
        if (!rows || t.payload_bytes % rows) fail("bad row geometry for " + t.name);
        return t.payload_bytes / rows;
    }

    bool planar_moe_tensor(const gguf::tensor_info& t) const {
        return t.type == static_cast<uint32_t>(ggml_type::iq3_s) ||
               t.type == static_cast<uint32_t>(ggml_type::iq4_nl) ||
               t.type == static_cast<uint32_t>(ggml_type::mxfp4);
    }

    // Dense q8 GEMV rows are repacked at load time into a values-preserving
    // split layout: all int8 quant bytes first, then all fp16 scales. The row
    // byte count is unchanged. token_embd is excluded because its row reader
    // consumes GGUF-native q8 blocks directly. Small unaligned rows remain
    // native so no hidden padding traffic is introduced.
    bool split_q8_tensor(const gguf::tensor_info& t) const {
        return t.type == static_cast<uint32_t>(ggml_type::q8_0) &&
               t.name != "token_embd.weight" && (row_bytes(t) % 16) == 0;
    }

    uint64_t planar_row_stride(const gguf::tensor_info& t) const {
        return align_up(row_bytes(t), 16);
    }

    uint64_t device_payload_bytes(const gguf::tensor_info& t) const {
        if (!planar_moe_tensor(t)) return t.payload_bytes;
        return row_count(t) * planar_row_stride(t);
    }

    uint64_t device_row_bytes(const dev_tensor& dt) const {
        const uint64_t rows = row_count(*dt.info);
        if (!rows || dt.device_bytes % rows) fail("bad device row geometry for " + dt.info->name);
        return dt.device_bytes / rows;
    }

    void load_planar_moe_tensor(const gguf::tensor_info& t, uint8_t* dst, uint64_t row_stride) {
        const int64_t K = static_cast<int64_t>(t.ne[0]);
        const uint64_t rows = row_count(t);
        const uint64_t source_rb = row_bytes(t);
        constexpr uint64_t rows_per_chunk = 16384;
        std::vector<uint8_t> source_rows;
        for (uint64_t row0 = 0; row0 < rows; row0 += rows_per_chunk) {
            const uint64_t nr = std::min(rows_per_chunk, rows - row0);
            source_rows.resize(static_cast<size_t>(nr * source_rb));
            if (!src.read(t.payload_offset + row0*source_rb, source_rows.data(), nr*source_rb)) {
                fail("failed reading MoE weight rows for " + t.name);
            }
            std::vector<uint8_t> planar;
            if (t.type == static_cast<uint32_t>(ggml_type::iq3_s)) {
                planar = gemv2::repack_iq3s_planar_rows(source_rows, static_cast<int64_t>(nr), K,
                                                        static_cast<int64_t>(row_stride));
            } else if (t.type == static_cast<uint32_t>(ggml_type::mxfp4)) {
                planar = gemv2::repack_mxfp4_planar_linear_rows(source_rows, static_cast<int64_t>(nr), K,
                                                                static_cast<int64_t>(row_stride));
            } else {
                planar = gemv2::repack_iq4nl_planar_linear_rows(source_rows, static_cast<int64_t>(nr), K,
                                                                static_cast<int64_t>(row_stride));
            }
            check_cuda(cudaMemcpy(dst + row0*row_stride, planar.data(), planar.size(), cudaMemcpyHostToDevice),
                       "cudaMemcpy planar MoE rows H2D");
        }
    }

    void load_split_q8_tensor(const gguf::tensor_info& t, uint8_t* dst) {
        const int64_t K = static_cast<int64_t>(t.ne[0]);
        const uint64_t rows = row_count(t);
        const uint64_t rb = row_bytes(t);
        const uint64_t units = static_cast<uint64_t>(K/32);
        if (K <= 0 || (K % 32) != 0 || rb != units*34) fail("bad q8 row geometry for " + t.name);
        constexpr uint64_t rows_per_chunk = 16384;
        std::vector<uint8_t> source_rows;
        std::vector<uint8_t> split_rows;
        for (uint64_t row0 = 0; row0 < rows; row0 += rows_per_chunk) {
            const uint64_t nr = std::min(rows_per_chunk, rows - row0);
            source_rows.resize(static_cast<size_t>(nr * rb));
            split_rows.resize(static_cast<size_t>(nr * rb));
            if (!src.read(t.payload_offset + row0*rb, source_rows.data(), nr*rb)) {
                fail("failed reading q8 weight rows for " + t.name);
            }
            for (uint64_t r = 0; r < nr; ++r) {
                const uint8_t* srow = source_rows.data() + r*rb;
                uint8_t* drow = split_rows.data() + r*rb;
                for (uint64_t u = 0; u < units; ++u) {
                    std::memcpy(drow + u*32, srow + u*34 + 2, 32);
                    std::memcpy(drow + static_cast<uint64_t>(K) + u*2, srow + u*34, 2);
                }
            }
            check_cuda(cudaMemcpy(dst + row0*rb, split_rows.data(), split_rows.size(), cudaMemcpyHostToDevice),
                       "cudaMemcpy split q8 rows H2D");
        }
    }

    void load_weights() {
        uint64_t total = 0;
        for (const gguf::tensor_info& t : file.tensors) {
            dev_tensor dt;
            dt.info = &t;
            dt.device_bytes = device_payload_bytes(t);
            dt.planar_moe = planar_moe_tensor(t);
            dt.q8_split = split_q8_tensor(t);
            if (t.name == "token_embd.weight") {
                dt.arena_offset = 0;
                tensors[t.name] = dt;
                continue;
            }
            total = align_up(total, 256);
            dt.arena_offset = total;
            tensors[t.name] = dt;
            total += dt.device_bytes;
        }
        weight_arena_bytes = align_up(total, 256);
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&weight_arena), static_cast<size_t>(weight_arena_bytes)),
                   "cudaMalloc weight arena");
        mem.weight_bytes = weight_arena_bytes;
        mem.total_device_bytes += weight_arena_bytes;

        constexpr uint64_t chunk_bytes = 64ull * 1024 * 1024;
        void* staging = nullptr;
        cudaError_t herr = cudaHostAlloc(&staging, static_cast<size_t>(chunk_bytes), cudaHostAllocDefault);
        std::vector<uint8_t> fallback;
        if (herr != cudaSuccess) fallback.resize(static_cast<size_t>(chunk_bytes));
        uint8_t* stage = staging ? static_cast<uint8_t*>(staging) : fallback.data();

        uint64_t copied = 0;
        uint64_t next_report = 1024ull*1024*1024;
        for (const gguf::tensor_info& t : file.tensors) {
            dev_tensor& dt = tensors.at(t.name);
            if (t.name == "token_embd.weight") {
                // Zero-copy pinned host RAM (~469 MiB VRAM saved; 1-row lookup takes ~40ns over PCIe).
                check_cuda(cudaHostAlloc(&host_token_embd, static_cast<size_t>(t.payload_bytes), cudaHostAllocMapped),
                           "cudaHostAlloc mapped token_embd");
                if (!src.read(t.payload_offset, host_token_embd, t.payload_bytes)) {
                    fail("failed reading token_embd.weight into pinned host RAM");
                }
                void* dev_ptr = nullptr;
                check_cuda(cudaHostGetDevicePointer(&dev_ptr, host_token_embd, 0), "cudaHostGetDevicePointer token_embd");
                dt.ptr = static_cast<uint8_t*>(dev_ptr);
                copied += t.payload_bytes;
                continue;
            }
            uint8_t* dst = weight_arena + dt.arena_offset;
            if (dt.planar_moe) {
                load_planar_moe_tensor(t, dst, device_row_bytes(dt));
            } else if (dt.q8_split) {
                load_split_q8_tensor(t, dst);
            } else {
                uint64_t done = 0;
                while (done < t.payload_bytes) {
                    const uint64_t n = std::min(chunk_bytes, t.payload_bytes - done);
                    if (!src.read(t.payload_offset + done, stage, n)) fail("failed reading weight payload for " + t.name);
                    check_cuda(cudaMemcpy(dst + done, stage, static_cast<size_t>(n), cudaMemcpyHostToDevice),
                               "cudaMemcpy weights H2D");
                    done += n;
                }
            }
            dt.ptr = dst;
            copied += t.payload_bytes;
            if (opt.verbose_loading && copied >= next_report) {
                std::fprintf(stderr, "deviceexec: loaded %.2f / %.2f GiB of weights\n",
                             static_cast<double>(copied) / double(1ull<<30),
                             static_cast<double>(total) / double(1ull<<30));
                next_report += 1024ull*1024*1024;
            }
        }
        if (staging) cudaFreeHost(staging);
    }

    const dev_tensor& tensor(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) fail("missing tensor " + name);
        return it->second;
    }

    float* tf32(const std::string& name, uint64_t expected_elements) {
        const dev_tensor& dt = tensor(name);
        if (dt.info->type != static_cast<uint32_t>(ggml_type::f32)) {
            fail("tensor " + name + " is not f32; first slice does not implement unquantized type " +
                 std::to_string(dt.info->type));
        }
        if (dt.info->elements() != expected_elements) {
            fail("element count mismatch for " + name);
        }
        return reinterpret_cast<float*>(dt.ptr);
    }

    uint8_t* tbytes(const std::string& name) {
        return tensor(name).ptr;
    }

    // One-time load-time concatenation of the static loop_msg_query fp32
    // weights into a contiguous [layer][slot][e] buffer, enabling the batched
    // pass-start message mix. Values are copied byte-for-byte; no arithmetic.
    void prepare_loop_msg_concat() {
        const int64_t e = E();
        for (uint32_t ip = model.hp.loop_start; ip < model.hp.loop_end; ++ip) {
            const std::string qname = "blk." + std::to_string(ip) + ".loop_msg_query.weight";
            const float* qsrc = tf32(qname, static_cast<uint64_t>(e*4));
            float* dst = msg_query_concat + static_cast<uint64_t>(ip - model.hp.loop_start)*4*e;
            check_cuda(cudaMemcpy(dst, qsrc, static_cast<size_t>(4*e)*sizeof(float), cudaMemcpyDeviceToDevice),
                       "loop msg query concat copy");
        }
    }

    void allocate_state() {
        const uint64_t nslots = model.hp.cache_slots();
        slots.assign(nslots, {});
        conv_slot_stride = static_cast<uint64_t>(model.hp.conv_channels()) * (C() - 1);
        conv_total_floats = conv_slot_stride * nslots;
        conv_state = alloc_floats(conv_total_floats, alloc_category::conv_state);
        conv_update_scratch = alloc_floats(conv_slot_stride, alloc_category::workspace);

        uint64_t elem_offset = 0;
        uint64_t pos_offset = 0;
        for (const inkling2::visit& v : model.visits) {
            kv_slot_state& s = slots[v.cache_slot];
            if (s.capacity != 0) fail("duplicate cache slot");
            s.swa = v.attention == inkling2::attn_kind::swa;
            s.capacity = s.swa ? ember_swa_ring_capacity(model.hp.n_swa, opt.max_context) : opt.max_context;
            s.element_offset = elem_offset;
            s.position_offset = pos_offset;
            const uint64_t row_bytes = (!s.swa && D() == 128) ? (static_cast<uint64_t>(KH()) * 72ull) : static_cast<uint64_t>(kvrows());
            elem_offset += s.capacity * row_bytes;
            pos_offset += s.capacity;
        }
        kv_total_values_each = elem_offset;
        kv_total_positions = pos_offset;
        kv_k = static_cast<uint8_t*>(alloc_bytes(kv_total_values_each * sizeof(uint8_t), alloc_category::kv_state));
        kv_v = static_cast<uint8_t*>(alloc_bytes(kv_total_values_each * sizeof(uint8_t), alloc_category::kv_state));
        kv_pos = static_cast<int64_t*>(alloc_bytes(kv_total_positions * sizeof(int64_t), alloc_category::state_control));
    }

    void allocate_activations() {
        const uint64_t e = E();
        max_q8_bytes = static_cast<uint64_t>((2*E())/32) * 36;
        // q8 scratch is allocated uniformly at the largest quantized row size so
        // batched quantize launches over contiguous inputs can write contiguously.
        q8_scratch_limit = static_cast<uint64_t>((2*E()/32) * 36) + 256;
        const uint64_t in123_bytes = 3 * static_cast<uint64_t>((E()/32) * 36);
        if (in123_bytes > q8_scratch_limit) q8_scratch_limit = in123_bytes + 256;
        bias_cols_max = static_cast<uint64_t>(std::max(model.hp.n_swa, model.hp.n_rel_extent)) + 1;

        auto af = [&](uint64_t n) { return alloc_floats(n); };
        embed_raw=af(e); cur=af(e); prelude=af(e); bank_out=af(e);
        inp_sa=af(e); ffn_inp=af(e);
        // E48: pass-start loop-message mixes only depend on the fixed bank
        // snapshot, never on the running chain, so all loop layers' messages
        // are computed in one batched launch per pass instead of one launch
        // per layer visit. Query/output layouts are contiguous per query, so
        // the per-query arithmetic (and therefore every logits bit) is the
        // same as the per-layer launches; only scheduling changes.
        const uint64_t n_loop_layers = static_cast<uint64_t>(model.hp.loop_end - model.hp.loop_start);
        messages=af(4*e*n_loop_layers); msg_query_concat=af(4*e*n_loop_layers);
        mixed3=af(3*e);
        // input/norm triples are contiguous so multi-column rms and batched
        // quantize can cover all three in one launch.
        input0=af(3*e); input1=input0+e; input2=input0+2*e;
        norm0=af(3*e); norm1=norm0+e; norm2=norm0+2*e;
        ctrl_gate_in=af(2*e); ctrl_z=af(model.hp.loop_gate_rank); ctrl_gain=af(e); ctrl_forget=af(e); ctrl_out=af(e);
        ctrl_x3=af(3*e); ctrl_m3=af(3*e); ctrl_z3=af(3*model.hp.loop_gate_rank); ctrl_gain3=af(3*e); ctrl_forget3=af(3*e);
        q=af(qrows()); kk=af(kvrows()); vv=af(kvrows()); rel=af(rrows());
        kdyn=af(C()*KH()); vdyn=af(C()*KH());
        kconv=af(kvrows()); vconv=af(kvrows()); qc=af(qrows()); kc=af(kvrows()); vc=af(kvrows()); rc=af(rrows());
        sinks=af(H()); bias_table=af(bias_cols_max*H()); attn=af(qrows()); gate=af(qrows()); gated=af(qrows());
        attn_proj=af(e); attn_post=af(e);
        ffn_mixed=af(e); ffn_x=af(e); normed=af(e); router_logits=af(X());
        expert_gateup=af(2*FE()*XU()); expert_act=af(FE()*XU()); expert_cols=af(e*XU());
        ffn_out=af(e); ffn_post=af(e);
        mixed_out=af(e); hidden=af(e); padded_logits=af(model.hp.n_vocab_padded); logits=af(model.hp.n_vocab_unpadded);
        dec_taps4=af(4*e);
        blocks=af(max_blocks*e); prelude_blocks=af(max_blocks*e); bank=af(max_blocks*e);

        const uint64_t scores_min = static_cast<uint64_t>(H()) * 32 * 132;
        scores = alloc_floats(std::max<uint64_t>(static_cast<uint64_t>(H()) * opt.max_context, scores_min),
                              alloc_category::workspace);
        router_ids = static_cast<int32_t*>(alloc_bytes(XU()*sizeof(int32_t), alloc_category::workspace));
        router_weights = alloc_floats(XU(), alloc_category::workspace);
        router_done = static_cast<uint32_t*>(alloc_bytes(sizeof(uint32_t), alloc_category::workspace));
        d_token = static_cast<int32_t*>(alloc_bytes(sizeof(int32_t), alloc_category::control_input));
        // E46 pipelined-prefill staging: one device token id per position, uploaded in a
        // single copy per batch and consumed by in-stream 4-byte device-to-device feeds.
        d_prefill_stage = static_cast<uint32_t*>(alloc_bytes(opt.max_context * sizeof(uint32_t),
                                                             alloc_category::workspace));
        d_pos = static_cast<int64_t*>(alloc_bytes(sizeof(int64_t), alloc_category::control_input));
        d_visit_sums = static_cast<uint64_t*>(alloc_bytes(model.visits.size()*sizeof(uint64_t), alloc_category::workspace));

        auto aq = [&](uint64_t bytes) { return static_cast<uint8_t*>(alloc_bytes(bytes, alloc_category::workspace)); };
        q8_in0=aq(q8_scratch_limit); q8_in1=q8_in0+max_q8_bytes/2; q8_in2=q8_in0+max_q8_bytes;
        q8_gated=aq(q8_scratch_limit);
        q8_normed=aq(q8_scratch_limit); q8_expert_act=aq(static_cast<uint64_t>(XU())*(FE()/32)*36); q8_ctrl=aq(q8_scratch_limit);
        q8_ctrl_z=aq(q8_scratch_limit); q8_hidden=aq(q8_scratch_limit);
        q8_ctrl3=aq(q8_scratch_limit); q8_ctrlz3=aq(q8_scratch_limit);
    }

    void initialize_state() {
        check_cuda(cudaMemsetAsync(conv_state, 0, conv_total_floats*4, stream), "memset conv");
        check_cuda(cudaMemsetAsync(kv_pos, 0xff, kv_total_positions*sizeof(int64_t), stream), "memset kv positions");
        check_cuda(cudaMemsetAsync(d_pos, 0, sizeof(int64_t), stream), "memset pos");
        check_cuda(cudaMemsetAsync(d_token, 0, sizeof(int32_t), stream), "memset token");
        check_cuda(cudaMemsetAsync(router_done, 0, sizeof(uint32_t), stream), "memset router completion");
        check_cuda(cudaStreamSynchronize(stream), "initial state synchronize");
    }

    void account_rows(const std::string& name, uint64_t row_start, uint64_t rows) {
        const dev_tensor& dt = tensor(name);
        const uint64_t rb = row_bytes(*dt.info);
        if (row_start > row_count(*dt.info) || rows > row_count(*dt.info) - row_start) {
            fail("weight row slice outside " + name);
        }
        run_weight_reads += 1;
        run_weight_bytes += rows * rb;
    }

    void account_full(const std::string& name) {
        const dev_tensor& dt = tensor(name);
        account_rows(name, 0, row_count(*dt.info));
    }

    void copyv(const float* srcp, float* dstp, int64_t n) {
        if (n <= 0) return;
        check_cuda(kernels::copy_f32(srcp, dstp, n, stream), "copy_f32 launch");
    }

    void quantize(const float* x, int64_t n, uint8_t* out) {
        // output capacity is static model geometry: every target buffer is allocated
        // at q8_scratch_limit or at the exact expert-activation size validated below.
        if (n % 32) fail("q8 activation length is not a multiple of 32");
        if (static_cast<uint64_t>((n/32)*36) > q8_scratch_limit &&
            out != q8_expert_act) fail("q8 activation scratch overflow");
        check_cuda(kernels::quantize_q8_1(x, n, out, stream), "quantize_q8_1 launch");
    }

    void gemv_q8_pre(const std::string& name, const uint8_t* aq8, int64_t in, int64_t out, float* y) {
        const dev_tensor& dt = tensor(name);
        if (static_cast<int64_t>(dt.info->ne[0]) != in) fail("dense matvec input mismatch for " + name);
        const uint64_t rb = row_bytes(*dt.info);
        if (dt.info->type == static_cast<uint32_t>(ggml_type::q6_k)) {
            check_cuda(kernels::gemv_q6_k(dt.ptr, static_cast<int64_t>(rb), aq8, in, out, y, stream),
                       "q6_k gemv launch");
            account_rows(name, 0, static_cast<uint64_t>(out));
            return;
        }
        if (dt.info->type != static_cast<uint32_t>(ggml_type::q8_0)) fail(name + " is not q8_0 or q6_k");
        if ((out % 8) != 0) fail("q8 matvec rows not a multiple of 8 for " + name);
        kernels::q8fuse_host_seg seg{dt.ptr, aq8, y, static_cast<int>(out)};
        check_cuda(kernels::gemv_q8_0_fused(&seg, 1, static_cast<int64_t>(rb), in, dt.q8_split, stream),
                   "q8 gemv launch");
        account_rows(name, 0, static_cast<uint64_t>(out));
    }

    void matvec_q8(const std::string& name, const float* x, int64_t in, int64_t out, float* y, uint8_t* aq8) {
        quantize(x, in, aq8);
        gemv_q8_pre(name, aq8, in, out, y);
    }

    void matvec_f32(const std::string& name, const float* x, int64_t in, int64_t out, float* y) {
        const dev_tensor& dt = tensor(name);
        if (dt.info->type != static_cast<uint32_t>(ggml_type::f32)) fail(name + " is not f32");
        if (static_cast<int64_t>(dt.info->ne[0]) != in) fail("f32 matvec input mismatch for " + name);
        check_cuda(kernels::f32_matvec(reinterpret_cast<const float*>(dt.ptr), x, y, in, out, stream),
                   "f32 matvec launch");
        account_rows(name, 0, static_cast<uint64_t>(out));
    }

    void rms(const float* x, const float* weight, float* out, int64_t n, float eps) {
        check_cuda(ops::cuda::rms_norm_columns(x, weight, out, n, 1, eps, stream), "rms norm launch");
    }

    void mix_states(const float* state_base, int64_t nblocks, const float* curp,
                    const float* query, float* out, int64_t n_queries) {
        if (nblocks < 0 || nblocks >= static_cast<int64_t>(max_blocks)) fail("too many residual blocks for mix");
        const float* ptrs[ops::cuda::max_mix_states] = {};
        for (int64_t s = 0; s < nblocks; ++s) {
            const int64_t block_index = nblocks - 1 - s;
            ptrs[s] = state_base + block_index * E();
        }
        ptrs[nblocks] = curp;
        check_cuda(kernels::mix_depth_sliced(ptrs, static_cast<int>(nblocks + 1), query, out,
                                             E(), n_queries, 1, stream), "mix_depth launch");
    }

    void conv_region(const float* x, float* out, uint32_t cache_slot, int64_t channel_offset,
                     const std::string& weight_name, const float* dynamic, int64_t heads, int64_t channels,
                     const float* residual = nullptr, float* residual_out = nullptr) {
        const dev_tensor& dt = tensor(weight_name);
        if (dt.info->type != static_cast<uint32_t>(ggml_type::f32)) fail(weight_name + " conv weight is not f32");
        float* past = conv_state + cache_slot*conv_slot_stride + channel_offset*(C()-1);
        check_cuda(kernels::conv_state_fused(x, past, reinterpret_cast<const float*>(dt.ptr), dynamic,
                                             heads, out, residual, residual_out, channels, C(), stream),
                   "fused conv state launch");
        account_full(weight_name);
    }

    void controller_branch(float* x, const float* message, const std::string& down_name,
                           const std::string& gain_name, const std::string& forget_name) {
        const int64_t e = E();
        const int64_t rank = model.hp.loop_gate_rank;
        check_cuda(kernels::rms_norm_dual_quantize_pairs(x, message, e, 1, 1e-6f, q8_ctrl, stream),
                   "fused single controller rms+quantize launch");
        gemv_q8_pre(down_name, q8_ctrl, 2*e, rank, ctrl_z);
        quantize(ctrl_z, rank, q8_ctrl_z);
        {
            // gain and forget share the quantized controller state and input width,
            // so they execute as one fused two-segment launch.
            const dev_tensor& gdt = tensor(gain_name);
            const dev_tensor& fdt = tensor(forget_name);
            if (gdt.info->type != static_cast<uint32_t>(ggml_type::q8_0) ||
                fdt.info->type != static_cast<uint32_t>(ggml_type::q8_0)) fail("controller gates are not q8_0");
            if (static_cast<int64_t>(gdt.info->ne[0]) != rank || static_cast<int64_t>(fdt.info->ne[0]) != rank)
                fail("controller gate input mismatch");
            kernels::q8fuse_host_seg gate_segs[2] = {
                kernels::q8fuse_host_seg{gdt.ptr, q8_ctrl_z, ctrl_gain, static_cast<int>(e)},
                kernels::q8fuse_host_seg{fdt.ptr, q8_ctrl_z, ctrl_forget, static_cast<int>(e)},
            };
            check_cuda(kernels::gemv_q8_0_fused(gate_segs, 2, static_cast<int64_t>(row_bytes(*gdt.info)),
                                                rank, gdt.q8_split, stream), "fused controller gate launch");
            account_rows(gain_name, 0, static_cast<uint64_t>(e));
            account_rows(forget_name, 0, static_cast<uint64_t>(e));
        }
        check_cuda(kernels::control_apply(x, message, ctrl_gain, ctrl_forget, x, e, stream),
                   "controller apply launch");
    }

    // Batched controller for the three q/k/v attention branches. The branches are
    // independent, so their rms/quantize/gemv/apply work is issued as batched or
    // multi-segment launches. Every per-element and per-row operation is identical
    // to three sequential controller_branch calls, so results are bitwise identical.
    void controller_branches3(float* inputs3, const float* messages3, const std::string& base) {
        const int64_t e = E();
        const int64_t rank = model.hp.loop_gate_rank;
        const float eps = 1e-6f;
        static const char* names[3] = {"q", "k", "v"};

        check_cuda(kernels::rms_norm_dual_quantize_pairs(inputs3, messages3, e, 3, eps,
                                                         q8_ctrl3, stream),
                   "fused controller rms+quantize launch");

        const int64_t act2e = (2*e/32) * 36;
        const int64_t actz = (rank/32) * 36;
        kernels::q8fuse_host_seg down_segs[3];
        kernels::q8fuse_host_seg gate_segs[6];
        for (int j = 0; j < 3; ++j) {
            const std::string down_name = base + "loop_" + names[j] + "_ctrl_down.weight";
            const std::string gain_name = base + "loop_" + names[j] + "_ctrl_gain.weight";
            const std::string forget_name = base + "loop_" + names[j] + "_ctrl_forget.weight";
            const dev_tensor& ddt = tensor(down_name);
            const dev_tensor& gdt = tensor(gain_name);
            const dev_tensor& fdt = tensor(forget_name);
            if (ddt.info->type != static_cast<uint32_t>(ggml_type::q8_0) ||
                gdt.info->type != static_cast<uint32_t>(ggml_type::q8_0) ||
                fdt.info->type != static_cast<uint32_t>(ggml_type::q8_0)) fail("controller weights are not q8_0");
            if (static_cast<int64_t>(ddt.info->ne[0]) != 2*e) fail("controller down input mismatch");
            if (static_cast<int64_t>(gdt.info->ne[0]) != rank || static_cast<int64_t>(fdt.info->ne[0]) != rank)
                fail("controller gate input mismatch");
            down_segs[j] = kernels::q8fuse_host_seg{ddt.ptr, q8_ctrl3 + j*act2e, ctrl_z3 + j*rank, static_cast<int>(rank)};
            gate_segs[2*j] = kernels::q8fuse_host_seg{gdt.ptr, q8_ctrlz3 + j*actz, ctrl_gain3 + j*e, static_cast<int>(e)};
            gate_segs[2*j+1] = kernels::q8fuse_host_seg{fdt.ptr, q8_ctrlz3 + j*actz, ctrl_forget3 + j*e, static_cast<int>(e)};
            account_rows(down_name, 0, static_cast<uint64_t>(rank));
            account_rows(gain_name, 0, static_cast<uint64_t>(e));
            account_rows(forget_name, 0, static_cast<uint64_t>(e));
        }
        const dev_tensor& d0 = tensor(base + "loop_q_ctrl_down.weight");
        check_cuda(kernels::gemv_q8_0_fused(down_segs, 3, static_cast<int64_t>(row_bytes(*d0.info)),
                                            2*e, d0.q8_split, stream), "fused controller down launch");
        quantize(ctrl_z3, 3*rank, q8_ctrlz3);
        const dev_tensor& g0 = tensor(base + "loop_q_ctrl_gain.weight");
        check_cuda(kernels::gemv_q8_0_fused(gate_segs, 6, static_cast<int64_t>(row_bytes(*g0.info)),
                                            rank, g0.q8_split, stream), "fused controller gate launch");
        check_cuda(kernels::control_apply(inputs3, messages3, ctrl_gain3, ctrl_forget3, inputs3, 3*e, stream),
                   "batched controller apply launch");
    }

    void append_kv(const inkling2::visit& v) {
        (void)v;
    }

    void run_visit(const inkling2::visit& v, const float* message_base) {
        const uint32_t p = v.physical_layer;
        const bool swa = v.attention == inkling2::attn_kind::swa;
        const int64_t e = E();
        const int64_t qr = qrows();
        const int64_t kvr = kvrows();
        const int64_t rr = rrows();
        const std::string base = "blk." + std::to_string(p) + ".";
        if (v.controller != (message_base != nullptr)) fail("controller/message mismatch");

        // cur is not written until the post-attention convolution epilogue, so the
        // convolution can use it directly as the residual/snapshot input.
        // Resolve attention input columns. Controller visits need private writable
        // copies because the controller modifies its inputs in place; non-controller
        // visits read the mix output (or cur) directly with no copies at all.
        const float* in0 = nullptr;
        const float* in1 = nullptr;
        const float* in2 = nullptr;
        if (p > 0) {
            const int64_t nq = swa ? 1 : 3;
            float* query = tf32(base + "attn_res_query.weight", static_cast<uint64_t>(e*nq));
            account_full(base + "attn_res_query.weight");
            mix_states(blocks, current_block_count, cur, query, mixed3, nq);
            if (v.controller) {
                if (swa) {
                    check_cuda(kernels::broadcast3_f32(mixed3, input0, e, stream), "broadcast input launch");
                } else {
                    copyv(mixed3, input0, 3*e);
                }
                in0 = input0; in1 = input1; in2 = input2;
            } else {
                in0 = mixed3;
                in1 = swa ? mixed3 : mixed3 + e;
                in2 = swa ? mixed3 : mixed3 + 2*e;
            }
        } else {
            if (v.controller) {
                check_cuda(kernels::broadcast3_f32(cur, input0, e, stream), "broadcast input launch");
                in0 = input0; in1 = input1; in2 = input2;
            } else {
                in0 = cur; in1 = cur; in2 = cur;
            }
        }

        if (v.controller) {
            controller_branches3(input0, message_base, base);
        }

        // input0-2 and norm0-2 are contiguous triples. SWA non-controller visits have
        // identical inputs and one shared norm weight, so one rms and one quantize
        // cover all three projection inputs exactly (the bytes are identical).
        const bool dedup = swa && !v.controller;
        if (swa) {
            float* nw = tf32(base + "attn_norm.weight", static_cast<uint64_t>(e));
            account_full(base + "attn_norm.weight");
            if (dedup) {
                check_cuda(kernels::rms_quantize_q8_multi(in0, nullptr, nullptr, nw, nullptr, nullptr,
                                                          nullptr, e, 1, model.hp.rms_eps, q8_in0, stream),
                           "fused swa rms+quantize launch");
            } else {
                check_cuda(kernels::rms_quantize_q8_multi(in0, in1, in2, nw, nw, nw,
                                                          nullptr, e, 3, model.hp.rms_eps, q8_in0, stream),
                           "fused swa3 rms+quantize launch");
            }
        } else {
            const char* suffix[3] = {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"};
            float* nw[3];
            for (int j = 0; j < 3; ++j) {
                nw[j] = tf32(base + suffix[j], static_cast<uint64_t>(e));
                account_full(base + suffix[j]);
            }
            check_cuda(kernels::rms_quantize_q8_multi(in0, in1, in2, nw[0], nw[1], nw[2],
                                                      nullptr, e, 3, model.hp.rms_eps, q8_in0, stream),
                       "fused global3 rms+quantize launch");
        }
        const uint8_t* act_in0 = q8_in0;
        const uint8_t* act_in1 = dedup ? q8_in0 : q8_in1;
        const uint8_t* act_in2 = dedup ? q8_in0 : q8_in2;

        // Fused attention projections: q/k/v/rel/sink/gate (and the global-visit
        // conv projections) share input length E and are independent work, so they
        // execute as one multi-segment launch. Per-row arithmetic is unchanged, and
        // the gate projection is independent of the attention scan that consumes
        // q/k/v, so hoisting it here is dependency-legal.
        kernels::q8fuse_host_seg proj_segs[8];
        int nproj = 0;
        const dev_tensor* q8_ref = nullptr;
        auto fuse_proj = [&](const std::string& name, const uint8_t* act, int64_t rows, float* out) {
            const dev_tensor& dt = tensor(name);
            if (static_cast<int64_t>(dt.info->ne[0]) != e) fail("fused projection input mismatch for " + name);
            if (dt.info->type == static_cast<uint32_t>(ggml_type::q6_k)) {
                check_cuda(kernels::gemv_q6_k(dt.ptr, static_cast<int64_t>(row_bytes(*dt.info)),
                                              act, e, rows, out, stream), "q6_k projection launch");
                account_rows(name, 0, static_cast<uint64_t>(rows));
                return;
            }
            if (dt.info->type != static_cast<uint32_t>(ggml_type::q8_0)) fail(name + " is not q8_0 or q6_k");
            if ((rows % 8) != 0) fail("fused projection rows not a multiple of 8 for " + name);
            if (!q8_ref) q8_ref = &dt;
            proj_segs[nproj++] = kernels::q8fuse_host_seg{dt.ptr, act, out, static_cast<int>(rows)};
            account_rows(name, 0, static_cast<uint64_t>(rows));
        };
        fuse_proj(base + "attn_q.weight", act_in0, qr, q);
        fuse_proj(base + "attn_k.weight", act_in1, kvr, kk);
        fuse_proj(base + "attn_v.weight", act_in2, kvr, vv);
        fuse_proj(base + "attn_rel.weight", act_in0, rr, rel);
        fuse_proj(base + "attn_sink_proj.weight", act_in0, H(), sinks);
        fuse_proj(base + "attn_gate.weight", act_in0, qr, gate);
        if (!swa) {
            fuse_proj(base + "attn_k_conv_proj.weight", act_in1, C()*KH(), kdyn);
            fuse_proj(base + "attn_v_conv_proj.weight", act_in2, C()*KH(), vdyn);
        }
        if (nproj > 0) {
            check_cuda(kernels::gemv_q8_0_fused(proj_segs, nproj, static_cast<int64_t>(row_bytes(*q8_ref->info)),
                                                e, q8_ref->q8_split, stream), "fused q8 projection launch");
        }

        const float* pkdyn = nullptr;
        const float* pvdyn = nullptr;
        if (!swa) {
            pkdyn = kdyn;
            pvdyn = vdyn;
        }
        {
            const dev_tensor& kcw = tensor(base + "attn_k_conv.weight");
            const dev_tensor& vcw = tensor(base + "attn_v_conv.weight");
            if (kcw.info->type != static_cast<uint32_t>(ggml_type::f32) ||
                vcw.info->type != static_cast<uint32_t>(ggml_type::f32)) fail("attention conv weights are not f32");
            float* pastk = conv_state + v.cache_slot*conv_slot_stride;
            float* pastv = pastk + kvr*(C()-1);
            check_cuda(kernels::conv_state_fused_pair(kk, pastk, reinterpret_cast<const float*>(kcw.ptr), pkdyn, kconv,
                                                      vv, pastv, reinterpret_cast<const float*>(vcw.ptr), pvdyn, vconv,
                                                      KH(), kvr, C(), stream),
                       "paired conv state launch");
            account_full(base + "attn_k_conv.weight");
            account_full(base + "attn_v_conv.weight");
        }

        float* q_clip = tf32(base + "attn_q_clip.weight", static_cast<uint64_t>(D()*H()));
        float* rel_clip = tf32(base + "attn_rel_clip.weight", static_cast<uint64_t>(R()*H()));
        account_full(base + "attn_q_clip.weight");
        account_full(base + "attn_rel_clip.weight");
        check_cuda(kernels::attention_conditioning_pos(q, kconv, vconv, rel, q_clip, rel_clip,
                                                       qc, kc, vc, rc, D(), H(), KH(), R(),
                                                       model.hp.qk_clip, model.hp.rel_clip,
                                                       model.hp.rms_eps, !swa, d_pos,
                                                       static_cast<float>(model.hp.log_scale_floor),
                                                       model.hp.log_scale_alpha,
                                                       kv_k + slots[v.cache_slot].element_offset,
                                                       kv_v + slots[v.cache_slot].element_offset,
                                                       kv_pos + slots[v.cache_slot].position_offset,
                                                       static_cast<int64_t>(slots[v.cache_slot].capacity), stream),
                   "attention conditioning+append launch");

        const int32_t extent = static_cast<int32_t>(swa ? model.hp.n_swa : model.hp.n_rel_extent);
        float* rel_bias = tf32(base + "attn_rel_bias.weight", static_cast<uint64_t>(R()*extent));
        account_full(base + "attn_rel_bias.weight");
        check_cuda(kernels::attention_bias_table(rel_bias, rc, sinks, bias_table, R(), extent, H(),
                                                 d_pos, stream),
                   "attention bias table launch");

        const kv_slot_state& ks = slots[v.cache_slot];
        check_cuda(kernels::exact_attention_scan(qc, kv_k + ks.element_offset, kv_v + ks.element_offset,
                                                 bias_table, scores, attn, gate, q8_gated, d_pos, swa,
                                                 ks.capacity, model.hp.n_swa, extent, D(), H(), KH(),
                                                 opt.max_context, stream),
                   "attention scan+gate quantize launch");

        const std::string aout_name = base + "attn_output.weight";
        const dev_tensor& aout = tensor(aout_name);
        if (aout.info->type != static_cast<uint32_t>(ggml_type::q8_0) &&
            aout.info->type != static_cast<uint32_t>(ggml_type::q6_k)) fail(aout_name + " is not q8_0 or q6_k");
        if (static_cast<int64_t>(aout.info->ne[0]) != qr) fail("attention output input mismatch");
        const std::string aconv_name = base + "attn_post_conv.weight";
        const dev_tensor& aconv = tensor(aconv_name);
        if (aconv.info->type != static_cast<uint32_t>(ggml_type::f32)) fail(aconv_name + " is not f32");
        float* apast = conv_state + v.cache_slot*conv_slot_stride + 2*kvr*(C()-1);
        float* snapshot_dst = nullptr;
        if (v.pushes_block) {
            if (current_block_count >= static_cast<int64_t>(max_blocks)) fail("residual block overflow");
            snapshot_dst = blocks + current_block_count*e;
        }
        if (aout.info->type == static_cast<uint32_t>(ggml_type::q6_k)) {
            check_cuda(kernels::gemv_q6_k(aout.ptr, static_cast<int64_t>(row_bytes(*aout.info)),
                                          q8_gated, qr, e, attn_proj, stream),
                       "attention output q6_k launch");
            if (v.pushes_block) {
                copyv(cur, snapshot_dst, e);
            }
            check_cuda(kernels::conv_state_fused(attn_proj, apast, reinterpret_cast<const float*>(aconv.ptr),
                                                 nullptr, 1, nullptr, cur, cur, e, C(), stream),
                       "attention post-conv launch");
        } else {
            check_cuda(kernels::gemv_q8_0_conv_post(
                           aout.ptr, static_cast<int64_t>(row_bytes(*aout.info)), q8_gated, qr, e,
                           reinterpret_cast<const float*>(aconv.ptr), apast,
                           nullptr, v.pushes_block ? nullptr : cur, v.pushes_block ? nullptr : cur,
                           v.pushes_block ? cur : nullptr, snapshot_dst, v.pushes_block ? cur : nullptr,
                           C(), aout.q8_split, stream),
                       "attention output+post-conv launch");
        }
        account_rows(aout_name, 0, static_cast<uint64_t>(e));
        account_full(aconv_name);

        if (v.pushes_block) ++current_block_count;

        float* ffn_query = tf32(base + "ffn_res_query.weight", static_cast<uint64_t>(e));
        account_full(base + "ffn_res_query.weight");
        mix_states(blocks, current_block_count, cur, ffn_query, ffn_mixed, 1);
        if (v.controller) {
            controller_branch(ffn_mixed, message_base + 3*e,
                base + "loop_ffn_ctrl_down.weight",
                base + "loop_ffn_ctrl_gain.weight",
                base + "loop_ffn_ctrl_forget.weight");
        }
        float* ffn_norm = tf32(base + "ffn_norm.weight", static_cast<uint64_t>(e));
        account_full(base + "ffn_norm.weight");

        const std::string router_weight_name = base + "ffn_gate_inp.weight";
        const dev_tensor& rw = tensor(router_weight_name);
        if (rw.info->type != static_cast<uint32_t>(ggml_type::f32)) fail(router_weight_name + " is not f32");
        if (static_cast<int64_t>(rw.info->ne[0]) != e) fail("router matvec input mismatch");
        account_rows(router_weight_name, 0, static_cast<uint64_t>(X()));
        float* router_bias = tf32(base + "exp_probs_b.bias", static_cast<uint64_t>(X()));
        account_full(base + "exp_probs_b.bias");
        static const int turbo_k = []() {
            if (const char* s = std::getenv("EMBER_TURBO_K")) {
                int v = std::atoi(s);
                if (v >= 1 && v <= 8) return v;
            }
            return 8;
        }();
        static const int turbo_start = []() {
            if (const char* s = std::getenv("EMBER_TURBO_START")) {
                return std::atoi(s);
            }
            return 999;
        }();
        const int active_k = (static_cast<int>(v.cache_slot) >= turbo_start && turbo_k < static_cast<int>(XU()))
                                 ? turbo_k
                                 : static_cast<int>(XU());
        check_cuda(kernels::router_matvec_sigmoid_topk_fused(
                       reinterpret_cast<const float*>(rw.ptr), ffn_mixed, ffn_norm, model.hp.rms_eps,
                       router_bias, router_logits, e, X(), active_k, 1e-20f,
                       model.hp.expert_weights_scale, router_ids, router_weights, q8_normed,
                       router_done, stream),
                   "fused rms+router launch");

        const dev_tensor& gu = tensor(base + "ffn_gate_up_exps.weight");
        const dev_tensor& dn = tensor(base + "ffn_down_exps.weight");
        if (gu.info->type != static_cast<uint32_t>(ggml_type::iq3_s) &&
            gu.info->type != static_cast<uint32_t>(ggml_type::mxfp4) &&
            gu.info->type != static_cast<uint32_t>(ggml_type::iq4_nl)) {
            fail("gate_up experts must be IQ3_S, IQ4_NL, or MXFP4");
        }
        if (dn.info->type != static_cast<uint32_t>(ggml_type::iq4_nl) &&
            dn.info->type != static_cast<uint32_t>(ggml_type::mxfp4)) {
            fail("down experts must be IQ4_NL or MXFP4");
        }
        const uint64_t gu_rb = device_row_bytes(gu);
        const uint64_t dn_rb = device_row_bytes(dn);
        if (gu.info->type == static_cast<uint32_t>(ggml_type::mxfp4)) {
            check_cuda(kernels::gemv_mxfp4_selected(gu.ptr, gu_rb, 2*FE(), router_ids, active_k,
                                                    q8_normed, e, false, expert_gateup, stream),
                       "selected MXFP4 gate_up gemv launch");
        } else if (gu.info->type == static_cast<uint32_t>(ggml_type::iq4_nl)) {
            check_cuda(kernels::gemv_iq4_nl_gateup_selected(gu.ptr, gu_rb, 2*FE(), router_ids, active_k,
                                                            q8_normed, e, expert_gateup, stream),
                       "selected IQ4_NL gate_up gemv launch");
        } else {
            check_cuda(kernels::gemv_iq3_s_selected(gu.ptr, gu_rb, 2*FE(), router_ids, active_k,
                                                    q8_normed, e, expert_gateup, stream),
                       "selected IQ3_S gemv launch");
        }
        account_rows(base + "ffn_gate_up_exps.weight", 0, static_cast<uint64_t>(2*FE()*active_k));
        check_cuda(kernels::situ_quantize_q8_batched(expert_gateup, FE(), active_k,
                                                     model.hp.situ_beta, model.hp.situ_linear_beta,
                                                     q8_expert_act, stream),
                   "fused SITU quantize launch");
        if (dn.info->type == static_cast<uint32_t>(ggml_type::mxfp4)) {
            check_cuda(kernels::gemv_mxfp4_selected(dn.ptr, dn_rb, e, router_ids, active_k,
                                                    q8_expert_act, FE(), true, expert_cols, stream),
                       "selected MXFP4 down gemv launch");
        } else {
            check_cuda(kernels::gemv_iq4_nl_selected(dn.ptr, dn_rb, e, router_ids, active_k,
                                                     q8_expert_act, FE(), expert_cols, stream),
                       "selected IQ4_NL gemv launch");
        }
        account_rows(base + "ffn_down_exps.weight", 0, static_cast<uint64_t>(e*active_k));
        // E48: fused weighted-expert-sum + ffn convolution + residual. Empirically
        // bitwise-identical to the unfused weighted_expert_sum + conv_state_fused
        // chain: tests/deviceexec/wsconv_probe.cu compares residual and past state
        // byte-for-byte over randomized inputs and the explicit-fma chains match
        // exactly (the unfused kernels compile to the same fma contraction).
        // One fewer serial kernel boundary per visit.
        {
            const std::string convw_name = base + "ffn_post_conv.weight";
            const dev_tensor& cwdt = tensor(convw_name);
            if (cwdt.info->type != static_cast<uint32_t>(ggml_type::f32)) fail(convw_name + " is not f32");
            float* fpast = conv_state + v.cache_slot*conv_slot_stride + static_cast<int64_t>(2*kvr + e)*(C() - 1);
            check_cuda(kernels::expert_sum_conv_state_fused(expert_cols, router_weights,
                                                            active_k, fpast,
                                                            reinterpret_cast<const float*>(cwdt.ptr),
                                                            cur, cur, e, C(), stream),
                       "fused expert sum conv launch");
            account_full(convw_name);
        }
        if (opt.collect_visit_checksums) {
            check_cuda(kernels::checksum_f32(cur, e, d_visit_sums + v.index, stream), "visit checksum launch");
        }
    }

    // Number of residual blocks for the command sequence currently being encoded.
    // This is topology, not data, so it is invariant across graph replays.
    int64_t current_block_count = 0;

    // with_output_tail=false encodes everything except the output-head matvec, logit
    // shaping and argmax. Those three ops are dead computation for a step whose logits
    // are never observed: nothing they write (padded_logits/logits/d_token) is read by
    // any state-affecting consumer — KV/conv/residual state updates are all upstream —
    // and d_token is overwritten by the next feed before it is ever read. Dropping them
    // therefore leaves the state trajectory bitwise identical while skipping ~14% of the
    // per-step weight traffic (output.weight alone is ~492 MB of the ~3.44 GB step).
    // The position increment is state control and stays in both variants.
    void encode_step_commands(bool with_output_tail = true) {
        run_weight_reads = 0;
        run_weight_bytes = 0;
        current_block_count = 0;
        const int64_t e = E();

        const dev_tensor& emb = tensor("token_embd.weight");
        if (emb.info->type == static_cast<uint32_t>(ggml_type::q6_k)) {
            check_cuda(kernels::dequant_embedding_row_q6_k(emb.ptr, row_bytes(*emb.info), d_token,
                                                           embed_raw, e, stream),
                       "embedding row q6k dequant launch");
        } else if (emb.info->type == static_cast<uint32_t>(ggml_type::q8_0)) {
            check_cuda(kernels::dequant_embedding_row_q8_0(emb.ptr, row_bytes(*emb.info), d_token,
                                                           embed_raw, e, stream),
                       "embedding row dequant launch");
        } else {
            fail("token embedding is not q8_0 or q6_k");
        }
        account_rows("token_embd.weight", 0, 1);
        float* tok_norm = tf32("token_embd_norm.weight", static_cast<uint64_t>(e));
        account_full("token_embd_norm.weight");
        rms(embed_raw, tok_norm, cur, e, model.hp.rms_eps);

        size_t visit_index = 0;
        auto cap_tap = [&](size_t idx) {  // [hybrid] same tap points as batched prefill maybe_capture_tap
            const int slot = idx == 5 ? 0 : idx == 23 ? 1 : idx == 41 ? 2 : -1;
            if (slot >= 0) check_cuda(cudaMemcpyAsync(dec_taps4 + (int64_t)slot * e, cur, (size_t)e * sizeof(float),
                                                      cudaMemcpyDeviceToDevice, stream), "decode tap");
        };
        auto run_next = [&](const float* messages_ptr) {
            if (visit_index >= model.visits.size()) fail("logical visit stream exhausted");
            cap_tap(visit_index);
            const inkling2::visit& v = model.visits[visit_index++];
            run_visit(v, messages_ptr);
        };

        while (visit_index < model.visits.size() && model.visits[visit_index].pass == -1 &&
               model.visits[visit_index].physical_layer < model.hp.loop_start) {
            run_next(nullptr);
        }
        copyv(cur, prelude, e);
        const int64_t prelude_block_count = current_block_count;
        copyv(blocks, prelude_blocks, prelude_block_count*e);

        for (uint32_t pass = 0; pass < model.hp.loop_count; ++pass) {
            int64_t bank_count = 0;
            if (pass > 0) {
                const int64_t first = prelude_block_count + 1;
                if (current_block_count < first) fail("loop bank does not contain first core boundary");
                bank_count = current_block_count - first;
                copyv(blocks + first*e, bank, bank_count*e);
                copyv(cur, bank_out, e);
                copyv(prelude, cur, e);
                copyv(prelude_blocks, blocks, prelude_block_count*e);
                current_block_count = prelude_block_count;
                // E48: one batched message mix for all loop layers. The bank
                // snapshot is fixed for the whole pass, so the per-layer mixes
                // do not depend on the running chain and can be computed up
                // front. Each query occupies its own contiguous slice of the
                // load-time-concatenated query buffer and writes its own
                // message slots with identical per-query arithmetic.
                const int64_t nll = static_cast<int64_t>(model.hp.loop_end - model.hp.loop_start);
                for (uint32_t ip = model.hp.loop_start; ip < model.hp.loop_end; ++ip) {
                    account_full("blk." + std::to_string(ip) + ".loop_msg_query.weight");
                }
                mix_states(bank, bank_count, bank_out, msg_query_concat, messages, 4*nll);
            }
            for (uint32_t ip = model.hp.loop_start; ip < model.hp.loop_end; ++ip) {
                if (visit_index >= model.visits.size()) fail("logical visit stream exhausted inside loop");
                const inkling2::visit& v = model.visits[visit_index];
                if (v.pass != static_cast<int32_t>(pass) || v.physical_layer != ip) {
                    fail("logical visit order does not match loop expansion");
                }
                const float* pmsg = nullptr;
                if (pass > 0) {
                    pmsg = messages + static_cast<uint64_t>(ip - model.hp.loop_start)*4*E();
                }
                cap_tap(visit_index);
                ++visit_index;
                run_visit(v, pmsg);
            }
        }

        while (visit_index < model.visits.size()) {
            const inkling2::visit& v = model.visits[visit_index];
            if (v.pass != -1 || v.physical_layer < model.hp.loop_end) fail("bad postlude visit stream");
            run_next(nullptr);
        }

        float* out_query = tf32("output_res_query.weight", static_cast<uint64_t>(e));
        account_full("output_res_query.weight");
        mix_states(blocks, current_block_count, cur, out_query, mixed_out, 1);
        float* out_norm = tf32("output_norm.weight", static_cast<uint64_t>(e));
        account_full("output_norm.weight");
        rms(mixed_out, out_norm, hidden, e, model.hp.rms_eps);
        check_cuda(cudaMemcpyAsync(dec_taps4 + 3 * (int64_t)e, hidden, (size_t)e * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream), "decode tap 48");
        if (with_output_tail) {
            matvec_q8("output.weight", hidden, e, model.hp.n_vocab_padded, padded_logits, q8_hidden);
            check_cuda(ops::cuda::shape_output_logits(padded_logits, logits, model.hp.n_vocab_unpadded,
                                                      model.hp.final_logit_softcapping, stream),
                       "output shape launch");
            check_cuda(ops::cuda::argmax_low_index(logits, d_token, model.hp.n_vocab_unpadded, stream),
                       "argmax launch");
        }
        check_cuda(kernels::increment_position(d_pos, stream), "position increment launch");
    }

    void build_graph() {
        // Two captured step graphs sharing all device memory: the full decode graph and
        // the tail-less prefill graph (see encode_step_commands). Captured prefill-first
        // so the weight-traffic accounting reflects the full step as before.
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin graph capture");
        encode_step_commands(false);
        cudaError_t err = cudaStreamEndCapture(stream, &graph_prefill);
        if (err != cudaSuccess) {
            cudaStreamEndCapture(stream, &graph_prefill);
            fail(std::string("end prefill graph capture: ") + cudaGetErrorString(err));
        }
        err = cudaGraphInstantiate(&graph_prefill_exec, graph_prefill, 0);
        if (err != cudaSuccess) fail(std::string("cudaGraphInstantiate prefill: ") + cudaGetErrorString(err));

        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin graph capture");
        encode_step_commands(true);
        err = cudaStreamEndCapture(stream, &graph);
        if (err != cudaSuccess) {
            cudaStreamEndCapture(stream, &graph);
            fail(std::string("end graph capture: ") + cudaGetErrorString(err));
        }
        err = cudaGraphInstantiate(&graph_exec, graph, 0);
        if (err != cudaSuccess) fail(std::string("cudaGraphInstantiate: ") + cudaGetErrorString(err));
    }

    uint64_t conv_checksum_host() const {
        std::vector<float> host(static_cast<size_t>(conv_total_floats));
        check_cuda(cudaMemcpy(host.data(), conv_state, host.size()*4, cudaMemcpyDeviceToHost), "copy conv state");
        uint64_t h = 1469598103934665603ull;
        for (uint64_t s = 0; s < model.hp.cache_slots(); ++s) {
            const float* p = host.data() + s*conv_slot_stride;
            h ^= checksum_mix(fnv1a64_floats(p, conv_slot_stride));
            h *= 1099511628211ull;
        }
        return h;
    }

    uint64_t kv_checksum_host() const {
        uint64_t h = 1469598103934665603ull;
        std::vector<uint8_t> krow(static_cast<size_t>(kvrows()));
        std::vector<uint8_t> vrow(static_cast<size_t>(kvrows()));
        const int64_t current_pos = host_position;
        for (uint32_t si = 0; si < slots.size(); ++si) {
            const kv_slot_state& s = slots[si];
            std::vector<int64_t> positions(static_cast<size_t>(s.capacity));
            const int64_t* pp = kv_pos + s.position_offset;
            check_cuda(cudaMemcpy(positions.data(), pp, positions.size()*sizeof(int64_t), cudaMemcpyDeviceToHost),
                       "copy kv positions");
            for (uint64_t idx = 0; idx < s.capacity; ++idx) {
                const int64_t p = positions[static_cast<size_t>(idx)];
                if (p < 0 || p > current_pos) continue;
                if (s.swa && current_pos - p >= static_cast<int64_t>(model.hp.n_swa)) continue;
                const uint64_t row_bytes = (!s.swa && D() == 128) ? (static_cast<uint64_t>(KH()) * 72ull) : static_cast<uint64_t>(kvrows());
                const uint8_t* dk = kv_k + s.element_offset + idx*row_bytes;
                const uint8_t* dv = kv_v + s.element_offset + idx*row_bytes;
                check_cuda(cudaMemcpy(krow.data(), dk, static_cast<size_t>(row_bytes), cudaMemcpyDeviceToHost), "copy kv k row");
                check_cuda(cudaMemcpy(vrow.data(), dv, static_cast<size_t>(row_bytes), cudaMemcpyDeviceToHost), "copy kv v row");
                uint64_t x = static_cast<uint64_t>(p);
                x ^= checksum_mix(fnv1a64_bytes(krow.data(), static_cast<size_t>(row_bytes)));
                x ^= checksum_mix(fnv1a64_bytes(vrow.data(), static_cast<size_t>(row_bytes))) << 1;
                h ^= checksum_mix(x);
                h *= 1099511628211ull;
            }
        }
        return h;
    }

    step_result step(uint32_t token) {
        if (token >= model.hp.n_vocab_unpadded) fail("input token outside unpadded vocabulary");
        if (static_cast<uint64_t>(host_position) >= opt.max_context) fail("max_context exhausted by global fp32 KV slice");
        check_cuda(cudaMemcpyAsync(d_token, &token, sizeof(token), cudaMemcpyHostToDevice, stream), "upload token");
        check_cuda(cudaEventRecord(ev_start, stream), "event start");
        if (graph_exec) {
            check_cuda(cudaGraphLaunch(graph_exec, stream), "graph launch");
        } else {
            encode_step_commands();
        }
        check_cuda(cudaEventRecord(ev_stop, stream), "event stop");
        check_cuda(cudaStreamSynchronize(stream), "decode synchronize");

        step_result r;
        r.position = host_position;
        r.input_token = token;
        r.weight_reads = run_weight_reads;
        r.weight_bytes = run_weight_bytes;
        r.weight_checksum = 0;
        r.graph_replay = graph_exec != nullptr;
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev_start, ev_stop), "event elapsed");
        r.device_ms = ms;

        r.logits.resize(model.hp.n_vocab_unpadded);
        check_cuda(cudaMemcpy(r.logits.data(), logits, r.logits.size()*4, cudaMemcpyDeviceToHost), "copy logits");
        check_cuda(cudaMemcpy(&r.next_token, d_token, sizeof(uint32_t), cudaMemcpyDeviceToHost), "copy next token");
        r.logits_checksum = fnv1a64_floats(r.logits.data(), r.logits.size());
        if (opt.collect_visit_checksums) {
            r.visit_cur_checksums.resize(model.visits.size());
            check_cuda(cudaMemcpy(r.visit_cur_checksums.data(), d_visit_sums,
                                  r.visit_cur_checksums.size()*sizeof(uint64_t), cudaMemcpyDeviceToHost),
                       "copy visit checksums");
        }
        if (opt.collect_state_checksums) {
            r.conv_state_checksum = conv_checksum_host();
            r.kv_state_checksum = kv_checksum_host();
        }
        ++host_position;
        return r;
    }
};

gpu_engine::gpu_engine(const inkling2::logical_model& model,
                       const gguf::file& file,
                       const gguf::source& src,
                       options opt)
    : p_(new impl(model, file, src, opt)) {}

gpu_engine::~gpu_engine() = default;

step_result gpu_engine::step(uint32_t token) {
    return p_->step(token);
}

fast_step_result gpu_engine::step_fast(uint32_t token) {
    return p_->step_fast(token);
}

fast_step_result gpu_engine::step_feedback() {
    return p_->step_feedback();
}

fast_step_result gpu_engine::prefill_batch(const uint32_t* tokens, size_t n,
                                           std::vector<float>* per_step_device_ms,
                                           bool skip_dead_tail) {
    return p_->prefill_batch(tokens, n, per_step_device_ms, skip_dead_tail);
}

void gpu_engine::set_fast_sync_mode(fast_sync_mode m) {
    p_->fast_sync = m;
}

weight_table_view gpu_engine::export_weight_table() const {
    weight_table_view out;
    out.arena = p_->weight_arena;
    out.arena_bytes = p_->weight_arena_bytes;
    out.tensors.reserve(p_->tensors.size());
    for (const auto& item : p_->tensors) {
        const impl::dev_tensor& dt = item.second;
        weight_tensor_view w;
        w.name = item.first;
        w.info = dt.info;
        w.ptr = dt.ptr;
        w.device_bytes = dt.device_bytes;
        w.planar_moe = dt.planar_moe;
        w.q8_split = dt.q8_split;
        out.tensors.push_back(w);
    }
    return out;
}

state_view gpu_engine::export_state_view() const {
    state_view out;
    out.conv_state = p_->conv_state;
    out.kv_k = p_->kv_k;
    out.kv_v = p_->kv_v;
    out.kv_pos = p_->kv_pos;
    out.d_token = p_->d_token;
    out.d_pos = p_->d_pos;
    out.conv_slot_stride = p_->conv_slot_stride;
    out.conv_total_floats = p_->conv_total_floats;
    out.kv_total_values_each = p_->kv_total_values_each;
    out.kv_total_positions = p_->kv_total_positions;
    return out;
}

int64_t gpu_engine::position() const {
    return p_->host_position;
}

const float* gpu_engine::decode_taps() const { return p_->dec_taps4; }

void gpu_engine::adopt_external_position(int64_t position) {
    if (position < 0 || static_cast<uint64_t>(position) > p_->opt.max_context) {
        fail("adopt_external_position outside max_context");
    }
    if (position != 0 && position < p_->host_position) {
        fail("adopt_external_position cannot move position backwards");
    }
    p_->host_position = position;
}

void gpu_engine::restore_position(int64_t position) {
    if (position < 0 || static_cast<uint64_t>(position) > p_->opt.max_context) {
        fail("restore_position outside max_context");
    }
    p_->host_position = position;
}

state_checksum_report gpu_engine::state_checksums_host() const {
    state_checksum_report out;
    out.conv = p_->conv_checksum_host();
    out.kv = p_->kv_checksum_host();
    std::vector<float> host_logits(static_cast<size_t>(p_->model.hp.n_vocab_unpadded));
    check_cuda(cudaMemcpy(host_logits.data(), p_->logits, host_logits.size()*sizeof(float),
                          cudaMemcpyDeviceToHost), "state-check logits copy");
    out.logits = fnv1a64_floats(host_logits.data(), host_logits.size());
    check_cuda(cudaMemcpy(&out.token, p_->d_token, sizeof(uint32_t), cudaMemcpyDeviceToHost),
               "state-check token copy");
    return out;
}

const memory_report& gpu_engine::memory() const {
    return p_->mem;
}

uint64_t gpu_engine::logical_weight_bytes_per_step() const {
    return p_->run_weight_bytes;
}

uint64_t gpu_engine::logical_weight_reads_per_step() const {
    return p_->run_weight_reads;
}

bool gpu_engine::graph_active() const {
    return p_->graph_exec != nullptr;
}

std::string gpu_engine::build_summary() const {
    std::ostringstream ss;
    ss << "weights=" << p_->mem.weight_bytes
       << " kv=" << p_->mem.kv_bytes
       << " kvpos=" << p_->mem.kv_position_bytes
       << " conv=" << p_->mem.conv_bytes
       << " act=" << p_->mem.activation_bytes
       << " workspace=" << p_->mem.workspace_bytes
       << " total=" << p_->mem.total_device_bytes;
    return ss.str();
}

} // namespace ember::deviceexec
