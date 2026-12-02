// Batched-position exact prefill engine implementation.
#include "batched_prefill.hpp"
#include "batched_kernels.cuh"

#include "../serving/exec_snapshot/kernels/gemv2/include/gemv2_moe32_repack.h"
#include "../serving/exec_snapshot/src/model/ggml_types.h"
#include "../serving/exec_snapshot/src/deviceexec/device_exec.hpp"
#include "../serving/exec_snapshot/src/deviceexec/device_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ember::prefill {
namespace {

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("batched-prefill: " + what); }
void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(err));
}
uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1)/a*a; }
uint64_t fnv1a64_bytes_local(const void* data, uint64_t len, uint64_t seed = 1469598103934665603ull) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = seed;
    for (uint64_t i = 0; i < len; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
uint64_t fnv1a64_floats_exact(const float* data, uint64_t count, uint64_t seed = 1469598103934665603ull) {
    uint64_t h = seed;
    for (uint64_t i = 0; i < count; ++i) {
        uint32_t u;
        std::memcpy(&u, data + i, 4);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint8_t>(u >> (8*b));
            h *= 1099511628211ull;
        }
    }
    return h;
}
uint64_t checksum_mix_exact(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
enum class cat : uint8_t { weights, kv_state, conv_state, state_control, activation, workspace, control_input };

} // namespace

struct batched_engine::impl {
    struct dev_tensor {
        const gguf::tensor_info* info = nullptr;
        uint8_t* ptr = nullptr;
        uint64_t arena_offset = 0, device_bytes = 0;
        bool planar_moe = false, q8_split = false;
    };
    struct kv_slot_state { bool swa=true; uint64_t capacity=0, element_offset=0, position_offset=0; };

    impl(const inkling2::logical_model& m, const gguf::file& f, const gguf::source& s, batch_options o)
        : model(m), file(f), src(s), opt(o) {
        if (opt.width < 1 || opt.width > 1024) fail("width must be 1..1024");
        validate_model();
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");
        size_t free_b=0,total_b=0;
        check_cuda(cudaMemGetInfo(&free_b,&total_b), "meminfo");
        mem.free_bytes_before_weights=free_b; mem.total_bytes_device=total_b;
        if (opt.use_shared_weights) adopt_shared_weights();
        else load_weights();
        allocate_state();
        allocate_activations();
        initialize_state();
        if (opt.spec_mode || opt.num_streams > 1) {
            check_cuda(cudaEventCreateWithFlags(&ev_spec0, cudaEventDefault), "ev_spec0");
            check_cuda(cudaEventCreateWithFlags(&ev_spec1, cudaEventDefault), "ev_spec1");
        }
    }
    ~impl() {
        for (int i = 0; i <= 8; ++i) {
            if (spec_graph_execs[i]) cudaGraphExecDestroy(spec_graph_execs[i]);
            if (spec_graphs[i]) cudaGraphDestroy(spec_graphs[i]);
        }
        if (stream_graph_exec) cudaGraphExecDestroy(stream_graph_exec);
        if (stream_graph) cudaGraphDestroy(stream_graph);
        if (ev_spec0) cudaEventDestroy(ev_spec0);
        if (ev_spec1) cudaEventDestroy(ev_spec1);
        for (auto it=allocations.rbegin(); it!=allocations.rend(); ++it) cudaFree(*it);
        if (weight_arena) cudaFree(weight_arena);
        if (stream) cudaStreamDestroy(stream);
    }

    const inkling2::logical_model& model;
    const gguf::file& file;
    const gguf::source& src;
    batch_options opt;
    batch_memory_report mem;
    cudaStream_t stream=nullptr;
    uint8_t* weight_arena=nullptr;
    uint64_t weight_arena_bytes=0;
    std::unordered_map<std::string,dev_tensor> tensors;
    std::vector<void*> allocations;

    int32_t* d_tokens=nullptr;
    int32_t* d_token=nullptr;
    int64_t* d_pos=nullptr;
    float* conv_state=nullptr;
    float* conv_hist=nullptr;
    uint8_t *kv_k=nullptr,*kv_v=nullptr;
    int64_t* kv_pos=nullptr;
    int32_t* d_spec_argmax=nullptr;
    int32_t* d_spec_q_ids=nullptr;
    float* d_spec_q_probs=nullptr;
    int last_spec_rows=0;
    float* spec_taps4_dst=nullptr;
    int spec_taps4_stride=0;
    int spec_taps4_src_off=0;
    int spec_taps4_dst_off=0;
    int spec_taps4_copy_rows=0;
    float* d_taps4_internal=nullptr;
    bool record_conv_hist=false;
    cudaGraph_t spec_graphs[9]={};
    cudaGraphExec_t spec_graph_execs[9]={};
    cudaGraph_t stream_graph=nullptr;
    cudaGraphExec_t stream_graph_exec=nullptr;
    cudaEvent_t ev_spec0=nullptr, ev_spec1=nullptr;
    std::vector<kv_slot_state> slots;
    uint64_t conv_slot_stride=0,conv_total_floats=0,kv_total_values_each=0,kv_total_positions=0;
    int64_t host_position=0;
    int64_t current_block_count=0;

    // Row-major activations. Rows are prompt positions within one chunk.
    float *embed=nullptr,*cur=nullptr,*prelude=nullptr,*bank_out=nullptr;
    float *messages=nullptr,*messages_qkv=nullptr,*message_ffn=nullptr,*mixed3=nullptr,*input3=nullptr,*norm3=nullptr;
    float *ctrl_x1=nullptr,*ctrl_m1=nullptr,*ctrl_z1=nullptr,*ctrl_gain1=nullptr,*ctrl_forget1=nullptr;
    float *ctrl_x3=nullptr,*ctrl_m3=nullptr,*ctrl_z3=nullptr,*ctrl_gain3=nullptr,*ctrl_forget3=nullptr;
    float *q=nullptr,*kk=nullptr,*vv=nullptr,*rel=nullptr,*kdyn=nullptr,*vdyn=nullptr;
    float *kconv=nullptr,*vconv=nullptr,*qc=nullptr,*kc=nullptr,*vc=nullptr,*rc=nullptr;
    float *sinks=nullptr,*bias_table=nullptr,*attn=nullptr,*gate=nullptr;
    float *attn_proj=nullptr,*snapshot_tmp=nullptr,*ffn_mixed=nullptr,*normed=nullptr,*router_logits=nullptr;
    float *expert_gateup=nullptr,*expert_cols=nullptr,*ffn_out=nullptr;
    float *mixed_out=nullptr,*hidden=nullptr,*padded_logits=nullptr,*logits=nullptr;
    float *blocks=nullptr,*prelude_blocks=nullptr,*bank=nullptr,*scores=nullptr;
    int32_t *router_ids=nullptr,*union_ids=nullptr,*union_count=nullptr,*use_list=nullptr,*use_counts=nullptr;
    uint64_t* d_visit_sums=nullptr;
    float* router_weights=nullptr;
    uint8_t *q8_in=nullptr,*q8_ctrl=nullptr,*q8_ctrlz=nullptr,*q8_ctrl3=nullptr,*q8_ctrlz3=nullptr;
    uint8_t *q8_gated=nullptr,*q8_normed=nullptr,*q8_expert_act=nullptr,*q8_hidden=nullptr;

    static constexpr int64_t max_blocks=7;
    static constexpr int max_width=512;
    static constexpr int use_stride=4096; // max_width * n_expert_used for the target model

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
    int64_t actq(int64_t n) const { return (n/32)*36; }

    void validate_model() {
        if (model.visits.empty() || model.visits.size()!=model.hp.cache_slots()) fail("bad logical visit tape");
        if (E()<=0 || E()%32 || (2*E())%32 || model.hp.loop_gate_rank%32) fail("bad q8 geometry");
        if (qrows()<=0 || kvrows()<=0 || rrows()<=0) fail("bad attention geometry");
        if (X()!=128 || XU()!=8 || XU()>16 || FE()<=0) fail("unsupported MoE geometry");
        if (C()!=4) fail("batched convolution currently requires n_conv=4");
        if (opt.max_context==0 || model.hp.n_swa==0) fail("bad context/window");
    }

    void* alloc_bytes(uint64_t bytes, cat c) {
        if (!bytes) fail("zero allocation");
        void* p=nullptr;
        cudaError_t err=cudaMalloc(&p,(size_t)bytes);
        if (err!=cudaSuccess) {
            std::ostringstream ss; ss<<"cudaMalloc("<<bytes<<"): "<<cudaGetErrorString(err); fail(ss.str());
        }
        allocations.push_back(p);
        if (c==cat::kv_state) mem.kv_bytes+=bytes;
        else if (c==cat::conv_state) mem.conv_bytes+=bytes;
        else if (c==cat::activation) mem.activation_bytes+=bytes;
        else if (c==cat::state_control) mem.kv_position_bytes+=bytes;
        else mem.workspace_bytes+=bytes;
        mem.total_device_bytes+=bytes;
        return p;
    }
    float* af(uint64_t n) { return (float*)alloc_bytes(n*4,cat::activation); }
    uint8_t* ab(uint64_t n) { return (uint8_t*)alloc_bytes(n,cat::workspace); }

    uint64_t row_count(const gguf::tensor_info& t) const { return t.ne[1]*t.ne[2]*t.ne[3]; }
    uint64_t row_bytes(const gguf::tensor_info& t) const {
        const uint64_t rows=row_count(t);
        if (!rows || t.payload_bytes%rows) fail("bad row geometry for "+t.name);
        return t.payload_bytes/rows;
    }
    bool planar_moe_tensor(const gguf::tensor_info& t) const {
        return t.type==(uint32_t)ggml_type::iq3_s || t.type==(uint32_t)ggml_type::iq4_nl ||
               t.type==(uint32_t)ggml_type::mxfp4;
    }
    bool split_q8_tensor(const gguf::tensor_info& t) const {
        return t.type==(uint32_t)ggml_type::q8_0 && t.name!="token_embd.weight" && row_bytes(t)%16==0;
    }
    uint64_t planar_row_stride(const gguf::tensor_info& t) const { return align_up(row_bytes(t),16); }
    uint64_t device_payload_bytes(const gguf::tensor_info& t) const {
        return planar_moe_tensor(t) ? row_count(t)*planar_row_stride(t) : t.payload_bytes;
    }
    uint64_t device_row_bytes(const dev_tensor& dt) const {
        const uint64_t rows=row_count(*dt.info);
        if (!rows || dt.device_bytes%rows) fail("bad device rows");
        return dt.device_bytes/rows;
    }

    void adopt_shared_weights() {
        uint64_t total=0;
        for (const gguf::tensor_info& t:file.tensors) {
            const deviceexec::weight_tensor_view* view=nullptr;
            for (const deviceexec::weight_tensor_view& w:opt.shared_weight_tensors) {
                if (w.name==t.name) { view=&w; break; }
            }
            if (!view) fail("shared weight table missing "+t.name);
            if (!view->ptr) fail("shared weight has null device pointer: "+t.name);
            if (view->info!=&t) fail("shared weight tensor_info identity mismatch: "+t.name);
            const uint64_t expected_bytes=device_payload_bytes(t);
            if (view->device_bytes!=expected_bytes) fail("shared weight byte mismatch: "+t.name);
            if (view->planar_moe!=planar_moe_tensor(t)) fail("shared weight planar flag mismatch: "+t.name);
            if (view->q8_split!=split_q8_tensor(t)) fail("shared weight q8 flag mismatch: "+t.name);
            dev_tensor dt;
            dt.info=&t;
            dt.ptr=view->ptr;
            dt.arena_offset=0;
            dt.device_bytes=view->device_bytes;
            dt.planar_moe=view->planar_moe;
            dt.q8_split=view->q8_split;
            tensors[t.name]=dt;
            total+=view->device_bytes;
        }
        mem.shared_weight_bytes=total;
    }

    void load_planar_moe_tensor(const gguf::tensor_info& t, uint8_t* dst, uint64_t row_stride) {
        const int64_t K=(int64_t)t.ne[0];
        const uint64_t rows=row_count(t), source_rb=row_bytes(t);
        constexpr uint64_t rows_per_chunk=16384;
        std::vector<uint8_t> source_rows;
        for (uint64_t row0=0; row0<rows; row0+=rows_per_chunk) {
            const uint64_t nr=std::min(rows_per_chunk,rows-row0);
            source_rows.resize((size_t)(nr*source_rb));
            if (!src.read(t.payload_offset+row0*source_rb,source_rows.data(),nr*source_rb)) fail("read MoE rows");
            std::vector<uint8_t> planar;
            if (t.type==(uint32_t)ggml_type::iq3_s)
                planar=gemv2::repack_iq3s_planar_rows(source_rows,(int64_t)nr,K,(int64_t)row_stride);
            else if (t.type==(uint32_t)ggml_type::mxfp4)
                planar=gemv2::repack_mxfp4_planar_linear_rows(source_rows,(int64_t)nr,K,(int64_t)row_stride);
            else
                planar=gemv2::repack_iq4nl_planar_linear_rows(source_rows,(int64_t)nr,K,(int64_t)row_stride);
            check_cuda(cudaMemcpy(dst+row0*row_stride,planar.data(),planar.size(),cudaMemcpyHostToDevice),"planar H2D");
        }
    }
    void load_split_q8_tensor(const gguf::tensor_info& t, uint8_t* dst) {
        const int64_t K=(int64_t)t.ne[0];
        const uint64_t rows=row_count(t), rb=row_bytes(t), units=(uint64_t)K/32;
        constexpr uint64_t rows_per_chunk=16384;
        std::vector<uint8_t> source_rows, split_rows;
        for (uint64_t row0=0; row0<rows; row0+=rows_per_chunk) {
            const uint64_t nr=std::min(rows_per_chunk,rows-row0);
            source_rows.resize((size_t)(nr*rb)); split_rows.resize((size_t)(nr*rb));
            if (!src.read(t.payload_offset+row0*rb,source_rows.data(),nr*rb)) fail("read q8 rows");
            for (uint64_t r=0;r<nr;++r) {
                const uint8_t* srow=source_rows.data()+r*rb;
                uint8_t* drow=split_rows.data()+r*rb;
                for (uint64_t u=0;u<units;++u) {
                    std::memcpy(drow+u*32,srow+u*34+2,32);
                    std::memcpy(drow+(uint64_t)K+u*2,srow+u*34,2);
                }
            }
            check_cuda(cudaMemcpy(dst+row0*rb,split_rows.data(),split_rows.size(),cudaMemcpyHostToDevice),"q8 split H2D");
        }
    }
    void load_weights() {
        uint64_t total=0;
        for (const gguf::tensor_info& t:file.tensors) {
            total=align_up(total,256);
            dev_tensor dt; dt.info=&t; dt.arena_offset=total; dt.device_bytes=device_payload_bytes(t);
            dt.planar_moe=planar_moe_tensor(t); dt.q8_split=split_q8_tensor(t);
            tensors[t.name]=dt; total+=dt.device_bytes;
        }
        weight_arena_bytes=align_up(total,256);
        check_cuda(cudaMalloc((void**)&weight_arena,(size_t)weight_arena_bytes),"weight arena");
        mem.weight_bytes=weight_arena_bytes; mem.total_device_bytes+=weight_arena_bytes;
        constexpr uint64_t chunk_bytes=64ull<<20;
        void* staging=nullptr;
        cudaError_t herr=cudaHostAlloc(&staging,(size_t)chunk_bytes,cudaHostAllocDefault);
        std::vector<uint8_t> fallback;
        if (herr!=cudaSuccess) fallback.resize((size_t)chunk_bytes);
        uint8_t* stage=staging?(uint8_t*)staging:fallback.data();
        for (const gguf::tensor_info& t:file.tensors) {
            dev_tensor& dt=tensors.at(t.name);
            uint8_t* dst=weight_arena+dt.arena_offset;
            if (dt.planar_moe) load_planar_moe_tensor(t,dst,device_row_bytes(dt));
            else if (dt.q8_split) load_split_q8_tensor(t,dst);
            else {
                uint64_t done=0;
                while (done<t.payload_bytes) {
                    const uint64_t n=std::min(chunk_bytes,t.payload_bytes-done);
                    if (!src.read(t.payload_offset+done,stage,n)) fail("read weight payload");
                    check_cuda(cudaMemcpy(dst+done,stage,(size_t)n,cudaMemcpyHostToDevice),"weight H2D");
                    done+=n;
                }
            }
            dt.ptr=dst;
        }
        if (staging) cudaFreeHost(staging);
    }
    const dev_tensor& tensor(const std::string& name) const {
        auto it=tensors.find(name); if (it==tensors.end()) fail("missing tensor "+name); return it->second;
    }
    float* tf32(const std::string& name,uint64_t expected) {
        const dev_tensor& dt=tensor(name);
        if (dt.info->type!=(uint32_t)ggml_type::f32) fail(name+" is not f32");
        if (dt.info->elements()!=expected) fail("element mismatch for "+name);
        return (float*)dt.ptr;
    }

    uint8_t* arena_ptr = nullptr;
    size_t arena_size_bytes = 0;

    void allocate_state() {
        const uint64_t nslots=model.hp.cache_slots();
        slots.assign(nslots,{});
        conv_slot_stride=(uint64_t)model.hp.conv_channels()*(C()-1);
        conv_total_floats=conv_slot_stride*nslots;
        uint64_t elem_offset=0,pos_offset=0;
        for (const inkling2::visit& v:model.visits) {
            kv_slot_state& s=slots[v.cache_slot];
            if (s.capacity) fail("duplicate cache slot");
            s.swa=v.attention==inkling2::attn_kind::swa;
            s.capacity=s.swa?ember_swa_ring_capacity(model.hp.n_swa, opt.max_context):opt.max_context;
            s.element_offset=elem_offset; s.position_offset=pos_offset;
            const uint64_t row_bytes=(!s.swa && D()==128)?((uint64_t)KH()*72ull):(uint64_t)kvrows();
            elem_offset+=s.capacity*row_bytes; pos_offset+=s.capacity;
        }
        kv_total_values_each=elem_offset; kv_total_positions=pos_offset;

        if (opt.use_shared_state) {
            const deviceexec::state_view& sh=opt.shared_state;
            if (!sh.conv_state || !sh.kv_k || !sh.kv_v || !sh.kv_pos || !sh.d_token || !sh.d_pos) {
                fail("shared state view has a null pointer");
            }
            if (sh.conv_slot_stride!=conv_slot_stride || sh.conv_total_floats!=conv_total_floats ||
                sh.kv_total_values_each!=kv_total_values_each || sh.kv_total_positions!=kv_total_positions) {
                fail("shared state layout mismatch");
            }
            conv_state=sh.conv_state;
            kv_k=sh.kv_k;
            kv_v=sh.kv_v;
            kv_pos=sh.kv_pos;
        } else {
            const uint64_t ns = (uint64_t)std::max(1, opt.num_streams);
            conv_state=(float*)alloc_bytes(ns*conv_total_floats*4,cat::conv_state);
            kv_k=(uint8_t*)alloc_bytes(ns*kv_total_values_each*sizeof(uint8_t),cat::kv_state);
            kv_v=(uint8_t*)alloc_bytes(ns*kv_total_values_each*sizeof(uint8_t),cat::kv_state);
            kv_pos=(int64_t*)alloc_bytes(ns*kv_total_positions*sizeof(int64_t),cat::state_control);
        }
        if (opt.spec_mode) {
            conv_hist=(float*)alloc_bytes((uint64_t)opt.max_spec_rows*conv_total_floats*sizeof(float),cat::workspace);
        }
    }
    void allocate_activations() {
        const int64_t W=opt.width,e=E(),rank=model.hp.loop_gate_rank;
        const uint64_t bias_cols=(uint64_t)std::max(model.hp.n_swa,model.hp.n_rel_extent)+1;
        const int64_t logit_rows = (opt.num_streams > 1) ? (int64_t)opt.num_streams
                                 : (opt.spec_mode ? (int64_t)opt.max_spec_rows : 1);

        // Persistent across visits / chunks
        cur=af(W*e); prelude=af(W*e); bank_out=af(W*e);
        messages_qkv=af(W*3*e); message_ffn=af(W*e);
        blocks=af(W*max_blocks*e); prelude_blocks=af(W*max_blocks*e); bank=af(W*max_blocks*e);
        padded_logits=af((uint64_t)logit_rows*model.hp.n_vocab_padded);
        if (opt.num_streams <= 1) {
            logits=af((uint64_t)logit_rows*model.hp.n_vocab_unpadded);
        }
        q8_in=ab(W*3*actq(e));
        q8_hidden=ab((uint64_t)logit_rows*actq(e));

        // Shared intra-layer scratch arena: the 4 sequential phases below
        // (chunk boundary, pre-attn/ctrl3, attention, FFN/MoE) never overlap.
        auto al256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
        auto sz_f = [&](uint64_t n) -> uint64_t { return al256(n * sizeof(float)); };
        auto sz_b = [&](uint64_t n) -> uint64_t { return al256(n); };

        // Phase 0: chunk boundary (embed, messages, mixed_out + hidden)
        const uint64_t p0_bytes = std::max<uint64_t>(
            {sz_f(W*e), sz_f(W*4*e), sz_f(W*e) + sz_f(W*e)});
        // Phase 1: pre-attention + loop_ctrl3
        const uint64_t p1_bytes = sz_f(W*3*e) * 7 + sz_f(W*3*rank) + sz_b(W*3*actq(2*e)) + sz_b(W*3*actq(rank));
        // Phase 2: attention + post-attn conv
        const uint64_t p2_bytes = sz_f(W*qrows()) * 4 + sz_f(W*kvrows()) * 6 + sz_f(W*rrows()) * 2
            + sz_f(W*C()*KH()) * 2 + sz_f(W*H()) + sz_f(W*H()*bias_cols)
            + sz_f(W*e) * 2 + sz_b(W*actq(qrows()));
        // Phase 3: FFN / MoE (expert_cols reuses expert_gateup since gateup is dead after situ_quantize)
        const uint64_t expert_buf_sz = std::max<uint64_t>(sz_f(W*XU()*2*FE()), sz_f(W*XU()*e));
        const uint64_t p3_bytes = sz_f(W*e) * 7 + sz_f(W*rank) + sz_b(W*actq(2*e)) + sz_b(W*actq(rank))
            + sz_b(W*actq(e)) + sz_f(W*X()) + sz_b(W*XU()*sizeof(int32_t)) + sz_b(W*XU()*sizeof(float))
            + expert_buf_sz + sz_b(W*XU()*actq(FE()));

        const uint64_t arena_bytes = std::max<uint64_t>({p0_bytes, p1_bytes, p2_bytes, p3_bytes});
        uint8_t* arena = (uint8_t*)alloc_bytes(arena_bytes, cat::activation);
        arena_ptr = arena;
        arena_size_bytes = static_cast<size_t>(arena_bytes);

        auto carve_f = [&](uint64_t& off, uint64_t n) -> float* {
            float* p = reinterpret_cast<float*>(arena + off);
            off += sz_f(n);
            return p;
        };
        auto carve_b = [&](uint64_t& off, uint64_t n) -> uint8_t* {
            uint8_t* p = arena + off;
            off += sz_b(n);
            return p;
        };

        // Carve Phase 0
        { uint64_t o = 0; embed = carve_f(o, W*e); }
        { uint64_t o = 0; messages = carve_f(o, W*4*e); }
        { uint64_t o = 0; mixed_out = carve_f(o, W*e); hidden = carve_f(o, W*e); }

        // Carve Phase 1 (pre-attn + ctrl3)
        {
            uint64_t o = 0;
            mixed3 = carve_f(o, W*3*e);
            input3 = carve_f(o, W*3*e);
            norm3 = carve_f(o, W*3*e);
            ctrl_x3 = carve_f(o, W*3*e);
            ctrl_m3 = carve_f(o, W*3*e);
            ctrl_z3 = carve_f(o, W*3*rank);
            ctrl_gain3 = carve_f(o, W*3*e);
            ctrl_forget3 = carve_f(o, W*3*e);
            q8_ctrl3 = carve_b(o, W*3*actq(2*e));
            q8_ctrlz3 = carve_b(o, W*3*actq(rank));
        }

        // Carve Phase 2 (attention)
        {
            uint64_t o = 0;
            q = carve_f(o, W*qrows()); kk = carve_f(o, W*kvrows()); vv = carve_f(o, W*kvrows()); rel = carve_f(o, W*rrows());
            kdyn = carve_f(o, W*C()*KH()); vdyn = carve_f(o, W*C()*KH());
            kconv = carve_f(o, W*kvrows()); vconv = carve_f(o, W*kvrows());
            qc = carve_f(o, W*qrows()); kc = carve_f(o, W*kvrows()); vc = carve_f(o, W*kvrows()); rc = carve_f(o, W*rrows());
            sinks = carve_f(o, W*H()); bias_table = carve_f(o, W*H()*bias_cols);
            attn = carve_f(o, W*qrows()); gate = carve_f(o, W*qrows());
            q8_gated = carve_b(o, W*actq(qrows()));
            attn_proj = carve_f(o, W*e); snapshot_tmp = carve_f(o, W*e);
        }

        // Carve Phase 3 (FFN / MoE)
        {
            uint64_t o = 0;
            ffn_mixed = carve_f(o, W*e);
            ctrl_x1 = carve_f(o, W*e); ctrl_m1 = carve_f(o, W*e); ctrl_z1 = carve_f(o, W*rank);
            ctrl_gain1 = carve_f(o, W*e); ctrl_forget1 = carve_f(o, W*e);
            q8_ctrl = carve_b(o, W*actq(2*e)); q8_ctrlz = carve_b(o, W*actq(rank));
            normed = carve_f(o, W*e); q8_normed = carve_b(o, W*actq(e));
            router_logits = carve_f(o, W*X());
            router_ids = reinterpret_cast<int32_t*>(carve_b(o, W*XU()*sizeof(int32_t)));
            router_weights = reinterpret_cast<float*>(carve_b(o, W*XU()*sizeof(float)));
            expert_gateup = reinterpret_cast<float*>(arena + o);
            expert_cols = reinterpret_cast<float*>(arena + o);
            o += expert_buf_sz;
            q8_expert_act = carve_b(o, W*XU()*actq(FE()));
            ffn_out = carve_f(o, W*e);
        }

        // Split-K FlashDecoding scratch for M <= 8 spec verify (up to 32 splits * n_head * 8 rows * 132 floats = ~3.24 MB, 16B aligned).
        scores=(float*)alloc_bytes((uint64_t)H()*32*8*132*sizeof(float),cat::workspace);
        union_ids=(int32_t*)ab(128*sizeof(int32_t)); union_count=(int32_t*)ab(sizeof(int32_t));
        use_counts=(int32_t*)ab(128*sizeof(int32_t)); use_list=(int32_t*)ab(128*use_stride*sizeof(int32_t));
        d_visit_sums=(uint64_t*)ab((uint64_t)opt.width*(model.visits.size()+16)*sizeof(uint64_t));
        d_tokens=(int32_t*)ab(std::max<uint64_t>(opt.max_context,(uint64_t)opt.num_streams)*sizeof(int32_t));
        if (opt.spec_mode || opt.num_streams > 1) {
            d_spec_argmax=(int32_t*)ab((uint64_t)logit_rows*sizeof(int32_t));
        }
        if (opt.spec_mode) {
            d_taps4_internal=af((uint64_t)4*opt.max_spec_rows*e);
            d_spec_q_ids=(int32_t*)ab((uint64_t)opt.max_spec_rows*16*sizeof(int32_t));
            d_spec_q_probs=(float*)ab((uint64_t)opt.max_spec_rows*16*sizeof(float));
        }
        if (opt.use_shared_state) {
            d_token=opt.shared_state.d_token;
            d_pos=opt.shared_state.d_pos;
        } else {
            d_token=(int32_t*)ab(sizeof(int32_t));
            d_pos=(int64_t*)ab(sizeof(int64_t));
        }
    }
    void initialize_state() {
        if (opt.use_shared_state) return;  // the owning decode engine initialized state once
        const uint64_t ns = (uint64_t)std::max(1, opt.num_streams);
        check_cuda(cudaMemsetAsync(conv_state,0,ns*conv_total_floats*4,stream),"zero conv");
        check_cuda(cudaMemsetAsync(kv_pos,0xff,ns*kv_total_positions*sizeof(int64_t),stream),"init kv pos");
        check_cuda(cudaMemsetAsync(d_pos,0,sizeof(int64_t),stream),"zero pos");
        check_cuda(cudaMemsetAsync(d_token,0,sizeof(int32_t),stream),"zero token");
        check_cuda(cudaStreamSynchronize(stream),"init sync");
    }

    void copy_rows(const float* srcp,int64_t ss,float* dstp,int64_t ds,int64_t n,int rows) {
        check_cuda(kernels::copy_rows_f32(srcp,ss,dstp,ds,n,rows,stream),"copy rows");
    }
    void copy_contig(const float* srcp,float* dstp,int64_t n,int rows) { copy_rows(srcp,n,dstp,n,n,rows); }
    void quantize_rows(const float* x,int64_t n,int rows,uint8_t* out) {
        check_cuda(kernels::quantize_q8_rows(x,n,rows,out,stream),"quantize rows");
    }

    void gemv_q8_pre_rows(const std::string& name,const uint8_t* act,int64_t act_stride,
                          int64_t in,int64_t out,float* y,int64_t out_stride,int rows) {
        const dev_tensor& dt=tensor(name);
        if ((int64_t)dt.info->ne[0]!=in) fail("q8 input mismatch "+name);
        if (dt.info->type==(uint32_t)ggml_type::q6_k) {
            check_cuda(kernels::gemv_q6_k_rows(dt.ptr,(int64_t)row_bytes(*dt.info),act,act_stride,in,out,y,out_stride,rows,stream),"q6_k rows gemv");
            return;
        }
        if (dt.info->type!=(uint32_t)ggml_type::q8_0) fail(name+" is not q8 or q6_k");
        kernels::q8_rows_seg seg{dt.ptr,act,y,(int)out,act_stride,out_stride};
        check_cuda(kernels::gemv_q8_rows(&seg,1,(int64_t)row_bytes(*dt.info),in,dt.q8_split,rows,stream),"q8 rows gemv");
    }

    void mix_states(const float* state_base,int64_t nblocks,const float* curp,
                    const float* query,float* out,int64_t nq,int rows) {
        if (nblocks<0 || nblocks>=max_blocks) fail("residual block count");
        const float* ptrs[8]={};
        for (int64_t s=0;s<nblocks;++s) {
            const int64_t bi=nblocks-1-s;
            ptrs[s]=state_base+bi*E();
        }
        ptrs[nblocks]=curp;
        check_cuda(kernels::mix_depth_rows(ptrs,(int)nblocks+1,max_blocks*E(),query,out,E(),nq,rows,stream),"mix rows");
    }

    void controller_branch(float* x,const float* message,const std::string& down_name,
                           const std::string& gain_name,const std::string& forget_name,int rows) {
        const int64_t e=E(),rank=model.hp.loop_gate_rank;
        check_cuda(kernels::rms_norm_dual_rows(x,ctrl_x1,message,ctrl_m1,e,1,rows,1e-6f,stream),"ctrl dual rms");
        check_cuda(kernels::quantize_q8_pairs_rows(ctrl_x1,ctrl_m1,e,1,rows,q8_ctrl,stream),"ctrl quantize");
        gemv_q8_pre_rows(down_name,q8_ctrl,actq(2*e),2*e,rank,ctrl_z1,rank,rows);
        quantize_rows(ctrl_z1,rank,rows,q8_ctrlz);
        const dev_tensor& gdt=tensor(gain_name),fdt=tensor(forget_name);
        kernels::q8_rows_seg segs[2]={
            {gdt.ptr,q8_ctrlz,ctrl_gain1,(int)e,actq(rank),e},
            {fdt.ptr,q8_ctrlz,ctrl_forget1,(int)e,actq(rank),e},
        };
        check_cuda(kernels::gemv_q8_rows(segs,2,(int64_t)row_bytes(*gdt.info),rank,gdt.q8_split,rows,stream),"ctrl gates");
        check_cuda(kernels::control_apply_rows(x,message,ctrl_gain1,ctrl_forget1,x,(int64_t)rows*e,stream),"ctrl apply");
    }

    void controller_branches3(float* inputs3,const float* messages3,const std::string& base,int rows) {
        const int64_t e=E(),rank=model.hp.loop_gate_rank;
        check_cuda(kernels::rms_norm_dual_rows(inputs3,ctrl_x3,messages3,ctrl_m3,e,3,rows,1e-6f,stream),"ctrl3 rms");
        check_cuda(kernels::quantize_q8_pairs_rows(ctrl_x3,ctrl_m3,e,3,rows,q8_ctrl3,stream),"ctrl3 quantize");
        static const char* names[3]={"q","k","v"};
        kernels::q8_rows_seg down[3],gates[6];
        const int64_t a2=actq(2*e),az=actq(rank);
        for (int j=0;j<3;++j) {
            const std::string dn=base+"loop_"+names[j]+"_ctrl_down.weight";
            const std::string gn=base+"loop_"+names[j]+"_ctrl_gain.weight";
            const std::string fn=base+"loop_"+names[j]+"_ctrl_forget.weight";
            const dev_tensor &dd=tensor(dn),&gd=tensor(gn),&fd=tensor(fn);
            down[j]={dd.ptr,q8_ctrl3+j*a2,ctrl_z3+j*rank,(int)rank,3*a2,3*rank};
            gates[2*j]={gd.ptr,q8_ctrlz3+j*az,ctrl_gain3+j*e,(int)e,3*az,3*e};
            gates[2*j+1]={fd.ptr,q8_ctrlz3+j*az,ctrl_forget3+j*e,(int)e,3*az,3*e};
        }
        const dev_tensor& d0=tensor(base+"loop_q_ctrl_down.weight");
        check_cuda(kernels::gemv_q8_rows(down,3,(int64_t)row_bytes(*d0.info),2*e,d0.q8_split,rows,stream),"ctrl3 down");
        quantize_rows(ctrl_z3,3*rank,rows,q8_ctrlz3);
        const dev_tensor& g0=tensor(base+"loop_q_ctrl_gain.weight");
        check_cuda(kernels::gemv_q8_rows(gates,6,(int64_t)row_bytes(*g0.info),rank,g0.q8_split,rows,stream),"ctrl3 gates");
        check_cuda(kernels::control_apply_rows(inputs3,messages3,ctrl_gain3,ctrl_forget3,inputs3,(int64_t)rows*3*e,stream),"ctrl3 apply");
    }

    void run_visit(const inkling2::visit& v,const float* message_base,int rows) {
        const uint32_t p=v.physical_layer;
        const bool swa=v.attention==inkling2::attn_kind::swa;
        const int64_t e=E(),qr=qrows(),kvr=kvrows(),rr=rrows();
        const std::string base="blk."+std::to_string(p)+".";
        const int64_t dbgstride=(int64_t)model.visits.size()+16;
        auto dbg=[&](int stage,const float* x,int64_t len){
            if (opt.debug_visit_checksums && v.index==0) {
                for (int row=0; row<rows; ++row) {
                    check_cuda(kernels::checksum_f32_exact(x+(int64_t)row*len,len,
                        d_visit_sums+(int64_t)row*dbgstride+(int64_t)model.visits.size()+stage,stream),"debug stage");
                }
            }
        };
        auto dbgrs=[&](int stage,const float* x,int64_t len,int64_t row_stride){
            if (opt.debug_visit_checksums && v.index==0) {
                for (int row=0; row<rows; ++row) {
                    check_cuda(kernels::checksum_f32_exact(x+(int64_t)row*row_stride,len,
                        d_visit_sums+(int64_t)row*dbgstride+(int64_t)model.visits.size()+stage,stream),"debug stage");
                }
            }
        };
        if (v.controller!=(message_base!=nullptr)) fail("controller/message mismatch");
        const float *in0=nullptr,*in1=nullptr,*in2=nullptr;
        if (p>0) {
            const int64_t nq=swa?1:3;
            float* query=tf32(base+"attn_res_query.weight",(uint64_t)e*nq);
            mix_states(blocks,current_block_count,cur,query,mixed3,nq,rows);
            if (v.controller) {
                if (swa) check_cuda(kernels::broadcast3_rows_f32(mixed3,input3,e,rows,stream),"broadcast3");
                else copy_contig(mixed3,input3,3*e,rows);
                in0=input3; in1=input3+e; in2=input3+2*e;
            } else {
                in0=mixed3; in1=swa?mixed3:mixed3+e; in2=swa?mixed3:mixed3+2*e;
            }
        } else {
            if (v.controller) {
                check_cuda(kernels::broadcast3_rows_f32(cur,input3,e,rows,stream),"broadcast3");
                in0=input3; in1=input3+e; in2=input3+2*e;
            } else in0=in1=in2=cur;
        }
        if (v.controller) controller_branches3(input3,message_base,base,rows);
        const bool dedup=swa && !v.controller;
        if (swa) {
            float* nw=tf32(base+"attn_norm.weight",(uint64_t)e);
            if (dedup) check_cuda(kernels::rms_norm_rows(in0,nw,norm3,e,rows,model.hp.rms_eps,stream),"rms input");
            else check_cuda(kernels::rms_norm_rows(in0,nw,norm3,e,rows*3,model.hp.rms_eps,stream),"rms3 input");
        } else {
            const char* suffix[3]={"attn_q_inp_norm.weight","attn_k_inp_norm.weight","attn_v_inp_norm.weight"};
            float* nw[3];
            for (int j=0;j<3;++j) nw[j]=tf32(base+suffix[j],(uint64_t)e);
            check_cuda(kernels::rms_norm3_multiw_rows(in0,nw[0],nw[1],nw[2],norm3,e,rows,model.hp.rms_eps,stream),"rms multiw");
        }
        const int64_t ae=actq(e);
        if (dedup) quantize_rows(norm3,e,rows,q8_in);
        else quantize_rows(norm3,e,rows*3,q8_in);
        const uint8_t* act0=q8_in;
        const uint8_t* act1=dedup?q8_in:q8_in+ae;
        const uint8_t* act2=dedup?q8_in:q8_in+2*ae;
        const int64_t aistr=dedup?ae:3*ae;

        kernels::q8_rows_seg proj[8]; int nproj=0;
        auto fuse_proj=[&](const std::string& name,const uint8_t* act,int64_t rows_out,float* out){
            const dev_tensor& dt=tensor(name);
            if (dt.info->type!=(uint32_t)ggml_type::q8_0 || (int64_t)dt.info->ne[0]!=e) fail("bad proj "+name);
            proj[nproj++]={dt.ptr,act,out,(int)rows_out,aistr,rows_out};
        };
        fuse_proj(base+"attn_q.weight",act0,qr,q);
        fuse_proj(base+"attn_k.weight",act1,kvr,kk);
        fuse_proj(base+"attn_v.weight",act2,kvr,vv);
        fuse_proj(base+"attn_rel.weight",act0,rr,rel);
        fuse_proj(base+"attn_sink_proj.weight",act0,H(),sinks);
        fuse_proj(base+"attn_gate.weight",act0,qr,gate);
        if (!swa) {
            fuse_proj(base+"attn_k_conv_proj.weight",act1,C()*KH(),kdyn);
            fuse_proj(base+"attn_v_conv_proj.weight",act2,C()*KH(),vdyn);
        }
        static const bool prof_env = (std::getenv("EMBER_PROFILE_PREFILL") != nullptr);
        static const bool prof_spec_env = (std::getenv("EMBER_PROFILE_SPEC") != nullptr);
        const bool prof = (prof_env && (rows == opt.width)) || (prof_spec_env && rows <= 8);
        static double p_proj=0, p_conv1=0, p_cond_bias=0, p_attn=0, p_aout=0, p_mix_ctrl=0, p_router=0, p_gu=0, p_situ=0, p_dn=0, p_post=0;
        static int p_visits = 0;
        auto mark = [&](double& bucket, auto&& fn) {
            if (!prof) { fn(); return; }
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, stream);
            fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            bucket += ms;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        };
        const dev_tensor& qdt=tensor(base+"attn_q.weight");
        mark(p_proj, [&]{ check_cuda(kernels::gemv_q8_rows(proj,nproj,(int64_t)row_bytes(*qdt.info),e,qdt.q8_split,rows,stream),"attention projections"); });
        dbg(1,q,qr); dbg(2,kk,kvr); dbg(3,gate,qr);

        const float* pkdyn=swa?nullptr:kdyn,*pvdyn=swa?nullptr:vdyn;
        const dev_tensor& kcw=tensor(base+"attn_k_conv.weight"),vcw=tensor(base+"attn_v_conv.weight");
        const uint64_t offk = v.cache_slot*conv_slot_stride;
        const uint64_t offv = offk + kvr*(C()-1);
        float* pastk=conv_state+offk;
        float* pastv=conv_state+offv;
        float* histk=record_conv_hist ? (conv_hist+offk) : nullptr;
        float* histv=record_conv_hist ? (conv_hist+offv) : nullptr;
        const bool ms = opt.num_streams > 1;
        const int64_t scs = ms ? (int64_t)conv_total_floats : 0;
        const int64_t sks = ms ? (int64_t)kv_total_values_each : 0;
        const int64_t sps = ms ? (int64_t)kv_total_positions : 0;
        mark(p_conv1, [&]{ check_cuda(kernels::conv_state_rows_commit_pair(kk,pastk,vv,pastv,(const float*)kcw.ptr,pkdyn,
            (const float*)vcw.ptr,pvdyn,C()*KH(),kconv,vconv,KH(),kvr,C(),rows,stream,
            histk,histv,(int64_t)conv_total_floats,scs),"kv conv rows"); });
        dbg(4,kconv,kvr); dbg(5,vconv,kvr);

        float* q_clip=tf32(base+"attn_q_clip.weight",(uint64_t)D()*H());
        float* rel_clip=tf32(base+"attn_rel_clip.weight",(uint64_t)R()*H());
        const kv_slot_state& ks=slots[v.cache_slot];
        const int32_t extent=(int32_t)(swa?model.hp.n_swa:model.hp.n_rel_extent);
        float* rel_bias=tf32(base+"attn_rel_bias.weight",(uint64_t)R()*extent);
        mark(p_cond_bias, [&]{
            check_cuda(kernels::attention_conditioning_rows(q,kconv,vconv,rel,q_clip,rel_clip,qc,kc,vc,rc,
                D(),H(),KH(),R(),model.hp.qk_clip,model.hp.rel_clip,model.hp.rms_eps,!swa,d_pos,
                (float)model.hp.log_scale_floor,model.hp.log_scale_alpha,
                kv_k+ks.element_offset,kv_v+ks.element_offset,kv_pos+ks.position_offset,(int64_t)ks.capacity,rows,stream,
                sks,sps),"conditioning rows");
            check_cuda(kernels::attention_bias_table_rows(rel_bias,rc,sinks,bias_table,R(),extent,H(),d_pos,rows,stream,ms),"bias rows");
        });
        mark(p_attn, [&]{ check_cuda(kernels::attention_scan_rows(qc,kv_k+ks.element_offset,kv_v+ks.element_offset,bias_table,scores,
            attn,gate,q8_gated,d_pos,swa,(int64_t)ks.capacity,model.hp.n_swa,extent,D(),H(),KH(),opt.max_context,rows,stream,
            sks),"attention scan rows"); });
        dbg(6,attn,qr);

        const std::string aout_name=base+"attn_output.weight";
        const dev_tensor& aout=tensor(aout_name);
        mark(p_aout, [&]{ gemv_q8_pre_rows(aout_name,q8_gated,actq(qr),qr,e,attn_proj,e,rows); });
        dbg(7,attn_proj,e);
        const dev_tensor& aconv=tensor(base+"attn_post_conv.weight");
        const uint64_t offa = v.cache_slot*conv_slot_stride+2*kvr*(C()-1);
        float* apast=conv_state+offa;
        float* hista=record_conv_hist ? (conv_hist+offa) : nullptr;
        float* snapshot_dst=nullptr;
        if (v.pushes_block) {
            if (current_block_count>=max_blocks) fail("residual overflow");
            snapshot_dst=blocks+current_block_count*e;
        }
        mark(p_mix_ctrl, [&]{
            check_cuda(kernels::conv_state_rows_commit(attn_proj,apast,(const float*)aconv.ptr,nullptr,0,1,nullptr,
                v.pushes_block?nullptr:cur,v.pushes_block?nullptr:cur,
                v.pushes_block?cur:nullptr,v.pushes_block?snapshot_tmp:nullptr,v.pushes_block?cur:nullptr,e,C(),rows,stream,
                hista,(int64_t)conv_total_floats,scs),"post attn conv");
            if (v.pushes_block) {
                copy_rows(snapshot_tmp,e,snapshot_dst,max_blocks*e,e,rows);
                ++current_block_count;
            }
            float* ffn_query=tf32(base+"ffn_res_query.weight",(uint64_t)e);
            mix_states(blocks,current_block_count,cur,ffn_query,ffn_mixed,1,rows);
            if (v.controller) controller_branch(ffn_mixed,message_ffn,
                base+"loop_ffn_ctrl_down.weight",base+"loop_ffn_ctrl_gain.weight",base+"loop_ffn_ctrl_forget.weight",rows);
            float* ffn_norm=tf32(base+"ffn_norm.weight",(uint64_t)e);
            check_cuda(kernels::rms_norm_rows(ffn_mixed,ffn_norm,normed,e,rows,model.hp.rms_eps,stream),"ffn rms");
            quantize_rows(normed,e,rows,q8_normed);
        });
        const std::string router_weight_name=base+"ffn_gate_inp.weight";
        const dev_tensor& rw=tensor(router_weight_name);
        if (rw.info->type!=(uint32_t)ggml_type::f32) fail("router not f32");
        float* router_bias=tf32(base+"exp_probs_b.bias",(uint64_t)X());
        mark(p_router, [&]{
            check_cuda(kernels::router_matvec_rows((const float*)rw.ptr,normed,router_logits,e,X(),rows,stream),"router matvec");
            if (rows <= 16) {
                check_cuda(kernels::router_topk_and_uses(router_logits,router_bias,X(),(int)XU(),1e-20f,
                    model.hp.expert_weights_scale,router_ids,router_weights,
                    union_ids,union_count,use_list,use_counts,use_stride,rows,stream),"router topk+uses");
            } else {
                check_cuda(kernels::router_topk_rows(router_logits,router_bias,X(),(int)XU(),1e-20f,
                    model.hp.expert_weights_scale,router_ids,router_weights,rows,stream),"router topk");
                check_cuda(kernels::build_expert_uses(router_ids,(int)XU(),rows,union_ids,union_count,use_list,use_counts,use_stride,stream),"expert uses");
            }
        });

        const dev_tensor& gu=tensor(base+"ffn_gate_up_exps.weight"),dn=tensor(base+"ffn_down_exps.weight");
        static const int moe_mma_min_rows = []{
            const char* v = std::getenv("EMBER_MOE_MMA_MIN_ROWS");
            return v ? atoi(v) : 9;
        }();
        const int mb = (rows < moe_mma_min_rows) ? -opt.moe_grid_blocks : opt.moe_grid_blocks;
        mark(p_gu, [&]{
            if (gu.info->type==(uint32_t)ggml_type::mxfp4) {
                check_cuda(kernels::gemv_mxfp4_union(gu.ptr,(int64_t)device_row_bytes(gu),2*FE(),union_ids,union_count,
                    use_list,use_counts,(int)XU(),q8_normed,actq(e),e,false,expert_gateup,opt.moe_grid_blocks,stream),"mxfp4 gu union");
            } else if (gu.info->type==(uint32_t)ggml_type::iq4_nl) {
                check_cuda(kernels::gemv_iq4nl_gateup_union(gu.ptr,(int64_t)device_row_bytes(gu),2*FE(),union_ids,union_count,
                    use_list,use_counts,(int)XU(),q8_normed,actq(e),e,expert_gateup,mb,stream),"iq4 gu union");
            } else {
                check_cuda(kernels::gemv_iq3s_gateup_union(gu.ptr,(int64_t)device_row_bytes(gu),2*FE(),union_ids,union_count,
                    use_list,use_counts,(int)XU(),q8_normed,actq(e),e,expert_gateup,mb,stream),"iq3 union");
            }
        });
        mark(p_situ, [&]{ check_cuda(kernels::situ_quantize_q8_slots(expert_gateup,FE(),(int)XU(),rows,model.hp.situ_beta,
            model.hp.situ_linear_beta,q8_expert_act,stream),"situ q8"); });
        mark(p_dn, [&]{
            if (dn.info->type==(uint32_t)ggml_type::mxfp4) {
                check_cuda(kernels::gemv_mxfp4_union(dn.ptr,(int64_t)device_row_bytes(dn),e,union_ids,union_count,
                    use_list,use_counts,(int)XU(),q8_expert_act,actq(FE()),FE(),true,expert_cols,opt.moe_grid_blocks,stream),"mxfp4 dn union");
            } else {
                check_cuda(kernels::gemv_iq4nl_down_union(dn.ptr,(int64_t)device_row_bytes(dn),e,union_ids,union_count,
                    use_list,use_counts,(int)XU(),q8_expert_act,actq(FE()),FE(),expert_cols,mb,stream),"iq4 union");
            }
        });
        const dev_tensor& fcw=tensor(base+"ffn_post_conv.weight");
        const uint64_t offf = v.cache_slot*conv_slot_stride+(2*kvr+e)*(C()-1);
        float* fpast=conv_state+offf;
        float* histf=record_conv_hist ? (conv_hist+offf) : nullptr;
        mark(p_post, [&]{
            check_cuda(kernels::weighted_expert_sum_rows(expert_cols,router_weights,ffn_out,e,(int)XU(),rows,stream),"expert sum");
            check_cuda(kernels::conv_state_rows_commit(ffn_out,fpast,(const float*)fcw.ptr,nullptr,0,1,nullptr,
                cur,cur,nullptr,nullptr,nullptr,e,C(),rows,stream,
                histf,(int64_t)conv_total_floats,scs),"post ffn conv");
        });
        if (prof && ++p_visits == (int)model.visits.size()) {
            const double tot = p_proj+p_conv1+p_cond_bias+p_attn+p_aout+p_mix_ctrl+p_router+p_gu+p_situ+p_dn+p_post;
            std::fprintf(stderr,
                "[PROF 128-tok chunk] total=%.1fms | proj=%.1f conv1=%.1f cond_bias=%.1f attn=%.1f aout=%.1f mix_ctrl=%.1f router=%.1f moe_gu=%.1f situ=%.1f moe_dn=%.1f post=%.1f\n",
                tot, p_proj, p_conv1, p_cond_bias, p_attn, p_aout, p_mix_ctrl, p_router, p_gu, p_situ, p_dn, p_post);
            p_proj=p_conv1=p_cond_bias=p_attn=p_aout=p_mix_ctrl=p_router=p_gu=p_situ=p_dn=p_post=0;
            p_visits = 0;
        }
        if (opt.debug_visit_checksums) {
            for (int row=0; row<rows; ++row) {
                check_cuda(kernels::checksum_f32_exact(cur+(int64_t)row*e,e,
                    d_visit_sums+(int64_t)row*(model.visits.size()+16)+v.index,stream),"debug visit checksum");
            }
        }
    }

    void maybe_capture_tap(size_t visit_idx, int rows) {
        if (!spec_taps4_dst) return;
        int slot = -1;
        if (visit_idx == 5) slot = 0;
        else if (visit_idx == 23) slot = 1;
        else if (visit_idx == 41) slot = 2;
        if (slot >= 0) {
            const int64_t e = E();
            const int stride = (spec_taps4_stride > 0) ? spec_taps4_stride : rows;
            const int copy_n = (spec_taps4_copy_rows > 0) ? spec_taps4_copy_rows : rows;
            check_cuda(cudaMemcpyAsync(
                spec_taps4_dst + ((int64_t)slot * stride + spec_taps4_dst_off) * e,
                cur + (int64_t)spec_taps4_src_off * e,
                (size_t)copy_n * e * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                "capture spec tap");
        }
    }

    void encode_chunk(int rows,bool output_tail,bool all_row_logits=false,const float* raw_embd_host=nullptr) {
        current_block_count=0;
        const int64_t e=E();
        if (raw_embd_host) {
            // Raw embeddings input (e.g. encoded vision tokens): bypass token_embd_norm (matches inkling2.cpp:387).
            check_cuda(cudaMemcpyAsync(cur, raw_embd_host, (size_t)rows * e * sizeof(float), cudaMemcpyHostToDevice, stream), "raw embd H2D");
        } else {
            const dev_tensor& emb=tensor("token_embd.weight");
            if (emb.info->type == (uint32_t)ggml_type::q6_k) {
                check_cuda(kernels::dequant_embedding_rows_q6_k(emb.ptr,(int64_t)row_bytes(*emb.info),d_tokens,embed,e,rows,stream),"embedding rows q6k");
            } else {
                check_cuda(kernels::dequant_embedding_rows_q8_0(emb.ptr,(int64_t)row_bytes(*emb.info),d_tokens,embed,e,rows,stream),"embedding rows");
            }
            float* tok_norm=tf32("token_embd_norm.weight",(uint64_t)e);
            check_cuda(kernels::rms_norm_rows(embed,tok_norm,cur,e,rows,model.hp.rms_eps,stream),"embedding norm");
        }
        if (opt.debug_visit_checksums) {
            for (int row=0; row<rows; ++row) {
                check_cuda(kernels::checksum_f32_exact(cur+(int64_t)row*e,e,
                    d_visit_sums+(int64_t)row*(model.visits.size()+16)+model.visits.size(),stream),"debug embed checksum");
            }
        }

        size_t visit_index=0;
        auto run_next=[&](const float* msg){
            if (visit_index>=model.visits.size()) fail("visit stream exhausted");
            maybe_capture_tap(visit_index, rows);
            const inkling2::visit& v=model.visits[visit_index++];
            run_visit(v,msg,rows);
        };
        while (visit_index<model.visits.size() && model.visits[visit_index].pass==-1 &&
               model.visits[visit_index].physical_layer<model.hp.loop_start) run_next(nullptr);
        copy_contig(cur,prelude,e,rows);
        const int64_t prelude_block_count=current_block_count;
        copy_rows(blocks,max_blocks*e,prelude_blocks,max_blocks*e,prelude_block_count*e,rows);

        for (uint32_t pass=0;pass<model.hp.loop_count;++pass) {
            int64_t bank_count=0;
            if (pass>0) {
                const int64_t first=prelude_block_count+1;
                if (current_block_count<first) fail("loop bank missing");
                bank_count=current_block_count-first;
                copy_rows(blocks+first*e,max_blocks*e,bank,max_blocks*e,bank_count*e,rows);
                copy_contig(cur,bank_out,e,rows);
                copy_contig(prelude,cur,e,rows);
                copy_rows(prelude_blocks,max_blocks*e,blocks,max_blocks*e,prelude_block_count*e,rows);
                current_block_count=prelude_block_count;
            }
            for (uint32_t ip=model.hp.loop_start;ip<model.hp.loop_end;++ip) {
                if (visit_index>=model.visits.size()) fail("loop visit exhausted");
                const inkling2::visit& v=model.visits[visit_index];
                if (v.pass!=(int32_t)pass || v.physical_layer!=ip) fail("loop visit order");
                const float* pmsg=nullptr;
                if (pass>0) {
                    const std::string qname="blk."+std::to_string(ip)+".loop_msg_query.weight";
                    float* query=tf32(qname,(uint64_t)e*4);
                    mix_states(bank,bank_count,bank_out,query,messages,4,rows);
                    copy_rows(messages,4*e,messages_qkv,3*e,3*e,rows);
                    copy_rows(messages+3*e,4*e,message_ffn,e,e,rows);
                    pmsg=messages_qkv;
                }
                maybe_capture_tap(visit_index, rows);
                ++visit_index;
                run_visit(v,pmsg,rows);
            }
        }
        while (visit_index<model.visits.size()) {
            const inkling2::visit& v=model.visits[visit_index];
            if (v.pass!=-1 || v.physical_layer<model.hp.loop_end) fail("postlude order");
            run_next(nullptr);
        }
        float* out_query=tf32("output_res_query.weight",(uint64_t)e);
        mix_states(blocks,current_block_count,cur,out_query,mixed_out,1,rows);
        float* out_norm=tf32("output_norm.weight",(uint64_t)e);
        check_cuda(kernels::rms_norm_rows(mixed_out,out_norm,hidden,e,rows,model.hp.rms_eps,stream),"output norm");
        if (spec_taps4_dst) {
            const int stride = (spec_taps4_stride > 0) ? spec_taps4_stride : rows;
            const int copy_n = (spec_taps4_copy_rows > 0) ? spec_taps4_copy_rows : rows;
            check_cuda(cudaMemcpyAsync(
                spec_taps4_dst + ((int64_t)3 * stride + spec_taps4_dst_off) * e,
                hidden + (int64_t)spec_taps4_src_off * e,
                (size_t)copy_n * e * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                "capture spec tap 48");
        }
        if (opt.num_streams > 1) {
            quantize_rows(hidden,e,rows,q8_hidden);
            gemv_q8_pre_rows("output.weight",q8_hidden,actq(e),e,model.hp.n_vocab_padded,padded_logits,model.hp.n_vocab_padded,rows);
            check_cuda(kernels::argmax_batched_rows(padded_logits,model.hp.n_vocab_padded,model.hp.n_vocab_unpadded,rows,d_spec_argmax,stream),"argmax streams");
            check_cuda(kernels::add_position(d_pos,1,stream),"add stream pos");
            return;
        }
        if (all_row_logits) {
            quantize_rows(hidden,e,rows,q8_hidden);
            gemv_q8_pre_rows("output.weight",q8_hidden,actq(e),e,model.hp.n_vocab_padded,padded_logits,model.hp.n_vocab_padded,rows);
            check_cuda(kernels::argmax_batched_rows(
                padded_logits, model.hp.n_vocab_padded, model.hp.n_vocab_unpadded,
                rows, d_spec_argmax, stream), "argmax spec batched");
        } else if (output_tail) {
            const int64_t last=(int64_t)rows-1;
            quantize_rows(hidden+last*e,e,1,q8_hidden);
            gemv_q8_pre_rows("output.weight",q8_hidden,actq(e),e,model.hp.n_vocab_padded,padded_logits,model.hp.n_vocab_padded,1);
            check_cuda(kernels::shape_output_logits_row(padded_logits,logits,model.hp.n_vocab_unpadded,
                model.hp.final_logit_softcapping,stream),"shape logits");
            check_cuda(kernels::argmax_low_index_row(logits,d_token,model.hp.n_vocab_unpadded,stream),"argmax");
        }
        check_cuda(kernels::add_position(d_pos,rows,stream),"add position");
    }

    batch_prefill_result prefill(const uint32_t* tokens,size_t n,bool collect_checksums,bool collect_times) {
        if (!n) fail("empty prefill");
        if ((uint64_t)host_position+n>opt.max_context) fail("max_context exhausted");
        if (n>opt.max_context) fail("prompt larger than staging");
        for (size_t i=0;i<n;++i) if (tokens[i]>=model.hp.n_vocab_unpadded) fail("token outside vocab");
        check_cuda(cudaMemcpyAsync(d_tokens,tokens,n*sizeof(uint32_t),cudaMemcpyHostToDevice,stream),"token upload");
        batch_prefill_result r; r.first_position=host_position; r.positions=(int64_t)n;
        std::vector<cudaEvent_t> evs;
        const size_t nchunks=(n+opt.width-1)/opt.width;
        if (collect_times) {
            evs.resize(nchunks+1,nullptr);
            for (cudaEvent_t& ev:evs) check_cuda(cudaEventCreateWithFlags(&ev,cudaEventDefault),"event create");
            check_cuda(cudaEventRecord(evs[0],stream),"chunk event");
        }
        for (size_t c=0;c<nchunks;++c) {
            const size_t base=c*(size_t)opt.width;
            const int rows=(int)std::min((size_t)opt.width,n-base);
            const bool last=c+1==nchunks;
            // The embedding kernel consumes the token array offset for this chunk.
            int32_t* save=d_tokens;
            d_tokens=save+base;
            encode_chunk(rows,last);
            d_tokens=save;
            if (collect_times) check_cuda(cudaEventRecord(evs[c+1],stream),"chunk event");
        }
        check_cuda(cudaStreamSynchronize(stream),"prefill sync");
        check_cuda(cudaMemcpy(&r.seed_token,d_token,sizeof(uint32_t),cudaMemcpyDeviceToHost),"seed copy");
        if (collect_times) {
            r.times.chunk_ms.resize(nchunks);
            for (size_t c=0;c<nchunks;++c) {
                float ms=0; check_cuda(cudaEventElapsedTime(&ms,evs[c],evs[c+1]),"event elapsed");
                r.times.chunk_ms[c]=ms; r.times.total_ms+=ms;
                cudaEventDestroy(evs[c]);
            }
            cudaEventDestroy(evs[nchunks]);
        }
        host_position+=(int64_t)n;
        if (collect_checksums) {
            r.conv_state_checksum=conv_checksum_host();
            r.kv_state_checksum=kv_checksum_host();
            r.logits_checksum=final_logits_checksum_host();
        }
        if (opt.debug_visit_checksums) {
            const size_t nv=model.visits.size();
            r.visit_row_checksums.resize((size_t)opt.width*(nv+16),0);
            check_cuda(cudaMemcpy(r.visit_row_checksums.data(),d_visit_sums,
                r.visit_row_checksums.size()*sizeof(uint64_t),cudaMemcpyDeviceToHost),"copy visit checksums");
        }
        return r;
    }

    batch_prefill_result prefill_with_taps(const uint32_t* tokens, size_t n,
                                           float* out_taps4_tail, int tail_n,
                                           float temperature, float min_p,
                                           uint64_t seed, bool collect_times) {
        if (!n) fail("empty prefill");
        if ((uint64_t)host_position + n > opt.max_context) fail("max_context exhausted");
        if (n > opt.max_context) fail("prompt larger than staging");
        for (size_t i = 0; i < n; ++i) if (tokens[i] >= model.hp.n_vocab_unpadded) fail("token outside vocab");
        check_cuda(cudaMemcpyAsync(d_tokens, tokens, n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "token upload");
        batch_prefill_result r;
        r.first_position = host_position;
        r.positions = (int64_t)n;
        std::vector<cudaEvent_t> evs;
        const size_t nchunks = (n + opt.width - 1) / opt.width;
        if (collect_times) {
            evs.resize(nchunks + 1, nullptr);
            for (cudaEvent_t& ev : evs) check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDefault), "event create");
            check_cuda(cudaEventRecord(evs[0], stream), "chunk event");
        }
        const size_t actual_tail = (out_taps4_tail && tail_n > 0) ? std::min<size_t>(n, (size_t)tail_n) : 0;
        const size_t tail_start = n - actual_tail;
        for (size_t c = 0; c < nchunks; ++c) {
            const size_t base = c * (size_t)opt.width;
            const int rows = (int)std::min((size_t)opt.width, n - base);
            const bool last = (c + 1 == nchunks);
            const size_t ov_s = std::max(base, tail_start);
            const size_t ov_e = std::min(base + (size_t)rows, n);
            if (actual_tail > 0 && ov_s < ov_e) {
                spec_taps4_dst = out_taps4_tail;
                spec_taps4_stride = (int)actual_tail;
                spec_taps4_src_off = (int)(ov_s - base);
                spec_taps4_dst_off = (int)(ov_s - tail_start);
                spec_taps4_copy_rows = (int)(ov_e - ov_s);
            } else {
                spec_taps4_dst = nullptr;
                spec_taps4_stride = 0;
                spec_taps4_src_off = 0;
                spec_taps4_dst_off = 0;
                spec_taps4_copy_rows = 0;
            }
            int32_t* save = d_tokens;
            d_tokens = save + base;
            encode_chunk(rows, last);
            d_tokens = save;
            if (collect_times) check_cuda(cudaEventRecord(evs[c + 1], stream), "chunk event");
        }
        spec_taps4_dst = nullptr;
        spec_taps4_stride = 0;
        spec_taps4_src_off = 0;
        spec_taps4_dst_off = 0;
        spec_taps4_copy_rows = 0;
        if (temperature > 0.0f) {
            check_cuda(kernels::sample_spec_logits_rows(
                padded_logits, model.hp.n_vocab_padded, model.hp.n_vocab_unpadded, 1,
                model.hp.final_logit_softcapping, nullptr, nullptr, nullptr, 0,
                temperature, min_p, seed, d_token, stream), "sample prefill tail");
        }
        check_cuda(cudaStreamSynchronize(stream), "prefill_with_taps sync");
        check_cuda(cudaMemcpy(&r.seed_token, d_token, sizeof(uint32_t), cudaMemcpyDeviceToHost), "seed copy");
        if (collect_times) {
            r.times.chunk_ms.resize(nchunks);
            for (size_t c = 0; c < nchunks; ++c) {
                float ms = 0;
                check_cuda(cudaEventElapsedTime(&ms, evs[c], evs[c + 1]), "event elapsed");
                r.times.chunk_ms[c] = ms;
                r.times.total_ms += ms;
                cudaEventDestroy(evs[c]);
            }
            cudaEventDestroy(evs[nchunks]);
        }
        host_position += (int64_t)n;
        return r;
    }

    batch_prefill_result prefill_embeddings_with_taps(const float* host_embd, size_t n,
                                                      float* out_taps4_tail, int tail_n,
                                                      float temperature, float min_p,
                                                      uint64_t seed, bool collect_times) {
        if (!n || !host_embd) fail("empty embedding prefill");
        if ((uint64_t)host_position + n > opt.max_context) fail("max_context exhausted");
        batch_prefill_result r;
        r.first_position = host_position;
        r.positions = (int64_t)n;
        std::vector<cudaEvent_t> evs;
        const size_t nchunks = (n + opt.width - 1) / opt.width;
        if (collect_times) {
            evs.resize(nchunks + 1, nullptr);
            for (cudaEvent_t& ev : evs) check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDefault), "event create");
            check_cuda(cudaEventRecord(evs[0], stream), "chunk event");
        }
        const size_t actual_tail = (out_taps4_tail && tail_n > 0) ? std::min<size_t>(n, (size_t)tail_n) : 0;
        const size_t tail_start = n - actual_tail;
        const int64_t e = E();
        for (size_t c = 0; c < nchunks; ++c) {
            const size_t base = c * (size_t)opt.width;
            const int rows = (int)std::min((size_t)opt.width, n - base);
            const bool last = (c + 1 == nchunks);
            const size_t ov_s = std::max(base, tail_start);
            const size_t ov_e = std::min(base + (size_t)rows, n);
            if (actual_tail > 0 && ov_s < ov_e) {
                spec_taps4_dst = out_taps4_tail;
                spec_taps4_stride = (int)actual_tail;
                spec_taps4_src_off = (int)(ov_s - base);
                spec_taps4_dst_off = (int)(ov_s - tail_start);
                spec_taps4_copy_rows = (int)(ov_e - ov_s);
            } else {
                spec_taps4_dst = nullptr;
                spec_taps4_stride = 0;
                spec_taps4_src_off = 0;
                spec_taps4_dst_off = 0;
                spec_taps4_copy_rows = 0;
            }
            encode_chunk(rows, last, false, host_embd + base * (size_t)e);
            if (collect_times) check_cuda(cudaEventRecord(evs[c + 1], stream), "chunk event");
        }
        spec_taps4_dst = nullptr;
        spec_taps4_stride = 0;
        spec_taps4_src_off = 0;
        spec_taps4_dst_off = 0;
        spec_taps4_copy_rows = 0;
        if (temperature > 0.0f) {
            check_cuda(kernels::sample_spec_logits_rows(
                padded_logits, model.hp.n_vocab_padded, model.hp.n_vocab_unpadded, 1,
                model.hp.final_logit_softcapping, nullptr, nullptr, nullptr, 0,
                temperature, min_p, seed, d_token, stream), "sample embd prefill tail");
        }
        check_cuda(cudaStreamSynchronize(stream), "prefill_embeddings_with_taps sync");
        check_cuda(cudaMemcpy(&r.seed_token, d_token, sizeof(uint32_t), cudaMemcpyDeviceToHost), "seed copy");
        if (collect_times) {
            r.times.chunk_ms.resize(nchunks);
            for (size_t c = 0; c < nchunks; ++c) {
                float ms = 0;
                check_cuda(cudaEventElapsedTime(&ms, evs[c], evs[c + 1]), "event elapsed");
                r.times.chunk_ms[c] = ms;
                r.times.total_ms += ms;
                cudaEventDestroy(evs[c]);
            }
            cudaEventDestroy(evs[nchunks]);
        }
        host_position += (int64_t)n;
        return r;
    }

    uint64_t conv_checksum_host() const {
        std::vector<float> host((size_t)conv_total_floats);
        check_cuda(cudaMemcpy(host.data(),conv_state,host.size()*4,cudaMemcpyDeviceToHost),"copy conv");
        uint64_t h=1469598103934665603ull;
        for (uint64_t s=0;s<model.hp.cache_slots();++s) {
            const float* p=host.data()+s*conv_slot_stride;
            h^=checksum_mix_exact(fnv1a64_floats_exact(p,conv_slot_stride));
            h*=1099511628211ull;
        }
        return h;
    }
    uint64_t kv_checksum_host() const {
        uint64_t h=1469598103934665603ull;
        std::vector<uint8_t> krow((size_t)kvrows()),vrow((size_t)kvrows());
        const int64_t current_pos=host_position;
        for (uint32_t si=0;si<slots.size();++si) {
            const kv_slot_state& s=slots[si];
            std::vector<int64_t> positions((size_t)s.capacity);
            check_cuda(cudaMemcpy(positions.data(),kv_pos+s.position_offset,positions.size()*sizeof(int64_t),cudaMemcpyDeviceToHost),"copy positions");
            for (uint64_t idx=0;idx<s.capacity;++idx) {
                const int64_t p=positions[(size_t)idx];
                if (p<0 || p>current_pos) continue;
                if (s.swa && current_pos-p>=(int64_t)model.hp.n_swa) continue;
                check_cuda(cudaMemcpy(krow.data(),kv_k+s.element_offset+idx*kvrows(),krow.size(),cudaMemcpyDeviceToHost),"copy k");
                check_cuda(cudaMemcpy(vrow.data(),kv_v+s.element_offset+idx*kvrows(),vrow.size(),cudaMemcpyDeviceToHost),"copy v");
                uint64_t x=(uint64_t)p;
                x^=checksum_mix_exact(fnv1a64_bytes_local(krow.data(),krow.size()));
                x^=checksum_mix_exact(fnv1a64_bytes_local(vrow.data(),vrow.size()))<<1;
                h^=checksum_mix_exact(x); h*=1099511628211ull;
            }
        }
        return h;
    }
    uint64_t final_logits_checksum_host() {
        std::vector<float> host((size_t)model.hp.n_vocab_unpadded);
        check_cuda(cudaMemcpy(host.data(),logits,host.size()*4,cudaMemcpyDeviceToHost),"copy logits");
        return fnv1a64_floats_exact(host.data(),host.size());
    }
    uint32_t final_argmax_host() {
        uint32_t x=0; check_cuda(cudaMemcpy(&x,d_token,sizeof(uint32_t),cudaMemcpyDeviceToHost),"copy token"); return x;
    }

    void ensure_spec_graph(int M) {
        if (spec_graph_execs[M]) return;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "spec graph begin");
        spec_taps4_dst = d_taps4_internal;
        record_conv_hist = true;
        encode_chunk(M, true, true);
        record_conv_hist = false;
        spec_taps4_dst = nullptr;
        cudaError_t err = cudaStreamEndCapture(stream, &spec_graphs[M]);
        if (err != cudaSuccess) {
            cudaStreamEndCapture(stream, &spec_graphs[M]);
            fail(std::string("spec graph end: ") + cudaGetErrorString(err));
        }
        // Enable Blackwell sm_120a Programmatic Dependent Launch (PDL) on all graph kernel nodes.
        size_t num_nodes = 0;
        if (cudaGraphGetNodes(spec_graphs[M], nullptr, &num_nodes) == cudaSuccess && num_nodes > 0) {
            std::vector<cudaGraphNode_t> nodes(num_nodes);
            if (cudaGraphGetNodes(spec_graphs[M], nodes.data(), &num_nodes) == cudaSuccess) {
                cudaLaunchAttributeValue attr_val{};
                attr_val.programmaticStreamSerializationAllowed = 1;
                for (cudaGraphNode_t node : nodes) {
                    cudaGraphNodeType ntype{};
                    if (cudaGraphNodeGetType(node, &ntype) == cudaSuccess && ntype == cudaGraphNodeTypeKernel) {
                        cudaGraphKernelNodeSetAttribute(node, cudaLaunchAttributeProgrammaticStreamSerialization, &attr_val);
                    }
                }
                cudaGetLastError(); // clear any unsupported-attr error on non-PDL nodes
            }
        }
        check_cuda(cudaGraphInstantiate(&spec_graph_execs[M], spec_graphs[M], 0), "spec graph instantiate");
    }

    void verify_spec(const uint32_t* tokens, int M, uint32_t* out_argmax,
                     float* out_taps4_dev, double* out_device_ms,
                     float temperature = 0.0f, float min_p = 0.0f, uint64_t seed = 0,
                     const uint32_t* draft_q_ids = nullptr, const float* draft_q_probs = nullptr,
                     int draft_q_width = 0) {
        if (!opt.spec_mode) fail("verify_spec requires spec_mode=true");
        if (M < 1 || M > opt.max_spec_rows) fail("verify_spec M out of range");
        if ((uint64_t)host_position + M > opt.max_context) fail("verify_spec max_context exhausted");
        static const bool prof_spec = (std::getenv("EMBER_PROFILE_SPEC") != nullptr);
        if (!prof_spec) ensure_spec_graph(M);
        check_cuda(cudaMemcpyAsync(d_tokens, tokens, (size_t)M * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "spec tokens H2D");
        if (out_device_ms) check_cuda(cudaEventRecord(ev_spec0, stream), "rec0");
        if (prof_spec) {
            spec_taps4_dst = d_taps4_internal;
            record_conv_hist = true;
            encode_chunk(M, true, true);
            record_conv_hist = false;
            spec_taps4_dst = nullptr;
        } else {
            check_cuda(cudaGraphLaunch(spec_graph_execs[M], stream), "spec graph launch");
        }
        if (temperature > 0.0f) {
            // tokens[1..M-1] are the draft tokens corresponding to rows 0..M-2.
            const bool use_q = draft_q_ids && draft_q_probs && draft_q_width == 16 && M > 1;
            const int32_t* q_ids_dev = nullptr;
            const float* q_probs_dev = nullptr;
            if (use_q) {
                const size_t qn = (size_t)(M - 1) * 16;
                check_cuda(cudaMemcpyAsync(d_spec_q_ids, draft_q_ids, qn * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "spec q ids H2D");
                check_cuda(cudaMemcpyAsync(d_spec_q_probs, draft_q_probs, qn * sizeof(float), cudaMemcpyHostToDevice, stream), "spec q probs H2D");
                q_ids_dev = d_spec_q_ids;
                q_probs_dev = d_spec_q_probs;
            }
            check_cuda(kernels::sample_spec_logits_rows(
                padded_logits, model.hp.n_vocab_padded, model.hp.n_vocab_unpadded, M,
                model.hp.final_logit_softcapping,
                (M > 1) ? (d_tokens + 1) : nullptr,
                q_ids_dev, q_probs_dev, use_q ? 16 : 0,
                temperature, min_p, seed, d_spec_argmax, stream), "sample spec logits");
        }
        if (out_taps4_dev) {
            check_cuda(cudaMemcpyAsync(out_taps4_dev, d_taps4_internal,
                                       (size_t)4 * M * E() * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                       "copy spec taps");
        }
        if (out_device_ms) check_cuda(cudaEventRecord(ev_spec1, stream), "rec1");
        check_cuda(cudaMemcpyAsync(out_argmax, d_spec_argmax, (size_t)M * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "spec argmax D2H");
        check_cuda(cudaStreamSynchronize(stream), "spec verify sync");
        if (out_device_ms) {
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, ev_spec0, ev_spec1), "spec elapsed");
            *out_device_ms = (double)ms;
        }
        last_spec_rows = M;
        host_position += M;
    }

    void rollback_spec(int accepted_rows, int64_t start_pos) {
        if (!opt.spec_mode) fail("rollback_spec requires spec_mode=true");
        if (accepted_rows < 1 || accepted_rows > last_spec_rows) fail("rollback_spec invalid accepted_rows");
        if (accepted_rows < last_spec_rows) {
            check_cuda(cudaMemcpyAsync(conv_state, conv_hist + (int64_t)(accepted_rows - 1) * conv_total_floats,
                                       conv_total_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                       "rollback conv_state");
            const int64_t new_pos = start_pos + accepted_rows;
            check_cuda(cudaMemcpyAsync(d_pos, &new_pos, sizeof(int64_t), cudaMemcpyHostToDevice, stream), "rollback d_pos");
            host_position = new_pos;
        }
    }

    void ensure_stream_graph() {
        if (stream_graph_exec) return;
        const int B = opt.num_streams;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "stream graph begin");
        encode_chunk(B, true, false);
        cudaError_t err = cudaStreamEndCapture(stream, &stream_graph);
        if (err != cudaSuccess) {
            cudaStreamEndCapture(stream, &stream_graph);
            fail(std::string("stream graph end: ") + cudaGetErrorString(err));
        }
        size_t num_nodes = 0;
        if (cudaGraphGetNodes(stream_graph, nullptr, &num_nodes) == cudaSuccess && num_nodes > 0) {
            std::vector<cudaGraphNode_t> nodes(num_nodes);
            if (cudaGraphGetNodes(stream_graph, nodes.data(), &num_nodes) == cudaSuccess) {
                cudaLaunchAttributeValue attr_val{};
                attr_val.programmaticStreamSerializationAllowed = 1;
                for (cudaGraphNode_t node : nodes) {
                    cudaGraphNodeType ntype{};
                    if (cudaGraphNodeGetType(node, &ntype) == cudaSuccess && ntype == cudaGraphNodeTypeKernel) {
                        cudaGraphKernelNodeSetAttribute(node, cudaLaunchAttributeProgrammaticStreamSerialization, &attr_val);
                    }
                }
                cudaGetLastError();
            }
        }
        check_cuda(cudaGraphInstantiate(&stream_graph_exec, stream_graph, 0), "stream graph instantiate");
    }

    void step_streams(const uint32_t* in_tokens, uint32_t* out_argmax, double* out_device_ms) {
        if (opt.num_streams <= 1) fail("step_streams requires num_streams > 1");
        if ((uint64_t)host_position + 1 > opt.max_context) fail("step_streams max_context exhausted");
        const int B = opt.num_streams;
        ensure_stream_graph();
        check_cuda(cudaMemcpyAsync(d_tokens, in_tokens, (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "stream tokens H2D");
        if (out_device_ms) check_cuda(cudaEventRecord(ev_spec0, stream), "srec0");
        check_cuda(cudaGraphLaunch(stream_graph_exec, stream), "stream graph launch");
        if (out_device_ms) check_cuda(cudaEventRecord(ev_spec1, stream), "srec1");
        if (out_argmax) {
            check_cuda(cudaMemcpyAsync(out_argmax, d_spec_argmax, (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "stream argmax D2H");
        }
        check_cuda(cudaStreamSynchronize(stream), "stream step sync");
        if (out_device_ms) {
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, ev_spec0, ev_spec1), "stream elapsed");
            *out_device_ms = (double)ms;
        }
        host_position += 1;
    }

    void step_streams_feedback(uint32_t* out_argmax, double* out_device_ms) {
        if (opt.num_streams <= 1) fail("step_streams_feedback requires num_streams > 1");
        if ((uint64_t)host_position + 1 > opt.max_context) fail("step_streams_feedback max_context exhausted");
        const int B = opt.num_streams;
        ensure_stream_graph();
        check_cuda(cudaMemcpyAsync(d_tokens, d_spec_argmax, (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToDevice, stream), "stream feedback D2D");
        if (out_device_ms) check_cuda(cudaEventRecord(ev_spec0, stream), "srec0");
        check_cuda(cudaGraphLaunch(stream_graph_exec, stream), "stream graph launch");
        if (out_device_ms) check_cuda(cudaEventRecord(ev_spec1, stream), "srec1");
        if (out_argmax) {
            check_cuda(cudaMemcpyAsync(out_argmax, d_spec_argmax, (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "stream argmax D2H");
        }
        check_cuda(cudaStreamSynchronize(stream), "stream fb sync");
        if (out_device_ms) {
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, ev_spec0, ev_spec1), "stream elapsed");
            *out_device_ms = (double)ms;
        }
        host_position += 1;
    }

    const uint8_t* weight_ptr(const std::string& name, int64_t* rb_out, bool* split_out, bool* q6k_out) const {
        const dev_tensor& dt = tensor(name);
        if (rb_out) *rb_out = (int64_t)row_bytes(*dt.info);
        if (split_out) *split_out = dt.q8_split;
        if (q6k_out) *q6k_out = (dt.info->type == (uint32_t)ggml_type::q6_k);
        return dt.ptr;
    }

    void set_position(int64_t position) {
        if (!opt.use_shared_state) fail("set_position requires shared decode state");
        if (position<0 || (uint64_t)position>opt.max_context) fail("set_position outside max_context");
        host_position=position;
    }
};

batched_engine::batched_engine(const inkling2::logical_model& model,const gguf::file& file,
                               const gguf::source& src,batch_options opt)
    : p_(new impl(model,file,src,opt)) {}
batched_engine::~batched_engine()=default;
batch_prefill_result batched_engine::prefill(const uint32_t* tokens,size_t n,bool collect_checksums,bool collect_times) {
    return p_->prefill(tokens,n,collect_checksums,collect_times);
}
batch_prefill_result batched_engine::prefill_with_taps(const uint32_t* tokens,size_t n,float* out_taps4_tail,int tail_n,float temperature,float min_p,uint64_t seed,bool collect_times) {
    return p_->prefill_with_taps(tokens,n,out_taps4_tail,tail_n,temperature,min_p,seed,collect_times);
}
batch_prefill_result batched_engine::prefill_embeddings_with_taps(const float* host_embd,size_t n,float* out_taps4_tail,int tail_n,float temperature,float min_p,uint64_t seed,bool collect_times) {
    return p_->prefill_embeddings_with_taps(host_embd,n,out_taps4_tail,tail_n,temperature,min_p,seed,collect_times);
}
void batched_engine::verify_spec(const uint32_t* tokens,int M,uint32_t* out_argmax,float* out_taps4_dev,double* out_device_ms,float temperature,float min_p,uint64_t seed,const uint32_t* draft_q_ids,const float* draft_q_probs,int draft_q_width) {
    p_->verify_spec(tokens,M,out_argmax,out_taps4_dev,out_device_ms,temperature,min_p,seed,draft_q_ids,draft_q_probs,draft_q_width);
}
void batched_engine::rollback_spec(int accepted_rows,int64_t start_pos) {
    p_->rollback_spec(accepted_rows,start_pos);
}
const float* batched_engine::spec_taps4_device() const {
    return p_->d_taps4_internal;
}
void batched_engine::step_streams(const uint32_t* in_tokens,uint32_t* out_argmax,double* out_device_ms) {
    p_->step_streams(in_tokens,out_argmax,out_device_ms);
}
void batched_engine::step_streams_feedback(uint32_t* out_argmax,double* out_device_ms) {
    p_->step_streams_feedback(out_argmax,out_device_ms);
}
const uint8_t* batched_engine::weight_ptr(const std::string& name,int64_t* row_bytes_out,bool* q8_split_out,bool* is_q6k_out) const {
    return p_->weight_ptr(name,row_bytes_out,q8_split_out,is_q6k_out);
}
void* batched_engine::cuda_stream() const { return (void*)p_->stream; }
void* batched_engine::scratch_arena() const { return (void*)p_->arena_ptr; }
size_t batched_engine::scratch_arena_bytes() const { return p_->arena_size_bytes; }
const batch_memory_report& batched_engine::memory() const { return p_->mem; }
int64_t batched_engine::position() const { return p_->host_position; }
void batched_engine::set_position(int64_t position) { p_->set_position(position); }
uint64_t batched_engine::conv_checksum_host() const { return p_->conv_checksum_host(); }
uint64_t batched_engine::kv_checksum_host() const { return p_->kv_checksum_host(); }
uint64_t batched_engine::final_logits_checksum_host() { return p_->final_logits_checksum_host(); }
uint32_t batched_engine::final_argmax_host() { return p_->final_argmax_host(); }
std::string batched_engine::build_summary() const {
    std::ostringstream ss;
    ss<<"weights="<<p_->mem.weight_bytes<<" kv="<<p_->mem.kv_bytes<<" conv="<<p_->mem.conv_bytes
      <<" act="<<p_->mem.activation_bytes<<" workspace="<<p_->mem.workspace_bytes<<" total="<<p_->mem.total_device_bytes;
    return ss.str();
}

} // namespace ember::prefill
