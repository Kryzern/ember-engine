// ember::serving — serving driver core implementation. See serve_engine.hpp for the contract.
#include "serve_engine.hpp"

#include "gguf_tokenizer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace ember::serving {

namespace {
uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}
} // namespace

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

ServeEngine::ServeEngine() = default;
ServeEngine::~ServeEngine() {
    if (d_taps4_) { cudaFree(d_taps4_); d_taps4_ = nullptr; }
}

void ServeEngine::open(const std::string& model_path, Options opt) {
    if (opt.batched_prefill && opt.prefill_width != 32 && opt.prefill_width != 64 &&
        opt.prefill_width != 128 && opt.prefill_width != 256 && opt.prefill_width != 512 &&
        opt.prefill_width != 768 && opt.prefill_width != 1024) {
        throw std::runtime_error("serving: prefill_width must be 32, 64, 128, 256, 512, 768 or 1024");
    }
    opt_ = opt;
    model_path_ = model_path;

    const double t0 = now_ms();
    src_.reset(new ember::gguf::file_source(model_path));
    if (!src_->is_open()) throw std::runtime_error("serving: cannot open model: " + model_path);
    ember::gguf::error ge;
    gf_.reset(new ember::gguf::file(ember::gguf::parse(*src_, ge)));
    if (ge) {
        throw std::runtime_error("serving: GGUF parse failed: " +
                                 std::string(ember::gguf::errc_name(ge.code)) + ": " + ge.detail);
    }
    ember::inkling2::xerror xe;
    logical_ = ember::inkling2::extract(*gf_, xe);
    if (xe) {
        throw std::runtime_error("serving: Inkling2 extraction failed: " +
                                 std::string(ember::inkling2::xerr_name(xe.code)) + ": " + xe.detail);
    }
    has_model_ = true;
    artifact_load_ms_ = now_ms() - t0;

    const double t1 = now_ms();
    tokenizer_ = make_tokenizer_from_gguf(*gf_);
    const std::string tpl_source = chat_template_source(*gf_);
    if (!tpl_source.empty()) template_ = ember::text::JinjaTemplate(tpl_source);
    tokenizer_build_ms_ = now_ms() - t1;
}

void ServeEngine::start() {
    if (!has_model_) throw std::runtime_error("serving: open() must precede start()");
    const double t0 = now_ms();
    // The batched engine borrows decode-owned memory. Destroy the borrower before replacing
    // the owner, and destroy the old owner before paying the new weight-upload cost.
    if (d_taps4_) { cudaFree(d_taps4_); d_taps4_ = nullptr; }
    vision_.reset();
    drafter_.reset();
    prefill_engine_.reset();
    engine_.reset();

    ember::deviceexec::options dopt;
    dopt.max_context = opt_.max_context;
    dopt.use_graph = opt_.use_graph;
    // State checksums copy the entire conv/KV state to the host every step — orders of
    // magnitude more expensive than the step itself. They are a debugging facility and stay
    // off in serving; the logits FNV (computed inside the classic step) is the validation
    // channel, used only in validation_mode.
    dopt.collect_state_checksums = false;
    dopt.verbose_loading = opt_.verbose_loading;
    engine_.reset(new ember::deviceexec::gpu_engine(logical_, *gf_, *src_, dopt));
    engine_->set_fast_sync_mode(opt_.fast_sync_stream ? ember::deviceexec::fast_sync_mode::stream_sync
                                                    : ember::deviceexec::fast_sync_mode::spin_poll);

    const bool use_dspark = !opt_.draft_model_path.empty() && !opt_.validation_mode;
    const bool need_batched = use_dspark || (opt_.batched_prefill &&
        (!opt_.validation_mode || opt_.validate_batched_handoff));
    if (need_batched) {
        ember::prefill::batch_options bopt;
        bopt.max_context = opt_.max_context;
        bopt.width = opt_.prefill_width;
        bopt.verbose_loading = opt_.verbose_loading;
        bopt.use_shared_weights = true;
        bopt.shared_weight_tensors = engine_->export_weight_table().tensors;
        bopt.use_shared_state = true;
        bopt.shared_state = engine_->export_state_view();
        if (use_dspark) {
            bopt.spec_mode = true;
            bopt.max_spec_rows = 8;
        }
        prefill_engine_.reset(new ember::prefill::batched_engine(logical_, *gf_, *src_, bopt));
        prefill_engine_->set_position(0);
    }
    if (use_dspark) {
        int64_t embd_rb = 0, lm_rb = 0;
        bool lm_split = false, lm_q6k = false, embd_q6k = false;
        const uint8_t* embd_ptr = prefill_engine_->weight_ptr("token_embd.weight", &embd_rb, nullptr, &embd_q6k);
        const float* embd_norm_ptr = reinterpret_cast<const float*>(
            prefill_engine_->weight_ptr("token_embd_norm.weight", nullptr, nullptr));
        const uint8_t* lm_ptr = prefill_engine_->weight_ptr("output.weight", &lm_rb, &lm_split, &lm_q6k);
        ember::spec::dspark_options sopt;
        sopt.max_context = opt_.max_context;
        sopt.max_block = 8;
        drafter_.reset(new ember::spec::dspark_drafter(
            opt_.draft_model_path, embd_ptr, embd_rb, embd_norm_ptr, lm_ptr, lm_rb, lm_split,
            logical_.hp.n_vocab_padded, logical_.hp.n_vocab_unpadded,
            prefill_engine_->cuda_stream(), sopt, lm_q6k, embd_q6k));
        if (cudaMalloc(&d_taps4_, (size_t)4 * 256 * logical_.hp.n_embd * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("serving: cudaMalloc d_taps4 failed");
        }
    }
    if (!opt_.mmproj_path.empty()) {
        if (!prefill_engine_) throw std::runtime_error("serving: --mmproj requires batched prefill");
        vision_.reset(new ember::vision::Inkling2Vision(opt_.mmproj_path, prefill_engine_->cuda_stream()));
    }

    fed_.clear();
    fed_images_.clear();
    last_output_ = 0;
    has_output_ = false;
    engine_construct_ms_ = now_ms() - t0;
    ++engine_construct_count_;
}

void ServeEngine::reset() {
    // Fast in-place state reset (~0.1 ms instead of reloading 13.4 GB weights from disk!).
    if (engine_) {
        const auto sh = engine_->export_state_view();
        cudaStream_t st = prefill_engine_ ? static_cast<cudaStream_t>(prefill_engine_->cuda_stream()) : nullptr;
        if (sh.conv_state && sh.conv_total_floats > 0) {
            cudaMemsetAsync(sh.conv_state, 0, sh.conv_total_floats * sizeof(float), st);
        }
        if (sh.kv_pos && sh.kv_total_positions > 0) {
            cudaMemsetAsync(sh.kv_pos, 0xff, sh.kv_total_positions * sizeof(int64_t), st);
        }
        if (sh.d_pos) cudaMemsetAsync(sh.d_pos, 0, sizeof(int64_t), st);
        if (sh.d_token) cudaMemsetAsync(sh.d_token, 0, sizeof(int32_t), st);
        cudaStreamSynchronize(st);
        engine_->adopt_external_position(0);
        if (prefill_engine_) prefill_engine_->set_position(0);
        fed_.clear();
        fed_images_.clear();
        last_output_ = 0;
        has_output_ = false;
        ckpts_.clear();
        return;
    }
    if (d_taps4_) { cudaFree(d_taps4_); d_taps4_ = nullptr; }
    vision_.reset();
    drafter_.reset();
    prefill_engine_.reset();
    engine_.reset();
    start();
}

StepRecord ServeEngine::feed(uint32_t token) {
    if (!engine_) throw std::runtime_error("serving: engine not started");
    const double t0 = now_ms();
    StepRecord rec;
    if (opt_.validation_mode) {
        ember::deviceexec::step_result r = engine_->step(token);
        rec.position = r.position;
        rec.next_token = r.next_token;
        rec.logits_fnv = r.logits_checksum;
        rec.conv_fnv = r.conv_state_checksum;
        rec.kv_fnv = r.kv_state_checksum;
        rec.device_ms = r.device_ms;
        last_output_ = r.next_token;
    } else {
        ember::deviceexec::fast_step_result r = engine_->step_fast(token);
        rec.position = r.position;
        rec.next_token = r.next_token;
        rec.logits_fnv = 0;  // fast path carries no validation channel
        rec.device_ms = r.device_ms;
        last_output_ = r.next_token;
    }
    const double wall = now_ms() - t0;
    fed_.push_back(token);
    has_output_ = true;
    rec.input_token = token;
    rec.feed_wall_ms = wall;
    return rec;
}

std::vector<StepRecord> ServeEngine::prefill(const std::vector<int32_t>& ids,
                                             float temperature, float min_p,
                                             uint64_t rng_seed) {
    if (ids.empty()) throw std::runtime_error("serving: cannot prefill an empty prompt");
    if (fed_.size() + ids.size() > opt_.max_context) {
        throw std::runtime_error("serving: prompt does not fit max_context");
    }
    for (int32_t id : ids) {
        if (id < 0) throw std::runtime_error("serving: negative token id in prompt");
    }
    const bool use_batched = opt_.batched_prefill &&
        (!opt_.validation_mode || opt_.validate_batched_handoff);
    if (opt_.validation_mode && !use_batched) {
        std::vector<StepRecord> out;
        out.reserve(ids.size());
        for (int32_t id : ids) {
            out.push_back(feed(static_cast<uint32_t>(id)));
        }
        return out;
    }

    std::vector<uint32_t> utokens(ids.begin(), ids.end());

    if (drafter_) {
        if (!prefill_engine_) throw std::runtime_error("serving: batched engine unavailable for DSpark");
        int64_t pos = static_cast<int64_t>(fed_.size());
        prefill_engine_->set_position(pos);
        const double t0 = now_ms();
        std::vector<StepRecord> out(ids.size());
        uint32_t seed_tok = 0;
        // Wide-chunk prefill across the entire prompt, capturing DFlash 2 context taps
        // directly on the trailing 256-token window (eliminates 32x8 verify_spec recompute).
        const size_t tap_tail = 256;
        const size_t actual_tail = std::min<size_t>(tap_tail, utokens.size());
        ember::prefill::batch_prefill_result br = prefill_engine_->prefill_with_taps(
            utokens.data(), utokens.size(), d_taps4_, static_cast<int>(actual_tail),
            temperature, min_p, rng_seed ^ 0x5eed5eed5eed5eedull, true);
        const int64_t tail_start_pos = pos + static_cast<int64_t>(utokens.size() - actual_tail);
        const int64_t E = static_cast<int64_t>(logical_.hp.n_embd);
        for (size_t t = 0; t < actual_tail; t += 8) {
            const int chunk = static_cast<int>(std::min<size_t>(8, actual_tail - t));
            drafter_->ingest_taps(d_taps4_ + static_cast<int64_t>(t) * E, chunk,
                                  tail_start_pos + static_cast<int64_t>(t),
                                  static_cast<int>(actual_tail));
        }
        cudaStreamSynchronize(static_cast<cudaStream_t>(prefill_engine_->cuda_stream()));
        seed_tok = br.seed_token;
        const double per_tok_dev = br.times.total_ms / static_cast<double>(ids.size());
        for (size_t j = 0; j < utokens.size(); ++j) {
            StepRecord& rec = out[j];
            rec.position = pos + static_cast<int64_t>(j);
            rec.input_token = utokens[j];
            rec.next_token = 0;
            rec.logits_fnv = 0;
            rec.device_ms = per_tok_dev;
        }
        pos += static_cast<int64_t>(utokens.size());
        const double batch_wall = now_ms() - t0;
        const double per_tok_wall = batch_wall / static_cast<double>(ids.size());
        for (StepRecord& rec : out) rec.feed_wall_ms = per_tok_wall;
        out.back().next_token = seed_tok;
        engine_->adopt_external_position(pos);
        for (int32_t id : ids) fed_.push_back(static_cast<uint32_t>(id));
        last_output_ = seed_tok;
        has_output_ = true;
        return out;
    }

    if (use_batched) {
        if (!prefill_engine_) throw std::runtime_error("serving: batched prefill engine unavailable");
        if (engine_->position() != static_cast<int64_t>(fed_.size())) {
            throw std::runtime_error("serving: decode host position diverged from token stream");
        }
        prefill_engine_->set_position(static_cast<int64_t>(fed_.size()));

        const double t0 = now_ms();
        const bool collect_state = opt_.validate_batched_handoff || opt_.prefill_state_check;
        ember::prefill::batch_prefill_result br =
            prefill_engine_->prefill(utokens.data(), utokens.size(), collect_state, true);
        const double batch_wall = now_ms() - t0;
        engine_->adopt_external_position(static_cast<int64_t>(fed_.size() + ids.size()));

        std::vector<StepRecord> out(ids.size());
        const double per_tok_wall = batch_wall / static_cast<double>(ids.size());
        size_t index = 0;
        for (size_t c = 0; index < ids.size(); ++c) {
            const size_t remaining = ids.size() - index;
            const size_t rows = std::min(static_cast<size_t>(opt_.prefill_width), remaining);
            double per_tok_device = 0.0;
            if (c < br.times.chunk_ms.size() && rows != 0) {
                per_tok_device = static_cast<double>(br.times.chunk_ms[c]) / static_cast<double>(rows);
            } else if (!ids.empty()) {
                per_tok_device = br.times.total_ms / static_cast<double>(ids.size());
            }
            for (size_t j = 0; j < rows; ++j, ++index) {
                StepRecord& rec = out[index];
                rec.position = br.first_position + static_cast<int64_t>(index);
                rec.input_token = static_cast<uint32_t>(ids[index]);
                rec.next_token = 0;
                rec.logits_fnv = 0;
                rec.device_ms = per_tok_device;
                rec.feed_wall_ms = per_tok_wall;
            }
        }
        out.back().next_token = br.seed_token;
        if (collect_state) {
            out.back().logits_fnv = br.logits_checksum;
            out.back().conv_fnv = br.conv_state_checksum;
            out.back().kv_fnv = br.kv_state_checksum;
        }

        for (int32_t id : ids) fed_.push_back(static_cast<uint32_t>(id));
        last_output_ = br.seed_token;
        has_output_ = true;
        return out;
    }

    // serial production fallback: pipelined exact prefill — same device execution per token,
    // but no per-step host round trip. The device work is launched back-to-back;
    // one synchronization at the end.
    const double t0 = now_ms();
    std::vector<float> step_ms;
    ember::deviceexec::fast_step_result r = engine_->prefill_batch(utokens.data(), utokens.size(), &step_ms, opt_.prefill_skip_dead_tail);
    const double batch_wall = now_ms() - t0;

    std::vector<StepRecord> out;
    out.reserve(ids.size());
    const int64_t base_pos = r.position - static_cast<int64_t>(ids.size()) + 1;
    for (size_t i = 0; i < ids.size(); ++i) {
        StepRecord rec;
        rec.position = base_pos + static_cast<int64_t>(i);
        rec.input_token = static_cast<uint32_t>(ids[i]);
        rec.next_token = 0;  // intermediate prefill outputs are unobserved in both modes
        rec.logits_fnv = 0;
        rec.device_ms = i < step_ms.size() ? step_ms[i] : 0.0;
        rec.feed_wall_ms = 0.0;  // per-step wall is meaningless in pipelined mode; see below
        out.push_back(rec);
    }
    // honest accounting: attribute the whole batch wall proportionally per token in the
    // records so sums remain correct, but never claim a per-step wall was measured.
    const double per_tok_wall = ids.empty() ? 0.0 : batch_wall / static_cast<double>(ids.size());
    for (StepRecord& rec : out) rec.feed_wall_ms = per_tok_wall;
    out.back().next_token = r.next_token;
    if (opt_.prefill_state_check) {
        const ember::deviceexec::state_checksum_report scr = engine_->state_checksums_host();
        out.back().logits_fnv = scr.logits;
        out.back().conv_fnv = scr.conv;
        out.back().kv_fnv = scr.kv;
    }

    for (int32_t id : ids) fed_.push_back(static_cast<uint32_t>(id));
    last_output_ = r.next_token;
    has_output_ = true;
    return out;
}

std::vector<StepRecord> ServeEngine::prefill_multimodal(const std::vector<int32_t>& ids,
                                                        const std::vector<std::string>& image_urls,
                                                        float temperature, float min_p,
                                                        uint64_t rng_seed) {
    if (image_urls.empty()) return prefill(ids, temperature, min_p, rng_seed);
    if (!vision_) throw std::runtime_error("serving: image input received but server was started without --mmproj");
    if (!prefill_engine_) throw std::runtime_error("serving: batched prefill engine unavailable for multimodal");

    // Find placeholder token id for <|unused_200054|>
    ember::text::EncodeOptions eopt;
    eopt.parse_special = true;
    eopt.add_specials = false;
    const std::vector<int32_t> ph = tokenizer_->encode("<|unused_200054|>", eopt);
    const int32_t placeholder_id = ph.empty() ? 200054 : ph[0];

    static const int max_pixels = []{
        const char* v = std::getenv("EMBER_VISION_MAX_PIXELS");
        return v ? std::atoi(v) : (800 * 600);
    }();

    // Split prompt into alternating text spans and encoded image embeddings
    struct Span {
        bool is_image = false;
        uint64_t url_hash = 0;
        std::vector<int32_t> tokens;
        ember::vision::EncodedImage img;
    };
    std::vector<Span> spans;
    std::vector<int32_t> cur_toks;
    size_t img_idx = 0;
    for (int32_t id : ids) {
        if (id == placeholder_id && img_idx < image_urls.size()) {
            if (!cur_toks.empty()) {
                Span sp; sp.is_image = false; sp.tokens = std::move(cur_toks); cur_toks.clear();
                spans.push_back(std::move(sp));
            }
            const std::string& url = image_urls[img_idx++];
            const std::vector<uint8_t> raw = ember::vision::Inkling2Vision::decode_image_url(url);
            Span sp;
            sp.is_image = true;
            sp.url_hash = fnv1a64(url);
            sp.img = vision_->encode_image_bytes(raw.data(), raw.size(), max_pixels,
                                                 prefill_engine_->scratch_arena(),
                                                 prefill_engine_->scratch_arena_bytes());
            std::fprintf(stderr, "[vision] image %zu: %dx%d patches -> %d tokens (decode %.1f ms, cuda %.1f ms)\n",
                         img_idx, sp.img.width_patches, sp.img.height_patches, sp.img.n_tokens,
                         sp.img.decode_ms, sp.img.encode_ms);
            std::fflush(stderr);
            spans.push_back(std::move(sp));
        } else {
            cur_toks.push_back(id);
        }
    }
    if (!cur_toks.empty()) {
        Span sp; sp.is_image = false; sp.tokens = std::move(cur_toks);
        spans.push_back(std::move(sp));
    }

    size_t total_n = 0;
    for (const Span& sp : spans) total_n += sp.is_image ? (size_t)sp.img.n_tokens : sp.tokens.size();
    if (fed_.size() + total_n > opt_.max_context) {
        throw std::runtime_error("serving: multimodal prompt exceeds max_context");
    }

    std::vector<StepRecord> all_out;
    all_out.reserve(total_n);
    const int64_t E = static_cast<int64_t>(logical_.hp.n_embd);
    for (size_t si = 0; si < spans.size(); ++si) {
        const bool is_last = (si + 1 == spans.size());
        const Span& sp = spans[si];
        if (!sp.is_image) {
            auto recs = prefill(sp.tokens, is_last ? temperature : 0.0f,
                                is_last ? min_p : 0.0f, is_last ? rng_seed : 0);
            all_out.insert(all_out.end(), recs.begin(), recs.end());
        } else {
            int64_t pos = static_cast<int64_t>(fed_.size());
            prefill_engine_->set_position(pos);
            const double t0 = now_ms();
            const size_t n = (size_t)sp.img.n_tokens;
            const size_t actual_tail = drafter_ ? std::min<size_t>(256, n) : 0;
            ember::prefill::batch_prefill_result br = prefill_engine_->prefill_embeddings_with_taps(
                sp.img.embd.data(), n,
                drafter_ ? d_taps4_ : nullptr, (int)actual_tail,
                is_last ? temperature : 0.0f, is_last ? min_p : 0.0f,
                is_last ? (rng_seed ^ 0x5eed5eed5eed5eedull) : 0, true);
            if (drafter_ && actual_tail > 0) {
                const int64_t tail_start_pos = pos + static_cast<int64_t>(n - actual_tail);
                for (size_t t = 0; t < actual_tail; t += 8) {
                    const int chunk = static_cast<int>(std::min<size_t>(8, actual_tail - t));
                    drafter_->ingest_taps(d_taps4_ + static_cast<int64_t>(t) * E, chunk,
                                          tail_start_pos + static_cast<int64_t>(t),
                                          static_cast<int>(actual_tail));
                }
                cudaStreamSynchronize(static_cast<cudaStream_t>(prefill_engine_->cuda_stream()));
            }
            const double wall = now_ms() - t0;
            const double per_dev = br.times.total_ms / static_cast<double>(n);
            const double per_wall = wall / static_cast<double>(n);
            for (size_t j = 0; j < n; ++j) {
                StepRecord rec;
                rec.position = pos + (int64_t)j;
                rec.input_token = static_cast<uint32_t>(placeholder_id);
                rec.next_token = (j + 1 == n) ? br.seed_token : 0;
                rec.device_ms = per_dev;
                rec.feed_wall_ms = per_wall;
                all_out.push_back(rec);
                fed_.push_back(static_cast<uint32_t>(placeholder_id));
            }
            FedImageSpan fis;
            fis.start_pos = static_cast<size_t>(pos);
            fis.n_tokens = n;
            fis.url_hash = sp.url_hash;
            fed_images_.push_back(fis);
            pos += (int64_t)n;
            engine_->adopt_external_position(pos);
            last_output_ = br.seed_token;
            has_output_ = true;
        }
    }
    return all_out;
}

GenerationResult ServeEngine::generate_greedy(uint32_t seed, int max_tokens,
                                              const std::function<bool(uint32_t)>& consumer,
                                              float temperature, float min_p,
                                              uint64_t rng_seed) {
    if (!engine_) throw std::runtime_error("serving: engine not started");
    if (max_tokens <= 0) throw std::runtime_error("serving: max_tokens must be positive");
    GenerationResult res;
    res.tokens.reserve(static_cast<size_t>(max_tokens));
    const double t_start = now_ms();

    if (drafter_ && !opt_.validation_mode) {
        // DSpark parallel speculative decoding loop (exact greedy verification).
        uint32_t anchor = seed;
        res.tokens.push_back(anchor);
        {
            const double cb0 = now_ms();
            const bool cont = consumer ? consumer(anchor) : true;
            res.callback_wall_ms_sum += now_ms() - cb0;
            if (!cont) {
                res.halted_by_consumer = true;
                res.wall_ms = now_ms() - t_start;
                return res;
            }
        }
        int64_t pos = static_cast<int64_t>(fed_.size());
        prefill_engine_->set_position(pos);
        const int max_k = std::max(1, std::min(7, opt_.draft_k));
        // [dec-adapt] Adaptive draft length. p = running per-token acceptance estimate (censored-geometric MLE with
        // exponential decay); pick K maximising expected tokens per ms: (1 + p + ... + p^K) / (C0 + C1*K).
        // Verification still decides every token, so greedy output is identical for any K. EMBER_SPEC_ADAPT=0 disables.
        static const bool adapt_on = []{ const char* v = std::getenv("EMBER_SPEC_ADAPT"); return v && std::atoi(v) != 0; }();
        // [hybrid] Per-step choice between a speculative round and a plain decode step, by measured wall ms per
        // produced token (EMAs). Plain steps export the same 4 taps as verify rows, so the drafter stays in sync
        // and speculation can resume immediately. While plain, one speculative probe every kPlainRun tokens.
        // Opt-in: EMBER_HYBRID=1.
        static const bool hybrid_on = []{ const char* v = std::getenv("EMBER_HYBRID"); return v && std::atoi(v) != 0; }();
        static const double plain_ms0 = []{ const char* v = std::getenv("EMBER_PLAIN_MS"); return v ? std::atof(v) : 7.4; }();
        static const bool hybrid_dbg = (std::getenv("EMBER_HYBRID_DEBUG") != nullptr);
        constexpr int kPlainRun = 16;
        double ema_plain_ms = plain_ms0, ema_spec_ms = -1.0;
        int plain_left = 0, n_plain_steps = 0, n_spec_rounds = 0;
        static const double adapt_c0 = []{ const char* v = std::getenv("EMBER_SPEC_C0"); return v ? std::atof(v) : 12.0; }();
        static const double adapt_c1 = []{ const char* v = std::getenv("EMBER_SPEC_C1"); return v ? std::atof(v) : 1.7; }();
        double ema_acc = 3.0, ema_fail = 1.0;
        auto adaptive_k = [&]() -> int {
            if (!adapt_on) return max_k;
            const double p = ema_acc / (ema_acc + ema_fail);
            int best_k = max_k;
            double best = -1.0, pk = 1.0, expect = 1.0;
            for (int k = 1; k <= max_k; ++k) {
                pk *= p;
                expect += pk;
                const double rate = expect / (adapt_c0 + adapt_c1 * k);
                if (rate > best) { best = rate; best_k = k; }
            }
            return best_k;
        };

        while (static_cast<int>(res.tokens.size()) < max_tokens &&
               static_cast<uint64_t>(pos) < opt_.max_context) {
            const int rem_tok = max_tokens - static_cast<int>(res.tokens.size());
            const int rem_ctx = static_cast<int>(opt_.max_context - static_cast<uint64_t>(pos));
            if (hybrid_on && plain_left > 0 && rem_tok > 1) {
                // ---- plain decode step through the decode engine (exports drafter taps) ----
                const double p0 = now_ms();
                const ember::deviceexec::fast_step_result fr = engine_->step_fast(anchor);
                drafter_->ingest_taps(engine_->decode_taps(), 1, pos, 1);
                fed_.push_back(anchor);
                res.tokens.push_back(fr.next_token);
                last_output_ = fr.next_token;
                has_output_ = true;
                const double cb0 = now_ms();
                const bool cont = consumer ? consumer(fr.next_token) : true;
                res.callback_wall_ms_sum += now_ms() - cb0;
                const double step_wall = now_ms() - p0;
                StepRecord rec;
                rec.position = pos; rec.input_token = anchor; rec.next_token = fr.next_token; rec.logits_fnv = 0;
                rec.device_ms = fr.device_ms; rec.feed_wall_ms = step_wall;
                res.steps.push_back(rec);
                res.device_ms_sum += fr.device_ms;
                res.feed_wall_ms_sum += step_wall;
                ema_plain_ms = 0.9 * ema_plain_ms + 0.1 * step_wall;
                ++n_plain_steps;
                --plain_left;
                pos += 1;
                anchor = fr.next_token;
                prefill_engine_->set_position(pos);
                if (!cont) { res.halted_by_consumer = true; break; }
                continue;
            }
            prefill_engine_->set_position(pos);
            const int K = std::min({adaptive_k(), rem_tok - 1, rem_ctx - 1});
            const double r0 = now_ms();
            uint32_t cand[8] = {};
            uint32_t argmax[8] = {};
            cand[0] = anchor;
            double d_ms = 0.0, v_ms = 0.0;
            int M = 1;
            uint64_t step_seed = rng_seed ? rng_seed : 0x243f6a8885a308d3ull;
            step_seed ^= (static_cast<uint64_t>(pos) + 1ull) * 0x9e3779b97f4a7c15ull;
            ember::spec::dspark_draft_result draft_result;
            const bool stochastic_q = temperature > 0.0f && drafter_->is_dflash2();
            const double tw_d0 = now_ms();
            if (K >= 1) {
                uint32_t drafts[8] = {};
                drafter_->draft(anchor, pos, K, drafts, &d_ms,
                                stochastic_q ? &draft_result : nullptr,
                                temperature, step_seed ^ 0xd1b54a32d192ed03ull, min_p);
                for (int j = 0; j < K; ++j) cand[j + 1] = drafts[j];
                M = K + 1;
            }
            float qsel[8] = {};
            if (stochastic_q) {
                for (int j = 0; j < K; ++j) {
                    qsel[j] = -1.0f;
                    for (int n = 0; n < ember::spec::dspark_draft_result::q_width; ++n) {
                        const int qix = j * ember::spec::dspark_draft_result::q_width + n;
                        if (draft_result.q_ids[qix] == cand[j + 1]) {
                            qsel[j] = draft_result.q_probs[qix];
                            break;
                        }
                    }
                }
                static const int dyn_spec = []{
                    const char* v = std::getenv("EMBER_SPEC_DYN");
                    return v ? atoi(v) : 0;
                }();
                if (dyn_spec && K > 1) {
                    static const float dyn_threshold = []{
                        const char* v = std::getenv("EMBER_SPEC_DYN_THRESHOLD");
                        return v ? (float)atof(v) : 0.30f;
                    }();
                    static const int dyn_min = []{
                        const char* v = std::getenv("EMBER_SPEC_DYN_MIN");
                        return v ? atoi(v) : 3;
                    }();
                    int verify_k = K;
                    for (int j = 0; j < K; ++j) {
                        if (qsel[j] >= 0.0f && qsel[j] < dyn_threshold) {
                            verify_k = j;
                            break;
                        }
                    }
                    verify_k = std::max(1, std::min(K, std::max(verify_k, std::min(K, dyn_min))));
                    M = verify_k + 1;
                }
            }
            const double tw_v0 = now_ms();
            prefill_engine_->verify_spec(cand, M, argmax, nullptr, &v_ms,
                                         temperature, min_p, step_seed ^ 0x94d049bb133111ebull,
                                         stochastic_q ? draft_result.q_ids : nullptr,
                                         stochastic_q ? draft_result.q_probs : nullptr,
                                         stochastic_q ? ember::spec::dspark_draft_result::q_width : 0);

            const int verify_k = M - 1;
            int n_acc = 0;
            for (int j = 0; j < verify_k; ++j) {
                if (argmax[j] == cand[j + 1]) ++n_acc;
                else break;
            }
            if (verify_k > 0) {  // [dec-adapt] update the acceptance estimate
                ema_acc = 0.9 * ema_acc + n_acc;
                ema_fail = 0.9 * ema_fail + (n_acc < verify_k ? 1.0 : 0.0);
            }
            static const bool spec_dbg = (std::getenv("EMBER_SPEC_DEBUG") != nullptr);
            if (spec_dbg) {
                std::fprintf(stderr, "[spec] pos=%lld K=%d vK=%d acc=%d d_ms=%.2f v_ms=%.2f draft0=%u target0=%u",
                             (long long)pos, K, verify_k, n_acc, d_ms, v_ms, cand[1], argmax[0]);
                if (stochastic_q) {
                    std::fprintf(stderr, " qsel=");
                    for (int j = 0; j < K; ++j) std::fprintf(stderr, "%s%.2f", j ? "," : "", qsel[j]);
                }
                std::fprintf(stderr, "\n");
            }
            const int n_keep_max = std::min(n_acc + 1, rem_tok);
            int actual_kept = 0;
            bool halted = false;
            const double round_dev = d_ms + v_ms;
            for (int j = 0; j < n_keep_max; ++j) {
                ++actual_kept;
                fed_.push_back(cand[j]);
                res.tokens.push_back(argmax[j]);
                last_output_ = argmax[j];
                has_output_ = true;
                const double cb0 = now_ms();
                const bool cont = consumer ? consumer(argmax[j]) : true;
                res.callback_wall_ms_sum += now_ms() - cb0;
                if (!cont) {
                    res.halted_by_consumer = true;
                    halted = true;
                    break;
                }
            }
            if (actual_kept < M) prefill_engine_->rollback_spec(actual_kept, pos);
            drafter_->ingest_taps(prefill_engine_->spec_taps4_device(), actual_kept, pos, M);
            const double round_wall = now_ms() - r0;
            const double per_tok_wall = round_wall / static_cast<double>(actual_kept);
            const double per_tok_dev = round_dev / static_cast<double>(actual_kept);
            for (int j = 0; j < actual_kept; ++j) {
                StepRecord rec;
                rec.position = pos + j;
                rec.input_token = cand[j];
                rec.next_token = argmax[j];
                rec.logits_fnv = 0;
                rec.device_ms = per_tok_dev;
                rec.feed_wall_ms = per_tok_wall;
                res.steps.push_back(rec);
                res.device_ms_sum += per_tok_dev;
                res.feed_wall_ms_sum += per_tok_wall;
            }
            pos += actual_kept;
            engine_->adopt_external_position(pos);
            anchor = last_output_;
            ++n_spec_rounds;
            if (hybrid_dbg && round_wall > 60.0)
                std::fprintf(stderr, "[hybrid-slow] round=%.1f ms pre_draft=%.1f draft=%.1f (d_ms=%.2f v_ms=%.2f)\n",
                             round_wall, tw_d0 - r0, tw_v0 - tw_d0, d_ms, v_ms);
            if (hybrid_on) {
                const double per_tok = round_wall / static_cast<double>(actual_kept);
                ema_spec_ms = ema_spec_ms < 0.0 ? per_tok : 0.6 * ema_spec_ms + 0.4 * per_tok;
                if (ema_spec_ms > ema_plain_ms * 1.03) plain_left = kPlainRun;
            }
            if (halted) break;
        }
        if (hybrid_dbg) std::fprintf(stderr, "[hybrid] spec_rounds=%d plain_steps=%d ema_spec=%.2f ema_plain=%.2f\n",
                                     n_spec_rounds, n_plain_steps, ema_spec_ms, ema_plain_ms);
        res.wall_ms = now_ms() - t_start;
        return res;
    }

    uint32_t g = seed;
    bool fed_any = false;
    for (int i = 0; i < max_tokens; ++i) {
        res.tokens.push_back(g);
        bool cont = true;
        const double cb0 = now_ms();
        if (consumer) cont = consumer(g);
        res.callback_wall_ms_sum += now_ms() - cb0;
        if (!cont) {
            res.halted_by_consumer = true;
            break;
        }
        if (static_cast<uint64_t>(fed_.size()) >= opt_.max_context) {
            // the next feed would overflow the global KV slice; stop before failing
            break;
        }
        if (i + 1 < max_tokens) {
            StepRecord rec;
            if (opt_.validation_mode) {
                rec = feed(g);
            } else {
                // production feedback loop: the first feed of a call uploads the seed
                // explicitly (a no-op write of identical bytes when the feedback
                // invariant holds — which it does in every serving flow); every later
                // feed is pure device-resident feedback with zero host token transport.
                const double f0 = now_ms();
                ember::deviceexec::fast_step_result fr =
                    fed_any ? engine_->step_feedback() : engine_->step_fast(g);
                rec.position = fr.position;
                rec.input_token = g;
                rec.next_token = fr.next_token;
                rec.logits_fnv = 0;
                rec.device_ms = fr.device_ms;
                rec.feed_wall_ms = now_ms() - f0;
                fed_.push_back(g);
                last_output_ = fr.next_token;
                has_output_ = true;
                fed_any = true;
            }
            res.steps.push_back(rec);
            res.device_ms_sum += rec.device_ms;
            res.feed_wall_ms_sum += rec.feed_wall_ms;
            g = rec.next_token;
        }
    }
    res.wall_ms = now_ms() - t_start;
    return res;
}

size_t ServeEngine::stream_lcp(const std::vector<int32_t>& ids) const {
    const size_t limit = fed_images_.empty() ? fed_.size() : fed_images_[0].start_pos;
    const size_t n = std::min(ids.size(), limit);
    size_t i = 0;
    while (i < n && ids[i] >= 0 && static_cast<uint32_t>(ids[i]) == fed_[i]) ++i;
    return i;
}

bool ServeEngine::match_multimodal_prefix(const std::vector<int32_t>& ids,
                                          const std::vector<std::string>& image_urls,
                                          size_t& out_prompt_idx,
                                          size_t& out_img_idx) const {
    if (fed_.empty() || !tokenizer_) return false;
    int32_t ph = tokenizer_->token_id("<|unused_200054|>");
    if (ph < 0) ph = 200054;

    size_t fed_pos = 0;
    size_t img_span_idx = 0;
    size_t p_idx = 0;
    size_t url_idx = 0;
    while (fed_pos < fed_.size()) {
        if (p_idx >= ids.size()) return false;
        const bool fed_has_img = (img_span_idx < fed_images_.size() &&
                                  fed_images_[img_span_idx].start_pos == fed_pos);
        const bool prompt_has_img = (ids[p_idx] == ph && url_idx < image_urls.size());
        if (fed_has_img != prompt_has_img) return false;
        if (fed_has_img) {
            if (fnv1a64(image_urls[url_idx]) != fed_images_[img_span_idx].url_hash) return false;
            fed_pos += fed_images_[img_span_idx].n_tokens;
            ++img_span_idx;
            ++p_idx;
            ++url_idx;
        } else {
            if (ids[p_idx] < 0 || static_cast<uint32_t>(ids[p_idx]) != fed_[fed_pos]) return false;
            ++fed_pos;
            ++p_idx;
        }
    }
    if (img_span_idx != fed_images_.size()) return false;
    out_prompt_idx = p_idx;
    out_img_idx = url_idx;
    return true;
}

void ServeEngine::save_prefix_checkpoint() {
    if (!engine_ || fed_.empty() || drafter_) return;
    // Avoid duplicating a checkpoint at the exact same position.
    if (!ckpts_.empty() && ckpts_.back().tokens.size() == fed_.size()) return;
    const auto sh = engine_->export_state_view();
    cudaStream_t st = prefill_engine_ ? static_cast<cudaStream_t>(prefill_engine_->cuda_stream()) : nullptr;
    PrefixCheckpoint ck;
    ck.conv.resize(static_cast<size_t>(sh.conv_total_floats));
    if (sh.conv_total_floats > 0) {
        cudaMemcpyAsync(ck.conv.data(), sh.conv_state, sh.conv_total_floats * sizeof(float),
                        cudaMemcpyDeviceToHost, st);
    }
    const uint64_t kvrows = static_cast<uint64_t>(logical_.hp.n_embd_head_k) * logical_.hp.n_head_kv;
    uint64_t elem_offset = 0;
    uint64_t pos_offset = 0;
    for (const auto& v : logical_.visits) {
        const bool swa = (v.attention == ember::inkling2::attn_kind::swa);
        const uint64_t cap = swa ? ember_swa_ring_capacity(logical_.hp.n_swa, opt_.max_context) : opt_.max_context;
        if (swa) {
            SwaSlotSnap snap;
            snap.elem_offset = elem_offset;
            snap.elem_count = cap * kvrows;
            snap.pos_offset = pos_offset;
            snap.pos_count = cap;
            snap.k.resize(static_cast<size_t>(snap.elem_count));
            snap.v.resize(static_cast<size_t>(snap.elem_count));
            snap.pos.resize(static_cast<size_t>(snap.pos_count));
            cudaMemcpyAsync(snap.k.data(), sh.kv_k + elem_offset, snap.elem_count, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(snap.v.data(), sh.kv_v + elem_offset, snap.elem_count, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(snap.pos.data(), sh.kv_pos + pos_offset, snap.pos_count * sizeof(int64_t), cudaMemcpyDeviceToHost, st);
            ck.swa.push_back(std::move(snap));
        }
        elem_offset += cap * kvrows;
        pos_offset += cap;
    }
    cudaStreamSynchronize(st);
    ck.tokens = fed_;
    ck.last_output = last_output_;
    // Keep checkpoint 0 (system prompt anchor!) and evict checkpoint 1 when full.
    if (ckpts_.size() >= kMaxCheckpoints) {
        ckpts_.erase(ckpts_.begin() + 1);
    }
    ckpts_.push_back(std::move(ck));
}

size_t ServeEngine::latest_checkpoint_pos() const {
    return ckpts_.empty() ? 0 : ckpts_.back().tokens.size();
}

bool ServeEngine::can_restore_checkpoint(const std::vector<int32_t>& ids) const {
    if (!engine_ || drafter_ || ckpts_.empty()) return false;
    for (auto it = ckpts_.rbegin(); it != ckpts_.rend(); ++it) {
        const size_t n = it->tokens.size();
        if (ids.size() < n || fed_.size() < n) continue;
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            if (fed_[i] != it->tokens[i] || ids[i] < 0 || static_cast<uint32_t>(ids[i]) != it->tokens[i]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

size_t ServeEngine::restore_prefix_checkpoint(const std::vector<int32_t>& ids) {
    if (!engine_ || ckpts_.empty()) return 0;
    size_t best_idx = ckpts_.size();
    for (size_t idx = ckpts_.size(); idx > 0; --idx) {
        const auto& ck = ckpts_[idx - 1];
        const size_t n = ck.tokens.size();
        if (ids.size() < n || fed_.size() < n) continue;
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            if (fed_[i] != ck.tokens[i] || ids[i] < 0 || static_cast<uint32_t>(ids[i]) != ck.tokens[i]) {
                ok = false;
                break;
            }
        }
        if (ok) { best_idx = idx - 1; break; }
    }
    if (best_idx >= ckpts_.size()) return 0;
    // Discard any newer checkpoints past best_idx since we are rewinding past them.
    ckpts_.resize(best_idx + 1);
    const auto& ck = ckpts_[best_idx];
    const auto sh = engine_->export_state_view();
    cudaStream_t st = prefill_engine_ ? static_cast<cudaStream_t>(prefill_engine_->cuda_stream()) : nullptr;
    if (!ck.conv.empty()) {
        cudaMemcpyAsync(sh.conv_state, ck.conv.data(), ck.conv.size() * sizeof(float),
                        cudaMemcpyHostToDevice, st);
    }
    for (const auto& snap : ck.swa) {
        cudaMemcpyAsync(sh.kv_k + snap.elem_offset, snap.k.data(), snap.elem_count, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(sh.kv_v + snap.elem_offset, snap.v.data(), snap.elem_count, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(sh.kv_pos + snap.pos_offset, snap.pos.data(), snap.pos_count * sizeof(int64_t), cudaMemcpyHostToDevice, st);
    }
    const int64_t new_pos = static_cast<int64_t>(ck.tokens.size());
    if (sh.d_pos) {
        cudaMemcpyAsync(sh.d_pos, &new_pos, sizeof(int64_t), cudaMemcpyHostToDevice, st);
    }
    cudaStreamSynchronize(st);
    engine_->restore_position(new_pos);
    if (prefill_engine_) prefill_engine_->set_position(new_pos);
    fed_ = ck.tokens;
    last_output_ = ck.last_output;
    has_output_ = true;
    return ck.tokens.size();
}

ember::deviceexec::memory_report ServeEngine::device_memory() const {
    if (!engine_) return {};
    return engine_->memory();
}

ember::prefill::batch_memory_report ServeEngine::batched_prefill_memory() const {
    if (!prefill_engine_) return {};
    return prefill_engine_->memory();
}

} // namespace ember::serving
