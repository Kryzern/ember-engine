#include "batched_prefill_adapter.hpp"

#include "../../src/serving/gguf_tokenizer.hpp"

#include <chrono>
#include <stdexcept>

namespace ember::serving_ext {
namespace {
double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
} // namespace

BatchedPrefillAdapter::BatchedPrefillAdapter() = default;
BatchedPrefillAdapter::~BatchedPrefillAdapter() = default;

void BatchedPrefillAdapter::open(const std::string& model_path, ember::prefill::batch_options opt) {
    opt_ = opt;
    const double t0 = now_ms();
    src_.reset(new ember::gguf::file_source(model_path));
    if (!src_->is_open()) throw std::runtime_error("batched serving adapter: cannot open model: " + model_path);
    ember::gguf::error ge;
    gf_.reset(new ember::gguf::file(ember::gguf::parse(*src_, ge)));
    if (ge) {
        throw std::runtime_error("batched serving adapter: GGUF parse failed: " +
                                 std::string(ember::gguf::errc_name(ge.code)) + ": " + ge.detail);
    }
    ember::inkling2::xerror xe;
    logical_ = ember::inkling2::extract(*gf_, xe);
    if (xe) {
        throw std::runtime_error("batched serving adapter: Inkling2 extraction failed: " +
                                 std::string(ember::inkling2::xerr_name(xe.code)) + ": " + xe.detail);
    }
    has_model_ = true;
    artifact_load_ms_ = now_ms() - t0;

    const double t1 = now_ms();
    tokenizer_ = ember::serving::make_tokenizer_from_gguf(*gf_);
    const std::string tpl_source = ember::serving::chat_template_source(*gf_);
    if (!tpl_source.empty()) template_ = ember::text::JinjaTemplate(tpl_source);
    tokenizer_build_ms_ = now_ms() - t1;
}

void BatchedPrefillAdapter::start() {
    if (!has_model_) throw std::runtime_error("batched serving adapter: open() must precede start()");
    const double t0 = now_ms();
    engine_.reset(new ember::prefill::batched_engine(logical_, *gf_, *src_, opt_));
    engine_construct_ms_ = now_ms() - t0;
}

ember::prefill::batch_prefill_result BatchedPrefillAdapter::prefill(
        const std::vector<int32_t>& ids, bool collect_checksums) {
    if (!engine_) throw std::runtime_error("batched serving adapter: engine not started");
    if (ids.empty()) throw std::runtime_error("batched serving adapter: cannot prefill an empty prompt");
    std::vector<uint32_t> utokens;
    utokens.reserve(ids.size());
    for (int32_t id : ids) {
        if (id < 0) throw std::runtime_error("batched serving adapter: negative token id");
        utokens.push_back(static_cast<uint32_t>(id));
    }
    return engine_->prefill(utokens.data(), utokens.size(), collect_checksums, true);
}

} // namespace ember::serving_ext
