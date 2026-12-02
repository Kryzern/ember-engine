// ember-serve extension: serving-artifact adapter for E47 batched prefill.
//
// This class intentionally lives in a new file. It reuses the production GGUF/tokenizer
// frontend, but owns an ember::prefill::batched_engine rather than the frozen serial
// deviceexec engine. It is a serving-path harness for exact chunked prefill; integration
// into ServeEngine::prefill itself requires editing files outside the E47 ownership set.
#pragma once

#include "../../src/prefill/batched_prefill.hpp"
#include "../../src/serving/exec_snapshot/src/model/gguf.h"
#include "../../src/serving/exec_snapshot/src/model/inkling2.h"
#include "../../src/text/tokenizer.hpp"
#include "../../src/text/jinja.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::serving_ext {

class BatchedPrefillAdapter {
  public:
    BatchedPrefillAdapter();
    ~BatchedPrefillAdapter();

    BatchedPrefillAdapter(const BatchedPrefillAdapter&) = delete;
    BatchedPrefillAdapter& operator=(const BatchedPrefillAdapter&) = delete;

    // Loads the same serving artifacts as ember-serve: GGUF, Inkling2 logical model,
    // GGUF tokenizer, and optional chat template. No CUDA work happens here.
    void open(const std::string& model_path, ember::prefill::batch_options opt);

    // Uploads/repacks weights and allocates the batched prefill state. Construction is
    // also the only correct reset because the executor is append-only.
    void start();

    bool started() const { return engine_ != nullptr; }

    // Exact batched prefill. Returns the generation seed plus the same final-state
    // checksum channels used by the validation harness when collect_checksums is true.
    ember::prefill::batch_prefill_result prefill(const std::vector<int32_t>& ids,
                                                  bool collect_checksums = false);

    const ember::text::ITokenizer& tokenizer() const { return *tokenizer_; }
    const ember::text::JinjaTemplate& chat_template() const { return template_; }
    bool has_chat_template() const { return !template_.empty(); }
    const ember::inkling2::logical_model& model() const { return logical_; }

    double artifact_load_ms() const { return artifact_load_ms_; }
    double tokenizer_build_ms() const { return tokenizer_build_ms_; }
    double engine_construct_ms() const { return engine_construct_ms_; }

  private:
    ember::prefill::batch_options opt_;
    std::unique_ptr<ember::gguf::file_source> src_;
    std::unique_ptr<ember::gguf::file> gf_;
    ember::inkling2::logical_model logical_;
    bool has_model_ = false;
    std::unique_ptr<ember::text::ITokenizer> tokenizer_;
    ember::text::JinjaTemplate template_;
    std::unique_ptr<ember::prefill::batched_engine> engine_;
    double artifact_load_ms_ = 0.0;
    double tokenizer_build_ms_ = 0.0;
    double engine_construct_ms_ = 0.0;
};

} // namespace ember::serving_ext
