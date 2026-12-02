// ember::serving — the /v1/completions request logic: prompt text -> ids -> prefill with
// exact prefix reuse -> greedy generation -> detokenized text, OpenAI-shaped response.
//
// Prefix reuse correctness: attention/conv state at position p depends only on tokens at
// positions < p (causal model), so when the new prompt shares a length-L prefix with the fed
// stream AND L == stream length, positions [0, L) are exactly the state a fresh prefill would
// produce — reuse is bitwise exact, not approximate. When the prompt diverges before the end
// of the fed stream, the executor has no rollback (E26 known gap), so the only correct path
// is an engine reset + full re-prefill; the service does exactly that and counts both events
// so the cost is visible in the report rather than hidden.
//
// Greedy-only honesty: the executor samples strict argmax. Requests that explicitly ask for
// temperature != 0 are rejected 400 rather than silently mis-served.
#pragma once

#include <cstdint>
#include <string>

#include "../text/value.hpp"
#include "serve_engine.hpp"

namespace ember::serving {

struct ServiceError {
    int status = 400;
    std::string message;
    std::string param;
};

class CompletionService {
  public:
    explicit CompletionService(ServeEngine& engine) : engine_(engine) {}

    // Handle one non-streaming completion request. `body` is the parsed JSON object.
    // Returns the response JSON object. On client error throws ServiceError.
    ember::text::Value handle_completion(const ember::text::Value& body);

    // counters for honest reporting
    uint64_t requests() const { return requests_; }
    uint64_t prefix_reuse_hits() const { return reuse_hits_; }
    uint64_t resets() const { return resets_; }

  private:
    ServeEngine& engine_;
    uint64_t requests_ = 0;
    uint64_t reuse_hits_ = 0;
    uint64_t resets_ = 0;
};

} // namespace ember::serving
