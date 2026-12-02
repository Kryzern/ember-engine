// ember::serving — /v1/completions logic. See completion_service.hpp for the contract.
#include "completion_service.hpp"

#include <chrono>
#include <stdexcept>

#include "detokenize.hpp"

namespace ember::serving {

namespace {

[[noreturn]] void fail(int status, std::string message, std::string param = "") {
    throw ServiceError{status, std::move(message), std::move(param)};
}

} // namespace

ember::text::Value CompletionService::handle_completion(const ember::text::Value& body) {
    using ember::text::Value;
    ++requests_;
    if (!body.is_object()) fail(400, "request body must be a JSON object");

    const Value* prompt_v = body.find("prompt");
    if (!prompt_v || !prompt_v->is_string()) {
        fail(400, "only a plain string prompt is implemented", "prompt");
    }
    const std::string& prompt = prompt_v->as_string();

    int max_tokens = 16;
    if (const Value* mt = body.find("max_tokens")) {
        if (!mt->is_number()) fail(400, "max_tokens must be a number", "max_tokens");
        max_tokens = static_cast<int>(mt->as_int());
    }
    if (max_tokens <= 0) fail(400, "max_tokens must be positive", "max_tokens");

    if (const Value* t = body.find("temperature")) {
        if (t->is_number() && t->as_number() != 0.0) {
            fail(400, "this engine is greedy-only (device argmax); temperature other than 0 is "
                      "not implemented and is never silently ignored", "temperature");
        }
    }
    if (const Value* s = body.find("stream")) {
        if (s->is_bool() && s->boolean) fail(400, "streaming is not implemented on this endpoint yet", "stream");
    }
    if (body.find("logprobs")) {
        fail(400, "logprobs are not implemented (the serving path does not read back distributions)",
             "logprobs");
    }

    std::vector<std::string> stops;
    if (const Value* sv = body.find("stop")) {
        if (sv->is_string()) {
            stops.push_back(sv->as_string());
        } else if (sv->is_array()) {
            for (const Value& x : sv->array) {
                if (!x.is_string()) fail(400, "stop entries must be strings", "stop");
                stops.push_back(x.as_string());
            }
        } else if (!sv->is_none()) {
            fail(400, "stop must be a string or array of strings", "stop");
        }
        if (stops.size() > 4) fail(400, "at most 4 stop strings", "stop");
    }

    // nonstandard extension, documented in the report: opt-in control-spelling parsing
    bool parse_special = false;
    if (const Value* ps = body.find("parse_special")) {
        if (ps->is_bool()) parse_special = ps->boolean;
    }

    std::string model_name = "inkling";
    if (const Value* mv = body.find("model")) {
        if (mv->is_string()) model_name = mv->as_string();
    }

    // ---- encode ----
    const double te0 = now_ms();
    ember::text::EncodeOptions eopt;
    eopt.parse_special = parse_special;
    eopt.add_specials = false;
    const std::vector<int32_t> ids = engine_.tokenizer().encode(prompt, eopt);
    const double encode_ms = now_ms() - te0;
    if (ids.empty()) fail(400, "prompt encodes to zero tokens", "prompt");
    if (ids.size() + static_cast<size_t>(max_tokens) > engine_.options().max_context) {
        fail(400, "prompt + max_tokens exceeds max_context " +
                      std::to_string(engine_.options().max_context), "max_tokens");
    }

    // ---- prefill with exact prefix reuse ----
    if (!engine_.started()) engine_.start();
    const size_t lcp = engine_.stream_lcp(ids);
    double prefill_wall = 0.0;
    double prefill_device = 0.0;
    size_t prefed = 0;
    uint32_t seed = 0;
    bool reused = false;
    {
        const double p0 = now_ms();
        if (lcp == engine_.stream().size() && lcp <= ids.size() && !engine_.stream().empty()) {
            // pure extension (or exact repeat of the stream): feed only the suffix
            reused = true;
            ++reuse_hits_;
        } else if (!engine_.stream().empty() && lcp < engine_.stream().size()) {
            // divergence inside the fed stream: no rollback exists, so reset fully
            engine_.reset();
            ++resets_;
        }
        std::vector<int32_t> delta(ids.begin() + static_cast<ptrdiff_t>(reused ? lcp : 0), ids.end());
        if (delta.empty() && reused) {
            // prompt already fully fed and the last output is tracked: the state IS the
            // state a fresh prefill would produce, and the seed is the last output.
            seed = engine_.last_output();
            prefed = 0;
            prefill_wall = now_ms() - p0;
        } else {
            const std::vector<StepRecord> recs = engine_.prefill(delta);
            prefed = delta.size();
            seed = recs.back().next_token;
            prefill_wall = now_ms() - p0;
            for (const StepRecord& r : recs) prefill_device += r.device_ms;
        }
    }

    // ---- greedy generation with detokenization ----
    std::string text;
    IncrementalDetokenizer detok;
    bool hit_eog = false;
    GenerationResult gen = engine_.generate_greedy(seed, max_tokens, [&](uint32_t g) {
        if (engine_.tokenizer().is_eog(static_cast<int32_t>(g))) {
            hit_eog = true;
            return false;
        }
        if (engine_.tokenizer().is_special(static_cast<int32_t>(g))) {
            return true;  // control tokens carry no bytes; they vanish from text output
        }
        text += detok.feed(engine_.tokenizer().token_bytes(static_cast<int32_t>(g)));
        return true;
    });
    text += detok.finish();

    // ---- stop strings: post-hoc truncation (tokens past the stop are wasted but counted) --
    std::string finish_reason = hit_eog || gen.halted_by_consumer ? "stop" : "length";
    size_t cut = std::string::npos;
    for (const std::string& s : stops) {
        if (s.empty()) continue;
        const size_t at = text.find(s);
        if (at != std::string::npos && (cut == std::string::npos || at < cut)) cut = at;
    }
    if (cut != std::string::npos) {
        text.erase(cut);
        finish_reason = "stop";
    }

    // ---- response ----
    const int64_t created = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());

    Value choice = Value::make_object();
    choice.set("text", Value::make_string(text));
    choice.set("index", Value::make_int(0));
    choice.set("logprobs", Value::make_none());
    choice.set("finish_reason", Value::make_string(finish_reason));

    Value choices = Value::make_array();
    choices.array.push_back(std::move(choice));

    Value usage = Value::make_object();
    usage.set("prompt_tokens", Value::make_int(static_cast<int64_t>(ids.size())));
    usage.set("completion_tokens", Value::make_int(static_cast<int64_t>(gen.tokens.size())));
    usage.set("total_tokens",
              Value::make_int(static_cast<int64_t>(ids.size() + gen.tokens.size())));

    // nonstandard but explicit, following llama.cpp's server example: per-request timing truth
    Value timings = Value::make_object();
    timings.set("tokenize_ms", Value::make_double(encode_ms));
    timings.set("prefill_tokens", Value::make_int(static_cast<int64_t>(prefed)));
    timings.set("prefill_wall_ms", Value::make_double(prefill_wall));
    timings.set("prefill_device_ms", Value::make_double(prefill_device));
    timings.set("prefill_reused", Value::make_bool(reused));
    timings.set("generation_tokens", Value::make_int(static_cast<int64_t>(gen.tokens.size())));
    timings.set("generation_wall_ms", Value::make_double(gen.wall_ms));
    timings.set("generation_device_ms", Value::make_double(gen.device_ms_sum));
    timings.set("generation_feed_wall_ms", Value::make_double(gen.feed_wall_ms_sum));
    const double gen_feeds = static_cast<double>(gen.steps.size());
    timings.set("decode_wall_ms_per_feed",
                Value::make_double(gen_feeds > 0 ? gen.feed_wall_ms_sum / gen_feeds : 0.0));

    Value resp = Value::make_object();
    resp.set("id", Value::make_string("cmpl-ember-" + std::to_string(requests_)));
    resp.set("object", Value::make_string("text_completion"));
    resp.set("created", Value::make_int(created));
    resp.set("model", Value::make_string(model_name));
    resp.set("choices", std::move(choices));
    resp.set("usage", std::move(usage));
    resp.set("timings", std::move(timings));
    return resp;
}

} // namespace ember::serving
