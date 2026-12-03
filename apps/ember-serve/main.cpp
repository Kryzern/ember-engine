// ember-serve — the end-to-end serving driver CLI: text in, tokens through the device
// executor, detokenized text out. Modes:
//   bench     golden/parity/bitwise validation + honest end-to-end timing measurement
//   complete  one-shot raw completion (text prompt -> generated text)
//   chat      interactive multi-turn loop with exact continuation
//   serve     minimal HTTP /v1/completions endpoint
#include "../../src/serve/chat_session.hpp"
#include "../../src/serve/openai_chat.hpp"
#include "../../src/serving/completion_service.hpp"
#include "../../src/serving/conversation.hpp"
#include "../../src/serving/detokenize.hpp"
#include "../../src/serving/http_server.hpp"
#include "../../src/serving/serve_engine.hpp"
#include "../../src/text/chat.hpp"
#include "../../src/text/value.hpp"

#include <cuda_runtime.h>

#include <cinttypes>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace ember::serving;
using ember::text::InklingMarkers;
using ember::text::InklingOutputParser;
using ember::text::OutputEvent;
using ember::text::Value;

namespace {

void usage() {
    std::fprintf(stderr,
        "usage: ember-serve --model PATH [common] <mode> [mode opts]\n"
        "common: --max-context N (4096) --no-graph --verbose-loading\n"
        "        --no-batched-prefill --prefill-width N(128)\n"
        "        --draft PATH --draft-k N(4) --thinking-budget N(0)\n"
        "modes:\n"
        "  bench    [--ids CSV | --text STR] [--generate N(32)] [--log PATH]\n"
        "  complete --text STR | --text-file PATH [--max-tokens N(128)] [--parse-special]\n"
        "  chat     [--system STR] [--max-tokens N(256)]\n"
        "  serve    [--port N(8471)] [--bind HOST(127.0.0.1)]\n");
}

std::vector<uint32_t> parse_ids(const std::string& s) {
    std::vector<uint32_t> out;
    size_t at = 0;
    while (at <= s.size()) {
        size_t comma = s.find(',', at);
        const std::string part = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (part.empty()) throw std::runtime_error("empty token id in --ids");
        char* end = nullptr;
        const unsigned long v = std::strtoul(part.c_str(), &end, 10);
        if (!end || *end != '\0' || v > 0xfffffffful) throw std::runtime_error("bad token id in --ids");
        out.push_back(static_cast<uint32_t>(v));
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return out;
}

std::string read_all(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

uint64_t gpu_free_bytes() {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
    return static_cast<uint64_t>(free_b);
}

void print_startup(const ServeEngine& eng) {
    const ember::deviceexec::memory_report mem = eng.device_memory();
    std::fprintf(stderr,
        "ember-serve startup: artifact_load=%.0fms tokenizer_build=%.0fms engine_construct=%.0fms\n",
        eng.artifact_load_ms(), eng.tokenizer_build_ms(), eng.last_engine_construct_ms());
    std::fprintf(stderr,
        "device_memory weights=%" PRIu64 " kv=%" PRIu64 " conv=%" PRIu64 " total=%" PRIu64 "\n",
        mem.weight_bytes, mem.kv_bytes, mem.conv_bytes, mem.total_device_bytes);
    if (eng.batched_prefill_active()) {
        const ember::prefill::batch_memory_report bm = eng.batched_prefill_memory();
        std::fprintf(stderr,
            "batched_prefill_memory activation=%" PRIu64 " workspace=%" PRIu64 " incremental_total=%" PRIu64
            " shared_weights=%" PRIu64 "\n",
            bm.activation_bytes, bm.workspace_bytes, bm.total_device_bytes, bm.shared_weight_bytes);
    }
    if (eng.dspark_active()) {
        std::fprintf(stderr, "dspark_memory total=%" PRIu64 " (%.2f MiB) draft_k=%d\n",
            eng.dspark_device_bytes(), (double)eng.dspark_device_bytes() / (1024.0 * 1024.0),
            eng.options().draft_k);
    }
}

// ---------------------------------------------------------------- bench ----

int run_bench(ServeEngine& eng, const std::vector<int32_t>& prompt, int generate, const std::string& logpath) {
    std::ostringstream log;
    eng.start();
    print_startup(eng);

    if (prompt.size() + static_cast<size_t>(generate) + 1 > eng.options().max_context) {
        throw std::runtime_error("prompt+generate exceeds max_context");
    }

    // host-overhead calibration: the executor's step() unconditionally copies the full logits
    // vector (vocab floats) to host and FNV-hashes it before returning. That hash is pure
    // serial byte work on the host; measuring the same function on a same-sized buffer here
    // attributes how much of the per-step wall-vs-device gap is the checksum rather than
    // synchronization/PCIe copies. This is a calibration of the cost, not extra evidence.
    double fnv_calib_ms = 0.0;
    {
        const uint64_t nv = eng.model().hp.n_vocab_unpadded;
        std::vector<float> buf(nv, 0.5f);
        // warm, then best-of-5
        volatile uint64_t sink = 0;
        for (int rep = 0; rep < 6; ++rep) {
            const double c0 = now_ms();
            sink ^= ember::deviceexec::fnv1a64_floats(buf.data(), nv);
            const double ms = now_ms() - c0;
            if (rep > 0 && (fnv_calib_ms == 0.0 || ms < fnv_calib_ms)) fnv_calib_ms = ms;
        }
        (void)sink;
    }
    std::printf("calibration logits_fnv_host_ms=%.3f (vocab %u floats)\n",
                fnv_calib_ms, eng.model().hp.n_vocab_unpadded);

    // prefill — exact serial semantics (validation) or pipelined exact semantics (--fast).
    // Both execute the identical per-token device work; fast mode simply never round-trips
    // the host between prompt tokens.
    const double pf0 = now_ms();
    std::vector<StepRecord> prefill_recs = eng.prefill(prompt);
    const double prefill_wall = now_ms() - pf0;
    double prefill_device = 0.0;
    for (const StepRecord& r : prefill_recs) prefill_device += r.device_ms;
    for (const StepRecord& r : prefill_recs) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
            "step pos=%" PRId64 " input=%u\n  logits_fnv=%016" PRIx64
            " conv_fnv=%016" PRIx64 " kv_fnv=%016" PRIx64 " next=%u\n"
            "  device_ms=%.3f feed_wall_ms=%.3f graph=1\n",
            r.position, r.input_token, r.logits_fnv, r.conv_fnv, r.kv_fnv,
            r.next_token, r.device_ms, r.feed_wall_ms);
        log << buf;
    }

    // generation — same feedback shape as apps/ember-gpu so logs compare bitwise, plus
    // realistic serving work (incremental detokenization) inside the measured wall clock
    IncrementalDetokenizer detok;
    std::string text;
    std::vector<uint32_t> generated;
    generated.push_back(prefill_recs.back().next_token);
    {
        // the seed is itself the first generated token; account its bytes like any other
        const uint32_t g0 = prefill_recs.back().next_token;
        if (!eng.tokenizer().is_special(static_cast<int32_t>(g0))) {
            text += detok.feed(eng.tokenizer().token_bytes(static_cast<int32_t>(g0)));
        }
    }
    double gen_device = 0.0, gen_feed_wall = 0.0;
    const uint64_t gpu_free_before_decode = gpu_free_bytes();
    const double g0wall = now_ms();
    if (eng.options().validation_mode) {
        uint32_t prev = prefill_recs.back().next_token;
        for (int i = 0; i < generate; ++i) {
            StepRecord rec = eng.feed(prev);
            {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                    "step pos=%" PRId64 " input=%u\n  logits_fnv=%016" PRIx64
                    " conv_fnv=%016" PRIx64 " kv_fnv=%016" PRIx64 " next=%u\n"
                    "  device_ms=%.3f feed_wall_ms=%.3f graph=1\n",
                    rec.position, rec.input_token, rec.logits_fnv, rec.conv_fnv, rec.kv_fnv,
                    rec.next_token, rec.device_ms, rec.feed_wall_ms);
                log << buf;
            }
            gen_device += rec.device_ms;
            gen_feed_wall += rec.feed_wall_ms;
            generated.push_back(rec.next_token);
            if (!eng.tokenizer().is_special(static_cast<int32_t>(rec.next_token))) {
                text += detok.feed(eng.tokenizer().token_bytes(static_cast<int32_t>(rec.next_token)));
            }
            prev = rec.next_token;
        }
    } else {
        // production shape: the device-resident feedback loop through generate_greedy.
        // generate+1 tokens are produced (seed + generate new) through generate feeds —
        // identical stream shape to the validation loop above. The consumer also fires
        // for the seed, whose bytes the shared prologue already accounted — skip it there.
        bool seed_seen = false;
        GenerationResult gen = eng.generate_greedy(prefill_recs.back().next_token, generate + 1,
            [&](uint32_t g) {
                if (!seed_seen) {
                    seed_seen = true;
                    return true;
                }
                if (!eng.tokenizer().is_special(static_cast<int32_t>(g))) {
                    text += detok.feed(eng.tokenizer().token_bytes(static_cast<int32_t>(g)));
                }
                return true;
            });
        for (const StepRecord& rec : gen.steps) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                "step pos=%" PRId64 " input=%u\n  logits_fnv=%016" PRIx64
                " conv_fnv=%016" PRIx64 " kv_fnv=%016" PRIx64 " next=%u\n"
                "  device_ms=%.3f feed_wall_ms=%.3f graph=1\n",
                rec.position, rec.input_token, rec.logits_fnv, rec.conv_fnv, rec.kv_fnv,
                rec.next_token, rec.device_ms, rec.feed_wall_ms);
            log << buf;
        }
        // gen.tokens includes the seed at [0]; mirror the validation loop's accounting
        for (size_t k = 1; k < gen.tokens.size(); ++k) generated.push_back(gen.tokens[k]);
        gen_device = gen.device_ms_sum;
        gen_feed_wall = gen.feed_wall_ms_sum;
    }
    text += detok.finish();
    const double gen_wall = now_ms() - g0wall;
    const uint64_t gpu_free_after_decode = gpu_free_bytes();

    std::printf("%s", log.str().c_str());
    if (!logpath.empty()) {
        std::ofstream out(logpath, std::ios::binary);
        out << log.str();
    }

    std::printf("generated_ids:");
    for (uint32_t g : generated) std::printf(" %u", g);
    std::printf("\n");
    std::printf("generated_text_len=%zu\n", text.size());

    // honest end-to-end accounting. generation produced `generate` new tokens beyond the seed
    // in `generate` feed steps; the per-token wall cost is the full feed wall plus the
    // consumer work inside the loop.
    const double feeds = static_cast<double>(generate);
    std::printf("prefill tokens=%zu wall_ms=%.1f device_ms=%.1f wall_per_tok=%.3f device_per_tok=%.3f\n",
                prompt.size(), prefill_wall, prefill_device,
                prefill_wall / static_cast<double>(prompt.size()),
                prefill_device / static_cast<double>(prompt.size()));
    std::printf("generate feeds=%d wall_ms=%.1f feed_wall_sum=%.1f device_sum=%.1f\n",
                generate, gen_wall, gen_feed_wall, gen_device);
    std::printf("gpu_memory_free_before_decode=%" PRIu64 " after=%" PRIu64 " delta_bytes=%" PRId64 "\n",
                gpu_free_before_decode, gpu_free_after_decode,
                static_cast<int64_t>(gpu_free_after_decode) - static_cast<int64_t>(gpu_free_before_decode));
    std::printf("end_to_end wall_ms_per_tok=%.3f tok_s=%.2f | feed_wall_ms_per_tok=%.3f tok_s=%.2f | device_ms_per_tok=%.3f tok_s=%.2f\n",
                gen_wall / feeds, 1000.0 / (gen_wall / feeds),
                gen_feed_wall / feeds, 1000.0 / (gen_feed_wall / feeds),
                gen_device / feeds, 1000.0 / (gen_device / feeds));
    return 0;
}

// ---------------------------------------------------------------- complete ----

int run_complete(ServeEngine& eng, const std::string& prompt_text, int max_tokens, bool parse_special) {
    eng.start();
    print_startup(eng);

    ember::text::EncodeOptions eopt;
    eopt.parse_special = parse_special;
    eopt.add_specials = false;
    const double e0 = now_ms();
    const std::vector<int32_t> ids = eng.tokenizer().encode(prompt_text, eopt);
    const double encode_ms = now_ms() - e0;
    if (ids.empty()) throw std::runtime_error("prompt encodes to zero tokens");
    std::fprintf(stderr, "prompt_tokens=%zu encode_ms=%.2f\n", ids.size(), encode_ms);

    const double pf0 = now_ms();
    std::vector<StepRecord> recs = eng.prefill(ids);
    const double prefill_wall = now_ms() - pf0;
    double prefill_device = 0.0;
    for (const StepRecord& r : recs) prefill_device += r.device_ms;
    std::fprintf(stderr, "prefill wall=%.1fms device=%.1fms (%.2f tok/s wall)\n", prefill_wall,
                 prefill_device, 1000.0 * ids.size() / prefill_wall);

    IncrementalDetokenizer detok;
    std::string text;
    GenerationResult gen = eng.generate_greedy(recs.back().next_token, max_tokens, [&](uint32_t g) {
        if (eng.tokenizer().is_eog(static_cast<int32_t>(g))) return false;
        if (!eng.tokenizer().is_special(static_cast<int32_t>(g))) {
            text += detok.feed(eng.tokenizer().token_bytes(static_cast<int32_t>(g)));
        }
        return true;
    });
    text += detok.finish();

    std::printf("%s\n", text.c_str());
    const double feeds = gen.steps.empty() ? 1.0 : static_cast<double>(gen.steps.size());
    std::fprintf(stderr,
        "generated_tokens=%zu halted_by=%s gen_wall=%.1fms device_sum=%.1fms feed_wall_per_tok=%.3fms (%.2f tok/s device, %.2f tok/s wall)\n",
        gen.tokens.size(), gen.halted_by_consumer ? "eog" : "budget", gen.wall_ms, gen.device_ms_sum,
        gen.feed_wall_ms_sum / feeds, 1000.0 / (gen.device_ms_sum / feeds),
        1000.0 / (gen.feed_wall_ms_sum / feeds));
    return 0;
}

// ---------------------------------------------------------------- chat ----

int run_chat(ServeEngine& eng, const std::string& system_prompt, int max_tokens) {
    if (!eng.has_chat_template()) throw std::runtime_error("model artifact carries no chat template");
    eng.start();
    print_startup(eng);

    Conversation conv(eng.tokenizer());
    if (!conv.complete()) throw std::runtime_error("chat control tokens missing from vocabulary");
    if (!verify_user_envelope(eng.chat_template(), eng.tokenizer())) {
        std::fprintf(stderr,
            "warning: user-turn envelope probe FAILED against the live template — multi-turn "
            "continuation may not match fresh renders; single-turn is unaffected\n");
    } else {
        std::fprintf(stderr, "user-turn envelope probe: OK (continuation matches template shape)\n");
    }

    const InklingMarkers markers = InklingMarkers::resolve(eng.tokenizer());
    if (!markers.complete()) throw std::runtime_error("inkling output markers incomplete");

    bool first_turn = true;

    std::fprintf(stderr, "chat ready. /quit /reset /stats — ctrl-C kills the session\n");
    std::string line;
    while (true) {
        std::fprintf(stderr, "\nyou> ");
        if (!std::getline(std::cin, line)) break;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/stats") {
            std::fprintf(stderr, "stream_positions=%zu max_context=%" PRIu64 " constructs=%d\n",
                         eng.stream().size(), eng.options().max_context, eng.engine_construct_count());
            continue;
        }
        if (line == "/reset") {
            // exact replay: re-feeding the identical token stream reproduces the identical
            // state trajectory bit-for-bit (execution is deterministic), so this is exact
            // continuation with O(n) prefill cost, never a re-tokenization approximation.
            const std::vector<uint32_t> stream_copy = eng.stream();
            std::fprintf(stderr, "resetting engine + replaying %zu tokens exactly...\n", stream_copy.size());
            eng.reset();
            std::vector<int32_t> replay(stream_copy.begin(), stream_copy.end());
            if (!replay.empty()) eng.prefill(replay);
            std::fprintf(stderr, "replayed.\n");
            continue;
        }
        if (line.empty()) continue;

        std::vector<int32_t> delta;
        if (first_turn) {
            // turn 1 renders through the real wave-1 template machinery, segment-wise encoded
            ember::text::Value msgs = Value::make_array();
            if (!system_prompt.empty()) {
                Value sys = Value::make_object();
                sys.set("role", Value::make_string("system"));
                sys.set("content", Value::make_string(system_prompt));
                msgs.array.push_back(std::move(sys));
            }
            Value user = Value::make_object();
            user.set("role", Value::make_string("user"));
            user.set("content", Value::make_string(line));
            msgs.array.push_back(std::move(user));

            ember::text::ChatRenderInput input;
            input.messages = &msgs;
            input.add_generation_prompt = true;
            ember::text::PreparedPrompt prepared = ember::text::render_chat(eng.chat_template(), input);
            ember::text::EncodeOptions eopt;
            eopt.add_specials = false;
            for (const auto& seg : prepared.segments()) {
                eopt.parse_special = !seg.is_input;
                const std::vector<int32_t> enc = eng.tokenizer().encode(seg.text, eopt);
                delta.insert(delta.end(), enc.begin(), enc.end());
            }
        } else {
            delta = conv.user_turn_delta(line);
            if (!conv.continuation_valid()) {
                std::fprintf(stderr,
                    "note: previous turn was cut off (budget) — continuation is mechanically exact "
                    "but no longer template-shaped\n");
            }
        }

        if (eng.stream().size() + delta.size() + static_cast<size_t>(max_tokens) > eng.options().max_context) {
            std::fprintf(stderr, "context would overflow at %zu positions — the exact stream cannot "
                                 "be shortened; start a new session or raise --max-context\n",
                         eng.stream().size());
            continue;
        }

        const double pf0 = now_ms();
        std::vector<StepRecord> recs = eng.prefill(delta);
        const double prefill_wall = now_ms() - pf0;

        InklingOutputParser parser(markers, false);
        std::string reasoning, content;
        int calls = 0;
        bool natural = false;

        std::fprintf(stderr, "assistant> ");
        GenerationResult gen = eng.generate_greedy(recs.back().next_token, max_tokens, [&](uint32_t g) {
            const bool special = eng.tokenizer().is_special(static_cast<int32_t>(g));
            const std::string bytes =
                special ? std::string() : eng.tokenizer().token_bytes(static_cast<int32_t>(g));
            for (const OutputEvent& ev : parser.feed(static_cast<int32_t>(g), bytes)) {
                switch (ev.kind) {
                    case OutputEvent::K::ReasoningText:
                        reasoning += ev.text;
                        break;
                    case OutputEvent::K::ContentText:
                        content += ev.text;
                        std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
                        std::fflush(stdout);
                        break;
                    case OutputEvent::K::ToolCall:
                        ++calls;
                        std::fprintf(stdout, "\n[tool call %s %s]\n", ev.call_name.c_str(),
                                     ev.call_arguments_json.c_str());
                        break;
                    case OutputEvent::K::TurnEnd:
                        natural = true;
                        break;
                }
            }
            return !natural;
        });
        for (const OutputEvent& ev : parser.finish()) {
            if (ev.kind == OutputEvent::K::ContentText) {
                content += ev.text;
                std::fwrite(ev.text.data(), 1, ev.text.size(), stdout);
            }
            if (ev.kind == OutputEvent::K::ToolCall) {
                ++calls;
                std::fprintf(stdout, "\n[tool call %s %s]\n", ev.call_name.c_str(),
                             ev.call_arguments_json.c_str());
            }
        }
        std::printf("\n");
        if (!reasoning.empty()) {
            std::fprintf(stderr, "[reasoning %zu bytes hidden]\n", reasoning.size());
        }
        conv.finish_turn(gen.tokens.empty() ? -1 : static_cast<int32_t>(gen.tokens.back()));
        first_turn = false;

        const double feeds = gen.steps.empty() ? 1.0 : static_cast<double>(gen.steps.size());
        std::fprintf(stderr,
            "[turn: prefill %zu tok in %.0fms | gen %zu tok: device %.3fms/feed (%.1f tok/s), wall %.3fms/feed (%.1f tok/s), natural=%d calls=%d]\n",
            delta.size(), prefill_wall, gen.tokens.size(), gen.device_ms_sum / feeds,
            1000.0 / (gen.device_ms_sum / feeds), gen.feed_wall_ms_sum / feeds,
            1000.0 / (gen.feed_wall_ms_sum / feeds), natural ? 1 : 0, calls);
    }
    return 0;
}

// ---------------------------------------------------------------- serve ----

struct BudgetedChatRun {
    int completion_tokens = 0;
    int thinking_tokens = 0;
    bool budget_hit = false;
    bool emit_ok = true;
    double wall_ms = 0.0;
    double device_ms = 0.0;
};

// Detects exact periodic token repetition at the tail of `recent`.
// Returns the cycle period `p` (> 0) if a true death-loop is detected, or 0 otherwise.
size_t detect_token_loop(const std::vector<uint32_t>& recent) {
    const size_t n = recent.size();
    if (n < 32) return 0;
    const size_t max_p = std::min<size_t>(128, n / 4);
    for (size_t p = 1; p <= max_p; ++p) {
        const size_t min_reps = (p == 1) ? 32 : (p <= 8 ? 12 : (p <= 32 ? 6 : 4));
        const size_t need = p * min_reps;
        if (n < need) continue;
        // Fast pre-check on last element of each period before full scan
        const uint32_t last = recent[n - 1];
        if (recent[n - 1 - p] != last || recent[n - 1 - 2 * p] != last) continue;
        bool match = true;
        const size_t start = n - need;
        for (size_t i = start + p; i < n; ++i) {
            if (recent[i] != recent[i - p]) {
                match = false;
                break;
            }
        }
        if (match) return p;
    }
    return 0;
}

BudgetedChatRun generate_chat_budgeted(
    ServeEngine& eng, ember::serve::ChatSession& session, uint32_t seed, int max_tokens,
    int thinking_budget, const InklingMarkers& markers,
    float temperature, float min_p, uint64_t rng_seed,
    const std::function<bool(const std::vector<Value>&)>& emit_chunks) {
    BudgetedChatRun out;

    static const bool loop_guard_on = [] {
        const char* v = std::getenv("EMBER_LOOP_GUARD");
        return !v || std::atoi(v) != 0;
    }();

    const std::vector<int32_t> force_ids = {markers.end, markers.header, markers.text};
    bool budget_armed = false;
    bool skipped_for_budget = false;
    bool injected = false;
    size_t loop_broke_period = 0;
    uint32_t gen_seed = seed;
    std::vector<uint32_t> recent_toks;
    recent_toks.reserve(1024);

    while (!session.halted()) {
        const int remaining = max_tokens - session.completion_tokens();
        if (remaining <= 0) break;
        GenerationResult gen = eng.generate_greedy(gen_seed, remaining, [&](uint32_t tok) -> bool {
            if (budget_armed) {
                // This speculative next token is never fed or published. Its position in the
                // generation callback proves the budget-reaching token has already entered KV.
                skipped_for_budget = true;
                return false;
            }
            const bool special = eng.tokenizer().is_special(static_cast<int32_t>(tok));
            const bool counts_thinking = !special && session.in_thinking();
            auto chunks = session.feed(static_cast<int32_t>(tok));
            if (!emit_chunks(chunks)) {
                out.emit_ok = false;
                return false;
            }
            if (counts_thinking) {
                ++out.thinking_tokens;
                if (!injected && thinking_budget > 0 && out.thinking_tokens >= thinking_budget &&
                    session.in_thinking() && !session.halted()) {
                    budget_armed = true;
                }
            }
            if (loop_guard_on && !session.halted() && !budget_armed) {
                recent_toks.push_back(tok);
                if (recent_toks.size() > 640) {
                    recent_toks.erase(recent_toks.begin(), recent_toks.begin() + 128);
                }
                const size_t cyc = detect_token_loop(recent_toks);
                if (cyc > 0) {
                    if (!injected && session.in_thinking()) {
                        loop_broke_period = cyc;
                        budget_armed = true;
                    } else {
                        std::fprintf(stderr, "[chat] loop-guard: halted %zu-tok cycle at %d tok\n",
                                     cyc, session.completion_tokens());
                        std::fflush(stderr);
                        return false;
                    }
                }
            }
            return !session.halted();
        }, temperature, min_p, rng_seed);
        out.wall_ms += gen.wall_ms;
        out.device_ms += gen.device_ms_sum;

        if (!skipped_for_budget || injected || session.halted() || !out.emit_ok) break;
        if (session.completion_tokens() + static_cast<int>(force_ids.size()) > max_tokens) break;
        if (eng.stream().size() + force_ids.size() > eng.options().max_context) break;

        if (loop_broke_period > 0) {
            std::fprintf(stderr, "[chat] loop-guard: broke %zu-tok thinking cycle at %d tok -> forcing answer\n",
                         loop_broke_period, session.completion_tokens());
        } else {
            std::fprintf(stderr, "[chat] thinking budget hit at %d tok -> forcing answer\n", thinking_budget);
        }
        std::fflush(stderr);
        const double inj0 = now_ms();
        std::vector<StepRecord> recs = eng.prefill(force_ids, temperature, min_p, rng_seed);
        for (int32_t id : force_ids) {
            auto chunks = session.feed(id);
            if (!emit_chunks(chunks)) {
                out.emit_ok = false;
                break;
            }
        }
        const double inj_wall = now_ms() - inj0;
        out.wall_ms += inj_wall;
        for (const StepRecord& rec : recs) out.device_ms += rec.device_ms;
        injected = true;
        out.budget_hit = true;
        budget_armed = false;
        skipped_for_budget = false;
        loop_broke_period = 0;
        recent_toks.clear();
        if (!out.emit_ok || session.halted()) break;
        gen_seed = recs.back().next_token;
    }

    out.completion_tokens = session.completion_tokens();
    return out;
}

struct ToolCallTokenRewrite {
    std::vector<int32_t> canonical;
    std::vector<int32_t> raw;
};

void record_tool_call_rewrites(const ServeEngine& eng,
                               const InklingMarkers& markers,
                               size_t gen_start_pos,
                               std::vector<ToolCallTokenRewrite>& rewrites) {
    if (!eng.has_chat_template()) return;
    const auto& st = eng.stream();
    if (gen_start_pos >= st.size()) return;
    const auto& tok = eng.tokenizer();

    size_t i = gen_start_pos;
    while (i < st.size()) {
        if (static_cast<int32_t>(st[i]) != markers.call) {
            ++i;
            continue;
        }
        // Find enclosing markers.header before i and markers.end after i.
        size_t hdr = i;
        while (hdr > gen_start_pos && static_cast<int32_t>(st[hdr]) != markers.header) --hdr;
        if (static_cast<int32_t>(st[hdr]) != markers.header) {
            ++i;
            continue;
        }
        size_t end = i + 1;
        while (end < st.size() && static_cast<int32_t>(st[end]) != markers.end) ++end;
        if (end >= st.size()) break;

        std::string region;
        for (size_t k = i + 1; k < end; ++k) {
            const int32_t tid = static_cast<int32_t>(st[k]);
            if (!tok.is_special(tid)) region += tok.token_bytes(tid);
        }
        std::string fn_name, args_json;
        if (ember::text::parse_inkling_call(region, "", fn_name, args_json)) {
            Value parsed_args;
            ember::text::JsonError jerr;
            if (ember::text::json_parse(args_json, parsed_args, jerr) && parsed_args.is_object()) {
                Value fn = Value::make_object();
                fn.set("name", Value::make_string(fn_name));
                fn.set("arguments", std::move(parsed_args));
                Value tc = Value::make_object();
                tc.set("id", Value::make_string("c"));
                tc.set("type", Value::make_string("function"));
                tc.set("function", std::move(fn));
                Value tcs = Value::make_array();
                tcs.array.push_back(std::move(tc));
                Value msg = Value::make_object();
                msg.set("role", Value::make_string("assistant"));
                msg.set("tool_calls", std::move(tcs));
                Value msgs = Value::make_array();
                msgs.array.push_back(std::move(msg));

                ember::text::ChatRenderInput ci;
                ci.messages = &msgs;
                ci.add_generation_prompt = false;
                try {
                    const ember::text::PreparedPrompt prep = ember::text::render_chat(eng.chat_template(), ci);
                    std::vector<int32_t> rendered;
                    ember::text::EncodeOptions eopt;
                    eopt.add_specials = false;
                    for (const auto& seg : prep.segments()) {
                        eopt.parse_special = !seg.is_input;
                        const auto ids = tok.encode(seg.text, eopt);
                        rendered.insert(rendered.end(), ids.begin(), ids.end());
                    }
                    // Extract the canonical <|message_model|>...<|end_message|> span containing markers.call
                    auto call_it = std::find(rendered.begin(), rendered.end(), markers.call);
                    if (call_it != rendered.end()) {
                        auto h_it = call_it;
                        while (h_it != rendered.begin() && *h_it != markers.header) --h_it;
                        auto e_it = std::find(call_it + 1, rendered.end(), markers.end);
                        if (*h_it == markers.header && e_it != rendered.end()) {
                            std::vector<int32_t> canonical(h_it, e_it + 1);
                            std::vector<int32_t> raw;
                            raw.reserve(end - hdr + 1);
                            for (size_t k = hdr; k <= end; ++k) raw.push_back(static_cast<int32_t>(st[k]));
                            if (canonical != raw) {
                                bool exists = false;
                                for (auto& r : rewrites) {
                                    if (r.canonical == canonical) {
                                        r.raw = raw;
                                        exists = true;
                                        break;
                                    }
                                }
                                if (!exists) {
                                    if (rewrites.size() >= 64) rewrites.erase(rewrites.begin());
                                    rewrites.push_back({std::move(canonical), std::move(raw)});
                                }
                            }
                        }
                    }
                } catch (...) {
                }
            }
        }
        i = end + 1;
    }
}

void apply_tool_call_rewrites(std::vector<int32_t>& prompt,
                              const std::vector<ToolCallTokenRewrite>& rewrites) {
    if (rewrites.empty() || prompt.empty()) return;
    for (const auto& rw : rewrites) {
        if (rw.canonical.empty() || rw.canonical.size() > prompt.size()) continue;
        size_t pos = 0;
        while (pos + rw.canonical.size() <= prompt.size()) {
            auto it = std::search(prompt.begin() + static_cast<ptrdiff_t>(pos), prompt.end(),
                                  rw.canonical.begin(), rw.canonical.end());
            if (it == prompt.end()) break;
            const size_t idx = static_cast<size_t>(it - prompt.begin());
            prompt.erase(it, it + static_cast<ptrdiff_t>(rw.canonical.size()));
            prompt.insert(prompt.begin() + static_cast<ptrdiff_t>(idx), rw.raw.begin(), rw.raw.end());
            pos = idx + rw.raw.size();
        }
    }
}

int run_serve(ServeEngine& eng, uint16_t port, const std::string& bind, int global_thinking_budget) {
    eng.start();
    print_startup(eng);
    CompletionService service(eng);
    uint64_t chat_req_seq = 0;
    const InklingMarkers markers = InklingMarkers::resolve(eng.tokenizer());
    std::vector<ToolCallTokenRewrite> tc_rewrites;

    HttpServer server(port, [&](const HttpRequest& req) -> HttpResponse {
        HttpResponse resp;
        if (req.method == "GET" && req.path == "/health") {
            resp.body = "{\"status\":\"ok\"}";
            return resp;
        }
        if (req.method == "GET" && req.path == "/v1/models") {
            resp.body = "{\"object\":\"list\",\"data\":[{\"id\":\"inkling-2-mini\",\"object\":\"model\",\"owned_by\":\"ember\"}]}";
            return resp;
        }
        if (req.method == "POST" && req.path == "/v1/chat/completions") {
            Value body;
            ember::text::JsonError jerr;
            if (!ember::text::json_parse(req.body, body, jerr)) {
                resp.status = 400;
                resp.body = "{\"error\":{\"message\":\"malformed JSON\",\"type\":\"invalid_request_error\"}}";
                return resp;
            }
            ember::serve::ChatCompletionRequest creq;
            ember::serve::RequestError rerr;
            if (!ember::serve::parse_chat_completion_request(body, creq, rerr)) {
                resp.status = rerr.status;
                resp.body = ember::text::json_write(ember::serve::make_error_object(rerr));
                return resp;
            }
            ember::serve::SessionConfig scfg;
            scfg.tokenizer = &eng.tokenizer();
            scfg.chat_template = eng.has_chat_template() ? &eng.chat_template() : nullptr;
            scfg.markers = markers;
            scfg.model = creq.model.empty() ? "inkling-2-mini" : creq.model;
            scfg.request_id = "chatcmpl-ember-" + std::to_string(++chat_req_seq);
            scfg.created = static_cast<int64_t>(std::time(nullptr));

            std::shared_ptr<ember::serve::ChatSession> session;
            try {
                session = std::make_shared<ember::serve::ChatSession>(scfg, creq);
            } catch (const ember::serve::SessionError& se) {
                resp.status = se.status;
                resp.body = "{\"error\":{\"message\":\"" + std::string(se.what()) + "\",\"type\":\"invalid_request_error\"}}";
                return resp;
            }
            std::vector<int32_t> prompt = session->prompt_tokens();
            apply_tool_call_rewrites(prompt, tc_rewrites);
            if (prompt.empty()) {
                resp.status = 400;
                resp.body = "{\"error\":{\"message\":\"empty prompt\",\"type\":\"invalid_request_error\"}}";
                return resp;
            }
            if (prompt.size() + 1 >= eng.options().max_context) {
                resp.status = 400;
                resp.body = "{\"error\":{\"message\":\"prompt exceeds max_context\",\"type\":\"invalid_request_error\"}}";
                return resp;
            }

            const float req_temp = creq.temperature.has_value() ? static_cast<float>(*creq.temperature) : 0.6f;
            const float req_min_p = creq.min_p.has_value() && *creq.min_p > 0.0
                ? static_cast<float>(*creq.min_p)
                : (req_temp > 0.0f ? 0.05f : 0.0f);
            const bool req_has_seed = creq.seed.has_value();
            const uint64_t req_seed = req_has_seed
                ? *creq.seed
                : (static_cast<uint64_t>(std::time(nullptr)) ^ (chat_req_seq * 0x9e3779b97f4a7c15ull));

            // Exact prefix reuse when the prompt extends the current fed stream; otherwise reset.
            struct PrefillInfo { uint32_t seed = 0; size_t prompt_toks = 0; size_t reused_toks = 0; double pf_ms = 0.0; };
            auto prepare_and_prefill = [&eng, session, prompt, req_temp, req_min_p, req_seed, req_has_seed]() -> PrefillInfo {
                PrefillInfo info;
                const std::vector<int32_t>& p = prompt;
                info.prompt_toks = p.size();
                const double t0 = now_ms();
                if (!session->image_urls().empty()) {
                    const auto& urls = session->image_urls();
                    size_t suffix_p_idx = 0, suffix_img_idx = 0;
                    if (eng.match_multimodal_prefix(p, urls, suffix_p_idx, suffix_img_idx)) {
                        if (suffix_p_idx == p.size()) {
                            if ((req_temp == 0.0f || req_has_seed) && eng.has_output()) {
                                info.reused_toks = eng.stream().size();
                                info.prompt_toks = info.reused_toks;
                                info.seed = eng.last_output();
                                info.pf_ms = now_ms() - t0;
                                return info;
                            }
                        } else {
                            info.reused_toks = eng.stream().size();
                            std::vector<int32_t> suffix_ids(p.begin() + static_cast<ptrdiff_t>(suffix_p_idx), p.end());
                            std::vector<std::string> suffix_urls(urls.begin() + static_cast<ptrdiff_t>(suffix_img_idx), urls.end());
                            auto recs = eng.prefill_multimodal(suffix_ids, suffix_urls, req_temp, req_min_p, req_seed);
                            info.prompt_toks = info.reused_toks + recs.size();
                            info.seed = recs.back().next_token;
                            info.pf_ms = now_ms() - t0;
                            return info;
                        }
                    }
                    if (!eng.stream().empty()) eng.reset();
                    auto recs = eng.prefill_multimodal(p, urls, req_temp, req_min_p, req_seed);
                    info.prompt_toks = recs.size();
                    info.seed = recs.back().next_token;
                    info.pf_ms = now_ms() - t0;
                    return info;
                }
                const size_t lcp = eng.stream_lcp(p);
                if ((req_temp == 0.0f || req_has_seed) && lcp == eng.stream().size() && lcp == p.size() && eng.has_output()) {
                    info.reused_toks = lcp;
                    info.seed = eng.last_output();
                    info.pf_ms = now_ms() - t0;
                    return info;
                }
                if (lcp > 0 && lcp == eng.stream().size() && lcp < p.size()) {
                    info.reused_toks = lcp;
                    const size_t delta_n = p.size() - lcp;
                    if (delta_n >= 64 && !eng.dspark_active()) {
                        const size_t split = p.size() - 8;
                        std::vector<int32_t> head(p.begin() + static_cast<ptrdiff_t>(lcp),
                                                  p.begin() + static_cast<ptrdiff_t>(split));
                        std::vector<int32_t> tail(p.begin() + static_cast<ptrdiff_t>(split), p.end());
                        eng.prefill(head, 0.0f, 0.0f, 0);
                        eng.save_prefix_checkpoint();
                        auto recs = eng.prefill(tail, req_temp, req_min_p, req_seed);
                        info.seed = recs.back().next_token;
                    } else {
                        std::vector<int32_t> delta(p.begin() + static_cast<ptrdiff_t>(lcp), p.end());
                        auto recs = eng.prefill(delta, req_temp, req_min_p, req_seed);
                        info.seed = recs.back().next_token;
                    }
                    info.pf_ms = now_ms() - t0;
                    return info;
                }
                if (eng.can_restore_checkpoint(p)) {
                    size_t rpos = eng.restore_prefix_checkpoint(p);
                    if (rpos == p.size() && req_temp > 0.0f && !req_has_seed) {
                        eng.reset();
                        rpos = 0;
                    }
                    info.reused_toks = rpos;
                    if ((req_temp == 0.0f || req_has_seed) && rpos == p.size()) {
                        info.seed = eng.last_output();
                        info.pf_ms = now_ms() - t0;
                        return info;
                    }
                    const size_t delta_n = p.size() - rpos;
                    if (delta_n >= 64 && !eng.dspark_active()) {
                        const size_t split = p.size() - 8;
                        std::vector<int32_t> head(p.begin() + static_cast<ptrdiff_t>(rpos),
                                                  p.begin() + static_cast<ptrdiff_t>(split));
                        std::vector<int32_t> tail(p.begin() + static_cast<ptrdiff_t>(split), p.end());
                        eng.prefill(head, 0.0f, 0.0f, 0);
                        eng.save_prefix_checkpoint();
                        auto recs = eng.prefill(tail, req_temp, req_min_p, req_seed);
                        info.seed = recs.back().next_token;
                    } else {
                        std::vector<int32_t> delta(p.begin() + static_cast<ptrdiff_t>(rpos), p.end());
                        auto recs = eng.prefill(delta, req_temp, req_min_p, req_seed);
                        info.seed = recs.back().next_token;
                    }
                    info.pf_ms = now_ms() - t0;
                    return info;
                }
                if (!eng.stream().empty()) eng.reset();
                if (p.size() >= 256 && !eng.dspark_active()) {
                    const size_t split = p.size() - 8;
                    std::vector<int32_t> head(p.begin(), p.begin() + static_cast<ptrdiff_t>(split));
                    std::vector<int32_t> tail(p.begin() + static_cast<ptrdiff_t>(split), p.end());
                    eng.prefill(head, 0.0f, 0.0f, 0);
                    eng.save_prefix_checkpoint();
                    auto recs = eng.prefill(tail, req_temp, req_min_p, req_seed);
                    info.seed = recs.back().next_token;
                } else {
                    auto recs = eng.prefill(p, req_temp, req_min_p, req_seed);
                    info.seed = recs.back().next_token;
                }
                info.pf_ms = now_ms() - t0;
                return info;
            };

            const int avail = static_cast<int>(eng.options().max_context - prompt.size());
            const int max_tok = creq.max_tokens.has_value()
                ? std::max(1, std::min(*creq.max_tokens, avail))
                : std::min(8192, avail);
            const int thinking_budget = creq.thinking_budget.has_value()
                ? *creq.thinking_budget
                : global_thinking_budget;
            if (creq.stream) {
                resp.content_type = "text/event-stream";
                resp.stream_writer = [&eng, &markers, &tc_rewrites, session, prepare_and_prefill, max_tok, thinking_budget, req_temp, req_min_p, req_seed](
                                         const std::function<bool(const std::string&)>& send_fn) {
                    try {
                        const PrefillInfo pf = prepare_and_prefill();
                        const size_t gen_start_pos = eng.stream().size();
                        const size_t new_pf = pf.prompt_toks - pf.reused_toks;
                        const double pf_tps = pf.pf_ms > 0.0 ? (1000.0 * static_cast<double>(new_pf) / pf.pf_ms) : 0.0;
                        std::fprintf(stderr, "[chat] prefill %zu/%zu tok (reused %zu) in %.1f ms (%.1f tok/s) | temp=%.2f min_p=%.2f\n",
                                     new_pf, pf.prompt_toks, pf.reused_toks, pf.pf_ms, pf_tps, req_temp, req_min_p);
                        std::fflush(stderr);
                        for (const Value& ch : session->initial_chunks()) {
                            if (!send_fn(ember::serve::sse_frame(ch))) return;
                        }
                        auto emit_chunks = [&](const std::vector<Value>& chunks) -> bool {
                            for (const Value& ch : chunks) {
                                if (!send_fn(ember::serve::sse_frame(ch))) return false;
                            }
                            return true;
                        };
                        const BudgetedChatRun brun = generate_chat_budgeted(
                            eng, *session, pf.seed, max_tok, thinking_budget, markers,
                            req_temp, req_min_p, req_seed, emit_chunks);
                        if (brun.emit_ok) {
                            for (const Value& ch : session->finish_chunks()) {
                                if (!send_fn(ember::serve::sse_frame(ch))) return;
                            }
                            send_fn(ember::serve::kSseDoneFrame);
                        }
                        if (session->finish_reason() == ember::serve::FinishReason::ToolCalls) {
                            record_tool_call_rewrites(eng, markers, gen_start_pos, tc_rewrites);
                        }
                        const size_t ntok = static_cast<size_t>(brun.completion_tokens);
                        const double wall_tps = brun.wall_ms > 0.0 ? (1000.0 * static_cast<double>(ntok) / brun.wall_ms) : 0.0;
                        const double dev_tps = brun.device_ms > 0.0 ? (1000.0 * static_cast<double>(ntok) / brun.device_ms) : 0.0;
                        std::fprintf(stderr,
                            "[chat] done: %zu tok in %.1f ms | %.2f tok/s wall | %.2f tok/s dev | ctx=%zu/%llu | reason=%s\n",
                            ntok, brun.wall_ms, wall_tps, dev_tps,
                            eng.stream().size(), (unsigned long long)eng.options().max_context,
                            ember::serve::finish_reason_name(session->finish_reason()));
                        std::fflush(stderr);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "serve stream error: %s\n", e.what());
                        std::fflush(stderr);
                    }
                };
                return resp;
            }

            try {
                const PrefillInfo pf = prepare_and_prefill();
                const size_t gen_start_pos = eng.stream().size();
                const auto emit_chunks = [](const std::vector<Value>&) -> bool { return true; };
                const BudgetedChatRun brun = generate_chat_budgeted(
                    eng, *session, pf.seed, max_tok, thinking_budget, markers,
                    req_temp, req_min_p, req_seed, emit_chunks);
                if (session->finish_reason() == ember::serve::FinishReason::ToolCalls) {
                    record_tool_call_rewrites(eng, markers, gen_start_pos, tc_rewrites);
                }
                const size_t ntok = static_cast<size_t>(brun.completion_tokens);
                const double wall_tps = brun.wall_ms > 0.0 ? (1000.0 * static_cast<double>(ntok) / brun.wall_ms) : 0.0;
                const double dev_tps = brun.device_ms > 0.0 ? (1000.0 * static_cast<double>(ntok) / brun.device_ms) : 0.0;
                std::fprintf(stderr,
                    "[chat] done: prompt=%zu(reused=%zu) pf=%.1fms | %zu tok in %.1f ms | %.2f tok/s wall | %.2f tok/s dev | reason=%s\n",
                    pf.prompt_toks, pf.reused_toks, pf.pf_ms, ntok, brun.wall_ms, wall_tps, dev_tps,
                    ember::serve::finish_reason_name(session->finish_reason()));
                std::fflush(stderr);
                ember::text::JsonWriteOptions wopt;
                wopt.item_separator = ",";
                wopt.key_separator = ":";
                resp.body = ember::text::json_write(session->completion(), wopt);
                return resp;
            } catch (const std::exception& e) {
                resp.status = 500;
                resp.body = "{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\"}}";
                std::fprintf(stderr, "serve chat error: %s\n", e.what());
                std::fflush(stderr);
                return resp;
            }
        }
        if (req.method == "POST" && req.path == "/v1/completions") {
            Value body;
            ember::text::JsonError jerr;
            if (!ember::text::json_parse(req.body, body, jerr)) {
                resp.status = 400;
                resp.body = "{\"error\":{\"message\":\"malformed JSON: " + jerr.message +
                            "\",\"type\":\"invalid_request_error\"}}";
                return resp;
            }
            try {
                Value out = service.handle_completion(body);
                ember::text::JsonWriteOptions wopt;
                wopt.item_separator = ",";
                wopt.key_separator = ":";
                resp.body = ember::text::json_write(out, wopt);
                return resp;
            } catch (const ServiceError& e) {
                resp.status = e.status;
                std::string msg = e.message;
                // crude escape: error messages here carry no quotes/backslashes by construction
                resp.body = "{\"error\":{\"message\":\"" + msg +
                            "\",\"type\":\"invalid_request_error\",\"param\":\"" + e.param + "\"}}";
                return resp;
            } catch (const std::exception& e) {
                resp.status = 500;
                resp.body = "{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\"}}";
                std::fprintf(stderr, "serve: internal error: %s\n", e.what());
                return resp;
            }
        }
        resp.status = 404;
        resp.body = "{\"error\":{\"message\":\"not found\",\"type\":\"invalid_request_error\"}}";
        return resp;
    }, bind);
    std::fprintf(stderr, "serving /v1/chat/completions (SSE) + /v1/completions + /v1/models on http://%s:%u\n",
                 bind.c_str(), port);
    std::fflush(stderr);
    server.run();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    // UTF-8 console output so detokenized text prints correctly
    SetConsoleOutputCP(CP_UTF8);
#endif
    try {
        std::string model_path;
        ServeEngine::Options opts;
        std::string mode;
        size_t i = 1;
        // common args first; the first non-flag token is the mode
        std::vector<std::string> rest;
        bool fast_flag = false, validate_flag = false;
        int global_thinking_budget = 0;
        std::string sync_flag;
        for (; i < static_cast<size_t>(argc); ++i) {
            const std::string a = argv[i];
            auto need = [&](const char* name) -> std::string {
                if (i + 1 >= static_cast<size_t>(argc)) throw std::runtime_error(std::string("missing value for ") + name);
                return argv[++i];
            };
            if (a == "--model") model_path = need("--model");
            else if (a == "--max-context") opts.max_context = std::stoull(need("--max-context"));
            else if (a == "--no-graph") opts.use_graph = false;
            else if (a == "--verbose-loading") opts.verbose_loading = true;
            else if (a == "--fast") fast_flag = true;
            else if (a == "--no-tail-skip") opts.prefill_skip_dead_tail = false;
            else if (a == "--no-batched-prefill") opts.batched_prefill = false;
            else if (a == "--prefill-width") opts.prefill_width = std::stoi(need("--prefill-width"));
            else if (a == "--validate-batched-handoff") opts.validate_batched_handoff = true;
            else if (a == "--prefill-state-check") opts.prefill_state_check = true;
            else if (a == "--validate") validate_flag = true;
            else if (a == "--sync") sync_flag = need("--sync");
            else if (a == "--draft") opts.draft_model_path = need("--draft");
            else if (a == "--draft-k") opts.draft_k = std::stoi(need("--draft-k"));
            else if (a == "--mmproj") opts.mmproj_path = need("--mmproj");
            else if (a == "--thinking-budget") {
                global_thinking_budget = std::stoi(need("--thinking-budget"));
                if (global_thinking_budget < 0) throw std::runtime_error("--thinking-budget must be non-negative");
            }
            else if (a == "--help" || a == "-h") { usage(); return 0; }
            else if (!a.empty() && a[0] != '-' && mode.empty()) mode = a;
            else rest.push_back(a);
        }
        if (model_path.empty() || mode.empty()) {
            usage();
            return 2;
        }

        // Execution-policy defaults: bench validates (bitwise logits-FNV channel) unless
        // --fast is given; every production mode is fast unless --validate forces the
        // validation channel on. Device execution is identical either way — these flags
        // select host synchronization/readback policy only.
        opts.validation_mode = validate_flag || opts.validate_batched_handoff ||
                               (mode == "bench" && !fast_flag);
        if (!sync_flag.empty()) {
            if (sync_flag == "stream") opts.fast_sync_stream = true;
            else if (sync_flag == "spin") opts.fast_sync_stream = false;
            else throw std::runtime_error("--sync must be spin or stream");
        }

        ServeEngine eng;
        eng.open(model_path, opts);

        if (mode == "bench") {
            std::string ids_csv, text, logpath, textfile;
            int generate = 32;
            bool parse_special = false;
            for (size_t k = 0; k < rest.size(); ++k) {
                if (rest[k] == "--ids") ids_csv = rest.at(++k);
                else if (rest[k] == "--text") text = rest.at(++k);
                else if (rest[k] == "--text-file") textfile = rest.at(++k);
                else if (rest[k] == "--generate") generate = std::stoi(rest.at(++k));
                else if (rest[k] == "--log") logpath = rest.at(++k);
                else if (rest[k] == "--parse-special") parse_special = true;
                else throw std::runtime_error("unknown bench arg: " + rest[k]);
            }
            if (!textfile.empty()) text = read_all(textfile);
            std::vector<int32_t> prompt;
            if (!ids_csv.empty()) {
                for (uint32_t v : parse_ids(ids_csv)) prompt.push_back(static_cast<int32_t>(v));
            } else {
                ember::text::EncodeOptions eopt;
                eopt.parse_special = parse_special;
                eopt.add_specials = false;
                prompt = eng.tokenizer().encode(text, eopt);
                std::fprintf(stderr, "bench text encoded to %zu tokens\n", prompt.size());
            }
            if (prompt.empty()) throw std::runtime_error("bench prompt is empty");
            return run_bench(eng, prompt, generate, logpath);
        }
        if (mode == "complete") {
            std::string text, textfile;
            int max_tokens = 128;
            bool parse_special = false;
            for (size_t k = 0; k < rest.size(); ++k) {
                if (rest[k] == "--text") text = rest.at(++k);
                else if (rest[k] == "--text-file") textfile = rest.at(++k);
                else if (rest[k] == "--max-tokens") max_tokens = std::stoi(rest.at(++k));
                else if (rest[k] == "--parse-special") parse_special = true;
                else throw std::runtime_error("unknown complete arg: " + rest[k]);
            }
            if (!textfile.empty()) text = read_all(textfile);
            if (text.empty()) throw std::runtime_error("empty prompt");
            return run_complete(eng, text, max_tokens, parse_special);
        }
        if (mode == "chat") {
            std::string sysprompt;
            int max_tokens = 256;
            for (size_t k = 0; k < rest.size(); ++k) {
                if (rest[k] == "--system") sysprompt = rest.at(++k);
                else if (rest[k] == "--max-tokens") max_tokens = std::stoi(rest.at(++k));
                else throw std::runtime_error("unknown chat arg: " + rest[k]);
            }
            return run_chat(eng, sysprompt, max_tokens);
        }
        if (mode == "serve") {
            uint16_t port = 8471;
            std::string bind = "127.0.0.1";
            for (size_t k = 0; k < rest.size(); ++k) {
                if (rest[k] == "--port") port = static_cast<uint16_t>(std::stoi(rest.at(++k)));
                else if (rest[k] == "--bind") bind = rest.at(++k);
                else throw std::runtime_error("unknown serve arg: " + rest[k]);
            }
            return run_serve(eng, port, bind, global_thinking_budget);
        }
        throw std::runtime_error("unknown mode: " + mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ember-serve: error: %s\n", e.what());
        return 1;
    }
}
