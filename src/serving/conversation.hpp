// ember::serving — exact multi-turn continuation state.
//
// The device executor cannot roll back or re-render: the KV/conv state is whatever the fed
// token stream produced. Multi-turn chat is therefore implemented as exact continuation —
// the stream is append-only by construction and the assistant turns in it are the tokens the
// model actually generated (never a re-tokenization of rendered text, which is not guaranteed
// to round-trip through BPE). This is the same truth llama.cpp's server uses when it caches
// token ids per slot; re-rendering history is the approximation, not the other way round.
//
// The one template-structure fact the continuation needs is the user-turn envelope:
//   <|message_user|><|content_text|> CONTENT <|end_message|>
// taken from the Inkling template (tests/text/fixtures/inkling_template.jinja, same content as
// the GGUF-embedded template). It is verified against the live template at runtime by
// verify_user_envelope() and in the lane's host tests — see report for evidence.
//
// Turn lifecycle: generation halting on the end-of-turn token <|content_model_end_sampling|>
// leaves that token unfed (the consumer stopped on it). The next turn's delta is therefore
// [end_sampling] + user envelope. Halting for any other reason (budget, stop string, context
// exhaustion) leaves the assistant turn structurally incomplete; continuation is then invalid
// and the only correct recovery is an engine reset + full re-render prefill.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../text/jinja.hpp"
#include "../text/tokenizer.hpp"

namespace ember::serving {

class Conversation {
  public:
    explicit Conversation(const ember::text::ITokenizer& tokenizer);

    // control ids resolved from the vocabulary (-1 when absent; complete() checks)
    int32_t message_user() const { return message_user_; }
    int32_t content_text() const { return content_text_; }
    int32_t end_message() const { return end_message_; }
    int32_t end_sampling() const { return end_sampling_; }
    bool complete() const {
        return message_user_ >= 0 && content_text_ >= 0 && end_message_ >= 0 && end_sampling_ >= 0;
    }

    // The encoded user-turn envelope: [message_user, content_text] + content bytes encoded
    // with parse_special=false (injection protection) + [end_message].
    std::vector<int32_t> encode_user_turn(const std::string& content) const;

    // Tell the tracker how the last generation ended. `unfed_tail` is the final generated
    // token that was never fed into the engine. Feeding it next is exactly what uninterrupted
    // generation would have done, so continuation is always mechanically exact; what depends
    // on the halt reason is only template conformance (see below).
    void finish_turn(int32_t unfed_tail);

    // Template conformance of the continuation: true when the last turn ended on the
    // end-of-turn token, so the stream forms a well-formed conversation. False after a
    // budget/stop halt — continuation is still mechanically exact (the unfed tail is the
    // model's own output) but the conversation is no longer template-shaped; callers should
    // surface that honestly rather than refuse to continue.
    bool continuation_valid() const { return continuation_valid_; }

    // The full delta to prefill for the next user turn: unfed tail plus the user envelope.
    // Throws when no turn has finished yet (nothing to continue from).
    std::vector<int32_t> user_turn_delta(const std::string& content) const;

  private:
    const ember::text::ITokenizer& tokenizer_;
    int32_t message_user_ = -1;
    int32_t content_text_ = -1;
    int32_t end_message_ = -1;
    int32_t end_sampling_ = -1;
    int32_t unfed_tail_ = -1;
    bool continuation_valid_ = false;  // becomes true only after a natural turn end
};

// Probe validating the hardcoded envelope against the real chat template: renders a one-turn
// and a two-turn probe conversation and checks the user-turn byte envelope appears exactly
// where the continuation construction assumes. Returns true when the template shape matches.
// Cheap; intended to run once at startup and in host tests.
bool verify_user_envelope(const ember::text::JinjaTemplate& tpl,
                          const ember::text::ITokenizer& tokenizer);

} // namespace ember::serving
