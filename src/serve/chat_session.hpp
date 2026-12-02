// ember::serve — the per-request chat session: the engine-independent generation logic of one
// chat-completions request.
//
// Construction canonicalizes the messages, resolves the tool-choice mode into the render
// inputs (forced function opener, tools dropped for "none"), renders the template and encodes
// the prompt segment-wise: template segments parse special tokens, input segments never do.
// The runtime then feeds sampled tokens one at a time; the session counts the output budget,
// routes bytes through the Inkling output parser, applies the stop strings to the content
// channel with partial-match holdback, and produces either streaming chunks or the assembled
// completion object. Wave 1 has no transport and no engine: the session is driven by whoever
// owns the generation loop (the runtime's job, INTEGRATION.md), and tests drive it with
// scripted token sequences.
#pragma once

#include <cstdint>
#include <string>
#include <stdexcept>
#include <vector>

#include "serve/openai_chat.hpp"
#include "text/chat.hpp"
#include "text/jinja.hpp"
#include "text/tokenizer.hpp"

namespace ember::serve {

using ember::text::InklingMarkers;
using ember::text::ITokenizer;
using ember::text::JinjaTemplate;

struct SessionConfig {
    const ITokenizer* tokenizer = nullptr;
    const JinjaTemplate* chat_template = nullptr;
    InklingMarkers markers;
    std::string model = "inkling";
    std::string request_id = "chatcmpl-ember";
    std::int64_t created = 0;
};

enum class FinishReason : std::uint8_t { None, Stop, Length, ToolCalls };

const char* finish_reason_name(FinishReason reason);

// Thrown when the request cannot be prepared: template render errors (including the template's
// own raise_exception validation) and tool-choice inconsistencies. `status` is the HTTP status
// the transport would use; wave 1 has no transport, callers map it themselves.
struct SessionError : std::runtime_error {
    int status;
    explicit SessionError(const std::string& message, int status_ = 400)
        : std::runtime_error(message), status(status_) {}
};

class ChatSession {
public:
    ChatSession(const SessionConfig& config, ChatCompletionRequest request);

    // The encoded prompt: rendered segments in order, template segments with special parsing,
    // input segments without, then the forced-call opener when one is forced.
    const std::vector<std::int32_t>& prompt_tokens() const { return prompt_tokens_; }
    const std::vector<std::string>& image_urls() const { return image_urls_; }

    // The streaming role chunk, emitted once when generation starts (empty vector when the
    // request is not streaming).
    std::vector<Value> initial_chunks() const;

    // Feed one sampled token. Control tokens are fed to the output parser without bytes.
    // Returns the stream chunks this token produced (empty when not streaming or when the
    // stop-string holdback retains the bytes).
    std::vector<Value> feed(std::int32_t token);

    // True while the output parser is inside the model's thinking channel.
    bool in_thinking() const { return parser_.in_thinking(); }

    // True once generation must halt: end-of-turn token, stop string match, or the output
    // budget is exhausted.
    bool halted() const { return halted_; }
    FinishReason finish_reason() const { return finish_reason_; }

    // Terminal chunks for a streaming request: any held-back content tail, the finish chunk,
    // and the usage chunk when the request asked for it.
    std::vector<Value> finish_chunks();

    // The assembled non-streaming completion object.
    Value completion();

    int completion_tokens() const { return completion_tokens_; }
    int prompt_token_count() const { return static_cast<int>(prompt_tokens_.size()); }

private:
    SessionConfig config_;
    ChatCompletionRequest request_;

    std::vector<std::int32_t> prompt_tokens_;
    std::vector<std::string> image_urls_;
    ember::text::InklingOutputParser parser_;

    bool streaming_ = false;
    bool include_usage_ = false;
    bool halted_ = false;
    FinishReason finish_reason_ = FinishReason::None;
    int completion_tokens_ = 0;

    // assembled channels
    std::string reasoning_;
    std::string content_published_;   // content already emitted (or final for non-streaming)
    std::string content_pending_;     // stop-string holdback tail
    AssistantMessage message_;        // content/reasoning/calls accumulated for the final object
    int call_count_ = 0;
    bool finished_ = false;

    std::vector<Value> out_;  // per-call chunk accumulator

    void handle_events(const std::vector<ember::text::OutputEvent>& events);
    void publish_content();  // move publishable bytes out of content_pending_
    std::size_t stop_holdback() const;
    UsageStats usage() const;
};

} // namespace ember::serve
