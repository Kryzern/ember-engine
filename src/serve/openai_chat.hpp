// ember::serve — the OpenAI chat-completions request/response model.
//
// Wave 1 scope: protocol translation only, no transport. The request parser validates and
// normalizes the wire body into a typed request; the response builders produce the exact JSON
// shapes of the chat.completion object and the chat.completion.chunk stream (role delta first,
// content/reasoning deltas, tool-call deltas, finish chunk, usage chunk when
// stream_options.include_usage). Nothing here knows how generation runs; the session
// (chat_session.hpp) binds this model to the frontend.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "text/value.hpp"

namespace ember::serve {

using ember::text::Value;

struct ToolChoice {
    enum class Mode : std::uint8_t { Default, None, Auto, Required, Function } mode = Mode::Default;
    std::string function_name;  // Mode::Function
};

// One normalized chat-completions request. Fields left unset mean "server/engine default";
// normalization resolves only what the wire protocol itself defines (max_completion_tokens
// superseding max_tokens, stop given as a bare string, tool_choice shorthand objects).
struct ChatCompletionRequest {
    Value messages;  // array, canonicalized (tool-call arguments parsed, see text/chat.hpp)

    Value tools;  // array or none
    ToolChoice tool_choice;
    bool parallel_tool_calls = true;

    std::optional<double> temperature;
    std::optional<double> top_p;
    std::optional<int> top_k;
    std::optional<double> min_p;
    std::optional<double> presence_penalty;
    std::optional<double> frequency_penalty;
    std::optional<std::uint64_t> seed;

    std::optional<int> max_tokens;  // resolved: max_completion_tokens else max_tokens
    std::optional<int> thinking_budget;  // server-side forced-answer threshold; 0 disables

    std::vector<std::string> stop;  // at most 4

    bool stream = false;
    bool stream_include_usage = false;

    // verbatim request value: string effort word, number in [0, 0.99], or none when absent.
    // Inkling's template itself validates the vocabulary and range at render time.
    Value reasoning_effort;

    Value chat_template_kwargs;  // object or none; merged into the template context

    std::string model;  // echo field only; routing is not the session's concern
};

struct RequestError {
    std::string message;
    std::string param;       // wire field the error names, when known
    std::string type = "invalid_request_error";
    int status = 400;
};

// Validate and normalize. Strictness follows the reference servers: structural type errors are
// request errors; the chat template's own validation (roles, effort vocabulary, argument
// shapes) fires later at render time so its exact messages reach the client.
bool parse_chat_completion_request(const Value& body, ChatCompletionRequest& out, RequestError& err);

// The error object shape of the OpenAI API: {"error": {"message","type","param","code"}}.
Value make_error_object(const RequestError& err);

// ---------------------------------------------------------------------------
// response builders — pure functions producing protocol JSON
// ---------------------------------------------------------------------------

struct UsageStats {
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int total_tokens() const { return prompt_tokens + completion_tokens; }
};

Value make_usage(const UsageStats& usage);

// The non-streaming chat.completion. `content`/`reasoning` are the assembled channels,
// tool_calls the structured calls (id, type, function{name, arguments-json-string}).
struct AssistantMessage {
    std::string content;
    std::string reasoning;
    struct Call {
        std::string id;
        std::string name;
        std::string arguments_json;  // compact JSON object text
    };
    std::vector<Call> tool_calls;
};

Value make_completion_object(const std::string& id, const std::string& model, std::int64_t created,
                             const AssistantMessage& message, const char* finish_reason,
                             const UsageStats& usage);

// Streaming chunk builders. Every chunk carries the identity header; delta content varies.
Value make_chunk_role(const std::string& id, const std::string& model, std::int64_t created);
Value make_chunk_content(const std::string& id, const std::string& model, std::int64_t created,
                         std::string_view delta);
Value make_chunk_reasoning(const std::string& id, const std::string& model, std::int64_t created,
                           std::string_view delta);
// Tool-call streaming in two parts per OpenAI's shape: first the call header with name and an
// empty arguments string, then the arguments fragment(s).
Value make_chunk_tool_call_open(const std::string& id, const std::string& model, std::int64_t created,
                                int index, const std::string& call_id, const std::string& name);
Value make_chunk_tool_call_arguments(const std::string& id, const std::string& model, std::int64_t created,
                                     int index, std::string_view arguments_fragment);
Value make_chunk_finish(const std::string& id, const std::string& model, std::int64_t created,
                        const char* finish_reason);
// The terminal usage chunk: empty choices array, usage present (stream_options.include_usage).
Value make_chunk_usage(const std::string& id, const std::string& model, std::int64_t created,
                       const UsageStats& usage);

// One SSE wire frame for a chunk object: "data: <json>\n\n".
std::string sse_frame(const Value& chunk);
extern const char* const kSseDoneFrame;  // "data: [DONE]\n\n"

} // namespace ember::serve
