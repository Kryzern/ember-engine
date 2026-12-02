// ember::text — the chat layer: request canonicalization, template context assembly, and the
// Inkling 2 output parser.
//
// Input side: OpenAI chat-completions messages carry tool-call arguments as JSON strings, but
// Inkling's template only accepts parsed objects ("canonicalize upstream"), so the arguments of
// every assistant tool call are parsed here before rendering. The rendered prompt is segmented
// by input provenance (see jinja.hpp); the serving layer encodes template segments with
// parse_special=true and input segments with parse_special=false.
//
// Output side: Inkling's model writes every block header itself. The parser is token-driven —
// control tokens arrive as atomic ids, so control spellings in ordinary bytes can never confuse
// it — and publishes channel deltas: reasoning text, content text, completed tool calls. The
// semantics mirror the reference output session (see FRONTEND-DESIGN.md for the exact list):
// header name bytes are dropped, a block opening inside reasoning closes the reasoning first,
// undeclared-tools call markup is suppressed so the JSON flows as plain content, malformed
// calls fall back to content with their markup, and a parseable unterminated call at finish is
// still a call.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "text/jinja.hpp"
#include "text/tokenizer.hpp"
#include "text/value.hpp"

namespace ember::text {

// ----------------------------------------------------------------------------- input side ----

// Parse the JSON-string arguments of every assistant tool call into objects, in place.
// Arguments that are missing, null, already objects or unparseable are left as they are
// (the template raises the reference error for non-object arguments).
void canonicalize_tool_call_arguments(Value& messages);

struct ChatRenderInput {
    const Value* messages = nullptr;          // required array of message objects
    const Value* tools = nullptr;             // optional array of tool declarations
    const Value* reasoning_effort = nullptr;  // optional string or number
    const Value* extra_context = nullptr;     // optional object merged at top level
    bool add_generation_prompt = false;
    // When the request forces one function (OpenAI tool_choice with a function name), the
    // prompt is suffixed with the call's opener and generation resumes inside the JSON.
    std::string forced_tool_name;
    // Extra context values any template may reference: token spellings by role.
    std::string bos_token;
    std::string eos_token;
};

// Build the template context object. Input keys (messages/tools/kwargs) stay input-marked;
// everything assembled here is caller data, not template bytes.
Value build_chat_context(const ChatRenderInput& input);

// The rendered prompt plus the forced-call opener suffix, both as input-provenance segments
// ready for segmented encoding. `suffix_segments` is empty unless a tool is forced.
struct PreparedPrompt {
    RenderedPrompt rendered;
    std::vector<RenderSegment> suffix_segments;

    // All segments in encoding order: rendered segments then the suffix.
    std::vector<RenderSegment> segments() const;
};

// Render a chat template for one request. Throws TemplateError (including the template's own
// raise_exception messages, prefixed "Exception:").
PreparedPrompt render_chat(const JinjaTemplate& tpl, const ChatRenderInput& input);

// ---------------------------------------------------------------------------- output side ----

// The block markers, resolved as single token ids by exact spelling; -1 where the vocabulary
// lacks one. Inkling 2's vocabulary has all of them.
struct InklingMarkers {
    std::int32_t header = -1;        // <|message_model|>
    std::int32_t thinking = -1;      // <|content_thinking|>
    std::int32_t text = -1;          // <|content_text|>
    std::int32_t tool_error = -1;    // <|content_tool_error|>
    std::int32_t tool_text = -1;     // <|content_invoke_tool_text|>
    std::int32_t call = -1;          // <|content_invoke_tool_json|>
    std::int32_t end = -1;           // <|end_message|>
    std::int32_t end_sampling = -1;  // <|content_model_end_sampling|>

    static InklingMarkers resolve(const ITokenizer& tokenizer);
    bool complete() const;
    bool opens_content(std::int32_t token) const;  // thinking/text/tool_error/tool_text/call
};

struct OutputEvent {
    enum class K : std::uint8_t {
        ReasoningText,  // delta bytes of the reasoning channel
        ContentText,    // delta bytes of the content channel
        ToolCall,       // a complete structured call: name + arguments_json (compact object)
        TurnEnd,        // <|content_model_end_sampling|> or stream end
    } kind = K::ContentText;
    std::string text;
    std::string call_name;
    std::string call_arguments_json;
};

// Token-driven parser for one generation. Construct with the request's tool context:
// tools_declared mirrors the reference behavior of suppressing call markup when the request
// declared no tools (the JSON then surfaces as plain content); forced_tool starts the parser
// inside the forced call's JSON.
class InklingOutputParser {
public:
    InklingOutputParser(InklingMarkers markers, bool tools_declared, std::string forced_tool = "");

    // Feed one generated token: its id and its byte content (empty for control tokens).
    // Returns the events this token produced, in order.
    std::vector<OutputEvent> feed(std::int32_t token, std::string_view bytes);
    // Terminal events: a parseable unterminated call still counts; a malformed one falls back
    // to content. Invalid trailing UTF-8 becomes U+FFFD.
    std::vector<OutputEvent> finish();

    bool in_call() const { return state_ == State::Call; }
    bool in_thinking() const { return state_ == State::Thinking; }

private:
    enum class State : std::uint8_t { None, Header, Thinking, Text, Call };

    InklingMarkers markers_;
    bool tools_declared_ = false;
    std::string forced_tool_;
    bool forced_active_ = false;

    State state_ = State::None;
    bool reasoning_open_ = false;
    std::string call_region_;
    std::string pending_utf8_;

    std::vector<OutputEvent> events_;
    void emit_text(OutputEvent::K kind, std::string_view bytes);
    void close_call(bool terminated);
};

// A call JSON region `{"name":N,"args":{...}}` as a structured call; false when unreadable by
// the reference rules: object with only name/args members, non-empty string name, object args.
// forced non-empty requires the name to match.
bool parse_inkling_call(std::string_view region, std::string_view forced, std::string& name_out,
                        std::string& arguments_json_out);

} // namespace ember::text
