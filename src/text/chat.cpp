// ember::text — chat layer implementation. See chat.hpp for the contract.
#include "text/chat.hpp"

#include <algorithm>
#include <utility>

namespace ember::text {

// ----------------------------------------------------------------------------- input side ----

void canonicalize_tool_call_arguments(Value& messages) {
    if (!messages.is_array()) return;
    for (Value& message : messages.array) {
        if (!message.is_object()) continue;
        Value* tcs = message.find("tool_calls");
        if (!tcs || !tcs->is_array()) continue;
        for (Value& tc : tcs->array) {
            if (!tc.is_object()) continue;
            Value* fn = tc.find("function");
            if (!fn || !fn->is_object()) continue;
            Value* args = fn->find("arguments");
            if (!args || !args->is_string()) continue;
            Value parsed;
            JsonError err;
            if (json_parse(args->as_string(), parsed, err) && parsed.is_object()) {
                *args = std::move(parsed);
            }
        }
    }
}

Value build_chat_context(const ChatRenderInput& input) {
    Value ctx = Value::make_object();
    if (input.messages) ctx.set("messages", *input.messages);
    if (input.tools) ctx.set("tools", *input.tools);
    if (input.reasoning_effort) ctx.set("reasoning_effort", *input.reasoning_effort);
    ctx.set("add_generation_prompt", Value::make_bool(input.add_generation_prompt));
    if (!input.bos_token.empty()) ctx.set("bos_token", Value::make_string(input.bos_token));
    if (!input.eos_token.empty()) ctx.set("eos_token", Value::make_string(input.eos_token));
    if (input.extra_context && input.extra_context->is_object()) {
        // caller-supplied template kwargs; existing keys win so protocol fields cannot be forged
        for (const auto& [k, v] : input.extra_context->object) {
            if (!ctx.contains(k)) ctx.set(k, v);
        }
    }
    return ctx;
}

std::vector<RenderSegment> PreparedPrompt::segments() const {
    std::vector<RenderSegment> out = rendered.segments;
    out.insert(out.end(), suffix_segments.begin(), suffix_segments.end());
    return out;
}

PreparedPrompt render_chat(const JinjaTemplate& tpl, const ChatRenderInput& input) {
    const Value ctx = build_chat_context(input);
    // input keys: everything the caller controls is user input in the marking sense. Template
    // literals are the only non-input bytes in the output.
    PreparedPrompt out;
    out.rendered = tpl.render(ctx, {"messages", "tools", "chat_template_kwargs"});
    if (!input.forced_tool_name.empty()) {
        // The forced opener is template-side bytes: it parses control spellings. The function
        // name itself came from the client, but it is a declared tool's name — protocol
        // structure, not free content — and cannot contain control spellings that survive
        // canonicalization (tool names are matched against the declarations upstream).
        RenderSegment seg;
        seg.text = "<|message_model|>" + input.forced_tool_name + "<|content_invoke_tool_json|>";
        seg.is_input = false;
        out.suffix_segments.push_back(std::move(seg));
    }
    return out;
}

// ---------------------------------------------------------------------------- output side ----

InklingMarkers InklingMarkers::resolve(const ITokenizer& tokenizer) {
    InklingMarkers m;
    m.header = tokenizer.token_id("<|message_model|>");
    m.thinking = tokenizer.token_id("<|content_thinking|>");
    m.text = tokenizer.token_id("<|content_text|>");
    m.tool_error = tokenizer.token_id("<|content_tool_error|>");
    m.tool_text = tokenizer.token_id("<|content_invoke_tool_text|>");
    m.call = tokenizer.token_id("<|content_invoke_tool_json|>");
    m.end = tokenizer.token_id("<|end_message|>");
    m.end_sampling = tokenizer.token_id("<|content_model_end_sampling|>");
    return m;
}

bool InklingMarkers::complete() const {
    return header >= 0 && thinking >= 0 && text >= 0 && tool_error >= 0 && tool_text >= 0 &&
           call >= 0 && end >= 0;
}

bool InklingMarkers::opens_content(std::int32_t token) const {
    return token == thinking || token == text || token == tool_error || token == tool_text ||
           token == call;
}

bool parse_inkling_call(std::string_view region, std::string_view forced, std::string& name_out,
                        std::string& arguments_json_out) {
    Value call;
    JsonError err;
    if (!json_parse(region, call, err) || !call.is_object()) return false;
    const Value* name = call.find("name");
    if (!name || !name->is_string() || name->as_string().empty()) return false;
    const Value* args = call.find("args");
    // exactly the members name/args, args an object when present
    const std::size_t expected = args ? 2U : 1U;
    if (call.object.size() != expected) return false;
    if (args && !args->is_object()) return false;
    if (!forced.empty() && name->as_string() != forced) return false;
    name_out = name->as_string();
    if (!args) {
        arguments_json_out = "{}";
    } else {
        JsonWriteOptions opt;
        opt.item_separator = ",";
        opt.key_separator = ":";
        opt.sort_keys = false;  // the model's own member order is preserved
        arguments_json_out = json_write(*args, opt);
    }
    return true;
}

InklingOutputParser::InklingOutputParser(InklingMarkers markers, bool tools_declared,
                                         std::string forced_tool)
    : markers_(markers), tools_declared_(tools_declared), forced_tool_(std::move(forced_tool)) {
    if (!forced_tool_.empty()) {
        // the prompt already opened the call; generation resumes inside its JSON
        state_ = State::Call;
        forced_active_ = true;
    }
}

// Append bytes to the UTF-8 pending buffer and emit the longest prefix ending on a complete
// codepoint boundary. Incomplete trailing sequence bytes wait for the next token.
void InklingOutputParser::emit_text(OutputEvent::K kind, std::string_view bytes) {
    pending_utf8_.append(bytes);
    std::size_t complete = 0;
    const std::size_t n = pending_utf8_.size();
    for (std::size_t i = 0; i < n;) {
        const unsigned char c = static_cast<unsigned char>(pending_utf8_[i]);
        std::size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > n) break;  // trailing partial sequence
        complete = i + len;
        i += len;
    }
    if (complete == 0) return;
    OutputEvent ev;
    ev.kind = kind;
    ev.text = pending_utf8_.substr(0, complete);
    pending_utf8_.erase(0, complete);
    events_.push_back(std::move(ev));
}

void InklingOutputParser::close_call(bool terminated) {
    std::string name, arguments;
    if (parse_inkling_call(call_region_, forced_active_ ? forced_tool_ : "", name, arguments)) {
        // flush nothing: a call publishes no text
        pending_utf8_.clear();
        OutputEvent ev;
        ev.kind = OutputEvent::K::ToolCall;
        ev.call_name = std::move(name);
        ev.call_arguments_json = std::move(arguments);
        events_.push_back(std::move(ev));
    } else {
        // fallback: the model's bytes return to content, with their markup when the model
        // wrote it (a forced call's opener came from the prompt)
        if (!forced_active_) emit_text(OutputEvent::K::ContentText, "<|content_invoke_tool_json|>");
        emit_text(OutputEvent::K::ContentText, call_region_);
        if (terminated && !forced_active_) emit_text(OutputEvent::K::ContentText, "<|end_message|>");
        // any held partial UTF-8 stays pending; it belongs to the same byte stream
    }
    call_region_.clear();
    forced_active_ = false;
}

std::vector<OutputEvent> InklingOutputParser::feed(std::int32_t token, std::string_view bytes) {
    events_.clear();

    if (token == markers_.end_sampling && markers_.end_sampling >= 0) {
        OutputEvent ev;
        ev.kind = OutputEvent::K::TurnEnd;
        events_.push_back(std::move(ev));
        return std::move(events_);
    }
    if (token == markers_.header && markers_.header >= 0) {
        // a block opening while reasoning is still open closes the reasoning first — in this
        // design the channel switch is implicit in the event kinds, nothing to emit
        state_ = State::Header;
        return std::move(events_);
    }
    if (token == markers_.thinking && markers_.thinking >= 0) {
        state_ = State::Thinking;
        reasoning_open_ = true;
        return std::move(events_);
    }
    if (token == markers_.call && markers_.call >= 0) {
        state_ = State::Call;
        reasoning_open_ = false;
        call_region_.clear();
        return std::move(events_);
    }
    if (markers_.opens_content(token)) {
        // text / tool_error / tool_text blocks publish their body to the content channel
        state_ = State::Text;
        reasoning_open_ = false;
        return std::move(events_);
    }
    if (token == markers_.end && markers_.end >= 0) {
        if (state_ == State::Call) {
            close_call(true);
        }
        state_ = State::None;
        reasoning_open_ = false;
        return std::move(events_);
    }

    // an ordinary byte token: route by block. In a header the bytes are the function name —
    // structure, dropped. Outside any block the lenient fallback publishes them as content.
    switch (state_) {
        case State::Header: break;
        case State::Thinking: emit_text(OutputEvent::K::ReasoningText, bytes); break;
        case State::Text: emit_text(OutputEvent::K::ContentText, bytes); break;
        case State::Call:
            if (tools_declared_) {
                call_region_.append(bytes);
            } else {
                // undeclared tools: the reference suppresses the markup and the JSON is content
                emit_text(OutputEvent::K::ContentText, bytes);
            }
            break;
        case State::None: emit_text(OutputEvent::K::ContentText, bytes); break;
    }
    return std::move(events_);
}

std::vector<OutputEvent> InklingOutputParser::finish() {
    events_.clear();
    if (state_ == State::Call) {
        close_call(false);
    }
    // a trailing partial UTF-8 sequence is invalid input; publish U+FFFD per stranded byte so
    // the channel never carries malformed text
    if (!pending_utf8_.empty()) {
        OutputEvent ev;
        ev.kind = reasoning_open_ && state_ == State::Thinking ? OutputEvent::K::ReasoningText
                                                               : OutputEvent::K::ContentText;
        for (size_t i = 0; i < pending_utf8_.size(); ++i) ev.text += "\xEF\xBF\xBD";
        pending_utf8_.clear();
        events_.push_back(std::move(ev));
    }
    return std::move(events_);
}

} // namespace ember::text
