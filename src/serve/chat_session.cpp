// ember::serve — chat session implementation. See chat_session.hpp for the contract.
#include "serve/chat_session.hpp"

#include <algorithm>
#include <utility>

namespace ember::serve {

using ember::text::ChatRenderInput;
using ember::text::OutputEvent;

const char* finish_reason_name(FinishReason reason) {
    switch (reason) {
        case FinishReason::Stop: return "stop";
        case FinishReason::Length: return "length";
        case FinishReason::ToolCalls: return "tool_calls";
        case FinishReason::None: break;
    }
    return "stop";
}

ChatSession::ChatSession(const SessionConfig& config, ChatCompletionRequest request)
    : config_(config),
      request_(std::move(request)),
      parser_(config.markers, false) {
    if (!config_.tokenizer) throw SessionError("session requires a tokenizer", 500);
    if (!config_.chat_template) throw SessionError("session requires a chat template", 500);

    streaming_ = request_.stream;
    include_usage_ = request_.stream_include_usage;

    // messages are canonicalized on a copy: the request object stays as the client sent it
    ember::text::Value messages = request_.messages;
    ember::text::canonicalize_tool_call_arguments(messages);

    // Extract image URLs in message order (matching <|unused_200054|> placeholders emitted by the chat template).
    if (messages.is_array()) {
        for (const ember::text::Value& m : messages.array) {
            if (!m.is_object()) continue;
            const ember::text::Value* content = m.find("content");
            if (!content || !content->is_array()) continue;
            for (const ember::text::Value& part : content->array) {
                if (!part.is_object()) continue;
                const ember::text::Value* pt = part.find("type");
                if (!pt || !pt->is_string()) continue;
                const std::string& ty = pt->as_string();
                if (ty == "image_url" || ty == "image" || ty == "input_image") {
                    std::string url;
                    if (const ember::text::Value* iu = part.find("image_url")) {
                        if (iu->is_string()) url = iu->as_string();
                        else if (iu->is_object()) {
                            if (const ember::text::Value* u = iu->find("url"); u && u->is_string()) url = u->as_string();
                        }
                    } else if (const ember::text::Value* u = part.find("url"); u && u->is_string()) {
                        url = u->as_string();
                    }
                    if (!url.empty()) image_urls_.push_back(std::move(url));
                }
            }
        }
    }

    // tool choice resolution: "none" drops the declarations from the render entirely; a
    // function choice forces that function's opener after the prompt. "required" renders the
    // tools without forcing — wave 1 cannot constrain sampling to a call (INTEGRATION.md).
    const bool none = request_.tool_choice.mode == ToolChoice::Mode::None;
    std::string forced;
    if (request_.tool_choice.mode == ToolChoice::Mode::Function) {
        forced = request_.tool_choice.function_name;
        bool declared = false;
        if (request_.tools.is_array()) {
            for (const ember::text::Value& tool : request_.tools.array) {
                const ember::text::Value* fn = tool.find("function");
                const ember::text::Value* name = fn && fn->is_object() ? fn->find("name") : nullptr;
                if (name && name->is_string() && name->as_string() == forced) {
                    declared = true;
                    break;
                }
                // a bare function object without the wrapper is accepted too
                const ember::text::Value* bare = tool.find("name");
                if (bare && bare->is_string() && bare->as_string() == forced) declared = true;
            }
        }
        if (!declared) {
            throw SessionError("tool_choice function '" + forced + "' is not declared in tools");
        }
    }

    ChatRenderInput input;
    input.messages = &messages;
    const ember::text::Value* tools_ptr = nullptr;
    if (!none && request_.tools.is_array() && !request_.tools.array.empty()) tools_ptr = &request_.tools;
    input.tools = tools_ptr;
    if (!request_.reasoning_effort.is_none()) input.reasoning_effort = &request_.reasoning_effort;
    if (!request_.chat_template_kwargs.is_none()) input.extra_context = &request_.chat_template_kwargs;
    input.add_generation_prompt = true;
    input.forced_tool_name = forced;

    ember::text::PreparedPrompt prepared;
    try {
        prepared = ember::text::render_chat(*config_.chat_template, input);
    } catch (const ember::text::TemplateError& e) {
        throw SessionError(e.what(), 400);
    }

    // encode segment-wise: template bytes parse control spellings, input bytes never do
    ember::text::EncodeOptions opt;
    opt.add_specials = false;
    for (const auto& seg : prepared.segments()) {
        opt.parse_special = !seg.is_input;
        const std::vector<std::int32_t> ids = config_.tokenizer->encode(seg.text, opt);
        prompt_tokens_.insert(prompt_tokens_.end(), ids.begin(), ids.end());
    }

    // the output parser mirrors the render's tool context
    parser_ = ember::text::InklingOutputParser(config_.markers, tools_ptr != nullptr, forced);
}

std::vector<Value> ChatSession::initial_chunks() const {
    if (!streaming_) return {};
    return {make_chunk_role(config_.request_id, config_.model, config_.created)};
}

std::size_t ChatSession::stop_holdback() const {
    // the longest suffix of the pending content that is a proper prefix of any stop string:
    // those bytes may yet complete a stop and stay unpublished
    std::size_t hold = 0;
    for (const std::string& stop : request_.stop) {
        if (stop.empty()) continue;
        const std::size_t maximum = std::min(content_pending_.size(), stop.size() - 1);
        for (std::size_t len = maximum; len > 0; --len) {
            if (content_pending_.compare(content_pending_.size() - len, len, stop, 0, len) == 0) {
                hold = std::max(hold, len);
                break;
            }
        }
    }
    return hold;
}

void ChatSession::publish_content() {
    if (halted_ || finish_reason_ != FinishReason::None) {
        // after a halt nothing more is published
        return;
    }
    // complete stop matches end generation: publish up to the match, drop the rest
    std::size_t earliest = std::string::npos;
    for (const std::string& stop : request_.stop) {
        if (stop.empty()) continue;
        const std::size_t at = content_pending_.find(stop);
        if (at != std::string::npos && (earliest == std::string::npos || at < earliest)) {
            earliest = at;
        }
    }
    if (earliest != std::string::npos) {
        const std::string publish = content_pending_.substr(0, earliest);
        content_pending_.clear();
        halted_ = true;
        finish_reason_ = FinishReason::Stop;
        if (!publish.empty()) {
            message_.content += publish;
            if (streaming_) {
                out_.push_back(make_chunk_content(config_.request_id, config_.model, config_.created, publish));
            }
        }
        return;
    }
    const std::size_t hold = stop_holdback();
    const std::size_t emit = content_pending_.size() - hold;
    if (emit > 0) {
        const std::string publish = content_pending_.substr(0, emit);
        content_pending_.erase(0, emit);
        message_.content += publish;
        if (streaming_) {
            out_.push_back(make_chunk_content(config_.request_id, config_.model, config_.created, publish));
        }
    }
}

void ChatSession::handle_events(const std::vector<OutputEvent>& events) {
    for (const OutputEvent& ev : events) {
        switch (ev.kind) {
            case OutputEvent::K::ReasoningText:
                message_.reasoning += ev.text;
                if (streaming_) {
                    out_.push_back(make_chunk_reasoning(config_.request_id, config_.model,
                                                        config_.created, ev.text));
                }
                break;
            case OutputEvent::K::ContentText:
                if (finish_reason_ == FinishReason::None) {
                    content_pending_.append(ev.text);
                    publish_content();
                }
                break;
            case OutputEvent::K::ToolCall: {
                AssistantMessage::Call call;
                call.id = (config_.request_id.empty() ? "call_" : (config_.request_id + "_call_")) +
                          std::to_string(call_count_);
                call.name = ev.call_name;
                call.arguments_json = ev.call_arguments_json;
                message_.tool_calls.push_back(call);
                if (streaming_) {
                    out_.push_back(make_chunk_tool_call_open(config_.request_id, config_.model,
                                                             config_.created, call_count_, call.id,
                                                             call.name));
                    out_.push_back(make_chunk_tool_call_arguments(config_.request_id, config_.model,
                                                                  config_.created, call_count_,
                                                                  call.arguments_json));
                }
                ++call_count_;
                break;
            }
            case OutputEvent::K::TurnEnd:
                halted_ = true;
                if (finish_reason_ == FinishReason::None) {
                    finish_reason_ = call_count_ > 0 ? FinishReason::ToolCalls : FinishReason::Stop;
                }
                break;
        }
    }
}

std::vector<Value> ChatSession::feed(std::int32_t token) {
    out_.clear();
    if (halted_) return {};

    ++completion_tokens_;
    const bool special = config_.tokenizer->is_special(token);
    const std::string bytes = special ? std::string() : config_.tokenizer->token_bytes(token);
    handle_events(parser_.feed(token, bytes));

    if (!halted_ && request_.max_tokens && completion_tokens_ >= *request_.max_tokens) {
        halted_ = true;
        finish_reason_ = FinishReason::Length;
    }
    return std::move(out_);
}

std::vector<Value> ChatSession::finish_chunks() {
    out_.clear();
    if (finished_) return {};
    finished_ = true;

    // terminal parser events: an unterminated parseable call still counts, a malformed one
    // falls back to content text
    handle_events(parser_.finish());

    // whatever the stop-string holdback still holds is published as-is: no more bytes can
    // complete a stop sequence
    if (!content_pending_.empty() && finish_reason_ != FinishReason::Stop) {
        if (streaming_) {
            out_.push_back(make_chunk_content(config_.request_id, config_.model, config_.created,
                                              content_pending_));
        }
        message_.content += content_pending_;
        content_pending_.clear();
    }
    if (finish_reason_ == FinishReason::None) {
        finish_reason_ = call_count_ > 0 ? FinishReason::ToolCalls : FinishReason::Stop;
    }
    if (streaming_) {
        out_.push_back(make_chunk_finish(config_.request_id, config_.model, config_.created,
                                         finish_reason_name(finish_reason_)));
        if (include_usage_) {
            out_.push_back(make_chunk_usage(config_.request_id, config_.model, config_.created, usage()));
        }
    }
    return std::move(out_);
}

Value ChatSession::completion() {
    if (!finished_) {
        // fold the terminal state in: same semantics as finish_chunks without stream output
        std::vector<Value> discarded = finish_chunks();
        (void)discarded;
    }
    return make_completion_object(config_.request_id, config_.model, config_.created, message_,
                                  finish_reason_name(finish_reason_), usage());
}

UsageStats ChatSession::usage() const {
    UsageStats u;
    u.prompt_tokens = prompt_token_count();
    u.completion_tokens = completion_tokens_;
    return u;
}

} // namespace ember::serve
