// ember::serve — OpenAI chat-completions protocol translation. See openai_chat.hpp.
#include "serve/openai_chat.hpp"

#include <cmath>
#include <utility>

namespace ember::serve {
namespace {

void fail(RequestError& err, std::string message, std::string param = "") {
    err.message = std::move(message);
    err.param = std::move(param);
}

bool as_number(const Value& v, double& out) {
    if (v.is_int()) {
        out = static_cast<double>(v.integer);
        return true;
    }
    if (v.is_double()) {
        out = v.real;
        return true;
    }
    return false;
}

} // namespace

bool parse_chat_completion_request(const Value& body, ChatCompletionRequest& out, RequestError& err) {
    if (!body.is_object()) {
        fail(err, "request body must be a JSON object");
        return false;
    }

    // messages — required array of objects
    const Value* messages = body.find("messages");
    if (!messages || !messages->is_array()) {
        fail(err, "'messages' is required and must be an array", "messages");
        return false;
    }
    for (const Value& m : messages->array) {
        if (!m.is_object()) {
            fail(err, "every message must be an object", "messages");
            return false;
        }
        const Value* role = m.find("role");
        if (!role || !role->is_string()) {
            fail(err, "every message requires a string 'role'", "messages");
            return false;
        }
    }
    out.messages = *messages;

    // tools — optional array
    if (const Value* tools = body.find("tools")) {
        if (!tools->is_array() && !tools->is_none()) {
            fail(err, "'tools' must be an array", "tools");
            return false;
        }
        out.tools = *tools;
    }

    // tool_choice — string mode or a function object
    if (const Value* tc = body.find("tool_choice")) {
        if (tc->is_string()) {
            const std::string& s = tc->as_string();
            if (s == "none") out.tool_choice.mode = ToolChoice::Mode::None;
            else if (s == "auto") out.tool_choice.mode = ToolChoice::Mode::Auto;
            else if (s == "required") out.tool_choice.mode = ToolChoice::Mode::Required;
            else {
                fail(err, "'tool_choice' must be \"none\", \"auto\", \"required\" or a function object",
                     "tool_choice");
                return false;
            }
        } else if (tc->is_object()) {
            const Value* fn = tc->find("function");
            const Value* name = fn && fn->is_object() ? fn->find("name") : nullptr;
            if (!name || !name->is_string()) {
                fail(err, "'tool_choice' function objects require function.name", "tool_choice");
                return false;
            }
            out.tool_choice.mode = ToolChoice::Mode::Function;
            out.tool_choice.function_name = name->as_string();
        } else if (!tc->is_none()) {
            fail(err, "'tool_choice' must be a string or object", "tool_choice");
            return false;
        }
    }

    if (const Value* ptc = body.find("parallel_tool_calls")) {
        if (!ptc->is_bool() && !ptc->is_none()) {
            fail(err, "'parallel_tool_calls' must be a boolean", "parallel_tool_calls");
            return false;
        }
        if (ptc->is_bool()) out.parallel_tool_calls = ptc->boolean;
    }

    // sampling — numeric optionals
    const auto num_field = [&](const char* key, std::optional<double>& slot) -> bool {
        const Value* v = body.find(key);
        if (!v || v->is_none()) return true;
        double d;
        if (!as_number(*v, d)) {
            fail(err, std::string("'") + key + "' must be a number", key);
            return false;
        }
        slot = d;
        return true;
    };
    if (!num_field("temperature", out.temperature)) return false;
    if (!num_field("top_p", out.top_p)) return false;
    if (!num_field("min_p", out.min_p)) return false;
    if (!num_field("presence_penalty", out.presence_penalty)) return false;
    if (!num_field("frequency_penalty", out.frequency_penalty)) return false;

    if (const Value* v = body.find("top_k")) {
        if (!v->is_none()) {
            if (!v->is_int()) {
                fail(err, "'top_k' must be an integer", "top_k");
                return false;
            }
            out.top_k = static_cast<int>(v->integer);
        }
    }
    if (const Value* v = body.find("seed")) {
        if (!v->is_none()) {
            if (!v->is_int()) {
                fail(err, "'seed' must be an integer", "seed");
                return false;
            }
            out.seed = static_cast<std::uint64_t>(v->integer);
        }
    }

    // token budget: max_completion_tokens supersedes the deprecated max_tokens
    const Value* budget = body.find("max_completion_tokens");
    if (!budget) budget = body.find("max_tokens");
    if (budget && !budget->is_none()) {
        if (!budget->is_int() || budget->integer < 0) {
            fail(err, "'max_completion_tokens' must be a non-negative integer", "max_completion_tokens");
            return false;
        }
        out.max_tokens = static_cast<int>(budget->integer);
    }

    if (const Value* v = body.find("thinking_budget")) {
        if (!v->is_none()) {
            if (!v->is_int() || v->integer < 0) {
                fail(err, "'thinking_budget' must be a non-negative integer", "thinking_budget");
                return false;
            }
            out.thinking_budget = static_cast<int>(v->integer);
        }
    }

    // stop — bare string or array of at most 4
    if (const Value* stop = body.find("stop")) {
        if (stop->is_string()) {
            out.stop.push_back(stop->as_string());
        } else if (stop->is_array()) {
            for (const Value& s : stop->array) {
                if (!s.is_string()) {
                    fail(err, "'stop' entries must be strings", "stop");
                    return false;
                }
                out.stop.push_back(s.as_string());
            }
        } else if (!stop->is_none()) {
            fail(err, "'stop' must be a string or an array of strings", "stop");
            return false;
        }
        if (out.stop.size() > 4) {
            fail(err, "at most 4 stop sequences are supported", "stop");
            return false;
        }
    }

    // streaming
    if (const Value* v = body.find("stream")) {
        if (!v->is_none()) {
            if (!v->is_bool()) {
                fail(err, "'stream' must be a boolean", "stream");
                return false;
            }
            out.stream = v->boolean;
        }
    }
    if (const Value* so = body.find("stream_options")) {
        if (!so->is_none()) {
            if (!so->is_object()) {
                fail(err, "'stream_options' must be an object", "stream_options");
                return false;
            }
            if (const Value* iu = so->find("include_usage")) {
                if (iu->is_bool()) out.stream_include_usage = iu->boolean;
            }
        }
    }

    // reasoning effort — passed through verbatim (string word or number); the template validates
    if (const Value* v = body.find("reasoning_effort")) {
        if (!v->is_none()) out.reasoning_effort = *v;
    }

    if (const Value* v = body.find("chat_template_kwargs")) {
        if (!v->is_none()) {
            if (!v->is_object()) {
                fail(err, "'chat_template_kwargs' must be an object", "chat_template_kwargs");
                return false;
            }
            out.chat_template_kwargs = *v;
        }
    }

    if (const Value* v = body.find("model")) {
        if (v->is_string()) out.model = v->as_string();
    }

    return true;
}

Value make_error_object(const RequestError& err) {
    Value inner = Value::make_object();
    inner.set("message", Value::make_string(err.message));
    inner.set("type", Value::make_string(err.type));
    inner.set("param", err.param.empty() ? Value::make_none() : Value::make_string(err.param));
    inner.set("code", Value::make_none());
    Value outer = Value::make_object();
    outer.set("error", std::move(inner));
    return outer;
}

Value make_usage(const UsageStats& usage) {
    Value u = Value::make_object();
    u.set("prompt_tokens", Value::make_int(usage.prompt_tokens));
    u.set("completion_tokens", Value::make_int(usage.completion_tokens));
    u.set("total_tokens", Value::make_int(usage.total_tokens()));
    return u;
}

namespace {

Value make_message_object(const AssistantMessage& message) {
    Value m = Value::make_object();
    m.set("role", Value::make_string("assistant"));
    // OpenAI's shape: content is null for a pure tool-call turn
    m.set("content", message.content.empty() && !message.tool_calls.empty()
                         ? Value::make_none()
                         : Value::make_string(message.content));
    if (!message.reasoning.empty()) {
        m.set("reasoning_content", Value::make_string(message.reasoning));
    }
    if (!message.tool_calls.empty()) {
        Value::Array calls;
        for (const auto& call : message.tool_calls) {
            Value fn = Value::make_object();
            fn.set("name", Value::make_string(call.name));
            fn.set("arguments", Value::make_string(call.arguments_json));
            Value tc = Value::make_object();
            tc.set("id", Value::make_string(call.id));
            tc.set("type", Value::make_string("function"));
            tc.set("function", std::move(fn));
            calls.push_back(std::move(tc));
        }
        m.set("tool_calls", Value::make_array(std::move(calls)));
    }
    return m;
}

Value chunk_base(const std::string& id, const std::string& model, std::int64_t created) {
    Value c = Value::make_object();
    c.set("id", Value::make_string(id));
    c.set("object", Value::make_string("chat.completion.chunk"));
    c.set("created", Value::make_int(created));
    c.set("model", Value::make_string(model));
    return c;
}

void set_chunk_delta(Value& chunk, Value delta) {
    Value choice = Value::make_object();
    choice.set("index", Value::make_int(0));
    choice.set("delta", std::move(delta));
    choice.set("finish_reason", Value::make_none());
    chunk.set("choices", Value::make_array({std::move(choice)}));
}

} // namespace

Value make_completion_object(const std::string& id, const std::string& model, std::int64_t created,
                             const AssistantMessage& message, const char* finish_reason,
                             const UsageStats& usage) {
    Value obj = Value::make_object();
    obj.set("id", Value::make_string(id));
    obj.set("object", Value::make_string("chat.completion"));
    obj.set("created", Value::make_int(created));
    obj.set("model", Value::make_string(model));

    Value choice = Value::make_object();
    choice.set("index", Value::make_int(0));
    choice.set("message", make_message_object(message));
    choice.set("finish_reason", Value::make_string(finish_reason));
    obj.set("choices", Value::make_array({std::move(choice)}));

    obj.set("usage", make_usage(usage));
    return obj;
}

Value make_chunk_role(const std::string& id, const std::string& model, std::int64_t created) {
    Value c = chunk_base(id, model, created);
    Value delta = Value::make_object();
    delta.set("role", Value::make_string("assistant"));
    delta.set("content", Value::make_none());
    set_chunk_delta(c, std::move(delta));
    return c;
}

Value make_chunk_content(const std::string& id, const std::string& model, std::int64_t created,
                         std::string_view delta_text) {
    Value c = chunk_base(id, model, created);
    Value delta = Value::make_object();
    delta.set("content", Value::make_string(std::string(delta_text)));
    set_chunk_delta(c, std::move(delta));
    return c;
}

Value make_chunk_reasoning(const std::string& id, const std::string& model, std::int64_t created,
                           std::string_view delta_text) {
    Value c = chunk_base(id, model, created);
    Value delta = Value::make_object();
    delta.set("reasoning_content", Value::make_string(std::string(delta_text)));
    set_chunk_delta(c, std::move(delta));
    return c;
}

Value make_chunk_tool_call_open(const std::string& id, const std::string& model, std::int64_t created,
                                int index, const std::string& call_id, const std::string& name) {
    Value c = chunk_base(id, model, created);
    Value fn = Value::make_object();
    fn.set("name", Value::make_string(name));
    fn.set("arguments", Value::make_string(""));
    Value tc = Value::make_object();
    tc.set("index", Value::make_int(index));
    tc.set("id", Value::make_string(call_id));
    tc.set("type", Value::make_string("function"));
    tc.set("function", std::move(fn));
    Value delta = Value::make_object();
    delta.set("tool_calls", Value::make_array({std::move(tc)}));
    set_chunk_delta(c, std::move(delta));
    return c;
}

Value make_chunk_tool_call_arguments(const std::string& id, const std::string& model, std::int64_t created,
                                     int index, std::string_view arguments_fragment) {
    Value c = chunk_base(id, model, created);
    Value fn = Value::make_object();
    fn.set("arguments", Value::make_string(std::string(arguments_fragment)));
    Value tc = Value::make_object();
    tc.set("index", Value::make_int(index));
    tc.set("function", std::move(fn));
    Value delta = Value::make_object();
    delta.set("tool_calls", Value::make_array({std::move(tc)}));
    set_chunk_delta(c, std::move(delta));
    return c;
}

Value make_chunk_finish(const std::string& id, const std::string& model, std::int64_t created,
                        const char* finish_reason) {
    Value c = chunk_base(id, model, created);
    Value choice = Value::make_object();
    choice.set("index", Value::make_int(0));
    choice.set("delta", Value::make_object());
    choice.set("finish_reason", Value::make_string(finish_reason));
    c.set("choices", Value::make_array({std::move(choice)}));
    return c;
}

Value make_chunk_usage(const std::string& id, const std::string& model, std::int64_t created,
                       const UsageStats& usage) {
    Value c = chunk_base(id, model, created);
    c.set("choices", Value::make_array({}));
    c.set("usage", make_usage(usage));
    return c;
}

std::string sse_frame(const Value& chunk) {
    ember::text::JsonWriteOptions opt;
    opt.item_separator = ",";
    opt.key_separator = ":";
    return "data: " + ember::text::json_write(chunk, opt) + "\n\n";
}

const char* const kSseDoneFrame = "data: [DONE]\n\n";

} // namespace ember::serve
