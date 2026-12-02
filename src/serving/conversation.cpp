// ember::serving — exact multi-turn continuation. See conversation.hpp for the contract.
#include "conversation.hpp"

#include <stdexcept>

#include "../text/chat.hpp"

namespace ember::serving {

namespace {

ember::text::Value message(std::string role, std::string content) {
    ember::text::Value m = ember::text::Value::make_object();
    m.set("role", ember::text::Value::make_string(std::move(role)));
    m.set("content", ember::text::Value::make_string(std::move(content)));
    return m;
}

} // namespace

Conversation::Conversation(const ember::text::ITokenizer& tokenizer) : tokenizer_(tokenizer) {
    message_user_ = tokenizer_.token_id("<|message_user|>");
    content_text_ = tokenizer_.token_id("<|content_text|>");
    end_message_ = tokenizer_.token_id("<|end_message|>");
    end_sampling_ = tokenizer_.token_id("<|content_model_end_sampling|>");
}

std::vector<int32_t> Conversation::encode_user_turn(const std::string& content) const {
    if (!complete()) throw std::runtime_error("serving: conversation control tokens missing from vocabulary");
    ember::text::EncodeOptions opt;
    opt.parse_special = false;  // user content is data: control spellings stay text
    opt.add_specials = false;
    std::vector<int32_t> out;
    out.push_back(message_user_);
    out.push_back(content_text_);
    const std::vector<int32_t> body = tokenizer_.encode(content, opt);
    out.insert(out.end(), body.begin(), body.end());
    out.push_back(end_message_);
    return out;
}

void Conversation::finish_turn(int32_t unfed_tail) {
    unfed_tail_ = unfed_tail;
    continuation_valid_ = (unfed_tail == end_sampling_ && end_sampling_ >= 0);
}

std::vector<int32_t> Conversation::user_turn_delta(const std::string& content) const {
    if (unfed_tail_ < 0) {
        throw std::runtime_error(
            "serving: no finished turn to continue from — the first turn must be rendered "
            "through the chat template, not continued");
    }
    std::vector<int32_t> out;
    out.push_back(unfed_tail_);  // the model's own final output, fed exactly as generated
    const std::vector<int32_t> env = encode_user_turn(content);
    out.insert(out.end(), env.begin(), env.end());
    return out;
}

bool verify_user_envelope(const ember::text::JinjaTemplate& tpl,
                          const ember::text::ITokenizer& tokenizer) {
    if (tpl.empty()) return false;
    try {
        ember::text::Value msgs1 = ember::text::Value::make_array();
        msgs1.array.push_back(message("user", "AAA"));
        ember::text::ChatRenderInput in1;
        in1.messages = &msgs1;
        in1.add_generation_prompt = true;
        const ember::text::PreparedPrompt r1 = ember::text::render_chat(tpl, in1);

        const std::string env1 = "<|message_user|><|content_text|>AAA<|end_message|>";
        if (r1.rendered.text.size() < env1.size()) return false;
        if (r1.rendered.text.compare(r1.rendered.text.size() - env1.size(), env1.size(), env1) != 0) {
            return false;
        }

        ember::text::Value msgs2 = ember::text::Value::make_array();
        msgs2.array.push_back(message("user", "AAA"));
        msgs2.array.push_back(message("assistant", "BBB"));
        msgs2.array.push_back(message("user", "CCC"));
        ember::text::ChatRenderInput in2;
        in2.messages = &msgs2;
        in2.add_generation_prompt = true;
        const ember::text::PreparedPrompt r2 = ember::text::render_chat(tpl, in2);

        // concatenativeness: the two-turn render starts with the one-turn render byte-exactly
        if (r2.rendered.text.compare(0, r1.rendered.text.size(), r1.rendered.text) != 0) return false;
        // and ends with the same user-turn envelope shape for the new content
        const std::string env2 = "<|message_user|><|content_text|>CCC<|end_message|>";
        if (r2.rendered.text.size() < env2.size()) return false;
        if (r2.rendered.text.compare(r2.rendered.text.size() - env2.size(), env2.size(), env2) != 0) {
            return false;
        }

        // token-level: encoding the full two-turn text with specials must end with exactly
        // the tokens the continuation construction produces for the same user content
        // (control tokens split the encoding, so segment-wise == whole here).
        ember::text::EncodeOptions opt;
        opt.parse_special = true;
        opt.add_specials = false;
        const std::vector<int32_t> whole = tokenizer.encode(r2.rendered.text, opt);
        Conversation conv(tokenizer);
        if (!conv.complete()) return false;
        const std::vector<int32_t> suffix = conv.encode_user_turn("CCC");
        if (whole.size() < suffix.size()) return false;
        return std::equal(suffix.begin(), suffix.end(), whole.end() - static_cast<ptrdiff_t>(suffix.size()));
    } catch (const std::exception&) {
        return false;
    }
}

} // namespace ember::serving
