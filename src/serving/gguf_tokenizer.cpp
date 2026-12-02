// ember::serving — GGUF tokenizer metadata extraction. See gguf_tokenizer.hpp.
#include "gguf_tokenizer.hpp"

#include <stdexcept>

namespace ember::serving {

namespace {

int32_t get_i32_or(const ember::gguf::file& gf, const std::string& key, int32_t fallback) {
    int32_t v = fallback;
    // GGUF stores token ids as u32 (type 4); as_i32/as_u32 both convert via the little-endian
    // payload, so try both rather than depending on the writer's exact scalar type.
    if (gf.get_i32(key, v)) return v;
    uint32_t u = 0;
    if (gf.get_u32(key, u)) return static_cast<int32_t>(u);
    return fallback;
}

} // namespace

ember::text::TokenizerMetadata tokenizer_metadata_from_gguf(const ember::gguf::file& gf) {
    ember::text::TokenizerMetadata m;
    gf.get_string("tokenizer.ggml.model", m.model);
    gf.get_string("tokenizer.ggml.pre", m.pre);
    gf.get_string("tokenizer.chat_template", m.chat_template);

    if (const ember::gguf::value* v = gf.find_kv("tokenizer.ggml.tokens")) {
        for (const std::string& s : v->strings) m.tokens.push_back(s);
    }
    if (const ember::gguf::value* v = gf.find_kv("tokenizer.ggml.token_type")) {
        for (uint64_t i = 0; i < v->count; ++i) {
            uint64_t u = 0;
            if (v->arr_elem_u64(i, u)) m.token_types.push_back(static_cast<int32_t>(u));
        }
    }
    if (const ember::gguf::value* v = gf.find_kv("tokenizer.ggml.merges")) {
        for (const std::string& s : v->strings) m.merges.push_back(s);
    }

    m.bos_id = get_i32_or(gf, "tokenizer.ggml.bos_token_id", -1);
    m.eos_id = get_i32_or(gf, "tokenizer.ggml.eos_token_id", -1);
    m.eot_id = get_i32_or(gf, "tokenizer.ggml.eot_token_id", -1);
    m.pad_id = get_i32_or(gf, "tokenizer.ggml.padding_token_id", -1);
    m.unk_id = get_i32_or(gf, "tokenizer.ggml.unknown_token_id", -1);

    bool b = false;
    if (gf.get_bool("tokenizer.ggml.add_bos_token", b)) m.add_bos_token = b;
    if (gf.get_bool("tokenizer.ggml.add_eos_token", b)) m.add_eos_token = b;
    return m;
}

std::unique_ptr<ember::text::ITokenizer> make_tokenizer_from_gguf(const ember::gguf::file& gf) {
    return ember::text::make_tokenizer(tokenizer_metadata_from_gguf(gf));
}

std::string chat_template_source(const ember::gguf::file& gf) {
    std::string s;
    gf.get_string("tokenizer.chat_template", s);
    return s;
}

} // namespace ember::serving
