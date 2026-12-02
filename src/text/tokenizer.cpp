#include "text/tokenizer.hpp"

#include "text/unicode.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace ember::text {

namespace {

// ggml token_type values (GGUF tokenizer.ggml.token_type) -> attribute bits
std::uint32_t attrs_from_ggml_type(std::int32_t t) {
    switch (t) {
        case 1: return attr::kNormal;
        case 2: return attr::kUnknown;
        case 3: return attr::kControl;
        case 4: return attr::kUserDefined;
        case 5: return attr::kUnused;
        case 6: return attr::kByte;
        default: return 0;
    }
}

bool is_eot_text(const std::string& s) {
    return s == "<|eot_id|>" || s == "<|im_end|>" || s == "<|end|>" || s == "<end_of_turn>" ||
           s == "<|endoftext|>" || s == "<|end_of_text|>" || s == "<EOT>" || s == "_<EOT>" ||
           s == "[EOT]" || s == "<end_of_utterance>";
}
bool is_eom_text(const std::string& s) { return s == "<|eom_id|>"; }

// llama.cpp's end-of-generation token spellings (llama-vocab.cpp special_eog_ids auto-detect)
bool is_eog_text(const std::string& s) {
    return s == "<|eot_id|>" || s == "<|im_end|>" || s == "<|end|>" || s == "<|return|>" ||
           s == "<|call|>" || s == "<|flush|>" || s == "<|calls|>" || s == "<end_of_turn>" ||
           s == "<|endoftext|>" || s == "</s>" || s == "<|eom_id|>" || s == "<EOT>" ||
           s == "_<EOT>" || s == "[EOT]" || s == "[EOS]" || s == "<|end_of_text|>" ||
           s == "<end_of_utterance>" || s == "<eos>" || s == "<turn|>" ||
           s == "<|tool_response>";
}

inline bool ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

} // namespace

std::unique_ptr<ITokenizer> make_tokenizer(TokenizerMetadata metadata) {
    if (metadata.model.empty() || metadata.model == "gpt2") {
        return std::make_unique<BpeTokenizer>(std::move(metadata));
    }
    throw std::invalid_argument("ember::text: tokenizer model '" + metadata.model +
                                "' is not implemented (byte-level BPE/gpt2 only)");
}

BpeTokenizer::BpeTokenizer(TokenizerMetadata metadata) : metadata_(std::move(metadata)) {
    if (!metadata_.model.empty() && metadata_.model != "gpt2") {
        throw std::invalid_argument("ember::text: BpeTokenizer requires ggml model 'gpt2', got '" +
                                    metadata_.model + "'");
    }
    tokens_ = metadata_.tokens;
    if (tokens_.empty()) {
        throw std::invalid_argument("ember::text: tokenizer metadata carries no tokens");
    }
    attrs_.assign(tokens_.size(), attr::kNormal);
    for (std::size_t i = 0; i < tokens_.size() && i < metadata_.token_types.size(); ++i) {
        attrs_[i] = attrs_from_ggml_type(metadata_.token_types[i]);
    }
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        id_of_.emplace(tokens_[i], static_cast<std::int32_t>(i));
    }

    // ---- pre-tokenizer family selection (llama-vocab.cpp routing) ----
    const std::string& pre = metadata_.pre;
    ignore_merges_ = false;
    clean_spaces_ = true;
    add_bos_ = false;
    if (pre.empty() || pre == "default") {
        pre_kind_ = PreTokenizerKind::Gpt2;
    } else if (pre == "inkling2") {
        pre_kind_ = PreTokenizerKind::O200k;
        clean_spaces_ = false;
        ignore_merges_ = true;
        // llama.cpp: special_bos_id = LLAMA_TOKEN_NULL — no BOS for inkling2 regardless
    } else if (pre == "gpt-4o" || pre == "llama4" || pre == "kanana2" || pre == "talkie") {
        pre_kind_ = PreTokenizerKind::O200k;
        clean_spaces_ = false;
    } else if (pre == "qwen2" || pre == "deepseek-r1-qwen" || pre == "kormo" || pre == "f2llmv2" ||
               pre == "megrez") {
        pre_kind_ = PreTokenizerKind::Qwen2;
        clean_spaces_ = false;
    } else if (pre == "llama3" || pre == "llama-v3" || pre == "llama-bpe" || pre == "lfm2" ||
               pre == "falcon3" || pre == "falcon-h1" || pre == "pixtral" || pre == "midm-2.0") {
        pre_kind_ = PreTokenizerKind::Llama3;
        ignore_merges_ = true;
        add_bos_ = true;
    } else if (pre == "gpt-2" || pre == "phi-2" || pre == "jina-es" || pre == "roberta-bpe" ||
               pre == "mellum" || pre == "gpt2") {
        pre_kind_ = PreTokenizerKind::Gpt2;
    } else {
        throw std::invalid_argument("ember::text: pre-tokenizer '" + pre +
                                    "' is not implemented (inkling2/gpt-4o/qwen2/llama3/gpt-2)");
    }
    if (metadata_.add_bos_token.has_value()) add_bos_ = *metadata_.add_bos_token;

    bos_ = metadata_.bos_id;
    eos_ = metadata_.eos_id;
    eot_ = metadata_.eot_id;

    // ---- merges ----
    for (std::size_t i = 0; i < metadata_.merges.size(); ++i) {
        const std::string& w = metadata_.merges[i];
        const std::size_t sep = w.find(' ', 1);
        if (sep == std::string::npos) continue;
        const std::string left = w.substr(0, sep);
        const std::string right = w.substr(sep + 1);
        const auto li = id_of_.find(left);
        const auto ri = id_of_.find(right);
        const auto ti = id_of_.find(left + right);
        if (li == id_of_.end() || ri == id_of_.end() || ti == id_of_.end()) continue;
        const std::uint64_t key = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(li->second))
                                   << 32) |
                                  static_cast<std::uint32_t>(ri->second);
        merges_.emplace(key, Merge{static_cast<std::int32_t>(i), ti->second});
    }

    // ---- byte alphabet token ids ----
    byte_token_.fill(-1);
    for (int byte = 0; byte < 256; ++byte) {
        const auto it = id_of_.find(uni::byte_to_token_cpt(static_cast<unsigned char>(byte)));
        if (it != id_of_.end()) byte_token_[byte] = it->second;
    }

    // ---- attribute auto-detection (llama.cpp behavior for control-looking spellings) ----
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        if (is_eot_text(tokens_[i]) || is_eom_text(tokens_[i])) attrs_[i] |= attr::kControl;
    }
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        if ((attrs_[i] & attr::kControl) && tokens_[i].find("unused") != std::string::npos) {
            attrs_[i] |= attr::kUnused;
        }
    }
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        if (is_eog_text(tokens_[i])) {
            attrs_[i] |= attr::kControl;
            eog_[static_cast<std::int32_t>(i)] = 1;
        }
    }
    if (eos_ >= 0) eog_[eos_] = 1;
    if (eot_ >= 0) eog_[eot_] = 1;

    // ---- special tokens, longest spelling first ----
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        if (attrs_[i] & (attr::kControl | attr::kUserDefined | attr::kUnknown)) {
            specials_sorted_.push_back(static_cast<std::int32_t>(i));
        }
    }
    std::sort(specials_sorted_.begin(), specials_sorted_.end(),
              [&](std::int32_t a, std::int32_t b) { return tokens_[a].size() > tokens_[b].size(); });
}

bool BpeTokenizer::is_special(std::int32_t id) const {
    if (id < 0 || id >= static_cast<std::int32_t>(attrs_.size())) return false;
    return (attrs_[id] & (attr::kControl | attr::kUserDefined | attr::kUnknown)) != 0;
}

bool BpeTokenizer::is_eog(std::int32_t id) const { return eog_.count(id) != 0; }

std::int32_t BpeTokenizer::token_id(std::string_view spelling) const {
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        if (tokens_[i] == spelling) return static_cast<std::int32_t>(i);
    }
    return -1;
}

std::vector<std::string_view> BpeTokenizer::split_words(std::string_view text) const {
    return pretokenize(text, pre_kind_);
}

void BpeTokenizer::bpe_word(std::string_view word, std::vector<std::int32_t>& out) const {
    // whole-word fast path (ignore_merges tokenizers): the byte-encoded word as one token
    if (ignore_merges_ && word.size() > 1) {
        std::string encoded;
        encoded.reserve(word.size() * 2);
        for (const char byte : word) {
            encoded += uni::byte_to_token_cpt(static_cast<unsigned char>(byte));
        }
        if (const auto whole = id_of_.find(encoded); whole != id_of_.end()) {
            out.push_back(whole->second);
            return;
        }
    }

    // one initial symbol per byte of the raw word
    std::vector<std::int32_t> sym;
    sym.reserve(word.size());
    for (const char byte : word) {
        const std::int32_t id = byte_token_[static_cast<unsigned char>(byte)];
        if (id < 0) {
            throw std::invalid_argument(
                "ember::text: vocabulary lacks the byte token for this input");
        }
        sym.push_back(id);
    }

    // repeatedly merge the adjacent pair with the lowest rank; ranks are unique per pair, so
    // the leftmost occurrence of the best pair merges first (GPT-2 BPE semantics)
    while (sym.size() > 1) {
        std::int64_t best_rank = INT64_MAX;
        std::size_t best_at = static_cast<std::size_t>(-1);
        std::int32_t best_result = -1;
        for (std::size_t i = 0; i + 1 < sym.size(); ++i) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(sym[i])) << 32) |
                static_cast<std::uint32_t>(sym[i + 1]);
            const auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_at = i;
                best_result = it->second.result;
            }
        }
        if (best_at == static_cast<std::size_t>(-1)) break;
        sym[best_at] = best_result;
        sym.erase(sym.begin() + static_cast<std::ptrdiff_t>(best_at) + 1);
    }

    // byte fallback for any symbol the merges could not resolve whole (defensive: with a
    // complete byte alphabet every byte is already a token, so this only matters for
    // truncated/synthetic vocabs)
    for (const std::int32_t id : sym) {
        out.push_back(id);
    }
}

std::vector<std::int32_t> BpeTokenizer::encode(std::string_view text,
                                               const EncodeOptions& options) const {
    std::vector<std::int32_t> out;
    if (options.add_specials && add_bos_ && bos_ >= 0) out.push_back(bos_);
    if (text.empty()) return out;

    // tokenizer_st_partition: split the raw text on special tokens, longest spellings first
    struct Frag {
        std::string_view text;
        std::int32_t token;
    };
    std::vector<Frag> frags;
    frags.push_back({text, -1});
    for (const std::int32_t sid : specials_sorted_) {
        const std::uint32_t a = attrs_[sid];
        if (!options.parse_special && (a & (attr::kControl | attr::kUnknown))) continue;
        const std::string& st = tokens_[sid];
        if (st.empty()) continue;
        for (std::size_t fi = 0; fi < frags.size(); ++fi) {
            if (frags[fi].token >= 0) continue;
            const std::string_view base = frags[fi].text;
            if (base.find(st) == std::string_view::npos) continue;

            std::vector<Frag> pieces;
            std::size_t off = 0;
            std::size_t pos;
            while ((pos = base.find(st, off)) != std::string_view::npos) {
                if (pos > off) {
                    std::size_t len = pos - off;
                    if (a & attr::kLstrip) {
                        while (len > 0 && ascii_space(base[off + len - 1])) --len;
                    }
                    if (len > 0) pieces.push_back({base.substr(off, len), -1});
                }
                pieces.push_back({std::string_view(), sid});
                off = pos + st.size();
                if (a & attr::kRstrip) {
                    while (off < base.size() && ascii_space(base[off])) ++off;
                }
            }
            if (off < base.size()) pieces.push_back({base.substr(off), -1});

            frags.erase(frags.begin() + static_cast<std::ptrdiff_t>(fi));
            frags.insert(frags.begin() + static_cast<std::ptrdiff_t>(fi), pieces.begin(),
                         pieces.end());
            fi += pieces.size() - 1;
        }
    }

    for (const Frag& f : frags) {
        if (f.token >= 0) {
            out.push_back(f.token);
            continue;
        }
        if (f.text.empty()) continue;
        for (const std::string_view word : pretokenize(f.text, pre_kind_)) {
            bpe_word(word, out);
        }
    }
    return out;
}

std::string BpeTokenizer::token_bytes(std::int32_t id) const {
    if (id < 0 || id >= static_cast<std::int32_t>(tokens_.size())) return {};
    const std::uint32_t a = attrs_[id];
    const std::string& t = tokens_[id];
    if (a & (attr::kUnknown | attr::kControl)) return {};  // structure, not text
    if (a & attr::kUserDefined) return t;                  // user-facing verbatim spelling
    if (a & attr::kByte) {
        // byte-fallback tokens are written <0xXX>
        if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x') {
            const long v = std::strtol(t.substr(3, 2).c_str(), nullptr, 16);
            return std::string(1, static_cast<char>(static_cast<unsigned char>(v)));
        }
        return {};
    }
    if (a & attr::kNormal) {
        // byte-level decode: each codepoint of the token text maps back to one byte
        std::string out;
        for (const uni::CodepointSpan span : uni::codepoints(t)) {
            const int byte = uni::cpt_to_byte(span.value);
            if (byte < 0) {
                // outside the byte alphabet: keep the raw bytes (defensive; cannot happen in a
                // conforming byte-level vocabulary)
                out += t.substr(span.offset, span.length);
            } else {
                out.push_back(static_cast<char>(static_cast<unsigned char>(byte)));
            }
        }
        return out;
    }
    return {};  // undefined/unused
}

std::string BpeTokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::size_t off = 0;
    if (add_bos_ && !ids.empty() && ids[0] == bos_) off = 1;

    std::string text;
    for (std::size_t i = off; i < ids.size(); ++i) text += token_bytes(ids[i]);
    if (!clean_spaces_ || text.empty()) return text;

    // llama.cpp clean_spaces detokenize passes (legacy GPT-2 cleanup)
    const std::int32_t total1 = static_cast<std::int32_t>(text.size());
    std::int32_t total = total1 ? 1 : 0;
    for (std::int32_t i = 1; i < total1; ++i) {
        const char x = text[i];
        if (text[i - 1] == ' ') {
            if (x == '?' || x == '!' || x == '.' || x == ',') --total;
        }
        text[static_cast<std::size_t>(total++)] = x;
    }
    const std::int32_t total2 = total;
    total = total2 ? 1 : 0;
    for (std::int32_t i = 1; i < total2; ++i) {
        const char x = text[i];
        if (x == '\'' && i + 1 < total2 && text[i - 1] == ' ' && text[i + 1] == ' ') {
            --total;
            text[static_cast<std::size_t>(++i)] = '\0';
        }
        text[static_cast<std::size_t>(total++)] = x;
    }
    const std::int32_t total3 = total;
    total = total3 ? 1 : 0;
    for (std::int32_t i = 1; i < total3; ++i) {
        const char x = text[i];
        if (text[i - 1] == ' ') {
            if (x == '\'' && i + 1 < total3) {
                const char x1 = text[i + 1];
                if (x1 == 's' || x1 == 'm') --total;
                else if ((x1 == 'r' || x1 == 'v') && i + 2 < total3 && text[i + 2] == 'e') --total;
            }
        }
        text[static_cast<std::size_t>(total++)] = x;
    }
    text.resize(static_cast<std::size_t>(total));
    return text;
}

} // namespace ember::text
