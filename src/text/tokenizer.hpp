// ember::text — tokenizer adapter interface and the byte-level BPE implementation.
//
// The adapter interface exists so the frontend never hardcodes one tokenizer kind: GGUF
// metadata extraction (lane E02) fills a TokenizerMetadata, a factory picks the
// implementation. Today exactly one kind exists (byte-level BPE, `tokenizer.ggml.model =
// gpt2`); unknown kinds fail explicitly at construction rather than guessing.
//
// Token attributes follow the GGUF/llama.cpp token_type enumeration. The special-token
// partition and merge semantics replicate the reference tokenizer exactly: input is first
// split on special tokens (longest first), ordinary spans are pre-tokenized into words,
// each word is byte-mapped into initial symbols and merged by ascending rank.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "text/pretokenize.hpp"

#include <array>

namespace ember::text {

// llama.cpp/ggml token attribute bits (llama.h llama_token_attr)
namespace attr {
constexpr std::uint32_t kUnknown     = 1u << 0;
constexpr std::uint32_t kUnused      = 1u << 1;
constexpr std::uint32_t kNormal      = 1u << 2;
constexpr std::uint32_t kControl     = 1u << 3;
constexpr std::uint32_t kUserDefined = 1u << 4;
constexpr std::uint32_t kByte        = 1u << 5;
constexpr std::uint32_t kLstrip      = 1u << 7;
constexpr std::uint32_t kRstrip      = 1u << 8;
} // namespace attr

// Everything the frontend needs from the model artifact's tokenizer metadata. Field names
// mirror the GGUF keys they come from; E02 fills this (see src/text/INTEGRATION.md).
struct TokenizerMetadata {
    std::string model;                      // tokenizer.ggml.model, e.g. "gpt2"
    std::string pre;                        // tokenizer.ggml.pre, e.g. "inkling2"
    std::vector<std::string> tokens;        // tokenizer.ggml.tokens
    std::vector<std::int32_t> token_types;  // tokenizer.ggml.token_type (ggml 1..6); empty ok
    std::vector<std::string> merges;        // tokenizer.ggml.merges ("left right")
    std::int32_t bos_id = -1;               // tokenizer.ggml.bos_token_id
    std::int32_t eos_id = -1;               // tokenizer.ggml.eos_token_id
    std::int32_t eot_id = -1;               // tokenizer.ggml.eot_token_id
    std::int32_t pad_id = -1;               // tokenizer.ggml.padding_token_id
    std::int32_t unk_id = -1;               // tokenizer.ggml.unknown_token_id
    std::optional<bool> add_bos_token;      // tokenizer.ggml.add_bos_token when present
    std::optional<bool> add_eos_token;      // tokenizer.ggml.add_eos_token when present
    std::string chat_template;              // tokenizer.chat_template (empty when absent)
};

struct EncodeOptions {
    // parse_special: special-token spellings in the input become their tokens. User-supplied
    // chat content must be encoded with parse_special=false so control-token spellings stay
    // text (injection protection); template-generated markup uses true.
    bool parse_special = true;
    // add_specials: prepend BOS when the tokenizer family does so (llama3-style). Chat
    // pipelines control their own framing and pass false.
    bool add_specials = true;
};

// The adapter interface. Implementations must be immutable after construction and safe for
// concurrent use: the serving layer tokenizes while another thread detokenizes.
class ITokenizer {
public:
    virtual ~ITokenizer() = default;

    virtual std::vector<std::int32_t> encode(std::string_view text,
                                             const EncodeOptions& options = {}) const = 0;
    // One token's bytes as the model means them: normal tokens byte-decode, control/user
    // tokens render as their spelling (they have no byte content). This is the streaming
    // detokenization primitive.
    virtual std::string token_bytes(std::int32_t id) const = 0;
    // Decode a sequence to text; control tokens are dropped (they are structure, not text).
    virtual std::string decode(const std::vector<std::int32_t>& ids) const = 0;

    virtual std::int32_t vocab_size() const = 0;
    virtual const std::string& token_text(std::int32_t id) const = 0;
    virtual std::uint32_t token_attrs(std::int32_t id) const = 0;
    virtual bool is_special(std::int32_t id) const = 0;
    virtual bool is_eog(std::int32_t id) const = 0;
    // id of a control token by its exact spelling, or -1
    virtual std::int32_t token_id(std::string_view spelling) const = 0;

    virtual std::int32_t bos() const = 0;
    virtual std::int32_t eos() const = 0;
    virtual std::int32_t eot() const = 0;

    virtual const TokenizerMetadata& metadata() const = 0;
};

// Factory: picks the implementation for the metadata's tokenizer kind. Throws
// std::invalid_argument for kinds this build does not implement.
std::unique_ptr<ITokenizer> make_tokenizer(TokenizerMetadata metadata);

// Byte-level BPE (ggml model "gpt2"), covering the inkling2/gpt-4o/llama3/qwen2/gpt2
// pre-tokenizer families.
class BpeTokenizer final : public ITokenizer {
public:
    explicit BpeTokenizer(TokenizerMetadata metadata);

    std::vector<std::int32_t> encode(std::string_view text,
                                     const EncodeOptions& options = {}) const override;
    std::string token_bytes(std::int32_t id) const override;
    std::string decode(const std::vector<std::int32_t>& ids) const override;

    std::int32_t vocab_size() const override { return static_cast<std::int32_t>(tokens_.size()); }
    const std::string& token_text(std::int32_t id) const override { return tokens_.at(id); }
    std::uint32_t token_attrs(std::int32_t id) const override { return attrs_.at(id); }
    bool is_special(std::int32_t id) const override;
    bool is_eog(std::int32_t id) const override;
    std::int32_t token_id(std::string_view spelling) const override;

    std::int32_t bos() const override { return bos_; }
    std::int32_t eos() const override { return eos_; }
    std::int32_t eot() const override { return eot_; }

    const TokenizerMetadata& metadata() const override { return metadata_; }

    // Exposed for tests: the pre-tokenizer kind this metadata selected, and the word split
    // of one ordinary span (no special-token partitioning).
    PreTokenizerKind pre_kind() const { return pre_kind_; }
    std::vector<std::string_view> split_words(std::string_view text) const;

private:
    TokenizerMetadata metadata_;
    std::vector<std::string> tokens_;
    std::vector<std::uint32_t> attrs_;
    std::unordered_map<std::string, std::int32_t> id_of_;

    PreTokenizerKind pre_kind_ = PreTokenizerKind::O200k;
    bool ignore_merges_ = false;
    bool clean_spaces_ = true;
    bool add_bos_ = false;
    std::int32_t bos_ = -1, eos_ = -1, eot_ = -1;

    // merge table keyed by (left id << 32 | right id) -> (rank << 32 | result id) packed
    struct Merge {
        std::int32_t rank;
        std::int32_t result;
    };
    std::unordered_map<std::uint64_t, Merge> merges_;
    std::array<std::int32_t, 256> byte_token_{};  // byte alphabet codepoint -> token id

    std::vector<std::int32_t> specials_sorted_;   // longest spelling first
    std::unordered_map<std::int32_t, char> eog_;

    void bpe_word(std::string_view word, std::vector<std::int32_t>& out) const;
};

} // namespace ember::text
