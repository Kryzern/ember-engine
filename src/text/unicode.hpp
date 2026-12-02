// ember::text — UTF-8 and Unicode category primitives for the byte-level tokenizer.
//
// The category tables are generated from UnicodeData (see gen/gen_unicode_tables.py); the
// property set is exactly what the o200k/gpt2-family pre-tokenizer scanners need: letter
// case classes, marks, numbers, punctuation, symbols and separators. There is no regex
// engine and no normalization data here by design: GGUF tokenizer metadata carries no
// normalizer description, so byte-exactness with the GGUF reference path means none is
// applied (see FRONTEND-DESIGN.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ember::text::uni {

struct CodepointSpan {
    std::uint32_t value = 0;   // decoded codepoint (0xFFFD replacement on invalid input)
    std::size_t offset = 0;    // byte offset in the input
    std::size_t length = 0;    // bytes consumed (1 for invalid bytes)
};

// Decode one UTF-8 codepoint at byte `offset`. Invalid sequences decode as U+FFFD consuming
// one byte, matching the lossy policy a tokenizer needs on arbitrary input bytes: tokenization
// must never throw on user text.
CodepointSpan codepoint_at(std::string_view text, std::size_t offset) noexcept;

// Decode the whole string; invalid bytes become U+FFFD spans of length 1.
std::vector<CodepointSpan> codepoints(std::string_view text);

// Encode one codepoint as UTF-8. Out-of-range inputs encode U+FFFD.
void encode_utf8(std::uint32_t cp, std::string& out);
std::string encode_utf8(std::uint32_t cp);

// Length of the UTF-8 sequence starting with lead byte `c` (1..4 by prefix bits; 1 for
// continuation/invalid bytes).
std::size_t utf8_len(char c) noexcept;

// ---- category bits (mirrors unicode_tables.inc) ----
constexpr std::uint8_t CAT_UPPER_TITLE = 0x01;  // Lu, Lt
constexpr std::uint8_t CAT_LOWER       = 0x02;  // Ll
constexpr std::uint8_t CAT_MOD_OTHER   = 0x04;  // Lm, Lo
constexpr std::uint8_t CAT_MARK        = 0x08;  // Mn, Mc, Me
constexpr std::uint8_t CAT_NUMBER      = 0x10;  // Nd, Nl, No
constexpr std::uint8_t CAT_PUNCT       = 0x20;  // P*
constexpr std::uint8_t CAT_SYMBOL      = 0x40;  // S*
constexpr std::uint8_t CAT_SEPARATOR   = 0x80;  // Zs, Zl, Zp

// Category bitmask for a codepoint; binary search over the generated range table.
std::uint8_t category(std::uint32_t cp) noexcept;

inline bool is_letter(std::uint32_t cp) noexcept {
    return category(cp) & (CAT_UPPER_TITLE | CAT_LOWER | CAT_MOD_OTHER);
}
inline bool is_upper_or_title(std::uint32_t cp) noexcept { return category(cp) & CAT_UPPER_TITLE; }
inline bool is_lower(std::uint32_t cp) noexcept { return category(cp) & CAT_LOWER; }
inline bool is_modifier_or_other(std::uint32_t cp) noexcept { return category(cp) & CAT_MOD_OTHER; }
inline bool is_mark(std::uint32_t cp) noexcept { return category(cp) & CAT_MARK; }
inline bool is_number(std::uint32_t cp) noexcept { return category(cp) & CAT_NUMBER; }
inline bool is_punctuation(std::uint32_t cp) noexcept { return category(cp) & CAT_PUNCT; }
inline bool is_symbol(std::uint32_t cp) noexcept { return category(cp) & CAT_SYMBOL; }

// Whitespace as the regex `\s` of the reference tokenizers means it: ASCII whitespace plus
// the Unicode separators (Zs/Zl/Zp). Note this excludes U+0085 NEL and U+001C..001F, matching
// the oracle frontend (NInfer src/text/unicode.cpp) rather than Python's str.isspace.
inline bool is_whitespace(std::uint32_t cp) noexcept {
    return cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || (category(cp) & CAT_SEPARATOR);
}

inline bool is_newline(std::uint32_t cp) noexcept { return cp == '\r' || cp == '\n'; }

// Unicode-aware simple case folding of one ASCII-letter-target comparison: the contraction
// suffixes of the o200k pattern are case-insensitive under Unicode simple folding, where the
// only non-ASCII fold onto one of s/t/r/e/v/m/l/d is U+017F (long s) onto 's'. Returns the
// fold of `cp` for letters in that set, else cp unchanged.
std::uint32_t fold_contraction_letter(std::uint32_t cp) noexcept;

// ---- GPT-2 byte-level alphabet ----
// bytes_to_unicode: printable bytes map to themselves as codepoints; the rest map to
// codepoints 256+. These are the exact ranges of the reference implementation
// (visible: 33..126, 161..172, 174..255).
const std::string& byte_to_token_cpt(unsigned char byte);   // UTF-8 string for the byte's codepoint
std::uint32_t byte_to_cpt(unsigned char byte) noexcept;
// Inverse: byte value for a codepoint of the byte alphabet, or -1.
int cpt_to_byte(std::uint32_t cp) noexcept;

} // namespace ember::text::uni
