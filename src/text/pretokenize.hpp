// ember::text — byte-level pre-tokenizer scanners.
//
// A pre-tokenizer splits input text into "words" later BPE-merged independently. The GGUF
// metadata names the family in `tokenizer.ggml.pre`; each family is one regex-style word
// pattern executed with backtracking-alternation semantics. Rather than a regex engine, each
// pattern is a hand-written scanner replicating what a backtracking engine accepts, in the
// alternation order of the original pattern — the same design the reference oracle (NInfer
// src/models/qwen3_5/frontend/tokenizer.cpp) uses, chosen because the o200k pattern's Unicode
// case classes cannot survive llama.cpp's collapsed-byte regex approximation for non-ASCII
// text (see FRONTEND-DESIGN.md for the exactness note).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace ember::text {

enum class PreTokenizerKind : std::uint8_t {
    O200k,   // o200k_base word pattern; GGUF pre types: inkling2, gpt-4o, llama4
    Gpt2,    // original GPT-2 pattern (lowercase ascii contractions, no newline handling)
    Qwen2,   // qwen2 family: \p{N} single digits, ascii contractions any case
    Llama3,  // llama3 family: \p{N}{1,3} digit groups, no marks in letter class
};

// Split `text` into words per the family's pattern. The concatenation of the output spans is
// exactly the input: positions no alternative matches at accumulate into gap pieces, matching
// the reference regex-iterator driver semantics (unmatched spans are emitted as pieces).
// Input is raw UTF-8; invalid bytes behave as U+FFFD single-byte positions.
std::vector<std::string_view> pretokenize(std::string_view text, PreTokenizerKind kind);

// Exposed for direct testing: end offset of the word starting at `begin` for the o200k
// pattern; text.size() delimits the piece (o200k is a single-split pattern).
std::size_t o200k_word_end(std::string_view text, std::size_t begin);

} // namespace ember::text
