#include "text/pretokenize.hpp"

#include "text/unicode.hpp"

namespace ember::text {

namespace {

constexpr std::size_t npos = std::string_view::npos;

inline uni::CodepointSpan cp_at(std::string_view text, std::size_t offset) {
    return uni::codepoint_at(text, offset);
}

// ---- contractions ----
// The o200k/qwen families write the contraction as a Unicode case-insensitive group
// (?i:'s|'t|'re|'ve|'m|'ll|'d): ASCII capitals and U+017F (long s, folding to s) match.
// The original GPT-2 pattern is lowercase-only and case-sensitive.
enum class ContractionStyle : std::uint8_t { None, LowercaseOnly, UnicodeInsensitive };

std::size_t contraction_end(std::string_view text, std::size_t at, std::size_t end,
                            ContractionStyle style) {
    if (at >= end || text[at] != '\'') return npos;
    constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const std::string_view suffix : suffixes) {
        std::size_t pos = at + 1;
        bool same = true;
        for (char want : suffix) {
            if (pos >= end) {
                same = false;
                break;
            }
            const uni::CodepointSpan got = cp_at(text, pos);
            bool match;
            if (style == ContractionStyle::LowercaseOnly) {
                match = got.length == 1 && static_cast<char>(got.value) == want;
            } else {
                match = uni::fold_contraction_letter(got.value) ==
                        static_cast<std::uint32_t>(want);
            }
            if (!match) {
                same = false;
                break;
            }
            pos += got.length;
        }
        if (same) return pos;
    }
    return npos;
}

// ---- shared whitespace alternatives ----
// `\s*[\r\n]+` then `\s+(?!\S)` then `\s+` at `at` within `end`, as a backtracking engine
// accepts them in order; npos where `at` is not whitespace.
//   * a run holding a newline ends after its last newline;
//   * a run reaching the end matches whole;
//   * a run of 2+ before non-whitespace matches all but its last codepoint ((?!\S) backtrack);
//   * a single whitespace before non-whitespace matches by the final `\s+` alternative.
std::size_t whitespace_match(std::string_view text, std::size_t at, std::size_t end) {
    if (!uni::is_whitespace(cp_at(text, at).value)) return npos;
    std::size_t run_end = at, last_begin = at, last_newline_end = npos;
    std::size_t count = 0;
    while (run_end < end) {
        const uni::CodepointSpan c = cp_at(text, run_end);
        if (!uni::is_whitespace(c.value)) break;
        last_begin = run_end;
        run_end += c.length;
        ++count;
        if (uni::is_newline(c.value)) last_newline_end = run_end;
    }
    if (last_newline_end != npos) return last_newline_end;
    if (run_end == end) return run_end;
    return count >= 2 ? last_begin : run_end;
}

// ---- o200k (Inkling 2 / GPT-4o) ----

// upper class [Lu Lt Lm Lo M], lower class [Ll Lm Lo M]
bool o200k_upper(std::uint32_t cp) {
    return uni::is_upper_or_title(cp) || uni::is_modifier_or_other(cp) || uni::is_mark(cp);
}
bool o200k_lower(std::uint32_t cp) {
    return uni::is_lower(cp) || uni::is_modifier_or_other(cp) || uni::is_mark(cp);
}

// [upper]*[lower]+ then an optional contraction, replicating greedy-then-backtrack: the upper
// run is consumed greedily, and where no lower run follows, the match falls back to the end of
// the last dual-class codepoint of the upper run (Lm/Lo/M are in both classes).
std::size_t o200k_mixed(std::string_view text, std::size_t from, std::size_t end) {
    std::size_t upper_end = from, last_lower_end = npos;
    while (upper_end < end) {
        const uni::CodepointSpan c = cp_at(text, upper_end);
        if (!o200k_upper(c.value)) break;
        upper_end += c.length;
        if (o200k_lower(c.value)) last_lower_end = upper_end;
    }
    std::size_t word_end = npos;
    if (upper_end < end && o200k_lower(cp_at(text, upper_end).value)) {
        word_end = upper_end;
        while (word_end < end) {
            const uni::CodepointSpan c = cp_at(text, word_end);
            if (!o200k_lower(c.value)) break;
            word_end += c.length;
        }
    } else if (last_lower_end != npos) {
        word_end = last_lower_end;
    }
    if (word_end == npos) return npos;
    const std::size_t after = contraction_end(text, word_end, end, ContractionStyle::UnicodeInsensitive);
    return after == npos ? word_end : after;
}

// [upper]+[lower]* then an optional contraction.
std::size_t o200k_capitalized(std::string_view text, std::size_t from, std::size_t end) {
    std::size_t word_end = from;
    while (word_end < end) {
        const uni::CodepointSpan c = cp_at(text, word_end);
        if (!o200k_upper(c.value)) break;
        word_end += c.length;
    }
    if (word_end == from) return npos;
    while (word_end < end) {
        const uni::CodepointSpan c = cp_at(text, word_end);
        if (!o200k_lower(c.value)) break;
        word_end += c.length;
    }
    const std::size_t after = contraction_end(text, word_end, end, ContractionStyle::UnicodeInsensitive);
    return after == npos ? word_end : after;
}

// The two word forms of o200k at `at` within `end`, with the optional leading
// [^\r\n\p{L}\p{N}] codepoint tried first (greedy), then without it.
std::size_t o200k_word_match(std::string_view text, std::size_t at, std::size_t end) {
    const uni::CodepointSpan first = cp_at(text, at);
    const std::size_t after = at + first.length;
    const bool prefix = !uni::is_newline(first.value) && !uni::is_letter(first.value) &&
                        !uni::is_number(first.value) && after < end;
    std::size_t matched = npos;
    if (prefix) matched = o200k_mixed(text, after, end);
    if (matched == npos) matched = o200k_mixed(text, at, end);
    if (matched == npos && prefix) matched = o200k_capitalized(text, after, end);
    if (matched == npos) matched = o200k_capitalized(text, at, end);
    return matched;
}

} // namespace

std::size_t o200k_word_end(std::string_view text, std::size_t begin) {
    const std::size_t end = text.size();
    if (const std::size_t word = o200k_word_match(text, begin, end); word != npos) return word;

    const uni::CodepointSpan first = cp_at(text, begin);
    const std::size_t after = begin + first.length;

    // \p{N}{1,3}
    if (uni::is_number(first.value)) {
        std::size_t digits = begin;
        for (int count = 0; count < 3 && digits < end && uni::is_number(cp_at(text, digits).value);
             ++count) {
            digits += cp_at(text, digits).length;
        }
        return digits;
    }

    // ` ?[^\s\p{L}\p{N}]+[\r\n/]*` — the leading space joins only when a mark run follows it.
    const auto mark = [](std::uint32_t c) {
        return !uni::is_whitespace(c) && !uni::is_letter(c) && !uni::is_number(c);
    };
    std::size_t marks = first.value == ' ' && after < end && mark(cp_at(text, after).value) ? after
                                                                                            : begin;
    if (mark(cp_at(text, marks).value)) {
        while (marks < end && mark(cp_at(text, marks).value)) {
            marks += cp_at(text, marks).length;
        }
        while (marks < end && (uni::is_newline(cp_at(text, marks).value) || text[marks] == '/')) {
            marks += cp_at(text, marks).length;
        }
        return marks;
    }

    if (const std::size_t space = whitespace_match(text, begin, end); space != npos) return space;

    // Every codepoint class is covered above; this is a safety net for malformed input shapes.
    return after;
}

namespace {

// ---- qwen2 / llama3 / gpt2 family ----

struct FamilyParams {
    ContractionStyle contractions;
    bool letters_include_marks;  // [\p{L}\p{M}] vs plain \p{L}
    int digit_group;             // 1: qwen2, 3: llama3/o200k, 0: unlimited (gpt2)
    bool letter_alt_accepts_any_prefix;  // qwen/llama: [^\r\n\p{L}\p{N}]? — gpt2: literal space
    bool punct_trailing_newlines;        // qwen/llama append [\r\n]* to the punctuation run
    bool newline_whitespace_alt;         // the whitespace trio exists (gpt2 has only \s+(?!\S))
};

bool letter_class(std::uint32_t cp, bool include_marks) {
    return uni::is_letter(cp) || (include_marks && uni::is_mark(cp));
}

// The end of the qwen/llama/gpt2 word match at `at` within `end`, alternatives in order;
// npos where none matches (the caller then accumulates a gap piece).
std::size_t family_match(std::string_view text, std::size_t at, std::size_t end,
                         const FamilyParams& p) {
    // contraction alternatives first in every family of this group
    if (p.contractions != ContractionStyle::None) {
        if (const std::size_t c = contraction_end(text, at, end, p.contractions); c != npos) {
            return c;
        }
    }

    const uni::CodepointSpan first = cp_at(text, at);
    const std::size_t after = at + first.length;
    const std::uint32_t c0 = first.value;
    const std::uint32_t next = after < end ? cp_at(text, after).value : 0;

    const auto letter_run = [&](std::size_t from) {
        std::size_t e = from;
        while (e < end) {
            const uni::CodepointSpan c = cp_at(text, e);
            if (!letter_class(c.value, p.letters_include_marks)) break;
            e += c.length;
        }
        return e;
    };

    // letter word: qwen/llama take an optional non-newline non-letter non-number prefix
    // codepoint; gpt2 takes an optional literal space.
    if (p.letter_alt_accepts_any_prefix) {
        if (letter_class(c0, p.letters_include_marks)) return letter_run(at);
        if (!uni::is_newline(c0) && !uni::is_letter(c0) && !uni::is_number(c0) && after < end &&
            letter_class(next, p.letters_include_marks)) {
            return letter_run(after);
        }
    } else {
        if (letter_class(c0, p.letters_include_marks)) return letter_run(at);
        if (c0 == ' ' && after < end && letter_class(next, p.letters_include_marks)) {
            return letter_run(after);
        }
    }

    // numbers: single digit, 1-3 group, or unlimited run — gpt2/qwen-style take an optional
    // leading space in the same alternative.
    if (uni::is_number(c0) || (c0 == ' ' && after < end && uni::is_number(next) &&
                               !p.letter_alt_accepts_any_prefix)) {
        std::size_t digits = uni::is_number(c0) ? at : after;
        if (p.digit_group == 0) {
            while (digits < end && uni::is_number(cp_at(text, digits).value)) {
                digits += cp_at(text, digits).length;
            }
        } else {
            for (int count = 0; count < p.digit_group && digits < end &&
                            uni::is_number(cp_at(text, digits).value);
                 ++count) {
                digits += cp_at(text, digits).length;
            }
        }
        return digits;
    }
    // punctuation/symbol run: optional leading literal space, run of
    // non-space non-letter non-number, optional trailing newlines.
    const auto mark = [&](std::uint32_t c) {
        if (p.letters_include_marks) {
            return !uni::is_whitespace(c) && !uni::is_letter(c) && !uni::is_mark(c) &&
                   !uni::is_number(c);
        }
        return !uni::is_whitespace(c) && !uni::is_letter(c) && !uni::is_number(c);
    };
    std::size_t marks = c0 == ' ' && after < end && mark(next) ? after : at;
    if (mark(cp_at(text, marks).value)) {
        while (marks < end && mark(cp_at(text, marks).value)) {
            marks += cp_at(text, marks).length;
        }
        if (p.punct_trailing_newlines) {
            while (marks < end && uni::is_newline(cp_at(text, marks).value)) {
                marks += cp_at(text, marks).length;
            }
        }
        return marks;
    }

    // whitespace alternatives
    if (p.newline_whitespace_alt) {
        // qwen2/llama3/o200k share the full trio `\s*[\r\n]+|\s+(?!\S)|\s+`, which is exactly
        // what whitespace_match implements.
        return whitespace_match(text, at, end);
    }
    // gpt2: `\s+(?!\S)` alone — newlines are ordinary whitespace here, and there is no final
    // `\s+` fallback, so a lone whitespace before non-whitespace matches nothing (gap).
    if (!uni::is_whitespace(c0)) return npos;
    {
        std::size_t run_end = at, last_begin = at;
        std::size_t count = 0;
        while (run_end < end) {
            const uni::CodepointSpan c = cp_at(text, run_end);
            if (!uni::is_whitespace(c.value)) break;
            last_begin = run_end;
            run_end += c.length;
            ++count;
        }
        if (run_end == end) return run_end;       // end of text: lookahead trivially true
        return count >= 2 ? last_begin : npos;    // all but the last codepoint, or no match
    }
}

std::size_t family_word_end(std::string_view text, std::size_t begin, const FamilyParams& p) {
    if (const std::size_t m = family_match(text, begin, text.size(), p); m != npos) return m;
    // gap accumulation: consume codepoints until the next position where an alternative matches
    std::size_t end = begin + cp_at(text, begin).length;
    while (end < text.size() && family_match(text, end, text.size(), p) == npos) {
        end += cp_at(text, end).length;
    }
    return end;
}

constexpr FamilyParams kGpt2{
    ContractionStyle::LowercaseOnly, false, 0, false, false, false};
constexpr FamilyParams kQwen2{
    ContractionStyle::UnicodeInsensitive, false, 1, true, true, true};
constexpr FamilyParams kLlama3{
    ContractionStyle::UnicodeInsensitive, false, 3, true, true, true};

} // namespace

std::vector<std::string_view> pretokenize(std::string_view text, PreTokenizerKind kind) {
    std::vector<std::string_view> out;
    std::size_t begin = 0;
    while (begin < text.size()) {
        std::size_t end = begin;
        switch (kind) {
            case PreTokenizerKind::O200k: end = o200k_word_end(text, begin); break;
            case PreTokenizerKind::Gpt2: end = family_word_end(text, begin, kGpt2); break;
            case PreTokenizerKind::Qwen2: end = family_word_end(text, begin, kQwen2); break;
            case PreTokenizerKind::Llama3: end = family_word_end(text, begin, kLlama3); break;
        }
        out.push_back(text.substr(begin, end - begin));
        begin = end;
    }
    return out;
}

} // namespace ember::text
