// ember::serving — incremental detokenization. See detokenize.hpp.
#include "detokenize.hpp"

namespace ember::serving {

namespace {

int seq_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;   // 110xxxxx
    if ((c >> 4) == 0xE) return 3;   // 1110xxxx
    if ((c >> 3) == 0x1E) return 4;  // 11110xxx
    return 0;
}

bool continuation(unsigned char c) { return (c >> 6) == 0x2; }

// Validates a complete sequence buffer (lead + continuations present). Overlong forms,
// surrogates and out-of-range codepoints count as invalid.
bool valid_seq(const std::string& b) {
    const unsigned char c0 = static_cast<unsigned char>(b[0]);
    const int n = seq_len(c0);
    if (n == 1) return true;
    if (static_cast<int>(b.size()) < n) return false;
    const unsigned char c1 = static_cast<unsigned char>(b[1]);
    if (n == 2) return c0 >= 0xC2;  // C0/C1 overlong
    if (n == 3) {
        if (c0 == 0xE0 && c1 < 0xA0) return false;  // overlong
        if (c0 == 0xED && c1 >= 0xA0) return false;  // surrogates
        return true;
    }
    if (c0 == 0xF0 && c1 < 0x90) return false;  // overlong
    if (c0 == 0xF4 && c1 > 0x8F) return false;  // > U+10FFFF
    return c0 <= 0xF4;
}

constexpr const char* kReplacement = "\xEF\xBF\xBD";  // U+FFFD

} // namespace

size_t utf8_decodable_prefix(std::string_view bytes) {
    size_t end = 0;
    size_t i = 0;
    while (i < bytes.size()) {
        const int n = seq_len(static_cast<unsigned char>(bytes[i]));
        if (n == 0) break;
        if (i + static_cast<size_t>(n) > bytes.size()) break;
        bool cont = true;
        for (int k = 1; k < n; ++k) {
            if (!continuation(static_cast<unsigned char>(bytes[i + static_cast<size_t>(k)]))) {
                cont = false;
                break;
            }
        }
        if (!cont) break;
        const std::string tmp(bytes.substr(i, static_cast<size_t>(n)));
        if (!valid_seq(tmp)) break;
        i += static_cast<size_t>(n);
        end = i;
    }
    return end;
}

std::string IncrementalDetokenizer::feed(std::string_view bytes) {
    std::string out;
    for (const char ch : bytes) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (!pending_.empty()) {
            const int want = seq_len(static_cast<unsigned char>(pending_[0]));
            if (continuation(c) && static_cast<int>(pending_.size()) < want) {
                pending_.push_back(ch);
                if (static_cast<int>(pending_.size()) == want) {
                    if (valid_seq(pending_)) {
                        out += pending_;
                    } else {
                        // structurally complete but invalid (overlong/surrogate/range):
                        // one repair character for the whole dead sequence
                        out += kReplacement;
                    }
                    pending_.clear();
                }
                continue;
            }
            // the new byte breaks the pending sequence: repair the dead lead byte and
            // reprocess this byte fresh. Any continuation bytes already buffered are
            // re-repaired individually when their turn comes.
            out += kReplacement;
            pending_.erase(0, 1);
            // fall through to reprocess c — but note the erased lead may leave more
            // pending continuation bytes, which are dead as well; simplest correct
            // behavior is to flush them as repair characters one per byte.
            while (!pending_.empty()) {
                out += kReplacement;
                pending_.erase(0, 1);
            }
        }
        if (c < 0x80) {
            out.push_back(ch);
        } else if (seq_len(c) >= 2) {
            pending_.push_back(ch);
        } else {
            out += kReplacement;  // stray continuation byte
        }
    }
    return out;
}

std::string IncrementalDetokenizer::finish() {
    std::string out;
    if (!pending_.empty()) {
        // a truncated sequence at end of stream: one repair character per dead byte,
        // matching the wave-1 output parser's per-byte repair of invalid tails
        while (!pending_.empty()) {
            out += kReplacement;
            pending_.erase(0, 1);
        }
    }
    return out;
}

} // namespace ember::serving
