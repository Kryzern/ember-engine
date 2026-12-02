// ember::serving — incremental detokenization for streaming output.
//
// token_bytes() yields the raw byte content of one token; concatenating those bytes across
// tokens and UTF-8 decoding with repair is the detokenization. Bytes of a multi-byte UTF-8
// sequence routinely split across token boundaries, so a streaming consumer must hold back a
// partial tail. Control tokens carry no bytes — the caller decides whether to surface them
// (never in text output).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace ember::serving {

class IncrementalDetokenizer {
  public:
    // Append one token's bytes; returns the newly decodable text (empty when the bytes end
    // inside a multi-byte sequence or are themselves invalid-pending).
    std::string feed(std::string_view bytes);

    // End of stream: invalid trailing bytes become U+FFFD each, matching the wave-1 output
    // parser's repair semantics.
    std::string finish();

  private:
    std::string pending_;  // undecoded byte tail (at most 3 bytes of a valid sequence plus junk)
};

// One-shot helper: valid UTF-8 length prefix of `bytes`; the length of the longest prefix of
// `bytes` that ends at a codepoint boundary with no invalid sequences. The remainder is
// either a truncated valid sequence (held back) or invalid bytes (repaired at finish).
size_t utf8_decodable_prefix(std::string_view bytes);

} // namespace ember::serving
