// ember::serving — glue from a parsed GGUF artifact to the wave-1 text frontend.
//
// The wave-1 tokenizer (src/text) is constructed from a TokenizerMetadata struct that the
// artifact-loading lane was supposed to fill; no shared glue ever landed. This is the serving
// lane's implementation: it reads the tokenizer.ggml.* keys of an already-parsed GGUF file
// (src/model/gguf.h) and produces the metadata object, plus the one call that also builds the
// tokenizer and parses the embedded chat template.
#pragma once

#include <memory>
#include <string>

// included through the exec_snapshot mirror — see serve_engine.hpp for why
#include "exec_snapshot/src/model/gguf.h"
#include "../text/jinja.hpp"
#include "../text/tokenizer.hpp"

namespace ember::serving {

// Extracts tokenizer.ggml.* metadata. Missing optional keys keep the TokenizerMetadata
// defaults; missing mandatory keys (tokens) leave them empty and the tokenizer constructor
// will fail loudly. token_type may be absent (tokenizer then treats all as normal).
ember::text::TokenizerMetadata tokenizer_metadata_from_gguf(const ember::gguf::file& gf);

// Constructs the byte-level BPE tokenizer from the GGUF metadata.
// Throws std::invalid_argument / std::runtime_error on inconsistent metadata.
std::unique_ptr<ember::text::ITokenizer> make_tokenizer_from_gguf(const ember::gguf::file& gf);

// The embedded chat template (tokenizer.chat_template), empty when the artifact lacks one.
std::string chat_template_source(const ember::gguf::file& gf);

} // namespace ember::serving
