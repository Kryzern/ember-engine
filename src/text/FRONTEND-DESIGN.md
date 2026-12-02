# Ember text frontend — design and exact semantics

This document is the normative reference for the E11 text frontend: the tokenizer, the
Jinja-subset template engine, input-provenance segmentation, the Inkling 2 output parser,
and the seams where constrained decoding plugs in. Everything here is implemented in
`src/text/` and behaviorally pinned by `tests/text/`.

## 1. Architecture overview

```
OpenAI JSON body
      │  parse_chat_completion_request        (src/serve/openai_chat.cpp)
      ▼
ChatCompletionRequest ──► ChatSession            (src/serve/chat_session.cpp)
                              │ canonicalize_tool_call_arguments
                              │ render_chat  ──► JinjaTemplate      (src/text/jinja.cpp)
                              ▼
                    PreparedPrompt: provenance-segmented text
                              │ segment-wise encoding             (src/text/tokenizer.cpp)
                              │   template segments: parse_special=true
                              │   input segments:    parse_special=false
                              ▼
                         prompt token ids ──► runtime/generation
                              │
 sampled token ids ◄──────────┘
      │  InklingOutputParser.feed(id, bytes)    (src/text/chat.cpp)
      ▼
channel events: reasoning / content / structured tool calls / turn end
      │  stop-string holdback, budget accounting
      ▼
OpenAI completion object or SSE chunks          (src/serve/openai_chat.cpp)
```

Layering rule: `src/text` is engine-independent and transport-independent. `src/serve` binds
the text layer to the OpenAI wire protocol but still owns no transport and no GPU interaction.
The generation loop belongs to the runtime lane (E06); the session exposes `feed(token)` /
`halted()` / `completion()` for it to drive.

## 2. Tokenizer (`src/text/tokenizer.cpp`, `pretokenize.cpp`, `unicode.cpp`)

### 2.1 What it is

A byte-level BPE tokenizer implementing the GPT-2-style GGUF vocabulary model with the
Inkling2 pre-tokenizer. Validated byte-exact against the HuggingFace `tokenizers` reference
implementation of the real Inkling 2 Mini release tokenizer:

- 704/704 golden vectors match with `parse_special=true` (fixtures in `tests/text/fixtures/`,
  produced by the HF oracle; `test_tokenizer.cpp` re-checks all of them on every run).
- A 606-string random fuzz battery over an adversarial alphabet (unicode letters, combining
  marks, CJK, emoji, whitespace runs, digits, quotes, control spellings) matched 606/606
  modulo the intentional special-token mode difference.

### 2.2 The pipeline

1. **Special-token fragmentation** (`parse_special=true` only): the input is fragmented at
   every occurrence of a control-token spelling. Fragments that exactly spell a control token
   become that token atomically; everything else goes through normal encoding. Fragmentation
   is greedy left-to-right over the spelling set — this matches HF `tokenizers` behavior on
   the Inkling vocab (verified in the golden battery, which includes adjacent and overlapping
   spellings).
2. **Pre-tokenization**: each non-special fragment is split into "words" by the Inkling2
   regex scanner. The scanner implements the original category-based HF/o200k semantics over
   Unicode codepoints (letter/number categories from generated tables in `unicode.cpp`),
   NOT the ASCII-oriented approximation llama.cpp uses for GPT4O. This is deliberate — see
   §2.4.
3. **Byte encoding**: each word is mapped through the GPT-2 byte-to-codepoint encoder
   (printable bytes to themselves, others to 256+n) BEFORE BPE, exactly as in llama.cpp and
   HF. The byte encoder is applied per word, not to the whole text.
4. **Whole-word fast path**: `ignore_merges=true` behavior — if the entire byte-encoded word
   is itself a vocab token, it is emitted directly. This is a fast path only: otherwise the
   word starts as byte-level symbols and normal rank-ordered BPE merging applies (verified
   against llama.cpp `llama-vocab.cpp` and by the oracle battery).
5. **BPE merging**: standard rank-ordered merge — at each step the lowest-rank adjacent pair
   present in the merge table merges, until no pair merges. Unknown pieces fall back to byte
   tokens.
6. **add_specials** (EncodeOptions): Inkling's GGUF carries no BOS-add metadata, so this is a
   no-op for Inkling, but the option exists for other vocabularies.

### 2.3 EncodeOptions.parse_special — the injection boundary

`parse_special=false` is the user-input mode: control spellings in the text NEVER become
control tokens; they encode as ordinary bytes. `parse_special=true` is the template mode.
The chat session encodes every prompt segment with the mode matching its provenance
(§3.3). `test_chat.cpp` pins this: a user message consisting of exactly `<|end_message|>`
produces no additional end tokens beyond the template's own.

### 2.4 Deliberate divergence from llama.cpp: GPT4O regex

llama.cpp implements the GPT4O pre-tokenizer regex with an engine-limited ASCII-oriented
approximation that diverges from the original regex on non-ASCII cased letters (e.g. mixed
case inside accented words). Ember implements the original category-based semantics and
matches the HF reference — which is what the model was trained with. Evidence: `ABéCD`-
style cases in the golden battery match HF exactly. If bit-parity with llama.cpp rather than
the HF reference is ever required, the scanner in `pretokenize.cpp` is the single seam to
change. Do not "fix" this accidentally.

### 2.5 Decode

`decode(ids)` drops control tokens (token type 3 in GGUF metadata) and byte-decodes the
rest. Invalid UTF-8 tail bytes are replaced with U+FFFD — generation can end mid-codepoint
and the wire must never emit invalid UTF-8.

## 3. The Jinja-subset engine (`src/text/jinja.cpp`)

### 3.1 Why not a real Jinja library

No C++ Jinja implementation matches the exact semantics model templates rely on; llama.cpp
first wrote minja and has since replaced it with an in-tree engine for the same reason. The
subset is defined by what the Inkling template uses plus the generic chat-template surface
the reference servers support.

### 3.2 Exact supported surface

- Expressions: literals (strings with escapes, ints, floats, bools, none), names, dotted
  and subscript access, unary/binary operators with Python precedence (`or/and/not`,
  comparisons incl. chained `in`/`not in`/`is`/`is not`, arithmetic, `//`, `%`, `**`),
  inline conditional `a if cond else b`, function/method calls, filter pipes with keyword
  arguments, tests (`is defined` etc.), tuple literals.
- Statements: `{% if/elif/else %}`, `{% for x in y %}` with tuple unpacking, `loop.index/
  index0/first/last/length`, `{% set x = ... %}`, `{% set x %}...{% endset %}` (block
  capture), `{% macro name(args) %}...{% endmacro %}` with default arguments, `{% generation %}`
  blocks (treated as pass-through bodies — they delimit the assistant-region in some
  templates; Inkling does not use them structurally), namespace attribute assignment
  (`{% set ns.attr = ... %}`), whitespace control (`{%-`/`-%}` both sides).
- Filters: `tojson` (with kwargs: `indent`, `sort_keys`, `separators`, `ensure_ascii` —
  semantics verified against llama.cpp's new engine: no HTML escaping of `<>&`, raw UTF-8
  unless ensure_ascii, default separators `", "`/`": "` unless indent, insertion order
  unless sort_keys, Python-like float repr, bare `NaN`/`Infinity`), `dictsort` (with
  `case_sensitive`, `by`, `reverse`), plus the common scalar filters (`length`, `join`,
  `trim`, `upper`, `lower`, `default`/`d`, `first`, `last`, `list`, `string`, `int`,
  `float`, `items`, `replace`, `split`, `capitalize`).
- `raise_exception(msg)` throws TemplateError with the message prefixed `Exception:` —
  the template's own validation reaches the API client verbatim.
- Undefined values chain silently (`ChainableUndefined`-like): attribute/item access on
  undefined yields undefined; undefined renders as empty; undefined is falsy; printing an
  undefined through a filter that requires a value raises.
- Loop-carried mutation works exactly through `namespace()` objects — the Inkling template
  relies on this.

Differential validation: 24/24 byte-exact matches and 5/5 identical error messages against
real Jinja2 3.1.6 (adjusted for the canonical tojson semantics) over 29 contexts on the real
Inkling template — multiturn, reasoning variants, tools, unicode, injection strings,
numeric/string effort, image parts, nested args, empty content, assistant names, floats.
Zero divergences. Oracle scripts in `F:\ember\e11-work\oracle.py`, `difftest.py` (developer
tooling, not ctest — they need the Python venv).

### 3.3 Input-provenance segmentation — the injection protection design

The engine tracks which output bytes derive from template source vs. user input. Keys listed
as input roots (`messages`, `tools`, `chat_template_kwargs`) taint everything derived from
them — including through filters like `tojson` and macro calls. `RenderedPrompt.segments`
is the output as a sequence of `(text, is_input)` segments; concatenation is the rendered
text.

Rules:
- Template literal bytes are never input.
- Any byte that passed through a value derived from input-marked context is input — even
  after transformation (`tojson` of tool arguments is input, even though the quotes are
  "added" by the serializer — the semantic content is user-controlled).
- Segment boundaries are exact: interpolating input into a template run splits the segment.

The serving layer encodes input segments with `parse_special=false`. Consequence: no user
string, tool schema, or tool result can ever manufacture a control token. Control tokens in
the prompt exist ONLY where the template literally wrote them. This is the same design
llama.cpp independently arrived at with its new engine's `string_part`/`mark_input_based_on`
tracking (evidence that the design is the community consensus solution).

`test_jinja.cpp` pins segmentation on the real template: tool-declaration JSON is
input-marked; the surrounding control markup is not.

### 3.4 Inkling dialect assembly (`src/text/chat.cpp`)

`render_chat` builds the context (`messages`, `tools`, `reasoning_effort`,
`chat_template_kwargs`, bos/eos spellings, `add_generation_prompt`), canonicalizes assistant
tool-call arguments from JSON strings to objects BEFORE rendering (the template requires
objects and raises the reference error otherwise), renders, and appends the forced-call
opener suffix when `tool_choice` forces a function: the prompt ends with
`<|message_model|>NAME<|content_invoke_tool_json|>` and generation resumes inside the JSON.

## 4. Inkling 2 output parsing (`src/text/chat.cpp`)

The parser is token-driven: control tokens arrive as atomic ids, so control spellings inside
ordinary bytes can never confuse it (the encoding side guarantees this). Markers are
resolved once by exact spelling (`InklingMarkers::resolve`).

Semantics, verified against the reference `inkling_output.cpp`/`output_session.cpp`:

1. `<|message_model|>` opens a header block; the function-name bytes following it are
   dropped — they are routing information, not content.
2. `<|content_thinking|>` opens the reasoning channel silently. Any content-or-call block
   opening while reasoning is open first closes reasoning. `<|end_message|>` inside
   reasoning closes it.
3. `<|content_text|>`, `<|content_tool_error|>`, `<|content_invoke_tool_text|>` bodies all
   flow to the content channel. Only `<|content_invoke_tool_json|>` opens a structured call
   — verified in the reference (`inkling_bytes`: `call = token == markers.call` —
   `markers.call` is the JSON marker only).
4. When the request declared no tools, call markup is suppressed and the JSON surfaces as
   plain content (reference behavior).
5. A call region must be an object with exactly the members `name` (non-empty string) and
   optionally `args` (object, defaulting to `{}`) — nothing else. A forced call must match
   the forced name. Parseable unterminated calls at stream end still count as calls.
6. Malformed non-forced calls fall back to raw content INCLUDING their markup
   (`<|content_invoke_tool_json|>` opener and `<|end_message|>` close are re-emitted);
   malformed forced calls re-emit only what the model produced, because the opener came
   from the prompt.
7. UTF-8 reassembly: token bytes are held back to complete-codepoint boundaries; partial
   sequences at stream end become U+FFFD.
8. `<|content_model_end_sampling|>` ends the turn. After it, nothing is emitted.

`test_chat.cpp` pins all of the above including chunked-feeding invariance (feeding the same
token stream in different piece sizes yields identical channel output).

## 5. Serving layer (`src/serve/`)

- `openai_chat.cpp`: request validation/normalization (strict structural typing,
  max_completion_tokens supersedes max_tokens, stop as bare string or array of ≤4,
  tool_choice shorthand objects, reasoning_effort passed through verbatim for the template
  to validate) and the exact response builders: completion object, chunk types (role,
  content, reasoning, tool-call open/arguments, finish, usage), error object shape.
- `chat_session.cpp`: the generation-independent session logic — canonicalize, render,
  segment-wise encode, then per-token: budget accounting, output-parser events, stop-string
  matching with partial-match holdback on the content channel only, streaming chunk
  assembly or final-object assembly, usage accounting.

Stop strings apply to the content channel with holdback: a partial match at the tail is
held until it either completes (halt, cut the match) or dies (flush the held bytes).
Reasoning text is not stop-matched (reference behavior: stop strings apply to content).

## 6. Where constrained decoding plugs in

The design anticipates grammar/JSON-schema-constrained decoding without changes to this
layer:

1. **Tool-call forcing** already uses the prompt-side mechanism (opener in the prompt,
  parser starts inside the call). A grammar-constrained runtime can instead mask logits —
  the parser does not care which mechanism produced the tokens.
2. **Token-level events**: the parser consumes `(token_id, bytes)` — nothing in the output
  path depends on how tokens were chosen. A constrained sampler is a drop-in replacement.
3. **Segmented prompt encoding** is exactly the interface a constrained system needs for
  compile-time knowledge of fixed structure: template segments are the fixed skeleton
  (their token ids are context-independent), input segments are the variable fill.
4. The session exposes `prompt_tokens()` and `feed()` so the runtime owns masking; nothing
  in the frontend needs to know the grammar.

## 7. Testing and fixtures

`tests/text/` (all self-contained ctest executables, auto-discovered by the repo's test
wiring):

- `test_tokenizer.cpp` — 704 golden vectors against the real Inkling vocab fixture +
  synthetic-vocab unit tests of merges/types/decode/injection modes. Fixtures:
  `inkling_vocab.json` (8.9 MB, extracted from the release GGUF `tokenizer.ggml.*`
  metadata), `inkling_golden.json` (string→ids vectors produced by the HF reference).
- `test_jinja.cpp` — engine unit semantics + byte-exact golden renders of the real
  Inkling template fixture (`inkling_template.jinja`), including error cases and
  input-marking assertions.
- `test_chat.cpp` — request parsing, output-parser semantics (chunked/forced/malformed/
  undeclared/utf8-boundary), session behavior incl. streaming chunks, stop strings,
  injection protection.

To regenerate golden fixtures: extract GGUF metadata with the `dump_vocab` developer tool
(`F:\ember\e11-work`), produce golden vectors with `F:\ember\e11-work\gen_golden.py`
(requires the HF `tokenizers` wheel and the release tokenizer.json).

Developer-only differential harnesses (need args + the real vocab paths, not ctest):
`F:\ember\e11-work\tokenize_harness.cpp`, `render_harness.cpp`, `oracle.py`, `difftest.py`,
`tokfuzz.py`.

## 8. Known limitations (wave 1 scope)

- No multimodal: image parts in message content are rejected at request parsing
  (Inkling 2 Mini is text-only in this delivery).
- `{% generation %}` blocks are pass-through; they do not yet delimit output-capture regions
  for token healing. Inkling doesn't use them.
- The regex scanner handles the Inkling2 pre-tokenizer; other pre-tokenizer types in the
  GGUF taxonomy (llama3, deepseek, etc.) are recognized and implemented to the same
  semantics where they exist, but only Inkling2/GPT4O is oracle-validated.
- JSON parse and write both cap nesting at 200 levels: hostile deeply-nested input is a
  parse error, never a stack overflow; the cap also bounds the recursive Value destructor.
- Tool-call parsing validates structure, not the schema of `args` against the declared
  tool — schema validation belongs to the serving policy layer, not the frontend
  (matches the reference, which never validates args against schemas either).
