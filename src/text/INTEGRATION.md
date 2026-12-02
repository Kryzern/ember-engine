# E11 frontend — integration contract with other lanes

Wave-1 status: the frontend is engine-independent and host-tested. Nothing here links
against CUDA or touches the GPU. This document lists exactly what E11 needs from other
lanes and what it provides.

## 1. Needs from E02 (model artifact ingestion)

The tokenizer is constructed from GGUF-style metadata (`TokenizerMetadata` in
`src/text/tokenizer.hpp`). To build a tokenizer from the packed `.ember` artifact, the
artifact must surface these GGUF KV keys (all present in the release GGUF; E02 already
extracts KV verbatim):

| GGUF key | Consumed as |
|---|---|
| `tokenizer.ggml.model` | `model` ("gpt2" for Inkling) |
| `tokenizer.ggml.pre` | `pre` ("inkling2" for Inkling) |
| `tokenizer.ggml.tokens` | `tokens` array (200,058 entries) |
| `tokenizer.ggml.token_type` | `token_types` array (int per token; 3 = control) |
| `tokenizer.ggml.merges` | `merges` array ("A B" space-joined pairs) |
| `tokenizer.ggml.bos_token_id` / `eos_token_id` / `unknown_token_id` / `padding_token_id` / `eot_token_id` | id fields; absent keys mean "no such token" (Inkling lacks bos/unk) |
| `tokenizer.ggml.add_bos_token` / `add_eos_token` | bool flags, default false |
| `tokenizer.chat_template` | `chat_template` string |

`TokenizerMetadata` mirrors these names exactly; a JSON object of this shape is the
interchange format (see `tests/text/fixtures/inkling_vocab.json` for the canonical example
— produced from the real GGUF). The chat template string is needed at serving time, not
compile time; shipping it in the artifact keeps the artifact self-contained.

## 2. Needs from E06 (runtime/generation)

The generation loop is the runtime's. E11 provides the per-request session object; the
runtime drives it:

```
// pseudo-usage for one request
ChatSession session(config, request);            // canonicalize, render, encode — host side
runtime.prefill(session.prompt_tokens());        // GPU side
while (!session.halted()) {
    int32_t token = runtime.sample_one();        // GPU side, E06 sampler
    for (const Value& chunk : session.feed(token)) transport.send(chunk);
}
for (const Value& chunk : session.finish_chunks()) transport.send(chunk);
// or non-streaming: transport.send(session.completion());
```

Contract assumptions E06 should be aware of:

1. **Token bytes**: `ChatSession::feed` detokenizes internally through the session's
   tokenizer — the runtime feeds only token ids, never byte strings. Control tokens must be
   fed as ids too (they are how the output parser sees structure).
2. **Stop conditions are the session's**: the runtime must check `session.halted()` after
   every token and stop sampling when true — end-of-turn, stop strings, and the output
   budget are all decided inside the session. EOS-token halting is NOT hardcoded in the
   frontend; Inkling turns end on `<|content_model_end_sampling|>` (the session treats it
   as turn end). If the sampler independently stops on eos_token_id, that is consistent —
   `<|end_message|>`/`<|content_model_end_sampling|>` ordering is the model's business.
3. **No partial detokenization**: the session owns UTF-8 boundary correctness.
4. **One session per request**: sessions are not reusable and not thread-safe; concurrent
   requests each construct their own (cheap: parse + render + encode).
5. **Cancellation**: dropping the session object is sufficient; no state leaks into the
   frontend.

## 3. Needs from E01 (public ABI) — used by `apps/ember-cli`

`apps/ember-cli/main.cpp` is written entirely over the opaque-handle public ABI in
`include/ember/ember.h` as it stood at wave 1: artifact/model/executor/context creation,
tokenize, prefill, decode step, sampler options, finish flags. Assumptions:

- The ABI exposes (or will expose) a tokenize entry point equivalent to "encode text with
  parse_special mode X". If the final ABI exposes only whole-text tokenization, the
  CLI cannot implement injection-safe prompt assembly through the public surface and the
  chat path must move behind the ABI — this is the single most important open ABI question
  for E11/E01.
- Streaming output is pull-based: the CLI loops decode-step until a finish flag. No
  callback registration is assumed (E06 owns generation callbacks; if a callback model
  lands, the CLI is a trivial adaptation).

The CLI compiles warning-free against the wave-1 header but is not linked or run
end-to-end — that requires the runtime lanes.

## 4. What E11 provides to everyone

| Artifact | Consumer |
|---|---|
| `text/tokenizer.hpp` — `make_tokenizer(TokenizerMetadata)` | anyone who needs encode/decode (runtime detokenization, CLI, tools) |
| `text/jinja.hpp` — `JinjaTemplate`, `RenderedPrompt` segments | serving, tools, tests |
| `text/chat.hpp` — `render_chat`, `InklingOutputParser`, `parse_inkling_call` | serving, runtime output handling |
| `serve/openai_chat.hpp` — request parse + response builders | the HTTP transport lane/app |
| `serve/chat_session.hpp` — `ChatSession` | the runtime generation loop |
| `tests/text/fixtures/inkling_vocab.json` | any lane needing the real vocab without the GGUF |
| `tests/text/fixtures/inkling_template.jinja` | any lane needing the real template |

Everything is host-only C++20, no external dependencies, no global state, no threads.

## 5. Non-goals other lanes should not re-implement

- Detokenization or UTF-8 repair logic in the runtime — use the session/tokenizer.
- Control-token handling in the sampler or runtime output path — the session parser owns it.
- Chat-template rendering in the transport — the session owns it.
