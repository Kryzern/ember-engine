# Known issues

- **No-drafter mode fails on long prompts.** Without `--draft`, chat requests whose prompt spans several prefill chunks
  return HTTP 500 (`batched-prefill: embedding rows: invalid argument`). Short prompts work. `ember.bat` therefore
  requires the drafter file. Seen 2026-12-01 on builds from both before and after the chunk-width change.
