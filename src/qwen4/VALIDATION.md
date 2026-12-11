# Qwen4 runtime validation

Use a CUDA 13.4 x64 developer command prompt in `src\qwen4` on an `sm_120a` GPU.
Set `MODEL` to the King directory with `mtp6.safetensors`, and `EVAL` to the
existing `tools\qwen4_mix\eval` directory. The teacher data and model are not
part of this repository. Run one GPU executable at a time.

```bat
call build_worker.cmd
set FLAGS=-std=c++20 -O3 --use_fast_math -Xcompiler /EHsc,/Zc:preprocessor -gencode arch=compute_120a,code=sm_120a
nvcc %FLAGS% qwen4_checks.cu -o build\qwen4_checks.exe
nvcc %FLAGS% qwen4_parity.cu -o build\qwen4_parity.exe
nvcc %FLAGS% qwen4_verify_score.cu -o build\qwen4_verify_score.exe
build\qwen4_checks.exe "%EVAL%\teacher605_multi24k.bin"
python -c "import json,sys; [print(*r['ids']) for r in map(json.loads,sys.stdin)]" < "%EVAL%\kl_multidomain.jsonl" | build\qwen4_parity.exe "%MODEL%"
python -c "import json,sys; [print(r['score_from'],*r['ids']) for r in map(json.loads,sys.stdin)]" < "%EVAL%\kl_multidomain.jsonl" | build\qwen4_verify_score.exe "%MODEL%" "%EVAL%\teacher605_multi24k.bin"
```

- `qwen4_checks` needs no weights. It checks full-vocabulary top-32 against CPU
  partial sort (including ties, colliding high logits and the last tile),
  penalties, expert routing, exact sparse selection, staged vs linear attention,
  partial prompt rows and one/two-row GDN rollback. Its optional teacher replay
  reconstructs only the 32 saved entries per row, not all original logits.
- `qwen4_parity` repeats input tokens as a long document. At each checkpoint it
  changes later drafts, compares earlier logits and compares two committed rows
  with two separate one-row commits of the same verification graph. It checks
  GDN, convolution, PLE and hidden arrays. The independent single-token graph
  uses different arithmetic; the test reports, not asserts, its logit differences.
- `qwen4_verify_score` teacher-forces the batched target. It compares the old
  block-max filter and the new GPU selector on **the same** King logits against
  the 6.05-bpw teacher, after applying T=1, k=20, p=0.95 without penalties.
  Total variation is half the sum of absolute probability differences. This is
  not the serial `SCORE` KL metric or a generated-answer evaluation.

The worker chooses its KV layout once before graph capture. The startup message
reports either linear device KV or a 65,536-token device ring plus mapped host
archive. Set `EMBER_QWEN4_MAPPED_KV=1` before starting the worker to request
the ring explicitly. Both use the same Q4 data. The embedding and PLE tables
still use host memory. Independent sparse verification can cost more PCIe reads
than the previous shared selection when the ring wraps.

The fast sampling path handles `1 <= top_k <= 32`. Wider or unbounded requests
use full-vocabulary CPU ranking instead of silently limiting sampling to 32.
For comparable latency use the same top-k, prompt, requested generation length
and cache policy, and record which KV layout was actually selected.
