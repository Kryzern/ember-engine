# exec_snapshot provenance

Byte-exact copy (`git show HEAD:<path>`) of the committed emberlib deviceexec dependency tree
at commit `7b93e94` (HEAD of the integration branch as of E46, 2026-11-27 overnight) — this
includes the E38 exact optimization round validated at **129.34 tok/s median** with 34/34
bitwise logits-FNV parity against docs/deviceexec/e30-e31-baseline.log
(`fleet2/reports/E38-exact-gap.md`; validation logs `docs/deviceexec/e30-e38final{1,2}.log`,
`e30-e38snap1.log`).

History: E42 originally snapshotted commit `44e54ea` (E36 consolidation, 123.56 tok/s). E46
re-snapshotted after verifying that the only dependency-tree change since `44e54ea` is commit
`dfc65ec` ("deviceexec: exact q8 layout and serial-chain fusion" — the bitwise-clean E38 work,
three files: `device_exec.cu`, `device_kernels.cu`, `device_kernels.cuh`). All other files in
the dependency tree are byte-identical to `44e54ea`. The rejected exact-v2 experiment (E43)
lives in `src/deviceexec-v2/` and is NOT part of this snapshot.

Copied because the live src/deviceexec tree is concurrently edited by other overnight lanes
and the serving lane needs a frozen, known-good executor library. Mirrored layout preserves
the relative include resolution of the original tree:

  src/deviceexec/*        — the E26/E36/E38 device executor (gpu_engine) and its kernels
  src/model/*             — GGUF parser + Inkling2 logical extraction (host)
  src/formats/gguf/*      — quant format tables/types referenced by device decode headers
  kernels/glue/*          — E13 glue CUDA kernels
  kernels/gguf/*          — E15 GGUF-native GEMV kernels
  kernels/gemv2/*         — E32 planar grouped MoE kernels + repack helper

E46 serving-path modifications (all additive/opt-in; the validated default `step()` path is
preserved verbatim — see git diff within the snapshot for exact contents):

  src/deviceexec/device_exec.cu/.hpp  — production fast-path step variants, pinned readback,
     pipelined batch prefill, and a second tail-less prefill CUDA graph. Numerics-relevant
     device code is UNTOUCHED: every kernel and the state-mutating launch sequence are
     byte-identical to the validated executor. Differences are (a) host-side
     synchronization/readback policy, (b) in-stream 4-byte device-to-device feed copies
     (cudaMemcpyAsync, transport not arithmetic) enqueued before each pipelined prefill step,
     and (c) the tail-less prefill graph, which omits the output-head matvec + logit shaping +
     argmax for prefill positions whose outputs are unobserved — dead-code elimination with a
     bitwise-identical state trajectory (validated by fast-vs-validation token-stream identity
     plus the unchanged 34/34 logits-FNV gate; see fleet2/reports/E46-serving-optimization.md).

E49 currency update: the snapshot's numerics-relevant executor files were three-way merged
with the frozen E48 deviceexec state from commit `30a489e` (`src/deviceexec/device_exec.cu`,
`device_kernels.cu`, `device_kernels.cuh`; no other dependency-tree files changed in that
commit). The merge base was the upstream deviceexec state at serving commit `2f65d7a`; the
serving-side branch of the merge was the E46 fast-path snapshot. The merge had no textual
conflicts. E48 content now present includes the pipelined q8 dense GEMV load structure,
pass-start batched loop-message mixing, fused weighted-expert-sum/convolution/residual,
fused controller RMS+quantize, and the IQ4_NL grid default. E46 content retained includes
`step_fast`, `step_feedback`, pipelined serial prefill, and the tail-less prefill graph.

E49 additive serving-integration surface in the snapshot (host metadata/bookkeeping only;
no kernel body or state-transition sequence change):

  weight_table_view / state_view export — borrowed pointers that let the E47 batched
     prefill executor share the single decode-owned weight arena, KV/convolution state,
     device position cell, and token cell. No second 13.4 GB weight copy exists.
  position() / adopt_external_position() — host mirror synchronization after a batched
     prefill advances the shared device position. These methods perform no device arithmetic.
  state_checksums_host() — validation-only final conv/KV/logits/token readback used by E49's
     serial-vs-batched state equality harness. It is never enabled or invoked by production
     measurement runs unless `--prefill-state-check` is explicitly requested.

Build: see apps/ember-serve/build_serve.cmd. Compile flags match tests/deviceexec/build_gpu.cmd
exactly (sm_120a, -O2, no fast math).
