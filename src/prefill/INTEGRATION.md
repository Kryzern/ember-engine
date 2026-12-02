# Prefill lane integration needs (E16 -> other lanes)

Everything the prefill lane consumes from or requires of other lanes, with the exact contract.
Nothing here edits other lanes' files; items marked **[request]** are cross-lane needs.

**E49 implementation note:** the production serving integration now satisfies the handoff
through the serving-owned snapshot rather than the future tape compiler: `deviceexec` exports
borrowed weight/state views, and `batched_engine` writes the same KV/convolution/fill/token
cells decode consumes. The zero-copy contract is documented in `batched_prefill.hpp` and
`src/serving/exec_snapshot/PROVENANCE.md`. The older tape-runtime requests below remain useful
for the future unified executor but are no longer blockers for production serving.

## From E04 (state/KV/scan)

1. **Ring geometry confirmation**: prefill arithmetic assumes `ring_capacity >= window +
   max_verify_rows - 1` for verify-inline writes and `>= window` for deferred prefill writeback.
   Production 1040 satisfies both with W=16. If E04 ever changes capacity, `Geometry` must be
   updated — `check_geometry` fails closed otherwise.
2. **Bias-table sink representation** `[request, correctness-critical]`: prefill kernels use the
   RAW relative-bias table plus an explicit sink denominator term (Python reference semantics).
   `src/ops/glue.cpp::attention_bias_table` subtracts the sink, which is the alternative
   consistent representation. One representation must be chosen engine-wide and golden-vector
   tested before any numeric comparison of prefill vs decode. If the engine standardizes on the
   sink-subtracted table, prefill converts once at load; the scan math never sees both.
3. **Staging format = ring format**: prefill writes staging rows in the exact ring storage
   format (wave 1: f16 K/V rows, 4096 B per position across 8 kv heads). If E04 quantizes SWA
   rings later, the prefill staging encoder switches to the same codec — the two-source scan
   structure is codec-independent.
4. **Fill-scalar contract**: prefill's per-chunk commit must update the same device-resident
   fill scalar decode graphs read, so decode-entry invariants (H1-H5 in `state_handoff.h`) hold
   at handoff without a graph rebuild. `[request]` the tape compiler exposes the fill scalar
   slot to prefill commit nodes.

## From E06 (tape/runtime)

5. **Chunk rows are tape-compile-time constants**: chunk width 512 is baked into tape node
   shapes; the memory plan's workspace phase `prefill_chunk` is a function of it
   (`memory_plan.h::estimate_workspace`). Changing chunk width retunes the tape + plan, never
   the kernels' correctness arithmetic (row-count parameterized).
6. **Loop-pass purity invariant**: tape nodes must pass absolute positions to all state kernels.
   Pass-1/2 residual resets are activation-only; no pass-local position offset may reach a
   conv/ring/arena kernel. Enforced structurally (the arithmetic has no pass parameter) but the
   tape compiler must not introduce one.
7. **Workspace arena sizing** `[request]`: replace the 256 MiB placeholder with
   `estimate_workspace(WorkspaceInputs{.chunk = tape_chunk})`. At chunk 512, f32 activations:
   the estimate is dominated by residual streams (6 x 512 x 2304 x 4B = 28.3 MiB) + projections
   (~9.5 MiB) + KV staging (2 MiB) + expert scratch + logits — order 60-80 MiB, comfortably
   under 256 MiB (host test `test_workspace_estimate` asserts this). The placeholder can shrink.
8. **Per-visit arena reuse**: prefill workspace lifetimes are per-visit with peak = max over
   identical visits; the planner must take the maximum, never the sum across 48 visits.

## From E05 (memory planner)

9. **Snapshot budget category** `[request]`: device prefix snapshots need a planner category
   sized by `device_snapshot_budget_bytes(sizing, slots, alignment)`. Zero slots = zero bytes =
   valid configuration (disk-only reuse). `Plan.host_spill_bytes` must remain 0 — this lane adds
   no host memory mechanism of any kind.
10. **Conv ring memory honesty**: conv state is `conv_slots x 6656 x 4B x 48 visits` = 38.9 MiB
    fp32 at 32 slots. The 32 slots are the verify margin (need >= W+depth-1 = 19), not the
    conv's 3 taps. If memory pressure matters, 19-20 slots is exactness-equivalent for W=16 —
    `check_geometry` enforces the floor.

## From E10 (verify/speculation)

11. **No repair writes**: prefill/verify interaction is exactly the slot-overwrite discipline in
    DESIGN.md section 5 — rejected verify rows are overwritten by the next round, never zeroed.
    E10's deferred-publication scheme already satisfies this; the host test
    `test_verify_interactions` pins the arithmetic. If W ever exceeds 16, `Geometry` +
    capacities must be re-derived (fail-closed).

## From E12 (build)

12. `kernels/prefill/*.cu` compile with `compile.bat` (vcvars64 + nvcc `-arch=sm_120a -std=c++20
    -O3`). All three objects build clean today. `[request]` add `kernels/prefill` to the engine
    build when the runtime lane lands the tape integration.

## Verified in this lane (host tests, no GPU)

- chunk tiling exactness incl. fill0-offset continuation and tails; SWA scan-split vs brute
  force exhaustive; ring span decomposition exhaustive over small capacities; conv lag
  resolution vs reference semantics exhaustive; writeback eviction safety swept to 200K
  positions at production geometry; byte-level chunked-vs-sequential state equivalence across
  geometries and chunk sizes (24.7M checks total, 0 failures); verify-round slot discipline;
  loop-pass independence; full-KV per-visit addressing; prefix hash chain/manifest arithmetic;
  workspace estimate bounds.
