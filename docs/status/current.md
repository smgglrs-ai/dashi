# dashi status — current

Last updated: 2026-12-21 (v0 scaffold, first commit)

## Verified state

- **dashi-kernel-api**: `Optimizer`, `GradientCombine`, `TrainableLayer`,
  `VerifiedOptimizer` contracts (traits only, zero impls — the tempura
  kernel-api discipline).
- **dashi-kernels**: f32 matmul + RMSNorm, forward + hand-written backward,
  fixed loop orders (the order-faithful spec). Gates: identity/known-product
  unit tests; FD proptests (f64 central differences validate the FORMULA at
  1e-6, the f32 kernel sits in the f32 band vs the f64 analytic gradient).
- **dashi-opt**: AdamW — bias correction, decoupled weight decay, ascending
  element loop. Gates: first-step bias-correction identity, bit-determinism
  across repeated runs (to_bits), shape errors not panics.
- **dashi-data**: SplitMix64 (known-vector pinned) + hash-based doc-rank
  sharding. Gates: partition for every world layout × seed, corpus-order
  preservation, world=1 owns everything.
- **dashi-train**: `dp_step` (combine → optimize) + `RingCombine` bridging
  tp-ring. Gate (in-process MemWorld, worlds 2 and 3): every rank's combined
  grads BIT-EQUAL to `ring_reference`; params bit-identical across ranks;
  params bit-equal to a local AdamW run on the reference gradients.
- **docs site**: Zola + adidoks (theme submodule, same as tempura),
  9 pages / 7 sections of teaching curriculum; `zola build` green locally,
  pages.yml deploys on docs/** pushes.

## Open items (do not assume done)

- Kani run of the 4 staged harnesses (matmul fwd/bwd, rmsnorm, adamw) —
  written, NOT yet run (laptop Kani ban; fishtank/GB10 capped window).
- `TrainableLayer` impls (Linear, RMSNorm block) + first model assembly
  (tiny transformer: embedding, attention, GLU FFN, softmax-CE — each block
  forward+backward+gates).
- Corpus pipeline beyond sharding: tokenized docs → deterministic batches,
  per-token loss chronology, dense checkpoint schedule.
- TLA+ model of the DP step protocol (conservation: each gradient batch
  combined and applied exactly once per step; no double-apply; the
  tempura KvTransfer pattern).
- Verus modules (optimizer invariants, shape algebra) + drift detection,
  mirroring tempura's verus-verified/ discipline.
- GPU path on the GB10s: cutile JIT probe on sm_121 FIRST (tempura's
  hand-written sm_120a PTX must not be assumed to load on sm_121); then
  forward GEMMs via cutile, backward via hand-written kernels.
- Cross-node DP: tp-ring `nixl` feature arm (NIXL 1.5.2 + UCX verbs stack at
  ~/.local/{nixl152,ucx123ib} on 9b99/a772) and/or the pure-Rust uverbs
  transport (tempura: 11.95 GB/s proven) — the real 3-node experiment arms.
- First science target: grokking on modular arithmetic at ~1-10M params,
  full trajectory capture, analyzed through tempura's trace machinery.

## Environment notes

- tempura main's aarch64 port IS merged (33875ca) — tempura's AGENTS.md line
  claiming otherwise is STALE; dashi depends on tp-ring only, which builds
  everywhere by design (engine-independent).
- All three GB10s are available for dashi work per the owner (2026-12-21);
  observe the single-instance + memory-check rules, and the tempura repo's
  own constraints when its jobs are running.
