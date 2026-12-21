# dashi status — current

Last updated: 2026-12-21 (feat/blocks: training blocks + gates; v0 scaffold before that)

## Verified state

- **dashi-kernel-api**: `Optimizer`, `GradientCombine`, `TrainableLayer`,
  `VerifiedOptimizer` contracts (traits only, zero impls — the tempura
  kernel-api discipline).
- **dashi-kernels**: f32 matmul + RMSNorm, forward + hand-written backward,
  fixed loop orders (the order-faithful spec). Gates: identity/known-product
  unit tests; FD proptests (f64 central differences validate the FORMULA at
  1e-6, the f32 kernel sits in the f32 band vs the f64 analytic gradient).
- **dashi-kernels blocks** (feat/blocks, 2026-12-21): `Linear`
  (`TrainableLayer`, free `linear_forward`/`linear_backward` kernels; the
  trait methods return `KernelError::Shape`, the free kernels assert;
  `linear_forward` pinned bit-exact against matmul's b-as-column),
  `RmsNormBlock` (trait wrapper over the rmsnorm free kernels, bit-exact
  vs them, FD proptest through the trait), token `embedding` (scatter-add
  backward with ascending-position accumulation as the spec — the order is
  observable in f32 when positions share a token, unit-pinned with the
  1e20/−1e20/1.0 triple), SiLU-GLU (σ and silu each defined ONCE, shared
  by forward and backward), and softmax cross-entropy (stable, forward and
  backward share the same m/s op sequence). Every backward carries the
  two-sided FD proptest; 4 new staged Kani harnesses (embedding bwd
  T=4/vocab=8/d=3, softmax_ce bwd n=8, silu_glu bwd n=8, linear bwd
  m=3/k=4). `dashi-kernel-api` re-added as a real dependency.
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

- Kani run of the 8 staged harnesses (matmul fwd/bwd, rmsnorm, adamw +
  feat/blocks: embedding bwd, softmax_ce bwd, silu_glu bwd, linear bwd) —
  written, NOT yet run (laptop Kani ban; fishtank/GB10 capped window).
- `TrainableLayer` impls for the remaining blocks + first model assembly
  (tiny transformer). LANDED in feat/blocks: Linear, RmsNormBlock, and the
  embedding / SiLU-GLU / softmax-CE free kernels (each fwd+bwd+gates).
  Still open: the attention block (fwd+bwd+FD gates) and wiring the blocks
  into a trainable model with a loss and an optimizer loop.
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
