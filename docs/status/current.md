# dashi status — current

Last updated: 2026-12-22 (feat/grok: the grokking pilot — first science
experiment, two recorded arms; feat/model before that)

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
- **dashi-model** (feat/model, 2026-12-21): the first end-to-end model.
  `ParamStore` — ALL parameters in one flat `Vec<f32>` behind an ordered
  named manifest; init is a pure function of (specs, seed): manifest order,
  storage order, uniform ±1/√fan_in from one SplitMix64 stream (fan_in
  documented per weight type: linear weights use their input width, RMSNorm
  gains use 1, the embedding uses the GPT-2 0.02 constant). `TinyModel` —
  pre-norm decoder-only LM over the gated kernels (attention/linear/
  rmsnorm/silu-glu/softmax-ce — zero new kernel math), with the
  order-faithful composition choices FIXED and documented: residual add
  `resid + block_out` (residual first), residual split `d_out + d_sublayer`
  (residual path first), q/k/v → `(d_q+d_k)+d_v`, gate before up, per-
  position gradient accumulation ascending, loss = mean over positions
  ascending (divided once). Backward reuses forward intermediates via an
  internal ForwardCache (cache, not recompute — the adjoint consumes
  exactly the forward's values); `loss_and_backward` runs ONE forward per
  training step. `train_step` composes through `dp_step` + AdamW directly
  on the flat vectors; `train` returns the per-step loss chronology.
  GATES: training smoke (vocab16/d32/h2/l2/f64, repeating 16-token
  pattern, 100 AdamW steps, lr 1e-2): 2.7928822 → 0.001611626 (< 0.6×
  bar cleared ~1700×); FULL-run bit-determinism: two runs from the same
  seed agree in `to_bits()` at EVERY step for losses AND params;
  end-to-end FD wiring check (13 probes across every block type, f32
  central differences h=1e-2): worst relative error 0.00175 inside the
  pinned 5e-2-rel + 5e-4-abs band; manifest roundtrip + init determinism
  unit tests. 2 staged Kani harnesses (symbolic-manifest view_at/
  view_mut_at slicing + name-lookup path) — written, NOT run (laptop Kani
  ban).
- **dashi-exp** (feat/grok, 2026-12-22): the first science experiment —
  grokking on modular arithmetic (Power et al. 2022 class). `grokking.rs`:
  the deterministic dataset (all `(a,b) ∈ [0,97)²`, label `(a+b) mod 97`,
  4-token sequences `[a, b, '=', s]`, vocab 98), the split a pure
  function of `(pair, split_seed)` at train fraction 0.4 (3763 train /
  5646 val, disjoint+complete unit-gated), batches a pure function of
  `(step, batch_seed)` (B=64, SplitMix64 draws, with replacement — the
  draw order is the spec), training = mini-batch gradient accumulation
  (element-ascending adds, `d_loss=1/B`) into ONE `dp_step` +
  `LocalCombine` + AdamW per step, eval every 250 steps on fixed stride
  subsamples (2000 train / 3000 val, response-position CE + argmax),
  CSV chronology + checkpoint stream (LE f32 bits, every 500 steps).
  Gates: 8 unit tests (split partition/purity, batch purity, encoding
  roundtrip, init-at-chance eval, small-task learning + bit-determinism,
  signature analyzer, subsample determinism); binary subcommands
  `smoke` (PASS: 200 steps, mean batch loss 3.80 → 3.06),
  `det-gate` (PASS: 2×500 steps, per-step losses + eval records
  bit-identical, CSV text equal), `run`.
- **PILOT RESULT (honest negative, recorded)**: two arms, 30,000 steps
  each, d128/h4/l2/ff512 (~550k params), lr 1e-3, B=64, capped
  (MemoryMax=4G) and niced, 3.8-4.1 steps/s (~2h wall each). Arm 1
  (wd=1e-2, the spec config): memorization at step 1500 (train acc
  100% by 1750, train loss 0.002), val plateaus at ~41-42% for the
  remaining 28k steps — NO grokking. Arm 2 (wd=0.1, the standard
  remedy): same memorization point, val loss falls monotonically
  4.58 → 2.28 and val acc creeps 41.8% → 45.2% (still climbing at 30k)
  — generalization is HAPPENING but the ≥90% transition is out of
  30k-minibatch-step reach. The canonical signature (train ≥99% while
  val <20%, then val ≥90%) fired in neither arm: val crossed 20-40%
  DURING memorization (inside one 250-step eval interval). The ~42%
  plateau matches the known no-carry partial solution (a+b correct
  only when a+b < 97, ~50% of pairs). Recorded follow-ups (all
  one-flag counterfactual arms): more steps (wd=0.1 arm's val loss was
  still falling), train fraction 0.3, full-batch steps (Power et al.
  train the whole split per step — 30k×64 is only ~510 epochs, low end
  of the reported grokking regime). Artifacts: results/grok-pilot.{csv,log},
  results/grok-wd01.{csv,log} + checkpoint streams (git-ignored, 253 MB).
- **docs site**: Zola + adidoks (theme submodule, same as tempura),
  11 pages / 7 sections of teaching curriculum; `zola build` green locally,
  pages.yml deploys on docs/** pushes.

## Open items (do not assume done)

- Kani run — FIRST FISHTANK ROUND COMPLETE (2026-12-21): the four v0
  harnesses (matmul fwd/bwd, rmsnorm, adamw) VERIFIED 4/4 after two
  harness-pattern fixes (module named `kani` collides with the extern
  crate → renamed `kani_proofs` repo-wide; raw `kani::any::<f32>()`
  yields NaN/Inf bit patterns tripping Kani 0.67's NaN checks →
  per-module `any_bounded_f32()` bounded draws, 1e10 / 80 for exp
  kernels). The kernels' no-panic/no-OOB properties held on the FIRST
  unpatched attempt — every failure was NaN-class, zero OOB. Fixes
  applied to all 12 staged harnesses (kernels 10, opt 1, model 1); peak
  RSS 2.14 GB under the 32G cap; rmsnorm is the expensive one (~49 min
  under full IEEE float modeling). Full 12-harness re-run on fishtank
  PENDING (verifies the blocks/attention/param_store harnesses for the
  first time).
- ~~`TrainableLayer` impls for the remaining blocks + first model assembly
  (tiny transformer).~~ CLOSED across feat/blocks (Linear, RmsNormBlock,
  embedding / SiLU-GLU / softmax-CE free kernels) and feat/model (the
  attention block + the first model: TinyModel with loss, hand-wired
  backward and the training loop, gated).
- ~~First science target: grokking on modular arithmetic at ~1-10M params,
  full trajectory capture, analyzed through tempura's trace machinery.~~
  PILOT LANDED 2026-12-22 (feat/grok, dashi-exp): the rig-side half is
  done (deterministic dataset/training/chronology/checkpoints, all
  gated); the grokking TRANSITION itself was not reached in 30k
  minibatch steps in either arm (see the pilot entry above) — the
  recorded follow-ups are more steps, train_frac 0.3, full-batch steps,
  then tempura-side inspection of the no-carry plateau's checkpoints.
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

## Environment notes

- tempura main's aarch64 port IS merged (33875ca) — tempura's AGENTS.md line
  claiming otherwise is STALE; dashi depends on tp-ring only, which builds
  everywhere by design (engine-independent).
- All three GB10s are available for dashi work per the owner (2026-12-21);
  observe the single-instance + memory-check rules, and the tempura repo's
  own constraints when its jobs are running.
