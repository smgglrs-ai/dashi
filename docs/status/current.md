# dashi status — current

Last updated: 2026-12-22 (feat/verus2: Verus round 2 — the backward-pass
shape algebra + view_by_name closed unbounded, 139 proofs total;
feat/grok2: grokking round 2 — THE TRANSITION
FIRED at 42.5k steps in the 60k-step arm; feat/grok: the grokking pilot
— first science experiment, two recorded arms; feat/corpus:
experiment-capture layer; feat/tla: DpStep TLA+ model, safety + liveness
TLC-clean at N=2/3 with non-vacuity gates)

## Verified state

- **Verus layer** (feat/verus 2026-12-22; **round 2 = feat/verus2**):
  `verus-verified/` — the unbounded deductive tier, mirroring tempura's
  discipline (standalone crate, own rust-toolchain 1.96.0, NOT a
  workspace member). 6 modules, **139 proof obligations, all verified**
  (`scripts/run-verus.sh`, ~9 s on the laptop, capped under systemd-run
  MemoryMax=16G — VERUS IS LAPTOP-LEGAL, the Kani/cbmc ban does not
  apply; round 1 = 76, round 2 adds 63, zero round-1 specs weakened):
  - `splitmix64.rs` (41 proofs): `next_u64` totality/determinism (the
    spec IS the golden-gamma add + mix); `doc_rank < world` for every
    world ≥ 1 + the world==1 case; THE PARTITION PROPERTY (shard
    membership pins the rank — exactly one owner per doc); and the
    STRETCH CLOSED: **mix is a BIJECTION on u64** — each stage inverted
    explicitly (xor-shift inverses via bit_vector, multiply inverses via
    the precomputed modular inverses 0x96DE1B173F119089 /
    0x319642B2D24D8EC3 + nonlinear_arith), round-trip proven BOTH
    directions, injectivity/surjectivity as corollaries.
  - `batcher.rs` (10): `window_start < m` for EVERY u64 call index
    (Kani stops at i<32 — now unbounded); the `wrapping_mul` in the wrap
    provably never wraps under the 2^32-token corpus bound (the exact
    Rust expression equals the mathematical modular form); batch_at
    slice bounds + input/target alignment for every index; epoch
    periodicity (needed vstd's fundamental div/mod lemma — Verus's `%`
    encoding does not know mod-of-mod or (x+m)%m==x%m on its own).
  - `adamw.rs` (10): well_formed preserved across `step` for every
    param_count (induction over the element loop), step_count +1 per
    accepted step composing to +n, element-loop indices in bounds, shape
    mismatch leaves the state bit-identical. The float update is OPAQUE
    (arbitrary() writes, buffers as Seq<u32> bit patterns) — proptest
    tier. Honest note: the source's `step_count += 1` panics at
    u64::MAX in debug; proofs carry step_count < MAX.
  - `param_store.rs` (15): from_specs manifest bounds by induction
    (offset + len ≤ total for every entry), manifest len == spec count,
    data len == sum of lens, last entry ends exactly at data.len(),
    CONTIGUITY for every spec list (the source test's property,
    promoted to a theorem), view_at/view_mut_at bounds for every
    manifest index. The manifest is modeled as Seq::new over a
    recursive `entry_at` accessor (NOT push/add — the sequence axioms
    fight back; the Seq::new form needs no axiom chaining).
  - **`backward_shapes.rs` (50, round 2 — round 1's recorded gap
    CLOSED)**: the backward-pass SHAPE ALGEBRA for every dashi-kernels
    kernel, FOR ALL SHAPES (not Kani's fixed instances): bounds of
    every index expression in forward+backward (matmul a/b/out/d_a/d_b,
    linear, embedding's scatter `ids[t]*d+e < vocab*d` given
    `ids[t] < vocab` incl. the u32-cast note, rmsnorm, softmax_ce,
    silu_glu); COVERAGE (the row-major map (i,l) ↦ i*k+l is SURJECTIVE
    onto the extent — every adjoint element written, div/mod
    witnesses); INJECTIVITY (no cell written twice — via
    lemma_fundamental_div_mod_converse_div); the extents-determined
    theorems (d_a takes a's [m,k], d_b b's [k,n], d_x the input width,
    d_table vocab*d, dq/dk/dv the [t,d]); and the ATTENTION strided
    core: `attention_extent` models assert_extent, one row-bound lemma
    powers every access, causal j ≤ i < t keeps probs/dp/ds in t slots,
    single-head extent == t*d, multi-head composition (every head's
    extent fits the flat t·H·hd buffer + per-row disjoint slices).
    Lesson recorded in-module: var×var inequalities need explicit
    `by (nonlinear_arith)` asserts (NOT closed by default arithmetic),
    and mul commutativity must be fed to div_mod lemmas whose
    preconditions spell b*c vs the goal's c*b.
  - **`view_by_name.rs` (13, round 2 — the second recorded gap
    CLOSED)**: the name-lookup INDEX arithmetic for ALL manifests
    (Kani's mirror is a fixed 3-entry manifest): present ⇒ index_of
    in-bounds + carries the key + FIRST match (position() semantics);
    keys_distinct (from_specs's duplicate-name assert, modeled) ⇒ the
    returned index is the UNIQUE match; absent ⇒ exactly -1 (the panic
    arm never a stale index); the view_by_name == view_at composition
    in bounds + same bytes; offset_of strictly inside the flat vector
    (needs from_specs's len>0 assert — carried as a documented
    precondition). HONEST GAP: string CONTENT reasoning stays abstract
    (names → ghost keys; the name↔key correspondence is the tier
    boundary, Kani-tested where it bites).
  - DRIFT DETECTION in `scripts/run-verus.sh` (tempura's contract):
    two-directional struct-field check (model field missing from source
    = drift; source INTEGER field missing from model = drift — floats/
    strings/references exempt by tier, documented abstractions on an
    EXPLICIT allowlist: ParamEntry.shape today) + load-bearing
    function-name check (round 2 adds ALL modeled kernels + the lookup
    path + the Linear/NamedStore struct pairs; the Kani-harness INFO
    scan now covers dashi-kernels); FAILS the run before verification
    on any drift (demonstrated round 2: an injected model field AND an
    injected source integer field both → exit 1 naming the struct).
  - Article: docs/content/docs/verification/verus.md (weight 30,
    round-2 sections added).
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
- **dashi-data corpus** (feat/corpus, 2026-12-21): `TokenCorpus` (docs
  concatenated in document order around a fixed separator token into ONE
  flat stream — the separator is a real trained token, part of the
  experiment's identity) + `CorpusBatcher`: sliding windows of `seq_len+1`
  tokens (input = window[..seq_len], targets = window[1..], overlapping by
  seq_len−1 — position t predicts targets[t]; `Batch::tokens()` rebuilds the
  full window the model consumes). Batch `i` is a PURE FUNCTION of
  (corpus, seq_len, stride, i): start = `((i % m) · (stride % m)) % m` over
  m = corpus_len − seq_len windows per epoch — `next()` is just
  "increment + delegate to batch_at", so a run replays from the recorded
  index alone. Errors (empty corpus / seq_len 0 / stride 0 / corpus shorter
  than one window) are `Result`s at the API boundary, never panics. Gates:
  purity in the index, input/target alignment, epoch wrap, stride schedule,
  error paths. 1 staged Kani harness (symbolic call index over fixed small
  dims, integer-only: no-OOB through the wrap + structural alignment
  invariants) — written, NOT run (laptop Kani ban).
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
- **dashi-model capture layer** (feat/corpus, 2026-12-21): the fossil
  record + dense checkpoints. `chronology.rs`: `LossChronology`/
  `StepRecord { step, batch_index, loss, per_position }` — per-step,
  per-position losses, positions ascending. `TinyModel::loss_per_position`
  (length T−1) shares ONE computation path with `loss` (per-position vector,
  then the shared mean-over-positions fold: sum ascending, divide once), so
  the fossil record and the training loss can never drift — the existing
  pinned smoke values (2.7928822 → 0.001611626) are UNCHANGED after the
  refactor, and `loss_per_position_and_backward` is bit-identical to
  `loss_and_backward` (loss + grads, gated). `checkpoint.rs`:
  hand-rolled binary serialization (magic "DSHK", version 1, little-endian;
  config fields, params as raw f32 bits, full chronology) with zero new
  dependencies; `Checkpoint::save/load` + `CheckpointSchedule::every(n)`
  laying out `run-<seed>/step-<n>.dshk` (n = COMPLETED steps; the
  checkpoint holds post-n params + the step-0..n−1 record).
  `train_with_capture`: the existing per-step semantics (forward →
  backward → dp_step, loss measured before the update) over the corpus
  batcher, recording the chronology and saving per schedule; the existing
  `train()` is untouched. GATES: capture-vs-plain-train BIT-IDENTICAL
  losses on a one-window corpus (100 steps, every step's loss bits
  equal); two capture runs from the same seed → bit-identical chronology
  AND byte-identical checkpoint files at every schedule point (30 steps,
  every(10), 3 files compared byte-for-byte); save/load roundtrip
  bit-exact (`to_bits` equality); truncated / bad-magic / bad-version /
  trailing-byte / lying-count files rejected with errors, never panics;
  captured checkpoints reload carrying exactly the run's step-0..n prefix
  record (bit-exact); config mismatches (window > max_seq, empty/short
  corpus) are errors, not panics.
- **tla/ DpStep** (feat/tla, 2026-12-21): the DP training step as a
  TLC-checked state machine (`tla/DpStep.tla`, modeled after tempura's
  KvTransfer.tla). N ranks run per-rank `LocalGrad → ring collective →
  CompleteCombine → ApplyOpt` with fully nondeterministic interleaving
  (including one-step cross-collective skew — a fast rank's step-s+1
  segments buffer until the slow peer applies step s). The ring is
  chunk-level and faithful to tp-ring: `2N-2` steps, reduce-scatter
  add-folds then allgather copy-folds, rank r sends chunk `(r-t) mod N`
  at step t, and the single load-bearing guard "send t requires fold of
  t-1" from which the whole pipeline emerges. Gradients are abstract
  values from a finite set; the combine is an exact per-chunk sum.
  SAFETY (7 invariants incl. conservation, no-early-apply, cross-rank
  agreement, no-gradient-loss, applied-value = exact sum) and LIVENESS
  (`StepCompletes` under weak fairness on the five progress actions)
  are TLC-clean at N=2 (3 steps, grads {0,1}: 179k states) and N=3
  (2 steps grads {1}: 1.9k states; 1 step grads {0,1}: 416k states) —
  TLC2 2026.11.06, ~68 s total under the 4 GiB cap. NON-VACUITY: three
  deliberately broken companions fail exactly as designed — dropping
  the send-dependency guard violates `CombinedBufferFull`; removing
  fairness (with explicit stutter self-loops) violates `StepCompletes`;
  message loss under full fairness stalls mid-collective (liveness
  fails) while ALL safety invariants still hold. Protocol observations
  for the Rust side recorded in tla/README.md: loss ⇒ stall never
  corruption; the completion criterion needs both sent=all and
  folded=all (each alone deadlocks or corrupts); cross-rank skew is
  structurally bounded to one training step; folds need no ordering
  constraint (distinct chunks per step).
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
  Gates: 9 unit tests (split partition/purity, batch purity, encoding
  roundtrip, init-at-chance eval, small-task learning + bit-determinism,
  signature analyzer, subsample determinism, CSV parse roundtrip);
  binary subcommands `smoke` (PASS: 200 steps, mean batch loss 3.80 →
  3.06), `det-gate` (PASS: 2×500 steps, per-step losses + eval records
  bit-identical, CSV text equal; takes the same flags as `run` — re-run
  PASS at both round-2 configs, 2×300 steps each), `run`, and `analyze`
  (re-runs the signature analyzer on a recorded chronology CSV — the
  deadline-truncation path).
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
  only when a+b < 97, ~50% of pairs). Artifacts: results/grok-pilot.{csv,log},
  results/grok-wd01.{csv,log} + checkpoint streams (git-ignored, 253 MB).
- **ROUND 2 RESULT (feat/grok2, 2026-12-22): THE TRANSITION FIRED.**
  The pilot's two recorded follow-ups ran concurrently (same rig,
  MemoryMax=4G, niced, hard wall-clock deadline via systemd-run +
  timeout; det-gate re-verified at both configs first, 2×300 steps
  bit-identical PASS):
  - `grok-tf03` (wd=0.1, train_frac 0.3, 30k steps, 2h17m): NEGATIVE,
    and the plateau moved the WRONG way — memorization earlier (step
    1000, fewer pairs to fit) but val plateaued at ~30-31% (vs 42% at
    frac 0.4), val loss 4.78 → 3.92 only late. Lower train fraction
    does NOT buy the transition at B=64 — it buys a lower plateau
    (both plateaus sit under the ~50% no-carry ceiling; less data →
    an even weaker partial solution).
  - `grok-long` (wd=0.1, train_frac 0.4, 60k steps, 4h17m, completed
    under the deadline): **GROKKING** — train 100% since step 1750,
    val parked at 41-48% for 28k steps (val loss falling 3.93 → 2.13
    throughout), then the S-curve: 52% at 37.5k → 69% at 40k →
    **90.3% at 42,500** → 99% by 44k → 100% at run's end (val loss
    2.18 → 0.004 through the window). Its first 30k steps are
    BIT-IDENTICAL to the recorded grok-wd01 (verified by diff — a
    free cross-run determinism check on the real config, separate
    process, concurrent with another arm).
  - The analyzer's STRICT signature (memorization while val <20%)
    still reads "not observed" — val crossed 39% during memorization,
    inside one 250-step eval interval — but the substance of grokking
    (abrupt late generalization on a flat train loss) is now a
    recorded, bit-replayable fact: generalization step 42,500.
  - Lever verdict: MORE STEPS is the transition lever for wd=0.1 (the
    pilot's 30k horizon was ~12,500 steps short); LOWER TRAIN FRACTION
    is refuted at this batch size/budget. Weight decay load-bearing:
    arm 1's (wd=0.01) val loss was RISING for its last 25k steps —
    parked, not "transition, later".
  - Artifacts: results/grok-tf03.{csv,log}, results/grok-long.{csv,log}
    + checkpoint streams (git-ignored); the 37.5k-45k transition-window
    checkpoints (every 500 steps) are the recorded fossil record for
    tempura-side circuit inspection.
  - Recorded next follow-ups: the batch regime (the one structural
    difference left vs Power et al.: full-batch steps — at the measured
    ~256 pairs/s, ~15 s/step at frac 0.4, so the honest laptop version
    is a smaller-p full-batch dataset or a batch-size sweep 64 → 512 →
    full at fixed wall-clock, watching the transition step move); a wd
    sweep to bracket the lever; transition-window checkpoint inspection
    through tempura.
- **docs site**: Zola + adidoks (theme submodule, same as tempura),
  11 pages / 7 sections of teaching curriculum; `zola build` green locally,
  pages.yml deploys on docs/** pushes.

## Open items (do not assume done)

- Kani — **COMPLETE AND CROSS-ARCH (2026-12-22): 13/13 staged harnesses
  PASS on x86_64 (fishtank) AND aarch64 (gx10-a772), same-toolchain
  (Kani 0.68.0 / CBMC 6.11.0 / compiled-in CaDiCaL 3.0.0), EXACT
  check-count parity on every row (e.g. 413/449/819/757/751 checks,
  always 7 unreachable) — identical goto-program structure and verdicts
  across architectures. The full aarch64 sweep: ~33 min wall, serialized,
  peak RSS 2.6 GB vs the 32G cap, node memory never below 78 Gi free. One
  apparent divergence resolved as 0.67-era instrumentation drift, not an
  arch difference: the old x86 multi_head record (777/8) was 0.67-era;
  the 0.68 control on BOTH arches reads 751/7 — all 13 x86 results are
  now 0.68-on-record (multi_head under 0.68/CaDiCaL: 455 s vs 5195 s
  under 0.67/MiniSAT — the recorded 11x solver effect). Zero failures,
  zero OOB, zero NaN counterexamples on either arch — consistent with
  the entire round history: every failure ever observed was the CBMC
  expf-model subrange limit at over-canonical bounds, never a kernel
  bug. GB10 runbook (bundle-sync incl. the SIBLING FULL tempura
  requirement, isolated installs, cgroup memory.peak) in AGENTS.md.
  Logs: a772 ~/dashi-kani-logs-gb10/, fishtank ~/dashi-kani-logs/
  (x86068-*).
- ~~`TrainableLayer` impls for the remaining blocks + first model assembly
  (tiny transformer).~~ CLOSED across feat/blocks (Linear, RmsNormBlock,
  embedding / SiLU-GLU / softmax-CE free kernels) and feat/model (the
  attention block + the first model: TinyModel with loss, hand-wired
  backward and the training loop, gated).
- ~~Corpus pipeline beyond sharding: tokenized docs → deterministic batches,
  per-token loss chronology, dense checkpoint schedule.~~ CLOSED on
  feat/corpus (2026-12-21): `TokenCorpus`/`CorpusBatcher` (dashi-data) +
  `LossChronology`/`StepRecord`, `TinyModel::loss_per_position`, `DSHK`
  checkpoints with `CheckpointSchedule`, and `train_with_capture` — all
  gated, see the Verified state entries.
- ~~First science target: grokking on modular arithmetic at ~1-10M params,
  full trajectory capture, analyzed through tempura's trace machinery.~~
  PILOT LANDED 2026-12-22 (feat/grok, dashi-exp); ROUND 2 LANDED
  2026-12-22 (feat/grok2): the grokking TRANSITION IS RECORDED —
  generalization step 42,500 in the 60k-step wd=0.1 arm (val 41-48%
  plateau → 90% at 42.5k → 100% at 60k, train 100% throughout; first
  30k bit-identical to the pilot arm). The frac-0.3 arm is a recorded
  negative (plateau moved DOWN to ~31%). Remaining recorded
  follow-ups: the batch regime (full-batch or smaller-p), a wd sweep,
  and tempura-side inspection of the transition-window checkpoints
  (see the ROUND 2 RESULT entry above).
- ~~TLA+ model of the DP step protocol (conservation: each gradient batch
  combined and applied exactly once per step; no double-apply; the
  tempura KvTransfer pattern).~~ CLOSED on feat/tla (2026-12-21):
  `DpStep.tla` — safety + liveness TLC-clean at N=2/3, non-vacuity via
  three broken companions; see the Verified state entry.
- ~~Verus modules (optimizer invariants, shape algebra) + drift detection,
  mirroring tempura's verus-verified/ discipline.~~ CLOSED on feat/verus
  (2026-12-22) — see the Verified state entry. The round-1 recorded
  follow-up — the backward-pass shape algebra (matmul/attention adjoint
  extents) + view_by_name — CLOSED on feat/verus2 (2026-12-22):
  `backward_shapes.rs` (50 proofs) + `view_by_name.rs` (13), 139 total,
  all verified; see the Verified state entry.
- GPU path on the GB10s: **cutile JIT probe COMPLETE — GO (2026-12-22,
  gx10-a772, all isolated)**. Evidence chain: nvcc 13.5 sm_121 device smoke
  PASS (GB10 reports sm=12.1; tileiras ships in the toolkit); cold-cache
  cutile JIT compile+launch PASS (`fused_mul_add` compiled via tileiras
  for the local device, checksum verified, 1.97 s); corroborating
  production evidence — tempura's tp-gpu2/ROUND-33 effort ALREADY
  compiles cutile for sm_121 on a772 (27 CUTILECUBIN entries, same
  morning). Contrast refined: `sm_120a`-suffixed PTX is REJECTED on
  sm_121 (as predicted), but tempura's plain `.target sm_120` PTX
  (q4k/q6k GEMV, mma128, mmq, streamk — the majority) LOADS and
  EXECUTES via driver JIT — a compatibility path only: trivial-data
  proof, no numeric validation, nothing tuned for GB10. Avoid the
  oxide-gemv/rustc-codegen-cuda backend (not probed, heavyweight).
  NEXT (recorded, greenfield): the training path needs backward passes
  in the cutile DSL (fwd+bwd kernels compile-at-runtime for sm_121 —
  proven), plus gradient accumulation and optimizer plumbing;
  sm_121-vs-5090 throughput unmeasured. Probe artifacts: ~/cutile-probe
  on a772 (pruned to source-only ~236 KB per the storage budget — the
  cutile-smoke seed crate, nvcc smoke, and the 5 PTX variants kept). NOTE: tempura's AGENTS.md still carries
  two stale claims the probe tripped over — "origin/main does not build
  on aarch64" (the port IS merged, 33875ca) and an unnuanced sm_120a
  warning; its owner session should refresh them.
- Cross-node DP: tp-ring `nixl` feature arm (NIXL 1.5.2 + UCX verbs stack at
  ~/.local/{nixl152,ucx123ib} on 9b99/a772) and/or the pure-Rust uverbs
  transport (tempura: 11.95 GB/s proven) — the real 3-node experiment arms.
- **Provable capacity planner (backlog, 2026-12-22)**: config in →
  (a) a VERIFIED cost envelope — per-step FLOPs, peak-memory bounds and
  collective byte volumes proven (Kani/Verus) against the actual op
  sequence, not estimated (building blocks landed: the Verus round-2
  shape algebra determines backward buffer extents; tp-ring's
  2(N−1)/N×params byte theorem; fixed-shape batches make per-step cost
  workload-exact); (b) calibrated wall-time — per-BOM efficiency factors
  from a bench suite (tempura's bench discipline is the template), error
  bars from systems variance only; (c) cached steps-to-target from the
  deterministic experiment archive — Layer-3 facts are exact-per-config,
  reusable forever, never re-measured. Turns the verification stack into
  an operational deliverable (fleet packing with provable memory
  envelopes, replay-based infra regression gates, retry economics).
  Depends on the item below.
- **DSHK v2 + the branch primitive (backlog, 2026-12-22)**: the checkpoint
  format stores params + config + chronology but NOT AdamW moments
  (m/v) and step_count — a checkpoint reconstructs the model exactly
  but cannot RESUME training bit-identically. v2 design: (a) moments
  stored at SPARSE resume-grade checkpoints (e.g. every 5k steps;
  dense inspection checkpoints stay model-only — exact bits, never f16
  or lossy, or resume silently becomes a new trajectory); (b) the
  chronology moves to an append-only SIDECAR log per run (the current
  format stores growing prefixes — O(K²) duplication, ~144 MB of the
  grok-long stream) with checkpoints holding range references; with
  both, v2 lands ~20% SMALLER than v1's stream while adding resume.
  The branch primitive builds on it: within one run determinism makes
  the trajectory a LINE (no possibility tree); across runs a DAG
  emerges — identity edges (re-runs are bit-identical, dedup for free
  under content addressing), step-1 branches (today's arms: wd/tf/batch
  deltas act on the first update), and step-N branches (the scientific
  instrument: "branch from checkpoint X, change one variable" — e.g.
  from the grok-long step-37.5k pre-transition fossil). Branch =
  (parent checkpoint, config delta, branch step), provenance carried in
  every artifact; prefix-sharing dedup only pays once step-N
  ablations exist. Needed for the capacity planner's retry economics,
  long arms on preemptible hosts, and the transition-branching
  experiments the inspection round will motivate.
  REFINEMENT (2026-12-22, git-for-trajectories design): content-addressed
  CHUNKS (hash-named; re-runs dedup free — verified by the grok-wd01/
  grok-long prefix identity; corrupted chunks fail their own hash —
  the record self-verifies); the RECIPE LEDGER (parent hash, config,
  seed, step range, HOST CLASS — libm makes rebuild host-class-critical
  or the graph silently forks) is the durable record and fits IN GIT
  (committed, bytes per chunk); the chunk BYTES ARE A CACHE — prunable/
  offloadable at will because chunks are pure functions of their
  recipes. Prune-with-rebuild is LOSSLESS (unlike git, where objects
  are irreducible authorship): pruning by current interpretation risks
  only compute, never truth — even a wrongly-pruned contradiction is
  rebuildable. The DATASET is content-addressed too (an input of the
  deterministic function, pinned in the recipe). No merges (trees
  only); diffs computed on demand, never stored. Prior art (DVC/MLflow/
  W&B) offloads but never prunes-and-rebuilds — regenerability is the
  dashi-specific mechanism. Rebuild economics come from the capacity
  planner's calibrated numbers (which chunks are cheap to prune).
  BOM DISCIPLINE (2026-12-22): the full hardware+software BOM (CPU
  model + FEATURE SET, glibc build, kernel, rustc, Cargo.lock, tp-ring
  commit; GPU: driver/CUDA/sm-arch/JIT versions; verification tool
  versions; dataset hash) is emitted BY THE DRIVER AT LAUNCH into the
  run manifest — never reconstructed afterward; the MODEL CARD carries
  only the identity hash + class fingerprint + a ledger pointer. The
  FINGERPRINT CANARY (fixed libm+kernel battery, hashed) is the
  store's first component: the BOM is the debuggable claim, the
  fingerprint is the empirical test of host-class equivalence. In
  dashi the BOM is FUNCTIONAL, not documentary — an incomplete
  manifest fails the replay gate, so completeness self-enforces.
  Inputs must be retrievable, not just hashed (retrieval paths or
  archives in the ledger).
  CLASS SEAMS (2026-12-22): a run may change host class only via
  interruption+resume (a live process never changes class under you).
  Seams are LEGAL but must be recorded as the recipe's per-SEGMENT
  class map; a seam makes the run a new experiment identity, and
  milestones after it are BAND-class facts, not bit-class. Default:
  resume on the same class; a forced seam is a downgrade in claim
  precision. Heterogeneous DP worlds: the RANK-CLASS MAP is part of
  experiment identity (alongside world size) and such runs replay only
  on their own heterogeneous shape — argues for class-homogeneous
  fleets by default. A recorded seam doubles as a deliberate
  perturbation-robustness experiment (a ULP kick at step N). GPU
  classes carry their own fingerprint (GPU model + JIT versions).
  FLEET DISCIPLINE (2026-12-22): heterogeneity ACROSS roles and
  independent experiment families is a win (mutual verification — the
  cross-arch check-count parity caught the 0.67 instrumentation
  drift); homogeneity WITHIN a trajectory and within bit-compared
  arms. Speed asymmetry inside one DP world: unequal but FIXED data
  partitions (gradient buffers stay equal-sized, tp-ring symmetric;
  the partition is a recorded recipe parameter) — ADAPTIVE
  repartitioning imports wall-clock timing into the trajectory and is
  banned (calibrate once, pin, record). Precision is a config axis
  (recorded dtype policy, quality-gated arms — tempura's fp8-sim
  negative result is the standing caution), never a silent host
  property. The capacity planner's per-class calibration makes host
  assignment rational.
- **SCALE LADDER (post-inspection roadmap, 2026-12-22 — estimates are
  HAND-COMPUTED with wide error bars; the capacity planner replaces
  them with measured numbers FIRST)**. The model family: **Ternary MLM**
  (arXiv:2406.02528 — MLGRU recurrent token mixer + ternary {-1,0,+1}
  FFN, BitNet-style QAT with latent weights + STE): the
  maximal-verification architecture — ternary weight path is
  integer-decidable (Kani's showcase class), the element-wise
  recurrence pins fewer reduction orders and has no KV cache, the
  discrete weight space makes interpretability combinatorial-exact,
  and the memory claims (61% train / >10x inference) are exactly what
  a provable cost model should certify. THE LADDER: (0) TinyMLM at
  science scale vs TinyModel on mod-97 — does a recurrent token mixer
  grok, and where? (1) 100M × 20B tokens ≈ 1.2e19 FLOPs ≈ 1-3 days
  fleet; (2) 370M × 30B ≈ 6.7e19 ≈ 1-3 weeks — the FLAGSHIP: the
  largest bit-deterministic, fully-provenanced ternary model ever
  trained, the program's scale-transfer test; (3) 1B × 50B ≈ 3e20 ≈
  campaign-scale (1-3 months). Fleet ceiling ≈ 150-250 TFLOPS
  sustained (5090 ~100-150 + 3× GB10 at a guessed 20-40% of their
  ~60-125 peak under greenfield cutile kernels — MEASURE before
  trusting any rung's wall-time). THE CHAT-USABLE CLIFF is ~2 OOM
  beyond the fleet: 1.5-3B ternary × ≥1T tokens ≈ 9e21-3.6e22 FLOPs ≈
  ~5 fleet-years, or roughly $0.5-1M rented — recorded as the
  explicit NON-GOAL (rental remains the path if ever wanted;
  provenance just pins the rented host class). DATA: a faithful
  100-500B-token slice of Granite's disclosed mixture (FineWeb/
  Dolma-class sources, public tokenizer), ~1-1.5 TB on fishtank
  /data — the GB10s (78 GB free) STREAM shards, never store them.
  THE LOOP: dashi exports GGUF in a tempura-supported ternary format
  (TQ1_0/TQ2_0/I2S) and tempura SERVES the artifact — dashi trains,
  tempura inspects + serves, both prove it; quality gates via
  tempura's ppl tooling. DEPENDENCY ORDER: capacity planner →
  deterministic GPU kernel stack (the long pole: MLGRU + ternary
  fwd/bwd in the cutile DSL with hand-pinned reduction orders,
  tempura's deterministic-GPU discipline transferred — months) →
  data pipeline → rung 1.

## Environment notes

- tempura main's aarch64 port IS merged (33875ca) — tempura's AGENTS.md line
  claiming otherwise is STALE; dashi depends on tp-ring only, which builds
  everywhere by design (engine-independent).
- All three GB10s are available for dashi work per the owner (2026-12-21);
  observe the single-instance + memory-check rules, and the tempura repo's
  own constraints when its jobs are running.
