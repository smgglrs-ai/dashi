# dashi

Proven-Rust deterministic training rig — the reproducible base for model
interpretability research. Sibling of tempura (`../tempura`): **dashi trains,
tempura inspects.** The same verification-first architecture: every layer of
the training pipeline — backward kernels to the DP collective — carries
machine-checked proofs alongside the production code, and DETERMINISM IS THE
PRODUCT: same seed + same world size + same data sharding = bit-identical
training runs, replayable and diffable, so every observation about a trained
artifact is a fact about the artifact, not about the run.

**STATUS lives in `docs/status/current.md` — read it before planning work.
Record session progress there; archive completed items to `docs/history/`.**

## Philosophy

1. **Determinism first.** No wall-clock, no hash iteration order, no OS
   entropy, no arrival-order-dependent reductions. Every data decision is a
   pure function of recorded parameters. A training run is REPLAYABLE:
   bit-identical from its recorded seeds. This is what makes the rig a
   scientific instrument rather than a cauldron.
2. **No autograd.** Backward passes are hand-written, one per differentiable
   block, with fixed reduction orders — the same order-faithful discipline
   as tempura's kernels. Every backward is gated against finite differences
   (proptest) and a fixed-order reference; there is no autograd engine in
   the trust base.
3. **Order-faithful collectives.** The DP gradient allreduce IS the org's
   tp-ring crate (git dep `smgglrs-ai/collectives` @ `v0.2.0`, extracted from
   tempura in org #7 — the cross-repo path dep is dead): the reduction
   order is the schedule, bit-exact against `ring_reference`, independent
   of message timing. World size is part of the experiment's identity —
   never compare bit-patterns across world sizes.
4. **Verification to the maximum extent each tool supports.** Kani (bounded
   safety, `#[cfg(kani)]` harnesses), Verus (unbounded deductive,
   `verus-verified/` — live), TLA+ (the DP step protocol — TLC-checked,
   `tla/DpStep.tla`), proptest (float properties: finite-difference
   gradient gates), DualPipeline-style reference gates. New code without
   verification is incomplete code.

## Layout

```
dashi-kernel-api/   traits only, zero impls (Optimizer, GradientCombine,
                    TrainableLayer, Verified* contracts)
dashi-kernels/      f32 CPU reference kernels: forward + hand-written
                    backward, FD-gated (matmul, rmsnorm, linear, embedding,
                    SiLU-GLU, softmax-CE) + TrainableLayer impls (Linear,
                    RmsNormBlock) + attention_row_probs (the attention
                    row-softmax made public so the inspection path reads
                    the exact probabilities the kernel computes) +
                    ternary.rs (BitNet absmean weight quantization + the
                    add/sub/skip ternary accumulate/transpose/STE-grad —
                    the MatMul-free dense layer) + mlgru.rs (the paper's
                    MLGRU recurrence: forward t-ascending, BPTT with the
                    state-adjoint chain t-descending, FD-gated); glu.rs's
                    sigmoid/silu/silu' helpers are the crate's single
                     definitions, shared by GLU and MLGRU; cutile_rung4.rs
                    (dashi #4 rung 4, behind `cutile`): the NON-TERNARY
                    classes — rmsnorm fwd+bwd bit-exact vs the PRODUCTION
                    CPU kernels (sqrt/divf at explicit NearestEven+no-FTZ =
                    IEEE; NO companion; wireable into the offload as-is)
                    + the bitexact attention head forward and softmax-CE
                    fwd+bwd vs their CPU COMPANIONS behind the same
                    feature (exp = the shared fixed-order polynomial,
                    ln = the Chebyshev-seed Newton-log); the CE backward
                    is the STATS+APPLY split (the CE-bwd form round,
                    2027-01-01): the per-element [1]-grid recompute form
                    (534 μs/launch — the worst per-launch class) became
                    a per-row stats kernel (the companion's m/s chains
                    once per row, stashed [2·rows]) + a per-element
                    apply kernel reading the stash — scheduling-only,
                    bit-invisible (same op sequences per value, ~65×
                    less compute), fingerprint G18 declared for the new
                    producer surface + the CE2b direct zero-delta arm
                    + the BATCHED
                    multi-head attention forward (one program per
                    (sequence, head, query row), the causal
                    block-diagonal [seqs·seq][H][hd] layout, gated vs
                    the per-sequence companion at zero delta, G14) +
                    the multi-head companion family
                    (attention_row_probs_bitexact — THE one row-softmax
                    op sequence shared by the companion fwd+bwd — plus
                    the strided cores and wrappers, FD-gated): the
                    transcendental classes are WIRED into the
                    tiny-ternary path under `cutile` (the owner's
                    2026-12-30 "Do all" ruling) — a cutile-build
                    tiny-ternary run is a NEW experiment identity vs
                    the libm-trained standing records (the ~1.4e-5
                    exp/ln seams); feature-off builds and the f32 path
                    keep the libm identity verbatim, so the standing
                    records replay byte-identically on feature-off
                    builds and cross-identity byte-comparisons are
                    meaningless by declaration; per-element [1] grid
                    forms where the DSL's power-of-two tile-dim
                    constraint demands them; fingerprints G11-G14, gated
                    at zero delta;
                    the flip's ON≡OFF invariant is untouched by all
                    three (rmsnorm preserves it; the others sit beside
                    the path); + the lm_head linear family
                    (2026-12-30, the lm_head rung): the GEMV forward
                    ([1]-grid EXTRACT form) + the d_x lane form + the
                    d_w SEGMENTED outer product — GENERIC-f32-products
                    class, bit-exact vs the production CPU kernels
                    (linear_forward/linear_backward; NO companion — the
                    STE's measured-uncontracted toolchain property; the
                    extract×generic product form is the rung's one new
                    pin, L1); the d_w t-bound at SEQ−1 EXACTLY (the
                    position-(SEQ−1) d_logits rows are d_loss·p — NOT
                    zero, unlike the STE's — so the bound must match
                    production, L4's adversarial control); WIRED into
                    the offload (w_lm H2D once/step, normed_f +
                    d_logits device-resident, dn_dev written
                    device-side, d_w via the disjoint-range copy) —
                    identity-PRESERVING (the standing det-gate
                    checksums reproduce through the wiring; the
                    wired-tip anchor's resume-tail replays
                    bit-identically, so NO new anchor), the offloaded
                    step 28.3 → 22.2 ms/step (13.1× vs the CPU form);
                    fingerprint G15, gated at zero delta, cross-host
                    identical; + the silu-glu family (2026-12-30, the
                    silu-glu rung): the W-lane ELEMENTWISE forward +
                    backward kernels — TRANSCENDENTAL class (the
                    attention/CE pattern: sigmoid contains exp, and a
                    bit-exact GPU form vs LIBM is impossible per the
                    rung-4 spike), so the CPU COMPANIONS
                    (silu_glu_forward/backward_bitexact — glu.rs's op
                    sequence verbatim, the ONE exp site swapped to the
                    shared bitexact_exp) are the gate's reference and
                    the tiny-ternary seam's own computation under
                    cfg(cutile) (glu_fwd/glu_bwd, the attn_fwd rule;
                    f32/feature-off/MLGRU keep libm verbatim) — the
                    seam set extends {attention, CE} ->
                    {attention, CE, silu-glu}, a NEW identity
                    (checksums 0x490866d13f1afa5b smoke /
                    0x5c76e1720e7e1cd8 arm, cpu==gpu both GB10s; the
                    gen-2 anchor results/checkpoints-siluglu-tip/),
                    the offloaded step 22.2 → 19.3 ms/step (15.0×);
                    fingerprint G16, the GL battery its OWN process
                    (siluglu_gpu_probe — the a772 platform finding:
                    the ~2k-launch battery wedges libcuda's sync path
                    deterministically at this section's pattern, the
                    same arms pass standalone; siluglu_wedge_probe is
                    the committed diagnostic); + the attention
                    BACKWARD, the [W]-lane grammar form (2027-01-01,
                    the [W]-lane grammar round — spike B proved the
                    feasibility but the no-stash form COST +0.36
                    ms/step: the dkv recomputed every attended row's
                    full m/denom/rowdot chains per (i,j) pair at
                    [1]-loads, 485 μs/launch): a THREE-launch chain —
                    attention_backward_stats_batched (NEW: per (seq,
                    head, row), the row stats computed ONCE and
                    stashed [3·tokens·heads]), then the stash-reading
                    dq (pass-4 only) and dkv (ONE score dot + ONE dp
                    dot per pair) — all [HD]-wide loads with
                    extract-serial e-ascending dots (the lm_head
                    L1-pinned extract×generic class; the AB6 arms are
                    the live FMA-contraction tripwire), WIRED into the
                    offload (per-layer qkv buffers, the shared
                    attn_stats_dev, FIFO same-stream) replacing the
                    CPU attention-backward window — the pool 1.34 →
                    0.077 ms/step, the step 10.60 → 9.51 (with the
                    CE-bwd round, 11.07 → 9.51 across the two funded
                    classes); fingerprints G17 (dq/dk/dv, UNCHANGED
                    through the rewrite) + G19 (the stats surface,
                    DECLARED); the CE-bwd STATS+APPLY split
                    (2027-01-01, the CE-bwd form round): the worst
                    per-launch class (534 μs/launch, the [1]-grid
                    per-element recompute) became softmax_ce_stats_
                    bitexact (per-row chains once, stashed) + the
                    apply kernel reading the stash — scheduling-only,
                    0.53 → 0.037 ms/step, G18 DECLARED;
                    cutile_ternary.rs
                    (feat/gpu-kernels, dashi #4 rungs 1-2, DEFAULT-OFF
                    `cutile` feature): the batched ternary kernel family
                    on the GB10s' sm_121 GPU through the org's cuda-oxide
                    fork — forward accumulate + transpose input adjoint +
                    STE outer product + two-phase ternarize + the W-wide
                    coalesced variants (W lanes / W-wide extract loads,
                    order-preserving: each output runs the CPU reference's
                    own serial chain) + the step-level bridge (codes
                    quantized once per step — kills the 64× re-quant
                    waste, measured 79.3 ms/step on the CPU alone) — ALL
                    BIT-EXACT to the CPU reference at zero delta (the
                    exact-product argument for the ternary kernels; the
                    STE's generic products measured uncontracted on this
                    toolchain, gate-pinned per W, fail-closed on a cutile
                    update); ternary step-class 17.7× vs the production
                    CPU form, cross-host fingerprints G5/G6/G7 identical
                    on the GB10 pair; the gate battery is
                    examples/ternary_gpu_probe.rs behind required-features;
                    rung 3 (same branch): the SEGMENTED STE (the harness's
                    per-sequence accumulation grouping reproduced by
                    construction — the flat token chain is provably
                    non-identical, B8d's adversarial control), the slot-view
                    + pinned-staging batched crossings (scale-sync 0.12 →
                    0.006 ms, crossings 1.2 → 0.25 ms), the OFFLOAD SWITCH
                    (dashi-model tiny/gpu_offload.rs: the batched
                    stage-synchronized forward/backward — rmsnorm family
                    fwd+bwd on the rung-4 GPU kernels, bit-identical to
                    the production CPU rmsnorm so ON≡OFF is preserved
                    bit-for-bit; the attention forward on the BATCHED
                    bitexact GPU kernel with the CPU companion backward
                    (both arms the polynomial exp class — the identity
                    seam); the offloaded training step is
                    BIT-IDENTICAL to the production CPU path, det-gated
                    ON-vs-OFF at smoke AND the arm shape, with the
                    standing checksums through the rmsnorm wiring,
                    293 → ~32 ms/step = 9.2× end-to-end; the absmean
                    overlap round, 2027-01-01: phase-0's 14
                    data-independent ternarize chains run on
                    per-projection side streams through
                    ternarize_wide_async_on — DeviceOp::sync_on
                    EXECUTES-AND-BLOCKS per launch (streams alone
                    measured inert, the recorded negative), async_on
                    just enqueues; scheduling-only, bit-invisible
                    (both gen-2 checksums exact through it), the step
                    15.49 → 12.43 ms/step) + the whole-step async
                    sweep, 2027-01-01: every post-phase-0 launch
                    enqueued async through 13 `*_async_on` twins (the
                    blocking variants stay for the probe battery), the
                    joins restructured 31 → 21 context syncs/step, the
                    step 12.43 → 11.53 ms/step — the design note's
                    dependency map IS the unsafe contract (single-stream
                    FIFO, struct-owned buffers, the d2h joins; both
                    gen-2 checksums + the resume-tail byte-gate exact
                    through it); the remaining wall−busy gap is
                    host-exposed compute + the enqueue path (~1 ms —
                    the graph class's pool) + the graph/capture round,
                    2027-01-01: the re-ranked lever 1 EXECUTED AND
                    CLOSED AS A MEASURED NEGATIVE on the GB10 platform —
                    the fork's CudaGraph::scope capture/replay of the
                    capture-safe runs is bit-exact through every gate
                    (both gen-2 checksums through the LIVE capture; the
                    implementation preserved on the branch
                    `dashi4-graph-capture`) but SLOWER than eager
                    async_on in every variant (11.88/12.00 vs the
                    11.595 in-session control) — cuGraphLaunch costs
                    14 μs (small) to 117 μs (fork-fan) vs a 5.3-6.7 μs
                    kernel launch + a ~15-30 μs per-graph GPU dispatch
                    tax, AND the ~1 ms "enqueue-path pool" was
                    OVERLAPPED host time, not critical-path wall — the
                    class is CLOSED at this shape: do not re-open
                    without a platform-cost argument (receipts
                    results/graph-capture-rung/); + the rung-4 POC
                    bitexact_exp (exp as a fixed-order f32 polynomial
                    shared verbatim by CPU and GPU — bit-exact at zero
                    mismatches, 1.4e-5 relative seam vs libm; the
                    transcendental classes are bit-exactable by
                    ELIMINATING the transcendental, not by matching libm);
                    fingerprints G5-G10 cross-host identical on the GB10
                    pair; rung 3.5 — THE FLIP, owner-ruled 2026-12-29
                    ("We need to wire dashi's GPU. It is important to
                    have GPU to be able to scale."): the offload IS the
                    production wiring — a `cutile` build of dashi-exp
                    auto-offloads the tiny-ternary batch step whenever
                    a GPU is present at runtime (detection IS
                    construction; any CUDA failure = the CPU path
                    verbatim), `--no-gpu-offload` forces the CPU arm,
                    a feature-off build is TODAY'S code exactly (every
                    seam cfg-gated; the mode is a host capability,
                    never experiment identity — the manifest/CSV
                    byte-gates are path-independent); GPU hosts build
                    `--features cutile`, CPU-only hosts build default —
                    the bit-identity contract spans both
dashi-opt/          AdamW (bit-deterministic, bias-corrected) + schedules;
                    AdamWState (m/v as exact bits + step_count) with
                    state()/from_state() — the resume-grade optimizer
                    contract (continuation is bit-identical, gated);
                    feat/lrsched: schedule.rs — LrSchedule (Constant
                    default = the previous fixed-lr semantics BIT FOR BIT,
                    pinned by pre/post-change trajectory-bit gates; Cosine
                    = linear warmup + cosine decay + an EXACT lr_min clamp
                    branch; Halving = lr0·2^-k via exact bit-pattern
                    exponent arithmetic, lr_min floor) — a PURE function of
                    the applied-step count, so resume recomputes the same
                    schedule point (from_state_with_schedule, gated at
                    optimizer / in-process / fresh-process tiers + a
                    divergence-is-detected anti-vacuity gate); AdamW::step
                    consumes schedule.lr(step_count) once per step;
                    dashi-model TrainParams carries Option<LrSchedule>
                    (None = previous semantics + unchanged manifest line;
                    Some = recorded in the manifest train line, with
                    schedule_line/parse_schedule_line shared by the resume
                    CLI); dashi-exp --lr-schedule/--lr-min/--warmup/
                    --halve-every (one_line grows fields ONLY for
                    non-default schedules — the model-flag trick); 4
                    staged Kani harnesses + Verus schedule.rs (22 proofs)
dashi-data/         deterministic corpus pipeline: SplitMix64, seeded
                    order-stable doc sharding, tokenized corpus + the
                    pure-function sliding-window batcher (seek() is the
                    resume path's cursor); fingerprint.rs — the
                    HOST-CLASS FINGERPRINT canary (fixed libm+kernel
                    battery over SplitMix64-pinned inputs, FNV-1a 64;
                    host_class_fingerprint() + the fnv1a64 helper the
                    manifests reuse)
dashi-train/        the rig: dp_step over the ring collective, RingCombine
                    bridge
dashi-model/        the models: flat ParamStore (one
                    Vec<f32> + named manifest, SplitMix64 init) + TinyModel
                    (pre-norm decoder-only LM wired by hand through the
                    gated kernels, hand-written backward; config flag
                    `ternary` — the dashi #2 rung-1 loop — switches the
                    seven per-layer projections (wq/wk/wv/wo/w_gate/
                    w_up/w_down) to BitNet b1.58 QAT: latent f32 weights
                    absmean-quantized per-forward through the EXISTING
                    ternary kernels, codes cached into the backward, STE
                    latents, wo/w_down each preceded by a learned
                    attn_sub_norm/ffn_sub_norm gain (the b1.58 placement
                    tempura's forward_bitnet_decode reads); f32 default
                    bit-identical to the pre-flag model; embedding/lm_head
                    stay f32; DSHK v3 carries the flag in config slot 8,
                    v1/v2 decode to the f32 path) + TinyMLM (the
                    MatMul-free round: MLGRU token mixer + ternary SwiGLU
                    channel mixer, QAT latent weights quantized per-forward
                    with codes cached into the backward —
                    arXiv:2406.02528, docs/content/docs/science/
                    matmul-free.md) + the M1b bridge (dashi #4, behind
                    `cutile`): tinymlm_gpu.rs batch_step — the batched
                    step-level mixer (ONE launch per layer per step at
                    seqs=B, the per-seq×per-layer loop interchanged to
                    per-layer phases), the input side + the FFN's
                    identity-neutral sites on the landed rmsnorm/
                    ternary classes + the M1c head (the final norm +
                    the lm_head GEMV as ONE batched phase pair per
                    step, 5 launches — the L1/L2/L4-pinned lm_head
                    family at the tiny-ternary offload's own K=128/
                    W=32/SEQ=4 instantiation; the softmax-CE site
                    stays CPU in BOTH arms — the libm exp seam, the
                    silu site's own class) + the M1c packing (the
                    mixer window's per-tensor staging collapsed to
                    ONE packed crossing per phase, the op/d_op/d_a_*
                    handoffs device-resident between the phases, the
                    unified phase liveness) + the BATCHED EVAL
                    (2027-01-02, the eval-path round — the M1c
                    decomposition's lever: the amortized per-seq eval
                    was ~96% of the det-gate's ms/step): the probe
                    pairs through `TinyMLM::batch_logits` (the M1b
                    forward half standalone) in seqs-sized chunks,
                    the partial tail PADDED (bit-invisible:
                    per-(seq|row) programs, MG6's argument), the CE
                    fold on host verbatim (the libm seam stays), the
                    per-call launch-delta anti-vacuity (17/layer/chunk
                    + 2 head) reconciled in the run/det-gate asserts —
                    eval record 16.0 → 0.57 s (28×), the 64-step gate
                    534.5 → 42.6 ms/step, the anchor 50 → 18 s,
                    identity-preserving (the anchor shas unchanged;
                    results/eval-batch-rung/) + the IDENTITY SWAP
                    (2027-01-02, the master's prioritization —
                    next-decision (2)): the silu-glu + softmax-CE
                    seams join the bitexact class in BOTH arms (the
                    landed companions; feature-off keeps libm) AND
                    the offload as GPU phases (the per-layer packed
                    `gu` + the glu forward/backward with p/d_p
                    device-resident; `forward_ce_batched` — the
                    per-row losses; the stats+apply CE backward with
                    d_logits device-resident into head_logits) — THE
                    gen-2-mlm IDENTITY {MLGRU, silu-glu, softmax-CE},
                    DECLARED before any gate, its own tripwire pair
                    (0x7864d34d469add1e 8-step / 0x0269263cb7d95fb6
                    64-step) + its own anchor
                    (results/idswap-rung/tinymlm-identity2-anchor-
                    shas.txt; the M-series anchor is the OLD
                    identity's record — cross-identity byte-
                    comparisons meaningless BY DECLARATION); the
                    train step 23.5 → 20.1 ms/step, the eval record
                    0.568 → 0.451 s, the 64-step gate 42.6 → 36.3
                    ms/step; the det-gate
                    tripwire pair M1a-exact + the M1a-equal anchor
                    (results/m1b-bridge/) + the Lm trait (lm.rs) both models
                    implement so the experiment harness is model-agnostic
                    + the train_step/
                    train loop over dp_step + the experiment-capture layer
                    (chronology/checkpoint): per-step per-position
                    LossChronology, DSHK checkpoints under
                    run-<seed>/step-<n>.dshk, train_with_capture; DSHK v2
                    (feat/store, 2026-12-22): the chronology lives in the
                    append-only run-<seed>/chronology.dshl SIDECAR (DSHL)
                    with checkpoints holding RANGE REFERENCES, dense
                    checkpoints are MODEL-ONLY, and the sparse
                    resume-<n>.dshk schedule stores the AdamW moments as
                    raw f32 bits + step_count — load_resume +
                    resume_with_capture continue a run BIT-IDENTICALLY
                    (the headline gate: fresh-process 0→N + resume→2N ==
                    uninterrupted 0→2N, every loss bit + sidecar byte +
                    next checkpoint byte; tests/resume_gate.rs + the
                    resume-child binary); v1 files decode unchanged;
                    manifest.rs — the DRIVER-EMITTED BOM written at launch
                    (atomic tmp+rename, before step 1): config/train
                    identity, dataset+config hashes, host facts (uname -m,
                    ldd --version, rustc --version; soft-fail), and the
                    host-class fingerprint; resume segments write their own
                    manifest-resume-<from>.txt (the recorded class seam);
                    the INSPECTION surface: forward_probe (the same forward
                    with per-sublayer residuals x_in/x_attn/x_out + q/k/v
                    + FFN intermediates surfaced — bit-identical to
                    forward, gated), from_params (checkpoint → model;
                    manifest is a pure function of config),
                    attention_probs (the attention kernel's own
                    row-softmax on the cached q/k); gates: smoke
                    (2.79 → 0.0016), bit-determinism every step,
                    end-to-end FD wiring check, capture-vs-train bit
                    identity, byte-identical checkpoints + sidecars +
                    manifests across runs, corrupt-file/log/manifest
                    rejection, v1-compat fixture, resume gates
                    (fresh-process + in-process + crashed-tail); 2 staged
                    Kani harnesses (manifest slicing) + 1 in dashi-data
                    (batcher index arithmetic) + 5 in the MatMul-free
                    kernels (ternary codes/scale/accumulates, MLGRU
                    recurrence) — staged, fishtank-run
dashi-exp/          the science experiments (binary + lib): grokking on
                    modular arithmetic (Power et al. 2022 class) —
                    deterministic dataset/split/batch (pure functions of
                    recorded seeds), mini-batch training through dp_step,
                    eval chronology as CSV + the DSHK v2 STORE
                    (feat/store2, 2026-12-23): the append-only
                    chronology.dshl sidecar (one record per step, the
                    same losses the run reports), dense model-only
                    step-<n>.dshk every checkpoint_every, sparse
                    resume-<n>.dshk with the AdamW moments every
                    resume_every (default 5k), all under
                    <stem>-store/run-<seed>/ via the dashi-model
                    train_with_capture machinery; the CSV chronology
                    keeps its exact recorded format (the v2 artifacts
                    are additive — every recorded CSV's replay gate
                    still passes); the pre-v2 .bin streams (the
                    grok-long fossil, the fishtank arms) still load:
                    StreamCheckpoint dispatches on the DSHK magic and
                    load_step tries both file layouts (synthetic .bin
                    fixtures + the env-gated real-fossil gate,
                    tests/fossil_load.rs); RESUME: start_resumed/
                    run_resumed continue a run BIT-IDENTICALLY (the
                    batch schedule is a pure function of the step, so
                    the segment lands on the uninterrupted run's
                    batches; gated in-process + through the real
                    binary in fresh processes, tests/branch_demo.rs);
                    the BRANCH PRIMITIVE (feat/store2, branch.rs):
                    branch = (parent resume checkpoint, config delta,
                    branch step) — a segment under a MODIFIED config
                    is a NEW experiment identity whose manifest cites
                    parent_run/parent_step/parent_fingerprint/
                    parent_config/delta/family_root; the segment's
                    sidecar is seeded with the parent's records (the
                    branch's FULL trajectory, prefix bit-identical by
                    determinism); empty delta = pure resume (kind
                    grok-resume), non-empty = branch (kind
                    grok-branch); model-shape changes are refused (the
                    param vector is manifest-addressed); HONEST LIMIT:
                    a scheduled lr's horizon (cosine total_steps) is
                    trajectory-shaping — branch a cosine arm only with
                    the horizon pinned or the change recorded; the
                    MACHINERY DEMO: the first step-N branch experiment
                    at smoke scale (mod-13 tinymlm, wd 0 -> 0.1 at
                    step 40; tests/branch_demo.rs drives the real
                    binary through all four arms — plain/parent/cont/
                    branch — and gates (a) bit-identical continuation,
                    (b) parent citation, (c) prefix-sharing +
                    divergence; results/branchdemo-driver.sh
                    reproduces the committed results/grok-branchdemo-*
                    artifacts); the run's HOST+ARCH PROVENANCE (uname
                    -n -m, glibc, rustc) in the CSV header comment and
                    every det-gate/run log (2026-12-23: bit-replay is
                    per host class and the class must be identifiable
                    from the artifact alone; the fingerprint canary is
                    still backlog), smoke /
                    det-gate / run / analyze subcommands (det-gate takes
                    the same flags as run, defaults 2x500 steps; flags:
                    --steps --wd --frac --lr --lr-schedule
                    constant|cosine|halving --lr-min --warmup
                    --halve-every --batch-size --eval-every
                    --checkpoint-every --resume-every --p --d-model
                    --n-layers --d-ff --model tiny|tinymlm|tiny-ternary --resume
                    <resume-N.dshk> --parent-manifest <manifest> --tag;
                    the schedule flags build
                    LrSchedule from the discrete fields (cosine's horizon
                    = the run's own steps); the model flag switches
                    the harness between TinyModel (default — every
                    recorded trajectory byte-identical), TinyMLM and
                    TinyModel-with-ternary-weights (tiny-ternary —
                    dashi #2 rung 1: the SAME grokking transformer,
                    ternary QAT linears, one-variable arm vs the f32
                    baseline); the
                    default config's one_line() carries no model field so
                    replay gates on recorded CSVs keep passing;
                    --resume + changed flags = the step-N branch;
                    analyze re-runs the signature analyzer on a
                    recorded CSV — the deadline-truncation path);
                    export (2026-12-26, dashi #2 rung 2 — gguf_export.rs):
                    a trained ternary checkpoint → a llama-arch GGUF v3
                    tempura serves through its validated
                    forward_quantized path with ZERO tempura-side
                    changes — arch=llama (NOT bitnet: tempura forces
                    relu² for any bitnet-named arch; llama defaults to
                    the SiluGate this model trained with),
                    rope.dimension_count=0 (TinyModel has no positional
                    encoding; tempura reads the key and rotates nothing
                    — tempura-LEGAL but llama.cpp-ILLEGAL, its loader
                    requires n_rot==head_dim — recorded divergence),
                    the 7 ternary projections as TQ2_0 (the TRAINED
                    codes in the ggml stride geometry, every block
                    scale = f16(the per-tensor absmean); REQUIRES
                    reduction dims ≡ 0 mod 256 — ggml-canonical,
                    enforced by BOTH tempura's typed path and
                    llama.cpp; the d=128 arm rides the f32-dequant
                    loader route, the trit-dot route needs d≥256),
                    the b1.58 sub-norms under their llama.cpp names
                    (blk.N.attn_sub_norm/ffn_sub_norm — tempura maps +
                    applies them at the trained placement), embedding/
                    lm_head F32; flavors: f32 (dequantized trit·scale
                    weights — the stage-1 arch-parity file) and tq2_0
                    (the stage-2 file); the ORACLE is the
                    feature-gated dashi-oracle bin (serve-oracle →
                    optional tempura-engine dep, required-features
                    keeps the default battery light): same probes
                    through dashi's forward and tempura's
                    forward_quantized, teacher-forced CE + argmax
                    agreement (the ppl-over-token-agreement rule) —
                    stage 1: mean |Δlogit| 1.3e-4, argmax agreement
                    5663/5663; stage 2 (f32 route): mean |Δlogit|
                    3.4e-4 (the fp16-scale seam = stage2 − stage1),
                    argmax agreement 5663/5663 — the served TQ2_0
                    model is behaviorally identical to the trained
                    model; the d=256 arm (2026-12-26, dashi #3 item 1)
                    opens the FULL-FORMAT route (trit-dots + Q8K
                    activation quant through tempura's typed path —
                    reduction dims ≡ 0 mod 256 make the grain assert
                    pass): grok-tern-d256 (30k steps, transition at
                    13,500) served end-to-end with argmax agreement
                    5658-5659/5663 — the Q8K activation-quant seam
                    measures ~0.0203 mean |Δlogit| (99% of the
                    full-format delta; the fp16-scale seam is ~2e-4;
                    the NEON-vs-scalar trit-dot arm is bit-exact) —
                    the Q8K quantization IS the format's numerical
                    identity, and a d=256-class model absorbs it at
                    −0.05pp correctness;
                    the GGUF/serving rungs under the NEW identity
                    (2026-12-30, dashi #4): the export format is
                    identity-AGNOSTIC — byte-identical exports across
                    identity-builds and hosts (gated at d128 AND d256),
                    the identity lives in the tag + the record; the
                    serve-oracle runs BOTH dashi arms with the
                    same-identity (cutile) forward PRIMARY and the libm
                    arm the recorded secondary (the serving-side seam
                    ~1e-5, an order below the stage-1 kernel noise); the
                    aarch64 oracle build needs tempura's pinned nightly
                    (tempura-kernels' NEON #![feature] gates — x86
                    builds unaffected), and the identity checksums
                    reproduce identically under both toolchains;
                    export --model tinymlm (2027-01-01, dashi #4 M2 —
                    the GGUF tinymlm arm, the matmulfree contract; the
                    full contract lives in gguf_export.rs's module docs
                    + issuecomment-8289961515): arch key `matmulfree`
                    NEVER a llama fallthrough (tempura's
                    from_gguf_name ends `_ => Architecture::Llama`;
                    "matmulfree" matches no existing arm — tempura#62's
                    M3 must grow the EXPLICIT arm and match the key
                    exactly), ZERO rope/positional KVs (the MLGRU state
                    carries position implicitly; the absence is
                    test-pinned), h_{-1}=0 EXPLICIT
                    (matmulfree.mixer.initial_state = "zeros", the
                    loader's fail-closed contract); the FFN half is the
                    validated llama-SwiGLU mapping VERBATIM under llama
                    names, the mixer half is new surface
                    (mlgru_{f,c,g,o} + _sub_norm + .bias,
                    mixer_norm NOT attn_norm); the exported codes ARE
                    the forward's (ternarize == QuantW::of); the
                    ANCHOR replay is IDENTITY-bound: cutile+--gpu-offload
                    reproduces the recorded shas (fresh AND resumed),
                    feature-off replays its own cross-host-reproducible
                    trajectory — never byte-compare across identities;
                    export byte-identity is GATED across hosts AND
                    identity-builds (the probe-the-binary rule: verify
                    the binary's identity, never trust cargo's
                    "Finished"); the d=128 TQ2_0 k-grain rides the
                    f32-dequant route (warned per-tensor);
                    fingerprint subcommand prints the host-class
                    fingerprint + host facts; run writes the BOM manifest
                    (<stem>.manifest, atomic, at launch — dataset hash
                    over the derived split, config hash, fingerprint,
                    host facts); inspect: the
                    TRANSITION-INSPECTION harness (2026-12-22, feat/loop)
                    — carry vs no-carry probe accuracy across the
                    transition window, per-sublayer residual-stream
                    deltas between consecutive checkpoints, response-
                    position attention probabilities per layer/head,
                    plus the REPLAY GATE (byte-compare of a regenerated
                    chronology against the recorded one, fail-closed)
                    NOW BEHIND THE HOST-CLASS GATE (feat/store): the
                    recorded run's manifest fingerprint must match the
                    current host or the gate refuses; missing/corrupt
                    manifests fail closed the same way;
                    --allow-host-mismatch is the recorded band-class
                    override; loads the run's checkpoint stream via
                    StreamCheckpoint (MAGIC DISPATCH: the pre-v2
                    step-NNNNNN.bin fossil format AND the v2/v3
                    step-<n>.dshk files a v2 run writes — both arms
                    gated), rebuilds models via
                    TinyModel::from_params; every output is a pure
                    function of (recorded seeds, checkpoint bytes) —
                    two runs write identical files (unit-gated);
                    --plan grok-tern (2026-12-26, dashi #3 item 2): the
                    TERNARY transition window (carry 2k-25k incl. every
                    500 through 12.5k-16k, layers 12.5k-15.5k, sentinels
                    at the plateau/window/post anchors) against the
                    committed grok-tern store;
                    wnorm + curv (2026-12-26, dashi #3 item 2): the
                    weight-statistics trajectory harness (per-tensor
                    latent/quantized/noise L2, absmean scale, code
                    fractions, the noise-vs-wd-step ratio; both stream
                    formats; the ternarize kernel reused so the noise IS
                    the forward's own quantization error) and the
                    val-curvature harness (finite-difference val-acc/CE
                    dynamics with transition-anchored cross-arm joins);
                    svd --plan grok-tern: the same l1.ffn SVD/rank
                    trajectory on the ternary window (rank-1-dominated
                    latent vs f32's equalizing isotropy — the preserved
                    circuit rides a transformed substrate);
                    results/tern-transition-analysis.md is the recorded
                    verdict — the noise is a standing capacity mask
                    (0.75 of latent L2, 36% zero codes, effective weight
                    0.83x f32 at matched steps, precursor 4x steeper,
                    both plateaus igniting at CE 1.7-1.9);
                    results/ holds the recorded pilots (checkpoints
                    git-ignored); fourier (2026-12-22, feat/fourier):
                    the READOUT DECOMPOSITION harness — target-aligned
                    answer-wave DFT over Z_p (hand-rolled f32, fixed
                    reduction order; DftTable gates: pure-frequency
                    bin-pair, Parseval, roundtrip), coherent +
                    incoherent mode spectra, Nanda-style restricted-
                    loss/accuracy progress measures (best-k global
                    frequency ranking per checkpoint), error-offset
                    mode decomposition, the same replay gate
                    (extracted into inspect::replay_gate); probe set
                    = the inspection round's mixed_probe_pairs (500
                    val pairs, seed 0x1AF_D05E); ablate + svd
                    (2026-12-23, feat/fourier2): THE TWO RECORDED
                    FOLLOW-UPS, both pure functions of (recorded
                    seeds, checkpoint bytes), both replay-gated —
                    `ablate` (fourier.rs): the bin-40 ablation, zero
                    Fourier bins of the aligned wave (k=40 + k=39/41
                    neighbor controls + a deterministic
                    median-incoherent-power control bin) and
                    reconstruct per checkpoint (plateau 20k/30k/37.5k
                    + 45k null), measuring argmax accuracy, restricted
                    CE and the ±40/±41 lobe mass of the ablated
                    reconstructions, with best-10-bin
                    exclusion arms at fixed k; gates:
                    zero-a-bin == keep-set-exclusion bitwise, ablated
                    == wave − independent projection formula,
                    pure-frequency hand-checks, end-to-end
                    determinism; VERDICT: the k=40 ripple is
                    FUNCTIONAL (removing it hurts the plateau; it
                    ranks 4th-7th and is load-bearing inside the
                    best-10 projection) and the ±40/±41 lobes are
                    INDEPENDENT of it (lobe mass untouched by
                    drop-40); `svd` (NEW svd.rs): the l1.ffn SVD/rank
                    trajectory — hand-rolled f64 Gram matrix of the
                    smaller dimension + cyclic Jacobi (fixed sweep
                    order, reported exit residual; top-σ cross-checked
                    against power iteration), weight spectra (l1.w_down
                    + l0 control) + activation-delta rank between
                    consecutive checkpoints (resp + all scopes,
                    effective rank at 0.9/0.99 cumulative energy), and
                    the top feature-space directions projected through
                    each checkpoint's own lm_head into the Fourier
                    basis (final RMSNorm skipped by design); VERDICT:
                    rank-stable weights that EQUALIZE (σ₂/σ₁
                    0.80→0.99), a DIFFUSE ~45-direction activation
                    change with a 40% mid-transition output-energy dip
                    (distributed sharpening, not a directional flip),
                    and the answer modes k=12/24 + the k=40 ripple
                    visible in the FFN output's own singular
                    directions (18.1% readout share at k=40 on the 4th
                    direction at transition onset); outputs
                    results/bin40-ablation*.csv +
                    svd-trajectory*.csv + analysis-summary.md
tla/                TLC models: DpStep.tla — the DP training step as a
                    state machine (ring reduce-scatter/allgather at chunk
                    level, nondeterministic interleavings + one-step
                    cross-collective skew), safety invariants (conservation,
                    no-early-apply, agreement, no-gradient-loss, per-chunk
                    exact sums) + liveness (StepCompletes under weak
                    fairness) TLC-clean at N=2 and N=3; three deliberately
                    broken companions prove the gates are non-vacuous
                    (tla/README.md has the results + protocol observations)
verus-verified/     standalone Verus crate (own rust-toolchain.toml 1.96.0,
                    NOT a workspace member — tempura's discipline): 7
                    modules, 161 proof obligations all verified (round 1:
                    76; round 2, feat/verus2: +63; round 3, feat/lrsched:
                    +22 — schedule.rs, the LR-schedule dispatch/clamp/
                    progress-monotonicity/halving-bounds integer tier),
                    unbounded
                    over the integer/bit tier. splitmix64 (next_u64
                    totality/determinism, doc_rank < world for every world,
                    the shard partition, and the STRETCH CLOSED: mix is a
                    BIJECTION on u64 — explicit xor-shift + modular-inverse
                    stages, round-trip proven both directions), batcher
                    (window_start < m for EVERY u64 call index — unbounded
                    where Kani stops at i<32; the wrapping_mul provably
                    never wraps under the 2^32-token corpus bound;
                    batch_at slice bounds + input/target alignment for
                    every index; epoch periodicity), adamw (well_formed
                    preserved across step for every param_count, step_count
                    +1 per step composing to +n, element-loop bounds, shape
                    mismatch leaves state bit-identical; float update
                    OPAQUE — proptest tier), param_store (from_specs
                    manifest bounds by induction, manifest len == spec
                    count, data len == sum of lens, last entry ends at
                    data.len(), contiguity for every spec list, view_at
                    bounds for every index), backward_shapes (round 2: the
                    backward-pass SHAPE ALGEBRA for every kernel — bounds
                    of every index expression for ALL m,k,n,t,d,vocab >= 1,
                    row-major coverage + injectivity via vstd div/mod
                    lemmas, extents-determined theorems, the attention
                    strided-core extent discipline + single/multi-head
                    composition), view_by_name (round 2: index_of scan
                    bounds/first-match/uniqueness under keys_distinct +
                    the view_by_name == view_at composition, for ALL
                    manifests; string CONTENT stays a ghost-key
                    abstraction — the honest gap). Floats are Seq<u32> bit
                    patterns; documented abstractions (ParamEntry.shape →
                    its product, the name↔key correspondence) are explicit
                    in the module headers + script allowlist.
                    Gate: scripts/run-verus.sh (drift detection fails on
                    any struct-field/function-name drift between source and
                    model — round 2 covers every modeled kernel name + the
                    Linear/NamedStore struct pairs — then verifies all
                    modules capped under
                    systemd-run MemoryMax=16G; ~9 s total on the laptop —
                    VERUS IS LAPTOP-LEGAL, unlike Kani).
docs/               Zola site (adidoks theme, git submodule) with the full
                    teaching curriculum — deployed by
                    .github/workflows/pages.yml to
                    https://smgglrs-ai.github.io/dashi
```

## Curriculum

`docs/content/docs/` is a teaching track mirroring tempura's on the
training side — **getting-started**, **foundations** (hand-written
backprop, reduction order), **optimization** (AdamW), **distributed** (the
DP step, the ring allreduce), **verification** (gradient gates, Kani
harnesses), **science** (the reproducible-formation program, the
dashi-trains-tempura-inspects loop). Every article connects the math to
the Rust source that implements it and the gates that verify it. Build
locally with `zola build` in docs/ (Zola 0.19.2); the site deploys on
pushes touching docs/** via pages.yml. Update AGENTS.md, README and the
curriculum in the same commit that adds a capability an article covers.

## The commit gate

The tool-gating ruling (org practice 22, org@e8b7581): the
fmt/actionlint/zola set gates COMMITS via the tracked `.githooks/`
directory — the gate set mirrors this repo's CI set, never invented,
never weakened. CI has no lint arms (deny.yml is the supply-chain
network class, never a commit gate; pages.yml is the site build), so
this gate IS dashi's first fmt-class enforcement. Setup once per clone:

    git config core.hooksPath .githooks

`.githooks/pre-commit`, everything under the `rust-toolchain.toml`
pin (plain-PATH cargo is the host's ambient build and ignores the
pin):

- `cargo fmt -p dashi-kernel-api -p dashi-kernels -p dashi-opt -p
  dashi-data -p dashi-train -p dashi-model -p dashi-exp -- --check` —
  always, sub-second. SCOPED `-p`, NEVER `--all`: the members are the
  gate's scope, never any dep tree (the pre-dashi#5 form walked the
  serve-oracle tempura sibling; git deps are outside fmt's reach since
  the flip, but the scope stays pinned to the seven members).
  Staged `*.rs` additionally
  gets a direct `rustfmt --check --edition 2021` pass (files not yet
  mod-declared are invisible to cargo fmt).
- actionlint — when `.github/workflows/*.yml` is staged.
- `zola build` in `docs/` (pages.yml's Build site step) — when
  `docs/**` is staged.

clippy is NOT WIRED: 108 standing findings (46 numerics-adjacent, 15
structural, 47 mechanically safe; measured under the pin) are recorded
on org #10 as the debt round — a guaranteed-red gate is never landed
(the org #9 ledger's "16 sites" was a `-D`-truncated abort:
dashi-kernels fails, so model/exp never lint). The debt round clears
them per-class — the numerics-adjacent classes pay the byte-gate
battery, a GB10/fishtank-class round of their own — then wires
`cargo clippy --workspace --all-targets -- -D warnings` over the
DEFAULT features; the `cutile`/`serve-oracle` arms need the CUDA
toolkit / the tempura sibling and lint on their own hosts, never the
laptop.

What stays CI-class or battery-class: cargo-deny (supply-chain), Kani
(fishtank/GB10, never the laptop), the GPU batteries, the resume-tail
byte-gate (every standing anchor is a GB10 record). `--no-verify` is
forbidden for agent commits; a red gate is fixed, never bypassed; a
missing tool fails the gate closed with its install one-liner.

## Reproducibility across driver upgrades

The owner's 2027-01-01 ruling (the CVE-patching constraint:
machines must stay updatable): **reproducibility survives driver
upgrades.** The fingerprints (G5–G16, the det-gate ON≡OFF checksums,
the host-class fingerprint) must reproduce across driver versions; a
driver-upgrade fingerprint re-verification is the standing procedure per
upgrade — and per BOOT into a newly installed kernel/kmod (the
2027-01-01 upgrade installed kernel 264.29.1 + its NVIDIA kmod while
grub's saved_entry pinned 264.24.1: the boundary crosses at the boot
flip, not the install).

The mechanism inventory (`results/driver-independence/`): the numerics
path is AOT-equivalent by construction — toolkit-compiled cubins
(tileiras, its sha256 in every cubin cache key), loaded as SASS with NO
PTX JIT surface (the driver-rejection fallback recompiles via tileiras,
never a driver JIT) and NO driver-provided math (the bitexact
transcendentals are in-kernel polynomials; sqrt/divf are pinned IEEE
ops). Launch/sync/CTA scheduling is proven bit-invisible (the
ww1/capture/L-B gate evidence). AOT-compiled kernels stay the rule
wherever construction allows; a new PTX-JIT or driver-math dependency
in the numerics path is a design regression against this ruling.
Execution bit-stability across drivers is verified EMPIRICALLY per the
procedure above — green is recorded; red is a P1 finding root-caused
against the tileiras sha (toolkit-codegen drift) vs the driver version
(execution drift). First exercise: the 2027-01-01 81-package CVE
upgrade — GREEN (every fingerprint + both det-gate checksums reproduced
through a from-scratch staging + rebuild; the userspace boundary moved,
the compute stack did not).

## Conventions

- All commits must be signed off (`git commit -s`)
- **Merge discipline (2026-12-23, learned the hard way)**: a conflicted file
  can carry MULTIPLE conflict regions — `grep -c '<<<<<<<'` EVERY touched
  file after resolving, and GATE the merge commit on `cargo test` actually
  passing (chain the verification with `&&`, never `;` — a broken merge
  reached origin once because the checks ran but didn't halt the commit).
  Cross-branch API drift (a branch cut before a struct grew fields) is the
  other merge-time failure class: the compiler catches it, so the gate is
  the fix.
- **Byte-gate tiering (owner ruling 2026-12-29 — the org risk-tiering
  applied to the replay gates; the tier follows the CHANGE CLASS, never
  caution-by-default)**: ROUND-CLASS closes (dep upgrades, fmt-class
  churn, config/wiring rounds) pay ring gates (bit-exact vs
  `ring_reference`) + the det-gate at the recorded-recipe arm shape +
  the RESUME-TAIL byte-gate — replay the record's tail from a preserved
  resume point against the preserved continuation shas (minutes-class;
  the resume machinery needs the store's sidecar adjacent to the resume
  point, so the preserved sidecars are load-bearing); the full 0→N
  replay is NOT required at round close. ARC/MERGE-CLASS sweeps
  (numerics-path semantic changes, merges, arc closures) pay the
  full-replay byte-gate — launched async with a completion watcher when
  it outlives the session window, recorded as the queued sweep. A
  Tier-0 gate on a Tier-2 change burns a night of GB10 time for
  near-zero marginal information.
- **Watcher discipline (2026-12-23, user directive; corrected same day
  after the arms10 incident)**: monitoring backgrounded/remote jobs uses
  ACTIVE pollers that wait on CAPTURED PIDs — at launch, record the
  job's PID (`$!` of the wrapped command, or the `timeout` wrapper's
  PID); then `while kill -0 $PID 2>/dev/null; do sleep 30; done` and
  collect IMMEDIATELY on wake. NEVER `while pgrep -f '<pattern>'` as
  the wait condition: the waiter's own `bash -c` cmdline contains the
  pattern, so pgrep matches the waiter itself (and its siblings) and
  the loop becomes IMMORTAL — this left zombie waiters and a lost wake
  on 2026-12-23 (the main-branch policy commit of the same morning
  prescribed exactly this broken form; resolve any merge toward THIS
  text). A poll on a dead PID must exit within one interval, a
  4-hour job costs the poller nothing, and a failed ssh in a remote
  poll fails VISIBLE (exits the loop) rather than hanging.
  **THE DUPLICATE-AGENT HAZARD (2026-12-23, found live)**: a follow-up
  sent to a running agent may SPAWN A NEW SESSION instead of joining —
  check the returned sessionID against the original; if it differs, you
  now have TWO agents owning one task and must immediately send the
  original a STAND-DOWN (either-way-safe wording: the original does
  nothing further; a fresh session just confirms and terminates).
  Unmanaged duplicates collide on worktrees, commits and remote lanes.
  A `session not found` error may be TRANSIENT — retry the ID once
  before assuming death and spawning a replacement (a "dead" Kani
  agent turned out alive and superior to its rushed replacement, which
  then had to be stood down itself).
- Rust edition 2021, resolver v2
- No comments unless the WHY is non-obvious
- Tests go in `#[cfg(test)] mod tests` at the bottom of each file; Kani
  harnesses in `#[cfg(kani)] mod kani_proofs` (NEVER `mod kani` — the
  module name collides with the kani extern crate and breaks compilation
  under `cargo kani`; found on the first fishtank run, 2026-12-21). Float
  draws must be bounded: `kani::any::<f32>()` yields NaN/Inf bit patterns
  that trip Kani 0.67's NaN checks — use a per-module
  `any_bounded_f32()` helper with a `kani::assume(v.abs() <= B)`. Two
  constraint classes for B (fishtank-pinned 2026-12-22): (1) TRUE-float
  overflow — kernels evaluating exp overflow at args > ~88.7 (glu: B=80);
  (2) the CBMC 6.10 expf MODEL breaks below ~-87.34 (where true exp goes
  subnormal, the model returns Inf-class garbage → softmax denominators
  become Inf → NaN checks trip on kernels that are CORRECT) — so any
  kernel whose exp arguments reach -(spread) needs the spread < 87.3
  (loss: B=40 for logit spread 2B; attention: B=5 for score spread
  2B²√D). Probe the model with is_finite() asserts, not range asserts
  (the model carries ~1-ulp approximation error near 0).
- **Kani NEVER runs on the laptop** — the standing user directive from
  tempura (it OOMs the box; "NO FUCKING CBMC LOCALLY"). Local verification =
  `cargo test` + proptest ONLY. Kani runs on fishtank or the GB10s ONLY,
  always under `systemd-run --user -p MemoryMax=32G -p MemorySwapMax=0` with
  a timeout (ulimit fallback if systemd-run is unavailable). **Verus IS
  laptop-legal** (the ban is Kani/cbmc only) — scripts/run-verus.sh caps
  every module under systemd-run MemoryMax=16G with a timeout; check
  `free -h` first and split batches smaller if a run dies at the cap.
- **dashi's fishtank verification toolchain: Kani 0.68.0** at
  `~/kani-0.68-root/bin/cargo-kani` — the canonical pairing with CBMC
  6.11.0, CaDiCaL compiled in and the default solver (MiniSAT-class
  timeouts on float-heavy harnesses collapse ~40x: the attention harness
  that timed out at 3 h AND 6 h under 0.67's dirty MiniSAT-only CBMC
  verified in a 9-minute 0.68 run). Installed under a separate root so
  tempura's pinned 0.67 driver (`~/.cargo/bin/cargo-kani`) is untouched —
  invoke the 0.68 binary explicitly. After ANY toolchain change, re-run
  known-PASS harnesses (matmul/adamw) and require identical verdicts
  before trusting new results (done 2026-12-22: controls reproduced).
- **The GB10s are a first-class Kani host** (verified 2026-12-22: 13/13
  PASS on aarch64, exact check-count parity with x86_64 under the same
  0.68 toolchain, ~1.1-2x solver slowdown, peak RSS 2.6 GB vs the 32G
  cap, whole set ~35 min on one node). Kani ships official
  aarch64-unknown-linux-gnu bundles (0.68 confirmed). Runbook: check
  load+memory on all three nodes and pick the QUIETEST (they run
  tempura's TP work; never disturb it); sync via git bundles over ssh —
  org #7: tp-ring is a GIT dep now (no sibling tempura clone needed for
  the crate — no workspace inheritance, no path resolution; bundle dashi
  alone and the cargo git fetch is the only extra step, and HTTPS
  egress works on the GB10s so plain `cargo test` fetches it too);
  `cargo install kani-verifier --version 0.68.0 --root ~/kani-root` keeps
  installs isolated; RHEL 10 minimal has no /usr/bin/time — read peak RSS
  from the systemd scope's cgroup `memory.peak`; HTTPS egress works
  (kani setup + crates.io fine), GitHub SSH does not.
- org #7 + dashi #5: the SIBLING CHECKOUT requirement is DEAD — tp-ring
  is a tag-pinned git dep, and the serve-oracle engine is a REV-pinned
  git dep (tempura@2de320d7; cuda-oxide@v2027.01-ww1 for `cutile`).
  NO dashi battery, probe or CI job needs a tempura or cuda-oxide
  checkout on any host; cargo fetches the pinned trees itself.
- **Checkpoint streams live in the MAIN checkout's git-ignored
  results/, never inside worktrees** — worktree pruning deletes
  untracked files (this killed the grok-long stream TWICE; both times
  the replay gate resurrected it bit-identically, but the gate should
  not be doing cleanup duty). Agents that generate streams write them
  to the main repo's results/checkpoints-<tag>/ directly (absolute
  path) or relocate them before finishing. Replays run on the
  RECORDING host class — the laptop for the grokking family; that is
  provenance-mandated, not a policy exception to the host policy.
- **Experiment-host policy (2026-12-22)**: the laptop is for development
  and smoke gates ONLY — no multi-hour training arms. fishtank is the
  default experiment host (GitHub access, fastest per-core x86, dashi
  cloned at ~/Code/github.com/smgglrs-ai/dashi). The GB10s are the
  ablation-arm farm (three nodes = three deterministic arms in parallel;
  a dashi run is single-threaded, so nodes buy parallelism, not per-run
  speed; sync via git bundles). **Provenance rule**: every experiment
  records its host+arch alongside its seed — bit-replay holds per host
  class (glibc libm differences make cross-host bit-comparisons
  meaningless); replays run on the recording host class; cross-host
  comparisons use measured tolerance bands, never bit-equality.
- **Storage budget (2026-12-22)**: the durable record is the committed
  CSVs/logs/configs (KBs) + git (~6 MB) — everything large is
  REGENERABLE (target/, toolchains, checkpoint streams are bit-replay
  derivable on the recording host). Budgets: laptop dashi ≤ 5 GB
  (worktrees pruned after merge; target/ dirs are reclaimable any
  time); checkpoint streams — keep at most the latest 2 per experiment
  family on the recording host, older streams are deleted (regenerable
  by design); remote hosts — dashi-attributable ≤ 10 GB per node,
  prune clones/toolchains after each verification window (rebuild from
  bundles), logs stay (tiny). **The GB10s are disk-tight (a772: 91%
  full)** — treat them as the most budget-constrained host; never stage
  anything in /tmp there beyond small scripts; model weights for future
  GPU work go to fishtank /data/models, never a GB10 home dir.
- **GPU-host staging hazard (the 2027-01-02 flip round's finding)**: the
  default `cargo test --workspace` REBUILDS `target/release/dashi-exp`
  feature-off (the `CARGO_BIN_EXE_` guarantee — cargo test builds the
  plain bin at the current feature set), silently clobbering a
  previously cutile-built binary. On GPU hosts, re-run the cutile build
  after any default-features battery and VERIFY the bin's identity
  (`strings target/release/dashi-exp | grep "batched GPU arm ACTIVE"`)
  before bin-driven gates — a gate against a feature-off bin is a
  VACUOUS PASS (the `--gpu-offload` flag fails closed with "unknown
  flag", but a default-flag run silently takes the CPU path).
- The GB10s (gx10-9b99/a772/d33b.local) have no GitHub access — sync via
  git bundles over ssh (the established tempura workflow). NEVER stage
  multi-GB files in `/tmp` (tmpfs = RAM, it OOMs hosts).
- NEVER RUN MULTIPLE INSTANCES AT THE SAME TIME. CHECK AVAILABLE MEMORY
  before any run.
- Update this file in the same commit that adds a crate, module, or
  capability.

## Build & test

```sh
cargo test        # unit + proptest + in-process ring gates (no NIXL needed)
./scripts/run-verus.sh   # drift detection + all Verus modules (laptop-legal,
                         # capped; ~9 s)
cargo build -p dashi-train --features ???   # (no features yet; the nixl arm
                                           # arrives with cross-node DP)
```

**The production GPU config (dashi #4's flip, owner-ruled 2026-12-29):
GPU hosts (the GB10s, fishtank-class CUDA hosts) build and run
`--features cutile`** — every dashi-exp entry (run, det-gate, resume)
then auto-offloads the tiny-ternary batch step when a GPU is present,
falling back to the CPU path verbatim otherwise; `--no-gpu-offload`
forces the CPU arm. **The tinymlm batched arm joined the default with
the eval-path round's production flip (owner-ruled 2027-01-02 "flip to
the best option"): `Auto` runs the batched train step AND the batched
eval for tinymlm whenever a GPU is present** (silent CPU fallback —
a host capability; the explicit `--gpu-offload` keeps its FAIL-CLOSED
semantics for the anchor/det-gate arms). CPU-only hosts (the laptop)
build default — the
`cutile` feature needs the CUDA toolkit at build time and stays
default-off there BY DESIGN. THE IDENTITY GRAMMAR (the wiring round,
owner-ruled 2026-12-30 "Do all"): the OFFLOAD MODE remains a host
capability, never experiment identity — but the FEATURE FLAG is
identity-relevant for tiny-ternary since the wiring round: a
`--features cutile` build runs the bitexact polynomial attention/CE
constructions (rmsnorm is bit-identity-neutral), so a cutile-built
tiny-ternary run is a NEW experiment identity vs the libm-trained
standing records, and the standing records replay byte-identically
ONLY on feature-off builds. Cross-identity byte-comparisons are
meaningless by declaration; the GEN-2 identity (since the silu-glu
rung, 2026-12-30) extends the seam set to {attention, CE, silu-glu} —
its own preserved anchor (results/checkpoints-siluglu-tip/, shas in
results/siluglu-tip-anchor-shas.txt) is the byte-gate base for future
rounds' resume-tail replays — run on the GB10 class with a cutile
build; the wired-tip anchor (gen-1, {attention, CE}) stays preserved
as a record but no longer replays under the current build. The
bit-identity contract spans the offload arms within one identity:
the offloaded run is bit-identical to the same-identity CPU run
(det-gate ON≡OFF at smoke AND the arm shape; the gen-2 checksums
0x490866d13f1afa5b smoke / 0x5c76e1720e7e1cd8 arm). THE TINYMLM
IDENTITY (the identity-swap round, 2027-01-02, the master's
prioritization ruling): the same grammar — the M1a-M1c+flip tinymlm
identity's seam set was {MLGRU}; the swap extends it to
{MLGRU, silu-glu, softmax-CE} (the gen-2-mlm identity: the glu/ce
dispatch helpers in tinymlm.rs + the bitexact transcendentals in the
eval fold, BOTH arms under `cutile`); the M-series anchor
(results/eval-batch-rung/tinymlm-eval-anchor-shas.txt +
tinymlm-flipauto-anchor-shas.txt) is the OLD identity's record,
preserved — the NEW identity's own anchor
(results/eval-batch-rung/tinymlm-identity2-anchor-shas.txt) is the
replay base; cross-identity byte-comparisons are meaningless by
declaration, never by failure; feature-off builds keep libm verbatim
so the OLD identity replays byte-identically there.

The GB10 target: aarch64 + CUDA 13.5, sm_121. The cutile JIT path is
PROVEN on sm_121 (2026-12-22 probe: cold-cache compile+launch PASS;
tempura's tp-gpu2 effort already runs it there). tempura's
`sm_120a`-suffixed PTX modules are REJECTED on sm_121; plain
`.target sm_120` PTX loads+executes via driver JIT (compatibility path,
untuned, numerically unvalidated). Avoid the oxide-gemv backend.
