+++
title = "The first deterministic training run"
description = "A tiny LM, a flat parameter vector, and three gates that make the run a fact rather than an anecdote."
weight = 30
template = "docs/page.html"

[extra]
toc = true
math = true
+++

`dashi-model` is the first end-to-end assembly of the rig: a tiny
decoder-only LM whose every kernel, every reduction order and every seed
is already gated, wired by hand into a training loop that runs through the
same `dp_step` path the cluster will use. This article walks what it is,
what its gates prove, and why the whole thing is built around one flat
`Vec<f32>`.

## The model

`TinyModel` is deliberately minimal — the point is the wiring, not the
capacity:

```text
resid = embedding(tokens)
per layer:
    resid = resid + attn_out(RMSNorm(resid) → q/k/v → attention → out_proj)
    resid = resid + ffn_out(RMSNorm(resid) → gate/up → silu_glu → down)
logits = lm_head(RMSNorm(resid))
```

Pre-norm residual blocks, one fixed order, never varied. Every arrow is an
existing dashi-kernels block — attention (forward + exact adjoint), linear,
RMSNorm, SiLU-GLU, softmax cross-entropy — each already gated against
finite differences in `dashi-kernels`. The model adds **no new math**. What
it adds is the composition, and composition is exactly where a hand-written
backward can silently rot: a wire crossed to the wrong parameter produces
plausible numbers and a broken model.

Three orders in the composition are observable in f32 (IEEE 754 addition
is not associative — a different order is a different program), so they are
fixed in the source and pinned by gates:

- **residual add**: `resid_new = resid + block_out` — residual first
  operand;
- **residual split** (backward): `d_resid_in = d_resid_out + d_sublayer` —
  the residual-path contribution lands first, then the sublayer
  contribution, element-ascending;
- **loss aggregation**: position `t` predicts `tokens[t+1]`; the
  per-position losses sum over positions ascending, divided by the position
  count once.

Multi-input joins are fixed the same way: the q/k/v linears contribute to
the norm's gradient in q, k, v order (`(d_q + d_k) + d_v`), gate before up,
parameter gradients accumulate per position in ascending `t`. None of these
choices is *better* than another — each one simply has to be *the* choice,
forever.

## The flat ParamStore

Every parameter lives in one `Vec<f32>`, addressed through an ordered
manifest of named entries:

```rust
let store = ParamStore::from_specs(specs, seed);
// manifest order: tok_emb, then per layer attn_norm/wq/wk/wv/wo/
// ffn_norm/w_gate/w_up/w_down, then final_norm/lm_head
```

Initialization is a pure function of `(specs, seed)`: parameters drawn in
manifest order, storage order, uniform in `±init_scale` from one
`SplitMix64` stream. The fan-in convention is documented per weight type —
`1/√fan_in` for linear weights, `FanIn(1)` for RMSNorm gains, the GPT-2
`0.02` constant for the embedding.

The flat layout is what makes the training step compose. `dp_step` consumes
`(&mut params, &mut grads, combine, opt)`; the model's parameter vector IS
that `params` slice, and the gradient vector its backward produces IS the
`grads` slice:

```rust
let (loss, mut grads) = model.loss_and_backward(tokens, 1.0);
let mut params = model.params.data_mut();
dp_step(&mut params, &mut grads, &mut combine, &mut opt)?;
```

No repacking between the model view and the optimizer view — and when the
single-node `LocalCombine` is swapped for the ring collective, the model
layer changes not at all. The collective's determinism contract (every
rank holds the same bit-pattern after `combine`) composes with the
optimizer's (same inputs → same output bits) *because* both ends speak the
flat-vector language.

## The three gates

**Training smoke.** A tiny config (vocab 16, d_model 32, 2 heads, 2 layers,
d_ff 64, 16-token window) on a deterministic toy corpus — a repeating
16-token pattern drawn from `SplitMix64` — for 100 AdamW steps. Gate: final
loss < 0.6 × initial. Measured: 2.79 → 0.0016. The pattern is memorized,
which is the point: the full pipeline (embedding → attention → FFN → head →
loss → backward → combine → optimizer) moves real gradients to real
parameters and the loss actually descends.

**Bit-determinism.** The full training run twice from the same seed and
config. Gate: every per-step loss bit-identical (`to_bits()`) at *every*
step, and every parameter vector bit-identical at every step. This is the
product's acceptance test: a run is replayable, so an observation about a
trajectory is a fact about the experiment, not about the execution that
happened to occur.

**End-to-end gradient check.** Central finite differences of the *full*
loss in f32 (h = 10⁻²) against the hand-wired backward, at 13 parameter
indices spread across every block type — embedding rows, norm gains,
q/k/v/out projections, gate/up/down, lm_head, in both layers. The per-block
math is already FD-gated in `dashi-kernels`; this gate catches *wires*:
a gradient routed to the wrong parameter fails it outright, and crossed
wires between same-shaped parameters show up as sign flips. Measured worst
case: 1.75 × 10⁻³ relative error — sitting comfortably inside the ~5 × 10⁻²
band that f32 finite differences make workable.

Together: the smoke gate says the pipeline learns; the determinism gate
says the learning is *recordable*; the FD gate says the thing being
recorded is the gradient we meant.

## The chronology

`train(config, corpus, steps, params) -> Vec<f32>` returns the per-step
loss measured *before* each update — the beginning of the fossil record the
[reproducible-formation program](reproducible-formation/) calls for. The
rain-gauge upgrade has since landed: `train_with_capture` records the
per-step, **per-position** losses (`TinyModel::loss_per_position`, length
T−1, positions ascending) alongside the mean — and the mean is *computed
from* the per-position vector by the shared fixed reduction (sum ascending,
divide once), so the aggregate and the fossils underneath it are one
computation that can never drift apart.

That is also what [dashi trains, tempura
inspects](the-loop/) consumes: a checkpointed `ParamStore` plus its
recorded seeds is a complete recipe; tempura's replay machinery can load
it, trace it, and diff it against a twin trained under a one-variable
perturbation.

## Checkpoints: `run-<seed>/` (DSHK v2)

`train_with_capture(config, corpus, seq_len, steps, params, schedule)`
runs the same per-step op sequence as `train` — gated bit-identical on a
corpus that is exactly one window — but every batch comes from
`dashi-data`'s `CorpusBatcher` (batch *i* is a pure function of
`(corpus, seq_len, i)`, wrapping at epoch boundaries by modular
arithmetic), and per `CheckpointSchedule::every(n)` it writes a `DSHK`
v2 checkpoint. The v1 format stored the whole chronology prefix inside
every file — O(K²) duplication across a run; v2 keeps each file
model-only (config + raw parameter bits + a *range reference*) and moves
the fossil record to one append-only sidecar log per run,
`run-<seed>/chronology.dshl`, that every checkpoint references by
`(first_step, count)`. A sparse resume schedule
(`with_resume_every(m)`) additionally writes `resume-<n>.dshk` files
carrying the AdamW moments as raw f32 bits plus the step count — the
state `resume_with_capture` reloads to continue a run
**bit-identically** (the format's headline gate: an uninterrupted 0→2N
run and a stop-at-N, reload-in-a-fresh-process, continue-to-2N run agree
in every loss bit, every parameter bit, and the next checkpoint's
bytes). Identical runs write byte-identical files, logs, and manifests;
a truncated or corrupt file is rejected with an error — a half-written
checkpoint is a filesystem fact the rig reports, never a panic. At
launch — before step 1 — the driver writes the run's BOM manifest
(`manifest.txt`, atomically): config identity, dataset hash, host facts,
and the host-class fingerprint the replay gate tests.

## What is deliberately missing

One sequence per step, one rank. Each is a follow-up with its own gates:
cross-node DP by swapping `LocalCombine` for the ring collective;
activation snapshots and probe taps on top of the recorded chronology.
The first run's job was to prove the spine — and the spine holds.
