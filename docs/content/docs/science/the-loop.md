+++
title = "dashi trains, tempura inspects"
description = "A deterministic trainer feeding a deterministic inspector — the closed loop nobody has end-to-end."
weight = 20
template = "docs/page.html"

[extra]
toc = true
+++

tempura proves the interpreter: every kernel verified, every forward pass
bit-replayable, every trace queryable and diffable. dashi proves the
trainer on the same terms. Put them together and something new exists: a
formation→inspection pipeline where **nothing between the two ends ever
changes the bits**.

## The loop

```text
        dashi                                   tempura
   deterministic training          deterministic replay & instrumentation
  ┌────────────────────────┐      ┌─────────────────────────────────┐
  │ seeds + sharding        │      │ load checkpoint                 │
  │ order-faithful backward │ ───> │ trace the forward               │
  │ ring gradient combine   │ ckpt │ diff two checkpoints            │
  │ bit-deterministic AdamW │ ───> │ replay any step, bit-identical  │
  └────────────────────────┘      └─────────────────────────────────┘
          ^                                      │
          └────────── ablation hypothesis ───────┘
```

Each arrow is where most of the field's reproducibility leaks. A PyTorch
checkpoint loaded into a different runtime is "a similar model." An
observation made during a nondeterministic analysis run is "something that
happened once." In the dashi–tempura loop, the checkpoint that formed *is*
the checkpoint you replay, and the observation you made *is* the one you
get back next time.

## What each side contributes

**From tempura (inference side):**
- `InferenceTrace` — structured, queryable, diffable records of forward
  passes
- the DualPipeline pattern for comparing implementations
- a verified kernel stack so the inspection itself is trustworthy

**From dashi (training side):**
- checkpoints with recorded provenance: seeds, data order, world size,
  step indices — enough to *regenerate* the trajectory, not just load it
- per-token loss chronology: the training-time view of every example
- ablation arms: the same rig with one variable perturbed

## The concrete first experiments

1. **Checkpoint diff across a phase transition.** Train the modular
   arithmetic model through the grokking transition; load consecutive
   checkpoints into tempura; diff traces at matched probe inputs. Where in
   the network does the pre/post-transition behavior diverge first? The
   training-side chronology says *when*; the trace diff says *where*.
2. **Data ablation with trace attribution.** Retrain with one data source
   removed; replay both models on the probe set; attribute the behavioral
   delta to layers/blocks via trace diffs. The counterfactual is
   bit-reproducible on both sides.
3. **World-size scaling, honestly.** The same experiment at N=1, 2, 3 —
   identical within each world size (bit-exact), compared *across* world
   sizes in measured tolerance bands. What looks like a training effect
   and is only a reduction-order effect becomes distinguishable — a
   control most of the literature cannot run.

## Why this matters more than either side alone

Interpretability findings are facts about artifacts; artifacts are
produced by processes. A field that can't reproduce its processes can't
falsify its findings about their products. The loop closes that: the
process is replayable, the product is inspectable, and the two are
connected by a chain of bit-identical steps.

That is the whole thesis of dashi, compressed into one diagram: **make
the cauldron reproducible, and the artifacts become science.**
