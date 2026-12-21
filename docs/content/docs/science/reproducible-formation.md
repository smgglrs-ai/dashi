+++
title = "The reproducible-formation program"
description = "Weights are a program nobody wrote. Formation is the process nobody recorded. dashi is the instrument that records it."
weight = 10
template = "docs/page.html"

[extra]
toc = true
math = true
+++

## The two gaps

An interpretability view of deep learning starts from two observations
that the field mostly agrees on:

**The weights are a program nobody wrote.** A trained model's forward pass
is an interpreter — understood perfectly, every operation specified. The
weights are a program gradient descent found: no source code, no symbol
table, no modularity guarantee. White-box access is complete and
comprehension is nearly zero. The only general way to find out what the
artifact does is to run it.

**Formation is a computation nobody recorded.** Training is fully
mechanical — but the trajectory is massively undersampled. What persists
from a frontier run is a scalar loss per step and sparse checkpoints: a
one-dimensional projection of a billion-dimensional dynamical system. The
fossil record, seen through one rain gauge.

Interpretability research attacks the first gap (decompiling the artifact:
features, circuits, attribution graphs). It is much weaker on the second —
and the second is where the field's most striking phenomena live: grokking,
induction-head formation, capabilities emerging at scale. Those were
discovered by staring at training dynamics — in settings where the
dynamics could be captured at all.

## The bet

dashi's bet: at 10⁶–10⁸ parameters, the second gap can be *closed*, and
closing it makes the first gap cheaper to attack. The requirements:

1. **Complete recording.** Per-example loss chronology (every token's loss
   at every step it was seen), dense-enough checkpointing, recorded data
   order and seeds.
2. **Bit-reproducibility.** Any recorded run replays bit-identically. An
   observation about a trajectory is then a *fact about the experiment*,
   not about the run that happened to execute it.
3. **Affordable counterfactuals.** A "why" hypothesis costs a retrain.
   At small scale with a single node per arm, the cluster runs N
   hypotheses in parallel — each a deterministic twin of the others
   except for the one perturbed variable.

None of this is possible on a rig whose reductions are
arrival-order-dependent, whose data order is a hash-map artifact, or whose
checkpoints aren't comparable run-to-run. That is why determinism is the
product, not a nicety.

## What the rig looks like when complete

```text
corpus (documented, tokenized, seeded)
   → data pipeline (pure function of recorded params)
   → forward + backward (hand-written, order-faithful)
   → gradient combine (ring: order IS the schedule)
   → optimizer (bit-deterministic)
   → [checkpoint every N steps] [per-token loss chronology] [probe taps]
   → tempura: replay, instrument, diff
```

The **scale-transfer caveat**, stated honestly: methods built at 10⁷
parameters may not transfer to 10¹¹. Induction heads exist at every scale
(positive evidence); superposition and polysemanticity worsen with scale
(negative evidence). Nobody knows yet. The small-scale rig is the only
place per-hypothesis retrains are affordable — so it is where the methods
must be built — but the transfer assumption is the program's load-bearing
wall, and it is unproven.

## First targets

Two experiments where the literature gives anchor points:

1. **Grokking on modular arithmetic.** The canonical phase transition:
   memorization for thousands of steps, then sudden generalization. The
   original work inferred the transition from loss curves. dashi records
   the *whole trajectory* — when the generalizing circuit forms, which
   examples drove it, what a data ablation does to the transition point.
2. **Induction-head formation.** Replicate the known phase transition,
   then perturb: data order, mixture, seeds. The known result becomes a
   *baseline*; the ablation arms are the new science.

Both fit in hours on a single GB10 node. That is the point of the scale
choice: the instrument must be cheap enough to use every day.
