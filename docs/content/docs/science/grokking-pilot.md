+++
title = "The grokking pilot"
description = "The first science experiment: the canonical memorize-then-generalize transition on modular arithmetic, recorded as a bit-replayable trajectory."
weight = 40
template = "docs/page.html"

[extra]
toc = true
math = true
+++

This is the experiment the rig was built for. Grokking — the phase
transition where a small transformer first memorizes its training set and
then, long after the loss looks flat, abruptly generalizes — was
discovered by staring at training dynamics (Power et al. 2022). It is
exactly the kind of phenomenon a massively undersampled trajectory
reduces to an anecdote. dashi's bet is that a *complete*, bit-replayable
trajectory makes it a fact.

## The task

All pairs `(a, b) ∈ [0, 97)²`, label `(a + b) mod 97` — the canonical
setup. Each example is the 4-token sequence

```text
[a, b, '=', s]    s = (a+b) mod 97,  '=' = token 97,  vocab = 98
```

and the position of interest is index 2 (`'='`), whose next-token target
is `s`. The train/val split is a pure function of the pair:
membership is decided by a SplitMix64-style mix of `(pair id, split_seed)`
thresholded at a 0.4 train fraction (grokking needs a *low* train
fraction — 3,763 train pairs against 5,646 val pairs). The batch at step
`s` is a pure function of `(s, batch_seed)`. Nothing about the data
depends on wall-clock, hash order, or OS entropy.

## The rig

Everything routes through the existing gated machinery — the experiment
adds no new kernel math:

- `TinyModel` (d_model 128, 4 heads, 2 layers, d_ff 512, ~550k
  parameters), initialized from one recorded seed;
- mini-batch gradient accumulation: B = 64 pairs per step, fixed draw
  order, `d_loss = 1/B` per pair, element-ascending adds into one flat
  gradient buffer;
- ONE `dp_step` per step (combine → optimizer) with `LocalCombine` —
  the same code path the cluster runs;
- AdamW (lr 1e-3, β = (0.9, 0.999), ε = 1e-8, decoupled weight decay —
  the regularization load that makes grokking possible at all).

Evaluation every 250 steps on fixed deterministic subsamples: response-
position cross-entropy and argmax accuracy on 2,000 train / 3,000 val
pairs. Every eval point is appended to a CSV chronology; the full
parameter vector is checkpointed every 500 steps. Three subcommands gate
the experiment: `smoke` (200 steps, loss must fall — measured PASS, mean
batch loss 3.80 → 3.06), `det-gate` (the
first 500 steps run twice — per-step losses, eval records and derived
CSV text must be bit-identical — measured PASS), `run` (the pilot itself).

## The signature

The canonical signal to watch: train accuracy reaching ~100% while
validation sits near chance, followed — possibly many thousands of
steps later, with the training loss already flat — by an abrupt jump of
validation accuracy toward ~100%. The pilot logs the step indices where
each threshold first crosses: the memorization point and the grokking
point.

## The trajectory

Two arms ran, identical except for the one variable the science cares
about — decoupled weight decay. Both are bit-replayable from their
recorded config lines; checkpoints every 500 steps through the whole run.

**Arm 1 — the spec config (wd = 0.01), 30,000 steps, 3.8 steps/s
(2h12m wall, capped at 4 GB, niced):**

| step | train loss | train acc | val loss | val acc |
|-----:|-----------:|----------:|---------:|--------:|
| 0 | 4.632 | 0.008 | 4.644 | 0.012 |
| 500 | 4.238 | 0.092 | 4.815 | 0.012 |
| 1000 | 1.025 | 0.822 | 4.346 | 0.258 |
| 1500 | 0.061 | 0.998 | 4.181 | 0.400 |
| 2000 | 0.023 | 1.000 | 4.276 | 0.404 |
| 8000 | 0.004 | 1.000 | 4.862 | 0.412 |
| 16000 | 0.001 | 1.000 | 4.910 | 0.414 |
| 24000 | 0.001 | 1.000 | 4.736 | 0.414 |
| 30000 | 0.002 | 1.000 | 4.509 | 0.418 |

Memorization: step 1500 (train acc ≥ 99% — and by 1750 it is exactly
100% with training loss 0.03). Generalization to 90%: **never** — val
accuracy plateaus at ~41-42% and stays there for 28,000 steps with the
training loss flat at ~0.002.

**Arm 2 — the standard remedy (wd = 0.1), 30,000 steps, 4.1 steps/s
(2h02m wall):**

| step | train loss | train acc | val loss | val acc |
|-----:|-----------:|----------:|---------:|--------:|
| 0 | 4.632 | 0.008 | 4.644 | 0.012 |
| 1000 | 1.359 | 0.759 | 4.359 | 0.226 |
| 1500 | 0.110 | 0.995 | 3.901 | 0.393 |
| 8000 | 0.242 | 0.963 | 3.734 | 0.376 |
| 16000 | 0.008 | 1.000 | 3.055 | 0.418 |
| 24000 | 0.007 | 1.000 | 2.766 | 0.425 |
| 30000 | 0.010 | 1.000 | 2.282 | 0.452 |

Same memorization point (step 1500), same ~40% plateau in argmax
accuracy — but the validation *loss* falls without halt (4.58 → 2.28,
vs arm 1's stall at ~4.5) and val accuracy keeps creeping up
(41.8% → 45.2% at step 30k, still climbing at run's end). Ten× weight
decay buys real, ongoing generalization — just not the phase transition
within 30,000 minibatch steps.

## The verdict, honestly

**The canonical grokking signature was NOT observed in either arm.**
Memorization is textbook — train accuracy hits 100% at step 1750 with
validation still below 1-in-2. But in this rig the two thresholds never
separate the way the signature demands: val accuracy crossed 20-40%
*while* memorizing (the canonical "val < 20% at memorization" window
lasted fewer than the 250-step eval interval), and the ≥ 90% crossing
never arrived. What the record shows instead is a long, stable
partial-generalization plateau at ~42-45% — consistent with the known
intermediate solution class for modular addition: the model learns
something like `a + b` without exact wraparound, which is right on the
~50% of pairs where `a + b < 97` and wrong on the rest.

A clean negative is a result — and this one is *structured*: the
plateau's height, its stability across 28,000 steps, and the exact
effect of a 10× weight-decay change are recorded facts, not anecdotes.
The plausible explanations are all testable counterfactual arms, in the
expected cost class of the existing two: more steps (the wd = 0.1 arm's
val loss was still falling at 30k — the transition may simply be
farther out than a 6-hour laptop budget reaches at 64-pair minibatches);
lower train fraction (0.3); and full-batch steps (Power et al. train on
the entire split per step — our 30k steps × 64 pairs is ~510 epochs, at
the low end of the regime where grokking is reported). The checkpoint
stream means none of these arms needs a fresh instrument: each is one
flag away, and each can be diffed against the recorded twins parameter
by parameter.


## What the deterministic record buys

Whatever the verdict, the artifact is the same: a chronology whose every
point replays bit-for-bit from `results/grok-pilot.csv`'s recorded config
line, plus a dense checkpoint stream (every 500 steps) through the whole
transition. That is the [fossil
record](reproducible-formation/) the program calls for at the one moment
worth fossilizing: a phase transition. Because the run is deterministic:

- the trajectory can be *diffed* against a twin that differs in exactly
  one variable (weight decay, train fraction, seed) — the counterfactual
  physics of the transition;
- any step can be replayed from its checkpoint and inspected with
  tempura's trace machinery — [dashi trains, tempura
  inspects](the-loop/);
- the transition's step index is not "roughly step 1500, we think" — it
  is a recorded, reproducible fact about the experiment.

The follow-ups write themselves: counterfactual arms sweeping weight
decay (the standard remedy when generalization stalls), per-example loss
chronologies through the transition, and — once the checkpoint stream
meets tempura's replay — circuit-level inspection of the generalizing
solution at the moment it forms.
