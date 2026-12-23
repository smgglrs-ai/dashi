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

*(Correction recorded after the inspection round: the plateau reading in
this section — "consistent with the known no-carry partial solution" —
was refuted by the carry/no-carry dissection of the regenerated
grok-long stream: both classes sit at the plateau together. The
frac-0.3 arm's plateau was not dissected (its stream is gone);
determinism makes re-running it for inspection a pure cost decision.
See [Inspecting the transition](transition-inspection/).)*

## Round 2 — the two follow-up arms (2026-12-22)

The two recorded follow-ups ran as a second round, same rig, same
seeds, same fixed eval subsamples — each arm changes exactly one
variable against the pilot's wd = 0.1 trajectory. Both ran
concurrently, capped (MemoryMax = 4G) and niced under a hard
wall-clock deadline; the determinism gate was re-run first at each
arm's flag values (`det-gate` now takes the same flags as `run`:
2 × 300 steps, per-step losses + eval records bit-identical, PASS for
both configs).

**Arm 3 — `grok-tf03` (train_frac = 0.3), 30,000 steps, 2h17m.** The
literature's strongest lever: less training data should force the
generalizing solution (with only 2,822 train pairs, memorization is
cheap and generalization pressure is maximal).

| step | train loss | train acc | val loss | val acc |
|-----:|-----------:|----------:|---------:|--------:|
| 0 | 4.641 | 0.010 | 4.636 | 0.011 |
| 500 | 3.290 | 0.347 | 4.813 | 0.054 |
| 1000 | 0.155 | 0.991 | 4.641 | 0.286 |
| 2000 | 0.035 | 1.000 | 4.728 | 0.296 |
| 10000 | 0.009 | 1.000 | 4.525 | 0.298 |
| 20000 | 0.006 | 1.000 | 4.403 | 0.300 |
| 30000 | 0.005 | 1.000 | 3.915 | 0.309 |

**Negative — and the plateau moved the wrong way.** Memorization came
*earlier* (step 1000 vs 1500: fewer pairs to fit), and validation
plateaued at ~30-31% — *below* the frac = 0.4 arm's 42%, not above it.
Both plateaus sit under the ~50% no-carry ceiling, so neither arm's
partial solution even fully implements `a + b` without wraparound; with
a third less training data the model settled into an even weaker
partial solution and stayed there for 29,000 steps. Lower train
fraction, at this batch size and step budget, does not buy the
transition — it buys a lower plateau.

**Arm 4 — `grok-long` (60,000 steps, train_frac = 0.4).** The
pilot's wd = 0.1 arm extended 2× past its budget: its first 30,000
steps are bit-identical to the recorded `grok-wd01` trajectory
(verified by diff — a free cross-run determinism check on the real
config), then continues to 60,000.

| step | train loss | train acc | val loss | val acc |
|-----:|-----------:|----------:|---------:|--------:|
| 30000 | 0.010 | 1.000 | 2.282 | 0.452 |
| 32500 | 0.008 | 1.000 | 2.211 | 0.464 |
| 37500 | 0.063 | 0.996 | 1.918 | 0.519 |
| 40000 | 0.007 | 1.000 | 1.172 | 0.687 |
| 42500 | 0.004 | 1.000 | 0.449 | 0.903 |
| 45000 | 0.004 | 1.000 | 0.040 | 0.994 |
| 50000 | 0.003 | 1.000 | 0.016 | 0.999 |
| 60000 | 0.003 | 1.000 | 0.004 | 1.000 |

**The transition fired.** Training loss flat at ~0.007 and train
accuracy 100% since step 1750, validation parked at 41-48% for
28,000 steps — then the S-curve: 51.9% at 37,500, 68.7% at 40,000,
84.5% at 41,500, **90.3% at 42,500** (the ≥ 90% crossing), 99% by
44,000, 100% at run's end (val loss 2.18 → 0.004 through the same
window). This is the canonical memorize-then-generalize phenomenon of
Power et al. — abrupt, late, on top of a training loss that has been
flat for tens of thousands of steps — and every point of it is
bit-replayable from the config line. One formality still separates it
from the analyzer's *strict* signature (memorization must occur while
val < 20%): in this rig validation crossed 39% during memorization
itself, inside one 250-step eval interval, so the strict flag reads
"not observed" even though the transition itself is unambiguous. At
the pilot's 30k horizon the arm sat at 45.2% val accuracy, val loss
still falling — the round-2 answer is that the transition was simply
~12,500 steps past the budget.

The weight decay was load-bearing: arm 1 (wd = 0.01) sat on a ~4.5
val loss that was *rising*, not falling, for its last 25,000 steps —
that trajectory was not "transition, later"; it was parked. The
10×-decay arm was already inside the grokking regime at 30k; it just
needed the extra 30,000 steps to arrive.

## The verdict after two rounds

Two rounds, four arms, one transition — and the levers are now
recorded facts rather than literature priors:

- **More steps is the lever** (for wd = 0.1): doubling the budget
  moved the arm from a 45% plateau to 100% validation, with the
  transition centered at steps 37,500-42,500.
- **Lower train fraction is not** — at this batch size (B = 64) and
  budget, frac = 0.3 memorized *earlier* and plateaued *lower* (~31%
  vs ~42%). The lever the literature reports operates in the
  full-batch regime, not the small-minibatch one this rig ran.
- The strict 20%-window signature has still never fired in this rig;
  the 250-step eval interval is too coarse to catch a sub-20%
  validation state during this model's fast memorization. The
  *substance* of grokking — abrupt late generalization on a flat
  train loss — is now a recorded artifact either way.

The next recorded follow-ups write themselves. The batch regime is the
one structural difference left vs Power et al.: full-batch steps
(the whole 3,763-pair split per step, no minibatch noise) — at this
rig's measured ~256 pairs/s that is ~15 s/step, so the honest version
is a smaller-p dataset where full batches fit the laptop budget, or a
batch-size sweep (64 → 512 → full) at fixed wall-clock to see the
transition step move. And the checkpoint stream through the transition
(every 500 steps, 37.5k-45k) is now exactly the fossil record the
[dashi trains, tempura inspects](the-loop/) loop calls for: the
moment the generalizing solution forms, frozen every 500 steps, ready
for circuit-level inspection of what replaced the no-carry partial.

## Round 3 — the batch-regime arm (B = 512)

The recorded follow-up after round 2: the batch regime, "the one
structural difference left vs Power et al." The question it answers is
sharp: **is the transition epoch-driven or step-driven?** At B = 64 the
S-curve fired at step 42,500 ≈ 723 epochs. Scaling the batch to
B = 512 (same split, same seeds, same wd = 0.1, same lr) makes each
step cover 8× the data, so the two hypotheses separate cleanly:

- **epoch-driven**: the transition lands at ~723 epochs again —
  3763 pairs / 512 per step = 7.35 steps per epoch → **~5,300 steps**,
  about 3 hours on this laptop;
- **step-driven**: it lands at ~42,500 steps again — beyond any
  affordable budget at ~2 s/step, but detectable on the way: the B = 64
  arm's val *loss* was already in monotone decline at matched steps,
  and the B = 512 arm should track it.

The batch draw order is unchanged by B — the SplitMix64 stream per step
is B-independent, so every B = 512 batch is *prefixed* by the B = 64
batch's 64 draws — and a new `--batch-size` flag exposes the knob
(defaults untouched). Determinism was re-gated at the arm's flag values:
`det-gate --batch-size 512 --wd 0.1` — 2 × 300 steps, per-step losses
and eval records bit-identical, PASS.

**Arm 5 — `grok-b512` (wd = 0.1, train_frac 0.4, B = 512, same
seeds), 10,000 steps recorded in 5h51m under the hard 6-hour deadline**
(the box was shared with a concurrent training run; 2.0-2.4 s/step,
niced, MemoryMax = 4G; the run requested 11,000 steps and the deadline
truncated it — the `analyze` path, designed for exactly this):

| step | epochs | train loss | train acc | val loss | val acc |
|-----:|-------:|-----------:|----------:|---------:|--------:|
| 0 | 0 | 4.632 | 0.008 | 4.644 | 0.012 |
| 250 | 34 | 1.252 | 0.874 | 4.121 | 0.287 |
| 500 | 68 | 0.036 | 1.000 | 3.875 | 0.412 |
| 1000 | 136 | 0.013 | 1.000 | 4.010 | 0.412 |
| 3000 | 408 | 0.005 | 1.000 | 4.009 | 0.413 |
| 5500 | 749 | 0.002 | 1.000 | 4.027 | 0.412 |
| 8000 | 1090 | 0.002 | 1.000 | 4.002 | 0.413 |
| 10000 | 1361 | 0.002 | 1.000 | 4.003 | 0.412 |

**The transition did not fire — and the answer is "neither", which is
the more interesting finding.**

- **Epoch-driven is refuted.** The epoch-matched point (723 epochs =
  step ~5,300, where B = 64 crossed 90%) came and went with val parked
  at 41.2%. The arm ran to **1,361 epochs — 1.9× the epoch count at
  which B = 64 transitioned — and validation never left the no-carry
  plateau** (41.2% ± 0.2% from step 500 to 10,000).
- **Step-driven is refuted too.** Through the early plateau the
  matched-step trajectories are nearly congruent (val loss 4.009 vs
  4.008 at step 3000, val acc within 1%) — but by matched step 10,000
  the B = 64 arm's val loss had fallen to 3.42, en route to 2.28 at
  30k, while the B = 512 arm's is **flat at ~4.00 for 9,500 steps**.
  The slow, monotone val-loss decline that was the visible precursor
  of B = 64's transition is *absent* at B = 512 — this arm is not "the
  same trajectory, needing more steps". Its flat val loss is closer in
  character to the parked wd = 0.01 arm than to its own wd = 0.1 twin.
- Memorization itself moved the *opposite* way: step 500 (68 epochs)
  vs B = 64's step 1500 (25 epochs) — earlier per step, later per
  epoch. Batch size is not a passive data-throughput knob in these
  dynamics; it moves memorization and generalization in different
  currencies.

Honest scope: a transition at some point past 10,000 steps cannot be
excluded by a truncated run. But the precursor evidence says the arm
is not late — it is parked differently. At fixed lr, 8× the batch
changes the noise-to-weight-decay operating point of every AdamW
update (the classic batch-scaling coupling: equivalent dynamics
require lr scaled by ~batch or ~√batch), and the recorded B = 64/wd
= 0.1 point was evidently tuned — by accident of the pilot's defaults
— into the grokking regime, while B = 512 at the same lr/wd sits
outside it.

The recorded next follow-ups: the **batch-scaling recipe** — B = 512
with lr rescaled (√8 ≈ 2.8× or linear 8×), the literature's own
answer to "is batch passive"; intermediate batches (B = 128, 256) at
fixed lr to bracket the transition-step scaling law; and full-batch on
a smaller-p dataset (the Power et al. regime proper). Artifacts:
`results/grok-b512.{csv,log}` + the 10,000-step checkpoint stream
(git-ignored, 43 MB) + `results/grok-detgate-b512.txt`.

## Round 4 — the batch-scaling arms (B = 128, 256, and lr-rescaled 512)

Round 3's two recorded follow-ups ran together as one round, on the
program's default experiment host (fishtank — the laptop is dev + smoke
gates only). Three arms, same split/seeds/wd = 0.1/frac = 0.4 as every
arm since round 1, changing only the batch size and, in one arm, lr:

- `grok-b128` — B = 128, lr 1e-3, 45,000 steps (1,532 epochs) — brackets
  the scaling law between B = 64 and B = 512;
- `grok-b256` — B = 256, lr 1e-3, 22,000 steps (1,496 epochs);
- `grok-b512-lrsqrt8` — B = 512, lr 2.83e-3 (the √8 batch-scaling
  recipe), 12,000 steps (1,633 epochs).

Host-class discipline: these arms are **fishtank-class** (x86_64,
glibc 2.44, rustc 1.99.1 — recorded in every CSV header comment since
this round; the fingerprint canary does not exist yet, so the raw facts
are the record). Their comparisons to the B = 64/512 laptop arms are
band-class — "does the transition fire, at roughly what step/epoch" —
never bit-equality. Each arm's config was det-gated ON fishtank first
(2 × 300 steps, per-step losses + eval records bit-identical: PASS × 3,
~0.31 / 0.58 / 1.33 s/step at B = 128 / 256 / 512).

**Both intermediate batches transitioned — and the scaling law bends.**

| B | lr | transition step | transition epochs | vs B = 64's 723 |
|:-:|:-:|:-:|:-:|:-:|
| 64 (laptop) | 1e-3 | 42,500 | 723 | 1.00× |
| 128 | 1e-3 | **21,000** | 714 | 0.99× |
| 256 | 1e-3 | **17,500** | 1,190 | 1.65× |
| 512 (laptop) | 1e-3 | none ≥ 10,000 | (1,361) | parked |

The fixed-lr answer is *neither a step law nor an epoch law*: from
B = 64 to B = 128 the transition is epoch-driven almost exactly (local
exponent 1.02 — 42,500 → 21,000 steps for 2× the batch, 723 vs 714
epochs, a 1.2% agreement that happens *across host classes*), then it
bends hard: 128 → 256 drops the local exponent to 0.26 (steps fall only
1.2× for 2× the batch; the arm needs 1.65× the epochs), and at 512 the
transition is gone. The precursor tells the same story progressively:
B = 64 and B = 128 show the monotone val-loss decline from the
memorization plateau onward, at B = 256 the val loss sits FLAT at
~3.8-3.9 for the first ~11,000 steps (748 post-memorization epochs)
before the decline begins, and at B = 512 fixed-lr it never begins.
**Growing the batch at fixed lr stretches the parked phase until it
engulfs the budget** — a critical batch sits between 256 and 512 at
this lr/wd operating point.

| arm | memorization | val @ plateau | precursor | S-curve | final val |
|:-|:-:|:-:|:-|:-|:-:|
| b128 | step 1,000 (34 ep) | 41-42%, loss 3.86→3.32 falling | present from start | 47.8% @ 17.5k → 97.9% @ 21k | 99.9% @ 45k |
| b256 | step 500 (34 ep) | 41-42%, loss flat ~3.9 to 11k, then falling | **delayed 748 ep** | 65.9% @ 16k → 91.1% @ 17.5k | 98.8% @ 22k |
| b512-lrsqrt8 | step 500 (68 ep) | 41-42%, loss 4.93 → 3.20 falling | **restored** (vs flat 4.00 fixed-lr) | none by cutoff | 41.4% @ 12k |

**The lr-rescale answer: the batch-scaling recipe revives the
precursor, not (yet) the transition.** At B = 512 with lr 2.83e-3, the
val loss falls monotonely 4.93 → 3.20 from step 1,000 — the exact
B = 64-class precursor that fixed-lr B = 512 lacks (flat at ~4.00 for
9,500 steps). But the S-curve had not fired by the 12,000-step cutoff
= 1,633 epochs, 2.26× the 723-epoch mark where B = 64 crossed. The arm
is *en route, not parked* — qualitatively the third regime in the
round-3 trichotomy. Honest scope: at the late-phase decline slope
(~0.13 val-loss per 1,000 steps) and the val-loss level where the
other arms' S-curves ignite (~2.4-3.1), extrapolation puts the
transition ~5-7k steps past the cutoff; that is a recorded follow-up
(extend the arm), not a claim.

Memorization moves the same way round 3 found at B = 512: step 1,500
(B = 64) → 1,000 (B = 128) → 500 (B = 256 and 512) — earlier per step,
later per epoch (25.5 → 34 → 34 → 68 epochs). Batch size accelerates
memorization sub-linearly while it *retards* generalization — the two
dynamics respond to the noise-to-weight-decay operating point in
opposite directions.

Fishtank per-step calibration (all three arms concurrent, niced, 4 GB
caps; ~2.6-2.7 ms per pair fwd+bwd with eval amortized in):

| arm | steps | wall | s/step |
|:-|:-:|:-:|:-:|
| b128 | 45,000 | 4h18m | 0.342 |
| b256 | 22,000 | 4h08m | 0.670 |
| b512-lrsqrt8 | 12,000 | 4h26m | 1.306 |

That is ~1.5× the laptop's per-core rate on this workload (256 vs
~380 pairs/s) — a first real data point for the capacity planner's
host-class table.

The recorded next follow-ups: extend `b512-lrsqrt8` to ~20,000 steps
(the transition is extrapolated inside that budget); the linear 8× lr
rescale as the other branch of the recipe; a B = 384 arm to bisect the
critical batch at fixed lr; the wd sweep and full-batch-on-smaller-p
arms unchanged from round 3. Artifacts: `results/grok-b128.*`,
`grok-b256.*`, `grok-b512-lrsqrt8.*` (CSV + log + stdout verdict each),
`results/grok-detgate-b{128,256}.txt` +
`grok-detgate-b512-lrsqrt8.txt`, and the fishtank driver
(`results/grok-scaling-driver.sh`) + its log; the three checkpoint
streams (every 500 steps, ~350 MB) stay on fishtank — regenerable from
the config lines, and the b128/b256 streams pass through both
transition windows for future inspection.

## Round 5 — the B=512 extension and the B=384 bisect (2026-12-23)

Round 4's two recorded follow-ups ran as one overnight round on fishtank,
concurrently with the TinyMLM rung-1 arms (four single-threaded runs,
each under a 4 GB cap, niced, with a hard wall-clock timeout sized so
nothing ran past the session deadline — the designed truncation path):

- `grok-b512-lrsqrt8-20k` — the round-4 B=512 √8-lr arm extended from
  12,000 to 20,000 steps at the same config (B=512, lr 2.83e-3, wd 0.1,
  frac 0.4), chasing the extrapolated transition at ~17-19k steps;
- `grok-b384` — B=384, lr 1e-3, wd 0.1, 20,000 steps (~2,039 epochs):
  the critical-batch bisect between B=256 (transitions) and B=512
  (parked at fixed lr).

Both arm configs det-gated on fishtank first (2 × 300 steps,
bit-identical PASS; 1.224 s/step at B=512, 0.952 at B=384 — the
interpolation lands exactly on the round-4 rate curve). **Prefix
congruence**: the extension's first eval rows are bit-identical to the
round-4 arm's committed CSV (constant-lr means `--steps` changes nothing
before the old cutoff) — re-verified across the full 12k-step overlap
after the run.

**The b512 extension: truncated mid-S-curve — the round-4
extrapolation confirmed in flight.** The deadline cut the arm at
15,500 steps (2,108 epochs; the designed truncation path — `analyze`
recovers the verdict from the CSV). The full-overlap prefix
congruence check passed first: every eval row through the round-4
12,000-step cutoff is BIT-IDENTICAL to the committed
`grok-b512-lrsqrt8.csv` (49 rows) — constant-lr means `--steps`
changes nothing before the old cutoff, and the cross-run determinism
is free-verified at full scale. Then the new territory: the val-loss
precursor decline continued past the cutoff (3.20 → 2.31 @ 14,750)
and **the S-curve ignited inside the observed window** — val acc
45.4% @ 15,250 → **55.1% @ 15,500** (val CE 1.72, one 250-step
interval), the exact ignition shape the other arms show ~2.5-3.5k
steps before their 90% crossings. The transition itself was NOT
observed (truncation), but the extrapolated crossing moves from
"~5-7k past the cutoff, estimated" to "ignition RECORDED at ~15.3k;
crossing ~17-17.5k, same shape class as B=256/384". Honest verdict:
**en route, mid-S-curve at the deadline** — the √8-lr rescale arm
generalizes; the transition is a recorded follow-up (a fresh
0→20k+ run — grok arms have no resume capability yet; the trajectory
is deterministic, so re-running reproduces the prefix bit-for-bit).

**The b384 bisect: TRANSITIONED at 19,000 steps = 1,938 epochs —
the critical batch narrows to (384, 512).** The arm completed its
full 20,000-step budget (5h10m wall) just inside the deadline:
memorization at step 500 (val 40.6% there), the precursor ABSENT
through ~13,000 steps (val CE flat ~4.0 — later than B=256's 11k
turn), then decline 13k→17k and the cliff: 45.7% @ 17k → 83.3% @
17.5k → **97.4% @ 19k**, final **98.4% val / CE 0.097 @ 20k**. The
bending law gets its fourth point:

| B | lr | transition step | transition epochs | vs B=64's 723 |
|:-:|:-:|:-:|:-:|:-:|
| 64 (laptop) | 1e-3 | 42,500 | 723 | 1.00× |
| 128 | 1e-3 | 21,000 | 714 | 0.99× |
| 256 | 1e-3 | 17,500 | 1,190 | 1.65× |
| **384** | 1e-3 | **19,000** | **1,938** | **2.68×** |
| 512 | 1e-3 | none ≥ 10,000 | (1,361) | parked |
| 512 | √8·1e-3 | ignition @ ~15.3k, truncated @ 15,500 | (2,108) | en route |

The 256→384 local exponent: steps 17.5k → 19k (+8.6% for 1.5× the
batch — the step law is nearly flat now, exponent 0.21) while epochs
grow 1.63× (superlinear). Batch size accelerates memorization
sub-linearly (step 500 at both 256 and 384) while retarding
generalization super-linearly in epochs — the noise-to-wd operating
point keeps bending until, at B=512 fixed-lr, the parked phase
engulfs the budget. **The critical batch at lr 1e-3 sits in
(384, 512)** — and the b512 ignition at 2,108 epochs under the √8
rescale says the lr term, not the batch term, is what moves it.

Fishtank per-step calibration (both batch arms concurrent with the
two TinyMLM arms through their first ~4.5 h): **0.93 s/step @ B=384
(5h10m / 20k), ~1.23-1.25 s/step @ B=512** (306-311 s per 250-step
eval interval in the tail; truncated at 15,500 in the 5h22m
deadline) — with the TinyMLM arms at 0.200 s/step, the round's
four-way concurrent load matches the round-4 rate curve within ~5%.

The recorded next follow-ups: the b512 crossing itself (fresh run to
~20k, or resume-grade porting of the grok stream — DSHK v2's resume
exists, the grok arms predate it); the linear 8× lr rescale (0.008)
as the other branch of the recipe; B=448 as the next bisect point if
the bracket needs tightening; and the unchanged round-3/4 items (wd
sweep, full-batch on smaller-p, Fourier-mode decomposition of the
l1.ffn readout — the b384/b512 streams now add two more
transition-window fossil records for the cross-batch inspection
comparison, once inspect's plan loader generalizes past grok-long).

## What the deterministic record buys

Whatever the verdict, the artifact is the same: a chronology whose every
point replays bit-for-bit from its recorded config line
(`results/grok-pilot.csv`, `grok-wd01.csv`, `grok-tf03.csv`,
`grok-long.csv`, `grok-b512.csv`, `grok-b128.csv`, `grok-b256.csv`,
`grok-b512-lrsqrt8.csv` — the last three with their host class in the
header), plus a dense checkpoint stream (every
500 steps) through the whole transition. That is the [fossil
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

## Round 6 — the b512 crossing and the recipe (2026-12-23)

The round-5 extension truncated mid-S-curve at 15,500 steps (ignition
recorded, val 45→55%); this round's `b512-cross` arm re-ran the same
config at finer eval resolution (every 125 steps) with a 20k budget —
and captured the full transition shape before its timeout:

| phase | steps | val acc |
|---|---|---|
| memorization | 500 | ~41% (the plateau, reached immediately) |
| precursor decline | 500 → 15,000 | CE 4.0 → 2.3 (monotone fall) |
| **ignition** | **15,375** | **45.4% → 53.4%** (one eval interval) |
| consolidation | 15,500 → 18,000 | 53–63% (oscillating, drifting down) |
| **final climb** | **18,125 → 18,375** | **56.3% → 75.0% → 82.5%** |
| timeout | 18,875 | 80.7% final (CE 0.83) |

The 90% threshold was not reached before the budget ended — the
completion is a follow-up run away — but the transition's shape is
unambiguous and fully captured: a three-stage S-curve with a
consolidation phase between ignition and the final climb that the
coarser eval grid of earlier rounds never resolved. **The prefix
congruence gate passed bit-exactly**: all 49 of the round-4 arm's eval
rows (steps 0–12,000) are byte-identical in this run's record — a free
cross-run determinism check on the real config.

The recipe point: the B=512 √8-lr arm transitions at ~15,400 steps
(≈2,090 epochs — **2.9× B=64's 723-epoch mark**, even with the
rescale). The `b512-lin8` arm (linear 8× lr) ran its full 15k budget
with NO transition: val 42.6% final, val CE flat ~3.4, and an unstable
training trajectory (train CE spiking mid-run). **√8 is the right
rescale; linear 8× is too hot** — it destabilizes without igniting.
The batch-scaling cost is real and large: even correctly rescaled,
B=512 needs ~3× more epochs than B=64 to grok, placing the total
compute at ~24× B=64's per-transition compute (8× batch × 3× epochs).

Recorded follow-ups: the 90%+ completion run (fresh, or a v2-stream
resume arm), the B=448 bisect if the bracket tightens, and the
transition-window inspection of the cross arm's stream (its S-curve is
the finest-sampled transition in the record — the consolidation phase
is new territory for the Fourier and SVD analyses).
