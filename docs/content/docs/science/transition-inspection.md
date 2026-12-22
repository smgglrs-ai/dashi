+++
title = "Inspecting the transition"
description = "The first run of the dashi-trains-tempura-inspects loop: regenerating the grokking trajectory bit-identically, then dissecting the transition-window checkpoints — and finding that the S-curve is NOT a carry-switch."
weight = 50
template = "docs/page.html"

[extra]
toc = true
math = true
+++

The grokking pilot left the loop's opening move on the board: a recorded
transition (validation 41-48% → 90.3% at step 42,500 → 100%) whose
checkpoint stream had been lost to a worktree cleanup — the CSVs and logs
committed, the multi-GB `.bin` files git-ignored and gone. This is the
session where determinism pays for itself: the trajectory was regenerated
from its recorded config line alone, the fossil record rebuilt, and the
transition inspected checkpoint by checkpoint. Two headlines. First, the
**replay gate**: the regenerated chronology is *byte-identical* to the
recorded one. Second, the inspection **refuted the expectation** — the
transition is not a carry-switch, and the plateau it lifts was never the
no-carry solution at all.

## The replay gate

`grok-long` is the 60,000-step, wd = 0.1 arm — the one where the
transition fired. Its identity fits in one line (recorded in the CSV
header): p = 97, train_frac 0.4, seeds for split/batch/model, B = 64,
eval every 250, checkpoints every 500. Re-running exactly that config
produces a chronology whose every byte — header comments, all 241 eval
records, every printed digit — must equal the committed
`results/grok-long.csv`.

It does: **10,419 bytes, zero diff** (SHA-256
`661ff3db…a30a3`, both files), 5h02m wall under a 4 GB cap, niced,
concurrent with another agent's training on the same box. And this time
the checkpoint stream was kept: 120 checkpoints, every 500 steps,
`results/checkpoints-grok-long/` (git-ignored, ~265 MB). A run whose
record was lost was rebuilt from its config line alone. That is the
whole bet of the rig — "every observation about a trained artifact is a
fact about the artifact, not about the run" — cashed at full scale.

## The harness

Everything below runs on the regenerated stream through
`dashi-exp inspect`, a new harness whose every output is a pure function
of (recorded seeds, checkpoint bytes): two runs produce identical files
(gate: re-run on the real stream, identical SHA-256 on all six outputs).

Three probes reuse the *training* forward — `TinyModel::forward_probe`
is the same forward pass with the intermediates surfaced
(`x_in → x_attn → x_out` per layer), bit-identical to `forward` by
construction and unit-gated, and the attention probabilities come from
the attention kernel's own row-softmax (`attention_row_probs`, made
public) — never a reimplementation. Probe sets are pure functions of one
recorded seed (`0x1AF_D05E`): 500 carry + 500 no-carry validation pairs
for the behavioral analyses, 128 mixed pairs for localization, 8 carry
pairs for attention.

## Finding 1 — the transition is NOT a carry-switch

Modular addition has a famous partial solution: compute `a + b` without
wraparound. That is correct exactly on the ~50% of pairs with
`a + b < 97`, and the pilot article (honestly, as a reading at the time)
attributed the ~42% plateau to it. The inspection was designed around
the expectation: no-carry accuracy ~100% from early on, carry at ~1%
until the transition, then a carry-switch.

The data says otherwise. **Both classes sit together at ~39-46% from the
moment memorization completes (step 2000) and rise in lockstep through
the entire S-curve:**

| step | carry acc | no-carry acc | recorded val acc |
|---:|---:|---:|---:|
| 2000 | 39.0% | 38.4% | 40.3% |
| 20000 | 41.4% | 40.8% | 42.0% |
| 30000 | 46.4% | 43.2% | 45.2% |
| 37500 | 49.8% | 51.2% | 51.9% |
| 40000 | 66.6% | 66.0% | 68.7% |
| 42500 | 89.2% | 88.2% | 90.3% |
| 43000 | 97.6% | 97.0% | 97.1% |
| 45000 | 99.2% | 98.8% | 99.4% |

The carry/no-carry gap never exceeds ~5 points through the window and
flips sign; carry accuracy crosses 50% between steps 37,500 and 38,000
and 90% between 42,500 and 43,000 (the same S-curve the full-validation
chronology records). **The no-carry-partial-solution reading of the
plateau is refuted** — whatever parks at 42% is wrong-but-approximate on
*both* sides of the wrap, and the transition improves both classes at
once rather than fixing the carry class.

## Finding 2 — what the plateau actually computes

Two probes characterize the plateau solution directly
(`inspection-offsets.csv`, `inspection-sums.csv`):

- **Error offsets.** The signed `(argmax − target) mod 97` distribution
  is nearly identical for carry and no-carry pairs at every probed step
  — one mechanism, both classes. At the plateau (step 30,000) it is
  ~44-46% exact with the errors concentrated in *symmetric lobes at
  ±40/±41* (4-6% each) — not at small offsets (a "close but sloppy"
  solution), not at −97 (a no-wraparound solution), and not flat
  (memorization noise). At step 45,000 the exact mass is ~99% and the
  ±40/±41 lobes have simply deflated with everything else.

- **Per-sum accuracy.** Correctness as a function of `s = a + b` is
  *scattered*, on both sides of 97: small sums (1-9) are solid from
  step 2,000 on, the just-wrapped sums 97-106 turn on between 10k and
  30k, and by 45,000 essentially every sum ≥ 15 is solved (the residual
  holes at 45k — sums 10, 14 — are single-probe noise). A
  no-carry solution would be a step function at 97; this is not one.

Together: the plateau is a *uniformly approximate* summation whose
argmax lands on scattered sums, with a characteristic ±40/±41 error
signature; the transition sharpens it into exact modular arithmetic
everywhere at once. The steadily falling validation loss through the
plateau (4.0 → 2.3 while accuracy parks at 42%) is the sharpening made
visible: the distribution concentrates around the right answer before
the argmax commits. The ±40/±41 structure is recorded as an open
observation — explaining it is exactly the kind of question the next
analysis (below) should answer.

## Finding 3 — the change lives in layer 1's FFN

Between consecutive checkpoints spanning the transition (37.5k → 40k →
42.5k → 45k; 128 mixed probe pairs; `inspection-layers.csv`), the
residual-stream change is dominated by one site at every window:

| window | l1.ffn share | next site | emb share |
|---|---:|---|---:|
| 37.5k → 40k | **79.3%** | l0.ffn 7.5% | 1.5% |
| 40k → 42.5k | **82.7%** | l1.attn 6.3% | 1.3% |
| 42.5k → 45k | **81.2%** | l0.ffn 6.6% | 1.9% |

The ranking is `l1.ffn` ≫ `l0.ffn` ≈ `l1.attn` > `l0.attn` > embedding
at every window, and it survives normalization: `l1.ffn` also has the
largest *relative* change (35-50% of its own magnitude, vs 28-42%
elsewhere). The response-position-only scope tells the same story
(`l1.ffn` share 52-57%). **The transition is an answer-assembly change
in the second layer's feed-forward block**, not an input-routing
change: attention moves little (next finding), the embedding barely at
all, and the site where the answer is assembled from the mixed residual
is where the network reorganizes.

## Finding 4 — attention patterns are stable; roles sharpen

Response-position attention over (`a`, `b`, `=`), averaged over the 8
carry probes (`inspection-attn.csv`), shows **clean, stable head roles**
with one notable sharpening. Per head, pre-transition (37.5k) vs
post-transition (45k):

| layer/head | 37.5k (p(a), p(b), p(=)) | 45k (p(a), p(b), p(=)) | role |
|---|---|---|---|
| l0 h2 | 0.40, 0.54, 0.06 | 0.36, 0.45, 0.19 | reads a and b — stable |
| l0 h3 | 0.02, 0.02, 0.97 | 0.05, 0.03, 0.92 | positional '=' anchor — stable |
| l1 h0 | 0.08, 0.09, 0.83 | 0.06, 0.11, 0.88 | positional '=' anchor — stable |
| l1 h2 | 0.32, 0.30, 0.38 | 0.33, 0.33, 0.34 | uniform mixer — frozen |
| l1 h3 | 0.69, 0.17, 0.14 | 0.88, 0.08, 0.04 | **sharpens onto a** |

The expected story — a head shifting toward `b` as wraparound is
learned — does not appear. Attention routing at the response position
is essentially fixed before the transition; the one mover (l1 h3)
*increases* its focus on `a`. Combined with Finding 3: the network
reorganizes how it *computes* the answer downstream of a stable
information-routing pattern, which is consistent with the
Fourier-feature picture of modular addition (the mixing is fixed; the
readout sharpens).

## What the data does not say

- **No causality.** Localization shows where the change *concentrates*
  (`l1.ffn`); it does not show that `l1.ffn` *causes* generalization,
  nor what function replaced what. Circuit-level claims need the
  decomposition experiments below.
- **The ±40/±41 error signature is unexplained.** It is a recorded,
  reproducible fact — not yet an interpreted one. No Fourier or
  frequency analysis has been run.
- **Granularity is 500 steps.** The crossing brackets (37.5k-38k for
  50%, 42.5k-43k for 90%) are checkpoint-interval bounds; the
  transient dips inside the window (39.5k: carry 39.2%; 44.5k: 91.2%)
  show the transition is not monotone at fine scale. The replay can of
  course be re-run with denser checkpoints — determinism makes that a
  pure cost decision, not a new experiment.
- **Probe noise.** 500+500 val probes put ~±2% sampling error on each
  cell; the lockstep finding (gaps ≤ ~5 points, both directions) is far
  outside that noise, but single per-sum cells are not.
- **The plateau reading in the pilot article is superseded.** The
  grokking-pilot page attributed the ~42% plateau to the no-carry
  solution class; the carry analysis shows both classes parked
  together. The pilot's *numbers* stand; that interpretation does not.

## The honest read and the next experiment

What replaced the plateau solution is **not** "a+b plus wraparound" —
it is a sharpening of a uniformly approximate summation, concentrated
in the output-adjacent FFN, on top of stable attention routing, with a
characteristic ±40/±41 error signature that the plateau carries from
step 2,000. The transition does not add a missing piece; it makes an
approximate mechanism exact everywhere at once.

The next experiment writes itself from the gap between Finding 2 and
the literature: **a Fourier-mode decomposition of the `l1.ffn`
readout through the transition** — project the layer-1 FFN output
(and/or the logits) onto the natural bases of `(a+b) mod 97` and of
`a+b` (the Nanda-et-al progress-measure program, applied to a fossil
stream where every intermediate step is a checkpoint). If the plateau
solution computes on a wrong-period grid, its frequency signature
should show up directly — and the ±40/±41 lobes are a concrete,
falsifiable clue (a wrap at the wrong modulus produces exactly this
kind of aliasing). Second, the recorded batch-regime arm (full-batch
or larger-B at fixed wall-clock, watching the transition step move)
remains the structural counterfactual versus Power et al. Both are
one harness extension away — the stream, the replay, and the
inspection machinery are all in place.
