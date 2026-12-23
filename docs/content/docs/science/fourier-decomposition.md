+++
title = "The readout in Fourier space"
description = "The second inspection round: a Nanda-style Fourier-mode decomposition of the model's answer wave through the grokking transition — the plateau is a six-mode approximation plus noise, the transition is a global sharpening that jumps the effective Fourier complexity 7 → 35, and the ±40/±41 signature splits into two distinct objects."
weight = 60
template = "docs/page.html"

[extra]
toc = true
math = true
+++

The transition-inspection round left a recorded, unexplained clue: through the
plateau the model's argmax errors concentrate in symmetric lobes at offsets
±40/±41 from the true sum, and the transition's residual-stream change
concentrates in `l1.ffn`. The recorded next experiment was a Fourier-mode
decomposition of the readout — the Nanda et al. progress-measure program
("Progress measures for grokking", 2023) applied to a fossil stream where
every 500 steps is a checkpoint. This round ran it. Two headlines. First, the
fossil record had been lost to worktree pruning a *third* time — and the
replay gate resurrected it again, byte-identical, from the config line alone.
Second, the frequency picture is crisp: **the plateau is a
small-number-of-Fourier-modes approximation whose own best projection is
nearly twice as accurate as the model's argmax; the transition is not a
frequency swap but a global sharpening that jumps the effective complexity
k\* from ~7 to ~35 bins — and it removes, specifically and completely, an
elevated k=40 ripple that rides the plateau readout.**

## The replay gate, again

`results/checkpoints-grok-long/` was gone (the stream has now been killed by
worktree pruning three times; it lives in the main checkout's git-ignored
`results/` per the standing policy, and the policy exists because of this).
The regeneration ran on the recording host class (the laptop), capped at a
hard 4 GB (memory + swap), niced: 60,000 steps in 4h32m. The regenerated
chronology is **byte-identical** to the committed `results/grok-long.csv` —
10,419 bytes, SHA-256 `661ff3db…`, zero diff, the same hash as the previous
resurrection. The stream — 120 checkpoints, every 500 steps, 253 MB — is
parked at the main checkout's
`results/checkpoints-grok-long/`. A run deleted twice
before was rebuilt twice from one config line. The gate is doing cleanup
duty, which is exactly why the stream-storage policy now pins its home.

## The object: the aligned answer wave

The model's answer at probe `(a, b)` is the response-position logits over
the 97 sum tokens (the `'='` token is excluded — it is never a target). For
frequency analysis the wave must be **aligned by each probe's target**:
`w(δ) = logit[(target + δ) mod 97]`, so δ = 0 is always the correct answer
and the ±40/±41 positional signature lives directly in δ. This is not a
cosmetic choice. Per-probe spectra are invariant under circular shift, but
the *probe-average* of absolute-token waves is flat for any
translation-covariant answer function — only the target-aligned average
preserves the wave shape the decomposition is about.

The DFT is hand-rolled f32 over Z₉₇ — `F_k = Σ_δ w(δ)·e^{−2πi(k·δ mod 97)/97}`,
δ ascending, one accumulation per (re, im): the reduction order is the spec,
and the analysis is host-deterministic. Gates: a pure frequency vector maps
to one bin pair, Parseval holds to f32 tolerance, the full inverse
round-trips. Two spectra are reported: **coherent** (DFT of the probe-mean
wave) and **incoherent** (probe-mean of per-probe power). Probes are the
inspection round's own 500-pair val draw (seed `0x1AF_D05E`, 250 carry +
250 no-carry); every output is a pure function of (recorded seeds,
checkpoint bytes) — two full analysis runs produced byte-identical files on
all five outputs.

## The wave, before and after

At the plateau (step 30,000) the mean aligned wave is a **peak over a bumpy
shelf**: 5.39 logits at δ = 0, dropping to ~0.6 at δ = 1, riding a noisy
~1-logit shelf across all δ — with **shoulders at exactly ±40/±41**
(+41: 1.85, −41: 1.61, −40: 1.42, +40: 1.34). The recorded argmax-error
signature is visible directly in the readout, before any decomposition.

After the transition (step 45,000) it is a spike: 9.97 at δ = 0, ~0.03 at
δ = ±1, essentially zero everywhere — except one residue: the ±41 shoulders
are still the wave's second-largest feature (1.60/1.42 logits) even at 98.6%
accuracy. At step 50,000 they have decayed to ~0.4 logits but remain —
the model never quite finishes removing the ±41 component.

## Finding 1 — the plateau is a six-mode approximation (whose projection beats the model)

The plateau's structured power lives in a handful of mid-frequency modes:
**k = 24 ≫ k = 12 > k = 7 > k = 14/15/17**, present from step 2,000
(memorization) through the whole plateau. The Nanda progress measure makes
it quantitative: reconstruct each probe's wave from its checkpoint's
globally best k Fourier bins and take the cross-entropy — at the plateau,
**k\* (the k needed to come within 0.05 nats of full loss) is 6-7 bins**.

The sharpest statement of what the plateau is comes from the restricted
*accuracy*:

| step | full argmax acc | best-10-bin reconstruction acc |
|---:|---:|---:|
| 30,000 | 44.0% | **81.4%** |
| 37,500 | 48.6% | 82.2% |
| 43,000 | 97.0% | 97.8% |
| 50,000 | 99.6% | ~99% (needs ~35 bins) |

At the plateau, projecting the wave onto its own ten best Fourier bins
*doubles* accuracy — the low-rank component is a far better summation than
the model's argmax reveals. The plateau solution is not "a wrong function";
it is **a decent approximate-sum circuit wearing a corrupting residue**, and
the residue is what breaks the argmax (and what the projection deletes).
Note also that the plateau's bins carry almost no DC (the aligned waves are
near zero-mean — the answer lives entirely in the AC structure).

## Finding 2 — the transition is a global sharpening, not a frequency swap

Through the transition the *ranking* of frequencies barely changes:
k = 24/12/7 remain the top bins at step 50,000. What changes is the
**shape of the spectrum**: the plateau is spiky (k24 carries 5-7× the power
of the mid-pack), and the transition equalizes it — top-mode power falls
7× (k24: 1531 → 323 from 37.5k to 50k) while the tail rises relatively,
converging toward the flat spectrum of a delta function at δ = 0. That is
the frequency-domain face of the sharpening the inspection round saw in the
falling plateau validation loss.

The progress measure registers this as a **complexity jump**: k\* climbs
~1 → 3 → 5 through the plateau, then 7 → 10 → 13 → 17 → 21 → 30 across
39.5k-43k — a 4× jump in 3,500 steps after ~7,500 steps of near-flat — and
keeps creeping (35 → 37) while accuracy is parked at 99.6%. Two honest
readings, both true: the jump *is* the delta-sharpening (a spike needs all
bins to reconstruct), and generalization *continues after behavior
saturates* — the readout is still being refined well past the point where
the argmax looks solved. The restricted loss at fixed k makes the same
point from the other side: the best-10-bin reconstruction is *better* than
the full model at the plateau and *worse* than it after the transition —
the full wave catches up to, and then surpasses, its own projection.

## Finding 3 — the ±40/±41 signature is two distinct objects

The round's motivating hypothesis — the plateau carries "aliasing modes near
k ≈ ±40" — splits into a yes and a no.

**Yes: there is a discrete, genuinely elevated k = 40 component.** Through
the plateau the incoherent power at k = 40 runs 2-3× its immediate
neighbors (at step 30,000: k40 = 659 vs k39 = 207, k41 = 223 — the
asymmetry is the point; k41 is *not* elevated). It peaks at transition
onset (step 37,500: 887.7, the checkpoint's 4th-largest bin) and decays to
local parity by step 50,000 (1.1×). A real ripple component — period
97/40 ≈ 2.4 tokens in δ-space — rides the plateau readout, and the
transition removes exactly its excess.

**Yes: the fixed ±40/±41 bumps are in the wave itself** (the shoulders
above), and the argmax-error mass at ±40/±41 tracks the k = 40 excess
through time — both peak at 30k-38k (error mass 0.15-0.16; k40 at its
maximum) and both collapse through the transition (error mass ≤ 0.016 by
43k; k40 excess gone by 50k).

**No: the two are not the same object, and neither is the dominant plateau
content.** A bump at a *fixed position* δ₀ spreads its power uniformly
across all k (magnitude |B_k|, phase e^{−2πikδ₀/97}) — it cannot elevate
k = 40 specifically; and a k = 40 ripple is a 2.4-token oscillation, not a
bump at offset 40. They correlate in time — both are companions of the same
reorganization — but the naive reading "the ±40/±41 lobes *are* modes
k = ±40" is false, and the dominant plateau modes are k = 24/12/7 anyway.
The elevated k = 40 ripple is a third, previously invisible signature: the
positional lobes (visible in the mean wave), a frequency-localized ripple
(visible only in the spectrum), and their common rise-and-fall.

## What the data does not say

- **No mechanism.** This is the readout, not the circuit. The inspection
  round's `l1.ffn` concentration is *upstream* of everything decomposed
  here; whether the k = 40 ripple is created in `l1.ffn` (or merely
  survives to the logits through it) is open.
- **The k = 40 ripple's origin is unexplained.** It is present from early
  training (step 2,000) at ~1.5× background and grows through the plateau —
  it is not created by the transition; it is *removed* by it.
- **The persistent ±41 residue is unexplained** — 0.4 logits at δ = ±41 at
  step 50,000 while every other off-peak position sits at ~0.03.
- **The global frequency ranking is a simplification.** k\* uses one
  checkpoint-wide best-k set; per-probe best-k would only lower the
  restricted losses. The k\* *jump* is robust to this (it is driven by the
  delta-sharpening, not the ranking), but the plateau's "6-7" is an upper
  bound on per-probe complexity.
- **Probe noise** (±2% per cell, 500 probes) applies to every accuracy
  number; the wave shapes are probe-means and smoother.

## The honest read and the next experiments

The plateau is a **low-rank Fourier summation** — roughly six bins of
mid-frequency content, k = 24/12/7 carrying the answer — wearing a
corrupting residue that costs it half its argmax accuracy. The transition
**does not discover new fundamental frequencies**: it sharpens the existing
ones into a delta (spectrum equalization, k\* 7 → 35), removes the k = 40
ripple's excess, and deflates the fixed ±40/±41 bumps (±41 lingering). The
±40/±41 story the inspection round recorded is real but composite:
positional bumps plus a frequency-localized companion, rising and falling
together through the reorganization.

Next, in order of leverage:

1. **Ablate the ripple.** Reconstruct the plateau wave *without* bin 40
   (a one-line extension of the existing ladder) and measure argmax
   accuracy: if the k = 40 component is load-bearing for the plateau's
   error pattern, deleting it should move the ±40/±41 mass; if not, the
   ripple is an epiphenomenon. Pure analysis, minutes, same gates.
2. **Decompose `l1.ffn` itself.** The logits are downstream; the
   concentration result wants an SVD/rank trajectory of the 128-dim `l1.ffn`
   output across the window — does its effective rank jump with k\*, and is
   the k = 40 ripple visible in the FFN's own basis?
3. **Denser checkpoints through 39.5k-43.5k.** The k\* jump is bracketed at
   500-step granularity; determinism makes re-running with checkpoint-every-
   100 a pure cost decision.
4. **The parked arm's spectrum.** `grok-b512` (no transition through 10k
   steps) — does its readout show the same plateau spectrum with the k = 40
   excess, or a different parked signature? One `fourier` run on its
   committed stream answers it.

All four reuse this round's harness unchanged — the stream, the replay gate,
and the alignment discipline are in place.
