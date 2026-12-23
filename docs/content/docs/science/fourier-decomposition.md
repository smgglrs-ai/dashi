+++
title = "The readout in Fourier space"
description = "The second inspection round: a Nanda-style Fourier-mode decomposition of the model's answer wave through the grokking transition — the plateau is a six-mode approximation plus noise, the transition is a global sharpening that jumps the effective Fourier complexity 7 → 35 — plus the two recorded follow-ups: the bin-40 ablation (the k=40 ripple is functional, the ±40/±41 lobes independent) and the l1.ffn SVD/rank trajectory (a diffuse transition; the answer modes and the ripple pass through the FFN's own basis)."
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
every 500 steps is a checkpoint. This round ran it, then ran the two
follow-ups it recorded (the bin-40 ablation and the `l1.ffn` SVD/rank
trajectory). Two headlines. First, the
fossil record had been lost to worktree pruning a *third* time — and the
replay gate resurrected it again, byte-identical, from the config line alone.
Second, the frequency picture is crisp: **the plateau is a
small-number-of-Fourier-modes approximation whose own best projection is
nearly twice as accurate as the model's argmax; the transition is not a
frequency swap but a global sharpening that jumps the effective complexity
k\* from ~7 to ~35 bins — and it removes, specifically and completely, an
elevated k=40 ripple that rides the plateau readout.** The follow-ups then
sharpened the story: the ripple turns out to be *functional* structure (its
removal hurts the plateau readout; the ±40/±41 lobes it co-varied with are
independent of it), and the transition is *diffuse* at every level the SVD
could measure — rank-stable weights equalizing, activation change spread
across ~45 directions, with the answer modes and the ripple both visible in
the `l1.ffn` output's own singular directions.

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

## The bin-40 ablation: the ripple is functional, the lobes are independent

The round's first follow-up asked the ablation question directly: reconstruct
the plateau answer wave with bin k = 40 zeroed (plus controls: the neighbors
k = 39/k = 41 and a deterministic mid-magnitude bin) and measure what breaks.
The ablation arithmetic is pinned two ways — zeroing a bin then transforming
back is bitwise-identical to excluding it from the keep set, and the result
matches an independently computed projection-complement formula — and the
whole analysis is deterministic (two runs byte-identical).

| arm (step 30k) | argmax acc | restricted CE | lobe mass ±40/41 |
|---|---:|---:|---:|
| model / full reconstruction | 44.0% | 2.370 | 0.158 |
| drop k=39 | 44.0% | 2.350 | 0.158 |
| **drop k=40** | **42.0%** | **2.514** | 0.156 |
| drop k=41 | 43.8% | 2.341 | 0.136 |
| drop control (k=47) | 44.2% | 2.340 | 0.150 |
| best-10 projection | 81.4% | 1.649 | 0.082 |
| best-10 without k=40 | 78.6% | 1.782 | 0.094 |

Two verdicts. **First: the k = 40 ripple is load-bearing structure, not
corruption.** Removing it WORSENS the plateau reconstruction (−2 points of
accuracy, +0.14 nats at 30k; −2.4 points, +0.19 nats at 37.5k) while removing
any control bin leaves CE slightly better — deleting noise trivially helps CE,
and only bin 40's deletion hurts. Inside the best-10-bin projection, k = 40
ranks 4th–7th among the checkpoint's bins and excluding it costs the
projection −2.8 to −3.2 points; the control bins are not in the top-10 at all.
The ripple is a genuine component of the plateau's approximate-sum readout —
the transition removes a functional part, it does not clean up noise.

**Second: the ±40/±41 lobes are confirmed independent of the ripple.**
Dropping bin 40 leaves the lobe mass untouched (0.158 → 0.156 at 30k; 0.146 →
0.134 at 37.5k, inside the control scatter). The per-offset breakdown shows
the four lobe bins reshuffle by ±0.6–1.6 probes (the ripple's phase
interaction) but the total persists — the lobes live in the broad ~39-bin
residue that the best-10 projection deletes, not in bin 40. And the 45k null
control behaved: with the ripple gone, the ablation is a near-no-op (ΔCE
+0.005, lobes unchanged). The corrupting residue that costs the plateau model
half its argmax accuracy is DIFFUSE — the one bin that looked like a smoking
gun is the one bin that is innocent.

## The l1.ffn SVD/rank trajectory: a diffuse transition

The second follow-up connected the readout picture to the 79–83% l1.ffn
localization: singular-value spectra of the down-projection weights, the
rank/energy concentration of the output-activation deltas between consecutive
checkpoints, and a projection of the FFN's top feature-space directions
through each checkpoint's own lm_head into the Fourier basis. Singular values
come from the Gram matrix of the smaller dimension plus hand-rolled cyclic
Jacobi rotations (f64, fixed sweep order; the exit residual — 7.7e-14 relative
at worst — is reported, and the top singular value is cross-checked against
power iteration in the test suite).

**Weight side: shape, not rank.** The down-projection's effective rank is flat
through the transition — 62–65 directions for 90% of cumulative energy
(102–104 for 99%), with the l0 control flat at 91–93. What changes is the
spectrum's SHAPE: σ₁ falls 3.18 → 2.21 (−30%) while σ₂/σ₁ rises 0.80 → 0.99.
The weight matrix equalizes — the same equalization the readout spectrum
shows, one layer down. No rank-1 circuit flip.

**Activation side: distributed sharpening.** The response-position l1.ffn
output deltas carry a top-1 energy share of just 5% and an effective rank of
43–47 (of 128) at every interval — the change the inspection round localized
is spread across dozens of directions, not concentrated in one. The
all-position deltas are dominated by a position common mode (top-1 share
0.63–0.80), and the mid-transition windows are the MOST diffuse (effective
rank 8 at 90% vs 2–3 before and after): the reorganization temporarily
spreads, then re-compresses. A corroborating signature: the FFN's
response-position output energy DIPS 40% at the 42.5k transition midpoint
(σ₀: 9.1 → 5.8 → 11.4 across 40k → 42.5k → 45k).

**Fourier alignment: the answer modes and the ripple pass through the FFN
subspace.** k = 12 and k = 24 are the recurring top bins of the FFN output's
top directions at every checkpoint (shares 0.03–0.23 — mixtures, not pure
modes). The k = 40 ripple is visible in the FFN's own basis exactly at
transition onset: at 37.5k the FOURTH singular direction of the
response-position output writes 18.1% of its readout power at k = 40, and k =
40 stays elevated in the delta directions through 42.5k as the transition
removes it. The ripple is not a readout-side artifact.

## What the data does not say

- **No mechanism for the corrupting residue.** The ablation proves it is
  diffuse (not bin-40), and the SVD proves the activation change is diffuse
  (not rank-1-ish) — but WHAT writes the ~39 noise bins that the best-10
  projection deletes remains open.
- **The ±40/±41 positional lobes remain unexplained** — this round confirmed
  they are NOT the k = 40 ripple (removing the bin leaves them intact), so
  the fixed-position bump picture stands, with no circuit identified.
- **The k = 40 ripple's ORIGIN is still unexplained.** It is functional
  (removing it hurts the plateau readout), present from early training, and
  visible in the l1.ffn output's own basis at transition onset — but whether
  it is CREATED there or merely survives through is open. The whole-bin
  ablation cannot separate its 2-3× neighbor excess from its baseline share.
- **The persistent ±41 residue is unexplained** — 0.4 logits at δ = ±41 at
  step 50,000 while every other off-peak position sits at ~0.03.
- **The direction–Fourier projections are linear approximations.** They map
  feature-space directions through lm_head WITHOUT the final RMSNorm (a
  direction has no meaningful RMS) and use uncentered activations (σ₀ absorbs
  the probe mean). The alignment conclusions rest on bin-share patterns, not
  on exact per-direction attributions.
- **The global frequency ranking is a simplification.** k\* uses one
  checkpoint-wide best-k set; per-probe best-k would only lower the
  restricted losses. The k\* *jump* is robust to this (it is driven by the
  delta-sharpening, not the ranking), but the plateau's "6-7" is an upper
  bound on per-probe complexity.
- **Probe noise** (±2% per cell, 500 probes) applies to every accuracy
  number; the wave shapes are probe-means and smoother. The SVD's probe set
  is the inspection round's 128 pairs — smaller, and its spectra carry the
  corresponding sampling noise.

## The honest read and the next experiments

The plateau is a **low-rank Fourier summation** — roughly six bins of
mid-frequency content, k = 24/12/7 carrying the answer — wearing a **diffuse
corrupting residue** that costs it half its argmax accuracy. The k = 40 ripple
that rides the plateau readout is **functional structure, not the corruption**
— a genuine component of the approximate-sum circuit that the transition
removes along with everything else it sharpens. The transition itself is
**diffuse at every level this round could measure**: the readout sharpens
globally (k\* 7 → 35, spectrum equalization), the l1.ffn weights equalize
without changing rank, and the activation change spreads over ~45 directions
with a 40% mid-transition energy dip. The ±40/±41 lobes stand as their own
unexplained object — position-fixed, Fourier-delocalized, untouched by the
ripple's ablation.

Next, in order of leverage:

1. **Shrink-to-parity ablation.** Scale bin 40's coefficients to
   neighbor-level magnitude (preserving phase): the whole-bin ablation shows
   the bin is load-bearing, but cannot isolate the 2-3× EXCESS — the
   component the transition specifically removes.
2. **Denser SVD through 39.5k-43.5k** (checkpoint-every-100): the
   mid-transition diffusion spike (all-scope delta rank 8 vs 2-3 before and
   after) is bracketed at 500-step granularity; determinism makes the re-run
   a pure cost decision.
3. **The parked arm's spectrum.** `grok-b512` (no transition through 10k
   steps) — does its readout show the k = 40 excess and the same FFN-basis
   alignment, or a different parked signature? One `fourier` + `svd` run on
   its committed stream answers it.
4. **Decompose the ±41 residue.** Project the 45k-50k readout's residual ±41
   shoulders into the FFN direction basis (invert the direction–Fourier
   projection) — the one lobe component the model never finishes removing.

All four reuse this round's harnesses unchanged — the stream, the replay gate,
the alignment discipline, and now the ablation and SVD machinery are in
place.
