# The wd/lr bracket at the ternary's own transition point (dashi #3 item 3)

The 90k-probe question (dashi #1, closed NEGATIVE at wd-0.01) re-asked at
the ternary's 15k mark: does the wd bracket behave differently around the
new transition point? Four arms on gx10-9b99 (the 4th bit-class host:
fingerprint 0x4558c3d239152736, grok-smoke replay byte-identical), each
one variable away from grok-tern's recorded recipe, each det-gated 2×300
PASS bit-identical at its own arm config BEFORE running (fail-closed),
25,000 steps (past the baseline's 15k transition), single-threaded,
Nice=15, MemoryMax=4G, per-arm 3h deadline (none truncated — every arm
completed rc=0 in ~2h29m, the a772-class pace).

Protocol record: results/bracket-driver.{sh,log}, results/detgate-tern-*.txt,
results/grok-tern-{wd001,wd0,lr3e4,lr3e3}.{csv,log,manifest,stdout.log}
(host+arch+fingerprint provenance in every manifest), the v2 stores'
resume-25000 continuation points preserved at
results/checkpoints-bracket-*/ (git-ignored; the node copies deleted,
disk-tight host).

## The bracket table

| arm | wd | lr | memorization | val acc @25k | val CE @25k | transition |
|---|---:|---:|---:|---:|---:|---|
| **baseline (grok-tern)** | 0.1 | 1e-3 | 3,000 | 99.8% | 0.02 | **15,000** |
| tern-wd001 | 0.01 | 1e-3 | 2,250 | 42.7% | 4.03 | **none ≤25k** |
| tern-wd0 | 0.0 | 1e-3 | 3,250 | 42.5% | 4.83 | **none ≤25k** |
| tern-lr3e4 | 0.1 | 3e-4 | 3,000 | 41.9% | 4.15 | **none ≤25k** |
| tern-lr3e3 | 0.1 | 3e-3 | 7,250 | 41.1% | **8.29** | **none ≤25k** |

Analyzer verdicts: all four arms memorize (train ≥99%) and NEVER
generalize (val < 90% at every eval through 25k; no S-curve of any size —
wd001's post-memorization val peak is 43.6% @24k, no bump structure like
the baseline's 55% pre-ignition rise). The lr-3e3 arm's CE of 8.29 is the
OVERCONFIDENT-MEMORIZER signature (the same class as the TinyMLM wd-0.01
90k probe's 8.67): memorized, miscalibrated, no drift toward generalization.

## The precursor dynamics (why they fail)

| arm | CE @6k | CE @12.5k | CE @25k | plateau slope |
|---|---:|---:|---:|---|
| baseline | 3.50 | 1.72 | (transitioned) | **−2.23e-4 nats/step** |
| wd001 | 4.44 | 4.27 | 4.03 | ~−1.5e-5 (**flat**, 15× slower) |
| wd0 | 5.03 | 5.01 | 4.83 | flat |
| lr3e4 | 4.15 | 4.28 | 4.15 | flat |
| lr3e3 | 7.39 | 7.95 | 8.29 | rising (calibration collapsing) |

The wd 0.1 baseline's hallmark — the monotone precursor CE descent
through the plateau — is ABSENT in every rung. Cutting wd 10× (or to 0)
flattens the precursor entirely; cutting lr 3.3× flattens it too; raising
lr 3× inverts it.

## The weight dynamics (wnorm on the arms' stores, bracket-*-wnorm-*.csv)

| arm | latent L2 @25k | effective q_l2 @25k | γ (absmean scale) @25k | noise/latent |
|---|---:|---:|---:|---:|
| baseline | 99.6 | 49.5 | 0.090 | 0.74 |
| wd001 | 248.2 | 97.3 | 0.152 | 0.83 |
| wd0 | 296.0 | 110.8 | 0.171 | 0.84 |
| lr3e4 | ~66 | 48.0 | ~0.090 | ~0.75 |
| lr3e3 | 607.0 | 286.0 | **0.424** | 0.76 |

Without wd 0.1 the latent ball grows UNBOUNDED (2.5× at wd 0.01, 3× at
wd 0, 6× at lr 3e-3 where the 3× lr outpaces the decay) and the absmean
scale γ coarsens with it (0.090 → 0.171 → 0.424) — the quantization grid
itself blows up. The effective weight DOUBLES at the wd rungs (97–111 vs
the baseline's 49.5): the memorization solution grows unopposed, and the
norm pressure that forces the norm-efficient generalizing solution never
materializes. The lr-3e-4 rung is the clean control: its effective weight
(48.0) MATCHES the baseline's — it fails on RATE (wd pressure per step =
lr·wd, 3.3× slower), not on size; its transition, if it exists at all,
sits beyond the bracket horizon (a bounded negative — the resume-25000
point extends it).

## The verdict

**The ternary's early transition is a NARROW-BASIN phenomenon around the
recorded recipe (wd 0.1, lr 1e-3) — and the implicit-regularizer read
takes its final sharpening: the quantization noise AMPLIFIES the
wd-driven grokking mechanism; it does not REPLACE it.**

- wd 0.1 is LOAD-BEARING at the ternary's own transition point: it is the
  engine of the precursor descent (the norm pressure), and it also
  contains the latent ball (99.6 vs 248–296 without it) and the grid
  coarseness (γ 0.090 vs 0.152–0.171).
- The noise's role (from the item-2 science) is the capacity mask: it
  caps memorization (train floor 3–4× higher) and holds the effective
  weight to 0.83× f32's — which makes the wd pressure reach the
  generalization threshold 2.8× sooner than in f32. Remove wd and the
  noise alone sits flat at 42% with an exploding ball: noise without wd
  is a mask with no engine.
- The 90k-probe re-ask: at 15k the bracket behaves the SAME CLASS as the
  f32/TinyMLM probes — lowering wd does not gracefully SHIFT the
  transition, it BREAKS the mechanism (flat precursor, overconfident
  memorizer at the extremes). **No wd schedule search is needed at the
  new mark either; wd 0.1 is the recipe's load-bearing value.** The
  recorded follow-up question is now bounded-negative-shaped: whether
  wd-0.01 ignites ≥25k (the resume points preserve it), not whether it
  matches the baseline.
- The lr window is narrow on BOTH sides: 3e-4 = too slow to show a
  precursor ≤25k (bounded negative, extendable); 3e-3 = growth outpaces
  containment (ball 6×, γ 4.7× coarser) and the arm degrades into the
  uncalibrated-memorizer class. The transition is not simply
  monotone-in-lr.
- Memorization moves with the regularizer pressure exactly as the
  capacity-mask read predicts: wd 0.01 memorizes EARLIER (2,250 vs the
  baseline's 3,000 — less decay, faster lock-in); lr 3e-3 delays it
  (7,250 — bigger steps destabilize lock-in).

Predictions for the recorded follow-ups (dashi #3 items 4-5): the
batch-scaling re-measure should keep wd 0.1 fixed (the load-bearing
value); the branch machinery's first science use is the wd-0.01
extension from 25k (does the flat precursor EVER ignite, or is wd 0.1
strictly required — the f32 90k-probe analog at the ternary mark).
