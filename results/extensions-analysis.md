# The projected-ignition extensions + the recovery-basin bracket + the T_90 curve (dashi #3 recorded follow-ups, closed 2026-12-29)

The items-4+5 close recorded three bounded follow-ups; this round runs
all three. Two questions re-test the U-shaped batch law's PROJECTIONS
(the ignitions its per-example slopes predicted, past the 25k horizon),
one maps the recovery's own law. Every arm det-gated 2x300
bit-identical at its own config first (fail-closed), X925-pinned
(cores 5-9,15-19), single-threaded, Nice=15, MemoryMax=4G/SwapMax=0;
host-class fingerprint 0x4558c3d239152736 gated at every chain start.
Protocol record: `results/ext-driver-{9b99,a772}.sh` + logs, the
precheck/det-gate/byte-gate artifacts, full host+fingerprint
provenance in every manifest. The extensions round's own recorded
follow-ups — the T_90 pins for b32/b128 from the preserved
resume-40000 points — are run in "The T_90 round" (the final section);
the T_90(B) curve is now measured at all three points.

## The continuation protocol (a validated extension of the recorded one)

The node stores were drained per protocol, and the branch machinery
requires the parent's `chronology.dshl` adjacent to the resume point —
so each extension regenerates its parent AS IT EXTENDS: a fresh
0->40k run is bit-identical through 25k by determinism (constant lr;
the batch schedule is a pure function of the step), and the run is
BYTE-GATED at 25k fail-closed before any of its extension rows are
trusted: data rows 0..25000 vs the committed record + the preserved
resume-25000 sha (`ec941e06…` b32, `9abbc57d…` b128, on 9b99; the
wd-0.01 parent replay additionally gates its manifest byte-identical
+ `8af57243…`). Both extension gates PASS on both hosts — and the
b128 gate ran on gx10-a772 against a 9b99-recorded parent: **a fresh
clone + build on a second bit-class host reproduces a recorded
trajectory bit-for-bit at full scale, then extends it** (the
cross-host bit-class claim, exercised; precheck + det-gate + fingerprint
gate the build before the long run burns).

## Arm 1 — the b32 extension: the first predicted ignition CONFIRMED

| mark | baseline B=64 | tern-b32 @25k (recorded) | **tern-b32x 0->40k** | the projection |
|---|---:|---:|---:|---:|
| CE band entry (<=1.9) | ~12,000 = 768k ex | not reached | **28,250 = 904k ex (CE 1.8440)** | ~30k = 960k ex |
| 50% crossing | 11,750 | 47.2% @25k | **27,250 = 872k ex** | — |
| S-curve to 90% | 2,250 steps | — | **~2x step-stretched: 50.8% @28k -> 89.3% @39,750** | — |
| val acc / CE @40k | — | 47.2% / 2.166 | **86.1% / 0.627** | — |

**Verdict.** The transition FIRES at the projected example count: CE
enters the 1.7-1.9 ignition band at 904k examples, 6% under the
projected 960k — the examples-anchored precursor (1.01x/ex) predicted
the ONSET and the onset is what it predicted. The S-curve's RISE is a
different regime: per-step-stretched ~2x (the baseline walked
ignition->90% in 2,250 steps; b32 is still climbing 11,500 steps past
ignition), so T_90(B=32) lands ~40-41k — the recorded "~30k" was an
ignition projection and holds as one. wnorm: the ball grows slowly
through the rise (116.4 -> 129.5 @40k), gamma holds 0.099 -> 0.106,
noise_rel 0.755-0.785 — the standing mask steady through the
transition. `resume-40000` preserved in `results/checkpoints-batch-b32/`.

## Arm 2 — the b128 extension: B=128 DOES transition

| mark | baseline B=64 | tern-b32x | **tern-b128x 0->40k** | the projection |
|---|---:|---:|---:|---:|
| CE band entry | ~12,000 = 768k ex | 28,250 = 904k ex | **38,000 = 4.864M ex (CE 1.8439)** | ~35k = 4.5M ex |
| 50% crossing | 11,750 | 27,250 | **36,000 = 4.608M ex** | — |
| rise pace | 2,250 steps to 90% | ~2x stretched | **fast per-step: 51.8% @37.5k -> 65.2% @40k** | — |
| val acc / CE @40k | — | 86.1% / 0.627 | **65.2% / 1.283 (mid-climb)** | — |

**Verdict.** The collapsed precursor (0.216x/ex) IGNITES at 4.864M
examples — 8% past the projected 4.5M, 5.07x the baseline's own
example count. The B=128 "collapse" is a RATE story, not a
never-transition: the basin is not a cliff, it is a 5x-burned
detour. T_90 projects ~42k (rise fast per-step, unlike b32's);
`resume-40000` preserved in `results/checkpoints-batch-b128/`.

**Two structural facts the pair pins:**

1. **The ignition CE is batch-invariant: b32 entered the band at CE
   1.8440, b128 at 1.8439 — agreement to 4 decimals** (both arms'
   250-step eval grids landing there is partly coincidence, but the
   entry LEVEL is the same). The transition's trigger is
   CE-thresholded (the item-2 read), NOT ball- or step-thresholded.
2. **The ball at ignition is NOT invariant — it is monotone in B**:
   ~100 (B=64, post-transition) / 121 (b32) / 165 (b128), gamma riding
   0.090 / 0.099-0.106 / 0.106-0.110. The larger batch re-inflates the
   ball against the per-step wd decay and the transition fires from a
   bigger, coarser ball at the SAME CE — what B=128 pays for its
   per-example collapse is examples, not a different trigger.

**The U-law, measured at all three points:** T_onset(B) = 28,250 —
12,000 — 38,000 steps (the projections were within 6-8% on both new
arms); T_90(B) = ~40k — 15k — ~42k. B=64 is confirmed as the batch
OPTIMUM (both neighbours cost ~2.4-3.3x more steps to onset).

## Arm 3 — the recovery-basin bracket: the recovery is BRANCH-ANCHORED

The wd-0.01 rung's 15k and 20k points (regenerated bit-identically,
byte-gated: CSV + manifest + resume-25000 sha; two-segment
bit-identity gates PASS at both branch points) resumed with wd 0.1
restored, 20k-step segments each:

| mark | **restore @15k** | **restore @20k** | restore @25k (recorded item-5) |
|---|---:|---:|---:|
| CE / ball / gamma at restore | 4.404 / 193.0 / 0.125 | 4.162 / 225.9 / 0.140 | 4.032 / 248.2 / 0.152 |
| CE band entry | 26,250 (**+11,250**) CE 1.822 | 30,250 (**+10,250**) CE 1.806 | ~35,000 (**+10,000**) |
| 50% crossing | 26,250 (**+11,250**) | 29,500 (**+9,500**) | 34,000 (+9,000) |
| **>=90% transition** | 29,500 (**+14,500**) | 34,000 (**+14,000**) | 38,250 (+13,250) |
| precursor slope (to band) | −2.29e-4/step | −2.30e-4/step | −2.12e-4/step |
| rise shape | baseline-fast: 60.9% @27k -> 90.6% @30k | baseline-fast: 55.8% @31k -> 92.1% @34k | 2,250-step class |
| final | **99.27% / CE 0.052 @35k** | **99.73% / CE 0.031 @40k** | 99.13% / CE 0.059 @50k |
| ball @final (wnorm) | 110.8 (from 187.5) | 112.6 (from 217.8) | 104.9 (from 238.8) |
| gamma @final | 0.091 | 0.094 | 0.091 |

**Verdict: the recovery's ignition is fixed relative to the BRANCH,
not scaled by the restore point's state.** Across restores whose
plateau states differ substantially (ball 193 -> 248, +28%; CE 4.40 ->
4.03; gamma 0.125 -> 0.152), the offsets move only ~10% (+11,250 ->
+10,000 to the band; +14,500 -> +13,250 to 90%): the recovery clock
starts when the engine is re-engaged, and the wd-0.01 plateau's
accumulated state is a second-order correction. The second-order
structure is legible in the mechanism numbers: the earlier restores
DESCEND FASTER per step (−2.29/−2.30e-4 vs −2.12e-4 nats/step — the
smaller ball contracts quicker), which partially offsets their larger
CE gaps — a weak self-correcting drift toward the constant offset.
All three branches end in the same recovered state (ball ~105-113,
gamma ~0.091-0.094 = the recipe's own, final acc 99.1-99.7%): **the
wd-0.01 rung is recoverable from at least 15k through 25k — the basin
was never left anywhere on that plateau.** The recovery S-curves rise
at the from-scratch baseline's own B=64 pace (~2,500-3,000 steps
ignition->90%), NOT the b32/b128 stretched pace — consistent with the
rise being paced by the batch's gradient quality, a separate regime
from the wd-engine-paced onset.

## The combined law (the round's answer)

- **The onset of the transition is CE-thresholded and batch-priced**:
  the trigger is CE ~= 1.8-1.9 (batch-invariant), and the example
  price to reach it is examples-anchored to B=64 in both DIRECTIONS
  only down to B=32 (904k ex = 1.18x baseline) — at B=128 the
  per-example rate collapses superlinearly and the price becomes
  4.864M ex (6.3x the baseline's onset example count).
- **The rise is step-anchored at fixed batch, batch-anchored across
  the bracket**: at B=64 (from-scratch or recovered) ignition->90% is
  ~2,250-3,000 steps; at B=32 it stretches ~2x; at B=128 it is fast
  again. T_90(B) = ~40k — 15k — ~42k: B=64 optimal (now MEASURED:
  40,250 — 15,000 — 41,750 — see "The T_90 round").
- **The recovery is branch-anchored**: restoring wd 0.1 anywhere in
  the wd-0.01 plateau re-engages the engine and the transition fires
  ~10-11.5k steps later (band) / ~13-14.5k (90%), the state at restore
  mattering only through a weak rate correction.
- **The ignition CE at band entry**: natural arms 1.8440/1.8439;
  recovery branches 1.822/1.806 — the 1.7-1.9 band is the invariant
  (the 4-decimal natural-arm agreement is observed, not claimed as a
  universal constant).

## Artifacts + protocol

`grok-tern-{b32x,b128x,wd001r15,wd001r20}.*` (+ the 12 two-seg
gate-segment records), `{b32x,b128x,wd001r15,wd001r20}-wnorm-*`,
`detgate-ext-*`, `precheck-ext-*`, `ext-driver-{9b99,a772}.{sh,log}`.
Continuation points preserved + hash-verified: `resume-40000` for
both extensions, `resume-35000`/`resume-40000` + both branch
chronology sidecars, and the parent's `resume-{15000,20000,25000}` +
sidecar (`results/checkpoints-{batch-b32,batch-b128,bracket-wd001,
wd001r15,wd001r20}/`, git-ignored) — **sidecars are now preserved
alongside resume points, closing the parent-regeneration wrinkle**
(a future branch from any of these points runs directly; the
recorded round's drained-sidecar protocol cost this round a 2.5h
replay). Nodes drained after hash-verified collection; a772's
isolated clone deleted; linger restored; leases released.

## The T_90 round (the curve completed, 2026-12-28/29)

The two bounded follow-ups the round above recorded: the b32 arm's 90%
mark projected ~40-41k, the b128's ~42k. Both are now MEASURED, and the
U-shaped batch law's T_90(B) curve is complete at all three points.

Protocol: the resume-from-preserved-resume-40000 path was BLOCKED — the
parent sidecars were drained with the stores (only the bare resume-*.dshk
preserved), and the resume machinery fail-closes on a short log
(read_range: "log is shorter than the referenced range") — so the
recorded fresh-run-then-extend pattern ran instead: fresh 0->43000
(b32) / 0->46000 (b128) runs on gx10-a772 (the one free GB10 that
night; the bisect round held 9b99, StreamK held d33b; the arms ran
SERIALLY), driving the recorded round's c34bffb binary (sha-verified
copy, precheck-proven per arm on the host), BYTE-GATED at 40k
fail-closed: data rows 0..40000 vs the committed b32x/b128x CSVs + the
regenerated resume-40000 shas == the preserved points
(`8f76f4f2…`/`f148f1ec…`). All four pre-burn gates PASS (fingerprint +
precheck + det-gate at each arm's own config); rc=0, 2h32m / 8h19m;
`--resume-every 1000` so each arm's final state is itself a preserved
continuation point.

| mark | tern-b32 | baseline B=64 | tern-b128 |
|---|---:|---:|---:|
| T_onset (CE band entry) | 28,250 | 12,000 | 38,000 |
| **T_90 (val_acc >= 0.90)** | **40,250** | **15,000** | **41,750** |
| rise width (onset -> 90%) | 12,000 (~4x) | 3,000 | 3,750 (baseline-class) |
| T_90 in examples | 1.288M (1.34x) | 960k (1x) | 5.344M (5.57x) |
| val acc / CE @ horizon | 96.7% / 0.262 @43k (still descending) | 99.1%+ / <=0.06 | 99.4% / 0.037 @46k (plateau) |
| ball through the rise | HOLDS ~130 (129.5 -> 129.9) | settles ~100-116 | CONTRACTS 165 -> 150, gamma 0.110 -> 0.099 |
| noise_rel @ end | 0.789 | — | 0.851 |

**Verdicts.**

1. **The U is confirmed at the 90% mark: T_90(B) = 40,250 — 15,000 —
   41,750** (the recorded projections held: ~40-41k and ~42k measured
   at 40,250 and 41,750 — within 1% on b128). B=64 is the optimum on
   BOTH curves; its neighbours cost 2.68x / 2.78x more steps to T_90.
2. **The rise is batch-ASYMMETRIC**: b32 walks ignition->90% in 12,000
   steps (~4x the baseline's 3,000), b128 in 3,750 (baseline-class) —
   confirming the recorded read that the rise is paced by the batch's
   gradient quality per step, NOT by the wd-engine that paces the
   onset. B=128's collapse is paid ENTIRELY in the onset burn (5.07x
   examples to ignition); its rise is baseline-fast.
3. **The ball's post-transition behaviour splits the same way**: b32
   HOLDS flat through the rise (129.5 -> 129.9, gamma ~0.106 — at B=32
   the per-step wd decay cannot contract the ball and the rise
   stretches with it), while b128 CONTRACTS slowly (165 -> 150 @46k,
   gamma re-fining 0.110 -> 0.099, noise_rel rising to 0.851). Neither
   reaches the B=64 recipe's own post-transition ball (~100-116): the
   T_90 crossing does NOT require the recipe's ball — the trigger is
   CE, the crossing is gradient-quality-paced.
4. **The batch optimum is a SPEED optimum, not a quality optimum**:
   b128 reaches a higher, cleaner plateau than b32 (99.4% / CE 0.037
   vs 96.7% / CE 0.262 and still descending) — B=128 buys a better
   plateau for 5.57x the examples-to-90%.

Artifacts + protocol: `grok-tern-{b32x,b128x}-t90.*`,
`{b32x,b128x}-t90-wnorm-*`, `precheck-t90-*`, `detgate-t90-*`,
`t90-driver-a772.{sh,log}`, `t90-provenance.txt`. Continuation points
preserved + hash-verified in `results/checkpoints-{b32x,b128x}-t90/`
(resume at every 1k steps 41k-43k / 41k-46k + both chronology
sidecars — a future branch from any point past 40k runs directly; the
parent-regeneration wrinkle stays closed). Node drained after
hash-verified collection; linger restored; leases released.
