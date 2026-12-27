# The batch-scaling bracket + the wd-restore branch (dashi #3 items 4+5)

Two questions, one chain on gx10-9b99 (the recorded bit-class host,
fingerprint `0x4558c3d239152736`), every arm det-gated 2×300
bit-identical at its own config before running (fail-closed), X925-pinned
(cores 5-9,15-19), single-threaded, Nice=15, MemoryMax=4G. Protocol
record: `results/items45-driver.{sh,log}`, `results/items45-driver2.{sh,log}`,
`results/precheck-tern-wd001.txt`, `results/detgate-tern-*.txt`,
`results/grok-tern-{b32,b128,wd001r}.*` with full host+fingerprint
provenance in every manifest.

## Item 4 — the batch bracket: neither steps- nor examples-anchored

The f32 recipe's B=64 assumption re-checked at the ternary's own basin
(wd 0.1, lr 1e-3 held per item 3's narrow-basin verdict), one variable
per arm, 25k steps each:

| mark | tern-b32 | baseline B=64 | tern-b128 |
|---|---:|---:|---:|
| memorization (steps × examples) | 4,750 × 32 = **152k ex** | 2,000 × 64 = **128k ex** | 1,000 × 128 = **128k ex** |
| plateau CE slope (nats/step) | −9.37e-5 | −1.86e-4 | −8.02e-5 |
| per EXAMPLE (slope/B) | **1.01× baseline** | 1.0× | **0.216× baseline** |
| val acc @25k | 47.2% (rising) | 99.8% (transitioned @15k) | 44.1% (flat-ish) |
| val CE @25k | 2.166 (descending) | 0.02 | 2.596 (descending) |
| transition ≤25k | **NO** (proj. ~30k steps = **960k ex**) | **YES @15k = 960k ex** | **NO** (proj. ~35k steps = **4.5M ex**) |
| latent L2 @25k (wnorm) | 116.4 | 99.6 (post-transition) | **146.8** |
| γ (absmean scale) @25k | 0.099 | 0.090 | 0.106 |

**Verdict.** Memorization — the loss-driven half — is examples-anchored
exactly across the bracket. The wd-driven precursor is examples-anchored
from B=32 down to B=64 (b32's per-example rate 1.01×; its projected
ignition lands on the same ~960k examples), but at B=128 it collapses to
0.216× per example — superlinearly worse than the 2× dilution of
per-example wd pressure B=128 implies. T_steps(B) is U-shaped (~30k —
**15k** — ~35k, projected): **the transition mark does not scale with
batch as a steps- or examples-law; the mechanism imposes a batch-size
basin with B=64 at the optimum. The f32 recipe's B=64 assumption
SURVIVES the re-check at the ternary basin — item 3's narrow-basin
verdict extends to the batch axis.** Cross-check: the d=256 arm at B=64
transitioned on 13,500 × 64 = 864k examples, within 10% of d=128's
960k — the example count is robust across width at B=64.

The wnorm mechanism numbers ground the U-shape: the latent ball at
fixed 25k steps is MONOTONE in B (116.4 / 99.6 / 146.8 at B=32/64/128)
— larger batches re-inflate the ball against the per-step wd decay more
strongly, so B=128 needs ~10k more steps of contraction to reach the
~100-140 transition zone with its CE still 0.7 nats above the 1.7-1.9
ignition band at the 25k horizon.

Both bounded negatives extend via their resume-25000 continuation points
(hash-preserved on the node, collected per the protocol).

## Item 5 — the wd-restore branch: the failed rung RECOVERS

The store's first real step-N science branch: the wd-0.01 rung's
preserved 25k continuation point (val 42.7%, CE 4.03, latent L2 248.2,
γ 0.152 — the failed arm of item 3's bracket) resumed with **wd 0.1
restored**, 25k steps past the branch point.

| mark | from-scratch baseline | **tern-wd001r (branch)** |
|---|---:|---:|
| 50% crossing | 11,750 (step 0 →) | **34,000 (branch +9,000)** |
| ≥90% transition | 15,000 | **38,250 (branch +13,250)** |
| peak val | 100% @37,500 | 99.87% @48,750 |
| final | 99.9% / CE 0.017 | 99.13% / CE 0.059 |
| precursor CE slope | −2.23e-4 | **−1.76e-4** (79% of baseline) |
| ignition-band CE | 1.97 @12k | **1.91 @35k** (the item-2 band 1.7-1.9) |
| S-curve peak \|d2\| | 0.142 | 0.093 (same single-S class, gentler) |

**Verdict: the basin was NOT left.** Restoring wd 0.1 mid-run re-engages
the norm-pressure engine and the model groks — ≥90% at branch+13,250
(88% of the from-scratch mark), ending at 99.13%. The wnorm trajectory
shows the mechanism directly: the ball contracts monotonically under
the restored decay (238.8 → 175.9 @30k → 145.8 @35k → 104.9 @50k), γ
re-fines toward the recipe's value (0.147 → 0.091), the precursor CE
descent resumes immediately (4.03 → 1.91 over 10k steps at −1.76e-4
nats/step — the wd engine restored ≈ the hallmark restored), and the
transition fires exactly when CE re-enters the 1.7-1.9 ignition band.
The wd-0.01 rung was a PARKED META-STABLE MEMORIZER, not an exited
basin: the capacity mask held the effective weight down all along
(noise/lat 0.82-0.83 through the whole wd-0.01 plateau); what was
missing was the engine, and the branch proves re-engaging it is
sufficient. The f32 90k-probe contrast stands: wd-0.01 alone NEVER
ignites (probe90k, dashi #1) — but it does not irreversibly damage the
basin either.

### The machinery record (the branch primitive's first arm-scale exercise)

- **Parent regeneration**: the branch needs the parent's
  `chronology.dshl` adjacent to the resume point; the item-3 stores were
  drained from the node after hash-verified collection, so the parent
  was REGENERATED bit-identically on the recording host (25k steps) and
  BYTE-GATED before any branch ran: CSV data rows vs the committed
  record AND the regenerated `resume-25000.dshk` vs the preserved laptop
  copy (sha256 `8af57243f7da0e87…`). The replay's CSV and manifest came
  out byte-identical to the committed files INCLUDING the comment lines.
- **Gates**: fresh-config det-gate at (wd 0.1, B=64) PASS; a
  two-segment bit-identity gate from the branch point PASS
  (`grok-tern-wd001r-gate{a,b}.csv` bit-identical, locally re-verified);
  the run rc=0 in 2h29m.
- **The DAG citation** (the manifest carries it all): `kind: grok-branch`,
  `parent_run: grok-tern-wd001`, `parent_step: 25000`,
  `parent_fingerprint: 0x4558c3d239152736`, the parent's full config
  line, `delta: wd: 0.01 -> 0.1`, `family_root: grok-tern-wd001r`.
- **Latent bug found and fixed** (commit `b744a49`):
  `config_model_kind` predates the tiny-ternary kind and refused every
  ternary parent ("drove model tiny") — the chain aborted fail-closed,
  the fix mirrors `ModelKind::parse`, regression-pinned at the unit and
  full-provenance-load level (dashi-exp 70/70, workspace 19 batches,
  Verus 161/161).

## Artifacts

`grok-tern-b32.*`, `grok-tern-b128.*`, `grok-tern-wd001r.*` (+ the
gate-segment CSVs/manifests), `batch-{b32,b128}-wnorm-*`,
`wd001r-wnorm-*`, `{batch-b32,batch-b128,wd001r}-{plateau,anchored}-curv*`,
`items45-driver.{sh,log}`, `items45-driver2.{sh,log}`,
`precheck-tern-wd001.txt`, `detgate-tern-{b32,b128,wd001r}.txt`. Node
stores drained after hash-verified collection (the resume-25000/
resume-50000 continuation points preserved in
`results/checkpoints-{batch-b32,batch-b128,wd001r}/`, git-ignored).
