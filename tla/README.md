# tla/ — TLC models of dashi's protocols

Formal models of dashi's protocols, checked with TLC. House style and
template: tempura's `KvTransfer.tla` (see `../tempura/tla/`).

## DpStep

**Files:** `DpStep.tla` + `DpStep.cfg`, `DpStepLiveness.cfg`,
`DpStepN3.cfg`, `DpStepN3Liveness.cfg`, `DpStepN3Rich.cfg`

Formal model of the data-parallel training step — `dashi-train`'s
`dp_step` (per rank: `LocalGrad` → ring collective → `CompleteCombine`
→ `ApplyOpt`) over the tp-ring allreduce. The Rust side is gated
bit-exact against `ring_reference` in-process; this model proves the
PROTOCOL: exact integer sums abstract the f32 reduction (the ring's
order-faithfulness is its own gates' job).

### What it models

- N ranks in a ring (`succ(r) = (r+1) % N`), N chunks per gradient
  vector, nondeterministic per-(rank, chunk) gradient values.
- The ring collective at chunk level: `2N-2` ring steps
  (`t = 0..2N-3`), reduce-scatter (add-fold) then allgather
  (copy-fold). At step `t` rank `r` sends chunk `(r-t) mod N` —
  tp-ring `schedule.rs::send_chunk` verbatim. Segments in flight are
  messages tagged `(train step, ring step)`; folds may reorder freely
  (each ring step touches a distinct receiver chunk).
- The load-bearing guard: **the send of ring step `t` is enabled only
  after the fold of step `t-1`** — the whole pipeline (who owns which
  reduced chunk, when AG copies may overwrite RS partials, cross-rank
  forcing of sends) emerges from it and is what TLC checks.
- Cross-collective skew: ranks interleave freely and may differ by one
  training step (a fast rank's step-`s+1` segments buffer until the
  slow peer applies step `s` — tp-ring's seq/tag machinery).
- Completion requires BOTH `sent = all` AND `folded = all` — each is
  load-bearing (see protocol observations below).

### Verified properties

**Safety** (all checked as TLC invariants, every reachable state):

| Invariant | Property |
|-----------|----------|
| `Conservation` | `tstep[r] = applied_count[r]`; a combine is at most one ahead of apply; every batch combined exactly once per step, every rank applies exactly one update per step |
| `NoEarlyApply` | the combine barrier is a precondition of apply; a "Combined" buffer has every ring step sent AND folded |
| `Agreement` | co-applied steps carry the same parameter update on every rank; complete buffers agree pairwise (the determinism contract, abstracted to equality) |
| `NoGradientLoss` | every produced batch is recorded exactly once and feeds its step's collective |
| `ApplyCorrect` | the applied value is the exact per-chunk sum over ALL ranks' step-`s` gradients (nothing dropped, nothing double-counted) |
| `CombinedBufferFull` | a complete buffer holds exactly that sum (no partial combine may pose as complete) |
| `TypeOK` | state-shape well-formedness |

**Liveness** (weak fairness on `LocalGrad`/`SendSegment`/
`DeliverSegment`/`CompleteCombine`/`ApplyOpt`, the KvTransferLiveness
pattern — `WF_vars` on wrapper actions with rank/step binders):

- `StepCompletes` — every training step eventually completes on every
  rank: no rank waits forever for a collective that never finishes.

### TLC results (2026-12-21, TLC2 2026.11.06.182551, 4 workers, 4 GiB cap)

| Config | Model | Result | Distinct states | Depth | Wall |
|--------|-------|--------|----------------:|------:|-----:|
| `DpStep.cfg` | N=2, 3 steps, grads {0,1} | all invariants PASS | 179,041 | 43 | 7 s |
| `DpStepLiveness.cfg` | same, under fairness | invariants + `StepCompletes` PASS | 179,041 | 43 | 39 s |
| `DpStepN3.cfg` | N=3, 2 steps, grads {1} | all invariants PASS | 1,865 | 67 | 2 s |
| `DpStepN3Liveness.cfg` | same, under fairness | invariants + `StepCompletes` PASS | 1,865 | 67 | 3 s |
| `DpStepN3Rich.cfg` | N=3, 1 step, grads {0,1} | all invariants PASS | 415,793 | 34 | 12 s |

Deadlock checking is ON for the good models: any non-terminal stuck
state would be reported (none exists — progress is always possible
mid-collective; the terminal `Done` state self-loops).

### Non-vacuity evidence

Three deliberately broken companions, each expected to FAIL — if any
of them passed, the corresponding good-model gate would be vacuous:

| Run | Mutation | Expected | Actual |
|-----|----------|----------|--------|
| `run-tlc.sh DpStepBroken DpStepBroken.cfg` | drops the `fold(t-1)` send dependency | safety FAIL | **`CombinedBufferFull` violated** at depth 10 (a rank completes with a partial sum) |
| `run-tlc.sh DpStepStutter DpStepStutter.cfg` | fairness removed + explicit stutter self-loops | liveness FAIL | **`StepCompletes` violated** (infinite no-progress behavior; TLC itself warns about the missing fairness) |
| `run-tlc.sh DpStepLossy DpStepLossy.cfg` | message loss + FULL fairness | safety PASS, liveness FAIL | **`StepCompletes` violated** with a MID-COLLECTIVE stall; all invariants hold |

The lossy run doubles as a protocol result: a lost segment stalls the
ring but never corrupts a sum — see the observations below.

### Protocol observations (for the Rust side)

1. **Loss ⇒ stall, never corruption.** With `LoseMsg` enabled at any
   point, every safety invariant still holds: a rank missing a fold
   can neither complete (`folded < all`) nor ship the dependent
   segments, and every peer's completion transitively depends on
   those, so nobody ever applies a half-combined gradient. Transport
   reliability (tp-ring's ack/retry machinery) is a LIVENESS concern,
   not a correctness one. A silently lost NIXL write hangs the
   collective instead of corrupting it.
2. **The completion criterion is two-sided.** `folded = all` alone is
   not enough: a rank that folded everything has transitively forced
   its own sends only up to ring step `2N-4` — its final segment
   (`2N-3`) is sent solely because `sent = all` is part of the guard;
   drop it and the successor starves (deadlock). Drop `folded = all`
   instead and ranks complete with partial sums (the broken-variant
   failure class).
3. **Skew is structurally bounded to one training step.** A rank
   cannot enter step `s+1`'s ring until its predecessor applied `s`,
   so no rank can be more than one step ahead of any other — emergent
   from the dependency chain, checked by TLC's full exploration. This
   bounds the buffering tp-ring's persistent context must handle
   across back-to-back collectives.
4. **Folds need no ordering constraint.** Each ring step's fold
   touches a distinct chunk of the receiver, so out-of-order folds
   commute; the only ordering the protocol needs is send-`t` after
   fold-`t-1` (and the AG overwrite of an RS partial is safe because
   the message that overwrites it transitively required the partial's
   send). The real driver's free-order arrival handling
   (`recv-gate`/segment-index reordering) is therefore sound by
   construction, not by timing.

### Model size notes

`N ∈ {2, 3}`; gradient values from `{0, 1}` (N=2 and N=3-rich) or
`{1}` (N=3 multi-step); steps bounded (`MaxSteps ≤ 3`). The N=3
value-nondeterministic arm is single-step: two steps of `{0,1}^9`
gradient assignments would be ~512x its 415k-state space. Full
exploration of every interleaving (including one-step skew across
collectives) at both topologies runs in under a minute total on the
laptop.

### Running TLC

Requirements: Java ≥ 11, `tla2tools.jar`
(`~/.local/share/tlaplus/tla2tools.jar`, official release from
https://github.com/tlaplus/tlaplus/releases).

```bash
cd tla/
./run-tlc.sh DpStep DpStep.cfg          # safety, N=2 deep model
./run-tlc.sh DpStep DpStepLiveness.cfg  # liveness arm (fairness)
./run-tlc.sh DpStep DpStepN3.cfg        # safety, N=3
./run-tlc.sh DpStep DpStepN3Liveness.cfg
./run-tlc.sh DpStep DpStepN3Rich.cfg    # safety, N=3 value-rich
./run-tlc.sh DpStepBroken DpStepBroken.cfg   # must FAIL (non-vacuity)
./run-tlc.sh DpStepStutter DpStepStutter.cfg # must FAIL (non-vacuity)
./run-tlc.sh DpStepLossy DpStepLossy.cfg     # safety PASS + liveness FAIL
```

`run-tlc.sh` runs TLC under `systemd-run --user -p MemoryMax=4G -p
MemorySwapMax=0` with a 1800 s timeout (the shared-laptop discipline);
`TLC_JAR`, `TLC_WORKERS`, `TLC_MEM_MAX`, `TLC_TIMEOUT` override. The
expected-failure runs exit nonzero — that is the gate.
