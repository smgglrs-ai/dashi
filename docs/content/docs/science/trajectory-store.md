+++
title = "The trajectory store"
description = "DSHK v2, the host-class fingerprint, driver-emitted BOM manifests, the grokking arms' v2 stream, and the step-N branch primitive — a store where a trajectory is a fact you can resume, branch, replay, and trust across hosts."
weight = 60
template = "docs/page.html"

[extra]
toc = true
math = false
+++

A recorded trajectory is only a fact if three things hold: you can
**resume** it without forking it, you can **replay** it bit-for-bit, and
you know **which host class** those bits are a property of. This article
covers the three components that make those hold — the DSHK v2
checkpoint format, the host-class fingerprint canary, and the
driver-emitted BOM run manifest — and the gates that pin each.

## DSHK v2: resume without forking

The v1 checkpoint was a fossil: config, parameters, and the full loss
chronology up to that step, all in one file. Two problems. First, the
chronology prefix lived inside *every* checkpoint — a run saving K
checkpoints stores the growing prefix K times, O(K²) duplication (the
grok-long stream carried ~144 MB of repeated prefixes). Second, it
stored no optimizer state: a checkpoint rebuilt the model exactly, but
resuming *training* from it silently started a new trajectory — the
AdamW moment buffers were zeroed and the bias-correction counter
reset, so every subsequent step differed from the uninterrupted run.

v2 fixes both:

- **The chronology moves out.** Each run keeps one append-only sidecar
  log, `run-<seed>/chronology.dshl` (magic `DSHL`): a header, then one
  record per training step in a fixed little-endian layout, appended and
  flushed as the run goes. A checkpoint holds a **range reference**
  `(first_step, count)` instead of a copy — the per-checkpoint cost
  drops to O(parameters) and the run's chronology is stored exactly
  once.
- **Moments are first-class.** The dense `step-<n>.dshk` files stay
  model-only. A sparse schedule (`CheckpointSchedule::every(n)
  .with_resume_every(m)`) additionally writes `resume-<n>.dshk` files
  carrying the AdamW moments (m, v) as **raw f32 bits** plus the step
  count — never f16, never lossy, because a rounded moment is a new
  trajectory. `Checkpoint::load_resume` rebuilds `(model, optimizer
  state)`; `AdamW::from_state` continues the optimizer with its
  bias-correction counter intact.
- **v1 files still decode.** The version field in the header dispatches:
  v1 decodes to its old self-contained shape, v2 to the new one — legacy
  streams stay loadable, gated by a fixture test written from the v1
  wire format.

Everything about *how* a step is computed is unchanged — the format
changes where state is stored, never the arithmetic. That is what makes
the headline gate meaningful:

> **The resume-correctness gate.** Train 2N steps uninterrupted; also
> train N steps, *stop*, reload model and optimizer from
> `resume-N.dshk` in a **fresh process**, and continue to 2N. The two
> trajectories must be bit-identical: every per-step loss, every
> parameter, the full sidecar bytes, and the next checkpoint's bytes.

The gate runs as an integration test spawning a child binary
(`resume-child`) so the resumed arm shares no memory with the original
run — everything it knows comes from disk. The crash-recovery stance is
gated too: a sidecar tail *beyond* the resume point (the process died
between appending a record and saving the next checkpoint) is truncated
and recomputed — safe because determinism makes the tail regenerable,
and verified by landing byte-identical to the uninterrupted run's
sidecar. A log *shorter* than the resume point cannot back the
checkpoint and is an error, never a silent renumbering.

## The host-class fingerprint

Bit-replay is a per-host-class property: glibc's libm (the `exp`, `ln`,
`powf` behind every softmax and loss) and compiler codegen choices
differ across machines, and those differences move f32 bits. A recorded
trajectory is replayable *on the class that recorded it* — so the store
needs a cheap, empirical test for "same class".

`dashi-data`'s fingerprint canary (`host_class_fingerprint()`) is a
fixed battery of libm calls (256 `exp`, 256 `ln`, 128 `powf`, 128
`sqrt` over values pinned by hard-coded SplitMix64 seeds) plus two real
kernels (`matmul_f32` 12×16×8, `rmsnorm_forward_f32` at d=32, pinned
inputs), all hashed with a hand-rolled FNV-1a 64. The value is a pure
function of (host libm, host codegen) — two calls on the same host agree
(gated), and the same fingerprint on two hosts is the *empirical*
equivalence claim that lets you replay bit-for-bit. The
`dashi-exp fingerprint` subcommand prints the value with the host facts.

The division of labor: the **manifest** (below) is the debuggable claim
— every host fact spelled out so a mismatch can be *investigated*; the
**fingerprint** is the test — one comparison that says "this host is or
is not the recorded class". A mismatch does not mean the replay is
wrong; it means the replay is a *band-class* comparison now.

## The BOM run manifest

The manifest is the run's bill of materials, written **by the driver at
launch** — atomically (`tmp` + rename), before step 1 — never
reconstructed afterward. A BOM rebuilt from memory is a claim about an
intent; a BOM recorded at launch is a fact about an event.

`train_with_capture` writes `run-<seed>/manifest.txt`; `dashi-exp run`
writes `<stem>.manifest` beside the CSV. The hand-rolled, line-based
format carries the run tag, the resume point, the config and train
lines, a dataset hash (the corpus tokens; for the grokking family the
dataset is a pure function of the config, so the config hash pins it),
the fingerprint, and the host facts (`uname -m`, the first line of
`ldd --version`, `rustc --version` — each soft-failing to "unavailable").

The BOM is **functional, not documentary**: the replay gate refuses to
bit-compare a regenerated chronology against a recorded run whose
manifest fingerprint mismatches the current host — and a missing or
corrupt manifest fails closed the same way, so completeness
self-enforces. The `--allow-host-mismatch` override records the
downgrade explicitly (the class-seam rule: a seam is legal, but the
milestones after it are band-class facts, not bit-class facts). A
resumed segment writes its own manifest
(`manifest-resume-<from>.txt`) — the seam itself becomes part of the
record.

## The grokking arms' v2 stream

The science harness wrote its own minimal checkpoint stream
(`step-<n>.bin`: step, param count, raw f32 bits — no moments, no
manifest linkage, no resume). It now writes the **DSHK v2 store** through
the same `dashi-model` machinery `train_with_capture` uses: the
append-only `chronology.dshl` sidecar (one record per training step,
carrying exactly the losses the run reports — the record IS the
measurement, never a recomputation), dense model-only `step-<n>.dshk`
every `checkpoint_every`, sparse resume-grade `resume-<n>.dshk` (AdamW
moments as raw f32 bits) every `resume_every` (default 5,000), all under
`<stem>-store/run-<seed>/`. The CSV chronology keeps its exact
historical format — the v2 artifacts are strictly additive, so every
recorded CSV's replay gate keeps passing (unit-gated: the v2-writing
run's CSV data rows are byte-identical to a silent run's).

Resume is the headline gate, grokking arm: the batch at step `s` is a
pure function of `(s, batch_seed)`, so a run stopped at `N` and resumed
from `resume-N.dshk` lands on *exactly* the batches the uninterrupted
run trained on. Gated in-process (sidecar bytes, every checkpoint past
the resume point, eval records) and through the real binary in a fresh
process — the segment shares no memory with the parent; everything it
knows comes from disk.

**Backward compat is a load-bearing promise**: the recorded grok-long
fossil (120 × `.bin`, the stream the inspection and Fourier rounds
consumed) and the fishtank `.bin` streams must keep loading. The
inspection harness's `StreamCheckpoint` now dispatches on the file
magic — `DSHK` routes to the dashi-model parser, everything else is the
minimal `.bin` format — and `load_step` tries both file layouts, so a
directory may mix them freely. The fossil is READ-ONLY; only the loader
changed. Gated on synthetic `.bin` fixtures and on the real fossil
stream (`dashi-exp/tests/fossil_load.rs`, env-gated because it reads
the main checkout's git-ignored artifacts).

## The branch primitive

Within one run, determinism makes the trajectory a **line** — there is
no possibility tree, and re-running the config reproduces the same
bits. Across runs a **DAG** emerges, and the branch primitive is its
scientific edge:

> **branch = (parent resume checkpoint, config delta, branch step)**

Load a run's `resume-<n>.dshk`, continue training under a *modified*
config — say `wd: 0 -> 0.1` at step 37,500, on the eve of the
grok-long transition — and record where the segment came from. The
branch is a **new experiment identity** (a new family root): its
manifest carries `parent_run`, `parent_step`, `parent_fingerprint`,
the parent's config line, the `delta`, and its own `family_root`, so
the DAG is reconstructible from the artifacts alone.

Semantics worth pinning:

- **The delta is a field-level diff** of the parent's and the segment's
  config lines, excluding `steps` (the segment's horizon is the
  continuation target, not a trajectory-shaping difference). An empty
  delta is a pure *resume* (`kind: grok-resume`); any non-empty delta
  makes the segment a *branch* (`kind: grok-branch`). Honest limit: under
  a *scheduled* lr the horizon IS trajectory-shaping (the cosine's
  `total_steps` is the run's own `steps`), so branching a cosine arm to
  a longer horizon changes the decay curve past the branch point —
  constant-lr arms are exact, and the science-scale round must pin or
  record the horizon change.
- **The segment's sidecar shares the parent's line**: it is seeded with
  the parent's records `0..step` (bit-identical by determinism — the
  branch's trajectory from step 0 IS the parent's until the branch
  point) and appends its own tail, so the branch artifact is the
  branch's *full* trajectory, self-contained and contiguous. The
  parent's files are never touched.
- **A branch may not change model shape**: the parameter vector is
  manifest-addressed, so a `d_model` change or an architecture swap is
  refused loudly (a shape change would silently scramble every weight);
  optimizer hyperparameters (`wd`, `lr`, schedule) are exactly the
  branch's free variables — the moments restore bit-exactly and the
  delta applies from the first post-branch update.

The **machinery demo** (the first step-N branch experiment, smoke
scale, `results/branchdemo-driver.sh`): mod-13 TinyMLM, run to 40 steps
at wd 0, branch with wd 0.1, continue to 80. Three gates:

- **(a) correctness**: the *unbranched* continuation is bit-identical to
  a plain 80-step run — sidecar bytes, every dense and resume-grade
  checkpoint past the branch point, CSV tail. Resume does not fork a
  trajectory.
- **(b) citation**: the branch's manifest cites the parent (run, step,
  fingerprint, config, delta) and names its family root.
- **(c) anti-vacuity**: the branch's sidecar *prefix* is the parent's
  byte-for-byte, and its tail *diverges* from the parent's continuation
  — a delta that changes nothing would be a bug, not a finding.

All three are gated in `dashi-exp/tests/branch_demo.rs`, which drives
the real binary in fresh processes (the resume-gate pattern), and by
the committed demo artifacts under `results/grok-branchdemo-*`.

## What the gates prove

- **Resume**: fresh-process continuation bit-identical (losses, params,
  sidecar bytes, next checkpoint bytes); in-process arm and
  crashed-tail arm gated the same way. The grokking arm adds its own
  resume gate (the batch schedule is a pure function of the step) plus
  the branch divergence gate.
- **Formats**: v2 roundtrips bit-exactly; the v1 fixture decodes
  unchanged; truncation/bad-magic/bad-version/trailing-garbage/lying-
  count classes all error, never panic; the sidecar rejects torn tails
  and non-contiguous records; the stream loader dispatches on the magic
  (synthetic `.bin` fixture + the real fossil stream).
- **Fingerprint**: deterministic on the same host (two calls, two
  process invocations); FNV-1a pinned against reference vectors.
- **Manifest**: strict parse fails closed on truncation, duplicates,
  garbage; atomic save leaves no `tmp` residue; the replay gate
  refuses on mismatch and missing provenance, and the override is
  recorded in the output; the branch citation round-trips through the
  same strict parser.

What is deliberately next: the **science-scale branch round** (branch
grok-long at 37.5k from its pre-transition fossil — the streams on
fishtank are `.bin`, so that round first regenerates or re-records
them at a resume point; a v2-recorded long arm makes every step a
branch point), the content-addressed chunk store and recipe ledger for
the store proper, and branching the TinyMLM wd-sweep arms at their
recorded transition windows.

## Reading a store as a science instrument: wnorm and curv

The same discipline that makes a run replayable makes its checkpoint
stream **measurable**: every probe is a pure function of the recorded
bytes. The `wnorm` subcommand walks a stream (the pre-v2 `.bin` fossils
and the v2/v3 `.dshk` stores load through the same magic dispatch) and
emits per-tensor weight statistics per checkpoint — L2/RMS, and for a
ternary model the absmean scale, the quantized-weight L2, the standing
noise `n = w − Q(w)`, and the zero/±1 code fractions. Because it calls
the training path's own `ternarize` kernel, `noise` is exactly the
quantization error the forward carried — never a reimplementation. The
`curv` subcommand does the same for a recorded CSV chronology:
val-accuracy/CE finite differences through a window, with an optional
transition-anchored join putting two arms on a common relative axis.

These two harnesses turned the ternary arm's 15k transition into
numbers (the analysis lives in `results/tern-transition-analysis.md`
in the repo):
the quantization noise is a **standing capacity mask** — 0.75 of the
latent L2 invisible to the forward, the effective weight held to 0.83×
the f32 baseline's at matched steps, the precursor CE descending 4×
faster, and both models igniting at the same CE ≈ 1.7–1.9 nats. The
`inspect` plans (`grok-long`, `grok-tern`) add the behavioral side:
carry/no-carry localization, per-sublayer residual deltas, attention
shifts, and error-offset histograms over each arm's own transition
window.
