+++
title = "The trajectory store"
description = "DSHK v2, the host-class fingerprint, and driver-emitted BOM manifests — the first components of a store where a trajectory is a fact you can resume, replay, and trust across hosts."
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

## What the gates prove

- **Resume**: fresh-process continuation bit-identical (losses, params,
  sidecar bytes, next checkpoint bytes); in-process arm and
  crashed-tail arm gated the same way.
- **Formats**: v2 roundtrips bit-exactly; the v1 fixture decodes
  unchanged; truncation/bad-magic/bad-version/trailing-garbage/lying-
  count classes all error, never panic; the sidecar rejects torn tails
  and non-contiguous records.
- **Fingerprint**: deterministic on the same host (two calls, two
  process invocations); FNV-1a pinned against reference vectors.
- **Manifest**: strict parse fails closed on truncation, duplicates,
  garbage; atomic save leaves no `tmp` residue; the replay gate
  refuses on mismatch and missing provenance, and the override is
  recorded in the output.

What is deliberately next: the **branch primitive** (branch from
checkpoint X, change one variable — resume makes it cheap), the
content-addressed chunk store and recipe ledger for the store proper,
and wiring the grokking arms' own stream to the resume machinery.
