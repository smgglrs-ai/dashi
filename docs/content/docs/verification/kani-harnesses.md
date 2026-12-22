+++
title = "Kani harnesses"
description = "Bounded safety for the index arithmetic of training code — and the rules about where harnesses may run."
weight = 20
template = "docs/page.html"

[extra]
toc = true
math = true
+++

Backward passes are the classic Kani target: pure index arithmetic over
fixed shapes, where the bug class is out-of-bounds, wrong-extent slices,
and overflow — exactly what bounded model checking proves absent.

## The staged harnesses

dashi stages its harnesses in `#[cfg(kani)] mod kani_proofs` (they compile
only under `cargo kani`, so normal builds never see them). Two conventions
are load-bearing, both learned the hard way on the first fishtank run:

1. **The module is never named `kani`** — it collides with the `kani`
   extern crate, making every `kani::proof`/`kani::any` ambiguous and even
   breaking the production `assert!`s in the same file (E0659).
2. **Float draws are bounded.** A raw `kani::any::<f32>()` yields NaN/Inf
   bit patterns, and Kani 0.67's float checks flag the NaN arithmetic they
   produce — even though the no-panic/no-OOB property the harness exists
   for holds everywhere. Every float draw goes through a per-module
   `any_bounded_f32()` helper: `kani::assume(v.abs() <= B)`, which also
   excludes NaN and ±Inf. The bound B has TWO constraint classes, both
   pinned empirically on fishtank (2026-12-22):
   - **True-float overflow**: kernels evaluating `exp` overflow to Inf
     for arguments beyond ~88.7 — silu_glu uses B = 80.
   - **The CBMC `expf` model limit**: for arguments below ≈ **−87.34**
     (126·ln2 — where true `exp` goes subnormal), the model returns
     Inf-class garbage instead of underflowing to 0. Kernels that are
     *correct* then trip NaN checks: a max-subtracted softmax's
     denominator becomes Inf and `Inf/Inf = NaN`. So any kernel whose
     exp arguments reach −(spread) needs spread < 87.3: softmax-CE uses
     B = 40 (logit spread 2B, limit B ≤ 43.6), attention uses B = 5
     (score spread 2B²√D, limit B ≤ 5.56 at D = 2).
   When probing the model, assert `is_finite()`, not ranges — the model
   carries ~1-ulp approximation error near 0 and false-fails range asserts.

The current set:

| Harness | What it proves |
|---|---|
| `matmul_forward_bounded_no_panic` | no panics/OOB for arbitrary f32 contents at 3×4·4×2 |
| `matmul_backward_bounded_no_panic` | the adjoint loops' index arithmetic, arbitrary contents |
| `rmsnorm_forward_backward_bounded_no_panic` | both passes at width 8, arbitrary contents (including the empty-input assert) |
| `adamw_step_bounded_no_panic` | the optimizer update at 4 elements, arbitrary params/grads |

The pattern is the tempura recipe: **fixed dims, symbolic contents**.
Symbolic *sizes* and symbolic trip counts are out of class (they explode
the CBMC solver) — the harness fixes shapes and lets Kani pick the values,
proving the assertions and index bounds hold for *every* input the shape
admits. Floating-point values are handled as bit patterns; no-panic is
provable without reasoning about their meaning.

## Where harnesses run — a hard rule

**Kani never runs on the laptop.** This is a standing user directive after
a local `cargo kani` OOM-killed the machine's terminals. The rule, copied
from tempura's AGENTS.md:

> Local verification = `cargo test` + proptest ONLY. Kani runs on fishtank
> or the GB10s, ALWAYS under a memory cap and timeout:

```sh
systemd-run --user -p MemoryMax=32G -p MemorySwapMax=0 \
  cargo kani --package dashi-kernels
```

A runaway harness must die at the cap, never threaten the box. Writing a
harness on the laptop is fine — it is inert under `cargo test` — but the
verification *run* happens on the big machines, capped.

## The ladder above Kani

Kani proves bounded safety; it cannot prove *properties* over unbounded
inputs. Following tempura's tiering, dashi's plan:

- **Verus** (live): optimizer state invariants (shape preservation, step
  monotonicity), the data pipeline's integer core (the SplitMix64
  bijection, the doc-shard partition, the batcher's epoch wrap), and the
  ParamStore manifest bounds — unbounded, deductive, pure integer
  reasoning. See [Verus proofs](../verus/).
- **TLA+** (live): the DP step protocol as a state machine —
  conservation (each gradient batch applied exactly once), no
  double-apply, cross-rank agreement, and liveness under weak fairness
  (`tla/DpStep.tla`, TLC-checked).
- **Proptest** (live): everything float — the
  [gradient gates](../gradient-gates/).

The registry discipline from tempura's kernel-verify applies as dashi
grows: every optimized kernel or parallel variant carries a
`VerifiedEquivalent`-style gate against the order-faithful reference, and
the checklist test fails when a new implementation lacks one.
