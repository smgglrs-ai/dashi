+++
title = "AdamW, bit by bit"
description = "Moments, bias correction, decoupled weight decay — and the gates that pin the update."
weight = 10
template = "docs/page.html"

[extra]
toc = true
math = true
+++

AdamW ([Loshchilov & Hutter, 2019](https://arxiv.org/abs/1711.05101)) is
dashi's first optimizer because it is the field's default and because its
update is small enough to pin completely. The implementation is
[`dashi-opt/src/lib.rs`](https://github.com/smgglrs-ai/dashi/blob/main/dashi-opt/src/lib.rs);
this page is the math it implements.

## The update

Per parameter $w$ with gradient $g$, at step $t$, AdamW maintains a
momentum $m$ and a second moment $v$:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
\qquad
v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$

Early steps are biased toward zero (both moments start at 0), so the
update uses bias-corrected estimates:

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}
\qquad
\hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

and the step itself, with *decoupled* weight decay (decay applied to the
parameter directly, not through the gradient moments):

$$w_t = w_{t-1} - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} + \lambda w_{t-1} \right)$$

with defaults $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$.

## The first-step identity

At $t = 1$ with zero initial state: $m_1 = (1-\beta_1) g$, so
$\hat{m}_1 = g$ exactly; likewise $\hat{v}_1 = g^2$. The first update is
therefore the *signed gradient* — with $g > 0$, $\lambda = 0$:

$$\Delta w = -\eta \, \frac{g}{|g| + \varepsilon} \approx -\eta$$

This identity is dashi-opt's first unit test: a single parameter at 0,
gradient 1, learning rate 0.1 must land at $-0.1$ to within `1e-6`. It
fails if bias correction, the moment updates, or the sqrt placement is
wrong — one test pinning three formulas.

## What determinism demands

The whole update is elementwise: no parameter's update reads another
parameter's state. So element *order* is free (and a future parallel split
that preserves each element's op sequence is legal). But each element's op
*sequence* is the spec:

- $m$ then $v$ then $\hat{m}$ then $\hat{v}$ then the composite step —
  written once, in that order.
- $\beta_1^t$ and $\beta_2^t$ via `powf` on the step counter: same
  transcendental, same bits, every run. (dashi pins `f32::powf`; if a host
  math library ever diverged, the known-vector and bit-determinism tests
  would catch it.)

The bit-determinism gate runs two optimizers with identical seeds and
gradients for ten steps and compares `to_bits()` per element: any
divergence — nondeterministic iteration, state aliasing, an order flip —
fails the test.

## Schedules

AdamW's lr is not a fixed field anymore — it is `schedule.lr(t)`, a PURE
function of the applied-step count `t` (the same post-increment counter
the bias correction reads; the first update is `t = 1`). The default is
[`Constant`](https://github.com/smgglrs-ai/dashi/blob/main/dashi-opt/src/schedule.rs):
the stored value returned with no arithmetic op between the config and
the update, so every recorded constant-lr trajectory replays byte-identically.

Two non-constant arms cover the training recipes the science rounds need:

- **`Cosine { lr0, lr_min, warmup_steps, total_steps }`** — linear warmup
  from 0 (`lr0 * (t / warmup_steps)`), then cosine decay
  `lr_min + 0.5·(lr0 − lr_min)·(1 + cos(π·progress))` with
  `progress = (t − warmup) / (total − warmup)`. Steps at or past
  `total_steps` clamp to `lr_min` EXACTLY — the branch returns the field,
  so the endpoint is bit-pinned host-independently instead of trusting
  `cos(PI_f32)` to round to −1.
- **`Halving { lr0, lr_min, halve_every }`** — `lr0 · 2^−(t/halve_every)`,
  floored at `lr_min`. The factor is the EXACT power of two via exponent
  arithmetic on the f32 bit pattern (`from_bits((127−k) << 23)` = 2^−k for
  k < 127, hard 0 beyond): no libm, bit-portable across hosts, and the
  subnormal tail is deliberately skipped — a nonzero `lr_min` (1e-8 is the
  suggested floor) is what prevents the denormal/zero-drift class.

Each arm's op sequence is pinned in the source doc and mirrored in the
implementation; the transcendental tier (`cos`) is the same class as the
bias correction's `powf` — pinned to `f32::cos`, caught by the
host-class fingerprint canary if a host libm ever diverges.

The schedule is a HYPERPARAMETER, never optimizer state: the run manifest
records it (`lr_schedule=...`, appended only for non-default schedules —
the recorded manifests' replay gates keep passing), and resume passes it
back in. `AdamWState` carries only `step_count`, which fully determines
the schedule point — so `from_state_with_schedule` + the SAME schedule
continues a scheduled run bit-identically (gated: optimizer-level,
in-process, and fresh-process arms), and a wrong schedule at resume is
pinned to DIVERGE (the gate is not vacuous).

## Verified contracts

`AdamW` implements tempura's `VerifiedOptimizer` pattern: a
`well_formed(param_count)` predicate (moment buffers sized to the
parameters, step counter monotone) checked with `debug_assert!` on every
`step()`, so a shape mismatch is an error at the API boundary and a state
corruption is loud in debug builds. A Kani harness (staged; see
[verification](../verification/kani-harnesses/)) proves the bounded update
cannot panic or index out of bounds for arbitrary symbolic contents.

The schedule layer gets the same treatment at its tier: Verus proves the
DISPATCH structure for all step counts (the clamp returns `lr_min`
exactly past `total_steps`; the warmup boundary; the rational progress is
monotone non-decreasing and in `[0,1)`; the halving exponent's division
bounds and monotonicity; the exact-factor bit identity), while the float
monotonicity of the cosine curve and NaN-freedom stay in the
proptest/pinned-unit tier — the honest split is documented in
`verus-verified/src/schedule.rs`. Four staged Kani harnesses cover the
bounded schedule arithmetic (cosine value at a symbolic step, the halving
floor, the bit-pattern factor identity, the enum dispatch).
