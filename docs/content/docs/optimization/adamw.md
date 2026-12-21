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

## Verified contracts

`AdamW` implements tempura's `VerifiedOptimizer` pattern: a
`well_formed(param_count)` predicate (moment buffers sized to the
parameters, step counter monotone) checked with `debug_assert!` on every
`step()`, so a shape mismatch is an error at the API boundary and a state
corruption is loud in debug builds. A Kani harness (staged; see
[verification](../verification/kani-harnesses/)) proves the bounded update
cannot panic or index out of bounds for arbitrary symbolic contents.
