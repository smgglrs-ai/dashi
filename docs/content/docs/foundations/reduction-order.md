+++
title = "Reduction order is the spec"
description = "IEEE 754 arithmetic is not associative — so in a deterministic trainer, the order of every summation is part of the specification."
weight = 20
template = "docs/page.html"

[extra]
toc = true
math = true
+++

Floating-point addition rounds: $(a + b) + c$ and $a + (b + c)$ can differ
in the last bit. A three-number example with f32:

$$(1.0 + 10^{-8}) + 1.0 \neq 1.0 + (10^{-8} + 1.0)$$

The left side rounds $1.0 + 10^{-8}$ back to $1.0$ (the increment is below
the mantissa's resolution at that magnitude) and sums to $2.0$; the right
side also collapses — but at $k$ numbers, with real training gradients,
*which* sums collapse depends on the grouping. Multiply by billions of
additions per training run and the run's outcome depends on the order in
which its reductions execute.

## The consequence: order is identity

A deterministic trainer must therefore treat the reduction order of every
summation as **part of the specification** — not an implementation detail
to be optimized freely. dashi inherits this discipline from tempura's
kernel numerics (its controlled-reduction-order kernels) and applies it to
training:

- `matmul_f32` accumulates `acc += a[·] * b[·]` in ascending `l` order —
  and `matmul_backward_f32` pins its own orders, chosen once.
- AdamW's element update is a fixed sequence of ops per element; the
  element loop is ascending. (Elements are independent, so element *order*
  cannot matter — but each element's op *sequence* still is.)
- The ring allreduce defines its order as the schedule itself — see
  [the distributed section](../distributed/ring-allreduce/).

## What this buys

**Bit-identity across runs.** Same inputs, same code path, same bits —
every time, on every host with the same floating-point semantics. A
checkpoint isn't "a similar model" to the one from yesterday's run; it is
*the same model*.

**Diffable experiments.** Change one variable — a data ablation, a
hyperparameter, a world size — and any difference in the trajectory is
attributable to that variable. Without pinned orders, you cannot distinguish
"the ablation changed learning" from "the summations happened to group
differently this time."

**Honest tolerance bands.** When dashi compares an f32 kernel against an
f64 analytic reference, the comparison is a rounding-band check, not an
equality check — and the band is measured, not guessed (the proptests pin
`1e-4` relative for matmul-scale sums, and would fail loudly if the band
were wrong).

## What it costs

Order-pinned reduction forecloses some optimizations: tree reductions,
atomic accumulation, arrival-order-dependent streaming sums. That is the
price of the product. Where speed demands those forms (large GPU kernels),
tempura's DualPipeline discipline applies: the fast kernel is gated against
the order-faithful reference with a *measured* tolerance band and an
explicit decision — never silently.

One special case deserves emphasis: **the distributed sum**. Across ranks,
arrivals are nondeterministic — bytes land when the network lets them. A
naive implementation would make the gradient sum depend on arrival order,
destroying determinism at exactly the layer where it is hardest to
diagnose. The ring allreduce solves this structurally, and that is the
subject of [its own page](../distributed/ring-allreduce/).
