+++
title = "Gradient gates"
description = "Finite differences as a proof technique: f64 validates the formula, f32 validates the implementation."
weight = 10
template = "docs/page.html"

[extra]
toc = true
math = true
+++

A hand-written backward pass can be wrong in two completely different
ways, and dashi gates each with a different comparison:

1. **The formula is wrong** — a dropped term, a transposed index, a missing
   dependence (the classic: forgetting that perturbing an RMSNorm input
   also moves the shared scale). The implementation faithfully computes
   the wrong thing.
2. **The implementation is wrong** — an off-by-one, a wrong stride, a
   reduction accumulated into the wrong register. The formula on paper is
   fine.

## The two-sided gate

For every backward kernel, the proptest builds a random small instance and
a scalar loss $J(\theta) = \langle \text{output}, R \rangle$ with a random
projector $R$, then checks:

**Formula validation (f64).** Central finite differences in double
precision:

$$\frac{\partial J}{\partial \theta_i} \approx \frac{J(\theta + h e_i) - J(\theta - h e_i)}{2h}, \qquad h = 10^{-6}$$

compared against the analytic adjoint at tolerance `1e-6` (relative, with
an absolute floor). In f64 with inputs bounded to $[-2, 2]$ and small
dimensions, the FD error is dominated by $h^2$ roundoff — far below the
gate. A dropped term or transposition produces errors *orders of magnitude*
above it.

**Implementation validation (f32).** The f32 kernel's output compared
against the f64 analytic gradient, in a rounding band (`1e-4` relative for
matmul-class sums). The f32 kernel cannot match f64 exactly — that is the
nature of f32 — but it must sit inside the band. A stride bug lands
*outside* the band; harmless rounding stays *inside* it.

## Why both sides matter

Finite differences alone in f32 would be treacherous: the FD noise floor
in f32 is close to the signal at practical step sizes. The f64 leg makes
FD trustworthy; the f32-vs-f64 leg isolates implementation error from
rounding. Three artifacts, two comparisons, each catching what the other
cannot see — the same triangulation tempura's DualPipeline does for
kernels.

## Proptest as the driver

The gates are property tests (`proptest`), sweeping:

- dimensions (`m, k, n` over small ranges — every shape class including
  ragged ones),
- seeds (driving `dashi-data`'s SplitMix64, so every generated instance is
  itself reproducible from a recorded seed — the rig's philosophy applied
  to its own test suite),
- both parameter groups (perturbing $A$ and $B$; perturbing $x$ and $w$).

A failing case shrinks to a minimal counterexample and prints its seed,
so the failure replays bit-for-bit during debugging.

## The identity tests beneath

Under the proptests sit cheap exact tests that pin structural facts: with
$B = I$, the matmul backward must return $\bar{A} = \bar{C}$ and
$\bar{B} = \bar{C}$; the RMSNorm backward at $x = 0$ must zero the
$w$-gradient. These are the fast lane for CI — exact, seedless, and
zero-flake — while the FD proptests are the slow lane that actually
validates the math.
