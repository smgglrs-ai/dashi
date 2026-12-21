+++
title = "Backpropagation, by hand"
description = "The chain rule as adjoint arithmetic — deriving the matmul and RMSNorm backward passes from first principles."
weight = 10
template = "docs/page.html"

[extra]
toc = true
math = true
+++

dashi has no autograd. Every backward pass is hand-written, which means
every backward pass is *readable* — and provable. This page derives the two
that ship in v0; the discipline is the same for every block that follows.

## The chain rule as a table of adjoints

Backprop computes adjoints: if $L$ is the loss and $y = f(x)$, the adjoint
of $x$ is $\bar{x} = \partial L / \partial x$. For a composition, adjoints
flow backwards through the local derivatives:

$$\bar{x} = J_f(y)^T \, \bar{y}$$

where $J_f^T$ is the transpose (adjoint) of the Jacobian. Hand-writing
backprop is nothing more than working out this transpose for each block,
once, with fixed loop order.

## Matmul

Forward: $C = AB$ with $A \in \mathbb{R}^{m \times k}$,
$B \in \mathbb{R}^{k \times n}$, so $C_{ij} = \sum_l A_{il} B_{lj}$.

The adjoint of $C$ is a matrix of upstream gradients $\bar{C}$. Applying
the transpose of the Jacobian entry by entry:

$$\bar{A}_{il} = \frac{\partial L}{\partial A_{il}} = \sum_j \bar{C}_{ij} \frac{\partial C_{ij}}{\partial A_{il}} = \sum_j \bar{C}_{ij} B_{lj}$$

which is exactly $\bar{A} = \bar{C} B^T$ — the upstream gradient times the
transposed *other* operand. Symmetrically $\bar{B} = A^T \bar{C}$.

That is the whole derivation, and it is the implementation:
[`matmul_backward_f32`](https://github.com/smgglrs-ai/dashi/blob/main/dashi-kernels/src/matmul.rs)
— with the loops written so the reduction order matches the forward's.

```rust
// d_a[i][l] = sum_j d_out[i][j] * b[l][j]   (fixed order: j ascending)
for i in 0..m {
    for l in 0..k {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += d_out[i * n + j] * b[l * n + j];
        }
        d_a[i * k + l] = acc;
    }
}
```

## RMSNorm

Forward: $y = w \odot \hat{x}$ where
$\hat{x} = x \, s$ and $s = (\text{mean}(x^2) + \varepsilon)^{-1/2}$.

The $w$-gradient is easy — $y_i$ depends on $w_i$ directly:

$$\bar{w}_i = \bar{y}_i \, s \, x_i$$

The $x$-gradient is where hand-written backprop earns its keep: perturbing
$x_j$ moves $\hat{x}_j$ *and* the shared scale $s$. Both terms:

$$\bar{x}_j = s\, w_j\, \bar{y}_j + \frac{\partial s}{\partial x_j} \sum_i w_i x_i \bar{y}_i$$

From $s = (\text{mean}(x^2) + \varepsilon)^{-1/2}$:

$$\frac{\partial s}{\partial x_j} = -\frac{s^3 x_j}{n}$$

so the full adjoint, as implemented in
[`rmsnorm_backward_f32`](https://github.com/smgglrs-ai/dashi/blob/main/dashi-kernels/src/rmsnorm.rs):

$$\bar{x}_j = s\, w_j\, \bar{y}_j - \frac{s^3 x_j}{n} \sum_i w_i x_i \bar{y}_i$$

The inner sum $\sum_i w_i x_i \bar{y}_i$ is reduced in ascending index
order — a single fixed order, chosen once and never varied, so every replay
of every training run produces the same bits.

## How we know the backward is right

Two gates per kernel (see [the verification section](../verification/gradient-gates/)):

1. **Formula validation** — central finite differences in f64:
   perturb each input, measure $\partial L / \partial \theta$, compare to
   the analytic adjoint. If the derivation above dropped a term (the
   $\partial s / \partial x_j$ term is the classic omission), this catches
   it at `1e-6`.
2. **Implementation validation** — the f32 kernel must sit inside the f32
   rounding band of the f64 analytic gradient: same formula, coarser
   arithmetic.

The point of writing backward by hand is not performance — it is that the
trust base shrinks to *this page of arithmetic*.
