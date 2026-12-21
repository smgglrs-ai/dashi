+++
title = "Foundations"
description = "The mathematics a trainer stands on: shapes, adjoints, hand-written backprop, and floating-point determinism."
sort_by = "weight"
weight = 20
template = "docs/section.html"

[extra]
toc = false
+++

The mathematics that dashi implements, connected to the Rust source and the
gates that verify it. The recurring theme: in a deterministic trainer the
*order of operations is part of the specification* — not an implementation
detail.

- [Backpropagation, by hand](backprop/) — the chain rule as adjoints;
  deriving `dA = dC·Bᵀ` and the RMSNorm backward from first principles.
- [Reduction order is the spec](reduction-order/) — IEEE 754, associativity
  failure, and why dashi pins loop orders like tempura pins kernel numerics.
