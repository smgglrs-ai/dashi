+++
title = "Verification"
description = "What each tool proves about a trainer: Kani, finite differences, proptest, TLA+."
sort_by = "weight"
weight = 50
template = "docs/section.html"

[extra]
toc = false
+++

tempura's verification-first rule applies unchanged: **new code without
verification is incomplete code.** But a trainer stresses the toolbox in
different places than an inference engine — backward passes are index
arithmetic minefields, and float properties dominate.

- [Gradient gates](gradient-gates/) — finite differences as a proof
  technique, and why f64 validates the formula while f32 validates the
  implementation.
- [Kani harnesses](kani-harnesses/) — bounded safety for the index
  arithmetic of backward passes, and where harnesses are allowed to run.
- [Verus proofs](verus/) — unbounded deductive proofs for the
  deterministic core: the RNG bijection, the epoch wrap, optimizer
  invariants, and the drift contract that keeps the model honest.
