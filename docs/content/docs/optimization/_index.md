+++
title = "Optimization"
description = "SGD to AdamW, and what determinism demands of an optimizer."
sort_by = "weight"
weight = 30
template = "docs/section.html"

[extra]
toc = false
+++

The optimizer is where training math meets state: per-parameter moments
accumulated across steps, schedules, and decay. In dashi the optimizer is
also where the determinism contract is easiest to break by accident — a
single out-of-order accumulation or an implementation-dependent transcendental
would fork trajectories.

- [AdamW, bit by bit](adamw/) — moments, bias correction, decoupled weight
  decay, and the gates that pin the update.
