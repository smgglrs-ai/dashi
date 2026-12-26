+++
title = "Distributed"
description = "Data-parallel training over an order-faithful ring collective."
sort_by = "weight"
weight = 40
template = "docs/section.html"

[extra]
toc = false
+++

Training across machines is where determinism usually dies: arrival order
becomes a hidden input to every gradient sum. dashi's answer is structural,
not configurational — the collective's reduction order is fixed by its
schedule, so timing perturbs when bytes move, never what the sum is.

- [The DP step](dp-step/) — combine then optimize; the contract every rank
  signs.
- [The ring allreduce](ring-allreduce/) — the org's `tp-ring` crate (git dep, org #7), the schedule
  identity, and why world size is part of an experiment's identity.
