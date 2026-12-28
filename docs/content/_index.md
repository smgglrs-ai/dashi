+++
title = "dashi"

[extra]
lead = 'A proven-Rust, deterministic training rig: same seed + world size + sharding = bit-identical runs, replayable and diffable. dashi trains, <a href="https://smgglrs-ai.github.io/tempura">tempura</a> inspects. The verification method taught across the org: <a href="https://smgglrs-ai.github.io/org/docs/method/">smgglrs-ai.github.io/org/docs/method</a>.'
url = "/docs/getting-started/"
url_button = "Get started"
repo_version = "GitHub"
repo_license = "Open-source Apache-2.0 License."
repo_url = "https://github.com/smgglrs-ai/dashi"

[[extra.menu.main]]
name = "Learn"
section = "docs"
url = "/docs/science/"
weight = 5

[[extra.menu.main]]
name = "Docs"
section = "docs"
url = "/docs/getting-started/"
weight = 10

# ── Feature cards (grid) ──

[[extra.list]]
title = "Determinism is the product"
content = "Same seed + world size + data sharding = bit-identical training runs. No wall-clock, no hash iteration order, no arrival-order-dependent reductions. A run is <em>replayable</em>, so every observation about a trained artifact is a fact about the artifact, not about the run."

[[extra.list]]
title = "No autograd"
content = "Backward passes are hand-written, one per differentiable block, with fixed reduction orders — the same order-faithful discipline as tempura's kernels. There is no autograd engine in the trust base."

[[extra.list]]
title = "Order-faithful collectives"
content = "Data-parallel gradient sync over the org's <code>tp-ring</code> crate (git dep, org #7): the reduction order IS the schedule, bit-exact against an order-faithful reference, independent of message timing. World size is part of the experiment's identity."

[[extra.list]]
title = "Verification-first"
content = "Kani harnesses prove safety on bounded inputs; finite-difference proptests validate every backward pass's formula; TLA+ models the DP protocol. New code without verification is incomplete code."

[[extra.list]]
title = "Rust-native, zero Python"
content = "No PyTorch, no GIL, no Python runtime in the trust base. The trainer, the kernels, the optimizer and the collective are all Rust — the same substrate tempura proves inference on."

[[extra.list]]
title = "The closed loop"
content = "dashi trains deterministically; tempura replays the checkpoints through its instrumented, bit-reproducible forward. Findings about a checkpoint feed the next ablation arm — a reproducible science of model formation."

# ── Deep-dive sections ──

[[extra.showcase]]
title = "Why determinism is the whole point"
subtitle = "Training as an instrument, not a cauldron"
description = "Most of what we know about how models form comes from loss curves — one-dimensional shadows of a billion-dimensional trajectory. dashi's bet: make the formation process itself a reproducible object."
items = [
  { title = "Replayable formation", text = "Every data decision is a pure function of recorded parameters. Re-run any experiment, get the same bits — then perturb ONE variable and diff the trajectories." },
  { title = "Order-faithful gradients", text = "Floating-point addition is not associative, so the ORDER of every reduction is part of the spec. dashi pins reduction orders the way tempura pins kernel numerics." },
  { title = "Attribution becomes possible", text = "When 'why does the model do X' costs one deterministic retrain per hypothesis, formation science stops being archaeology and becomes an experimental method." },
]

[[extra.showcase]]
title = "The weights are a program nobody wrote"
subtitle = "What the rig is for"
description = "A trained model's forward pass is an interpreter we understand perfectly; the weights are a program gradient descent found. Interpretability is the attempt to decompile it — and decompilation needs a reproducible compiler."
items = [
  { title = "The artifact", text = "70 billion floats with no source code, no symbol table, no modularity guarantee. White-box access ≠ comprehension." },
  { title = "The fossil record", text = "Checkpoints and per-token loss chronology tell you WHEN circuits formed and WHAT data drove them — development, not decompilation, but the necessary precondition." },
  { title = "dashi + tempura", text = "A deterministic trainer feeding a deterministic inspector: the checkpoint that formed is the checkpoint you replay. Nothing else on either side changes the bits in between." },
]

+++
