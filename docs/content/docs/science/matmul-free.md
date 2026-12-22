+++
title = "A MatMul-free model in dashi"
description = "TinyMLM: an MLGRU recurrent token mixer plus a ternary FFN — the architecture that makes the weight path decidable, and what changes for verification."
weight = 55
template = "docs/page.html"

[extra]
toc = true
math = true
+++

*Scalable MatMul-free Language Modeling* (Zhu et al., arXiv:2406.02528)
replaces both MatMul-heavy components of a transformer: attention becomes
a gated recurrence over the sequence (the MLGRU), and every dense layer
becomes a BitLinear — a projection whose weights are ternary
({-1, 0, +1}), so the "matmul" degenerates into add/sub/skip
accumulation. The paper's 370M/1.3B/2.7B models land within a few points
of Transformer++ baselines, train with 61% less memory, and infer with
>10× less.

For dashi this architecture is not just another model — it is the
**maximal-verification showcase**:

- **The weight path is integer-decidable.** A ternary projection
  `y = x ⊛ W̃` is a sum of additions and negations selected by codes in
  {-1, 0, +1}. There is no floating-point approximation *in the weight
  path at all* — the class of computation Kani reasons about best
  (pure integer/branch arithmetic), and the class where
  interpretability becomes combinatorial-exact: a weight either
  contributes, subtracts, or does nothing, provably.
- **The token mixer has no KV cache.** The MLGRU state is a fixed
  `d`-vector: O(1) inference memory and O(d) work per token, versus the
  transformer's growing cache. Fewer buffers to pin, fewer reduction
  orders to fix.
- **Training carries latent full-precision weights; the forward
  quantizes them.** This is quantization-aware training (QAT) with a
  straight-through estimator (STE) — and it forces the honest
  distinction between *the gradient of the loss* (which the quantizer
  makes locally constant — true finite differences w.r.t. a latent
  weight are ~0) and *the training signal we choose to use* (the STE,
  a definition, not a derivative).

This is rung 0 of the scale ladder: TinyMLM at science scale, on the
same mod-97 grokking task, recorded with the same determinism contract.

## The MLGRU token mixer

The paper's form (§6.3.1), per timestep, with input `x_t` and state
`h_{t-1}` (`h_{-1} = 0`):

$$
\begin{aligned}
f_t &= \sigma(x_t \circledast W_f + b_f) \\
c_t &= \tau(x_t \circledast W_c + b_c) \\
h_t &= f_t \odot h_{t-1} + (1 - f_t) \odot c_t \\
g_t &= x_t \circledast W_g + b_g \\
o'_t &= g_t \odot \sigma(h_t) \\
o_t &= o'_t \circledast W_o + b_o
\end{aligned}
$$

where ⊛ is ternary accumulation, σ is the sigmoid and τ is SiLU. This
is a GRU with the hidden-state weight matrices removed (which is what
makes it *linear through time* and removes the O(n³) recurrence), a
data-dependent output gate added, and every remaining weight ternarized.
The leakage unit `f_t ⊙ h_{t-1} + (1-f_t) ⊙ c_t` is pure elementwise
arithmetic — no matmul anywhere in the recurrence.

`dashi-kernels/src/mlgru.rs` implements exactly these equations:
forward unrolled t-ascending, and a hand-written backward through time
whose state-adjoint chain runs t-descending — the mathematically forced
direction, since `d_h_t` receives `f_{t+1}·d_h_{t+1}` from the future.
Every *parameter* gradient accumulates t-ascending, mirroring the
forward. The BPTT formula is gated by two-sided finite differences over
every element of `a_f`/`a_c`/`a_g` — the gate that catches a crossed
wire in the future-share term, which pointwise checks cannot see.

## Ternary QAT

BitNet-style absmean quantization (the paper's Algorithm 1
`weight_quant`): training carries latent `W`; each forward computes

$$
\text{scale} = \mathrm{mean}(|W|), \qquad
\text{code} = \mathrm{clamp}(\mathrm{round}(W/\text{scale}), -1, +1)
$$

and uses the effective weight `code · scale ∈ {−scale, 0, +scale}`. The
codes are *cached* in the forward pass and the backward consumes
exactly those codes — the adjoint flows through the quantized weights
(`d_x = W̃ᵀ d_y`), while the latent gradient is the straight-through
outer product `d_W = d_y ⊗ x_normed`, as if round-and-clamp were the
identity.

The STE deserves an honest paragraph. The true derivative of the loss
w.r.t. a latent weight is zero almost everywhere (perturb a latent a
little and, unless a code flips, nothing changes) — and unboundedly
large at code-flip boundaries. Neither is a useful training signal. The
STE is a *chosen* surrogate: it is exactly the gradient of the loss
when the quantized weights are held fixed, which is precisely the
regime every *other* parameter lives in. That is why dashi's end-to-end
gradient gate probes the non-latent parameters (embeddings, heads,
norms, gains, biases): there the backward must match true finite
differences exactly, codes held fixed — and it does, at ~1e-5 relative.
The latent path is validated the only way it can be: kernel-level
adjoint tests plus the training smoke — the QAT loop must actually
drive the ternary codes toward a task.

Documented divergences from the reference implementation
(`mmfreelm`), each a tie-break of a genuinely ambiguous point:
rounding is half-away-from-zero (Rust `f32::round`) where torch rounds
half-to-even; the embedding and lm_head both stay f32 (the paper's
framework; the released checkpoints ternarize the lm_head); the
forget-gate lower bound ("cummax", §6.3.1's last paragraph, "omitted
for brevity" in the paper itself) is omitted here too at 2-layer
science scale; activations stay f32 (the vanilla BitLinear training
path — the fused int8-activation path is the GPU efficiency arm).

## What changes for verification

- **Kani's showcase class.** `ternarize` proves, for any bounded latent,
  that every code lands in {-1, 0, +1} and the scale is the clamped
  absmean — the decidable invariant of the whole MatMul-free weight
  path. The accumulates prove finiteness and bounds over any *symbolic
  ternary* code matrix — the integers are the trusted alphabet.
- **Fewer pinned orders, pinned harder.** A recurrence has exactly one
  natural order (ascending through time; descending for the adjoint
  chain) — there is no reduction-order freedom to get wrong, and the
  orders that exist are pinned in the kernel docs and gated.
- **A new gradient-gate honesty.** With QAT, "the backward matches
  finite differences" is no longer universally true *by design* — the
  gate's job splits: exact-FD on everything around the codes, and
  training-level validation through the STE. Knowing where the true
  gradient does and does not exist is part of the architecture now.
- **The interpretability endgame.** A trained TinyMLM's dense weights
  are 262k ternary codes — a combinatorial object. Counting,
  flipping, and abstracting code subsets is decidable in the strict
  sense; the transition-inspection program gets a new class of probe.

## The rung-0 control experiment

Does the architecture train *at all* on the grokking task — through
the ternary bottleneck, with a recurrent mixer that sees one token at a
time? The harness answer (`--model tinymlm` on the unchanged mod-97
machinery), three capped/niced laptop arms at smoke scale, each with
its det-gate (2×300 steps, bit-identical) PASS:

- **It trains.** The learnable structure is learned: the constant `'='`
  at position 1 reaches cross-entropy 0.003 within 500 steps, position
  0 picks up marginal structure, and the logits grow confident
  (max |logit| ≈ 12). The unit-scale QAT smoke memorizes a repeating
  pattern 2.67 → 0.11 in 100 steps — straight through the ternary
  bottleneck.
- **The answer position does not leave chance at this recipe.** In all
  three arms — `wd=0.1, lr=1e-3` (the TinyModel-tuned values),
  `wd=0.1, lr=1e-2` (the paper's §6.4 large-lr ratio), `wd=0,
  lr=1e-3` — the response-position train/val accuracy stays at ~1%
  (chance = 1/98) through 3,000 steps, with train CE hovering at the
  uniform 4.585. TinyModel at the same shape memorizes by step 1,500.

The reading: the ternary lattice makes early *memorization* a
fundamentally different regime — between code flips the loss is
locally flat in the latents, so the descent TinyModel enjoys becomes
a stochastic search over a discrete weight space, and the recipe
(learning rate schedule especially — the paper trains with cosine
decay + halving and observes the loss drop as lr→0, the S-curve)
does not transfer from the f32 transformer. The rung-0 conclusion is
*the recipe, not the architecture, is the current limiter* — training
works, the recorded trajectories are bit-replayable, and the first
real arm (fishtank: lr 4e-3 with a schedule, wd sweep, 30-60k steps,
TinyMLM vs TinyModel at matched shape) is queued. The rung-0
question — *does a recurrent token mixer grok, and where* — is open.
