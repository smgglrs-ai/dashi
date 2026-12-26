# The 15k transition window — ternary vs f32 cross-arm science (dashi #3 item 2)

One-variable comparison: `grok-tern` (tiny-ternary, wd 0.1, lr 1e-3) vs
`grok-long` (f32, same recipe otherwise) — the committed checkpoint stores
probed by three harnesses, every output a pure function of the recorded
artifacts (wnorm/curv/inspect; unit-gated determinism; the inspect replay
gate honestly SKIPPED — regenerating the 60k trajectory on the laptop is a
12h run, out of laptop-safe scope; the store is hash-verified and the runs
det-gate-proven on bit-class hosts).

Harnesses: `wnorm` (per-tensor latent/quantized/noise norms, both stream
formats), `curv` (val-curvature + transition-anchored joins), `inspect
--plan grok-tern` (carry/layers/attn/offsets over the ternary window).
Artifacts: `tern-wnorm-{tensors,steps}.csv`, `f32-wnorm-{tensors,steps}.csv`,
`tern-f32-{anchored,matched}-curv.csv`, `{tern,f32}-plateau-curv.csv`,
`inspect-tern/inspection-*`.

## 1. WHERE the divergence begins: in the plateau, not the window

The behavioral divergence is fully formed before the 12.5k window opens —
it is a PLATEAU-DYNAMICS divergence:

| | ternary | f32 |
|---|---:|---:|
| memorization (train ≥99%) | 3,000 | 1,750 |
| train-loss floor through plateau | 0.036–0.098 | 0.009–0.011 |
| plateau length | 9k steps (3k–12k) | 28k steps (1.75k–37.5k) |
| val-CE precursor slope | **−2.23e-4 nats/step** | −5.6e-5 nats/step (**4.0× slower**) |
| CE at plateau end (ignition) | 1.72 @12.5k | 1.92 @37.5k |
| ignition → ≥90% | 2,250 steps | 5,000 steps (three stages) |

**Both plateaus end at CE ≈ 1.7–1.9 nats and ignite shortly after.** The
transition is CE-precursor-thresholded in both models — the noise does not
change the TRIGGER, it changes the SCHEDULE: the ternary reaches the
threshold 2.8× sooner because its precursor descends 4× faster.

The weight-norm dynamics diverge from the FIRST post-init checkpoints:
ternary latent L2 grows 39.1 → 61.7 by step 3,000 (+58%) where f32 grows
38.3 → 49.8 (+30%); by 12.5k the ternary latent L2 is **1.7×** the f32
weight L2 (98.8 vs 58.3).

## 2. The mechanism numbers: the noise is a standing capacity mask

The absmean quantization keeps a STANDING noise ball `n = w − Q(w)` that
the forward never sees:

| step | tern lat L2 | tern noise L2 | noise/lat | zero-code frac | mean scale γ | f32 lat L2 (matched) |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 39.09 | 18.27 | 0.467 | 0.281 | 0.048 | 38.31 |
| 3,000 | 61.69 | 38.15 | 0.618 | 0.325 | 0.062 | 49.75 |
| 9,500 | 91.76 | 68.27 | 0.744 | 0.358 | 0.079 | ~54.5 |
| **12,500** | 98.81 | 74.06 | **0.750** | 0.361 | 0.085 | 58.32 |
| 15,000 | 101.26 | 75.45 | 0.745 | 0.360 | 0.089 | 58.12 |
| 20,000 | 100.84 | 75.00 | 0.744 | 0.358 | 0.090 | 60.88 |
| 60,000 | 85.31 | 59.46 | 0.697 | 0.387 | 0.081 | 51.81 |

- **The noise is 0.75 of the latent L2 at the transition** — three quarters
  of the latent weight mass is invisible to the forward (36% of elements
  quantize to code 0; their growth is unopposed by the loss, only wd decays
  them — the latent ball grows to 1.7× f32's weight while the EFFECTIVE
  weight the forward uses is `q_l2 ≈ 48–50`, i.e. **0.83× the f32 weight at
  matched steps**).
- **noise/(one wd step) ≈ 7,400×**: the standing noise outstrips the
  per-step decay term (lr·wd = 1e-4 of the weight) by three-plus orders of
  magnitude. The honest framing: the quantization noise is NOT a decay
  term — it is a standing capacity mask. For scale: wd's CUMULATIVE
  shrinkage over the 12.5k-step plateau is 1 − e^(−1.25) ≈ 71%, the same
  order as the 75% standing mask — but wd shrinks weights while the noise
  merely hides them.
- **Memorization is capped, not just delayed**: the ternary train loss
  floors at 0.036–0.098 vs f32's 0.009–0.011 at matched steps (3–4×). The
  ternary model CANNOT fully memorize at this grid — the optimizer cannot
  spend 28k steps perfecting memorization it cannot complete, and the
  generalization pressure wins the race early.
- **Post-transition consolidation**: latent L2 shrinks 101 → 85 by 60k,
  the zero-fraction rises to 0.387 — the late phase prunes the noise ball.

## 3. The transition shape: smooth single-S vs violent multi-ignition

Transition-anchored (tern center 15,000; f32 center 42,500; ±3,500 steps):

| | ternary | f32 |
|---|---:|---:|
| curvature peak \|d2\| | **0.142** pts/interval @ 14,000 | **0.368** @ 39,750 (2.6×) |
| largest single-interval climb | +13.5 pts @ 14,000 | +25.9 pts @ 39,750 |
| shape | single progressive S (12.75k → 15k) | bump @37.5k → re-plateau → spike @39.5k → 2nd ignition @39.75k → consolidation ~70% → final climb @41.5k |
| window CE slope | −3.0e-4 nats/step | −2.6e-4 nats/step (≈ same) |

The ternary transition is QUICKER and SMOOTHER; the f32 transition is a
three-stage violent affair with optimization instability inside it (train
loss spiking to 0.56 at 39.5k, val cratering to 41.6% before the second
ignition). The ternary carries a small version of the same instability
(13.75k: train 0.107, val hesitates at 68.5%) but it does not derail the
climb.

## 4. What is PRESERVED: same circuit family, same site

- **l1.ffn leads both transitions** — residual-stream change share 57–59%
  (ternary, 12.5k→15.5k) vs 79% (f32, 37.5k→40k): same locus, broader
  support in the ternary (l1.attn 17%, l0.ffn 17% vs f32's 7%/8%).
- **Not a carry switch in either**: carry and no-carry accuracy rise
  together (ternary at 12.5k: 57.6%/51.8%; both ~90% by 15k).
- **The plateau error-offset family is shared**: the ternary plateau shows
  the same ±19/±39/±40 signature (top offsets at 12.5k: −19×7.0%,
  +19×4.4%, +39×3.4%, −39×2.8%, +40×2.4%) that the f32 Fourier round
  recorded (the ±40/±41 lobes, the k=40 ripple family).

## 5. Verdict on the implicit-regularizer read (with numbers)

SUPPORTED, and sharpened: the absmean quantization noise acts as a
**standing capacity mask** — 75% of the latent L2 hidden from the forward,
36% of codes zero — which (a) caps memorization fidelity (train-loss floor
3–4× higher), (b) holds the effective weight to 0.83× f32's at matched
steps while the latent ball balloons to 1.7×, and (c) steepens the
val-CE precursor 4×. The transition itself fires at the same CE-precursor
level (~1.7–1.9 nats) in both models, at the same circuit site (l1.ffn),
with the same error-offset plateau family — the noise changes the SCHEDULE
(2.8× earlier) and the SHAPE (smooth single-S vs violent three-stage), not
the circuit target or the trigger.

## 6. The SVD cross-check (`svd --plan grok-tern`): same mechanism class,
## entirely different weight geometry

The f32 round's recorded verdict: rank-stable weights that EQUALIZE
(σ₂/σ₁ 0.80 → 0.99), a diffuse ~45-direction activation change, the
answer modes + k=40 ripple visible in the FFN basis. The ternary window
(svd-tern/, steps 6k/10k/12.5k/13.5k/15k/16k):

- **The weight geometry is NOT the same — it is fundamentally
  different.** f32's l1.w_down equalizes toward isotropy; the ternary's
  latent l1.w_down is **rank-1-dominated: σ₁ = 59.8 against ||w||_F =
  65.0 at 12.5k (92% of the energy in ONE direction), σ₂/σ₁ ≈
  0.08–0.11 flat through the transition** (0.082 @6k → 0.107 @16k), with
  σ₁ GROWING through the plateau (44.0 → 59.8). The f32 matrix carries
  ||w||_F ≈ 16.8 near its own transition — the ternary latent is ~4×
  larger and organized around a dominant direction (the grid's signature:
  weights must clear 1.5γ ≈ 0.16 to quantize to ±1, and the ones that
  matter concentrate).
- **The activation-side transition is the same class**: the
  response-position delta stays DIFFUSE and ~50-direction through every
  window (eff rank @0.9 = 48–52, top-1 share ≈ 0.06), with a smooth
  monotone σ decline — no directional flip, no mid-transition energy dip
  (the f32 dip is part of its violent three-stage signature).
- **The k=24/40 mode family appears in both FFN output bases** (e.g.
  10k out rank-7 k=40 share 0.141; 13.5k out rank-4 k=40 0.184; 15k out
  rank-6 k=24 0.165) — less concentrated than f32's 18.1% single-direction
  k=40 share, same family.

So: the CIRCUIT (site, mode family, diffuse sharpening) is preserved; the
SUBSTRATE (weight geometry) is transformed by the quantization grid — the
behavioral invariance rides on top of a completely reorganized latent
geometry. (The svd summary's title line still says "grok-long" — a
hardcoded template string; the config line beneath it carries
model=tiny-ternary and the outputs live in svd-tern/.)

Predictions this makes for the wd/lr bracket (item 3, running on
gx10-9b99): if the standing mask is doing the regularization work, lowering
wd should NOT abolish the early transition (the mask survives wd → 0); the
lr rungs should scale the precursor slope and shift the transition step
roughly with the lr change.
