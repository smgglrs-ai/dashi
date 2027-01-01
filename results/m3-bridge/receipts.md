# The M3 bridge receipts — the anchor replayed + the two-engine oracle (tempura#62 T1, 2027-01-01)

The tempura serving round consumed this repo's M2 artifacts as its
inputs; these receipts certify the chain the oracle stood on. Platform:
gx10-a772 (aarch64, the recorded identity's host class), dashi @
31c0bba (the M2 merge) + the oracle branch (421135a), rustc 1.101.0 for
the dashi build (the rust-toolchain pin), nightly-2027-01-01
(1.103.0-nightly) for the combined oracle build (tempura's aarch64
NEON-gate exception, #58).

## 1. The anchor replay (the recorded protocol, fresh 0->200)

    ./target/release/dashi-exp run --model tinymlm --steps 200 \
      --eval-every 1000 --checkpoint-every 100 --resume-every 100 \
      --gpu-offload --tag grok-tinymlm-m3-replay

- anti-vacuity: 8800/6800/800 launches (steps x layers x 41) — the
  recorded fresh-leg counts;
- wall 50s (4.0 steps/s);
- final @ 200: train_loss=4.576938 train_acc=0.0120
  **val_loss=4.596737 val_acc=0.0087** — the recorded eval line,
  verbatim;
- shas (the recorded triple, all MATCH):
  - chronology.dshl f8e6208b8dd02199b4734fb684470f8fb5ffae95ae706f49d3da1cae1e41864f
  - step-200.dshk   c5d4c42fbc8096b0cef5f3ea7b84feb6bf185746f8438bb033d363a4193ea916
  - resume-200.dshk 94bd185cf2576555dbf2f3a819071e7d959a8cc60db1088c8d05247dc8869ca7
- store: results/grok-grok-tinymlm-m3-replay-store/run-2416795373/
  (the chronology.dshl is committed alongside this file; the .dshk
  checkpoints stay on the node — the protocol + shas are the durable
  record, the M1/M2 discipline).

## 2. The export re-verification (from the replayed checkpoint)

Both flavors re-exported and sha-verified BYTE-IDENTICAL to the
committed artifacts of record, plus the --verify round-trip gate green:

    f32:   52b59e4b668cee642f509a97ee66440e438e924f3e613d61fb40fe16f505ccd0
    tq2_0: 7b6516c720205296b2f37c063a33c19477e0205e2bf4748ef48eb30df10bd75a

## 3. The two-engine oracle (tinymlm-oracle, the serve-oracle feature)

dashi's own forward (the replayed anchor through dashi's kernels) vs
tempura's new MLGRU reference forward (the exported GGUF), 5663 val
probes (the recorded dataset identity's full split, p=97), teacher-forced
at the response position:

- stage 1 (f32 flavor): mean |Δlogit| < 5e-7 (prints 0.000000), max
  3.0e-6, mean ΔCE +0.000000, CE ratio 1.000000, argmax agreement
  5663/5663 (100%).
- stage 2 (tq2_0 flavor): mean |Δlogit| 1.5e-5, max 6.3e-5, CE ratio
  1.000000, argmax agreement 5663/5663 (100%).
- the stage-2 − stage-1 delta is the fp16 absmean-scale seam (~1.5e-5
  mean) — matching tempura's independent internal flavor-band gate
  (engine/tests/mlgru_anchor.rs) exactly.
- anti-vacuity (--recorded-ce): the oracle's dashi side reproduces the
  recorded eval line EXACTLY (val_loss=4.596737 val_acc=0.0087 over the
  3000-pair stride subsample) — the oracle's ground truth is the
  recorded trajectory, not a reimplementation's output.

The band vs the ternary loop's (stage-1 1.3e-4 / stage-2 3.4e-4): the
MLGRU bridge runs ~10x tighter — the same-op-sequence reference forward
(tempura mirrors dashi's exact f32 op order) plus the anchor's small
weight scale. The bands are MEASURED (never assumed from the ternary
loop's numbers), per the grooming's instruction.

Logs: m3-oracle-stage1.log, m3-oracle-stage2.log, m3-cutile-build.log,
m3-oracle-build.log (the aarch64 build receipts).
