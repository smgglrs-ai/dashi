#!/bin/bash
# dashi #4 rung 3 close-out — the d256 export + the full-format oracle matrix.
# Runs AFTER d256-run-a772.sh completes (the step-30000 checkpoint exists).
set -uo pipefail
D=~/Code/github.com/smgglrs-ai/dashi
R=~/gguf-rungs
cd $R
BIN=$D/target/release/dashi-exp
OC=$R/dashi-oracle-cutid
OL=$R/dashi-oracle-libm

CKPT=$(ls $R/results/grok-d256-cutid-store/run-*/step-30000.dshk 2>/dev/null | head -1)
if [ -z "$CKPT" ]; then echo "d256 step-30000 checkpoint NOT FOUND"; exit 1; fi
echo "checkpoint: $CKPT"

echo "=== export the d256 model (a772 cutile build, both flavors) ==="
$BIN export --checkpoint "$CKPT" --flavor f32 --out $R/grok-tern-d256-cutid-f32.gguf 2>&1 | tee export-d256.txt
$BIN export --checkpoint "$CKPT" --flavor tq2_0 --out $R/grok-tern-d256-cutid-tq2_0.gguf 2>&1 | tee -a export-d256.txt
sha256sum $R/grok-tern-d256-cutid-*.gguf | tee export-d256-shas.txt

echo "=== stage 1: arch parity (f32 flavor, quantized route) — both arms ==="
$OC --gguf grok-tern-d256-cutid-f32.gguf --checkpoint "$CKPT" --route quantized 2>&1 | tee oracle-d256-s1-cutid.txt | tail -4
$OL --gguf grok-tern-d256-cutid-f32.gguf --checkpoint "$CKPT" --route quantized 2>&1 | tee oracle-d256-s1-libm.txt | tail -4

echo "=== stage 2: FULL-FORMAT route (tq2_0, quantized = trit-dots + Q8K) — both arms ==="
$OC --gguf grok-tern-d256-cutid-tq2_0.gguf --checkpoint "$CKPT" --route quantized 2>&1 | tee oracle-d256-s2-typed-cutid.txt | tail -4
$OL --gguf grok-tern-d256-cutid-tq2_0.gguf --checkpoint "$CKPT" --route quantized 2>&1 | tee oracle-d256-s2-typed-libm.txt | tail -4

echo "=== stage 2 attribution arms (same-identity) ==="
$OC --gguf grok-tern-d256-cutid-tq2_0.gguf --checkpoint "$CKPT" --route f32 2>&1 | tee oracle-d256-s2-f32route-cutid.txt | tail -4
TEMPURA_QMM_F32=1 $OC --gguf grok-tern-d256-cutid-tq2_0.gguf --checkpoint "$CKPT" --route quantized 2>&1 | tee oracle-d256-s2-qmmf32-cutid.txt | tail -4
TEMPURA_NO_NEON_IQ=1 $OC --gguf grok-tern-d256-cutid-tq2_0.gguf --checkpoint "$CKPT" --route quantized 2>&1 | tee oracle-d256-s2-scalar-cutid.txt | tail -4
echo "=========== d256 oracle matrix done ==========="
