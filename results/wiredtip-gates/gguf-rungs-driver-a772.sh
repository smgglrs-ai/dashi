#!/bin/bash
# dashi #4 GGUF/serving rungs — the a772 driver (rungs 2+3 execution).
# Host: gx10-a772 (claimed, gb10-a772 lease). Builds: stable 1.100.1 for the
# trainer/exporter (the recorded toolchain class), tempura's pinned
# nightly-2026-04-03 for the oracle arms (aarch64 NEON feature gates).
set -uo pipefail
D=~/Code/github.com/smgglrs-ai/dashi
R=~/gguf-rungs
LOG=$R/driver.log
cd $D

echo "=== [1] fingerprint (host-class gate) ===" | tee -a $LOG
RUSTUP_TOOLCHAIN=stable-aarch64-unknown-linux-gnu ./target/release/dashi-exp fingerprint 2>&1 | tee $R/fingerprint.txt

echo "=== [2] probe battery (the GPU kernel gates, build-trust) ===" | tee -a $LOG
RUSTUP_TOOLCHAIN=stable-aarch64-unknown-linux-gnu timeout 1800 cargo run --release -p dashi-kernels --example ternary_gpu_probe --features cutile 2>&1 | tee $R/probe-battery.txt
grep -c "ALL GATES PASS" $R/probe-battery.txt || { echo "PROBE BATTERY FAILED" | tee -a $LOG; exit 1; }

echo "=== [3] det-gate smoke ON≡OFF (the identity checksum gate) ===" | tee -a $LOG
RUSTUP_TOOLCHAIN=stable-aarch64-unknown-linux-gnu taskset -c 5-9,15-19 ./target/release/dashi-exp det-gate --model tiny-ternary --d-model 32 --d-ff 64 --batch-size 16 --steps 100 --eval-every 100 --checkpoint-every 100 2>&1 | tee $R/detgate-smoke.txt
echo "=== [4] det-gate arm shape ON≡OFF ===" | tee -a $LOG
RUSTUP_TOOLCHAIN=stable-aarch64-unknown-linux-gnu taskset -c 5-9,15-19 ./target/release/dashi-exp det-gate --model tiny-ternary --d-model 128 --d-ff 512 --batch-size 64 --steps 40 --eval-every 40 --checkpoint-every 40 2>&1 | tee $R/detgate-arm.txt

echo "=== [5] export the wired-tip model (a772 cutile build) ===" | tee -a $LOG
./target/release/dashi-exp export --checkpoint $R/step-2000.dshk --flavor f32 --out $R/grok-tern-wired-tip-f32-a772.gguf 2>&1 | tee $R/export-a772.txt
./target/release/dashi-exp export --checkpoint $R/step-2000.dshk --flavor tq2_0 --out $R/grok-tern-wired-tip-tq2_0-a772.gguf 2>&1 | tee -a $R/export-a772.txt
echo "=== [6] export-determinism gate (a772 vs laptop, cross-identity-build) ===" | tee -a $LOG
sha256sum $R/grok-tern-wired-tip-f32-a772.gguf $R/grok-tern-wired-tip-tq2_0-a772.gguf $R/grok-tern-wired-tip-f32.gguf $R/grok-tern-wired-tip-tq2_0.gguf | tee $R/export-shas.txt
cmp $R/grok-tern-wired-tip-f32-a772.gguf $R/grok-tern-wired-tip-f32.gguf && echo "F32 FLAVOR: BYTE-IDENTICAL" | tee -a $LOG || echo "F32 FLAVOR: DIFFERS" | tee -a $LOG
cmp $R/grok-tern-wired-tip-tq2_0-a772.gguf $R/grok-tern-wired-tip-tq2_0.gguf && echo "TQ2_0 FLAVOR: BYTE-IDENTICAL" | tee -a $LOG || echo "TQ2_0 FLAVOR: DIFFERS" | tee -a $LOG
echo "=== driver done ===" | tee -a $LOG
