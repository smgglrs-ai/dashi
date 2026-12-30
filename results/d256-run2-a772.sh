#!/bin/bash
# dashi #4 rung 3 — THE RUN: d=256 full-format arm under the NEW identity.
# Det-gate PASSED separately: results on node (detgate-d256.txt,
# checksum 0x64491ab6490b04fa cpu==gpu, 300 steps ON≡OFF bit-identical).
# systemd scope caps: MemoryMax=8G SwapMax=0; nice as the wrapped command
# (this systemd rejects -p Nice= for scopes — probed).
set -uo pipefail
D=~/Code/github.com/smgglrs-ai/dashi
R=~/gguf-rungs
cd $R
BIN=$D/target/release/dashi-exp

echo "=== THE RUN: d256, 30k steps, tiny-ternary, offloaded (the recorded recipe) ==="
RUSTUP_TOOLCHAIN=stable-aarch64-unknown-linux-gnu \
timeout 14400 systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
  nice -n 15 taskset -c 5-9,15-19 \
  $BIN run --model tiny-ternary --d-model 256 --n-layers 2 --d-ff 512 \
  --steps 30000 --wd 0.1 --lr 0.001 --frac 0.4 --batch-size 64 \
  --eval-every 250 --checkpoint-every 500 --tag d256-cutid 2>&1 | tee grok-d256-cutid.stdout.log
rc=$?
echo "=== run complete, rc=$rc ==="
tail -4 grok-d256-cutid.csv
