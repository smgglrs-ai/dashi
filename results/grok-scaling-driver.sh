#!/bin/bash
set -u
cd ~/Code/github.com/smgglrs-ai/dashi
LOG=results-fishtank/driver.log
echo "[driver] start $(date -Is)" >> "$LOG"
./target/release/dashi-exp det-gate --steps 300 --batch-size 512 --lr 0.00283 --wd 0.1 > results-fishtank/grok-detgate-b512-lrsqrt8.txt 2>&1
if [ $? -ne 0 ]; then
  echo "[driver] det-gate FAIL - arms NOT launched $(date -Is)" >> "$LOG"
  exit 1
fi
echo "[driver] det-gate PASS $(date -Is)" >> "$LOG"
timeout 6h ./target/release/dashi-exp run --batch-size 512 --lr 0.00283 --wd 0.1 --steps 12000 --tag b512-lrsqrt8 > results-fishtank/grok-b512-lrsqrt8.stdout.log 2>&1 &
timeout 6h ./target/release/dashi-exp run --batch-size 256 --lr 0.001 --wd 0.1 --steps 22000 --tag b256 > results-fishtank/grok-b256.stdout.log 2>&1 &
timeout 6h ./target/release/dashi-exp run --batch-size 128 --lr 0.001 --wd 0.1 --steps 45000 --tag b128 > results-fishtank/grok-b128.stdout.log 2>&1 &
wait
echo "[driver] all arms done $(date -Is)" >> "$LOG"
