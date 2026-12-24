#!/bin/bash
# probe90k driver: the 90k wd-0.01 ignition probe (dashi #1), deadline-capped 08:50 CET 2026-12-25.
# Service-unit launch (survives ssh death); recorded arm = arms10 tinymlm-wd001 with steps 45000 -> 90000.
BASE=$HOME/Code/github.com/smgglrs-ai/dashi
R=$BASE/target/release/dashi-exp
RES=$BASE/results-fishtank
name=tinymlm-wd001-90k
wd=$BASE/probe90k-work/$name
mkdir -p "$wd"
ln -sfn "$RES" "$wd/results"
DEADLINE=$(date -d "2026-12-25 08:50" +%s)
T=$(( DEADLINE - $(date +%s) - 120 ))
echo "[$(date +%F\ %T)] launching $name timeout=${T}s (service dashi-probe90k)" >> $RES/probe90k-driver.log
systemd-run --user --unit=dashi-probe90k \
  --property=MemoryMax=4G --property=MemorySwapMax=0 --property=Nice=15 \
  bash -c "cd \"$wd\" && exec timeout \"$T\" \"$R\" run --model tinymlm --lr 0.004 --lr-schedule cosine --warmup 500 --lr-min 0.00001 --wd 0.01 --frac 0.4 --batch-size 64 --steps 90000 --eval-every 250 --tag $name > \"$RES/probe90k-$name.stdout.log\" 2>&1"
