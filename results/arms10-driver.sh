#!/bin/bash
# arms-10 driver: 4 arms (b512 crossing + b512 lin8 + TinyMLM rung-2 bracket), 8h hard cap, detached.
BASE=$HOME/Code/github.com/smgglrs-ai/dashi
R=$BASE/target/release/dashi-exp
RES=$BASE/results-fishtank
mkdir -p $BASE/arms10-work
DEADLINE=$(( $(date +%s) + 28800 ))

ARM() {
  name=$1; shift
  wd=$BASE/arms10-work/$name
  mkdir -p "$wd"
  ln -sfn "$RES" "$wd/results"
  T=$(( DEADLINE - $(date +%s) - 120 ))
  echo "[$(date +%H:%M:%S)] launching $name timeout=${T}s" >> $RES/arms10-driver.log
  ( cd "$wd" && systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 \
      nice -n 10 timeout "$T" "$R" run "$@" > "$RES/arms10-$name.stdout.log" 2>&1 ) &
}

ARM b512-cross  --batch-size 512 --lr 0.00283 --wd 0.1 --frac 0.4 --steps 20000 --eval-every 125 --tag b512-cross
ARM b512-lin8   --batch-size 512 --lr 0.008   --wd 0.1 --frac 0.4 --steps 15000 --eval-every 125 --tag b512-lin8
ARM tinymlm-wd001 --model tinymlm --lr 0.004 --lr-schedule cosine --warmup 500 --lr-min 0.00001 --wd 0.01 --frac 0.4 --batch-size 64 --steps 45000 --eval-every 250 --tag tinymlm-wd001
ARM tinymlm-halve-wd001 --model tinymlm --lr 0.004 --lr-schedule halving --lr-min 0.00001 --halve-every 5000 --wd 0.01 --frac 0.4 --batch-size 64 --steps 45000 --eval-every 250 --tag tinymlm-halve-wd001
wait
echo "[$(date +%H:%M:%S)] all arms exited" >> $RES/arms10-driver.log
echo done > $RES/arms10-driver.done
