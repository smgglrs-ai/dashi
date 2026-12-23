#!/bin/bash
# rung-1 overnight driver: 4 arms, deadline-capped at 07:30 CET, detached.
BASE=$HOME/Code/github.com/smgglrs-ai/dashi
R=$BASE/target/release/dashi-exp
RES=$BASE/results-fishtank
mkdir -p $BASE/rung1-arms
DEADLINE=$(date -d "07:30" +%s)

ARM() {
  name=$1; shift
  wd=$BASE/rung1-arms/$name
  mkdir -p "$wd"
  ln -sfn "$RES" "$wd/results"
  T=$(( DEADLINE - $(date +%s) - 120 ))
  echo "[$(date +%H:%M:%S)] launching $name timeout=${T}s" >> $RES/rung1-driver.log
  ( cd "$wd" && systemd-run --user --quiet --scope -p MemoryMax=4G -p MemorySwapMax=0 \
      nice -n 10 timeout "$T" "$R" run "$@" > "$RES/$name.stdout.log" 2>&1 ) &
}

ARM tinymlm-cos-wd01 --model tinymlm --lr 0.004 --lr-schedule cosine --warmup 500 --lr-min 0.00001 --wd 0.1 --frac 0.4 --batch-size 64 --steps 45000 --eval-every 250 --tag tinymlm-cos-wd01
ARM tinymlm-cos-wd0  --model tinymlm --lr 0.004 --lr-schedule cosine --warmup 500 --lr-min 0.00001 --wd 0   --frac 0.4 --batch-size 64 --steps 45000 --eval-every 250 --tag tinymlm-cos-wd0
ARM b512-lrsqrt8-20k --batch-size 512 --lr 0.00283 --wd 0.1 --steps 20000 --tag b512-lrsqrt8-20k
ARM b384             --batch-size 384 --lr 0.001 --wd 0.1 --steps 20000 --tag b384
wait
echo "[$(date +%H:%M:%S)] all arms exited" >> $RES/rung1-driver.log
echo done > $RES/rung1-driver.done
