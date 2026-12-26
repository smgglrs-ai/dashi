#!/bin/bash
# bracket-driver.sh — dashi #3 item 3: the wd/lr bracket at the ternary's own
# transition point (15k). Four sequential arms on gx10-9b99, each one variable
# away from grok-tern's recorded recipe (p=97 frac0.4 B=64 d128/h4/l2/ff512,
# lr 1e-3 constant, wd 0.1, tiny-ternary, all default seeds):
#   tern-wd001  wd 0.01  — the 90k-probe question re-asked at the ternary mark
#   tern-wd0    wd 0.0   — is explicit wd needed at all (pure noise-regularizer test)
#   tern-lr3e4  lr 3e-4   — lr grid lower rung
#   tern-lr3e3  lr 3e-3   — lr grid upper rung
# Each arm: det-gate 2x300 at the arm config FIRST (fail-closed: a red gate
# aborts the bracket), then the run to 25k steps (past the 15k transition),
# deadline-capped at 3h per arm — truncation is the designed partials path
# (resume-grade checkpoints every 5k make every boundary a continuation point).
BASE=$HOME/Code/github.com/smgglrs-ai/dashi
R=$BASE/target/release/dashi-exp
RES=$BASE/results
cd $BASE
LOG=$RES/bracket-driver.log
ARM_ORDER="tern-wd001 tern-wd0 tern-lr3e4 tern-lr3e3"
wd_of() { case $1 in tern-wd001) echo 0.01;; tern-wd0) echo 0.0;; *) echo 0.001;; esac; }
lr_of() { case $1 in tern-lr3e4) echo 0.0003;; tern-lr3e3) echo 0.003;; *) echo 0.001;; esac; }
for arm in $ARM_ORDER; do
  wd=$(wd_of $arm); lr=$(lr_of $arm)
  echo "[$(date +%F\ %T)] det-gate $arm (wd=$wd lr=$lr) starting" >> $LOG
  if ! timeout 900 $R det-gate --model tiny-ternary --wd $wd --lr $lr \
      --frac 0.4 --batch-size 64 --steps 300 --eval-every 150 \
      > $RES/detgate-$arm.txt 2>&1; then
    echo "[$(date +%F\ %T)] DET-GATE FAIL $arm — ABORTING the bracket (fail-closed)" >> $LOG
    exit 1
  fi
  echo "[$(date +%F\ %T)] det-gate $arm PASS; run starting" >> $LOG
  timeout 10800 $R run --model tiny-ternary --wd $wd --lr $lr \
    --frac 0.4 --batch-size 64 --steps 25000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 --tag $arm \
    > $RES/grok-$arm.stdout.log 2>&1
  rc=$?
  echo "[$(date +%F\ %T)] run $arm exited rc=$rc (124 = deadline truncation, partials on disk)" >> $LOG
done
echo "[$(date +%F\ %T)] bracket driver COMPLETE" >> $LOG
