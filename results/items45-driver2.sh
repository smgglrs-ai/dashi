#!/bin/bash
# items45-driver2.sh — the stage-4+5 RELAUNCH after the branch-guard fix
# (b744a49: config_model_kind now reads the tiny-ternary kind). Stages 1-3
# of items45-driver.sh completed and are NOT re-run: tern-b32/tern-b128
# landed, and the wd-0.01 parent replay's byte-gates PASSED at 03:54. This
# driver re-validates the REBUILT binary at the branch config (det-gate),
# re-checks the parent's resume-25000 sha against the preserved copy, then
# runs the two-segment bit-identity gate, the branch arm itself (wd 0.01 ->
# 0.1 at 25k, to 50k), and the wnorm stage. Same X925-pinned/systemd
# discipline as the original driver; markers branch2/wnorm2.
BASE=$HOME/Code/github.com/smgglrs-ai/dashi
R=$BASE/target/release/dashi-exp
RES=$BASE/results
LOG=$RES/items45-driver2.log
MARK=$HOME/dashi-items45-markers
RUNDIR=$RES/grok-tern-wd001-store/run-2416795373
PRESERVED_SHA=8af57243f7da0e87ac1b00508c7741c7da2c6e8838d5c999050acc175bbc7c50
mkdir -p $MARK
cd $BASE
say()  { echo "[$(date +%F\ %T)] $*" >> $LOG; }
fail() { say "FAIL: $* — ABORTING (fail-closed)"; exit 1; }
done_() { say "STAGE $1 COMPLETE"; touch $MARK/$1; }

say "=== items45 driver2 start (pid $$, host $(hostname), rebuilt after b744a49) ==="
$R fingerprint >> $LOG 2>&1

sha=$(sha256sum $RUNDIR/resume-25000.dshk | cut -d' ' -f1)
[ "$sha" = "$PRESERVED_SHA" ] \
    || fail "parent resume-25000 sha $sha != preserved $PRESERVED_SHA"
say "parent re-check: resume-25000 sha still matches the preserved copy"

# ---- stage 4: the wd-restore branch (rebuilt binary) ----
say "stage 4: fresh-config det-gate at the branch config (wd 0.1, B=64)"
timeout 1800 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 64 --steps 300 --eval-every 150 \
    > $RES/detgate-tern-wd001r.txt 2>&1 || fail "det-gate tern-wd001r"
say "stage 4: det-gate PASS; two-segment branch bit-identity gate starting"
for sfx in a b; do
  timeout 3600 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
      --frac 0.4 --batch-size 64 --steps 25300 --eval-every 250 \
      --checkpoint-every 500 --resume-every 5000 \
      --resume $RUNDIR/resume-25000.dshk \
      --parent-manifest $RES/grok-tern-wd001.manifest \
      --tag tern-wd001r-gate$sfx \
      > $RES/grok-tern-wd001r-gate$sfx.stdout.log 2>&1 \
      || fail "branch gate segment $sfx"
done
grep -v '^#' $RES/grok-tern-wd001r-gatea.csv > /tmp/items45-ga.csv
grep -v '^#' $RES/grok-tern-wd001r-gateb.csv > /tmp/items45-gb.csv
cmp /tmp/items45-ga.csv /tmp/items45-gb.csv \
    || fail "branch gate segments diverge (resume determinism broken)"
say "stage 4: branch bit-identity gate PASS (segments a/b bit-identical)"
rm -rf $RES/grok-tern-wd001r-gatea-store $RES/grok-tern-wd001r-gateb-store
say "stage 4: branch run starting (wd 0.01 -> 0.1 at 25k, to 50k)"
timeout 14400 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 64 --steps 50000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 \
    --resume $RUNDIR/resume-25000.dshk \
    --parent-manifest $RES/grok-tern-wd001.manifest --tag tern-wd001r \
    > $RES/grok-tern-wd001r.stdout.log 2>&1
say "stage 4: branch run exited rc=$?"
done_ branch2

# ---- stage 5: wnorm on the three new stores ----
say "stage 5: wnorm starting"
timeout 3600 $R wnorm --ckpt-dir $RES/grok-tern-b32-store/run-2416795373 \
    --steps 500:25000:500 --wd 0.1 --tag batch-b32 --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm batch-b32"
timeout 3600 $R wnorm --ckpt-dir $RES/grok-tern-b128-store/run-2416795373 \
    --steps 500:25000:500 --wd 0.1 --tag batch-b128 --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm batch-b128"
timeout 3600 $R wnorm --ckpt-dir $RES/grok-tern-wd001r-store/run-2416795373 \
    --steps 25500:50000:500 --wd 0.1 --tag wd001r --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm wd001r"
done_ wnorm2
say "=== items45 driver2 COMPLETE ==="
