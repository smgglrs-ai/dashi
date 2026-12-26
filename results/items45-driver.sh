#!/bin/bash
# items45-driver.sh — dashi #3 items 4+5 on one GB10 node, fail-closed
# between stages (a red gate aborts the chain; a marker file per stage is
# the watcher's wake signal):
#   1. tern-b32   — B=32 (wd 0.1, lr 1e-3 held per item 3's narrow-basin
#                   verdict), 25k steps, det-gate 2x300 at its own config
#   2. tern-b128  — B=128, same discipline
#   3. replay     — the wd-0.01 bracket arm re-run to 25k: the parent for
#                   item 5 (the branch machinery needs the parent's
#                   chronology.dshl, drained from the node after item 3),
#                   BYTE-GATED against the committed CSV's data rows + the
#                   preserved resume-25000.dshk sha — the branch may only
#                   run from the RECORDED parent state
#   4. tern-wd001r— the branch: resume wd001@25k with wd 0.1 restored,
#                   25k steps past the branch point (to 50k); gated by a
#                   fresh-config det-gate at (wd 0.1, B=64) AND a
#                   two-segment bit-identity gate from the branch point
#   5. wnorm      — the weight-statistics trajectories on the three new
#                   stores (the mechanism numbers for the verdicts)
# Everything X925-pinned (cores 5-9,15-19 — the adopted pinning standard),
# single-threaded, under the caller's systemd scope (Nice=15, MemoryMax=4G).
# Per-stage deadlines; truncation is the designed partials path
# (resume-grade checkpoints every 5k).
BASE=$HOME/Code/github.com/smgglrs-ai/dashi
R=$BASE/target/release/dashi-exp
RES=$BASE/results
LOG=$RES/items45-driver.log
MARK=$HOME/dashi-items45-markers
RUNDIR=$RES/grok-tern-wd001-store/run-2416795373
PRESERVED=$HOME/dashi-items45-preserved-wd001-resume-25000.dshk
PRESERVED_SHA=8af57243f7da0e87ac1b00508c7741c7da2c6e8838d5c999050acc175bbc7c50
mkdir -p $MARK
cd $BASE
say()  { echo "[$(date +%F\ %T)] $*" >> $LOG; }
fail() { say "FAIL: $* — ABORTING the chain (fail-closed)"; exit 1; }
done_() { say "STAGE $1 COMPLETE"; touch $MARK/$1; }

say "=== items45 driver start (pid $$, host $(hostname)) ==="
$R fingerprint >> $LOG 2>&1

# ---- stage 1: tern-b32 ----
say "stage 1: det-gate tern-b32 (B=32) starting"
timeout 1800 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 32 --steps 300 --eval-every 150 \
    > $RES/detgate-tern-b32.txt 2>&1 || fail "det-gate tern-b32"
say "stage 1: det-gate tern-b32 PASS; run starting"
timeout 10800 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 32 --steps 25000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 --tag tern-b32 \
    > $RES/grok-tern-b32.stdout.log 2>&1
say "stage 1: run tern-b32 exited rc=$? (124 = deadline truncation, partials on disk)"
done_ b32

# ---- stage 2: tern-b128 ----
say "stage 2: det-gate tern-b128 (B=128) starting"
timeout 3600 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 300 --eval-every 150 \
    > $RES/detgate-tern-b128.txt 2>&1 || fail "det-gate tern-b128"
say "stage 2: det-gate tern-b128 PASS; run starting"
timeout 28800 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 25000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 --tag tern-b128 \
    > $RES/grok-tern-b128.stdout.log 2>&1
say "stage 2: run tern-b128 exited rc=$?"
done_ b128

# ---- stage 3: the wd-0.01 parent replay, byte-gated ----
cp $RES/grok-tern-wd001.csv $RES/grok-tern-wd001.committed.csv
cp $RES/grok-tern-wd001.manifest $RES/grok-tern-wd001.committed.manifest
say "stage 3: wd-0.01 parent replay starting (25k)"
timeout 10800 $R run --model tiny-ternary --wd 0.01 --lr 0.001 \
    --frac 0.4 --batch-size 64 --steps 25000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 --tag tern-wd001 \
    > $RES/grok-tern-wd001.stdout.log 2>&1
rc=$?
say "stage 3: replay exited rc=$rc"
[ $rc -eq 0 ] || fail "replay run rc=$rc (the byte-gates need a complete run)"
grep -v '^#' $RES/grok-tern-wd001.csv > /tmp/items45-replay-data.csv
grep -v '^#' $RES/grok-tern-wd001.committed.csv > /tmp/items45-committed-data.csv
cmp /tmp/items45-replay-data.csv /tmp/items45-committed-data.csv \
    || fail "replay CSV data rows diverge from the committed record"
sha=$(sha256sum $RUNDIR/resume-25000.dshk | cut -d' ' -f1)
[ "$sha" = "$PRESERVED_SHA" ] \
    || fail "replay resume-25000 sha $sha != preserved $PRESERVED_SHA"
say "stage 3: replay BYTE-GATES PASS (CSV data rows + resume-25000 sha)"
done_ replay

# ---- stage 4: the wd-restore branch ----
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
done_ branch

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
done_ wnorm
say "=== items45 driver COMPLETE ==="
