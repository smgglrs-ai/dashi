#!/bin/bash
# ext-driver-a772.sh — dashi #3 recorded follow-ups on gx10-a772: the b128
# projected-ignition extension (the lowest-priority arm, split onto the
# second node so the bracket does not wait for it). Fail-closed chain:
#   1. fingerprint gate — a772 is a recorded bit-class host
#      (0x4558c3d239152736, the d256 round); the fresh build must reproduce it
#   2. precheck — the fresh build replays the committed b128 rows
#      (500 steps vs the laptop-committed CSV — the build-equivalence gate
#      BEFORE the 7-hour run burns)
#   3. det-gate — 2x300 at (B=128, wd 0.1), the arm's own config
#   4. tern-b128x — the b128 arm EXTENDED: fresh 0->40000 steps (through the
#      projected ~35k ignition), BYTE-GATED at 25k against the committed
#      record: data rows 0..25000 + the resume-25000 sha (the cross-host
#      bit-class proof at full scale: the a772 run must reproduce the
#      9b99-recorded trajectory bit-identically, then extend it)
#   5. wnorm — the b128x mechanism numbers (25000..40000)
# X925-pinned (cores 5-9,15-19), single-threaded, under the caller's
# systemd scope (Nice=15, MemoryMax=4G, SwapMax=0). Truncation is the
# designed partials path (resume-grade checkpoints every 5k).
BASE=$HOME/dashi-ext-round/dashi
R=$BASE/target/release/dashi-exp
RES=$BASE/results
REFS=$RES/ext-refs
LOG=$RES/ext-driver-a772.log
MARK=$HOME/dashi-ext-markers
FP_EXPECT=0x4558c3d239152736
B128_SHA=9abbc57d77ab849c9f9d43bb7b88fa34f51f4608629407c2d148c791c504c0f0
mkdir -p $MARK
cd $BASE
say()  { echo "[$(date +%F\ %T)] $*" >> $LOG; }
fail() { say "FAIL: $* — ABORTING the chain (fail-closed)"; exit 1; }
done_() { say "STAGE $1 COMPLETE"; touch $MARK/$1; }

say "=== ext driver a772 start (pid $$, host $(hostname)) ==="

# ---- stage 1: the host-class fingerprint gate ----
fp=$($R fingerprint 2>/dev/null | grep host_class_fingerprint | awk '{print $2}')
[ "$fp" = "$FP_EXPECT" ] || fail "fingerprint $fp != $FP_EXPECT (host-class breach)"
say "stage 1: fingerprint gate PASS ($fp)"

# ---- stage 2: precheck (build-trust: 500 steps vs the committed record) ----
say "stage 2: precheck b128 starting (500 steps vs committed rows)"
timeout 1800 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 500 --eval-every 250 \
    --tag precheck-ext > /dev/null 2>&1 || fail "precheck run"
grep -v '^#' $RES/grok-precheck-ext.csv > /tmp/ext-precheck-rows.csv
grep -v '^#' $REFS/grok-tern-b128.csv | head -4 > /tmp/ext-precheck-ref.csv
cmp /tmp/ext-precheck-rows.csv /tmp/ext-precheck-ref.csv \
    || fail "precheck: fresh rows diverge from the committed record"
{
  echo "precheck $(date +%FT%T%:z): the fresh a772 build replays the committed b128 rows bit-identically"
  echo "--- fresh rows:"; cat /tmp/ext-precheck-rows.csv
  echo "--- committed rows:"; cat /tmp/ext-precheck-ref.csv
  echo "PRECHECK-PASS"
} > $RES/precheck-ext-b128.txt
rm -rf $RES/grok-precheck-ext-store $RES/grok-precheck-ext.csv $RES/grok-precheck-ext.log
say "stage 2: PRECHECK-PASS (b128 rows bit-identical)"

# ---- stage 3: det-gate at the b128 arm's own config ----
say "stage 3: det-gate tern-b128x (B=128, wd 0.1) starting"
timeout 1800 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 300 --eval-every 150 \
    > $RES/detgate-ext-b128.txt 2>&1 || fail "det-gate tern-b128x"
grep -q 'PASS' $RES/detgate-ext-b128.txt || fail "det-gate tern-b128x not PASS"
say "stage 3: det-gate PASS; the b128 extension run starting (0->40000)"

# ---- stage 4: the b128 extension (fresh 0->40000, byte-gated at 25k) ----
timeout 32400 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 40000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 --tag tern-b128x \
    > $RES/grok-tern-b128x.stdout.log 2>&1
say "stage 4: b128x run exited rc=$? (124 = deadline truncation, partials on disk)"
nrows=$(grep -cv '^#' $REFS/grok-tern-b128.csv)
grep -v '^#' $RES/grok-tern-b128x.csv | head -n $nrows > /tmp/ext-b128x-head.csv
grep -v '^#' $REFS/grok-tern-b128.csv > /tmp/ext-b128-committed.csv
cmp /tmp/ext-b128x-head.csv /tmp/ext-b128-committed.csv \
    || fail "b128x byte-gate: rows 0..25000 diverge from the committed record"
sha=$(sha256sum $RES/grok-tern-b128x-store/run-2416795373/resume-25000.dshk | cut -d' ' -f1)
[ "$sha" = "$B128_SHA" ] \
    || fail "b128x byte-gate: resume-25000 sha $sha != preserved $B128_SHA"
say "stage 4: b128x BYTE-GATES PASS (rows 0..25000 + resume-25000 sha)"
done_ b128x

# ---- stage 5: wnorm on the b128x store ----
say "stage 5: wnorm b128x starting (25000:40000:500)"
timeout 3600 $R wnorm --ckpt-dir $RES/grok-tern-b128x-store/run-2416795373 \
    --steps 25000:40000:500 --wd 0.1 --tag b128x --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm b128x"
done_ wnorm
say "=== ext driver a772 COMPLETE ==="
