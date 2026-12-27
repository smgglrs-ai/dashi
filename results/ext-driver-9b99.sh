#!/bin/bash
# ext-driver-9b99.sh — dashi #3 recorded follow-ups on gx10-9b99: the
# b32 projected-ignition extension + the recovery-basin bracket.
# Fail-closed between stages (a red gate aborts the chain; a marker file
# per stage is the watcher's wake signal):
#   1. precheck   — the recorded binary replays the committed b32 rows
#                   (500 steps vs the laptop-committed CSV, build-trust gate)
#   2. det-gate   — 2x300 at (B=32, wd 0.1), the arm's own config
#   3. tern-b32x  — the b32 arm EXTENDED: fresh 0->40000 steps (through the
#                   projected ~30k ignition AND the projected 90% mark),
#                   BYTE-GATED at 25k against the committed record:
#                   data rows 0..25000 + the resume-25000 sha
#   4. wnorm      — the b32x mechanism numbers (25000..40000)
#   [marker b32x — milestone wake]
#   5. parent     — the wd-0.01 rung regenerated 0->25k, BYTE-GATED (CSV
#                   data rows + manifest + resume-25000 sha; the items45
#                   stage-3 protocol replayed exactly). The branch machinery
#                   needs the sidecar + the 15k/20k resume points; the node
#                   stores were drained after the recorded round.
#   6. det-gate   — 2x300 at (wd 0.1, B=64), the branch config
#   7. two-seg    — resume bit-identity gates from BOTH branch points
#                   (2x300 from 15k, 2x300 from 20k, segments cmp'd)
#   8. branch15   — wd 0.01 -> 0.1 restored at 15000, segment to 35000
#                   (20k steps past the branch point)
#   9. branch20   — wd 0.01 -> 0.1 restored at 20000, segment to 40000
#  10. wnorm      — both branch stores
# Everything X925-pinned (cores 5-9,15-19 — the adopted standard),
# single-threaded, under the caller's systemd scope (Nice=15, MemoryMax=4G,
# SwapMax=0). Per-stage deadlines; truncation is the designed partials path
# (resume-grade checkpoints every 5k). The binary is the recorded round's
# build (source at c34bffb == main@78b0884 minus results-only commits,
# verified empty-diff on the source crates).
BASE=$HOME/Code/github.com/smgglrs-ai/dashi
R=$BASE/target/release/dashi-exp
RES=$BASE/results
REFS=$RES/ext-refs
LOG=$RES/ext-driver-9b99.log
MARK=$HOME/dashi-ext-markers
FP_EXPECT=0x4558c3d239152736
B32_SHA=ec941e069263867687383cdd84da0f79a30d26569d5b856f1f013e88950484d4
WD001_SHA=8af57243f7da0e87ac1b00508c7741c7da2c6e8838d5c999050acc175bbc7c50
STORE=$RES/grok-tern-wd001-store/run-2416795373
mkdir -p $MARK
cd $BASE
say()  { echo "[$(date +%F\ %T)] $*" >> $LOG; }
fail() { say "FAIL: $* — ABORTING the chain (fail-closed)"; exit 1; }
done_() { say "STAGE $1 COMPLETE"; touch $MARK/$1; }

say "=== ext driver 9b99 start (pid $$, host $(hostname), binary $(date -r $R +%F\ %T)) ==="

# ---- stage 0: the host-class fingerprint gate ----
fp=$($R fingerprint 2>/dev/null | grep host_class_fingerprint | awk '{print $2}')
[ "$fp" = "$FP_EXPECT" ] || fail "fingerprint $fp != $FP_EXPECT (host-class breach)"
say "stage 0: fingerprint gate PASS ($fp)"

# ---- stage 1: precheck (build-trust: 500 steps vs the committed record) ----
say "stage 1: precheck b32 starting (500 steps vs committed rows)"
timeout 1800 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 32 --steps 500 --eval-every 250 \
    --tag precheck-ext > /dev/null 2>&1 || fail "precheck run"
grep -v '^#' $RES/grok-precheck-ext.csv > /tmp/ext-precheck-rows.csv
grep -v '^#' $REFS/grok-tern-b32.csv | head -4 > /tmp/ext-precheck-ref.csv
cmp /tmp/ext-precheck-rows.csv /tmp/ext-precheck-ref.csv \
    || fail "precheck: fresh rows diverge from the committed record"
{
  echo "precheck $(date +%FT%T%:z): the recorded binary replays the committed b32 rows bit-identically"
  echo "--- fresh rows:"; cat /tmp/ext-precheck-rows.csv
  echo "--- committed rows:"; cat /tmp/ext-precheck-ref.csv
  echo "PRECHECK-PASS"
} > $RES/precheck-ext-b32.txt
rm -rf $RES/grok-precheck-ext-store $RES/grok-precheck-ext.csv $RES/grok-precheck-ext.log
say "stage 1: PRECHECK-PASS (b32 rows bit-identical)"

# ---- stage 2: det-gate at the b32 arm's own config ----
say "stage 2: det-gate tern-b32x (B=32, wd 0.1) starting"
timeout 1800 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 32 --steps 300 --eval-every 150 \
    > $RES/detgate-ext-b32.txt 2>&1 || fail "det-gate tern-b32x"
grep -q 'PASS' $RES/detgate-ext-b32.txt || fail "det-gate tern-b32x not PASS"
say "stage 2: det-gate PASS; the b32 extension run starting (0->40000)"

# ---- stage 3: the b32 extension (fresh 0->40000, byte-gated at 25k) ----
timeout 12600 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 32 --steps 40000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 --tag tern-b32x \
    > $RES/grok-tern-b32x.stdout.log 2>&1
say "stage 3: b32x run exited rc=$? (124 = deadline truncation, partials on disk)"
nrows=$(grep -cv '^#' $REFS/grok-tern-b32.csv)
grep -v '^#' $RES/grok-tern-b32x.csv | head -n $nrows > /tmp/ext-b32x-head.csv
grep -v '^#' $REFS/grok-tern-b32.csv > /tmp/ext-b32-committed.csv
cmp /tmp/ext-b32x-head.csv /tmp/ext-b32-committed.csv \
    || fail "b32x byte-gate: rows 0..25000 diverge from the committed record"
sha=$(sha256sum $RES/grok-tern-b32x-store/run-2416795373/resume-25000.dshk | cut -d' ' -f1)
[ "$sha" = "$B32_SHA" ] \
    || fail "b32x byte-gate: resume-25000 sha $sha != preserved $B32_SHA"
say "stage 3: b32x BYTE-GATES PASS (rows 0..25000 + resume-25000 sha)"

# ---- stage 4: wnorm on the b32x store ----
say "stage 4: wnorm b32x starting (25000:40000:500)"
timeout 3600 $R wnorm --ckpt-dir $RES/grok-tern-b32x-store/run-2416795373 \
    --steps 25000:40000:500 --wd 0.1 --tag b32x --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm b32x"
say "stage 4: wnorm b32x done"
done_ b32x

# ---- stage 5: the wd-0.01 parent regeneration, byte-gated ----
say "stage 5: wd-0.01 parent replay starting (0->25000; the branch machinery needs the store)"
timeout 12600 $R run --model tiny-ternary --wd 0.01 --lr 0.001 \
    --frac 0.4 --batch-size 64 --steps 25000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 --tag tern-wd001 \
    > $RES/grok-tern-wd001.stdout.log 2>&1
rc=$?
say "stage 5: parent replay exited rc=$rc"
[ $rc -eq 0 ] || fail "parent replay rc=$rc (the byte-gates need a complete run)"
grep -v '^#' $RES/grok-tern-wd001.csv > /tmp/ext-parent-rows.csv
grep -v '^#' $REFS/grok-tern-wd001.csv > /tmp/ext-parent-ref.csv
cmp /tmp/ext-parent-rows.csv /tmp/ext-parent-ref.csv \
    || fail "parent byte-gate: CSV data rows diverge from the committed record"
cmp $RES/grok-tern-wd001.manifest $REFS/grok-tern-wd001.manifest \
    || fail "parent byte-gate: manifest diverges from the committed record"
sha=$(sha256sum $STORE/resume-25000.dshk | cut -d' ' -f1)
[ "$sha" = "$WD001_SHA" ] \
    || fail "parent byte-gate: resume-25000 sha $sha != preserved $WD001_SHA"
for n in 15000 20000; do
  [ -f $STORE/resume-$n.dshk ] || fail "parent store missing resume-$n (a branch input)"
done
say "stage 5: parent BYTE-GATES PASS (CSV + manifest + resume-25000 sha; 15k/20k points present)"
done_ parent

# ---- stage 6: det-gate at the branch config ----
say "stage 6: det-gate at the branch config (wd 0.1, B=64) starting"
timeout 1800 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 64 --steps 300 --eval-every 150 \
    > $RES/detgate-ext-branch.txt 2>&1 || fail "det-gate branch config"
grep -q 'PASS' $RES/detgate-ext-branch.txt || fail "det-gate branch config not PASS"
say "stage 6: det-gate PASS"

# ---- stage 7: two-segment resume bit-identity gates from both branch points ----
for br in 15000:wd001r15 20000:wd001r20; do
  n=${br%%:*}; sfx=${br##*:}
  say "stage 7: two-seg gate at $n starting"
  for seg in a b; do
    timeout 3600 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
        --frac 0.4 --batch-size 64 --steps $((n+300)) --eval-every 250 \
        --checkpoint-every 500 --resume-every 5000 \
        --resume $STORE/resume-$n.dshk \
        --parent-manifest $RES/grok-tern-wd001.manifest \
        --tag tern-$sfx-gate$seg \
        > $RES/grok-tern-$sfx-gate$seg.stdout.log 2>&1 \
        || fail "two-seg gate $sfx segment $seg"
  done
  grep -v '^#' $RES/grok-tern-$sfx-gatea.csv > /tmp/ext-ga.csv
  grep -v '^#' $RES/grok-tern-$sfx-gateb.csv > /tmp/ext-gb.csv
  cmp /tmp/ext-ga.csv /tmp/ext-gb.csv \
      || fail "two-seg gate $sfx: segments diverge (resume determinism broken)"
  rm -rf $RES/grok-tern-$sfx-gatea-store $RES/grok-tern-$sfx-gateb-store
  say "stage 7: two-seg gate at $n PASS (segments bit-identical)"
done

# ---- stage 8: branch15 (wd restored at 15000, segment to 35000) ----
say "stage 8: branch15 run starting (wd 0.01 -> 0.1 at 15k, to 35000)"
timeout 9000 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 64 --steps 35000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 \
    --resume $STORE/resume-15000.dshk \
    --parent-manifest $RES/grok-tern-wd001.manifest --tag tern-wd001r15 \
    > $RES/grok-tern-wd001r15.stdout.log 2>&1
say "stage 8: branch15 exited rc=$?"
done_ branch15

# ---- stage 9: branch20 (wd restored at 20000, segment to 40000) ----
say "stage 9: branch20 run starting (wd 0.01 -> 0.1 at 20k, to 40000)"
timeout 9000 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 64 --steps 40000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 5000 \
    --resume $STORE/resume-20000.dshk \
    --parent-manifest $RES/grok-tern-wd001.manifest --tag tern-wd001r20 \
    > $RES/grok-tern-wd001r20.stdout.log 2>&1
say "stage 9: branch20 exited rc=$?"
done_ branch20

# ---- stage 10: wnorm on both branch stores ----
say "stage 10: wnorm branch15 starting (15500:35000:500)"
timeout 3600 $R wnorm --ckpt-dir $RES/grok-tern-wd001r15-store/run-2416795373 \
    --steps 15500:35000:500 --wd 0.1 --tag wd001r15 --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm wd001r15"
say "stage 10: wnorm branch20 starting (20500:40000:500)"
timeout 3600 $R wnorm --ckpt-dir $RES/grok-tern-wd001r20-store/run-2416795373 \
    --steps 20500:40000:500 --wd 0.1 --tag wd001r20 --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm wd001r20"
done_ wnorm
say "=== ext driver 9b99 COMPLETE ==="
