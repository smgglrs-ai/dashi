#!/bin/bash
# t90-driver-a772.sh — dashi #3 T_90 extensions on gx10-a772: pin the
# U-shaped batch law's T_90(B) curve at its two remaining points by
# extending the recorded b32x/b128x parents past their 40k horizons
# (b32 projected ~40-41k, b128 ~42-44k).
#
# PROTOCOL NOTE (the parent-regeneration wrinkle, honestly recorded): the
# mandate's resume-from-preserved-resume-40000 path is NOT runnable — the
# resume machinery fail-closes without the parent's chronology.dshl
# adjacent to the resume point (read_range: "log is shorter than the
# referenced range"), and the parent stores were drained from every node
# with only the bare resume-*.dshk preserved on the laptop. The recorded
# round's validated answer is the FRESH-RUN-THEN-EXTEND pattern
# (extensions-analysis.md: "cheaper than regenerating the parent then
# resuming, with equal gate strength"): a fresh 0->N run is bit-identical
# through 40k by determinism, BYTE-GATED at 40k fail-closed (data rows
# 0..40000 vs the committed b32x/b128x CSVs + the preserved resume-40000
# shas) before any extension row is trusted.
#
# Chain (fail-closed; a marker file per milestone is the watcher's wake):
#   0. fingerprint gate — the aarch64 host class (0x4558c3d239152736)
#   1. precheck b32   — the recorded binary (9b99 c34bffb build) replays
#                       the committed b32x rows (500 steps, build-trust)
#   2. det-gate b32   — 2x300 at (B=32, wd 0.1), the arm's own config
#   3. precheck b128  — the committed b128x rows (500 steps)
#   4. det-gate b128  — 2x300 at (B=128, wd 0.1), the arm's own config
#   5. tern-b32x-t90  — fresh 0->43000 (the projected 90% mark + margin),
#                       BYTE-GATED at 40k: rows 0..40000 + resume-40000 sha
#   6. wnorm b32      — the extension window's mechanism numbers
#   [marker t90-b32]
#   7. tern-b128x-t90 — fresh 0->46000 (projected 90% mark + margin),
#                       BYTE-GATED at 40k: rows 0..40000 + resume-40000 sha
#   8. wnorm b128     — the extension window's mechanism numbers
#   [marker t90-b128]
#   9. provenance     — final shas + host facts for the collection
# Everything X925-pinned (cores 5-9,15-19), single-threaded, under the
# caller's systemd unit (Nice=15, MemoryMax=4G, SwapMax=0). Per-stage
# deadlines; truncation is the designed partials path (resume-grade
# checkpoints every 1000 steps -- the final-state resume-43000/46000
# points are the run's own last words, preserved for future continuation).
BASE=$HOME/dashi-t90-round
R=$BASE/dashi-exp
RES=$BASE/results
REFS=$BASE/refs
TMP=$BASE/tmp
LOG=$RES/t90-driver-a772.log
MARK=$HOME/dashi-t90-markers
FP_EXPECT=0x4558c3d239152736
B32_SHA=8f76f4f2c5608f1d696d80ea6ebafba5f5b2be689830f4ec27973eab3616bad5
B128_SHA=f148f1eccbb6b27ba8f1c10b3e94aadbc858fef4b41313d03fa7035334ec71ca
STORE_SEED=run-2416795373
mkdir -p $MARK $TMP
cd $BASE
say()  { echo "[$(date +%F\ %T)] $*" >> $LOG; }
fail() { say "FAIL: $* — ABORTING the chain (fail-closed)"; exit 1; }
done_() { say "STAGE $1 COMPLETE"; touch $MARK/$1; }

say "=== t90 driver a772 start (pid $$, host $(hostname), binary $(date -r $R +%F\ %T)) ==="

# ---- stage 0: the host-class fingerprint gate ----
fp=$($R fingerprint 2>/dev/null | grep host_class_fingerprint | awk '{print $2}')
[ "$fp" = "$FP_EXPECT" ] || fail "fingerprint $fp != $FP_EXPECT (host-class breach)"
say "stage 0: fingerprint gate PASS ($fp)"

# ---- stage 1: precheck b32 (build-trust: 500 steps vs committed rows) ----
say "stage 1: precheck b32 starting (500 steps vs committed b32x rows)"
timeout 1800 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 32 --steps 500 --eval-every 250 \
    --tag precheck-t90-b32 > /dev/null 2>&1 || fail "precheck run b32"
grep -v '^#' $RES/grok-precheck-t90-b32.csv > $TMP/precheck-b32-rows.csv
grep -v '^#' $REFS/grok-tern-b32x.csv | head -4 > $TMP/precheck-b32-ref.csv
cmp $TMP/precheck-b32-rows.csv $TMP/precheck-b32-ref.csv \
    || fail "precheck b32: fresh rows diverge from the committed record"
{
  echo "precheck b32 $(date +%FT%T%:z): the recorded binary (9b99 c34bffb build) replays the committed b32x rows bit-identically on $(hostname)"
  echo "--- fresh rows:"; cat $TMP/precheck-b32-rows.csv
  echo "--- committed rows:"; cat $TMP/precheck-b32-ref.csv
  echo "PRECHECK-PASS"
} > $RES/precheck-t90-b32.txt
rm -rf $RES/grok-precheck-t90-b32-store $RES/grok-precheck-t90-b32.csv $RES/grok-precheck-t90-b32.log
say "stage 1: PRECHECK-PASS (b32 rows bit-identical)"

# ---- stage 2: det-gate at the b32 arm's own config ----
say "stage 2: det-gate b32 (B=32, wd 0.1) starting"
timeout 1800 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 32 --steps 300 --eval-every 150 \
    > $RES/detgate-t90-b32.txt 2>&1 || fail "det-gate b32"
grep -q 'PASS' $RES/detgate-t90-b32.txt || fail "det-gate b32 not PASS"
say "stage 2: det-gate b32 PASS"

# ---- stage 3: precheck b128 ----
say "stage 3: precheck b128 starting (500 steps vs committed b128x rows)"
timeout 1800 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 500 --eval-every 250 \
    --tag precheck-t90-b128 > /dev/null 2>&1 || fail "precheck run b128"
grep -v '^#' $RES/grok-precheck-t90-b128.csv > $TMP/precheck-b128-rows.csv
grep -v '^#' $REFS/grok-tern-b128x.csv | head -4 > $TMP/precheck-b128-ref.csv
cmp $TMP/precheck-b128-rows.csv $TMP/precheck-b128-ref.csv \
    || fail "precheck b128: fresh rows diverge from the committed record"
{
  echo "precheck b128 $(date +%FT%T%:z): the recorded binary replays the committed b128x rows bit-identically on $(hostname)"
  echo "--- fresh rows:"; cat $TMP/precheck-b128-rows.csv
  echo "--- committed rows:"; cat $TMP/precheck-b128-ref.csv
  echo "PRECHECK-PASS"
} > $RES/precheck-t90-b128.txt
rm -rf $RES/grok-precheck-t90-b128-store $RES/grok-precheck-t90-b128.csv $RES/grok-precheck-t90-b128.log
say "stage 3: PRECHECK-PASS (b128 rows bit-identical)"

# ---- stage 4: det-gate at the b128 arm's own config ----
say "stage 4: det-gate b128 (B=128, wd 0.1) starting"
timeout 1800 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 300 --eval-every 150 \
    > $RES/detgate-t90-b128.txt 2>&1 || fail "det-gate b128"
grep -q 'PASS' $RES/detgate-t90-b128.txt || fail "det-gate b128 not PASS"
say "stage 4: det-gate b128 PASS; all gates green — the b32 arm starting"

# ---- stage 5: the b32 T_90 extension (fresh 0->43000, byte-gated at 40k) ----
say "stage 5: b32x-t90 run starting (0->43000)"
timeout 12600 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 32 --steps 43000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 1000 --tag tern-b32x-t90 \
    > $RES/grok-tern-b32x-t90.stdout.log 2>&1
say "stage 5: b32x-t90 run exited rc=$? (124 = deadline truncation, partials on disk)"
nrows=$(grep -cv '^#' $REFS/grok-tern-b32x.csv)
grep -v '^#' $RES/grok-tern-b32x-t90.csv | head -n $nrows > $TMP/t90-b32-head.csv
grep -v '^#' $REFS/grok-tern-b32x.csv > $TMP/t90-b32-committed.csv
cmp $TMP/t90-b32-head.csv $TMP/t90-b32-committed.csv \
    || fail "b32x-t90 byte-gate: rows 0..40000 diverge from the committed record"
sha=$(sha256sum $RES/grok-tern-b32x-t90-store/$STORE_SEED/resume-40000.dshk | cut -d' ' -f1)
[ "$sha" = "$B32_SHA" ] \
    || fail "b32x-t90 byte-gate: resume-40000 sha $sha != preserved $B32_SHA"
say "stage 5: b32x-t90 BYTE-GATES PASS (rows 0..40000 + resume-40000 sha == the preserved point)"
tail -6 $RES/grok-tern-b32x-t90.stdout.log >> $LOG

# ---- stage 6: wnorm on the b32x-t90 store (the extension window) ----
say "stage 6: wnorm b32x-t90 starting (40000:43000:500)"
timeout 3600 $R wnorm --ckpt-dir $RES/grok-tern-b32x-t90-store/$STORE_SEED \
    --steps 40000:43000:500 --wd 0.1 --tag b32x-t90 --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm b32x-t90"
say "stage 6: wnorm b32x-t90 done"
done_ t90-b32

# ---- stage 7: the b128 T_90 extension (fresh 0->46000, byte-gated at 40k) ----
say "stage 7: b128x-t90 run starting (0->46000)"
timeout 36000 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 46000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 1000 --tag tern-b128x-t90 \
    > $RES/grok-tern-b128x-t90.stdout.log 2>&1
say "stage 7: b128x-t90 run exited rc=$? (124 = deadline truncation, partials on disk)"
nrows=$(grep -cv '^#' $REFS/grok-tern-b128x.csv)
grep -v '^#' $RES/grok-tern-b128x-t90.csv | head -n $nrows > $TMP/t90-b128-head.csv
grep -v '^#' $REFS/grok-tern-b128x.csv > $TMP/t90-b128-committed.csv
cmp $TMP/t90-b128-head.csv $TMP/t90-b128-committed.csv \
    || fail "b128x-t90 byte-gate: rows 0..40000 diverge from the committed record"
sha=$(sha256sum $RES/grok-tern-b128x-t90-store/$STORE_SEED/resume-40000.dshk | cut -d' ' -f1)
[ "$sha" = "$B128_SHA" ] \
    || fail "b128x-t90 byte-gate: resume-40000 sha $sha != preserved $B128_SHA"
say "stage 7: b128x-t90 BYTE-GATES PASS (rows 0..40000 + resume-40000 sha == the preserved point)"
tail -6 $RES/grok-tern-b128x-t90.stdout.log >> $LOG

# ---- stage 8: wnorm on the b128x-t90 store (the extension window) ----
say "stage 8: wnorm b128x-t90 starting (40000:46000:500)"
timeout 7200 $R wnorm --ckpt-dir $RES/grok-tern-b128x-t90-store/$STORE_SEED \
    --steps 40000:46000:500 --wd 0.1 --tag b128x-t90 --out-dir $RES \
    >> $LOG 2>&1 || fail "wnorm b128x-t90"
say "stage 8: wnorm b128x-t90 done"
done_ t90-b128

# ---- stage 9: provenance + the continuation-point shas for collection ----
{
  echo "t90 provenance $(date +%FT%T%:z)"
  echo "host: $(uname -n -m) | glibc: $(ldd --version | head -1)"
  echo "binary sha256: $(sha256sum $R | cut -d' ' -f1) (the recorded round's 9b99 c34bffb build)"
  echo "fingerprint: $FP_EXPECT (gated at chain start)"
  echo "b32x-t90 continuation points:"
  sha256sum $RES/grok-tern-b32x-t90-store/$STORE_SEED/resume-43000.dshk \
            $RES/grok-tern-b32x-t90-store/$STORE_SEED/chronology.dshl
  echo "b128x-t90 continuation points:"
  sha256sum $RES/grok-tern-b128x-t90-store/$STORE_SEED/resume-46000.dshk \
            $RES/grok-tern-b128x-t90-store/$STORE_SEED/chronology.dshl
  echo "T90-CHAIN-COMPLETE"
} > $RES/t90-provenance.txt 2>&1
say "=== t90 driver a772 COMPLETE (both arms + gates + wnorm) ==="
