#!/bin/bash
# bytegate-driver-org9-a772.sh — org #9 wave 3: the b128x-t90 byte-gate
# re-run on the POST-SWEEP tree (dashi main @ 821263e: tp-ring re-pinned
# v0.2.0 -> v0.2.1 — a SRC-LEVEL change in the allreduce path — plus the
# manifest-only dep-spec versioning). The collectives v0.2.1 diff on
# dashi's consumed surface is rustfmt reflow, so the expectation is
# bit-identity; THIS CHAIN IS THE EMPIRICAL PROOF (the org's fail-closed
# rule: a dep that breaks byte-identity is recorded with evidence, never
# ignored).
#
# Protocol: the recorded t90 chain (results/t90-driver-a772.sh), b128 arm
# only, run EXACTLY as recorded — fresh 0->46000 at the recorded config
# (B=128, wd 0.1, lr 1e-3, frac 0.4, tiny-ternary, eval 250, ckpt 500,
# resume 1000, tag tern-b128x-t90), X925-pinned single-threaded under the
# caller's systemd unit (Nice=15, MemoryMax=4G, SwapMax=0), built NATIVE
# on a772 (rustc 1.100.1 == the 9b99 toolchain that built the recorded
# binary — the t90 round ran a 9b99 build; identical rustc+target keeps
# the codegen class, and the stage-1 precheck proves it on the record's
# own rows before the 8-hour burn).
#
# Gates (fail-closed, a marker per milestone is the watcher's wake):
#   0. fingerprint gate — the aarch64 host class 0x4558c3d239152736
#   1. precheck  — 500 fresh steps vs the committed b128x PARENT rows
#                  (build-trust for the new binary)
#   2. det-gate  — 2x300 at the arm's own config, bit-identical
#   3. THE RUN   — fresh 0->46000, the recorded config exactly
#   4. GATE A    — the recorded t90 gate: data rows 0..40000 vs the
#                  committed parent CSV + the regenerated resume-40000
#                  sha == the preserved point f148f1ec…
#   5. GATE B    — the wave-3 close: ALL 186 data rows vs the committed
#                  t90 record + every preserved continuation sha
#                  (resume-41000..46000 + chronology.dshl) + the
#                  manifest IDENTITY lines (tag/resume_from/fingerprint/
#                  kind/config/dataset_hash/config_hash — the host-fact
#                  lines are provenance, recorded not gated)
#   6. provenance — binary sha, host facts, gate receipts for collection
BASE=$HOME/dashi-org9-round
R=$BASE/dashi/target/release/dashi-exp
RES=$BASE/results
REFS=$BASE/refs
TMP=$BASE/tmp
LOG=$RES/bytegate-driver-org9.log
MARK=$HOME/dashi-org9-markers
FP_EXPECT=0x4558c3d239152736
PARENT_R40K_SHA=f148f1eccbb6b27ba8f1c10b3e94aadbc858fef4b41313d03fa7035334ec71ca
STORE_SEED=run-2416795373
# The preserved laptop store (dashi/results/checkpoints-b128x-t90/),
# sha256-verified 2026-12-29 before this round launched:
R41_SHA=4ba7940d40a9cbae750047e55e4775a50fd7786656c746c11ff8d2d5268f985a
R42_SHA=e934774f72f87b5c8b9d77af2435d38631d02db75e4cb8dd1ee081dba90c8bd0
R43_SHA=74a285f47c247458db575151ae839a0b4b192b5c6cd053488b438ab1ff9b460b
R44_SHA=21db349e99fdeafe420dfc89da47901b3ca2986034cd1bd8186d221bba70b736
R45_SHA=6866a3fcc6ebc3cc87151f7a05841f5526d7b43d0fed508c5ef82f1832f0ff6c
R46_SHA=59ad92c8e77c2baf4d073766feaa33cd08a6b96085937914e4347ca86b7e7247
CHRON_SHA=0dc0269cda2ebcf77203df8ff070f226047c036040c3707e77c635fcde6f6434
mkdir -p $MARK $TMP $RES
cd $BASE
say()  { echo "[$(date +%F\ %T)] $*" >> $LOG; }
fail() { say "FAIL: $* — ABORTING the chain (fail-closed)"; exit 1; }
done_() { say "STAGE $1 COMPLETE"; touch $MARK/$1; }

say "=== bytegate driver org9 a772 start (pid $$, host $(hostname), binary mtime $(date -r $R +%F\ %T)) ==="

# ---- stage 0: the host-class fingerprint gate ----
fp=$($R fingerprint 2>/dev/null | grep host_class_fingerprint | awk '{print $2}')
[ "$fp" = "$FP_EXPECT" ] || fail "fingerprint $fp != $FP_EXPECT (host-class breach)"
say "stage 0: fingerprint gate PASS ($fp)"

# ---- stage 1: precheck (500 steps vs the committed parent rows) ----
say "stage 1: precheck b128 starting (500 steps vs committed b128x parent rows)"
timeout 1800 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 500 --eval-every 250 \
    --tag precheck-org9-b128 > /dev/null 2>&1 || fail "precheck run b128"
grep -v '^#' $RES/grok-precheck-org9-b128.csv > $TMP/precheck-b128-rows.csv
grep -v '^#' $REFS/grok-tern-b128x.csv | head -4 > $TMP/precheck-b128-ref.csv
cmp $TMP/precheck-b128-rows.csv $TMP/precheck-b128-ref.csv \
    || fail "precheck b128: fresh rows diverge from the committed parent record"
{
  echo "precheck b128 $(date +%FT%T%:z): the org9-wave3 binary (a772 native build of dashi main @ 821263e, tp-ring v0.2.1) replays the committed b128x parent rows bit-identically on $(hostname)"
  echo "--- fresh rows:"; cat $TMP/precheck-b128-rows.csv
  echo "--- committed rows:"; cat $TMP/precheck-b128-ref.csv
  echo "PRECHECK-PASS"
} > $RES/precheck-org9-b128.txt
rm -rf $RES/grok-precheck-org9-b128-store $RES/grok-precheck-org9-b128.csv $RES/grok-precheck-org9-b128.log
say "stage 1: PRECHECK-PASS (b128 parent rows bit-identical through step 500)"

# ---- stage 2: det-gate at the b128 arm's own config ----
say "stage 2: det-gate b128 (B=128, wd 0.1) starting"
timeout 1800 $R det-gate --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 300 --eval-every 150 \
    > $RES/detgate-org9-b128.txt 2>&1 || fail "det-gate b128"
grep -q 'PASS' $RES/detgate-org9-b128.txt || fail "det-gate b128 not PASS"
say "stage 2: det-gate b128 PASS — all pre-burn gates green, THE RUN starting"

# ---- stage 3: the byte-gate run (fresh 0->46000, the recorded config) ----
say "stage 3: b128x-t90 byte-gate run starting (0->46000)"
timeout 36000 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 46000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 1000 --tag tern-b128x-t90 \
    > $RES/grok-tern-b128x-t90.stdout.log 2>&1
rc=$?
say "stage 3: run exited rc=$rc (0 expected; 124 = deadline truncation, partials on disk)"
[ $rc -eq 0 ] || fail "run rc=$rc — the gate cannot be evaluated on a truncated run"

# ---- stage 4: GATE A — the recorded t90 gate reproduced ----
nrows=$(grep -cv '^#' $REFS/grok-tern-b128x.csv)
grep -v '^#' $RES/grok-tern-b128x-t90.csv | head -n $nrows > $TMP/gateA-fresh.csv
grep -v '^#' $REFS/grok-tern-b128x.csv > $TMP/gateA-ref.csv
cmp $TMP/gateA-fresh.csv $TMP/gateA-ref.csv \
    || fail "GATE A: rows 0..40000 diverge from the committed parent record"
sha=$(sha256sum $RES/grok-tern-b128x-t90-store/$STORE_SEED/resume-40000.dshk | cut -d' ' -f1)
[ "$sha" = "$PARENT_R40K_SHA" ] \
    || fail "GATE A: resume-40000 sha $sha != preserved $PARENT_R40K_SHA"
say "stage 4: GATE A PASS (rows 0..40000 + resume-40000 sha == the preserved point — the recorded t90 gate reproduced on the post-sweep tree)"
tail -4 $RES/grok-tern-b128x-t90.stdout.log >> $LOG

# ---- stage 5: GATE B — the full-record close ----
STORE=$RES/grok-tern-b128x-t90-store/$STORE_SEED
grep -v '^#' $RES/grok-tern-b128x-t90.csv > $TMP/gateB-fresh.csv
grep -v '^#' $REFS/grok-tern-b128x-t90.csv > $TMP/gateB-ref.csv
cmp $TMP/gateB-fresh.csv $TMP/gateB-ref.csv \
    || fail "GATE B: the full 186 data rows diverge from the committed t90 record"
[ "$(sha256sum $STORE/resume-41000.dshk | cut -d' ' -f1)" = "$R41_SHA" ] || fail "GATE B: resume-41000 sha"
[ "$(sha256sum $STORE/resume-42000.dshk | cut -d' ' -f1)" = "$R42_SHA" ] || fail "GATE B: resume-42000 sha"
[ "$(sha256sum $STORE/resume-43000.dshk | cut -d' ' -f1)" = "$R43_SHA" ] || fail "GATE B: resume-43000 sha"
[ "$(sha256sum $STORE/resume-44000.dshk | cut -d' ' -f1)" = "$R44_SHA" ] || fail "GATE B: resume-44000 sha"
[ "$(sha256sum $STORE/resume-45000.dshk | cut -d' ' -f1)" = "$R45_SHA" ] || fail "GATE B: resume-45000 sha"
[ "$(sha256sum $STORE/resume-46000.dshk | cut -d' ' -f1)" = "$R46_SHA" ] || fail "GATE B: resume-46000 sha"
[ "$(sha256sum $STORE/chronology.dshl | cut -d' ' -f1)" = "$CHRON_SHA" ] || fail "GATE B: chronology.dshl sha"
grep -E '^(tag|resume_from|fingerprint|kind|config|dataset_hash|config_hash):' \
    $RES/grok-tern-b128x-t90.manifest > $TMP/gateB-manifest-fresh.txt
grep -E '^(tag|resume_from|fingerprint|kind|config|dataset_hash|config_hash):' \
    $REFS/grok-tern-b128x-t90.manifest > $TMP/gateB-manifest-ref.txt
cmp $TMP/gateB-manifest-fresh.txt $TMP/gateB-manifest-ref.txt \
    || fail "GATE B: the fresh manifest's IDENTITY lines diverge from the recorded run"
diff $RES/grok-tern-b128x-t90.manifest $REFS/grok-tern-b128x-t90.manifest \
    > $TMP/manifest-full-diff.txt 2>&1 || true
say "stage 5: GATE B PASS (186 data rows + resume-41000..46000 + chronology + manifest identity == the preserved record)"
done_ bytegate-org9

# ---- stage 6: provenance ----
{
  echo "bytegate provenance $(date +%FT%T%:z)"
  echo "host: $(uname -n -m) | glibc: $(ldd --version | head -1)"
  echo "binary sha256: $(sha256sum $R | cut -d' ' -f1) (a772 native build of dashi main @ 821263e, tp-ring v0.2.1)"
  echo "fingerprint: $FP_EXPECT (gated at chain start)"
  echo "gate A: rows 0..40000 == grok-tern-b128x.csv + resume-40000 sha == $PARENT_R40K_SHA"
  echo "gate B: 186 data rows == grok-tern-b128x-t90.csv; resume-41000..46000 + chronology.dshl shas == the preserved store; manifest identity lines equal (full diff in manifest-full-diff.txt)"
  echo "BYTEGATE-ORG9-COMPLETE"
} > $RES/bytegate-org9-provenance.txt 2>&1
say "=== bytegate driver org9 COMPLETE (gates A+B PASS) ==="
