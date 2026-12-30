#!/bin/bash
# bytegate-driver-flip-d33b.sh — dashi #4 rung 3.5 (the flip): the
# merged-tip full-record byte-gate, run through the PRODUCTION GPU
# wiring. Same recorded chain as the org #9 wave-3 a772 re-run
# (bytegate-driver-org9-a772.sh — the t90 protocol, b128 arm, fresh
# 0->46000 at the recorded config), with exactly two deltas, both
# recorded:
#
#   1. The binary is the MERGED main tip built WITH `--features cutile`
#      — the documented production config for GPU hosts (dashi #4's
#      owner ruling, 2026-12-29: "We need to wire dashi's GPU. It is
#      important to have GPU to be able to scale."). The run therefore
#      AUTO-OFFLOADS the ternary batch step (runtime detection; the
#      stdout log carries the "gpu offload ACTIVE" receipt). The gate
#      then asserts the STRONGEST form of the flip's contract: the
#      GPU-offloaded production path reproduces the CPU-recorded
#      trajectory BYTE-FOR-BYTE (every CSV row, every resume checkpoint,
#      the chronology sidecar, the manifest identity lines).
#   2. The caller's systemd unit runs MemoryMax=8G (the recorded run
#      used 4G — the CUDA context + pinned staging add ~0.5-1G RSS;
#      the cap is a guardrail, not a numerics parameter).
#
# Host: gx10-d33b (the aarch64 GB10 class — stage 0 gates the
# host-class fingerprint 0x4558c3d239152736, same as a772/9b99).
# The d33b-class pageable-H2D livelock caveat does not apply to this
# path: the offload stages through PINNED host buffers only.
#
# Stage 1's precheck IS the b128 offload debut: 500 fresh offloaded
# steps vs the committed b128x parent rows — any b128-specific
# divergence fails closed in minutes, before the burn. Stage 2 is the
# 3-arm det-gate (arm A = production run, auto-offloaded) at the b128
# config — the ON-vs-OFF equivalence re-proven at the merged tip.
#
# Gates (fail-closed, a marker per milestone is the watcher's wake):
#   0. fingerprint gate — the aarch64 host class 0x4558c3d239152736
#   1. precheck  — 500 fresh OFFLOADED steps vs the committed b128x rows
#   2. det-gate  — the 3-arm gate (A production-auto vs B CPU vs C GPU),
#                  bit-identical, at the b128 config
#   3. THE RUN   — fresh 0->46000, the recorded config exactly
#   4. GATE A    — data rows 0..40000 == the committed parent CSV +
#                  the regenerated resume-40000 sha == the preserved
#                  point f148f1ec…
#   5. GATE B    — ALL 186 data rows == the committed t90 record +
#                  every preserved continuation sha (resume-41000..46000
#                  + chronology.dshl) + the manifest identity lines
#   6. provenance — binary sha, the offload receipt, host facts, gate
#                  receipts for collection
BASE=$HOME/dashi-flip-round
DASHI=$BASE/dashi
R=$DASHI/target/release/dashi-exp
RES=$BASE/results
REFS=$DASHI/results
TMP=$BASE/tmp
LOG=$RES/bytegate-driver-flip.log
MARK=$HOME/dashi-flip-markers
FP_EXPECT=0x4558c3d239152736
PARENT_R40K_SHA=f148f1eccbb6b27ba8f1c10b3e94aadbc858fef4b41313d03fa7035334ec71ca
STORE_SEED=run-2416795373
# The preserved laptop store (dashi/results/checkpoints-b128x-t90/),
# sha256-verified 2026-12-29 before the org #9 round launched:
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

say "=== bytegate driver flip-d33b start (pid $$, host $(hostname), binary $R @ $(git -C $DASHI rev-parse --short=8 HEAD || echo unknown), built $(date -r $R +%F\ %T 2>/dev/null)) ==="

# ---- stage 0: the host-class fingerprint gate ----
fp=$($R fingerprint 2>/dev/null | grep host_class_fingerprint | awk '{print $2}')
[ "$fp" = "$FP_EXPECT" ] || fail "fingerprint $fp != $FP_EXPECT (host-class breach)"
say "stage 0: fingerprint gate PASS ($fp)"

# ---- stage 1: precheck (500 OFFLOADED steps vs the committed parent rows) ----
say "stage 1: precheck b128 starting (500 offloaded steps vs committed b128x parent rows)"
timeout 1800 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 500 --eval-every 250 \
    --tag precheck-flip-b128 > $RES/precheck-flip-b128.stdout.log 2>&1 || fail "precheck run b128"
grep -q 'gpu offload ACTIVE' $RES/precheck-flip-b128.stdout.log \
    || fail "precheck: the offload receipt is missing (the run did NOT offload — not a flip gate)"
grep -v '^#' $RES/grok-precheck-flip-b128.csv > $TMP/precheck-b128-rows.csv
grep -v '^#' $REFS/grok-tern-b128x.csv | head -4 > $TMP/precheck-b128-ref.csv
cmp $TMP/precheck-b128-rows.csv $TMP/precheck-b128-ref.csv \
    || fail "precheck b128: fresh OFFLOADED rows diverge from the committed parent record"
{
  echo "precheck b128 flip $(date +%FT%T%:z): the merged-tip production binary (d33b native build of merged main WITH --features cutile, the offload ACTIVE) replays the committed b128x parent rows bit-identically on $(hostname)"
  echo "--- offload receipt: $(grep 'gpu offload ACTIVE' $RES/precheck-flip-b128.stdout.log)"
  echo "--- fresh rows:"; cat $TMP/precheck-b128-rows.csv
  echo "--- committed rows:"; cat $TMP/precheck-b128-ref.csv
  echo "PRECHECK-PASS"
} > $RES/precheck-flip-b128.txt
rm -rf $RES/grok-precheck-flip-b128-store $RES/grok-precheck-flip-b128.csv \
    $RES/grok-precheck-flip-b128.log $RES/grok-precheck-flip-b128.manifest \
    $RES/precheck-flip-b128.stdout.log
say "stage 1: PRECHECK-PASS (b128 parent rows bit-identical through the OFFLOADED path through step 500)"

# ---- stage 2: the 3-arm det-gate at the b128 arm's own config ----
say "stage 2: det-gate --gpu-offload b128 (B=128, wd 0.1) starting (arm A = production, auto-offloaded)"
timeout 3600 $R det-gate --model tiny-ternary --gpu-offload --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 300 --eval-every 150 \
    > $RES/detgate-flip-b128.txt 2>&1 || fail "det-gate b128"
grep -q 'PASS' $RES/detgate-flip-b128.txt || fail "det-gate b128 not PASS"
grep -q 'gpu offload ACTIVE' $RES/detgate-flip-b128.txt \
    || fail "det-gate: arm A did not offload (not a flip gate)"
say "stage 2: det-gate b128 PASS (3-arm: production-offloaded == driver-CPU == driver-GPU) — pre-burn gates green, THE RUN starting"

# ---- stage 3: the byte-gate run (fresh 0->46000, the recorded config) ----
say "stage 3: b128x-t90 byte-gate run starting (0->46000, offloaded)"
timeout 36000 $R run --model tiny-ternary --wd 0.1 --lr 0.001 \
    --frac 0.4 --batch-size 128 --steps 46000 --eval-every 250 \
    --checkpoint-every 500 --resume-every 1000 --tag tern-b128x-t90 \
    > $RES/grok-tern-b128x-t90.stdout.log 2>&1
rc=$?
say "stage 3: run exited rc=$rc (0 expected; 124 = deadline truncation, partials on disk)"
[ $rc -eq 0 ] || fail "run rc=$rc — the gate cannot be evaluated on a truncated run"
grep -q 'gpu offload ACTIVE' $RES/grok-tern-b128x-t90.stdout.log \
    || fail "THE RUN: the offload receipt is missing (the run did NOT offload — not a flip gate)"

# ---- stage 4: GATE A — the recorded t90 gate reproduced, offloaded ----
nrows=$(grep -cv '^#' $REFS/grok-tern-b128x.csv)
grep -v '^#' $RES/grok-tern-b128x-t90.csv | head -n $nrows > $TMP/gateA-fresh.csv
grep -v '^#' $REFS/grok-tern-b128x.csv > $TMP/gateA-ref.csv
cmp $TMP/gateA-fresh.csv $TMP/gateA-ref.csv \
    || fail "GATE A: rows 0..40000 diverge from the committed parent record"
sha=$(sha256sum $RES/grok-tern-b128x-t90-store/$STORE_SEED/resume-40000.dshk | cut -d' ' -f1)
[ "$sha" = "$PARENT_R40K_SHA" ] \
    || fail "GATE A: resume-40000 sha $sha != preserved $PARENT_R40K_SHA"
say "stage 4: GATE A PASS (rows 0..40000 + resume-40000 sha == the preserved point — the recorded t90 gate reproduced through the OFFLOADED production path)"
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
say "stage 5: GATE B PASS (186 data rows + resume-41000..46000 + chronology + manifest identity == the preserved record, through the OFFLOADED production path)"
done_ bytegate-flip

# ---- stage 6: provenance ----
{
  echo "bytegate flip provenance $(date +%FT%T%:z)"
  echo "host: $(uname -n -m) | glibc: $(ldd --version | head -1)"
  echo "binary sha256: $(sha256sum $R | cut -d' ' -f1) (d33b native build of merged main $(git -C $DASHI rev-parse --short=12 HEAD) WITH --features cutile)"
  echo "fingerprint: $FP_EXPECT (gated at chain start)"
  echo "offload: $(grep 'gpu offload ACTIVE' $RES/grok-tern-b128x-t90.stdout.log | head -1)"
  echo "gate A: rows 0..40000 == grok-tern-b128x.csv + resume-40000 sha == $PARENT_R40K_SHA"
  echo "gate B: 186 data rows == grok-tern-b128x-t90.csv; resume-41000..46000 + chronology.dshl shas == the preserved store; manifest identity lines equal (full diff in manifest-full-diff.txt)"
  echo "THE FLIP'S CONTRACT PROVEN AT THE FULL-RECORD LEVEL: the GPU-offloaded production path reproduces the CPU-recorded trajectory byte-for-byte."
  echo "BYTEGATE-FLIP-COMPLETE"
} > $RES/bytegate-flip-provenance.txt 2>&1
say "=== bytegate driver flip COMPLETE (gates A+B PASS, offloaded) ==="
