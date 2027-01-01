#!/bin/bash
# bytegate-fmt-a772.sh — the fmt-class round close's resume-tail byte-gate
# (dashi main @ 88fb77d: `d3b4d11` the 747-site rustfmt clear + the
# commit-gate wiring — ZERO numerics-code change vs the #4 close `4f797a5`;
# the only .rs delta is formatting). The ee8df0a tiering's round-class arm,
# executed at the orchestrator's follow-up after the laptop battery
# (242/0 across 19 suites + Verus 161/161) landed.
#
# Protocol: the gen-2 anchor's RECORDED resume-tail recipe verbatim
# (results/siluglu-rung/resumetail-run.txt — the anchor's own creation run —
# and results/absmean-rung/receipts-resumetail.txt — the #4 round's replay):
# pure resume from the preserved resume-1000 point, the parent's config
# flags verbatim, cutile build (fork v2027.01-ww1 @ 1845af942, the #4
# round's validated tree), gpu offload ACTIVE, X925-pinned single-threaded
# under the systemd scope (Nice=15 via nice(1) — scopes take no exec
# properties; MemoryMax=4G, SwapMax=0 as scope properties). The
# regenerated tail must reproduce the anchor shas BYTE-IDENTICALLY
# (results/siluglu-tip-anchor-shas.txt); the CSV header's + manifest's
# rustc lines are the recorded toolchain-provenance class (the anchor
# predates the 1.101.0 pin — the org #9 re-baseline note).
#
# PROCESS NOTE (recorded honestly): this driver's FIRST pass had a
# vacuous-compare bug — the sha-grep pattern assumed " <file>" but the
# anchor list carries "/<file>", so empty-vs-empty read MATCH; the CSV
# stage's fail-closed caught it (EOF on the missing wrong-tag path), the
# artifacts were manually re-compared green, and EVERY comparison below
# now carries explicit non-empty guards + end-anchored patterns. The
# recorded receipt is the FIXED driver's clean end-to-end run.
set -uo pipefail
BASE=$HOME/dashi-fmtgate
R=$BASE/smgglrs-ai/dashi/target/release/dashi-exp
ANCHOR=$BASE/refs/checkpoints-siluglu-tip
SHAS=$BASE/refs/siluglu-tip-anchor-shas.txt
OUT=$BASE/results
FP_EXPECT=0x4558c3d239152736
RESUME=$ANCHOR/store/run-2416795373/resume-1000.dshk
PARENT_MANIFEST=$ANCHOR/grok-siluglu-tip.manifest
STORE=$OUT/grok-siluglu-resume-store/run-2416795373
mkdir -p $OUT
say()  { echo "[$(date +%F\ %T)] $*"; }
fail() { say "FAIL: $* — ABORTING (fail-closed)"; exit 1; }

say "=== resume-tail byte-gate (fmt round) start: host $(hostname), dashi $(git -C $BASE/smgglrs-ai/dashi rev-parse --short HEAD), binary $(sha256sum $R | cut -c1-16) ==="

# ---- stage 0: the host-class fingerprint gate (the anchor's recording class) ----
fp=$($R fingerprint 2>/dev/null | grep host_class_fingerprint | awk '{print $2}')
[ -n "$fp" ] || fail "fingerprint subcommand returned nothing"
[ "$fp" = "$FP_EXPECT" ] || fail "fingerprint $fp != $FP_EXPECT (host-class breach)"
say "stage 0: fingerprint gate PASS ($fp)"

# ---- stage 1: the resume-tail run (pure resume, the parent config verbatim) ----
cd $BASE
say "stage 1: resume-tail run starting (resume-1000 -> 2000, offload ACTIVE expected)"
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 \
    nice -n 15 taskset -c 5-9,15-19 \
    $R run --model tiny-ternary --p 97 --frac 0.4 --batch-size 64 \
      --steps 2000 --eval-every 250 --checkpoint-every 500 --resume-every 500 \
      --d-model 128 --n-layers 2 --d-ff 512 --lr 0.001 --wd 0.1 \
      --resume $RESUME --parent-manifest $PARENT_MANIFEST \
      --tag siluglu-resume > $OUT/resumetail-fmt-run.txt 2>&1 \
    || fail "the resume-tail run exited nonzero (see $OUT/resumetail-fmt-run.txt)"
grep -q 'gpu offload ACTIVE' $OUT/resumetail-fmt-run.txt \
    || fail "offload NOT active (the recorded recipe demands the cutile arm)"
grep -q 'delta: - (a pure resume' $OUT/resumetail-fmt-run.txt \
    || fail "NOT a pure resume (delta non-empty — a branch, not a continuation)"
say "stage 1: run complete — $(grep -m1 'wall:' $OUT/resumetail-fmt-run.txt), $(grep -m1 'final @' $OUT/resumetail-fmt-run.txt)"

# ---- stage 2: THE GATE — the regenerated tail vs the anchor shas ----
cd $STORE || fail "store dir $STORE missing (the run did not write the expected store)"
for f in resume-1500.dshk resume-2000.dshk step-1500.dshk step-2000.dshk chronology.dshl; do
  exp=$(grep -E "/$f\$" $SHAS | awk '{print $1}')
  [ -n "$exp" ] || fail "anchor sha-list entry missing for $f (non-vacuous guard)"
  got=$(sha256sum "$f" 2>/dev/null | cut -d' ' -f1)
  [ -n "$got" ] || fail "regenerated $f missing (non-vacuous guard)"
  [ "$got" = "$exp" ] || fail "$f sha $got != anchor $exp"
  say "stage 2: MATCH $f ($got)"
done

# CSV data rows (byte-identical); the header's provenance line is the recorded class
grep -v '^#' $OUT/grok-siluglu-resume.csv > $BASE/fmt-rows.csv
grep -v '^#' $ANCHOR/grok-siluglu-resume.csv > $BASE/anchor-rows.csv
[ -s $BASE/fmt-rows.csv ] || fail "regenerated CSV has no data rows (non-vacuous guard)"
cmp $BASE/fmt-rows.csv $BASE/anchor-rows.csv \
    || fail "CSV data rows diverge from the anchor record"
say "stage 2: MATCH CSV data rows ($(wc -l < $BASE/fmt-rows.csv) rows, byte-identical)"

# the manifest IDENTITY lines (the host-fact lines are provenance, recorded not gated)
for pat in '^tag:' '^resume_from:' '^fingerprint:' '^kind:' '^config:' \
           '^dataset_hash:' '^config_hash:' '^parent_run:' '^parent_step:' \
           '^parent_fingerprint:' '^parent_config:' '^delta:'; do
  a=$(grep -m1 "$pat" $ANCHOR/grok-siluglu-resume.manifest)
  [ -n "$a" ] || fail "anchor manifest line missing for $pat (non-vacuous guard)"
  b=$(grep -m1 "$pat" $OUT/grok-siluglu-resume.manifest)
  [ -n "$b" ] || fail "fresh manifest line missing for $pat (non-vacuous guard)"
  [ "$a" = "$b" ] || fail "manifest identity '$pat': fresh '$b' != anchor '$a'"
done
say "stage 2: MATCH manifest identity lines (tag/resume_from/fingerprint/kind/config/dataset_hash/config_hash/parent_*/delta)"

diff $OUT/grok-siluglu-resume.csv $ANCHOR/grok-siluglu-resume.csv \
    > $OUT/resumetail-fmt-header-diff.txt 2>&1 || true
diff $OUT/grok-siluglu-resume.manifest $ANCHOR/grok-siluglu-resume.manifest \
    > $OUT/resumetail-fmt-manifest-diff.txt 2>&1 || true
say "stage 2: recorded diffs (expect the rustc provenance class only):"
sed 's/^/    /' $OUT/resumetail-fmt-header-diff.txt
sed 's/^/    /' $OUT/resumetail-fmt-manifest-diff.txt

# ---- stage 3: provenance ----
{
  echo "resume-tail byte-gate (fmt round) provenance $(date +%FT%T%:z)"
  echo "host: $(uname -n -m) | glibc: $(ldd --version | head -1)"
  echo "dashi: $(git -C $BASE/smgglrs-ai/dashi rev-parse HEAD) (bundle-staged, cargo $(cd $BASE/smgglrs-ai/dashi && cargo --version | awk '{print $2}'))"
  echo "fork: $(git -C $BASE/NVLabs/cuda-oxide rev-parse HEAD) (v2027.01-ww1)"
  echo "tempura scaffolding: $(git -C $BASE/smgglrs-ai/tempura rev-parse HEAD) (manifest-load only, serve-oracle off)"
  echo "binary sha256: $(sha256sum $R | cut -d' ' -f1)"
  echo "anchor: results/checkpoints-siluglu-tip (13/13 sha-verified against siluglu-tip-anchor-shas.txt pre-shipping)"
  echo "gate: resume-1500/2000 + step-1500/2000 + chronology.dshl shas + CSV data rows + manifest identity lines == the anchor"
  echo "RESUMETAIL-FMT-GATE-COMPLETE"
} > $OUT/resumetail-fmt-provenance.txt
say "=== RESUME-TAIL BYTE-GATE PASS (fmt round @ 88fb77d) ==="
