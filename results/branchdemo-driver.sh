#!/usr/bin/env bash
# The first step-N branch experiment — the machinery demo at smoke scale.
# Four real dashi-exp runs (mod-13 TinyMLM, B=8, d16/l1/ff32, capped):
#   1. plain   — an uninterrupted 80-step run at wd 0 (the reference)
#   2. parent  — 40 steps at wd 0, leaving resume-40.dshk (the branch point)
#   3. cont    — a resume of the parent at the SAME config to 80 (correctness)
#   4. branch  — a resume with wd 0 -> 0.1 to 80 (the one-variable branch)
# Gates (verified by dashi-exp/tests/branch_demo.rs AND by hand below):
#   (a) cont's sidecar + every checkpoint past 40 + its CSV tail are
#       byte-identical to plain's — resume does not fork a trajectory;
#   (b) branch's manifest cites the parent (run, step, fingerprint,
#       config line, delta) and names its own family root;
#   (c) branch's sidecar PREFIX is the parent's byte-identical and its
#       tail DIVERGES from cont — a delta that changes nothing is a bug.
# Regenerable on the recording host class (laptop, fingerprint
# 0x4558c3d239152736); committed artifacts: results/grok-branchdemo-*.
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-./target/debug/dashi-exp}
COMMON="--model tinymlm --p 13 --d-model 16 --d-ff 32 --n-layers 1 \
  --batch-size 8 --eval-every 10 --checkpoint-every 10 --resume-every 20 --lr 0.01"

# A reproduction resets its scratch: the sidecar refuses to start over a
# non-empty log BY DESIGN (a live run's artifacts are never silently
# overwritten), so the driver clears its own four stems first.
rm -rf results/grok-branchdemo-{plain,parent,cont,branch}-store
rm -f results/grok-branchdemo-{plain,parent,cont,branch}.{csv,log,manifest}

$BIN run $COMMON --steps 80 --wd 0 --tag branchdemo-plain
$BIN run $COMMON --steps 40 --wd 0 --tag branchdemo-parent
RESUME=$(ls results/grok-branchdemo-parent-store/run-*/resume-40.dshk)
PM=results/grok-branchdemo-parent.manifest
$BIN run $COMMON --steps 80 --wd 0   --resume "$RESUME" --parent-manifest "$PM" --tag branchdemo-cont
$BIN run $COMMON --steps 80 --wd 0.1 --resume "$RESUME" --parent-manifest "$PM" --tag branchdemo-branch

PLAIN=$(ls -d results/grok-branchdemo-plain-store/run-*)
CONT=$(ls -d results/grok-branchdemo-cont-store/run-*)
BRANCH=$(ls -d results/grok-branchdemo-branch-store/run-*)
PARENT=$(ls -d results/grok-branchdemo-parent-store/run-*)

cmp "$PLAIN/chronology.dshl" "$CONT/chronology.dshl" && echo "GATE (a): sidecar byte-identical"
for s in 50 60 70 80; do cmp "$PLAIN/step-$s.dshk" "$CONT/step-$s.dshk"; done && echo "GATE (a): dense checkpoints byte-identical"
for s in 60 80; do cmp "$PLAIN/resume-$s.dshk" "$CONT/resume-$s.dshk"; done && echo "GATE (a): resume checkpoints byte-identical"
PLEN=$(stat -c%s "$PARENT/chronology.dshl")
head -c "$PLEN" "$BRANCH/chronology.dshl" | cmp - "$PARENT/chronology.dshl" && echo "GATE (c): branch prefix is the parent's"
cmp -s "$BRANCH/chronology.dshl" "$CONT/chronology.dshl" && { echo "GATE (c): VACUOUS"; exit 1; } || echo "GATE (c): branch diverges"
grep -q "parent_run: grok-branchdemo-parent" results/grok-branchdemo-branch.manifest \
  && grep -q "delta: wd: 0 -> 0.1" results/grok-branchdemo-branch.manifest \
  && echo "GATE (b): parent citation + delta in the manifest"
