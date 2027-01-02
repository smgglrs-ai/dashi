# dashi status — current

Last updated: 2027-01-02 late evening (dashi #4 **THE IDENTITY SWAP
LANDED, the master's prioritization ruling — next-decision (2): the
softmax-CE + silu-glu seams join the bitexact class in BOTH arms AND
the offload as GPU phases; THE NEW EXPERIMENT IDENTITY (the gen-2-mlm
{MLGRU, silu-glu, softmax-CE}) DECLARED BEFORE ANY GATE, ITS OWN
TRIPWIRE PAIR + ANCHOR RECORDED; every gate EXACT**. Branch
`dashi4-identity-swap` @ `44008a2` off main @ `d7f838d`, pushed NOT
merged (the owner's flip per the M-series convention). THE
DECLARATION (issuecomment-8313625193, BEFORE the code): the M-series
anchor (f8e6208b…/c5d4c42f…/94bd185c…) is the OLD identity's record —
preserved, never replayed under this build; cross-identity
byte-comparisons are meaningless BY DECLARATION; feature-off builds
keep libm verbatim. THE COMMITS: `c185e63` the identity swap (the
glu/ce dispatch helpers — the landed companions in both arms; the
eleven call sites; the eval fold's bitexact transcendentals),
`6521cd8` the glu wiring (the per-layer packed gu + the glu forward
writing p device-side; the gt/up D2H + CPU seam + p H2D die; the
backward's d_p device-resident through ffn_dp into the glu backward;
FFN 17→19/layer/step), `c009eb2` the CE wiring (forward_ce_batched —
the per-row losses phase; the stats+apply pair inside the head
backward — d_logits device-resident into head_logits, the ternary
overwrite contract; only the one-hot delta crosses; HEAD 5→8/step),
`44008a2` the compile fix (the ffn_dp struct-literal entry missed by
commit 2 — cutile-only, invisible to the feature-off check; the
per-tip gate caught it; 6521cd8/c009eb2 do not build standalone —
recorded honestly; the fix tip carries both wirings' gating). **THE
GATES (a772, X925-pinned): the tripwire pair 8-step
`0x7864d34d469add1e` (recorded at the identity tip, REPRODUCED at
the wired tip — the wiring BIT-INVISIBLE within the identity) +
64-step ×3 `0x0269263cb7d95fb6`; the evalbench bit-compare IDENTICAL
(16.009 s per-seq vs 0.451 s batched — 35.5×); the probes G20/G15/G16
EXACT; the batteries 252/0 aarch64 cutile + 249/0 default + 249/0
laptop; THE NEW-IDENTITY ANCHOR: fresh 0→200 (wall 21s) vs resumed
100→200 (wall 18s), both the Auto DEFAULT flags — chronology
BYTE-IDENTICAL, the resumed files identical, THE NEW STANDING ANCHOR
f6abea30…/e37ccea9…/8f5cb508… (results/idswap-rung/
tinymlm-identity2-anchor-shas.txt), anti-vacuity exact
(11644/10128/1116/1916 fresh + the resumed half-counts); the new
identity's own eval line (4.577340/4.596843/0.0093 @ 200).** THE
HONEST PERF REGISTER (the flip state → the swap tip): the eval
record 0.568 → **0.451 s**; the train step 23.54 → **20.08 ms/step
(−14.7%)**; the 64-step gate 42.6 → **36.1-36.5 ms/step (22.0×)**;
the 8-step 165.3 → 135.1; the wall drop EXCEEDS the window drop —
the dead host seams (the per-seq glu fwd/bwd + the host CE loops)
were host compute between the windows, now GPU-resident; the [eval 0]
JIT +3.3s (five new kernel forms, one-time). THE REGISTER'S
RESIDUAL: the per-chunk QuantW + the BatchForwardCache alloc churn +
the 38 launches/chunk — the recorded micro-levers. Receipts:
`results/idswap-rung/`. NEXT-DECISION (the owner's): (1) the
whole-step async/L-B sweep; (2) the eval-side micro-levers
(codes-once-per-eval, the forward-only cache, wider chunks); (3) THE
MERGE — the branch is pushed, gated, recorded; the owner's flip.
BLOCKERS: none.

# dashi status — current

Last updated: 2027-01-02 afternoon (dashi #4 **THE PRODUCTION FLIP
LANDED, owner-ruled "flip to the best option": `Auto` runs the tinymlm
batched arm — train step AND eval path — whenever a GPU is present;
the four rounds' earned default, gated END-TO-END at the merged+flipped
state, THE ANCHOR SHAS UNCHANGED at the DEFAULT flags
(f8e6208b…/c5d4c42f…/94bd185c…)**. main @ `b40c6bf` = the merge
`ea8e814` (dashi4-eval-batch into main @ fba7a65 — one conflict in
docs/status/current.md resolved newest-first; #5's git-ref deps + the
[[example]] entry both live; marker-sweep clean; the merge gated on
cargo test 249/0 non-vacuously) + the flip commit `b40c6bf`.
THE FLIP: `mlm_batched_arm` arms on `Auto` (the silent CPU-companion
fallback stays — a host capability, never experiment identity);
`--gpu-offload` keeps its FAIL-CLOSED semantics (the anchor/det-gate
driver); the det-gate's arm A takes the production CPU entry explicitly
(the flip would otherwise initialize the state before arm B — the
B-vs-C checksums unchanged); AGENTS.md records the new default + the
operational finding (the default `cargo test --workspace` REBUILDS the
bin feature-off via the CARGO_BIN_EXE_ guarantee — re-build cutile +
verify the bin's identity before bin-driven gates on GPU hosts; the
first phase of this gate run hit it, was killed by inspection before
any vacuous receipt landed, and the phase-2 script carries the
strings-based bin-identity tripwire). THE GATES at b40c6bf (a772,
X925-pinned; receipts `results/eval-batch-rung/flip/`): the batteries
252/0 cutile + 249/0 default; the tripwires 8-step
`0xb8d5145adc928b84` + 64-step ×3 `0x1715b46384822e24` EXACT (gpu arm
165.3 ms/step at 8 steps, 42.5-42.6 at 64 — 26.1×/18.7×); G20/G15/G16
fingerprints EXACT; **THE AUTO ANCHOR (the flip's own decisive gate):
the run at its DEFAULT flags arms the batched arm ("ACTIVE via Auto"),
fresh 0→200 wall 18s + resumed 100→200 wall 15s, anti-vacuity exact
(11644/9012/1116/1316 + the resumed half-counts), the eval line
verbatim, ALL THREE SHAS EQUAL the standing record**; CI green on the
push (the CI job's 249-class default battery + fmt, cargo-deny, Docs;
TLC path-filtered by design). BLOCKERS: none. THE NEXT-DECISION LIST
stands (the owner's, unchanged): (1) the whole-step async/L-B sweep;
(2) the softmax-CE + silu-glu declared-identity swap (a NEW anchor);
(3) the bit-invisible eval micro-levers; (4) ~~the production flip~~
DONE (this round).

# dashi status — current

Last updated: 2027-01-02 midday (dashi #4 **THE EVAL-PATH BATCH
ROUND — THE M1c DECOMPOSITION'S NEXT LEVER LANDED: the amortized
per-seq eval (~96% of the det-gate's ms/step) batched through the
M1b pattern, ALL GATES GREEN, THE ANCHOR SHAS UNCHANGED
(f8e6208b…/c5d4c42f…/94bd185c… — identity-preserving, no new
anchor)**. Receipts: `results/eval-batch-rung/`; branch
`dashi4-eval-batch` @ 97b94f2 off main @ cc3deea, pushed NOT merged
(the owner's flip). THE LEVER (one commit, wiring only — no new
kernel surface, no G21): `TinyMLM::batch_logits` (the M1b forward
half standalone) + `eval_subset_batched` (the probes in seqs-sized
chunks at the init-validated batch, the partial tail PADDED —
bit-invisible by construction, per-(seq|row) programs, MG6's
argument) + the host CE fold verbatim pairs-ascending (the
softmax-CE site's libm seam stays CPU in BOTH arms) + the per-call
launch-delta anti-vacuity (17/layer/chunk + 2 head — a silent
fallback is a red) reconciled into the run/det-gate asserts. **THE
NUMBERS (a772, X925-pinned, baseline BEFORE any edit then the tip):
the eval record 16.03-16.36 s → 0.568 s (28.2×; the evalbench's
bit-compare IDENTICAL); the 64-step det-gate gpu arm 534.5 → 42.6
ms/step (12.5× end-to-end; ×3 reps); the 8-step gate 4108 → 165.8
(25.9×); the 200-step anchor run 50 → 18 s (2.8× run-path
throughput); the train step UNTOUCHED (23.29 → 23.54 = noise).**
THE GATES: the tripwire pair M1a-exact at the tip (8-step
`0xb8d5145adc928b84`, 64-step ×3 `0x1715b46384822e24`), the probe
batteries unchanged (MG 52/0 G20 exact, ternary G5/G6/G15 exact,
siluglu G16 exact), the workspace battery green both feature sets
(252/0 aarch64 cutile, 249/0 default + the 249/0 laptop default),
THE ANCHOR: fresh 0→200 vs resumed 100→200 both --gpu-offload —
chronology BYTE-IDENTICAL, step-200/resume-200 MATCH, all three
shas EQUAL the standing record; anti-vacuity exact through the
anchor (fresh 11644 input + 9012 ffn + 1116 mixer + 1316 head =
steps×layers×sites + records×79 chunks×sites; the resumed arm
5822/4506/558/658); the recorded eval line verbatim
(val_loss 4.596737 / val_acc 0.0087 @ 200). NO red first run, NO
wedge at the ~2.8k-launches-per-record chunk loop. THE HONEST
REGISTER: the projected ~0.4-0.7 s/record band held (measured
0.568); the residual eval wall = the CPU silu-glu seam (the
declared-identity class) + the per-chunk QuantW recompute
(cacheable per eval record — bit-invisible, the phase-0 pattern) +
the BatchForwardCache alloc churn + the 36 launches/chunk.
NEXT-DECISION (the owner's): (1) the whole-step async/L-B sweep for
tinymlm (the M1c lever-3 remainder); (2) the two declared-identity
seams (softmax-CE + silu-glu) as ONE swap round — a NEW anchor;
kills the CE crossings AND the silu-glu CPU time (now the largest
single eval-chunk cost class); (3) the eval-side micro-levers
(codes-once-per-eval, forward-only cache, wider chunks —
bit-invisible, measured-then-landed); (4) the production flip
(`run`'s `Auto` → the batched arm for tinymlm): the bit-identity
evidence now spans the train step AND the eval path through four
rounds. BLOCKERS: none.

# dashi status — current

Last updated: 2027-01-02 midday (dashi #5 **THE STANDING AUDIT RESIDUE
CLOSED — both rungs landed and gated: the CI vacuity arm (test + fmt +
TLC live and green on main) and the cross-repo path-dep tail → git
refs (the five manifest sites flip; the deny.yml three-checkout
deviation RETIRED).** THE FLIP (`98f0c16`): cutile/cuda-core →
workspace-level git deps pinned to the fork tag **v2027.01-ww1**
(1845af942) — NOT the issue's named v2026.12-capture: that is
tempura's pin (c47e0ce15); dashi's standing GPU records sit ONE LEVER
AHEAD at v2027.01-ww1 (the #4 toolchain round's one-worker-warp
compiler default — the tag annotation names dashi; the local sibling
content was identical), so the older tag would revert a landed lever
of the active GPU line — the deviation recorded on the issue.
tempura-engine → git dep pinned to **REV 2de320d7** (tempura#55's
merge: the validated serve-oracle surface af5e32c8 + the git-dep
conversion that makes the subtree bare-checkout-resolvable; NO
tempura tag covers the engine surface and dashi may not create tags
there — the pinning-convention call per the org #10 audit's §3
tension: tag pins where tags exist, rev-pin recorded where they do
not; moves to a tag when tempura grows one). The lock diff: **+13
source lines ONLY** (9 cuda-oxide packages at v2027.01-ww1#1845af94,
4 tempura packages at the rev) — zero version/edge changes; tp-ring
single-sources at v0.2.1 through the serve-oracle subtree too (org #9
wave 3's recorded split self-heals). THE GATES (the ee8df0a round
class — dep-wiring, gate-neutral by construction and by proof):
workspace **249/0 pre- and post-flip (laptop, identical)**;
serve-oracle build green at the pinned rev (API compat through
2de320d7); cargo-deny default tree advisories/bans/licenses/sources
ok; **cargo metadata green on a BARE clone** (no siblings, full
battery 249/0 there too); and the a772 close (gx10-a772,
bundle-staged with NO tempura/cuda-oxide sibling — cargo fetched the
fork tag itself, the tempura#55 A/B pattern at dashi's scale): the
release build through the git tag (`cuda-core v0.5.0
(github.com/smgglrs-ai/cuda-oxide?tag=v2027.01-ww1#1845af94)`), the
batteries **252/0 cutile + 249/0 default across 19 suites each (both
EXACT)**, the probe batteries ternary 203/0 + siluglu 39/0 + MG 52/0
with G15 `0xfe52abfe70006a34` / G16 `0xb939a5d2dc06f19b` / G20
`0x26606e4682d92640` EXACT, the host-class fingerprint
`0x4558c3d239152736` PASS, and **THE RESUME-TAIL BYTE-GATE FULL
MATCH** — resume-1500/2000 + step-1500/2000 + chronology.dshl shas +
all 5 CSV rows + every manifest identity line ==
`results/siluglu-tip-anchor-shas.txt` BYTE-IDENTICALLY (both
full-file diffs EMPTY — even the provenance lines aligned; wall 1m38s
@ 10.2 steps/s, final 0.156522/0.9800/4.173938/0.4023 == the anchor
exactly). Receipts `results/gitdep-flip-a772/` (driver + provenance +
the full battery/probe/resume logs); a772 drained post-collection.
THE CI (`dd56299` + `0425751` + `6665be1`): **ci.yml** —
`cargo test --workspace` (default features; **249/0 across 19
ok-lines on a real GitHub runner**, run 53293491482) + `cargo fmt
--check` (the .githooks' own scoped -p list, 13 s) on every push/PR —
dashi's FIRST runner-run test CI; **tlc.yml** — the reviewed diff
VERBATIM (org #5 issuecomment-8075934494, waiting since 2026-12-25):
run 53293492369 `Checked 5 specs, 0 failures`, DpStep 314,129/179,041
EXACTLY the recorded manual results; **deny.yml** — the three-checkout
deviation RETIRED for the turnkey shared call (smgglrs-ai/.github
cargo-deny.yml@v6, `config: deny.toml`, default-feature scope
preserved): run 53293492318 advisories/bans/licenses/sources ok
through the container's own git fetches. Sequencing note (recorded
honestly): the flip landed BEFORE the CI jobs — `cargo metadata`
hard-fails on a bare checkout while the path deps stand, so rung 2's
flip is rung 1's precondition; a test/fmt CI landed first would have
been a guaranteed-red first run. The sibling-checkout requirement is
DEAD on every host (AGENTS.md + .githooks + deny.toml wording updated
in the flip commit). Relay note: sshfs missing on both hosts — the
bundle+anchor relayed via plain scp over ssh (small files, no NFS
involved). Board: smgglrs-ai/dashi#5 (rung-1 comment 8306275925 + the
close).)

# dashi status — current

Last updated: 2027-01-02 early morning (dashi #4 **M1c — THE REMAINING
TINYMLM LEVERS LANDED: the CE head's identity-neutral sites + the
mixer packing + the residual-join drop, ALL GATES GREEN, THE ANCHOR
SHAS UNCHANGED (f8e6208b…/c5d4c42f…/94bd185c… — bit-invariance through
the whole round; the round is IDENTITY-PRESERVING, no new anchor)**.
Receipts: `results/m1c-levers/`; branch `dashi4-m1c-levers`, pushed NOT
merged (the owner's flip). THE LEVERS: (1) the CE head — the final
RMSNorm + the lm_head GEMV as ONE batched phase pair per step (5
launches) on the tiny-ternary offload's own landed K=128/W=32/SEQ=4
instantiation (no new kernel surface); **the softmax-CE site stays CPU
in BOTH arms** (its exp/ln is the LIBM seam — the silu-glu seam's own
class; swapping it is a declared identity increment, the recorded
next decision); the head's gradient pieces fold in the harness's own
trees (the final-norm gains per-seq t-ascending at the positions
bound; the lm_head d_w as the disjoint-range copy — the SEGMENTED
kernel's own (s,t) chain, the L4 t-bound). (2) The mixer packing: the
a_f/a_c/a_g staging collapsed to ONE packed crossing (the input
phase's bias adds compose into the pin), the op PER-LAYER persistent
device-side (a shared scratch clobbered it per forward layer), the
d_op/d_a_* handoffs device-resident between the phases (the d_a_* in
packed rank-2 slot views — the scatter-target form; the (flat_idx,0)
addressing makes a stride-1 leading dimension identical to a
dedicated tensor); the unified phase liveness (the old mixer
condition lacked d%W_IN — unsound as a contract). (3) The residual
host windows measured (nsys at the tip: the train step's kernel exec
~6.35 ms/step vs the windows' 8.1; the residual host-API ~0.4-0.6
ms/step) and the one wiring-droppable join dropped (the mixer fwd's
phase sync — nothing host-reads its outputs; the rest is structural:
the host-arithmetic sites + the join/async structure, the whole-step
L-B sweep class). **THE DECOMPOSITION FINDING (the round's instrument:
`tinymlm_step_bench`, the pure train step with NO eval amortization):
the det-gate's ms/step folds ~517 ms/step of amortized per-seq eval
(2 records × ~16.5 s / 64 steps) — the pure train step is CPU 295.1
vs GPU ~29.6 at the M2 tip → 23.27 ms/step at the M1c tip (1.27×
train-step; the head's own CPU block measured 6.28 ms/step — the
biggest single reclaim, ~5.9 net; the packing ~0.4 more). The mixer
window 0.33 → 0.18-0.21 — NOT the ~0.08 the M1b record projected: the
projection undercounted the bias-grad folds' structural D2H (BENCH-b's
pure launch+sync form never carried it; the residual is 2 packed
crossings + 2 joins + the folds' host copies).** TWO RED GATES CAUGHT
BY THE TRIPWIRES, both recorded honestly: the first packing run
zeroed the host d_a_* flats the bias-grad folds read (the
m1b_class2_probe localized it in one run: only mixer.b_f/b_c/b_g
diverged, 768/553600 — the folds' D2H is structural, restored as ONE
packed crossing), and the MLGRU bwd rejected rank-1 d_a_* views (the
kernel's scatter-target form is rank 2 — the packed rank-2 slot views
gated bit-exact through every gate after). The gates: the tripwire
pair M1a-exact at every tip (8-step 0xb8d5145adc928b84, 64-step ×3
0x1715b46384822e24), the 4-step nsys checksum 0x3028a496b2fb80ec
EXACT through the profiler, the probe batteries unchanged (MG 52/0
G20 exact, ternary 203/0, siluglu 39/0 — no G21), the feature-off
laptop battery green, the anchor replayed fresh + resumed with the
anti-vacuity counts exact (8800/6800/800/1000). NEXT-DECISION (the
owner's): (1) the eval path is now THE bottleneck — ~96% of the
gate's ms/step is amortized per-seq eval (5000 probes × ~3.3 ms); the
batched-step pattern applies to it (the M1b class-2's own #4), the
biggest single lever left; (2) the whole-step async/L-B sweep for
tinymlm (the join structure — the tiny-ternary pattern, ~24
joins/step); (3) the two declared-identity seams (softmax-CE +
silu-glu) as one swap round: both arms to the bitexact companions, a
NEW anchor with M1a/M1b/M1c's as predecessors — makes the FFN
whole-step GPU-resident and kills the CE seam's crossings; (4) the
silu-glu seam's crossings (~1 MB/layer/step) pack further only with
that swap. BLOCKERS: none.

# dashi status — current

Last updated: 2027-01-01 late night (dashi #4 **M2 — THE EXPORT RUNG
LANDED: THE GGUF TINYMLM ARM (`matmulfree`), THE ANCHOR REPLAYED AND
EXPORTED, ALL GATES GREEN**. The design recorded before the code:
issuecomment-8289961515; this round's receipts: `results/m2-export/`;
branch `dashi4-m2-export`, pushed NOT merged (the owner's flip).
THE CONTRACT: arch key `matmulfree` (tempura#62's speculated name
ADOPTED — the exporter/loader agreement; NEVER a llama fallthrough —
tempura's `from_gguf_name` ends `_ => Architecture::Llama`, verified
read-only @ fa5a3640: "matmulfree" matches no existing arm; M3 grows
the explicit arm); the FFN half reuses the validated llama-SwiGLU
ternary mapping VERBATIM (`ffn_gate/ffn_up/ffn_down` TQ2_0, llama
names, every block scale = f16(the per-tensor absmean), never
re-quantized); the mixer half is the NEW surface — 4 TQ2_0 projections
+ 4 gains + 4 biases/layer (`blk.{l}.mlgru_{f,c,g,o}` + `_sub_norm` +
`.bias`); `mixer_norm` NOT `attn_norm` (no llama assumptions leak into
the file); 20 tensors/layer (1+20L+2 = 43 at the anchor shape);
emb/lm_head F32 (the paper's split). THE THREE SILENT-CORRUPTION
POINTS addressed by construction AND pinned by tests: (1) the arch key
(`general.architecture == "matmulfree"`, zero `llama.*` KVs); (2) ZERO
rope/positional KVs (the MLGRU state carries position implicitly —
the absence itself is pinned); (3) h_{-1}=0 EXPLICIT
(`matmulfree.mixer.initial_state = "zeros"` — the M3 loader's
fail-closed contract). THE IDENTITY FINDING (the round's recorded
negative): the anchor is CUTILE-IDENTITY-BOUND, not host-class-bound —
the feature-off CPU arm replays byte-identically ACROSS HOSTS
(x86_64 laptop ≡ aarch64 a772: 3612ba39…/67c60ef5…/d0c6dcb7…, its OWN
trajectory, never the anchor's) while the cutile ON arm reproduces the
M1a/M1b anchor shas EXACTLY (f8e6208b…/c5d4c42f…/94bd185c…, fresh 0→200
AND resumed 100→200, anti-vacuity counts exact, wall 50s/30s) —
"cutile tinymlm is a NEW experiment identity" is a BYTE fact at 200
steps; the M1b close's "ON≡OFF extended to 200 steps" holds WITHIN the
cutile identity only (the feature-off arm was never in its scope).
THE EXPORT GATES: the round-trip VERIFIED at every site (the codes
re-read bit-faithfully — `ternarize` == the forward's `QuantW::of`,
one function; every block scale = f16(absmean); every F32 tensor ==
the checkpoint bits; both flavors); the byte-identity matrix GREEN
across hosts AND identity-builds (a772-cutile ≡ a772-feature-off ≡
laptop-x86_64: f32 52b59e4b… / tq2_0 7b6516c7…, each binary's
identity probed, never assumed — one vacuous-pass worry caught and
re-gated); 7 new tests (the three pins + the inventory round-trip ×2
shapes + byte-determinism + the f32 stage-1 payload) — battery 249/0.
THE ARTIFACTS: `results/tinymlm-anchor-f32.gguf` (2,219,264 B, the
stage-1 arch-parity file) + `results/tinymlm-anchor-tq2_0.gguf`
(257,280 B, the stage-2 file of record) from the anchor's step-200.dshk
(sha-verified c5d4c42f…); at d=128 the TQ2_0 k-axis grain routes the
file through tempura's f32-dequant loader path (warned per-tensor,
never silent; a d=256 tinymlm opens the typed route, test-gated). THE
G5 CROSS-CHECK vs tempura#62's groomed serving surface: MATCH on every
line (the 4+4+4 mixer surface, the FFN mapping, emb/lm_head F32, the
arch key, the state convention — `results/m2-export/tempura62-crosscheck.md`).
NEXT-DECISION (the owner's): M3 — the tempura MLGRU family (tempura#62
T1: the explicit Architecture arm + the CPU forward + the state
carrier + the loader against THIS contract, then the bridge oracle's
band, MEASURED never assumed).

# dashi status — current

Last updated: 2027-01-01 night (dashi #4 **M1b — THE TINYMLM BRIDGE'S
SECOND RUNG LANDED: THE BATCHED STEP-LEVEL MIXER BRIDGE + THE INPUT
SIDE + THE IDENTITY-NEUTRAL FFN STRETCH, ALL GATES GREEN, THE ANCHOR
EQUALS M1a'S**. The class records: issuecomment-8288070435 (class 1) +
issuecomment-8289740392 (class 2 + the close); the receipts:
`results/m1b-bridge/`; branch `dashi4-m1b-bridge` @ 2a5c485, pushed
NOT merged (the owner's flip; M1a's branch WAS merged as 279ca64 =
this round's base). THE BRIDGE (class 1): `tinymlm_gpu.rs` grew the
TinyMLM batch_step (the detgate_loop transplant) — the per-seq ×
per-layer loop interchanged to per-layer phases, ONE mixer launch per
layer per step at seqs=64 (256 → 4 launches/step), the QuantW hoist
(~44 ms/step of re-quant dead); the mixer window 1.301 → 0.33–0.35 ms
(**3.9× measured vs the ~16× projection — the projection undercounted
the pinned-staging memcpy, the new floor; BENCH-b's pure form is still
0.030 ms — the staging/packing lever recorded**); end-to-end 800.9 →
738.8–742.2 ms/step. THE INPUT SIDE (class 2): the per-t rmsnorm/
ternary-accumulate loops onto the landed zero-delta classes (G11
bit-identical, G5–G7 exact-product), batched across the 256 token-rows,
fwd AND bwd — −44.3 ms/step (694.3–697.2 total). THE FFN STRETCH
(identity-neutral only, as bounded): the n2 rmsnorm + the 3 projections
batched — −152.5 ms/step more; **the silu site stayed CPU in BOTH arms
(the seam — a declared identity increment if ever taken)**. TOTAL:
**800.9 → 540.5–542.0 ms/step (1.48×); the 200-step anchor run 91 s →
49 s (~1.85× run-path throughput)**. THE GATES: the det-gate tripwire
pair M1a-EXACT at every tip (8-step 0xb8d5145adc928b84, 64-step
0x1715b46384822e24 ×3, 4-step-under-nsys 0x3028a496b2fb80ec), the
anti-vacuity counters asserted in the gate AND the run path (41
launches/layer/step: 2 mixer + 22 input + 17 FFN); the gates caught
TWO real first-run bugs (the cross-seq gradient fold order — 1 ulp at
step 3; the n2 slice shadow — 15,520/22,32 grads diverging), both
root-caused via the composition probes, both fixed — the fail-closed
discipline's receipts; the probe battery unchanged (MG 52/0, G20
0x26606e4682d92640 exact; ternary 203/0; siluglu 39/0 — no new kernel
surfaces, no G21 needed); the FD proptests green; **THE ANCHOR: fresh
0→200 vs resumed 100→200, both ON arm — chronology.dshl
BYTE-IDENTICAL, step-200/resume-200 MATCH, all three shas EQUAL
M1a's (f8e6208b…/c5d4c42f…/94bd185c…) — bit-invariance through the
whole round at 200 steps + the resume machinery**; the feature-off
laptop battery green at the tip (242/0). NEXT-DECISION (the owner's):
(1) M2 — the export at the anchor (the groom's scope: the GGUF tinymlm
arm; the anchor exists + the throughput question answered — unblocked);
(2) the M1c candidates: the CE head/embedding/lm_head offload (the
biggest remaining CPU share) + the silu-glu seam swap (both arms to
the companions, a NEW pair + a NEW anchor, M1a/M1b's the predecessors);
(3) the staging/packing lever (0.33 → ~0.08 ms/window).

Last updated: 2027-01-01 evening (dashi #4 **M1a — THE TINYMLM BRIDGE'S
OPENING SPIKE: THE MLGRU T-SCAN KERNELS ARE BIT-EXACT, THE RECOVERY
VERDICT IS MEASURED BOTH WAYS, AND THE ANCHOR IS LAID**. The groom's
design record: issuecomment-8285263700; this round's receipts:
`results/m1a-mlgru-spike/` (the full gate transcripts + nsys + the
anchor shas); branch `dashi4-m1a-mlgru` @ 2efdf510, pushed NOT merged.
THE KERNELS: `dashi-kernels/src/cutile_mlgru.rs` — the matched-companion
twins (`mlgru_forward/backward_bitexact`, the production op sequences
with the ONE exp site swapped, the silu-glu rule) + the t-scan (the ONE
genuinely new grammar the bridge needs): grid over (seq, d/W-block),
serial t-loop inside one program (ascending fwd / descending bwd), the
state REGISTER-RESIDENT, `[W]`-wide computed-index loads (the STE
class), scatter stores through `GatherScatterView`/`store_view_raw`
(the flash-attn epilogue class, FIRST dashi use — [T][d] stays native,
T runtime, W the only const generic). THE GATES (a772, the MG battery
in its own process): **MG1/MG2 zero-delta at max|Δ|=0.000e0 EXACTLY on
every arm** (30 arms: 3 shapes × 2 draws × W∈{8,16,32} + genericity;
the FMA seam did NOT materialize — the STE-class uncontracted pin held);
MG3 fault injection TRIPPED; MG4 fd/band PASS (the probe's own FD arm
had a base-vs-minus bug — the exact an/2 signature found it; the kernels
were never wrong); MG5 the libm-seam REAL (32339/32768 mismatches,
max 2.1e-5 — the declared identity boundary); MG6 batched≡per-seq 0
mismatches; **G20 `0x26606e4682d92640`** stable across runs. THE
WIRING (`tinymlm_gpu.rs` + the tinymlm dispatch twins): the mixer runs
on GPU PER SEQUENCE inside the CPU-composed step (3 async H2D + launch
+ D2H + one stream-scoped join; per-layer device slots persist a_*/h);
**the det-gate grew the tinymlm arm — M1a's OWN ON≡OFF pair**:
`0x1715b46384822e24` cpu==gpu EXACT at 64 steps (8-step pair
`0xb8d5145adc928b84`; every loss/record/weight/moment bit-identical;
NO wedge at ~256 stream-syncs/step). THE RECOVERY VERDICT (the
spike-B template, measured before projected): the mixer window at the
science shape (64 seqs × T=4 × d=128, fwd+bwd) — CPU companion 1.301
ms vs GPU **batched 0.030 ms (43×)** vs GPU **per-seq 13.412 ms
(0.10× — the NEGATIVE at the M1a wiring form, the recorded finding)**;
the scan profile: T=4 → 13 μs, T=64 → 46 μs (the t-chain marginal
~0.55 μs/timestep — the register-resident scan is NOT the throughput
floor at science scale); the nsys decomposition: kernel exec 3.08
(fwd)/3.89 (bwd) μs vs ~27 μs host-API per mixer call — **88% launch/
sync overhead at the per-seq form: the [1]-load lesson at the wiring
level — the kernel is cheap, the per-call API floor is the wall; M1b's
batched bridge projects ~0.08 ms/step vs the CPU 1.3 ms window (~16×)
FROM MEASUREMENT**. End-to-end at the 64-step det-gate: 800.9 vs 814.9
ms/step (0.98× — the mixer is ~0.2% of the composed tinymlm step at
this scale; the BitLinear/rmsnorm/FFN CPU kernels dominate — M1b's
real lever). THE ANCHOR (the gen-2 pattern, the cutile tinymlm
identity): fresh 0→200 vs resumed 100→200 — `chronology.dshl`
BYTE-IDENTICAL + step-200/resume-200 MATCH; shas in
`results/m1a-mlgru-spike/tinymlm-m1a-anchor-shas.txt`. NEXT-DECISION
(the owner's): fund M1b — the batched step-level mixer bridge (one
launch per layer per step, the join restructure; the ~16× window
recovery is measured available) + the BitLinear/rmsnorm offload of the
mixer's input side (the step's actual dominator), both M1b-scope per
the groom's ladder; the tempura half (tempura #62) composes
independently.

Last updated: 2027-01-01 (dashi #4 **THE [W]-LANE GRAMMAR ROUND — the
second funded class EXECUTED AND LANDED, AND SPIKE B'S SIGN IS FLIPPED: the
attention backward goes stash-reading at the [W]-lane grammar and the step
10.60 → 9.480/9.509/9.530 ms/step (mean 9.51, −1.09, −10.3%; 30.7× vs the
CPU form; the two funded classes together recovered −1.56 ms/step, −14.1%,
from the 11.07 tip)**. The design note BEFORE the code:
issuecomment-8284863900; the landing is the ff-merge of
`dashi4-attn-bwd-rewrite` (spike-b's preserved code rebased onto the
round-1-closed main): a THREE-launch chain per layer —
`attention_backward_stats_batched` (NEW: one program per (seq, head, query
row), the row's m/denom/rowdot computed ONCE and stashed [3·tokens·heads])
→ the stash-reading dq (pass-4 only — passes 1-3 die) → the stash-reading
dkv (ONE score dot + ONE dp dot per (i,j) pair — the O(seq²) per-column
recompute that cost 485 μs/launch is DEAD) — all [HD]-wide loads with
extract-serial e-ascending dots (the lm_head L1-pinned extract×generic
pattern), the companion's accumulation orders + scale-at-end verbatim.
THE POOL DECOMPOSITION (nsys): stats 14,780 + dq 11,066 + dkv 12,523 ns
avg × 2/step each = **76.7 μs/step** vs spike B's ~1.34 ms/step — a 17.5×
pool reduction (dkv alone 485 → 12.5 μs/launch, 39×); the ~0.55 ms CPU
window is DEAD and its enqueue-pipeline stall died with it (the wall delta
−1.09 exceeds the window — the second-order effect spike B's negative-side
attribution could not reach). THE GATES ALL EXACT: host-class
`0x4558c3d239152736`; **AB6 zero-delta 6/6 arms** (3 shapes × 2 draws —
THE LOAD-BEARING PIN: the extract×generic products UNCONTRACTED through
tileiras at the rewritten form) + fault injection TRIPPED; **G17
`0x4bd5f3794e97b9eb` IDENTICAL** (the family's dq/dk/dv outputs unchanged
through the grammar rewrite); **G19 `0xa5fd5ff20c9155dd` DECLARED** (the
stats surface); G13/G14/C15/G16/G18 all == standing records (the CE
family's cross-run stability: apply 23.7/fwd 13.6/stats 13.0 μs
reproduced); det-gate ON≡OFF smoke `0x490866d13f1afa5b` + arm
`0x5c76e1720e7e1cd8` cpu==gpu EXACT **through the LIVE wiring — the GPU
attention backward IS the production path now** (the stale-qkv hazard
class did not recur: the per-layer buffers + the stats FIFO are correct);
laptop battery 242/0 + Verus 161/161 at the merged tip. The remaining step
decomposition at the 9.51 tip: the ternary fwd-accumulate (230,950 ns avg
× 14/step = 3.23 ms, the Some(4) class) is the largest kernel family; the
attention-bwd + CE families are at their grammar's floor (~0.077 +
~0.050 ms/step); the recorded follow-ons for the owner: the qkv readback
elimination (~0.1–0.2 ms, spike B's path (b) — the last attention-class
lever) and the residual host windows (~0.35 ms). Receipts
`results/wlane-grammar-rung/` + `results/cebwd-form-rung/`; the round
close comments on the board. Validated on gx10-a772 at the org-pinned
1.101.0, the commit gate green; d33b untouched. The full record:
smgglrs-ai/dashi#4.)

Last updated: 2027-01-01 (dashi #4 **THE CE-BWD FORM ROUND — the first of
the two funded remaining classes EXECUTED AND LANDED: the worst per-launch
kernel class (the softmax-CE backward, 0.53 ms/step at 534 μs/launch, the
[1]-grid recompute form — grid = rows·v = 25,088 programs at the arm shape,
each recomputing its row's FULL m/s chains to write ONE element, O(V²) work
per row where the spec is O(V)) becomes the STATS+APPLY SPLIT, two
established-form kernels at ~65× less total compute: `softmax_ce_stats_bitexact`
(NEW, the CE forward's own per-row [1]-grid — the companion's m/s chains ONCE
per row, stashed [2·rows], the silu-glu two-&mut output pattern + region
views) + the apply form of `softmax_ce_backward_bitexact` (the per-element
[1]-grid KEPT, the chains DROPPED — 2 stash loads + the companion's second
loop verbatim). SCHEDULING-ONLY, BIT-INVISIBLE BY CONSTRUCTION (same op
sequences per value, only compute count differs — the same recompute
argument the attention class proved, inverted); the wrapper twins launch
stats→apply FIFO same-stream; the offload owns `ce_stats_dev`. THE GATES
ALL EXACT: host-class `0x4558c3d239152736`, G5/G6/G12/G13/G14/G15 every
standing fingerprint IDENTICAL (G13 0x6afe598e29b2e064 — the CE hash
UNCHANGED through the split), **G18 `0x024265027994b969` DECLARED** (the new
stats-producer surface's first execution) + the CE2b direct zero-delta arm
(GPU stash vs the companion's own chains via the new
`softmax_ce_stats_companion` single definition) at every shape × draw, the
GL battery + the wedge canary clean, det-gate ON≡OFF smoke
`0x490866d13f1afa5b` + arm `0x5c76e1720e7e1cd8` cpu==gpu EXACT — the
standing record is untouched. THE NUMBERS: the step 11.07 → 10.590/10.599/
10.608 (mean **10.60 ms/step, −0.47, −4.2%; 27.5× vs the CPU form**); the
nsys attribution: the CE-bwd class 534 μs/launch → **36.6 μs/step** (apply
23.6 + stats 13.0 μs/launch, one each per step — a 14.5× class reduction;
the projected band ~0.51, 0.47 measured at the wall). The ternary
fwd-accumulate (231 μs avg × 14/step, the Some(4) class) is now the largest
single kernel; the CE family total is ~0.05 ms/step. Receipts
`results/cebwd-form-rung/`; the design note BEFORE the code:
issuecomment-8284863900; the round close comment on the board. Process
notes (honest register): the gate script took three fail-closed iterations
— the example binaries live under target/release/examples/, the det-gate
smoke recipe needs the EXPLICIT `--d-model 32 --d-ff 64 --batch-size 16`
(the GrokConfig defaults are d128/f512/b64; cpu==gpu was IDENTICAL at every
wrong-shape run — the offload was never the suspect), and one G6 pattern
was a transcription typo (0x1800 vs the probe's 0x1805); the a772 build
caught the wrapper's Arc-vs-plain-Tensor partition form (the fix commit
`7e35c05`). Validated on gx10-a772 at the org-pinned 1.101.0, the commit
gate green; laptop feature-off battery 242/0 + Verus 161/161; d33b
untouched. IN FLIGHT (this window): the SECOND funded class — the [W]-lane
grammar rewrite of the attention backward (spike B's recorded path: the
stash-reading stats/dq/dkv triple on `dashi4-attn-bwd-rewrite`, spike-b
rebased onto this tip). The full record: smgglrs-ai/dashi#4.)

Last updated: 2027-01-01 (dashi #4 **THE TWO SPIKES + THE
DRIVER-INDEPENDENCE GATE — the owner's CVE-patching ruling lands as a
product contract, both re-ranked levers at the 11.53 ms/step tip are
MEASURED, spike A LANDS (11.49 → 11.07 ms/step), spike B CLOSES as a
measured negative with the mechanism attributed, and the driver gate is
GREEN. THE DRIVER-INDEPENDENCE GATE (the round's headline): the GB10's
81-package CVE upgrade (dnf transaction 30, 15:17) was USERSPACE-ONLY
for the running compute stack — driver 620.70.10, kernel
6.12.0-264.24.1, tileiras sha 275f65dc…, runtime glibc 2.39 ALL
UNCHANGED pre/post (a NEW kernel 264.29.1 + its NVIDIA kmod are
INSTALLED but NOT BOOTED — grub's saved_entry pins the old kernel; the
driver-boundary test crosses at the owner's boot flip, ARMED) — and the
post-upgrade battery at the tip reproduced the STANDING RECORD EXACTLY
through a from-scratch staging + rebuild: host-class
`0x4558c3d239152736`, G5–G16 every fingerprint IDENTICAL, det-gate
ON≡OFF smoke `0x490866d13f1afa5b` + arm `0x5c76e1720e7e1cd8` cpu==gpu
EXACT, the wedge canary clean. THE MECHANISM INVENTORY
(`results/driver-independence/`): the numerics path is
AOT-equivalent-by-construction — toolkit-compiled cubins (tileiras, its
sha256 in every cubin cache key) loaded as SASS with NO PTX JIT surface
(the driver-rejection fallback recompiles via tileiras, never a driver
JIT) and NO driver-provided math (the bitexact transcendental classes
are in-kernel polynomials); launch/sync/CTA scheduling is proven
bit-invisible. The ruling codifies in AGENTS.md ("Reproducibility
across driver upgrades"): the fingerprints must reproduce across driver
versions; AOT kernels stay the rule where construction allows; the
re-verification is the standing procedure per upgrade AND per boot into
a newly installed kernel/kmod — a red gate is a P1 finding root-caused
against the tileiras sha (toolkit drift) vs the driver version
(execution drift).

**SPIKE A — the fwd-accumulate worker-warp override: POSITIVE, LANDS
(`7a4dc0a` on main).** The plateau round's recorded exception (the
fork's ww1 default won 54–69% on every [W]-lane kernel but regressed
the fwd accumulate's extract form +14%) is reclaimed: the per-kernel
override rides the launch-site `TileKernel::compile_options` (the
fork's LIVE per-kernel surface — the entry-level DSL hints are INERT
under `CompileOptions::default`, which overrides them at
`_function.rs:558`), `Some(4)` = tileiras's own packing for this
kernel, on both launch twins (the probe gates the overridden cubin; the
offload's 14 fwd launches/step carry it). The gates through the
override: det-gate smoke+arm EXACT (`0x490866d13f1afa5b` /
`0x5c76e1720e7e1cd8`), probe G5/G6/G14 IDENTICAL — the
CTA-structure-is-scheduling argument verified at the per-kernel level.
**The numbers: baseline 11.453/11.450/11.580 → Some(4)
11.169/11.009/11.041 (mean 11.49 → 11.07, −0.42 ms/step, −3.7%); Some(2)
11.054/11.029/11.054 — statistically indistinguishable, recorded as the
sweep's edge; Some(4) lands as the fully-gated value.** The 25.6× tip
class moves to ~26.6× vs the CPU form.

**SPIKE B — the GPU attention backward: bit-exact PROVEN, recovery
NEGATIVE at this form; CLOSED with the mechanism attributed; the code
preserved on `dashi4-spike-b` (the owner's full-round call, now
informed).** The matched-companion grammar works end-to-end: two new
entries (`attention_backward_dq_batched` per (seq, head, query row) +
`attention_backward_dkv_batched` per (seq, head, key column), the
companion's op sequences verbatim — the row-softmax recompute, the
dp/rowdot/ds chains, the i-ascending cross-row accumulation, the
once-at-the-end scale) gate at ZERO delta vs the FD-gated companion at
every shape × draw, fault injection TRIPPED, **G17
`0x4bd5f3794e97b9eb`**, and the det-gate ON≡OFF through the LIVE
offload wiring reproduces both standing checksums EXACTLY. THE HONEST
DEBUG RECORD: the first build FAILED the det-gate while AB6 was green —
the kernels were bit-exact, the WIRING fed stale inputs (one shared
qkv_dev, overwritten per forward layer, handed layer 0's reverse-order
backward layer 1's qkv; the CPU form had kept per-layer host copies);
the fix is per-layer qkv buffers (`2638649`), and the end-to-end gate
caught what the kernel-level gate could not. **The recovery: NEGATIVE —
11.800/11.818/11.822 vs the 11.45 baseline (+0.36 ms/step). The nsys
attribution: the dkv kernel costs 485 μs/launch (0.97 ms/step — the
no-stash O(seq) row-recompute at the [1]-load serial-chain grammar),
the dq 186 μs (0.37 ms/step); the pair's ~1.34 ms exec vs the ~0.55 ms
CPU window it replaces. The stash-form projection (~0.57 ms/step)
BREAKS EVEN against the window — the attention-backward pool at this
shape is at its floor without a GRAMMAR redesign (the [W]-lane
attention class, a bigger design round than the lever's value).** The
spike's exit criterion is met: the SPIKE answered whether the full
round is worth its new-fingerprint surface — it is NOT, at this shape
and this grammar; the flip-the-sign paths (the stash variant, the qkv
readback elimination, the [W]-lane rewrite) are recorded with their
projections for the owner.

THE RE-RANKED LEVERS AT THE ~11.07 TIP (post-A): (1) the CE backward
form (0.53 ms/step at 534 μs/launch — the worst per-launch kernel, the
[1]-grid recompute form; the next dashi-side candidate); (2) the
residual host windows (the qkv readback ~0.1–0.2 ms + the per-seq
gains/residual loops) — sub-0.3-ms returns, diminishing; (3) the
graph/capture class stays CLOSED (the platform-cost argument unchanged);
the attention-backward pool is NOW RECORDED CLOSED at this grammar. The
step's honest remaining structure at the tip: ~10.3 GPU exec + ~0.4
memcpys + ~0.35 host-exposed windows + the enqueue path ~1.0 (only
capture removes it — closed) ≈ 11.07.

Receipts `results/spikes-rung/` (the full battery + bench + nsys logs);
`results/driver-independence/` (the pre/post captures + the
inventory); the round's board record: smgglrs-ai/dashi#4 (the round
close comment). Validated on gx10-a772 at the org-pinned 1.101.0, the
commit gate green on every commit; the a772 staging drains at close;
d33b untouched; kill-by-PID discipline held (one self-match pgrep
incident, recorded); leases released at close. The full record:
smgglrs-ai/dashi#4.)

# dashi status — current

Last updated: 2027-01-01 (dashi #4 **THE GRAPH/CAPTURE CLASS — THE RE-RANKED
LEVER 1 EXECUTED AND CLOSED AS A MEASURED NEGATIVE on the GB10 platform at
the tiny-ternary step shape: the fork's `CudaGraph::scope` capture/replay of
the step's capture-safe launch runs, built in TWO variants (v1: 37 per-window
graphs; v2: the measured winners — ONE merged phase-0 fork/join graph + the
hb window) and gated END-TO-END — the mechanism is COMPLETE and BIT-EXACT
(det-gate ON≡OFF `0x490866d13f1afa5b` smoke / `0x5c76e1720e7e1cd8` arm
cpu==gpu EXACT through the LIVE capture path; G5/G6/G16 + the GL battery
fingerprints identical, the blocking twins verbatim; a NEW anti-vacuity
3-step unit gate asserting the capture engaged + per-step bit-compares vs
production under AdamW lockstep; 70/70+4/4 battery; the wedge probe clean) —
but EVERY variant is SLOWER than the eager `async_on` path it replaces:
eager control 11.595 (rebuilt + re-benched in-session; the recorded class
11.53), v1 11.88, v2 12.00 ms/step. THE LOAD-BEARING FINDING — THE POOL WAS
A MIRAGE: the ~1 ms "enqueue-path pool" was host-issue time OVERLAPPED with
GPU execution (hidden from the critical path; the async_on enqueues issue
while the GPU runs the previous window), and the platform's graph costs
(cuGraphLaunch 14.07 μs for small graphs = 2× a cuLaunchKernel at 5.3–6.7 μs,
~117 μs for the 58-node fork-fan, plus a ~15–30 μs GPU-side dispatch tax per
graph execution) ADD visible idle where the eager path had none. NOTHING
LANDS (the change-acceptance ruling: a perf loss is a fail) — main stays
byte-for-byte at the L-B close `ee62752`; the implementation is preserved on
the branch `dashi4-graph-capture` for a platform where cuGraphLaunch
undercuts a kernel launch. The 28 scale-scalar launches (14 accumulates +
14 transposes) were capture-unsafe regardless — the per-step absmean scale
arrives as a LAUNCH ARG (baked at capture = wrong numerics; a red, never a
workaround; the scale-from-memory kernel variant is a new-fingerprint-surface
round, owner's call). Receipts `results/graph-capture-rung/`; the resume-tail
byte-gate MOOT (nothing landed — the tip's standing record holds); d33b
untouched; the wedge class never appeared (the per-step host API profile
DROPS to ~71 calls under graphs). THE RE-RANKED FOLLOW-ONS at 11.53 ms/step:
(1) the host-exposed compute windows (~1 ms — the CPU attention backward is
now the only pool with real headroom; a GPU batched attention-backward kernel
is a new-fingerprint-surface round, owner's call); (2) the fwd accumulate's
+14% (~0.4 ms); (3) the CE backward form (0.53 ms); the graph class CLOSED
at this shape/platform. The full record: smgglrs-ai/dashi#4
issuecomment-8281009528 (the design note, recorded before the code) + the
round-close comment.)

Last updated: 2027-01-01 (dashi #4 **THE WHOLE-STEP ASYNC SWEEP — the
re-ranked lever 2 (the L-B class) landed: every post-phase-0 launch
enqueued WITHOUT blocking (13 `*_async_on` twins, the blocking variants
verbatim for the probe battery), the joins restructured 31 → 21 context
syncs/step, and the offloaded step 12.43 → 11.53 ms/step (−0.90 ms,
−7.2%, 25.2× vs the CPU form)** with the bit-invisibility contract held
EXACT — both gen-2 det-gate checksums `0x490866d13f1afa5b`/
`0x5c76e1720e7e1cd8` cpu==gpu, the probe battery G5–G16 every
fingerprint IDENTICAL, the gen-2 resume-tail byte-gate FULL MATCH ×2
(all five shas + CSV rows; the gate also caught a dropped `--wd 0.1`
from my own first invocation — fail-closed doing its job). THE HONEST
MEASUREMENT vs THE MANDATE'S BAND: the sweep measured −0.90 ms against
the projected −1.5..−2 — the nsys decomposition says why: the GPU
exec-SUM is UNCHANGED at 10.785 ms/step (scheduling-only verified) and
the wall−busy gap folded 3.8 → 2.9 ms, but the remainder is the
host-exposed compute windows (the CPU attention backward, residuals,
per-seq loops) PLUS the enqueue path itself (~99 launches × ~10.5 μs ≈
1 ms of host issue time that async_on does not remove — only capture
does). Recorded, not tuned. Commits `f15586b` (the twins) + `3b54110`
(the offload restructure: qkv-readback sync deleted, the dx/dw pairs
merged, the lm_dw read riding the final-norm join, the ffn_sub window
hoisted, the ffn_norm residual/gains loop split under the pin-rewrite
discipline); receipts results/lb-sweep-rung/; workspace 209/0 cutile
(a772) + 242/0 feature-off (laptop); validated on gx10-a772 at the
org-pinned 1.101.0, the commit gate green on every commit. The
re-ranked follow-ons at 11.53 ms/step: (1) the graph/capture class (the
fork's `graph_on` + capture-tolerance patches in-tree — the ~1 ms
enqueue-path pool; the wedge caveat arms the round); (2) the
host-exposed compute (~1 ms — a GPU attention-backward kernel is a
new-fingerprint-surface round, owner's call); (3) the fwd accumulate's
+14% (~0.4 ms); (4) the CE backward form (0.53 ms). The full record:
smgglrs-ai/dashi#4 issuecomment-8279729117 (the design note — the
whole-step dependency map, recorded before the code) + -8280837354
(the round close).)

Last updated: 2027-01-01 (org #10 wave-in follow-up — **THE QUEUED
RESUME-TAIL BYTE-GATE IS GREEN: the fmt-class round close's last arm,
paid on gx10-a772 at the orchestrator's follow-up (gb10-a772 claimed,
touched, and released in the same window). The gen-2 anchor's recorded
recipe verbatim** (pure resume from the preserved resume-1000, cutile
build at the fork `v2027.01-ww1`, offload ACTIVE, X925-pinned
single-threaded under the systemd scope, cargo 1.101.0 the pin): **FULL
MATCH — resume-1500/2000 + step-1500/2000 + chronology.dshl shas, all 5
CSV data rows, and every manifest identity line ==
`results/siluglu-tip-anchor-shas.txt` BYTE-IDENTICALLY; the full files
match too** (the run's PATH-rustc probe resolved 1.100.1 == the anchor's
recording toolchain, so even the provenance lines aligned — stronger than
the #4 replay's recorded rustc-line diff class; the gated surface is
identity + data either way). Wall **1m37s @ 10.3 steps/s**, final
0.156522/0.9800/4.173938/0.4023 == the anchor exactly — the fmt churn
changed NOTHING, as semantics-free-by-construction predicts and the
byte-gate now PROVES. Honest process note: the gate driver's first pass
carried a vacuous-compare bug (a grep-pattern miss reading empty==empty
as MATCH; the CSV stage's fail-closed caught it, the artifacts were
manually re-compared green, and every compare in the landed driver now
carries explicit non-empty guards + end-anchored patterns — the recorded
receipt is the fixed driver's clean end-to-end run). Receipts:
`results/bytegate-fmt-a772.sh` + `results/resumetail-fmt-*.txt`; a772
drained post-collection. Board record: smgglrs-ai/org#10.)

Last updated: 2027-01-01 (org #10 wave-in **THE COMMIT GATE + THE FMT
DEBT CLEAR — the owner's 2027-01-01 tool-gating ruling (org practice
22, `org@e8b7581`) lands in dashi: `.githooks/pre-commit` gates every
commit, and the fmt-class debt it would block on is cleared first —
747 rustfmt sites across 43 files at `4f797a5`, never fmt-gated before
(the org #9 ledger's informational 43-file note; the tree was formatted
under an older ambient rustfmt). THE LOAD-BEARING DERIVATION FINDING:
`cargo fmt --all` is WRONG for this repo — cargo-fmt's `--all` walks
the local path-based deps, and the committed Cargo.lock carries the
serve-oracle tempura subtree, so `--all` enumerated 2834 raw sites of
which 2087 were `../tempura` files (in fix mode it would REWRITE the
sibling's tree); the hook and the clear both use the SCOPED form
(`cargo fmt -p` over the seven workspace members) + a direct `rustfmt
--check --edition 2021` on every staged `.rs` (files not yet
mod-declared are invisible to cargo fmt — the negative control that
proves that arm). THE GATE SET mirrors the repo's CI set — CI has NO
lint arms (deny.yml = the supply-chain network class, never a commit
gate; pages.yml = the site build), so this gate IS dashi's first
fmt-class enforcement: fmt ALWAYS (sub-second, under the
`rust-toolchain.toml` pin via `rustup which` — plain-PATH cargo is the
ambient build and ignores the pin), actionlint on staged
`.github/workflows/*.yml`, `zola build` in docs/ when `docs/**` is
staged (pages.yml's Build site step — the arm fired live on the wiring
commit's curriculum edit). CLIPPY NOT WIRED (decision-tree branch 3):
**108 standing findings measured under the pin** (identical set under
the ambient 1.100; the careful full inventory — `--all-targets`, no
`-D`, JSON-deduped — CORRECTS the org #9 note's "16 sites", which was
a `-D`-truncated abort: dashi-kernels fails, so model/exp never lint):
46 numerics-adjacent (needless_range_loop 21, assign_op_pattern 10,
unnecessary_cast 7, manual_is_multiple_of 5, manual_range_contains 2,
manual_clamp 1 — the ordering/arithmetic/casts classes, NEVER touched
in this round), 15 structural (too_many_arguments 12, type_complexity
2, should_implement_trait 1), 47 mechanically safe. RECORDED on org
#10 as the debt-round candidate (practice 21); that round clears
per-class — the numerics-adjacent classes pay the byte-gate battery, a
GB10/fishtank-class round of their own — then wires `cargo clippy
--workspace --all-targets -- -D warnings` (default features; the
cutile/serve-oracle arms need the CUDA toolkit / the tempura sibling
and lint on their own hosts). NEGATIVE CONTROLS (all through real
commit attempts, all torn down): unformatted test-target `.rs` BLOCKED
at the fmt workspace arm; unformatted non-target src `.rs` BLOCKED at
the staged-file arm; broken workflow yml BLOCKED at actionlint; broken
docs page BLOCKED at zola; the wired hook PASSES a fmt-clean
clippy-dirty file (the deferral live, not silent) while the debt
round's invocation denies it (exit 101, the precise unused-variable
error) and the full `--workspace` form is guaranteed-red (kernels 15 +
train 1 at the first dirty crates — never land a guaranteed-red gate).
BATTERY through the fmt clear: workspace **242/0 across 19 suites** +
**Verus 161/161** (no source-model drift), both under the pin —
fmt-class churn is round-class per the ee8df0a tiering, and the
GB10-class resume-tail byte-gate (EVERY standing anchor — b128x-t90,
wired-tip, siluglu-tip — is a GB10 record) is the QUEUED gate: not
runnable in this round's window (no GPU batteries per the mandate),
flagged to the orchestrator. CI on the landed commits: deny green on
`d3b4d11` (run 53131337211); the wiring commit's deny + pages runs
carry the round close. Commits `d3b4d11` (the fmt clear, its own
per-class commit) + `b63ec58` (the wiring: the hook + AGENTS.md "The
commit gate" + the getting-started Rules-of-the-road bullet, per the
curriculum same-commit rule) + this entry (the round close). Setup
once per clone: `git config core.hooksPath .githooks` (set on the
laptop clone). Board record: smgglrs-ai/org#10.)

Last updated: 2027-01-01 (dashi #4 **THE ABSMEAN OVERLAP — the
re-ranked lever 1 landed: phase-0's 14 data-independent quantize
chains OVERLAPPED on per-projection side streams and the offloaded
step 15.49 -> 12.43 ms/step (-3.06 ms, -19.8%, 23.3x vs the CPU
form)** with every bit-exactness gate held EXACT (G5-G16 identical,
both gen-2 det-gate checksums `0x490866d13f1afa5b`/`0x5c76e1720e7e1cd8`
cpu==gpu, the gen-2 resume-tail byte-gate FULL MATCH through the
overlap). The round's load-bearing FINDING: `DeviceOp::sync_on`
EXECUTES-AND-BLOCKS ("block until the GPU finishes") — the first
attempt (streams alone) measured 15.53-15.69 == baseline, a recorded
negative; the fix is the trait's `async_on` escape hatch (enqueue
without synchronizing, the caller owning completion/lifetime/ordering
— the phase-0 design note's dependency analysis IS that contract:
per-slot stream affinity, struct-owned buffers, the single context
sync that joins before the scales are read). dashi-side only (the
fork stays at `v2027.01-ww1`): `ternarize_wide_async_on` in
dashi-kernels (the blocking variant stays for the probe battery) +
the offload's phase-0 restructure (per-chain H2D slice -> P1 -> P2 ->
per-slot scale D2H on 14 side streams, the gains upload riding the
main stream, ONE sync — the count unchanged; a construction-terminal
context sync removes the one cross-stream edge the overlap introduces
vs the never-host-synced buffer zeroing). THE MECHANISM MEASURED
(nsys/sqlite interval analysis): the P1 exec-SUM is UNCHANGED at
3.556 ms/step (same kernels, same work) while its WALL-SPAN collapses
to 1.412 ms — **2.52x overlap**; every other kernel's per-step exec
is unchanged (fwd 3.674, transpose 1.044, STE 0.817, codes 0.444,
CE-bwd 0.534; GPU exec total ~10.8 == the plateau's 10.89 class) —
the win is pure scheduling. Commits `c3f97c2` (the design + the
stream restructure) + `5d53d87` (the async fix); receipts
results/absmean-rung/; workspace batteries 209/0 cutile (a772:
71+65+73) + 242/0 feature-off (laptop); validated on gx10-a772 at the
org-pinned 1.101.0, crate-hash-verified staged trees. The re-ranked
follow-ons at 12.43 ms/step: (1) the fwd accumulate's +14% regression
(the per-kernel worker-warp override, ~0.4 ms); (2) the step's
launch-and-block structure — every non-phase-0 launch still
`sync_on`s (the ~100/step host-block round trips; the whole-step
`async_on`/graph sweep folds the remaining ~1.5-2 ms of gap/sync);
(3) the CE backward form (0.53 ms at 533 us/launch, unchanged); (4)
the fork-side deep-IR questions (unchanged). The full record:
smgglrs-ai/dashi#4 issuecomment-8277361280 (the design note, before
the code) + the round close.)

Last updated: 2027-01-01 (dashi #4 **THE TOOLCHAIN DEPENDENCY ROUND —
the cutile/cuda-oxide boundary: the ~19.4 ms/step offloaded plateau
DECOMPOSED (nsys/ncu/SASS: 14.66 ms GPU exec of which the ternary
family 12.73 + ~4.8 launch/sync/gap; the single largest kernel is the
grid=1 `ternary_absmean_wide` at 3.58 ms/step = one warp at 2%
occupancy stalling on its own unpipelined loads) and the FIRST FORK
LEVER LANDED: cuda-oxide `1845af942` (tag `v2027.01-ww1`) defaults
`num_worker_warps_per_cta = Some(1)` — tileiras's own default packs
independent tile programs into multi-warp CTAs, coupling every
latency-bound serial chain at CTA-wide sync points; ONE worker warp
per CTA decouples them: **the offloaded step 19.42 -> 15.49 ms/step
(-20.2%, 18.7x vs CPU)**, transpose -67%, STE -63%, attention -69%,
rmsnorm_bwd -54% — and **every bit-exactness gate held: G5-G16 all
IDENTICAL, the det-gate gen-2 checksums
(`0x490866d13f1afa5b`/`0x5c76e1720e7e1cd8`) reproduce EXACTLY through
the CTA-structure change** (scheduling, never arithmetic). The knob
space measured to its edges first, all negatives recorded: the
`load_view_tko` latency-hint pipelining lever REGRESSES at every
expressible value (+53% at 4, +110% at 8; 16/64/256 rejected by
tileiras), opt-level 2 inert, min_ctas_per_sm inert, tma-gating inert
— tileiras's default schedule was the local optimum for the TileIR
cutile emits; the win was the CTA STRUCTURE, not the knobs' values.
The one regression: the fwd accumulate +14% (the [1]-grid extract form
preferred the old packing) — a per-kernel override follow-on. NO dashi
code changes: the lever is fork-only (consumers re-gate fail-closed;
tempura's DSL kernels recompile through the content-keyed JIT cache).
The re-ranked follow-ons (the round's record on #4): the absmean class
(3.61 ms/step, 23% of the step — 14 data-independent quantize launches
stream-serialized: a DASHI-side overlap round, ~-2.4 ms projected), the
gap/sync pool (~4.6 ms — dashi-side multi-stream/graphs), the CE
backward form (0.54 ms at 533 us/launch), and the fork-side deep-IR
questions (the launch path at ~10.5 us/launch host-side; the
load/extract fusion class — the tempura kpar8 precedent). The full
record: smgglrs-ai/dashi#4 issuecomment-8267832939 (the design note),
-8276505309 (the decomposition), -8277187855 (the lever + the sweep).
Validated on gx10-a772 at dashi `b0668fd` + the fork `1845af942`,
rustc 1.101.0, CUDA 13.5/sm_121, the crate-hash-verified staged tree;
the round queued 8.5h behind the R8 TP=3 sequence's a772 reservation
(process-forensics discipline, no stacking) and closed within its
mandate window.)

Last updated: 2026-12-30 (org #9 wave-in **THE TOOLCHAIN
ALIGNMENT: dashi joins the org stable floor — `rust-toolchain.toml`
pins rustc 1.101.0 (4fe83d837 2026-12-22) + clippy/rustfmt at the repo
root (commit `67ef613`; dashi had NO pin — every build ran the host's
AMBIENT toolchain: the laptop's rustup default 1.99.1, Fedora's
1.100.0, the GB10s' defaults). THE BYTE-GATE RE-BASELINE OBLIGATION
(the round's load-bearing note): the byte-gates (resume-tail,
full-replay) were built under ambient toolchains, so EVERY future gate
run builds under the pin and the lineages re-baseline at the next
standing gate run — the laptop host-class fingerprint is UNCHANGED
under 1.101.0 (`0x4558c3d239152736` == the standing record; the tempura
ppl-bit-neutrality class — 1.101.0 codegen expected numerics-neutral),
the known diff class is the manifest's `host_rustc` provenance line
(manifest.rs writes `rustc --version` at launch; the CSV header comment
carries the same class), so byte-compares against toolchain-older
preserved manifests trip on PROVENANCE, not numerics — and
re-certification stays on dashi's own track per the ee8df0a tiering
(round-class closes: resume-tail; arc/merge-class: full-replay); THIS
ROUND RECORDS THE OBLIGATION, IT DOES NOT RUN THE GATES. Verified +
recorded: no model-hub dependency (zero matches across the workspace
manifests + the committed lock — the ruling's v0.1.3 adoption N/A);
deny.yml installs NO Rust toolchain (cargo-deny runs container-side via
the SHA-pinned EmbarkStudios action) and pages.yml installs Zola only —
nothing to pin in either; verus-verified/ keeps its own 1.96.0 pin (the
directory-local file wins for its own invocations); zero version churn
(no tag, no manifest/dependency/lock change, no src change; the
silu-glu round's receipts untouched). BATTERY under the pin (laptop,
rustup shim — plain-PATH cargo is Fedora 1.100.0 and ignores the pin
file): workspace **242/0/0 across 19 suites** (feature-off; the GPU
battery is `required-features cutile`, NOT `#[ignore]` — the ignore
class is EMPTY by construction) + **Verus 161/161**. Informational,
UN-gated in dashi, recorded for the org #10 debt ledger (not burned —
zero-churn): fmt --check reports **43 files** (the rustfmt 1.12.0
version-delta class; the tree was formatted under an older ambient
rustfmt) + clippy `-D warnings` **16 sites** (dashi-kernels 15 +
dashi-train 1: needless_range_loop ×7, too_many_arguments ×7,
cloned_instead_of_copy ×1, clamp-pattern ×1) — both pre-existing
relative to the pin diff. Green CI: deny run **52766234024** success on
`67ef613` (the only workflow the pin diff triggers). Board record:
org #9 comment 8223451736.** Before this: dashi #4 **THE SILU-GLU RUNG — the offloaded
step's last big CPU island is offloaded and the identity seam EXTENDS
BY DECLARATION: the silu-glu class (the ~3 ms of the 22.2 ms offloaded
step) now runs on the GB10s' GPU as two W-lane elementwise kernels
(forward + backward), bit-exact vs the NEW bitexact companions at ZERO
delta. THE CLASS DETERMINATION (recorded on #4 BEFORE the kernels,
comment 8220665935): silu-glu is the TRANSCENDENTAL class (the
attention/CE pattern), NOT the generic-f32-products class — sigmoid
contains exp, and the glu helpers ran LIBM exp on BOTH arms of every
build (the declared seam covered attention+CE only), so a bit-exact
offload REQUIRES the companion pattern: glu.rs's op sequence verbatim
with the ONE exp site swapped to the shared fixed-order polynomial
(bitexact_exp — the SAME construction the identity already declares).
IDENTITY-COHERENT, NOT identity-preserving: the seam set extends
{attention, CE} -> {attention, CE, silu-glu} under cfg(cutile)+ternary
(the attn_fwd/ce_fwd seam rule), the trajectory moves at every FFN
element of every step, and the standing wired-tip checksums CANNOT
reproduce — KNOWN at determination time, never tuned (the mandate's
expected class corrected by the verification it ordered). THE NUMBERS:
offloaded step 22.202 -> **19.349 ms/step = −2.85 ms (−12.8%)**, 15.0×
vs the CPU form (291.0 measured same-arm); the gu D2H / CPU silu-glu /
h H2D / dx D2H / dgu H2D crossings die (gu_dev per-layer, g/u/h
device-resident, h written device-side, the backward reads the rms
backward's d_x output in place). THE NEW IDENTITY CHECKSUMS
(cpu==gpu, IDENTICAL on BOTH GB10s): smoke `0x490866d13f1afa5b`, arm
`0x5c76e1720e7e1cd8` — the gen-2 cutile identity; fingerprint **G16
`0xb939a5d2dc06f19b`** cross-host identical; G5-G15 all preserved (G15
`0xfe52abfe70006a34`). THE GATES: the GL battery **ALL GL GATES PASS**
(zero-delta at 4 shapes × 2 draws × W ∈ {8,16,32} + launch determinism;
fault injection TRIPPED; the libm-seam arm REAL — 130301/131072
mismatches, max|Δ| 1.806e-5, the declared boundary quantified + the
anti-vacuity control; the FD gate: f64 analytic == FD at 1e-6 + the
f32 companion AND the GPU kernel inside the 1e-4 band); **THE FRESH
ANCHOR** (the round-class standard): a 2k-step record at the recorded
arm recipe through the OFFLOADED path (a772, "gpu offload ACTIVE"
receipt), the resume-1000→2000 pure-resume segment == the fresh tail
BIT-IDENTICALLY (4/4 CSV rows, resume-1500/2000 + step-1500/2000 shas,
the sidecar byte-for-byte) — preserved at results/checkpoints-siluglu-
tip/ with the shas in results/siluglu-tip-anchor-shas.txt: **the gen-2
identity's byte-gate base; the wired-tip anchor (gen-1) stays preserved
but retires as the cutile replay base**. Unit batteries: dashi-model
cutile 73/0 (the offload first-step per-range compare THROUGH the new
path), dashi-exp cutile 71/0 (a772); workspace feature-off 242/0 +
Verus 161/161 (laptop). Commits `7134778` (the class + kernels +
wiring) + `edd5692`/`bee787b` (the probe-debt + draw-span fixes) +
`b888c78` (the GL battery's own process) + `d962004` (the GL5 fix).
**THE PLATFORM FINDING (recorded, the round's process cost)**: the
full probe battery (~2k launches) deterministically WEDGES libcuda's
sync path at the GL section's launch pattern on a772 — 3/3
reproductions at the same iteration, RIP-sampled INSIDE the driver
(userspace spin, GPU idle), NOT fixed by a fresh stream; the SAME arms
pass standalone single-arm AND as the full W×draw sweep
(siluglu_wedge_probe, the committed diagnostic) — the platform's
recorded livelock family's a772 manifestation, so the GL battery runs
as its OWN PROCESS (siluglu_gpu_probe; the main probe keeps its
standing G5-G15 record untouched). THE NEW STEP DECOMPOSITION
(measured): ~15 ms ternary GPU (the serial-chain-is-the-spec plateau)
+ ~2.9 ms lm_head + ~0.3 ms silu-glu GPU + ~1.5 ms residual
CPU/embedding/attention-bwd + crossings — **the ladder is at its
structural floor: the remaining levers are toolchain-level (the
recorded spike-negative ternary plateau) and the ~1.5 ms residual
(diminishing returns)**. Before this: dashi #4 **THE lm_head RUNG — the wiring
round's measured next PERF lever is OFFLOADED, gated, and
IDENTITY-PRESERVING: the lm_head linear class (the ~9 ms-estimated,
6.1 ms-measured class of the 28.3 ms offloaded step) now runs on the
GB10s' GPU as three kernels — the GEMV forward ([1]-grid extract
form), the d_x lane form, and the d_w SEGMENTED outer product — all
BIT-EXACT vs the production CPU kernels at ZERO delta. THE CLASS
DETERMINATION (recorded on #4 BEFORE the kernels): the lm_head GEMM is
a GENERIC-f32-products class = the STE/rmsnorm class — IDENTITY-
PRESERVING, no companion, no new identity boundary — with ONE new
empirical pin (the forward's extract×generic form; the d_x/d_w forms
were C2/B8-pinned); the pin HELD (L1 zero-delta everywhere), and the
d_w t-bound is SEQ−1 EXACTLY (the position-3 d_logits rows are
d_loss·p — NOT zero, unlike the STE's zero d_resid rows — so the
bound must match production; L4's adversarial control proves both the
bound AND the s-grouping discriminate). The wiring kills the
normed_f/d_logits crossings and the CPU per-position lm_head loops
(w_lm H2D once/step, logits D2H once for target staging, dn_dev
written device-side, d_w via the disjoint-range copy — the STE
argument). THE NUMBERS: offloaded step 28.301 → 22.202 ms/step =
−6.1 ms (−21%) = 13.1× vs the CPU form (290.4 measured same-arm);
THE IDENTITY IS PRESERVED — the standing wired-tip det-gate checksums
reproduce EXACTLY through the new wiring on BOTH GB10s
(0xdc577892573440ad smoke / 0x0e4373082fba4423 arm, cpu==gpu), the
wired-tip anchor's RESUME-TAIL replays BIT-IDENTICALLY (1000→2000
offloaded: 4/4 tail CSV rows, all four continuation shas, the sidecar
byte-for-byte — NO new anchor needed, the standing anchor stays the
byte-gate base), fingerprint **G15 `0xfe52abfe70006a34`** cross-host
identical (dashi-exp `afe3f4be…` / probe `bea5eb74…` sha-identical on
the GB10 pair). GATES: the probe battery ALL GATES PASS (L1-L6:
zero-delta at 4 shapes × 2 draws × W ∈ {8,16,32} + launch determinism,
both L4 controls discriminate, L5 FD formula + f32 band, L6 fault
injection TRIPPED; G5-G14 all preserved); workspace **242/0** (laptop,
feature-off — every change behind `cutile`); dashi-model cutile 73/0 +
dashi-exp 71/0 (a772). Commits: `e8f6b32` (the class) + `2b2c8a6`
(the probe-build fix — the f64-draw cast) + `ca821bd` (debt: the
attn_fwd feature-off warning). THE NEW STEP DECOMPOSITION (measured):
~15 ms ternary GPU (the serial-chain-is-the-spec plateau) + ~2.9 ms
lm_head GPU (kernels + w_lm/logits/lm_dw crossings) + ~3 ms silu-glu +
~1.5 ms residual/embedding/attention-bwd CPU + crossings — the next
perf levers are the silu-glu class (~3 ms, the same lane/extract
pattern) and the ternary plateau (toolchain-level, the recorded
spike-negative). PROCESS NOTES (honest register): the first gates
driver piped the probe build through `tail`, so a probe-build break
was swallowed and the STALE probe ran the OLD arms — the driver now
chains `&&` (fail-closed at the script level too), and the fix commit
records it; the baseline (3-arm det-gate + probe + bench at the
unmodified tip) ran FIRST and reproduced the standing checksums +
binary shas (`9ef6b7c5…`/`ba9317f2…`) before any change landed.**
Before this: dashi #4 **THE GGUF/SERVING RUNGS — the
bridge's other half is CLOSED: dashi trains → exports → tempura serves,
oracle-gated end-to-end under the NEW identity at BOTH marks, and the
serving-seam-vs-training-identity question is RESOLVED BY MEASUREMENT:
the export format is IDENTITY-AGNOSTIC (byte-identical exports across
identity-builds and hosts, both flavors, gated at d128 AND d256), the
identity lives in the training record (tag + manifest + the board), and
the oracle's one real fork — the dashi-side arm — is measured at every
route: the same-identity (cutile) arm is the convention's PRIMARY, the
libm arm the recorded secondary, and the two agree exactly per-run (the
serving-side identity seam ~1e-5-class per logit, an order below the
stage-1 kernel noise, invisible at the CE level; no owner fork
emerged). THE RUNGS: (1) the decision, evidence-first — the #4 comment
carries the enumeration; (2) the export rung — the wired-tip anchor
model (the 2k-step resume-1000 family, d128) → GGUF both flavors →
served through tempura's EXISTING path (rev af5e32c8 pinned, ZERO
changes): stage-1 arch parity 5663/5663 = 100% BOTH arms, stage-2
quant parity 5662/5663 (the fp16-scale seam at ONE near-tie on the
ungrokked model; ΔCE −1.8e-5 carries the fidelity), both sides
2200/5663 = 38.85% full-split (the run's own val class) — `d2c1cd4`;
(3) the d256 FULL-FORMAT arm — the recorded d256 recipe verbatim
through the OFFLOADED production path (a772, X925-pinned, MemoryMax=8G,
nice 15): rc=0 in 1h57m = 234 ms/step effective = **4.0× wall** vs the
recorded CPU form's 7h48m (train-only 901→196 ms/step = 4.6×), GROKKED
(memorization 1,250 / T_90 14,750 / final val 99.83% / CE 0.0129 —
band-class vs the old identity's 1,000/13,500/99.97%: the mechanism is
identity-invariant, the timing +9%, a trajectory-realization effect),
served through the TYPED route (trit-dots + Q8K): stage-1 100%, stage-2
5661/5663 = 99.965% (mean |Δlogit| 2.36e-2 — the Q8K seam IS 99%+ of
the full-format delta, attributed by the f32-dequant and QMM_F32
bisects at 100%/1.49e-4; the NEON-vs-scalar trit-dot arm BIT-IDENTICAL
— 5661/5663 at 2.36e-2 both; absorbed at −0.035pp correctness) —
`d4eaf4f`, the store preserved at results/checkpoints-d256-cutid/
(67 files hash-verified against the node before drain — the new
identity's d256 replay base). THE GATES BEHIND EVERYTHING (a772, the
claimed node): the identity checksums reproduce EXACTLY under BOTH
toolchains — stable 1.100.1 (the trainer class) AND tempura's pinned
nightly-2026-04-03 (forced by tempura-kernels' aarch64 NEON
#![feature] gates; x86 builds unaffected): smoke `0xdc577892573440ad`
/ arm `0x0e4373082fba4423`; the d256 pre-burn det-gate ON≡OFF at
`0x64491ab6490b04fa` (the offload's first d256 execution, proven
before the burn); the probe battery ALL GATES PASS; the fingerprint
0x4558c3d239152736 (a772 bit-class). PROCESS NOTES (honest register):
the first d256 launch tripped on systemd-run's `-p Nice=` rejection on
this host — the recorded callers wrap the DRIVER in the scope with
`nice` as the command (probed, fixed, re-launched); the run's artifacts
land under `results/` relative to CWD (the binary's own convention —
found at ~/gguf-rungs/results/, the wiring round's recorded relocation
class); the a772 oracle arms required bundle-syncing fresh
rev-verified tempura + cuda-oxide trees (the month-stale unversioned
copies were moved aside, not deleted). NEXT-DECISION (the owner's):
the lm_head linear class (~9 ms/step of the offloaded step, the
UNGATED class — the wiring round's measured next PERF rung) heads the
ladder; the standing GGUF-side follow-ons stay recorded (the manifest
identity field — the tag+record carry it today; the d128 typed route
structurally closed by the 256-grain; llama.cpp's n_rot==head_dim
divergence). Before this: the wiring round (the identity declaration,
the anchor family — `9e47d7a`).** Before this: dashi #4 **THE WIRING ROUND — all three
remaining kernel classes are IN the production offload, per the
owner's ruling ("Do all. Make the planning efficient.", 2026-12-30):
rmsnorm, attention-row softmax, softmax-CE — three per-class commits
on main (`d43e2e9` / `9b4c59e` / `ee352b8`, pushed), each gated, and
the EXPERIMENT-IDENTITY CHANGE is DECLARED (the owner pre-accepted
it): a `cutile`-built tiny-ternary run is a NEW identity vs the
libm-trained standing records; feature-off builds and the f32 path
keep the libm identity verbatim, so the standing records stay
replayable on feature-off builds and cross-identity byte-comparisons
are meaningless BY DECLARATION. THE WIRED-TIP GATES (9b99 + a772, the
sha-verified-binary pair, dashi-exp `9ef6b7c5…`): the probe battery
ALL GATES PASS with G5-G14 identical on BOTH nodes (G14
`0x50c7f3e5329674b4` — the NEW batched-attention fingerprint, its
first execution; the AB arms: the batched multi-head kernel vs the
per-sequence companion at ZERO delta + determinism + fault injection +
the companion-backward FD gate + the wrapper bits); the det-gates
ON≡OFF PASS with the NEW identity's checksums — smoke
`0xdc577892573440ad`, arm `0x0e4373082fba4423` — cpu==gpu on BOTH
nodes (the production arm switched WITH the offload arms: the identity
seam is coherent across the whole path); dashi-model cutile 69/69
(the end-to-end FD wiring check passes THROUGH the bitexact path),
dashi-exp cutile 70+1, workspace 242/0 (laptop, feature-off — the
seam compiles the production path verbatim without the feature).
THE FRESH ANCHOR (the round-class standard, the new identity's own):
a 2k-step record at the recorded arm recipe through the OFFLOADED
production path (9b99, X925-pinned, MemoryMax=8G, fingerprint-gated,
"gpu offload ACTIVE" receipt), resume-1000→2000 pure-resume segment
== the fresh tail BIT-IDENTICALLY (all 4 eval rows, every
resume/step checkpoint 1500/2000, and the sidecar
byte-identical — the seeded-prefix+fresh-tail == the fresh record);
preserved at results/checkpoints-wired-tip/ (git-ignored) with the
committed shas in results/wired-tip-anchor-shas.txt — future rounds'
resume-tail byte-gates replay from the resume-1000 point
(`35212a78…`) on the GB10 class with a cutile build. THE NUMBERS
(offload_bench, the new step-decomposition instrument in
dashi-model/examples — its CPU arm calibrates against the recorded
293 ms/step form at 292.3 measured): the offloaded step went
28.50 → 28.13 (rmsnorm, −0.37 ms) → ~28.44 (attention, +0.31) →
**28.70 ms/step** (softmax-CE, +0.26) — THE HONEST VERDICT: the
wiring is IDENTITY work, not perf work (the bitexact CPU attention
backward + the CE backward's per-element recompute form are the
costs), and the round's most valuable number is the CORRECTED
DECOMPOSITION: the "~28 ms non-ternary CPU stages" premise was a
MISATTRIBUTION — the step is ~15 ms ternary GPU kernels (the recorded
latency plateau: the serial chain IS the spec) + ~9 ms lm_head
linears (the next rung's first candidate — an ungated class) + ~3 ms
silu-glu + ~1.5 ms remaining CPU + crossings. Process notes: the
laptop battery's mid-round run showed 16 failures, ALL
`Disk quota exceeded` — zero code failures; cleaned 6.4 GB of
reclaimables (dashi target/debug + stale /tmp/opencode artifacts) and
re-ran 242/0. The probe's first AB pass FAILED for the right reason —
the gate's own comparison basis was wrong (the companion run over the
whole batch as one sequence, crossing sequence boundaries; the kernel
is block-diagonal per sequence) — fixed, the gate now proves the
block-diagonal form at zero delta. The standing b128x-t90 record and
its family stay UNTOUCHED, on their own identity. NEXT-DECISION (the
owner's): the #4 ladder's GGUF/serving rungs (dashi trains → exports
→ tempura serves at the ternary mark) are now next — the flip + the
wiring unblock them; the lm_head class is the measured next perf
rung. Before this: the flip merge round close (903fe35, the
merged-tip gates + the full-replay arc sweep, 2026-12-30 ~05:25 CET).**
Before this: dashi #4 flip merge — **THE FLIP IS MERGED AND
GATED: `feat/gpu-kernels` onto main at `903fe35`, executing the owner's
gate-5 ruling ("We need to wire dashi's GPU. It is important to have GPU
to be able to scale.", 2026-12-29, recorded on dashi #4). The merge:
a true merge onto the post-sweep main `8fbb920` (the staged fast-forward
was superseded by org #9 wave 3's round close), ONE conflict — the
docs/status prepend-clash — resolved keeping BOTH entries newest-first,
marker-swept, gated on the workspace battery 242/0 per the merge
discipline. The merged-tip binary is sha-IDENTICAL to the pre-merge
branch-tip build (the merge is code-neutral, binary-proven). THE
MERGED-TIP GATES (9b99, X925-pinned): fingerprint PASS
0x4558c3d239152736; workspace 242/0; dashi-kernels 65/65; ring gates
green; the full GPU probe battery ALL GATES PASS with all nine
fingerprints G5-G13 identical to the record; det-gate ON≡OFF at smoke
(`0xbdaaf9c4d3ec029f`) AND the arm shape (`0x5363a3bc2f32defc` == the
rung-3 recorded value — the cross-session bit-identity pin holds
through rebase + flip + merge). CROSS-HOST PAIR (a772, the
sha-verified-binary protocol): the same binaries run ALL GATES PASS
with identical fingerprints — G11-G13's first a772 execution (cold
JIT) included — and both det-gate checksums match. THE RESUME-TAIL
BYTE-GATE (the round-class standard per the tiering): pure resume from
the preserved Gate-A anchor resume-40000 (`f148f1ec…`), 40000→46000
through the OFFLOADED production path, rc=0 in ~12 min — 24/24 CSV
tail rows == the committed t90 record, resume-41000..46000 shas == the
preserved family, and the segment's chronology.dshl == the preserved
full-record sidecar BYTE-FOR-BYTE. THE FULL-REPLAY ARC SWEEP (d33b,
the queued-then-completed merge-class gate): the staged
bytegate-driver-flip-d33b.sh through the offloaded path — stage-0
fingerprint PASS, stage-1 PRECHECK PASS (the b128 offload debut: 500
offloaded steps == the committed parent rows), stage-2 the 3-arm
det-gate at b128 PASS, THE RUN 0→46000 offloaded at ~72 ms/step ≈ 8×
vs the CPU form (8h19m → ~1h45m), gates A+B gates A+B PASS — rows 0..40000 ==
the committed parent CSV + the regenerated resume-40000 sha == the
preserved anchor f148f1ec…; all 186 data rows + resume-41000..46000 +
chronology + manifest identity == the preserved record — THE FLIP'S
CONTRACT PROVEN AT THE FULL-RECORD LEVEL: the GPU-offloaded production
path reproduces the CPU-recorded trajectory byte-for-byte, rc=0 in
1h29m47s vs the CPU form's 8h19m38s (5.6x end-to-end, ~11x train-only
at ~52 ms/step), T_90(B=128)=41,750 and the final 0.994/0.0368
reproducing bit-identically through the offloaded path (binary
bc1d646a…, the d33b native build of 903fe355af66 WITH --features
cutile; receipts committed as results/bytegate-flip-*).
Process note recorded honestly: the resume-tail driver's first pass
aborted on a transcription typo in its OWN constant — the checker
failed closed; the standalone re-verification from the completed
artifacts passes clean (the failure was in the checker, not the data).
The a772↔d33b fabric leg (the last unmeasured pair, tempura #53's
pair-map): measured — the pair-map COMPLETE (uni
3/4 clean at 11.55-11.83 GB/s with one first-leg freeze of the
recorded nondeterministic fresh-QP class — this time DESPITE the RWQE
sink; reverse 11.46; bidi 3/3 clean, both directions at the full
ceiling concurrently, combined ~23 GB/s; the appended record + the
updated pair-map on tempura #53, comment 8201441582). Before this: org #9 wave 3 — **THE DEPENDENCY VERSIONS
SWEEP IS CLEAN: the collectives re-pin is BYTE-NEUTRAL, proven by the
full-replay byte-gate at the recorded 8h19m class**. Census (cargo-deny
0.21.0, org shared default @ v5): the default tree advisory-clean +
license-clean; the debt was 32 versionless path-dep specs + the
git-source allow. Landed on main: the tp-ring re-pin v0.2.0 -> v0.2.1
(`91395b9` — the sweep's only src-level change; upstream fmt churn on
dashi's consumed surface, but alltoall/uvwire carry src churn so the
empirical gate is mandatory), the dep-spec versioning (`e6f5794`, 8
wildcards + the unused dashi-exp workspace entry), the cargo-deny gate
(`821263e`: in-tree deny.toml = shared default + the collectives
allow-git with an EMPTY advisory-ignore list; a repo-local
two-checkout CI job — the committed lock's serve-oracle path packages
force the sibling tempura manifests at cargo-metadata time AND the
action's container mounts only the workspace, so both repos check out
nested; first green run 52573921041), the byte-gate driver
(`ab3177f`), and the BYTE-GATE TIERING codified (`ee8df0a`, owner
ruling 2026-12-29: round-class closes pay ring gates + det-gate + the
RESUME-TAIL byte-gate — minutes-class; full replays are arc/merge-class,
async with a watcher when they outlive a session; the tier follows the
change class, never caution-by-default). Lock note: the serve-oracle
arm carries a tp-ring v0.2.0 copy until tempura's own deferred org #9
round re-pins — the DEFAULT tree is single-source at v0.2.1 and the
split self-heals when it does. Per-commit battery: 242/0 workspace
(kernels 65/65, dashi-train ring gates bit-exact vs ring_reference
through v0.2.1), serve-oracle arm check clean. **THE BYTE-GATE
(gx10-a772, the recorded t90 procedure + the full-record close)**:
fresh 0->46000 at the recorded b128x-t90 config (B=128, wd 0.1, lr
1e-3, frac 0.4, tiny-ternary, eval 250 / ckpt 500 / resume 1000),
NATIVE a772 build (rustc 1.100.1 == the recorded binary's toolchain;
the 500-step precheck proves build-trust on the committed parent rows
before the burn), X925-pinned single-threaded under systemd-run
Nice=15 MemoryMax=4G SwapMax=0, **rc=0 in 8h19m38s**: fingerprint gate
PASS (0x4558c3d239152736), precheck PASS, det-gate PASS (448s class),
**GATE A PASS** (rows 0..40000 == the committed grok-tern-b128x.csv +
the regenerated resume-40000 sha == the preserved anchor f148f1ec…),
**GATE B PASS** (all 186 data rows == the committed
grok-tern-b128x-t90.csv + resume-41000..46000 + chronology.dshl shas
== the preserved store + the manifest byte-identical, diff empty);
T_90(B=128) = 41,750 and the final val 0.994 / CE 0.0368 reproduce
BIT-IDENTICALLY — **the dep sweep changed nothing observable, and the
full replay served as BOTH the round close and the arc-class sweep**
(double-duty, owner-blessed — the run was already in flight when the
tiering landed; going forward the resume-tail gate is the round-class
standard). The resume-40000 point is now preserved AS A FILE:
results/checkpoints-b128x-t90/ completes to 40000..46000 every 1k +
the sidecar. Receipts: bytegate-driver-org9.log + precheck/detgate/
provenance + the empty manifest diff; node drained after
hash-verified collection.) Before this: dashi #4 rung 3.5 — **THE FLIP: the owner
ruled ("We need to wire dashi's GPU. It is important to have GPU to be
able to scale.") and the offload IS the production wiring — a `cutile`
build of dashi-exp auto-offloads the tiny-ternary batch step whenever a
GPU is present at runtime (detection IS construction; any CUDA failure
= the CPU path verbatim), `--no-gpu-offload` forces the CPU arm, and a
feature-off build is today's code exactly (every seam cfg-gated; the
mode is a host capability, never experiment identity). GATED GREEN at
the flip tip on gx10-9b99: workspace 242/0 + the feature-on battery +
the probe (G5-G10 fingerprints identical to the rung-3 record) + the
3-arm det-gate THROUGH the flipped production path — smoke PASS
(checksums identical on-vs-off) AND the arm shape PASS with checksums
`0x5363a3bc2f32defc` — EXACTLY the rung-3 recorded value, the
cross-session bit-identity pin through BOTH the dep-sweep rebase AND
the flip. Rebased onto the post-sweep main `ab3177f` first (one trivial
conflict; battery green at the rebased tip with every fingerprint
preserved)**). Commits: the rebase (branch `f0cb4ff → a6aec51`), the
flip `df57878`, the docs/driver follow-up. The merged-tip full-record
byte-gate (the b128x-t90 chain through the OFFLOADED path —
results/bytegate-driver-flip-d33b.sh, d33b host) is the queued
close-out:
- **The flip's shape**: GrokConfig gains a cfg-gated `gpu_offload`
  mode (Auto default, `--no-gpu-offload` → Off; NOT in the config
  line — the manifest/CSV byte-gates are path-independent);
  `build_offload` (dashi-exp) constructs `GpuOffload` at run start when
  the model is tiny-ternary, printing the ACTIVE/UNAVAILABLE receipt;
  run_loop's batch seam switches on the offload (the downcast through
  Lm::as_any, cfg-gated — batch_step borrows the model shared); the
  CPU per-sequence form extracted VERBATIM into `train_batch_cpu`
  shared by both cfg worlds (the feature-on CPU arm IS the feature-off
  arm — the same code, not a copy).
- **The gates at the flip tip (gx10-9b99, X925-pinned)**: workspace
  242/0; `cargo test -p dashi-exp --features cutile` green (the
  feature-on unit battery); the probe ALL GATES PASS with G5
  `0x9d8951b27a8bfb8e` / G6 `0x1805be4fc7050f2c` / G7
  `0xeb9e4563c19c350a` / G8 `0xfb5fc49a728e6ab8` / G9
  `0x062a72fe13a20daf` / G10 `0x717b09302b7fdb63` — identical to the
  rung-3 record; det-gate `--gpu-offload` at smoke (d32/f64/b16 ×100)
  PASS — 100 losses + eval records + weights + moments BIT-IDENTICAL,
  checksums `0xbdaaf9c4d3ec029f` cpu==gpu; at the arm shape (d128/f512/
  b64 ×40) PASS — checksums `0x5363a3bc2f32defc` cpu==gpu == the
  rung-3 record (the recorded smoke checksum `0x76bf0ad4de3fd350` is
  from rung-3's own elided smoke flags — the arm-shape pin is the
  reproduction evidence).
- **Rung 4 (the stretch, all three classes landed)**: rmsnorm
  (G11 `0xb2cfd348c45c34df` — bit-exact vs the PRODUCTION CPU
  kernels, the sqrt.rn probe answered POSITIVE, wireable into the
  offload as-is), attention head forward (G12
  `0xd31f7f194b10b49e` — the bitexact-exp companion, seam ~1.3e-4 vs
  libm), softmax-CE fwd+bwd (G13 `0x6afe598e29b2e064` — the
  Newton-log: Chebyshev seed + 4 fixed Newton steps; seams loss
  ~1.1e-5 / d_logits ~2e-8, BETTER than the exp seam alone); the
  exp/log classes sit beside the path (wiring them = a new
  experiment identity, the owner's); ON≡OFF untouched by all three.
  Full probe battery at the rung-4 tip: ALL GATES PASS, 0 failures
  (G5-G10 preserved); d33b joins as the third validation node.
- **The merge sequencing**: behind org #9 wave 3's b128x-t90 byte-gate
  (a772) + its repo-dashi claim; the merged-tip gates (det-gate both
  shapes, workspace, deny) + the full-record byte-gate through the
  offloaded path on d33b are the close-out.
Before this: dashi #4 rung 3 — **THE OFFLOAD SWITCH IS
GATED GREEN: the offloaded training step is BIT-IDENTICAL to the
production CPU path (det-gate ON-vs-OFF at smoke AND the arm shape —
losses, eval records, weights, optimizer moments, checksums), and the
ternary step runs 293 → ~32 ms/step = 9.2× end-to-end at the recorded
0.294 s/step recipe; the rung-4 spike answers the transcendental
question POSITIVE (bit-exact exp by shared formula, 0 mismatches,
1.4e-5 relative seam) — the whole line still behind the default-off
`cutile` feature; the flip-on stays the owner's (runbook gate 5)**.
Commits `2ca6718` / `4988f05`+`3ba809d` / `80e674d` on
`feat/gpu-kernels` (pushed NOT merged), full battery ALL GATES PASS
with fingerprints G5-G10 cross-host:
- **Wave 1 — the scale-sync/crossing batching** (the rung-2 close's
  recorded levers, landed): slot views (`slot_view_f32`/`i8` — one
  device buffer per data class, borrowed views at element offsets) +
  pinned host staging + one async copy per direction. **The measured
  seams collapse: scale-sync 0.120 → 0.0059 ms (ONE 56B batched D2H
  replacing 14 synchronous reads — 20×), crossings ~1.2 → 0.253 ms (5
  copies replacing 42)**; BR5a/b/c PASS at zero delta (composition +
  determinism + fault injection vs the per-tensor production
  references), G8 `0xfb5fc49a728e6ab8`.
- **Wave 2 — the offload switch + det-gate**: the SEGMENTED STE kernel
  reproduces the production harness's per-sequence accumulation
  grouping BY CONSTRUCTION (per-seq inner chains from 0, sequence sums
  added s-ascending — the flat token-ascending chain is provably
  different, and B8d's adversarial control trips it live: a 2²⁴
  baseline + per-seq +4s vs flat +1s, 128 mismatches). The offload
  module (`dashi-model/src/tiny/gpu_offload.rs`, child of `tiny`,
  zero production-code changes): batched stage-synchronized
  forward/backward, codes quantized once per step, per-layer device
  residency for the STE x-operands, per-seq scratch accumulation for
  the CPU-side parameters. The 3-arm det-gate (production `run` /
  driver-CPU / driver-GPU): **driver == production bit-identical;
  offload == CPU bit-identical** at smoke (d32/b16 ×100) and the arm
  shape (d128/f512/b64 ×40/×60 — checksums `0x5363a3bc2f32defc`
  identical). **Throughput: 293 → ~32 ms/step = 9.2×** (eval costs are
  identical in both arms and subtract out; the ternary class is now
  μs-class GPU + crossings, the step bounded by the ~28 ms non-ternary
  CPU stages — the rung-4 inventory). TWO BUGS the gate caught live
  (both structural, fixed, re-gated): the embedding backward consumed
  the head's d_resid (production runs it after the layers), and the
  STE x-operands were shared across layers (l0 read l1's data). G9
  `0x062a72fe13a20daf`.
- **The rung-4 spike (timeboxed)**: **bit-exactness across CPU/GPU
  does not require correctly-rounded transcendentals — it requires
  ELIMINATING them** (a fixed sequence of IEEE f32 ops defined once,
  evaluated verbatim by both sides; the no-FMA-contraction finding now
  pinned three ways). The PoC `bitexact_exp` (exact 2⁻⁸ scaling +
  degree-8 Horner + 8 squarings + the −87 clamp that keeps everything
  normal — zero IR gaps): **BIT-EXACT GPU-vs-CPU at 0 mismatches**
  (4096 realistic + 11 boundary draws), accuracy seam 1.4e-5 relative
  vs libm, E1-E4 gated, G10 `0x717b09302b7fdb63`. The class verdicts:
  rmsnorm needs only a `sqrt.rn`-emission probe (sqrt is
  IEEE-mandated on CPU); attention-row softmax is feasible TODAY;
  softmax-CE via a fixed Newton-log on the shared exp. The IR's lack
  of bit reinterpretation is the recorded blocker for the
  higher-accuracy k-reduction constructions. Implementation of all
  three is a LATER round, post-owner-review.
Before this: dashi #4 rung 2 — **THE BACKWARD KERNEL
CLASS + THE BATCHED BRIDGE + COALESCING ARE LANDED, ALL BIT-EXACT AT
ZERO DELTA, AND THE TERNARY STEP-CLASS RUNS 17.7× VS THE PRODUCTION
CPU FORM ON THE GB10 PAIR — the whole rung behind the default-off
`cutile` feature; the flip-on stays the owner's (runbook gate 5)**.
Three waves, one per kernel-class commit on `feat/gpu-kernels`
(16f7f6c / 6d63b8f / c1115b0, pushed NOT merged):
- **Wave A — the backward kernels** (the transpose input adjoint, the
  STE outer product, the two-phase ternarize): every kernel BIT-EXACT
  at ZERO delta vs the f32 CPU reference on every class shape
  (128×128 / 512×128 / 128×512 @ 256 tokens) + genericity, both draw
  classes. **The STE kernel — where bit-exactness was NOT claimable a
  priori (generic f32 products, the FMA-contraction seam) — measured
  bit_mismatches=0: the cutile compiler emits SEPARATELY-ROUNDED
  mul+add on this toolchain** (empirically; a cutile update re-runs the
  gate, fail-closed). FD obligations run regardless per dashi law
  (f64 formula 1e-6 + f32 band 1e-4, the CPU proptest's two-tier
  structure, GPU arms). TWO LIVE FINDINGS: `ftof` REJECTS f32→f32 in
  this cutile (the design's `ftof::NearestAway` round route is DEAD) —
  the landed round is composed EXACTLY from floor + Sterbenz-exact
  fraction + exact comparisons (bit-equal to `f32::round` for every
  finite input; the unsound `floor(x+0.5)` is NOT used); and `ftoi`
  never loads (the cutile-0.3.1 signedness bug) — the clamped value
  ∈ {−1,0,+1} exactly, a comparison select-chain produces the
  identical i8 bytes including the NaN class.
- **Wave B — the batched step-level bridge** (codes quantized ONCE
  per step): **the 64× re-quantization kill is MEASURED at
  79.3 ms/step on the CPU ALONE** — 30% of the production ternary step
  (896 ternarizes for 14 distinct results; pure hoist, no GPU needed).
  The composed bridge (14 ternarize P1+P2 + 42 batched launches) is
  BIT-IDENTICAL to the production per-token call form (BR2 PASS,
  every output class compared). Crossings stay μs-class individually
  (scale_sync 0.12 ms; each API copy ~28 μs); the aggregate 1.2 ms
  over 42 unbatched copies is the recorded rung-3 lever.
- **Wave C — order-preserving coalescing** (the pre-declared 20-50×
  lever): the wide kernel family — the LANE form (W adjacent outputs
  per program; element-wise tile ops never reorder within a lane, so
  each output runs the CPU kernel's own serial chain) for the
  transpose/STE/absmean, the EXTRACT form (W-wide tile loads consumed
  serially) for the forward. ALL BIT-EXACT at ZERO delta at W ∈
  {8, 16, 32}. W=32 wins: forward 21.8 → 3.41 ms/step-class (6× vs
  the rung-1 scalar kernel, **28-47× vs CPU**), transpose 18.6 → 3.40,
  STE 21.3 → 3.68. **The COALESCED bridge: 14.96 ms/step full =
  17.7× vs the 265 ms production CPU form** (16.4× with per-step
  crossings).
- **Cross-host, three fingerprints, one family**: the SAME
  sha-verified binary (1f14f822…) runs ALL GATES PASS on BOTH GB10s
  with IDENTICAL fingerprints — G5 0x9d8951b27a8bfb8e (rung-1,
  preserved — the rung-1 arms untouched), G6 0x1805be4fc7050f2c
  (rung-2 scalar backward), G7 0xeb9e4563c19c350a (the wide family —
  rung-2's final form). Provenance: built on 9b99 against the fork
  c47e0ce15, every crate in dashi's build graph hash-verified
  identical between the laptop tree and 9b99 (cutile c0bf78a8,
  cutile-compiler 662c595a, cutile-macro a6a641ea, cutile-ir 6f9fd64e,
  cuda-tile-rs 63792d0f, cuda-core 6d348bd8, cuda-async 56c681df,
  cuda-bindings bbb1a1d7); a772's divergent tree never used.
- **Rung 3 recorded** (on the issue): the forward's warp-scatter on
  codes rows (a codes^T-layout variant removes it), W > 32 tuning, the
  scale-sync + crossing batching, and the offload switch in the
  training loop + det-gate at smoke config — the flip-on decision's
  prerequisite evidence is now complete (every kernel bit-exact, the
  bridge composition bit-exact, the step-class measured end-to-end).
  Before this: dashi #4 rung 1 — **THE FIRST GPU
TRAINING KERNEL IS LANDED, GATED BIT-EXACT, AND MEASURED ON THE GB10
CLUSTER: the batched ternary accumulate on the GB10s' sm_121 GPU
through the org's cuda-oxide fork (cutile JIT), BEHIND THE DEFAULT-OFF
`cutile` FEATURE — the flip-on is the owner's decision (runbook owner
gate 5)**. Design-first (the founding working mode): the kernel
inventory ranked by leverage × bit-exactness feasibility, the
cuda-oxide authoring pattern generalized from tempura's 835d0832
nemochonk precedent, and the determinism strategy are on dashi #4
(design comment) BEFORE any kernel was written. THE BIT-EXACTNESS
ARGUMENT (the reason the ternary kernels come first): ternary products
`code·x` are EXACT (code ∈ {-1,0,+1} — sign flips or ±0), so a fused
FMA's unrounded product equals the separately-rounded product — the
GPU compiler's contraction choice CANNOT change bits; one program per
output element, serial j-ascending chain (the CPU reference's own
order), no atomics, no split-k, no reduce_sum. THE MEASURED VERDICT:
G1 bit-exact PASS at ZERO delta (not band-close — max|Δ|=0.0 exactly,
mismatches=0) on every class shape (128×128 / 512×128 / 128×512 @ 256
tokens = the grokking recipe's step) AND the genericity shapes, two
draw classes; G2 launch determinism PASS; G3 anti-vacuity + fault
injection PASS (256 mismatches = exactly the corrupted row × 256
tokens); G4 throughput on the SAME GB10: gpu_kernel_only 21.8 ms/
step-class vs CPU single-thread X925 117.75 ms = **5.4×** at rung-1's
deliberately-naive scalar-load kernel (134M MACs/step; memory-bound at
~6.2 GMAC/s — the rung-2 lever is tile/vector loads, which do NOT
change the serial j-order inside a thread so bit-exactness is
preservable under coalescing, now proven safe by the gate); the bridge
decomposition h2d 36.8μs / d2h 25.0μs — μs-class on the GB10's unified
memory, the nemochonk ~90ms bridge wall does NOT apply at these buffer
sizes, rung 2 is launch-bound not copy-bound. CROSS-HOST: the
SAME sha256-verified binary runs ALL GATES PASS on BOTH gx10-9b99 and
gx10-a772 (the bit-class pair) with **IDENTICAL gpu-output
fingerprints 0x9d8951b27a8bfb8e** — the GPU kernel joins the bit-class
family (a772's divergent cuda-oxide tree was never used: the binary
carries its own cutile — the GPU seam's provenance unit is the BINARY
+ the fork tree it was built from). Provenance: fork rev c47e0ce15,
9b99's tree identical to the laptop's; laptop needs no CUDA toolkit
(the cutile feature fail-closes at cuda-bindings build time without
one — the GB10s are the build hosts by design). Default battery
unchanged: dashi-kernels 65/65, workspace check clean (the feature is
inert by default; Cargo.lock grows the optional cuda/cutile dep tree,
inert when off). Branch `feat/gpu-kernels` pushed, NOT merged — first
landing of a strategic line; the owner gates the flip. Rung 2
pre-declared on the issue: the transpose (backward, FD-gated) + STE
outer product + ternarize kernels, the batched step-level bridge
(codes quantized once per step — killing the 64× re-quantization
waste), the offload switch behind the same gate.
Before this: dashi #3 T_90 extensions round — **THE
U-LAW'S T_90(B) CURVE IS COMPLETE, MEASURED AT ALL THREE POINTS:
40,250 — 15,000 — 41,750**. The extensions round's own recorded
follow-ups — the 90% pins for b32 (~40-41k) and b128 (~42k) from the
preserved resume-40000 points — are run and both projections HELD
(40,250 within the band, 41,750 within 1%). Protocol note: the
mandated resume-from-preserved-resume-40000 path was BLOCKED — the
parent sidecars were drained with the stores (only the bare
resume-*.dshk were preserved), and the resume machinery fail-closes
on a short log (read_range: "log is shorter than the referenced
range") — so the recorded round's validated FRESH-RUN-THEN-EXTEND
pattern ran instead: fresh 0->43k/46k runs on gx10-a772 (the one
free GB10 that night — the m>16 bisect held 9b99, StreamK held d33b;
both arms SERIAL), driving the recorded round's c34bffb binary
(sha-verified copy, precheck-proven per arm), BYTE-GATED at 40k
fail-closed (data rows 0..40000 vs the committed b32x/b128x CSVs +
the regenerated resume-40000 shas == the preserved points), all four
pre-burn gates PASS (fingerprint + precheck + det-gate at each arm's
own config), rc=0 in 2h32m / 8h19m, X925-pinned single-threaded
under systemd-run --user. **T_90(B=32) = 40,250** (CE 0.520 at the
crossing; rise completes to 96.7% @43k, still descending — the ball
HOLDS ~130 through the rise, gamma ~0.106: at B=32 the per-step wd
decay cannot contract the ball and the rise stretches with it,
12,000 steps onset->90% ~ 4x the baseline's 3,000).
**T_90(B=128) = 41,750** (CE 0.345; the rise is baseline-class
3,750 steps — B=128's collapse is paid ENTIRELY in the onset burn,
5.07x examples to ignition; the ball CONTRACTS 165 -> 150 @46k,
gamma re-fining 0.110 -> 0.099, noise_rel 0.851; plateau 99.4% /
CE 0.037 — a HIGHER plateau than b32's: the batch optimum is a
SPEED optimum, not a quality optimum). Neither arm reaches the B=64
recipe's own post-transition ball (~100-116): the crossing is
gradient-quality-paced, not ball-gated. Artifacts:
grok-tern-{b32x,b128x}-t90.* + {b32x,b128x}-t90-wnorm-* +
t90-driver-a772.{sh,log} + t90-provenance.txt; continuation points
at every 1k steps 41k-43k / 41k-46k + both chronology sidecars
preserved hash-verified in results/checkpoints-{b32x,b128x}-t90/
(git-ignored; the parent-regeneration wrinkle stays closed past
40k); the full record is results/extensions-analysis.md's final
section. Node drained after hash-verified collection, linger
restored, leases released. Before this:
dashi #3 extensions round — **THE
PROJECTED IGNITIONS ARE MEASURED: the U-law holds on both arms, and
the recovery is branch-anchored**. The b32 extension (0->40k, fresh
run byte-gated at 25k against the committed record: data rows +
resume-25000 sha; the fresh-run-then-extend design validated as a
continuation protocol): the transition FIRES at 28,250 steps = 904k
examples (CE 1.8440, inside the 1.7-1.9 ignition band; 6% under the
projected 960k) — **the U-law's first predicted ignition CONFIRMED**;
the rise is per-step-stretched ~2x (89.3% peak @39,750, T_90 ~40k;
resume-40000 preserved). The b128 extension (0->40k on gx10-a772, a
fresh clone + build whose precheck + byte-gates prove it reproduces
the 9b99-recorded trajectory bit-identically then extends it — the
cross-host bit-class claim exercised at full scale): **B=128 DOES
transition — ignition at 38,000 steps = 4.864M examples** (8% past
the projected 4.5M; the "collapse" is a rate story, not a cliff;
65.2% @40k mid-climb, T_90 projects ~42k, resume-40000 preserved).
The pair pins two structural facts: **the ignition CE is
batch-invariant (b32 1.8440 vs b128 1.8439)** and **the ball at
ignition is monotone in B (~100/121/165, gamma riding 0.090/0.099/
0.110)** — the trigger is CE-thresholded, not ball-thresholded. The
recovery-basin bracket (wd 0.01 -> 0.1 restored at 15k and 20k over
the byte-gated parent regeneration — CSV + manifest + sha; two-seg
resume bit-identity gates PASS at both branch points): **the
recovery's ignition is BRANCH-ANCHORED** — offsets +11,250/+10,250/
+10,000 to the band and +14,500/+14,000/+13,250 to 90% across
restores at 15k/20k/25k whose plateau states differ 28% in ball size;
a weak second-order correction (earlier restores descend faster per
step, −2.29e-4 vs −2.12e-4) partially offsets their larger CE gaps;
both branches recover fully (99.27% @35k / 99.73% @40k, ball -> 111/
113, gamma -> 0.091/0.094). **T_onset(B) is now measured at all
three points: 28,250 — 12,000 — 38,000 (projections were within
6-8%); B=64 confirmed as the batch optimum.** Branch chronology
sidecars are now preserved alongside resume points (the
parent-regeneration wrinkle closed for future branches). Artifacts:
results/extensions-analysis.md + all arm/gate/wnorm records; nodes
drained after hash-verified collection, a772's isolated clone
deleted, linger restored, leases released. Before this: dashi #3 items 4+5 — **THE BATCH BRACKET
CLOSES THE NARROW-BASIN PICTURE ON THE BATCH AXIS, AND THE BRANCH
MACHINERY PROVES THE FAILED RUNG WAS PARKED, NOT LOST**. Item 4: the
f32 recipe's B=64 assumption re-checked with tern-b32/tern-b128 (one
variable each, det-gate-green, 25k steps, gx10-9b99 X925-pinned):
memorization is examples-anchored EXACTLY across the bracket
(128-152k examples in all arms), the wd-driven precursor is
examples-anchored only DOWN to B=32 (1.01× the baseline per example;
projected ignition ~960k examples = the baseline's own) and COLLAPSES
at B=128 (0.216× per example; 3.2M examples burned with no ignition,
projected ~4.5M) — T_steps(B) is U-shaped, **B=64 is the batch
OPTIMUM: the mechanism imposes a batch-size basin, no literature
steps- or examples-scaling holds, and item 3's narrow-basin verdict
extends to the batch axis**; wnorm grounds it (the latent ball at
fixed steps is monotone in B: 116/100/147, so B=128 needs ~10k more
steps of contraction toward the ~100-140 transition zone). Item 5:
the store's first arm-scale step-N branch — the wd-0.01 rung's 25k
point resumed with wd 0.1 restored — **RECOVERS: 50% at branch+9,000,
≥90% at branch+13,250, final 99.13%/CE 0.059**; the ball contracts
238.8→104.9, γ re-fines 0.147→0.091, the precursor resumes at
−1.76e-4 nats/step, and the transition fires exactly when CE re-enters
the 1.7-1.9 ignition band — **the wd-0.01 rung was a parked
meta-stable memorizer, not an exited basin** (the f32 90k-probe
negative stands: wd-0.01 alone never ignites, but re-engaging the
engine is sufficient). The parent was REGENERATED bit-identically on
the recording host (the branch needs the parent's sidecar, drained
after item 3) and BYTE-GATED (CSV data rows + resume-25000 sha vs the
preserved copy) before any branch ran; the two-segment bit-identity
gate PASS; the manifest carries the full DAG citation. The round also
found + fixed a latent branch-machinery bug (b744a49:
config_model_kind predates the tiny-ternary kind and refused every
ternary parent — regression-pinned at both tiers, battery green).
Artifacts: results/items45-analysis.md + all arm/wnorm/curv records;
node drained, continuation points preserved (checkpoints-batch-{b32,
b128}, checkpoints-wd001r). Before this: dashi #3 item 1 — **THE d=256 FULL-FORMAT
LOOP IS CLOSED: trit-dots + the Q8K seam through tempura's typed
serving path, oracle-gated end-to-end**. The arm: grok-long's exact
recipe at d=256/h4/l2/ff512 (one flag delta from rung-1; dataset hash
identical), 30k steps on gx10-a772 X925-pinned (the first arm running
rung-1's adopted pinning standard; 0.935 s/step steady, 7h48m,
Result=success), det-gate 2×300 PASS (1.196 s/step incl. init),
fingerprint 0x4558c3d239152736. It GROKS FASTER THAN d=128:
memorization 1,000 (vs 3,000), ≥90% transition 13,500 (vs 15,000),
peak val 99.97% @ 24,250. The oracle matrix (5663 probes, both
hosts): stage-1 arch parity 100% argmax (mean |Δlogit| 1.5e-4);
stage-2 through the FULL-FORMAT route (from_file_quantized → mmap-typed
TQ2_0 → mul_mat_q → Q8K activation quant → the trit-dot) 5658/5663
x86 / 5659/5663 a772-NEON, served correctness 97.83-97.88% (dashi's
own forward: 97.88%). **The seam attribution: the Q8K activation-quant
delta is ~0.0203 mean |Δlogit| — 99% of the full-format delta (the
fp16-scale seam is ~2e-4; the NEON-vs-scalar trit-dot arm is
BIT-EXACT end-to-end, pinned by TEMPURA_NO_NEON_IQ)** — the Q8K
activation quantization IS the format's numerical identity, and a
grokked d=256 model absorbs it at −0.05pp correctness. Cross-host
export determinism: the GGUF bytes are bit-identical x86-stable vs
aarch64-nightly (sha256 pinned). The d=128 typed-route panic pinned
at quantize.rs:223 (k%256!=0) — the negative gate. Artifacts:
grok-tern-d256-{f32,tq2_0}.gguf + the 6-arm oracle records + the
store digest; the 407MB store drained from the node after
hash-verification (29d1da5c…, resumable from the committed
resume-30000/step-30000 checkpoints). Before this: dashi #3 items
2+3 — **THE 15k TRANSITION-WINDOW
SCIENCE: the noise is a standing capacity mask** (wnorm/curv/inspect-grok-tern
harnesses; the ternary latent ball runs 1.7× f32's weight L2 while 0.75 of it
is invisible to the forward, the effective weight is 0.83× f32's at matched
steps, the precursor CE descends 4× faster, and BOTH plateaus ignite at CE
1.7–1.9 — the trigger is CE-thresholded, the noise changes the schedule not
the circuit); the wd/lr bracket at the new mark (wd 0.01/0 + lr 3e-4/3e-3,
4 arms on gx10-9b99, det-gate-green) — **ALL FOUR RUNGS FAIL to
transition ≤25k**: without wd 0.1 the latent ball explodes (2.5–6×) and
the absmean grid coarsens with it — **the noise AMPLIFIES the wd-driven
mechanism, it does not REPLACE it; wd 0.1 is load-bearing at the ternary's
own mark and the 90k-probe negative generalizes** (the early transition is
a narrow basin around wd 0.1, lr 1e-3). Before this: tinyternary
rungs 2-3, dashi #2 — **THE LOOP
IS CLOSED AT THIS SHAPE: trains → exports → serves → oracle-gated**.
Rung 1: the ternary TinyModel groks at 15,000 steps (2.8× earlier than
f32's 42,500), final val 99.9%; run on gx10-a772 aarch64, 5h58m, full
60k budget, the node bit-class-verified with x86 (fingerprint
0x4558c3d239152736 identical + the recorded grok-smoke replays
byte-identically). Rungs 2-3: the GGUF exporter (llama-arch SwiGLU +
TQ2_0, zero tempura changes) + the dashi-oracle — tempura's
forward_quantized serves the exported model with argmax agreement
5663/5663 = 100% at BOTH stages; two ggml-canonical constraints
recorded (TQ2_0 needs dims ≡ 0 mod 256 — the d=128 arm rides the
f32-dequant route, trit-dots open at d≥256; rope.dimension_count=0 is
tempura-legal, llama.cpp-illegal));
before that probe90k, dashi #1 — **THE 90k WD-0.01
IGNITION PROBE: NEGATIVE** — the drift never ignites; the wd bracket's
negative is FINAL at this recipe, no schedule search: val 22.83%/CE
7.22 @ 90k (peak 23.13% @ 88k), memorization 19,750, no S-curve (max
250-step val-acc jump 4.67 pts vs the 10-45-pt ignition jumps), no
collapse, an ASYMPTOTING memorizer-drift at the 1e-5 lr floor — NOT
the en-route signature; the bridge (#2) is the ladder's next move;
feat/arms10 — **THE B512 CROSSING + TINYMLM
RUNG 2**: the √8-lr arm's transition captured in full (ignition at
15,375 = 2,090 epochs = 2.9× B=64's mark; a three-stage S-curve with
a CONSOLIDATION phase 53-63% between ignition and the final climb
56→75→82.5%, ending at 80.7% / CE 0.83 at the 18,875-step timeout;
the 49-row prefix congruence vs round-4 BIT-EXACT) and the linear-8×
arm a recorded negative (no transition, unstable training — √8 is the
recipe); the wd bracket {0, 0.01, 0.1} COMPLETE with NO
stable-generalizing basin (wd 0.01 memorizes stably, drifts to val
20.6% at CE 8.67 — an overconfident memorizer vs wd01's calibrated
20.4%-at-2.20: bracket comparisons must carry the CE; the lr-halving
lever negative at 13.1%);
feat/store2 — **THE DSHK-v2 PORT + THE BRANCH
PRIMITIVE**: the grokking arms now write resume-grade v2 streams
(sidecar + dense + resume checkpoints through the train_with_capture
machinery, the recorded .bin fossils still loading behind a
magic-dispatch gate), resume is bit-identical through the real binary,
and THE FIRST STEP-N BRANCH EXPERIMENT ran at smoke scale — mod-13
TinyMLM, wd 0 → 0.1 at step 40, the continuation bit-identical to a
plain 80-step run while the branch shares the parent's byte-identical
prefix and diverges, its manifest citing the full parent DAG edge;
feat/fourier2 — THE TWO RECORDED FOURIER
FOLLOW-UPS: the bin-40 ablation (the ripple is FUNCTIONAL, the ±40/±41
lobes INDEPENDENT) and the l1.ffn SVD/rank trajectory (a DIFFUSE
transition: rank-stable equalizing weights, ~45-direction activation
change, answer modes + ripple visible in the FFN's own basis);
feat/rung1, the overnight science round on
fishtank — FOUR ARMS, all deadline-capped: **TinyMLM rung 1**: the
schedule arms BREAK the rung-0 chance ceiling — wd0 memorizes stably
(train 100% @ 16,250, val 15%, no transition), wd01 never memorizes
but climbs to val 20.4% through an unstable excursion regime then
COLLAPSES to uniform at step 30k (a recorded catastrophic un-learning
event, fossilized); **grokking round 5**: B=384 TRANSITIONED at
19,000 steps (1,938 epochs — the critical batch narrows to
(384, 512); the bending law's fourth point, local step-exponent 0.21)
and the B=512 √8-lr extension was TRUNCATED MID-S-CURVE at 15,500
steps (ignition RECORDED at ~15.3k, val 45→55% in one interval — the
round-4 17-19k extrapolation confirmed in flight; full 12k prefix
congruence bit-verified); **the FIRST CROSS-HOST FINGERPRINT data
point**: fishtank == laptop (0x4558c3d239152736), CONFIRMED by a
byte-identical cross-host grok-smoke replay — laptop↔fishtank
comparisons upgrade to BIT-CLASS; feat/fourier: THE FOURIER DECOMPOSITION ROUND — the
fossil stream resurrected a THIRD time (replay gate PASS, byte-identical) and
the readout decomposed through the transition: the plateau is a 6-bin Fourier
approximation whose best projection beats the model's argmax, the transition
is a global sharpening (k* jumps 7 → 35), and the ±40/±41 signature splits
into a fixed-position bump + a discrete k=40 ripple the transition removes;
feat/scaling: grokking round 4 — THE
BATCH-SCALING ARMS on fishtank: B=128/256 BOTH TRANSITION (epoch-driven to B=128, bending to 1.65× epochs at B=256) and the √8 lr-rescale
at B=512 REVIVES THE PRECURSOR but not the transition inside 12k
steps; host+arch provenance now in every run CSV header; feat/lrsched: LR SCHEDULES — the TinyMLM rung-1 prerequisite
landed: LrSchedule (Constant default bit-identical to the previous
fixed-lr semantics, cosine + halving arms with pinned op sequences),
scheduled resume bit-identical at every tier, backward-compat pinned by
pre/post-change trajectory-bit gates + the grok-smoke replay;
feat/tinymlm: SCALE-LADDER RUNG 0 — TinyMLM, the MatMul-free
architecture round (arXiv:2406.02528): MLGRU token mixer + ternary FFN +
BitNet QAT as gated kernels + model + `--model tinymlm` harness flag,
det-gate PASS, three recorded mod-97 arms (architecture trains;
constant-lr defeated by the code-flip landscape on the addition
position — the schedule is the rung-1 prerequisite); feat/store: THE
TRAJECTORY STORE'S FIRST COMPONENTS — DSHK v2 with bit-identical
fresh-process resume (headline gate PASS), the host-class fingerprint
canary, and driver-emitted BOM run manifests wired into a fail-closed
replay gate; feat/loop: THE FIRST INSPECTION ROUND — grok-long
regenerated BYTE-IDENTICAL from its config line (replay gate PASS) and
the transition dissected: NOT a carry-switch, the change concentrates in
l1.ffn; feat/verus2: Verus round 2 — the backward-pass shape algebra +
view_by_name closed unbounded, 139 proofs total; feat/grok2: grokking
round 2 — THE TRANSITION FIRED at 42.5k steps in the 60k-step arm;
feat/grok: the grokking pilot — first science experiment, two recorded
arms; feat/corpus: experiment-capture layer; feat/tla: DpStep TLA+
model, safety + liveness TLC-clean at N=2/3 with non-vacuity gates)

## Verified state

- **THE FIRST GPU TRAINING KERNEL (feat/gpu-kernels, dashi #4 rung 1,
  2026-12-29): the batched ternary accumulate on the GB10s' sm_121 GPU
  through the org's cuda-oxide fork — bit-exact vs the f32 CPU
  reference, measured on the cluster, DEFAULT-OFF behind the `cutile`
  feature.** Commit `adf2f78` on branch `feat/gpu-kernels` (pushed,
  not merged — the owner gates the flip). The design, the full gate
  results, and the rung-2 pre-declaration live on dashi #4 (design +
  9b99 + a772 comments).
  - **`dashi-kernels/src/cutile_ternary.rs`**: the `#[cutile::module]`
    kernel (`ternary_accumulate_batched<const K: i32>` — one program
    per output element, grid m·n, serial j-ascending product-form
    chain, scale applied once at the end) + the `CutileTernary` host
    dispatcher (the `CutileMxfp4Gemm` pattern: stream-wrapping struct,
    shape validation, `.generics([k])` const-generic launch). Codes as
    native `Tensor<i8>` (i8 is a first-class cutile `ElementType`).
  - **The exact-product argument** (why bit-exactness is FREE here and
    why generic GEMM is rung 3+): ternary products are exact → FMA
    fusion cannot change bits → the same chain of IEEE f32 adds in the
    same order as the CPU reference gives the same bits, REGARDLESS of
    the Tile compiler's contraction choices. Empirically confirmed at
    zero delta across 8 gate arms.
  - **`dashi-kernels/examples/ternary_gpu_probe.rs`** (required-
    features `cutile`): the gate battery — G1 bit-exact forward (class
    shapes @ 256 tokens + genericity shapes, realistic/stress draws),
    G2 launch determinism, G3 anti-vacuity + fault-injection control,
    G4 throughput + offload decomposition (the change-acceptance
    ruling: measured numbers land with the change), G5 cross-host
    output fingerprint (fnv1a64). The process exit code IS the gate.
  - **Measured (gx10-9b99 primary, gx10-a772 bit-class pair, same
    sha256-verified binary `9caa829b…`)**: G1/G2/G3 PASS on both
    nodes; G4: 21.80/21.54 ms GPU vs 117.75/117.71 ms CPU per
    step-class = 5.4×/5.5×; offload h2d 36.8μs / kernel_sync 2734.7μs
    / d2h 25.0μs; **G5 fingerprints IDENTICAL:
    0x9d8951b27a8bfb8e**. Cold-JIT compile+launch PASS on a772
    (second node to confirm the sm_121 JIT path).
  - **Host/seam facts recorded**: the GB10s' CUDA 13.5 at
    /usr/local/cuda-13.5; rustc 1.100.1; the fork tree on 9b99 ==
    laptop rev c47e0ce15 (Cargo-manifest sha c1500e60…), a772's tree
    DIVERGES (5c133ad4…) and was NOT used — binary-copy validation
    (the c34bffb protocol) is the pattern; the laptop cannot build the
    cutile feature (no CUDA toolkit — cuda-bindings fail-closes at
    build time; the GB10s are the build hosts for GPU-feature code).
    Honest seams: device denormal handling (FTZ) is the one input
    class where GPU/CPU could diverge — the training-class
    activations are denormal-free by construction and no gate arm
    materialized a delta; a denormal-carrying input would be a
    recorded gate failure, never a silent one.
  - **Rung 2 (pre-declared on #4, not started)**: the transpose
    (backward — FD-gated per dashi law) + STE outer product +
    ternarize (the absmean single-thread serial chain + parallel
    per-element codes), the batched step-level bridge (codes quantized
    ONCE per step — the 64× re-quantization waste dies), tile/vector
    loads for the memory-bound 5.4× (order-preserving → bit-exactness
    survives), the offload switch in the training loop behind the same
    gate.
- **THE 15k TRANSITION-WINDOW SCIENCE (2026-12-26, dashi #3 item 2):
  the absmean quantization noise is a STANDING CAPACITY MASK — the
  one-variable read sharpened with numbers.** Three laptop-safe
  harnesses over the committed stores (ternary v3 + f32 fossil), every
  output a pure function of the recorded artifacts, determinism
  unit-gated (232 → 240 tests green, Verus 161/161 drift-clean):
  - **`wnorm`** (dashi-exp/src/wnorm.rs): per-tensor latent/quantized/
    noise L2 trajectories + absmean scale + code fractions + the
    noise-vs-wd-step ratio; loads both stream formats; the ternarize
    kernel reused so `noise = w − Q(w)` IS the forward's own
    quantization error. **`curv`** (curv.rs): val-acc/CE
    finite-difference dynamics with transition-anchored cross-arm
    joins. **`inspect --plan grok-tern`**: the ternary-window carry/
    layer/attention/offset plan (InspectPlan::grok_tern; sentinel_steps
    promoted to a plan field — grok-long's plan byte-unchanged).
  - **WHERE divergence begins: in the plateau, not the window.** The
    ternary precursor CE descends −2.23e-4 nats/step vs f32's −5.6e-5
    (**4.0× steeper**); memorization is delayed (3k vs 1.75k) AND
    CAPPED (train-loss floor 0.036–0.098 vs 0.009–0.011 — the grid
    cannot fully memorize); latent-L2 growth diverges from the first
    checkpoints (+58% vs +30% by step 3k; 1.7× f32 by 12.5k).
    **Both plateaus ignite at CE ≈ 1.7–1.9 nats** — the transition is
    precursor-thresholded; the noise changes the SCHEDULE (2.8×
    earlier), not the trigger.
  - **The mechanism numbers**: standing noise = **0.75 of the latent
    L2** at the transition (36% of codes zero); effective weight
    q_l2 ≈ 48–50 = **0.83× the f32 weight at matched steps** (the
    noise ball absorbs the difference); **noise/(one wd step) ≈ 7,400×**
    — not a decay term but a standing mask (wd's cumulative plateau
    shrinkage 1−e^−1.25 ≈ 71%, same order, different mechanism);
    post-transition consolidation shrinks the latent ball 101 → 85
    (zero-frac → 0.387 by 60k).
  - **The transition SHAPE differs**: ternary = smooth single S (peak
    |d2| 0.142 @14k, +13.5 pts max interval, 2,250 steps
    ignition→90%); f32 = violent three-stage (peak |d2| 0.368 @39.75k,
    +25.9 pts in one interval, train-loss spike 0.56 with val crater
    41.6% mid-transition, 5,000 steps ignition→90%). Window CE slopes
    nearly equal (−3.0e-4 vs −2.6e-4).
  - **PRESERVED across arms**: l1.ffn leads both (57–59% share vs
    f32's 79% — same site, broader support); not a carry switch in
    either; the same ±19/±39/±40 plateau offset family (the f32
    Fourier signature) in both plateaus.
  - **The SVD cross-check (`svd --plan grok-tern`, +1 pinned-plan
    test)**: the activation-side transition is the same DIFFUSE
    ~50-direction class with the k=24/40 mode family in both FFN
    bases — but the WEIGHT GEOMETRY is fundamentally different:
    f32's l1.w_down EQUALIZES (σ₂/σ₁ 0.80→0.99, ||w||_F ≈ 17); the
    ternary latent l1.w_down is RANK-1-DOMINATED (σ₁ 59.8 vs
    ||w||_F 65.0 at 12.5k — 92% of the energy in ONE direction,
    σ₂/σ₁ 0.08–0.11 flat, σ₁ GROWING through the plateau; RMS 0.25
    vs absmean scale 0.11 — the heavy-tail grid signature). The
    behavioral invariance rides on a transformed substrate.
  - **Verdict (results/tern-transition-analysis.md)**: the
    implicit-regularizer read SUPPORTED and sharpened — standing
    capacity mask, capped memorization, 4× precursor, CE-thresholded
    ignition, same circuit target. Predicts the wd rungs should NOT
    abolish the early transition; lr should scale the precursor.
  - **The wd/lr bracket (item 3) COMPLETE on gx10-9b99** (9b99 = the
    4th bit-class fingerprint point 0x4558c3d239152736 + grok-smoke
    replay byte-identical): 4 arms × 25k steps, each det-gated 2×300
    PASS bit-identical at its own arm config before running
    (fail-closed abort), single-threaded, Nice=15, MemoryMax=4G,
    per-arm 3h deadline (none truncated; every arm rc=0 in ~2h29m).
    **NONE of the four rungs transitioned ≤25k** — wd 0.01 (val 42.7%,
    CE 4.03), wd 0 (42.5%, 4.83), lr 3e-4 (41.9%, 4.15), lr 3e-3
    (41.1%, **8.29 — the overconfident-memorizer class, the TinyMLM
    90k-probe signature at 8.67**). The baseline's hallmark precursor
    descent (−2.23e-4 nats/step) is ABSENT in every rung (flat or
    rising CE). The wnorm cross-check on the arms' stores shows WHY:
    without wd 0.1 the latent ball grows UNBOUNDED (248/296/607 vs the
    baseline's 99.6 — lr 3e-3 outpaces the decay 6×) and the absmean
    grid coarsens with it (γ 0.090 → 0.171 → 0.424); the effective
    weight doubles at the wd rungs (97–111 vs 49.5). The lr-3e-4 rung
    is the clean control: effective weight MATCHES the baseline (48.0
    vs 49.5) — it fails on RATE (wd pressure = lr·wd, 3.3× slower), a
    bounded negative (resume-25000 points preserved). **The final
    sharpening of the one-variable read: the quantization noise
    AMPLIFIES the wd-driven grokking mechanism (2.8× earlier), it does
    not REPLACE it — wd 0.1 is load-bearing at the ternary's own
    transition point; the 90k-probe negative GENERALIZES to the new
    mark (no wd schedule search needed here either). The transition is
    a narrow-basin phenomenon around (wd 0.1, lr 1e-3): ±10× wd or ±3×
    lr both break it in-window.** results/bracket-analysis.md is the
    full record; artifacts results/grok-tern-{wd001,wd0,lr3e4,lr3e3}.*
    + detgate-tern-*.txt + bracket-driver.{sh,log} +
    bracket-*-wnorm-*.csv; the node stores deleted (disk-tight host),
    continuation points at results/checkpoints-bracket-*/resume-25000.dshk.
- **TINY-TERNARY (feat/tinyternary, 2026-12-25, dashi #2 rung 1): THE
  TERNARY ±1/0 LINEARS LANDED IN TINYMODEL — BitNet b1.58 QAT behind a
  config gate, the f32 default bit-identical.** The owner-GO'd fallback
  loop's first rung (dashi trains a ternary transformer, tempura serves
  it). Commit `978601d`.
  - **The config gate**: `TinyConfig.ternary` (default `false` — the
    pre-flag model EXACTLY: same manifest order/names/inits, same init
    draw stream, same forward/backward op sequence; the pinned f32
    smoke bits, the recorded-CSV replay gates, the f32 det-gate and the
    f32 resume gates all pass unchanged post-edit). `true` switches the
    SEVEN per-layer projections (wq/wk/wv/wo/w_gate/w_up/w_down) to QAT
    latents — absmean-quantized per-forward through the EXISTING
    `dashi-kernels/ternary` kernels (QuantW moved to tiny.rs as the
    single definition, tinymlm now imports it), codes cached into the
    backward (never re-quantized), STE weight grads as outer products
    against the inputs the accumulates consumed. Embedding + block
    norms + lm_head stay f32 (the b1.58 paper's split).
  - **Sub-norm placement = BitNet b1.58 2B4T's** (deliberately NOT
    TinyMLM's per-projection gains): a learned `attn_sub_norm` [d] on
    the attention output before wo, a learned `ffn_sub_norm` [f] on the
    FFN intermediate before w_down — exactly the placement tempura's
    validated `forward_bitnet_decode` reads (verified read-only: asn
    pre-o_proj, fsn pre-down_proj, llama tensor names). The ternary
    manifest INSERTS the two gains adjacent to their projections — a
    new model identity; param_count = f32 + n_layers·(d+f).
  - **DSHK v3** (checkpoint.rs): the config carries an 8th u64
    (`ternary`, 0/1 — corrupted values fail closed); v1/v2 decode to
    the f32 path (every pre-flag file on disk, asserted by a hand-built
    v2-body fixture test); `to_bytes` writes v3; the byte-identity
    gates regenerate fresh arms on both sides; `resume-child` needed
    ZERO changes (it rebuilds from the checkpoint's own config — the
    v3 slot is what lets the child rebuild the ternary manifest).
  - **GATES (all PASS)**: 228 workspace tests (was 201). Ternary model
    gates: manifest/param-count, forward/backward determinism, loss+grad
    bit-stability across calls, gradient magnitudes across param types
    (incl. both sub-norm gains), **end-to-end FD over 12 NON-latent
    probes** (the STE is a surrogate, not the derivative — latents are
    pinned by the kernel adjoint gates + the training smoke; TinyMLM
    precedent), QAT training smoke (loss drops through the bottleneck),
    per-step bit-determinism across runs, capture-entry bit-identity,
    from_params round-trip (+ the f32 manifest refusing a ternary
    vector), anti-vacuity (ternary trajectory ≠ f32 at step 0). The
    **fresh-process resume gate's TERNARY ARM** (tests/resume_gate.rs,
    parametrized over the config): 0→2N vs 0→N + child resume → 2N —
    per-step losses, sidecar bytes, dense + resume checkpoint bytes,
    manifests, reloaded-model forward outputs all bit-identical. The
    harness gates: `--model tiny-ternary` one_line carries
    `model=tiny-ternary` (default line unchanged), build_model/
    build_model_from arms, the small-task ternary run learns + is
    bit-deterministic through the REAL harness. **Binary det-gate PASS**
    at the ternary smoke config AND at the real arm shape (mod-97, B=64,
    d128/h4/l2/ff512, wd 0.1): 2×100 steps bit-identical, **0.714
    s/step laptop-side** (f32 ≈ 0.25 — per-forward quantization ×64
    forwards/step; the known TinyMLM honest-gap class, batching is a
    follow-up). Verus 161/161, drift clean. Kani: no new harnesses (the
    ternary kernels' 5 staged harnesses already cover the weight path;
    the model wiring is the unit/proptest tier, same as TinyMLM's).
  - **FORMAT FINDINGS recorded on dashi #2** (read-only tempura): the
    export rung's default route is llama-arch SwiGLU + TQ2_0 typed
    weights through tempura's validated `forward_quantized` (zero
    tempura changes; TQ2_0 = 2.06 bpw, 256-elem blocks + fp16 scale,
    all arm-shape tensors divide evenly); `forward_bitnet_decode` is
    the relu²/TL2 path and would need a dashi-side activation change —
    recorded as the alternate. Two measured-seam obligations for the
    oracle gate: fp16 per-block scale rounding vs dashi's f32 per-tensor
    absmean, and serving-side activation quantization.
  - **THE RUN (2026-12-25/26, gx10-a772 aarch64, 5h58m04s, full 60k
    budget)**: `--model tiny-ternary --wd 0.1 --steps 60000` — grok-long's
    exact recipe, ONE variable. **GROKKED**: memorization at 3,000 (val
    40.9% there — the ternary bottleneck DELAYS lock-in ~1.5-2× vs f32's
    1,750); val parked 42-55% from 3k with the monotone precursor decline
    (4.64 → 1.97 nats by 12k), then the S-curve: 60.7% @ 12.75k → 82.0%
    @ 14k → 89.1% @ 14.75k → **91.9% @ 15,000 (the ≥90% mark)** → 96.9%
    @ 16k → 99.4% @ 20k; final train 100% / **val 99.9% / CE 0.017**.
    **2.8× EARLIER than the f32 baseline's 42,500** — same abrupt-late-
    generalization class as grok-long (the STRICT analyzer signature
    fires in neither; the substance is bit-replayable fact). The
    one-variable read: the absmean quantization noise acts as an implicit
    regularizer — accelerates generalization, retards memorization. The
    first architecture-round variant to grok at the recorded f32 recipe
    (TinyMLM never left the plateau).
  - **HOST CLASS — a772 is BIT-CLASS with x86**: fingerprint
    `0x4558c3d239152736` IDENTICAL to laptop/fishtank (third data point,
    first aarch64), and EMPIRICALLY: a772 regenerates the recorded x86
    grok-smoke byte-identically (results/grok-smoke-a772-replay.*). a772
    ↔ x86 comparisons upgrade to BIT-CLASS. Run configuration:
    single-threaded (the protocol pins it — dashi's training loop has no
    multi-thread path; every recorded arm matches), unpinned cores (the
    2×300 arm-config det-gate PASSED bit-identical unpinned —
    results/grok-detgate-tern.txt; a pinned-X925 probe measured
    identical wall time; core-class mixing is a timing hazard only for
    this binary — single-core-class pinning adopted as the standard for
    FUTURE arms), Nice=15, MemoryMax=4G, linger enabled for the
    transient service (restored after). **0.294 s/step raw / 0.357
    effective incl. evals** (aarch64 NEON handles the i8-code accumulate
    BETTER than the laptop's x86 at 0.714 — x86's auto-vec was the
    outlier).
  - **Artifacts**: results/grok-grok-tern.{csv,log,manifest} +
    grok-tern.stdout.log (committed, `193b914`); the full v2 store (133
    files, 331 MB: dense every 500, resume every 5k, the append-only
    sidecar — every 5k boundary a resume/branch point) at
    results/checkpoints-grok-tern/run-2416795373/ (git-ignored,
    hash-verified against the node before the node copy was drained);
    the transition window (12.5k-16k, every 500) is the fossil record
    for the inspection/Fourier/SVD harnesses.
  - **RUNGS 2-3 (2026-12-26, laptop, commit `0c6f0a6`): THE GGUF EXPORT
    + THE SERVING ORACLE — tempura serves the trained ternary model,
    argmax-identical, at both stages. ZERO tempura-side changes.**
    - **The exporter** (`dashi-exp export`, gguf_export.rs): a trained
      ternary checkpoint → llama-arch GGUF v3. Hand-rolled writer (a
      minimal-reader round-trip test gates the byte layout — the
      checkpoint.rs discipline), f32→f16 RNE (vector-pinned), the
      TQ2_0 packer in the ggml stride geometry (self-inverse-gated +
      pinned against tempura's decoder). arch=llama (tempura forces
      relu² for bitnet-named arches; llama defaults to the SiluGate
      this model trained with); `rope.dimension_count=0` (no
      positional encoding → identity RoPE); the 7 ternary projections
      as TQ2_0 with ALL block scales = f16(the per-tensor absmean) —
      the trained effective weight up to one fp16 rounding, never
      re-quantized; the b1.58 sub-norms under their llama.cpp names.
      Flavors: f32 (dequantized — the stage-1 arch-parity file) and
      tq2_0 (the 247 KB stage-2 artifact,
      results/grok-tern-{f32,tq2_0}.gguf, committed).
    - **The oracle** (`dashi-oracle` bin, feature `serve-oracle` →
      optional tempura-engine dep — required-features keeps the
      default battery light at 232 tests): same 5663 val probes
      through dashi's forward (from the DSHK checkpoint) and tempura's
      forward_quantized (from the GGUF), teacher-forced CE + argmax
      agreement (the org's ppl-over-token-agreement rule — never
      free-generation argmax).
    - **STAGE 1 (f32 flavor, quantized route): PASS** — mean |Δlogit|
      1.3e-4, max 2.7e-3 (pure kernel-reduction noise), ΔCE +1e-6,
      **argmax agreement 5663/5663 = 100%**, both sides 99.91%
      correct. The architecture mapping is EXACT (RoPE-0, sub-norm
      placement, SwiGLU, names/dims). results/stage1-oracle.txt.
    - **STAGE 2 (tq2_0 flavor, f32-dequant route): PASS** — mean
      |Δlogit| 3.4e-4, max 6.6e-3, ΔCE +3e-6, **argmax agreement
      5663/5663 = 100%**. The packing validated against tempura's
      C-vector-gated decoder; the fp16-scale seam = stage2 − stage1 ≈
      2.6× the stage-1 noise. results/stage2-oracle.txt. The served
      TQ2_0 model is behaviorally identical to the trained model.
    - **TWO ggml-canonical constraints FOUND by the oracle** (the
      stage-2 oracle did its job — the pre-warm spec's gap): (1) TQ2_0
      requires reduction dims ≡ 0 mod 256 (weight blocks AND the Q8K
      activation quant) — d=128 is below the format's grain; the arm
      rides tempura's f32-dequant loader route (the corrected
      C-vector-gated decoder → f32 tensors → f32 matmuls) and the
      trit-dot/Q8K path opens at d≥256 (the recorded follow-up:
      a d=256 training arm completes the full-format loop).
      llama.cpp's loader confirms: "128 elements per row, not a
      multiple of block size (256)". (2) `rope.dimension_count=0` is
      tempura-legal but llama.cpp-ILLEGAL (n_rot==head_dim enforced).
      **The llama.cpp anchor** (pinned checkout 418f905a on fishtank, a
      genuine light slot — load 0.08, niced, ~seconds): both files
      PARSE fully through its reader (metadata + all 25 tensors,
      TQ2_0 type-35 recognized) — the format is ggml-canonical — but
      llama.cpp cannot behaviorally serve this model class (the
      no-rope arch). tempura is the loop's serving target; its
      validated path is the behavioral oracle.
    - **Exit criterion: CLOSED at this shape** — trains (rung 1) →
      exports → serves → externally-oracle-gated (tempura's
      independent implementation). Follow-ups recorded on #2: the
      d=256 arm (full TQ2_0 trit-dots), the science at the 15k
      transition window, the branch machinery on the ternary stream.
- **LR SCHEDULES (feat/lrsched, 2026-12-22): the TinyMLM rung-1
  prerequisite LANDED — dashi's AdamW is scheduled, backward-compatible
  bit for bit.**
  - **`dashi-opt/src/schedule.rs` — `LrSchedule`**: a PURE
    `lr(&self, step_count: u64) -> f32` (t = applied steps, 1-based, the
    same post-increment counter bias correction reads):
    - `Constant(f32)` — the previous fixed-lr semantics VERBATIM (the
      stored f32 returned with no arithmetic op; pinned bit-for-bit, see
      backward compat below);
    - `Cosine { lr0, lr_min, warmup_steps, total_steps }` — linear warmup
      from 0 (`lr0 * (t/warmup)`), cosine decay
      `lr_min + 0.5·(lr0−lr_min)·(1+cos(π·progress))`,
      `progress = (t−warmup)/(total−warmup)`; `t >= total_steps` clamps
      to `lr_min` EXACTLY (the branch returns the field — bit-pinned
      host-independently, NOT relying on `cos(PI_f32)` rounding to −1);
      with `warmup == 0` decay starts at the first step (no full-lr0
      step); `t == warmup_steps` is the first full-lr0 step;
    - `Halving { lr0, lr_min, halve_every }` — `lr0 · 2^−(t/halve_every)`
      floored at `lr_min`; the factor is the EXACT power of two by
      bit-pattern exponent arithmetic (`from_bits((127−k)<<23)` = 2^−k
      for k < 127, hard 0 beyond — no libm, bit-portable, the subnormal
      tail deliberately skipped; nonzero lr_min prevents the
      denormal/zero-drift class; `halve_every == 0` is the never-halving
      identity, never a division).
    Every arm's op sequence is pinned in the source doc (the
    reduction-order discipline); the only transcendental is `f32::cos`,
    the same host-class-fingerprint-canary class as AdamW's existing
    `powf` bias correction.
  - **AdamW integration**: `step` consumes `schedule.lr(step_count)` ONCE
    per step; `with_schedule` constructor + `from_state_with_schedule`
    resume; the `lr` field stays (peak/constant, informational). The
    schedule is a HYPERPARAMETER, never state: `step_count` fully
    determines the schedule point, so a resumed process recomputes the
    same lr at the same step.
  - **dashi-model**: `TrainParams.schedule: Option<LrSchedule>` — `None`
    = the previous semantics exactly; `Some` = the manifest's train line
    APPENDS `lr_schedule=...` (`schedule_line`/`parse_schedule_line`
    shared by the resume CLI — one writer, one reader). `resume-child`
    takes an optional 13th schedule argument (absent = constant, the
    existing gates' invocations untouched).
  - **dashi-exp**: `--lr-schedule constant|cosine|halving`, `--lr-min`,
    `--warmup`, `--halve-every` (cosine's horizon = the run's steps);
    `one_line()` grows fields ONLY for non-default schedules (the
    model-flag trick — recorded CSVs' config comments and manifests keep
    matching, unit-gated).
  - **THE RESUME-WITH-SCHEDULE GATE (all PASS)**: optimizer-tier
    (state → `from_state_with_schedule` → continue == uninterrupted, for
    cosine AND halving, `to_bits` per param + step counter; plus an
    anti-vacuity gate — a WRONG schedule at resume diverges), in-process
    (scheduled 0→20 + resume→40 == 0→40: per-step losses, per-position
    bits, sidecar bytes, dense + resume-grade checkpoint bytes), and
    FRESH-PROCESS (the resume-child arm, mid-curve resume point, incl.
    the seam manifest carrying the same schedule line and the reloaded
    models' forward outputs bit-identical).
  - **BACKWARD COMPAT (the load-bearing constraint) — CONFIRMED THREE
    WAYS**: (1) trajectory-BIT pins recorded BEFORE the change
    (clean-tree runs of the dashi-model smoke and dashi-exp small-task:
    first/final loss bits, now permanent gates — both pass post-change);
    (2) the grok-smoke replay: the recorded 200-step default-config CSV
    regenerated byte-identically; (3) every existing gate untouched and
    green (the default manifest line, default one_line, det-gate
    semantics). Structural argument: for `Constant`, `schedule.lr(t)` is
    the stored f32 with zero ops between field and update.
  - **Verification**: Verus `schedule.rs` (+22 proofs, 161 total, all
    verified): the dispatch structure for ALL step counts — clamp returns
    lr_min past total, warmup boundary is the first decay step with
    numerator 0, rational progress ∈ [0,1) and MONOTONE NON-DECREASING
    (cross-multiplied), halving exponent division bounds + monotonicity,
    the exact-factor bit identity and its monotonicity; drift detection
    extended (enum-aware field check for LrSchedule + the modeled fn
    names). HONEST GAPS (documented in-module): float monotonicity of the
    cosine VALUE (needs cos-on-[0,π] + IEEE reasoning — unit-pinned
    instead) and NaN-freedom (a config property — Kani/proptest tier).
    4 staged Kani harnesses (cosine at symbolic step, halving floor,
    exact factor bits, enum dispatch — integer-dominated by design; NOT
    run, laptop ban; fishtank next window, count now 22 staged).
  - **Binary-level gates**: the scheduled det-gate
    (`--lr-schedule cosine --warmup 8 --lr-min 1e-5`, 2×20 steps of the
    default d128 config, capped MemoryMax=2G + niced under a heavily
    loaded box): PASS — 20 step losses + 2 eval records bit-identical,
    CSV equal. The default-config det-gate was not re-run at the
    recorded 2×500 shape (the box was running a sibling 60k-step
    grok-long replay the whole session; per-step cost degraded ~15x) —
    its guarantee is covered by the unit determinism gates + the
    byte-identical grok-smoke replay above; the fishtank first-arm
    protocol re-runs det-gate at the arm config before any long run.
  - Article: docs/content/docs/optimization/adamw.md gained the
    Schedules section.
  - **This UNBLOCKS the recorded TinyMLM follow-up**: the first real arm
    (fishtank, lr 4e-3 cosine + wd sweep {0, 0.01, 0.1} + 30-60k steps vs
    TinyModel at matched shape) is now runnable as-configured
    (`--lr-schedule cosine --warmup N --lr-min F`); the S-curve
    lr→0 loss-drop observation the paper reports is now reachable.
- **Verus layer** (feat/verus 2026-12-22; **round 2 = feat/verus2**):
  `verus-verified/` — the unbounded deductive tier, mirroring tempura's
  discipline (standalone crate, own rust-toolchain 1.96.0, NOT a
  workspace member). 7 modules, **161 proof obligations, all verified**
  (`scripts/run-verus.sh`, ~15 s on the laptop, capped under systemd-run
  MemoryMax=16G — VERUS IS LAPTOP-LEGAL, the Kani/cbmc ban does not
  apply; round 1 = 76, round 2 adds 63, round 3 (feat/lrsched) adds 22,
  zero round-1 specs weakened):
  - `splitmix64.rs` (41 proofs): `next_u64` totality/determinism (the
    spec IS the golden-gamma add + mix); `doc_rank < world` for every
    world ≥ 1 + the world==1 case; THE PARTITION PROPERTY (shard
    membership pins the rank — exactly one owner per doc); and the
    STRETCH CLOSED: **mix is a BIJECTION on u64** — each stage inverted
    explicitly (xor-shift inverses via bit_vector, multiply inverses via
    the precomputed modular inverses 0x96DE1B173F119089 /
    0x319642B2D24D8EC3 + nonlinear_arith), round-trip proven BOTH
    directions, injectivity/surjectivity as corollaries.
  - `batcher.rs` (10): `window_start < m` for EVERY u64 call index
    (Kani stops at i<32 — now unbounded); the `wrapping_mul` in the wrap
    provably never wraps under the 2^32-token corpus bound (the exact
    Rust expression equals the mathematical modular form); batch_at
    slice bounds + input/target alignment for every index; epoch
    periodicity (needed vstd's fundamental div/mod lemma — Verus's `%`
    encoding does not know mod-of-mod or (x+m)%m==x%m on its own).
  - `adamw.rs` (10): well_formed preserved across `step` for every
    param_count (induction over the element loop), step_count +1 per
    accepted step composing to +n, element-loop indices in bounds, shape
    mismatch leaves the state bit-identical. The float update is OPAQUE
    (arbitrary() writes, buffers as Seq<u32> bit patterns) — proptest
    tier. Honest note: the source's `step_count += 1` panics at
    u64::MAX in debug; proofs carry step_count < MAX.
  - `param_store.rs` (15): from_specs manifest bounds by induction
    (offset + len ≤ total for every entry), manifest len == spec count,
    data len == sum of lens, last entry ends exactly at data.len(),
    CONTIGUITY for every spec list (the source test's property,
    promoted to a theorem), view_at/view_mut_at bounds for every
    manifest index. The manifest is modeled as Seq::new over a
    recursive `entry_at` accessor (NOT push/add — the sequence axioms
    fight back; the Seq::new form needs no axiom chaining).
  - **`backward_shapes.rs` (50, round 2 — round 1's recorded gap
    CLOSED)**: the backward-pass SHAPE ALGEBRA for every dashi-kernels
    kernel, FOR ALL SHAPES (not Kani's fixed instances): bounds of
    every index expression in forward+backward (matmul a/b/out/d_a/d_b,
    linear, embedding's scatter `ids[t]*d+e < vocab*d` given
    `ids[t] < vocab` incl. the u32-cast note, rmsnorm, softmax_ce,
    silu_glu); COVERAGE (the row-major map (i,l) ↦ i*k+l is SURJECTIVE
    onto the extent — every adjoint element written, div/mod
    witnesses); INJECTIVITY (no cell written twice — via
    lemma_fundamental_div_mod_converse_div); the extents-determined
    theorems (d_a takes a's [m,k], d_b b's [k,n], d_x the input width,
    d_table vocab*d, dq/dk/dv the [t,d]); and the ATTENTION strided
    core: `attention_extent` models assert_extent, one row-bound lemma
    powers every access, causal j ≤ i < t keeps probs/dp/ds in t slots,
    single-head extent == t*d, multi-head composition (every head's
    extent fits the flat t·H·hd buffer + per-row disjoint slices).
    Lesson recorded in-module: var×var inequalities need explicit
    `by (nonlinear_arith)` asserts (NOT closed by default arithmetic),
    and mul commutativity must be fed to div_mod lemmas whose
    preconditions spell b*c vs the goal's c*b.
  - **`view_by_name.rs` (13, round 2 — the second recorded gap
    CLOSED)**: the name-lookup INDEX arithmetic for ALL manifests
    (Kani's mirror is a fixed 3-entry manifest): present ⇒ index_of
    in-bounds + carries the key + FIRST match (position() semantics);
    keys_distinct (from_specs's duplicate-name assert, modeled) ⇒ the
    returned index is the UNIQUE match; absent ⇒ exactly -1 (the panic
    arm never a stale index); the view_by_name == view_at composition
    in bounds + same bytes; offset_of strictly inside the flat vector
    (needs from_specs's len>0 assert — carried as a documented
    precondition). HONEST GAP: string CONTENT reasoning stays abstract
    (names → ghost keys; the name↔key correspondence is the tier
    boundary, Kani-tested where it bites).
  - DRIFT DETECTION in `scripts/run-verus.sh` (tempura's contract):
    two-directional struct-field check (model field missing from source
    = drift; source INTEGER field missing from model = drift — floats/
    strings/references exempt by tier, documented abstractions on an
    EXPLICIT allowlist: ParamEntry.shape today) + load-bearing
    function-name check (round 2 adds ALL modeled kernels + the lookup
    path + the Linear/NamedStore struct pairs; the Kani-harness INFO
    scan now covers dashi-kernels); FAILS the run before verification
    on any drift (demonstrated round 2: an injected model field AND an
    injected source integer field both → exit 1 naming the struct).
  - Article: docs/content/docs/verification/verus.md (weight 30,
    round-2 sections added).
- **dashi-kernel-api**: `Optimizer`, `GradientCombine`, `TrainableLayer`,
  `VerifiedOptimizer` contracts (traits only, zero impls — the tempura
  kernel-api discipline).
- **dashi-kernels**: f32 matmul + RMSNorm, forward + hand-written backward,
  fixed loop orders (the order-faithful spec). Gates: identity/known-product
  unit tests; FD proptests (f64 central differences validate the FORMULA at
  1e-6, the f32 kernel sits in the f32 band vs the f64 analytic gradient).
- **dashi-kernels blocks** (feat/blocks, 2026-12-21): `Linear`
  (`TrainableLayer`, free `linear_forward`/`linear_backward` kernels; the
  trait methods return `KernelError::Shape`, the free kernels assert;
  `linear_forward` pinned bit-exact against matmul's b-as-column),
  `RmsNormBlock` (trait wrapper over the rmsnorm free kernels, bit-exact
  vs them, FD proptest through the trait), token `embedding` (scatter-add
  backward with ascending-position accumulation as the spec — the order is
  observable in f32 when positions share a token, unit-pinned with the
  1e20/−1e20/1.0 triple), SiLU-GLU (σ and silu each defined ONCE, shared
  by forward and backward), and softmax cross-entropy (stable, forward and
  backward share the same m/s op sequence). Every backward carries the
  two-sided FD proptest; 4 new staged Kani harnesses (embedding bwd
  T=4/vocab=8/d=3, softmax_ce bwd n=8, silu_glu bwd n=8, linear bwd
  m=3/k=4). `dashi-kernel-api` re-added as a real dependency.
- **dashi-opt**: AdamW — bias correction, decoupled weight decay, ascending
  element loop. Gates: first-step bias-correction identity, bit-determinism
  across repeated runs (to_bits), shape errors not panics.
- **dashi-data**: SplitMix64 (known-vector pinned) + hash-based doc-rank
  sharding. Gates: partition for every world layout × seed, corpus-order
  preservation, world=1 owns everything.
- **dashi-data corpus** (feat/corpus, 2026-12-21): `TokenCorpus` (docs
  concatenated in document order around a fixed separator token into ONE
  flat stream — the separator is a real trained token, part of the
  experiment's identity) + `CorpusBatcher`: sliding windows of `seq_len+1`
  tokens (input = window[..seq_len], targets = window[1..], overlapping by
  seq_len−1 — position t predicts targets[t]; `Batch::tokens()` rebuilds the
  full window the model consumes). Batch `i` is a PURE FUNCTION of
  (corpus, seq_len, stride, i): start = `((i % m) · (stride % m)) % m` over
  m = corpus_len − seq_len windows per epoch — `next()` is just
  "increment + delegate to batch_at", so a run replays from the recorded
  index alone. Errors (empty corpus / seq_len 0 / stride 0 / corpus shorter
  than one window) are `Result`s at the API boundary, never panics. Gates:
  purity in the index, input/target alignment, epoch wrap, stride schedule,
  error paths. 1 staged Kani harness (symbolic call index over fixed small
  dims, integer-only: no-OOB through the wrap + structural alignment
  invariants) — written, NOT run (laptop Kani ban).
- **dashi-train**: `dp_step` (combine → optimize) + `RingCombine` bridging
  tp-ring. Gate (in-process MemWorld, worlds 2 and 3): every rank's combined
  grads BIT-EQUAL to `ring_reference`; params bit-identical across ranks;
  params bit-equal to a local AdamW run on the reference gradients.
- **dashi-model** (feat/model, 2026-12-21): the first end-to-end model.
  `ParamStore` — ALL parameters in one flat `Vec<f32>` behind an ordered
  named manifest; init is a pure function of (specs, seed): manifest order,
  storage order, uniform ±1/√fan_in from one SplitMix64 stream (fan_in
  documented per weight type: linear weights use their input width, RMSNorm
  gains use 1, the embedding uses the GPT-2 0.02 constant). `TinyModel` —
  pre-norm decoder-only LM over the gated kernels (attention/linear/
  rmsnorm/silu-glu/softmax-ce — zero new kernel math), with the
  order-faithful composition choices FIXED and documented: residual add
  `resid + block_out` (residual first), residual split `d_out + d_sublayer`
  (residual path first), q/k/v → `(d_q+d_k)+d_v`, gate before up, per-
  position gradient accumulation ascending, loss = mean over positions
  ascending (divided once). Backward reuses forward intermediates via an
  internal ForwardCache (cache, not recompute — the adjoint consumes
  exactly the forward's values); `loss_and_backward` runs ONE forward per
  training step. `train_step` composes through `dp_step` + AdamW directly
  on the flat vectors; `train` returns the per-step loss chronology.
  GATES: training smoke (vocab16/d32/h2/l2/f64, repeating 16-token
  pattern, 100 AdamW steps, lr 1e-2): 2.7928822 → 0.001611626 (< 0.6×
  bar cleared ~1700×); FULL-run bit-determinism: two runs from the same
  seed agree in `to_bits()` at EVERY step for losses AND params;
  end-to-end FD wiring check (13 probes across every block type, f32
  central differences h=1e-2): worst relative error 0.00175 inside the
  pinned 5e-2-rel + 5e-4-abs band; manifest roundtrip + init determinism
  unit tests. 2 staged Kani harnesses (symbolic-manifest view_at/
  view_mut_at slicing + name-lookup path) — written, NOT run (laptop Kani
  ban).
- **TRAJECTORY STORE ROUND 1 (feat/store, 2026-12-22): DSHK v2 + the
  fingerprint canary + BOM manifests — resume-grade provenance landed.**
  - **DSHK v2** (dashi-model `checkpoint.rs`): the chronology moved OUT
    of the checkpoints into an append-only per-run sidecar
    (`run-<seed>/chronology.dshl`, format `DSHL` — header + one record
    per step, the record wire format shared with v1's embedded
    prefixes); v2 checkpoints (`step-<n>.dshk`, model-only) hold a
    RANGE REFERENCE `(first_step, count)` instead of embedded prefixes
    (killing the O(K²) duplication — ~144 MB of the grok-long stream
    was repeated prefixes); a sparse schedule
    (`CheckpointSchedule::with_resume_every(m)`) additionally writes
    `resume-<n>.dshk` files carrying the AdamW moments as RAW f32 BITS
    + step_count (exact bits, never lossy). `Checkpoint::load_resume`
    returns `(model, AdamWState)`; `dashi-opt` gained
    `AdamW::state()/from_state()`. v1 files decode UNCHANGED (version
    dispatch on the header; the compat gate writes a v1 fixture from
    the old wire format and asserts it loads). Resume driver:
    `resume_with_capture` (loads the resume point, seeks the batcher,
    validates the sidecar backs the checkpoint, appends onward).
  - **THE HEADLINE GATE (resume-correctness)**:
    `dashi-model/tests/resume_gate.rs` + the `resume-child` binary —
    train 0→2N uninterrupted vs train 0→N, STOP, reload model+optimizer
    in a FRESH PROCESS, continue to 2N: per-step losses (via the shared
    sidecar format), the FULL sidecar bytes, the next dense checkpoint
    bytes, the next resume-grade checkpoint bytes, and the reloaded
    models' forward outputs are all BIT-IDENTICAL (gated, PASS). The
    in-process arm and the crashed-tail arm (a sidecar tail past the
    resume point is truncated and recomputed bit-identically — the
    determinism-makes-the-tail-regenerable stance; a log SHORTER than
    the resume point is an error, never a silent renumbering) are gated
    in the unit tests. Capture semantics UNTOUCHED:
    capture-vs-plain-train bit-identity and two-run byte-identity now
    also cover the sidecar bytes and launch manifests.
  - **Fingerprint canary** (dashi-data `fingerprint.rs`):
    `host_class_fingerprint()` — a fixed battery of libm calls (256
    exp / 256 ln / 128 powf / 128 sqrt over SplitMix64-pinned values)
    plus real kernels (matmul 12×16×8, rmsnorm d=32, pinned inputs),
    hashed with a hand-rolled FNV-1a 64 (`fnv1a64`, also exported for
    the manifest's content hashes). Zero new external dependencies
    (dashi-data gains a dashi-kernels dep — dev-cycle only, legal under
    cargo). Same-host determinism gated (two calls + two process
    invocations); FNV pinned against reference vectors. The value is a
    HOST property, not pinned in source. `dashi-exp fingerprint`
    prints it with the host facts. Laptop value this round:
    0x4558c3d239152736 (x86_64, glibc 2.44, rustc 1.100.0).
  - **BOM run manifests** (dashi-model `manifest.rs`): the drivers
    write the run's BOM AT LAUNCH (atomically: tmp+rename, before step
    1) — `train_with_capture` → `run-<seed>/manifest.txt`;
    `dashi-exp run` → `<stem>.manifest` beside the CSV. Hand-rolled
    line-based format (no serde): tag, resume_from, config/train lines,
    dataset + config hashes, fingerprint, host facts (arch,
    `uname -m`, `ldd --version` first line, `rustc --version` — each
    soft-fails to "unavailable"; gathered once per process). Strict
    parse: truncation/duplicate/garbage classes all fail closed.
    Resumed segments write their own `manifest-resume-<from>.txt` —
    the class seam is recorded, not assumed.
  - **The replay gate is now host-class-gated**: `inspect`'s replay
    comparison REFUSES unless the recorded run's manifest fingerprint
    matches the current host (a missing/corrupt manifest fails closed
    the same way — the BOM is functional, not documentary);
    `--allow-host-mismatch` is the band-class override and the
    downgrade is recorded in the gate output. NOTE: the recorded
    grok-long artifacts predate manifests — replaying against them now
    requires the override (that is the designed fail-closed behavior).
  - Gates: cargo test green workspace-wide (137 tests incl. 10 new);
    Verus 139/139, drift clean; zola build green. Article:
    docs/content/docs/science/trajectory-store.md; first-run.md's
    checkpoint section updated to v2.
  - Recorded follow-ups: the BRANCH PRIMITIVE (resume makes step-N
    branching cheap — the science instrument for one-variable
    perturbations from a fossil checkpoint); porting dashi-exp's
    grokking stream to DSHK v2 resume (its minimal .bin stream is
    inspect-load-bearing and stays for now — grok arms have no resume
    capability yet); the content-addressed chunk store + recipe ledger
    (the store proper) once the branch primitive exists.
- **TRAJECTORY STORE ROUND 2 (feat/store2, 2026-12-23): THE GROKKING
  ARMS' V2 STREAM + THE BRANCH PRIMITIVE + THE FIRST STEP-N BRANCH
  EXPERIMENT.** Round 1's two recorded follow-ups, CLOSED.
  - **The v2 port** (`dashi-exp/src/grokking.rs`): `run` now writes the
    full DSHK v2 store through the `train_with_capture` machinery
    (`CheckpointSchedule`/`ChronologyLog`/`Checkpoint` — reused, not
    reimplemented): the append-only `chronology.dshl` sidecar (one
    record per training step, the record carrying EXACTLY the loss the
    run reports in `step_losses` — bit-identical, unit-gated, never a
    recomputation), dense model-only `step-<n>.dshk` every
    `checkpoint_every`, sparse resume-grade `resume-<n>.dshk` (AdamW
    moments as raw f32 bits) every `resume_every` (a new GrokConfig
    field, default 5,000; the one_line trick keeps the default config's
    line byte-identical so recorded CSVs' replay gates keep passing),
    all under `<stem>-store/run-<seed>/`. The CSV chronology is
    UNTOUCHED — gated: a v2-writing run's eval records, step-loss bits,
    and CSV data rows are byte-identical to a silent run's (and the
    pinned pre-port trajectory bits all still pass); a 200-step replay
    of the recorded grok-smoke config reproduced its step-0 row exactly.
  - **Resume** (`start_resumed`/`run_resumed`): load a resume-grade
    checkpoint, rebuild `(model, AdamW)` (moments + step_count exact;
    hyperparameters from the SEGMENT's config — that IS the branch
    semantics), continue to the target. The batch schedule is a pure
    function of the step, so the segment lands on exactly the
    uninterrupted run's batches. GATED: in-process 0→40 + resume→80 ==
    0→80 (per-step losses, the FULL sidecar bytes, every dense +
    resume-grade checkpoint past the resume point, eval records at
    steps 50/60/70/80 — all bit-identical) AND through the real binary
    in fresh processes (tests/branch_demo.rs, the resume_gate pattern).
    A resumed segment does NOT re-evaluate the resume step — its eval
    records are exactly the uninterrupted run's records for steps past
    it.
  - **Backward compat (load-bearing)**: the recorded grok-long `.bin`
    fossil (120 files, main checkout) and the fishtank `.bin` streams
    still load — `inspect::StreamCheckpoint` dispatches on the file
    magic (`DSHK` → the dashi-model parser, v1+v2; else the pre-v2
    minimal `.bin` layout) and `load_step` tries both file layouts, so
    a directory may mix them. The `.bin` writer is GONE from new runs;
    the fossil streams are read-only. Gated on synthetic `.bin`
    fixtures (inspect's roundtrip + the new dispatch test) AND on the
    REAL fossil stream (env-gated tests/fossil_load.rs: five steps
    spanning memorization→transition→final all load, 550,016 params,
    finite). A real `.bin`-corruption bug class was fixed on the way
    (`n * 4` could overflow usize on a lying header — now checked).
  - **The branch primitive** (`dashi-exp/src/branch.rs`): branch =
    (parent resume checkpoint, config delta, branch step). A segment
    under a modified config is a NEW experiment identity — its manifest
    carries `parent_run`, `parent_step`, `parent_fingerprint`,
    `parent_config`, the field-level `delta`, and (for a true branch)
    its own `family_root`; kind = `grok-resume` (empty delta) vs
    `grok-branch`. The delta excludes `steps` (the continuation
    horizon, not a trajectory-shaping field). The segment's sidecar is
    SEEDED with the parent's records `0..step` — the branch artifact is
    the branch's FULL trajectory, prefix bit-identical to the parent's
    by determinism (the trajectory-DAG stance; the parent's own files
    are never touched). Model-shape and architecture changes are
    refused loudly (the param vector is manifest-addressed — a shape
    change would silently scramble it; the parent's model kind is
    cross-checked against the segment's). HONEST LIMIT (recorded in
    branch.rs + the article): under a SCHEDULED lr the horizon is
    trajectory-shaping (cosine's `total_steps` is the run's own
    `steps`) — branching a cosine arm to a longer horizon changes the
    decay curve past the branch point; constant-lr arms (every recorded
    grok arm so far) are exact. The science-scale round must pin or
    record the horizon.
  - **THE DEMO — the first step-N branch experiment** (mod-13, TinyMLM
    the lattice, B=8, d16/l1/ff32, smoke scale on the laptop, capped
    MemoryMax=2G): plain-80 @ wd 0 / parent-40 @ wd 0 / continuation
    40→80 @ wd 0 / branch 40→80 @ wd 0.1, four real binary runs.
    GATES: (a) the unbranched continuation is BIT-IDENTICAL to the
    plain 80-step run — sidecar bytes, dense + resume-grade checkpoints
    at steps 50/60/70/80, CSV tails; (b) the branch manifest carries
    the full parent citation (`parent_run: grok-branchdemo-parent`,
    `parent_step: 40`, `parent_fingerprint: 0x4558c3d239152736`,
    `parent_config`, `delta: wd: 0 -> 0.1`, `family_root`); (c)
    ANTI-VACUITY — the branch's sidecar PREFIX is the parent's
    byte-for-byte and its tail DIVERGES from the continuation (the
    eval rows differ: train_loss 2.547158 vs 2.546755 at step 50,
    etc.). The committed artifacts are results/grok-branchdemo-*
    (csv/log/manifest + branchdemo-driver.sh, which reproduces them
    from scratch and re-checks all three gates; the stores are
    git-ignored + regenerable). The same gates run in
    tests/branch_demo.rs through fresh child processes.
  - **Verification**: 3 staged Kani harnesses for the magic-dispatch
    parser (inspect.rs `kani_proofs`: the .bin arm total over arbitrary
    non-DSHK bytes with a bounded param count; the DSHK v2 and v1 arms
    total over arbitrary tails with concrete headers — the round-9
    bounded-integer pattern; staged count 22 → 25, NOT run locally, the
    fishtank/GB10 window next). Verus: SKIPPED by tier decision — the
    branch-manifest citation fields are string-content reasoning (the
    documented view_by_name tier boundary: names → ghost keys); the
    integer-heavy side of the dispatch is the Kani tier above. No
    dashi-model struct drifted (only `RunManifest::payload_get` added,
    a reader for the citation lines; run-verus drift clean).
  - Gates: cargo test green workspace-wide (201 tests: 41 in dashi-exp
    incl. the 7 new + the binary-driven demo; dashi-model 57 incl. the
    unchanged resume gates; the pinned trajectory bits all still
    pass); zola build green. Article:
    docs/content/docs/science/trajectory-store.md gained the
    grokking-v2-stream + branch-primitive sections (weight 60).
  - Recorded next: **the SCIENCE-SCALE branch round** — branch
    grok-long at 37.5k (the pre-transition fossil): the recorded
    streams are `.bin` (no moments), so the round needs a v2-recorded
    long arm first (a fresh 0→37.5k+ fishtank run at resume_every=500
    makes EVERY step a branch point) or a branch from a fresh v2
    re-record; branch the TinyMLM wd-sweep arms at their recorded
    transition windows (the wd01 collapse at 29.75k is a recorded
    branch point); the cosine-horizon pinning above; then the
    content-addressed chunk store + recipe ledger (the store proper)
    now that branches exist.
- **dashi-model capture layer** (feat/corpus, 2026-12-21): the fossil
  record + dense checkpoints. `chronology.rs`: `LossChronology`/
  `StepRecord { step, batch_index, loss, per_position }` — per-step,
  per-position losses, positions ascending. `TinyModel::loss_per_position`
  (length T−1) shares ONE computation path with `loss` (per-position vector,
  then the shared mean-over-positions fold: sum ascending, divide once), so
  the fossil record and the training loss can never drift — the existing
  pinned smoke values (2.7928822 → 0.001611626) are UNCHANGED after the
  refactor, and `loss_per_position_and_backward` is bit-identical to
  `loss_and_backward` (loss + grads, gated). `checkpoint.rs`:
  hand-rolled binary serialization (magic "DSHK", version 1, little-endian;
  config fields, params as raw f32 bits, full chronology) with zero new
  dependencies; `Checkpoint::save/load` + `CheckpointSchedule::every(n)`
  laying out `run-<seed>/step-<n>.dshk` (n = COMPLETED steps; the
  checkpoint holds post-n params + the step-0..n−1 record).
  `train_with_capture`: the existing per-step semantics (forward →
  backward → dp_step, loss measured before the update) over the corpus
  batcher, recording the chronology and saving per schedule; the existing
  `train()` is untouched. GATES: capture-vs-plain-train BIT-IDENTICAL
  losses on a one-window corpus (100 steps, every step's loss bits
  equal); two capture runs from the same seed → bit-identical chronology
  AND byte-identical checkpoint files at every schedule point (30 steps,
  every(10), 3 files compared byte-for-byte); save/load roundtrip
  bit-exact (`to_bits` equality); truncated / bad-magic / bad-version /
  trailing-byte / lying-count files rejected with errors, never panics;
  captured checkpoints reload carrying exactly the run's step-0..n prefix
  record (bit-exact); config mismatches (window > max_seq, empty/short
  corpus) are errors, not panics.
- **tla/ DpStep** (feat/tla, 2026-12-21): the DP training step as a
  TLC-checked state machine (`tla/DpStep.tla`, modeled after tempura's
  KvTransfer.tla). N ranks run per-rank `LocalGrad → ring collective →
  CompleteCombine → ApplyOpt` with fully nondeterministic interleaving
  (including one-step cross-collective skew — a fast rank's step-s+1
  segments buffer until the slow peer applies step s). The ring is
  chunk-level and faithful to tp-ring: `2N-2` steps, reduce-scatter
  add-folds then allgather copy-folds, rank r sends chunk `(r-t) mod N`
  at step t, and the single load-bearing guard "send t requires fold of
  t-1" from which the whole pipeline emerges. Gradients are abstract
  values from a finite set; the combine is an exact per-chunk sum.
  SAFETY (7 invariants incl. conservation, no-early-apply, cross-rank
  agreement, no-gradient-loss, applied-value = exact sum) and LIVENESS
  (`StepCompletes` under weak fairness on the five progress actions)
  are TLC-clean at N=2 (3 steps, grads {0,1}: 179k states) and N=3
  (2 steps grads {1}: 1.9k states; 1 step grads {0,1}: 416k states) —
  TLC2 2026.11.06, ~68 s total under the 4 GiB cap. NON-VACUITY: three
  deliberately broken companions fail exactly as designed — dropping
  the send-dependency guard violates `CombinedBufferFull`; removing
  fairness (with explicit stutter self-loops) violates `StepCompletes`;
  message loss under full fairness stalls mid-collective (liveness
  fails) while ALL safety invariants still hold. Protocol observations
  for the Rust side recorded in tla/README.md: loss ⇒ stall never
  corruption; the completion criterion needs both sent=all and
  folded=all (each alone deadlocks or corrupts); cross-rank skew is
  structurally bounded to one training step; folds need no ordering
  constraint (distinct chunks per step).
- **dashi-exp** (feat/grok, 2026-12-22): the first science experiment —
  grokking on modular arithmetic (Power et al. 2022 class). `grokking.rs`:
  the deterministic dataset (all `(a,b) ∈ [0,97)²`, label `(a+b) mod 97`,
  4-token sequences `[a, b, '=', s]`, vocab 98), the split a pure
  function of `(pair, split_seed)` at train fraction 0.4 (3763 train /
  5646 val, disjoint+complete unit-gated), batches a pure function of
  `(step, batch_seed)` (B=64, SplitMix64 draws, with replacement — the
  draw order is the spec), training = mini-batch gradient accumulation
  (element-ascending adds, `d_loss=1/B`) into ONE `dp_step` +
  `LocalCombine` + AdamW per step, eval every 250 steps on fixed stride
  subsamples (2000 train / 3000 val, response-position CE + argmax),
  CSV chronology + checkpoint stream (LE f32 bits, every 500 steps).
  Gates: 9 unit tests (split partition/purity, batch purity, encoding
  roundtrip, init-at-chance eval, small-task learning + bit-determinism,
  signature analyzer, subsample determinism, CSV parse roundtrip);
  binary subcommands `smoke` (PASS: 200 steps, mean batch loss 3.80 →
  3.06), `det-gate` (PASS: 2×500 steps, per-step losses + eval records
  bit-identical, CSV text equal; takes the same flags as `run` — re-run
  PASS at both round-2 configs, 2×300 steps each), `run`, and `analyze`
  (re-runs the signature analyzer on a recorded chronology CSV — the
  deadline-truncation path).
- **PILOT RESULT (honest negative, recorded)**: two arms, 30,000 steps
  each, d128/h4/l2/ff512 (~550k params), lr 1e-3, B=64, capped
  (MemoryMax=4G) and niced, 3.8-4.1 steps/s (~2h wall each). Arm 1
  (wd=1e-2, the spec config): memorization at step 1500 (train acc
  100% by 1750, train loss 0.002), val plateaus at ~41-42% for the
  remaining 28k steps — NO grokking. Arm 2 (wd=0.1, the standard
  remedy): same memorization point, val loss falls monotonically
  4.58 → 2.28 and val acc creeps 41.8% → 45.2% (still climbing at 30k)
  — generalization is HAPPENING but the ≥90% transition is out of
  30k-minibatch-step reach. The canonical signature (train ≥99% while
  val <20%, then val ≥90%) fired in neither arm: val crossed 20-40%
  DURING memorization (inside one 250-step eval interval). The ~42%
  plateau matches the known no-carry partial solution (a+b correct
  only when a+b < 97, ~50% of pairs). Artifacts: results/grok-pilot.{csv,log},
  results/grok-wd01.{csv,log} + checkpoint streams (git-ignored, 253 MB).
- **ROUND 2 RESULT (feat/grok2, 2026-12-22): THE TRANSITION FIRED.**
  The pilot's two recorded follow-ups ran concurrently (same rig,
  MemoryMax=4G, niced, hard wall-clock deadline via systemd-run +
  timeout; det-gate re-verified at both configs first, 2×300 steps
  bit-identical PASS):
  - `grok-tf03` (wd=0.1, train_frac 0.3, 30k steps, 2h17m): NEGATIVE,
    and the plateau moved the WRONG way — memorization earlier (step
    1000, fewer pairs to fit) but val plateaued at ~30-31% (vs 42% at
    frac 0.4), val loss 4.78 → 3.92 only late. Lower train fraction
    does NOT buy the transition at B=64 — it buys a lower plateau
    (both plateaus sit under the ~50% no-carry ceiling; less data →
    an even weaker partial solution).
  - `grok-long` (wd=0.1, train_frac 0.4, 60k steps, 4h17m, completed
    under the deadline): **GROKKING** — train 100% since step 1750,
    val parked at 41-48% for 28k steps (val loss falling 3.93 → 2.13
    throughout), then the S-curve: 52% at 37.5k → 69% at 40k →
    **90.3% at 42,500** → 99% by 44k → 100% at run's end (val loss
    2.18 → 0.004 through the window). Its first 30k steps are
    BIT-IDENTICAL to the recorded grok-wd01 (verified by diff — a
    free cross-run determinism check on the real config, separate
    process, concurrent with another arm).
  - The analyzer's STRICT signature (memorization while val <20%)
    still reads "not observed" — val crossed 39% during memorization,
    inside one 250-step eval interval — but the substance of grokking
    (abrupt late generalization on a flat train loss) is now a
    recorded, bit-replayable fact: generalization step 42,500.
  - Lever verdict: MORE STEPS is the transition lever for wd=0.1 (the
    pilot's 30k horizon was ~12,500 steps short); LOWER TRAIN FRACTION
    is refuted at this batch size/budget. Weight decay load-bearing:
    arm 1's (wd=0.01) val loss was RISING for its last 25k steps —
    parked, not "transition, later".
  - Artifacts: results/grok-tf03.{csv,log}, results/grok-long.{csv,log}
    + checkpoint streams (git-ignored); the 37.5k-45k transition-window
    checkpoints (every 500 steps) are the recorded fossil record for
    tempura-side circuit inspection.
  - Recorded next follow-ups: the batch regime (the one structural
    difference left vs Power et al.: full-batch steps — at the measured
    ~256 pairs/s, ~15 s/step at frac 0.4, so the honest laptop version
    is a smaller-p full-batch dataset or a batch-size sweep 64 → 512 →
    full at fixed wall-clock, watching the transition step move); a wd
    sweep to bracket the lever; transition-window checkpoint inspection
    through tempura.
- **INSPECTION ROUND (feat/loop, 2026-12-22): THE FIRST
  dashi-trains-tempura-inspects LOOP RUN — REPLAY GATE PASS, and the
  expected transition story REFUTED.**
  - **Task 1 — the replay**: grok-long re-run from its recorded config
    line (wd=0.1, frac 0.4, 60k steps, B=64, all default seeds), capped
    (systemd-run MemoryMax=4G) + niced, 5h02m wall concurrent with
    another agent's training. THE REGENERATED CHRONOLOGY IS
    BYTE-IDENTICAL to the committed results/grok-long.csv — 10,419
    bytes, zero diff, same SHA-256 (661ff3db…a30a3) — the lost
    checkpoint stream (120 × step-NNNNNN.bin, every 500 steps,
    ~265 MB) is rebuilt and KEPT under results/checkpoints-grok-long/
    (git-ignored). The fossil record is proven replayable at full
    scale: a run deleted by a worktree cleanup was resurrected from
    one config line.
  - **Task 2 — the harness**: new dashi-exp module `inspect.rs` +
    `inspect` subcommand. StreamCheckpoint loads the run's minimal
    .bin format; models rebuild via the new
    `TinyModel::from_params` (manifest is a pure function of config);
    probes run through the new `TinyModel::forward_probe` (the
    training forward with per-sublayer residuals x_in/x_attn/x_out
    + q/k/v + FFN intermediates surfaced — bit-identical to `forward`
    by construction, unit-gated) and the attention kernel's own
    row-softmax (made public as `attention_row_probs` — same op
    sequence, not a reimplementation). Every output is a pure function
    of (recorded probe seed 0x1AF_D05E, checkpoint bytes): two runs
    write byte-identical files — unit-gated on a synthetic stream AND
    re-verified on the real one (SHA-256-equal re-run). The replay
    gate is built into the subcommand (byte-compare, FAIL aborts
    loudly).
  - **Finding 1 — NOT a carry-switch**: carry (`a+b ≥ 97`) and
    no-carry accuracy sit TOGETHER at ~39-46% from step 2000 (the
    42% plateau is on BOTH classes) and rise IN LOCKSTEP through the
    transition (45k: 99.2% / 98.8%; gap never > ~5pp, sign flips).
    Carry crosses 50% between 37.5k-38k and 90% between 42.5k-43k.
    The pilot's no-carry-partial-solution reading of the plateau is
    REFUTED (the plateau's numbers stand; that interpretation does
    not — the new article supersedes it).
  - **Finding 2 — what the plateau computes**: error-offset
    histograms (new analysis): ~44-46% exact at the plateau with
    errors in SYMMETRIC ±40/±41 LOBES (~4-6% each) on both classes —
    not small-offset sloppiness, not −97 no-wraparound, not flat
    chance; per-sum accuracy is SCATTERED on both sides of 97 (sums
    1-9 solid from 2k; sums 97-106 turn on by 30k; by 45k every sum
    ≥15 solved). The plateau is a uniformly approximate summation
    that the transition makes EXACT everywhere at once — and the
    ±40/±41 signature is a recorded, unexplained clue.
  - **Finding 3 — layer localization**: the residual-stream change
    between consecutive transition checkpoints concentrates in
    l1.ffn: 79-83% share of total L2 change at every window
    (37.5k→40k→42.5k→45k), also the largest RELATIVE change
    (0.35-0.50 of its own magnitude); ranking
    l1.ffn ≫ l0.ffn ≈ l1.attn > l0.attn > emb; same story at the
    response position only (52-57% share). The transition is an
    answer-assembly change in the output-adjacent FFN.
  - **Finding 4 — attention is stable**: response-position attention
    over (a, b, '=') shows stable head roles pre- vs post-transition
    (l0 h2 reads a+b; l0 h3 / l1 h0 anchor '=' at 0.83-0.97; l1 h2 is
    a frozen uniform ⅓-mixer; l1 h3 SHARPENS onto 'a' 0.69→0.88).
    No head shifts toward 'b'; routing is fixed before the
    transition — consistent with the Fourier-feature picture
    (readout sharpens, mixing is fixed).
  - Artifacts: results/grok-long-replay.{csv,log} (the regenerated
    record, csv byte-identical to grok-long.csv),
    results/checkpoints-grok-long/ (git-ignored),
    results/inspection-{carry,layers,attn,offsets,sums}.csv +
    inspection-summary.md (all committed — deterministic outputs);
    article docs/content/docs/science/transition-inspection.md
    (weight 50).
  - Recorded next follow-ups: Fourier-mode decomposition of the
    l1.ffn readout through the transition (the ±40/±41 lobes are a
    falsifiable aliasing clue — Nanda-et-al progress measures on a
    fossil stream); the batch-regime arm (unchanged from round 2);
    denser checkpoints through 37.5k-45k (pure cost decision now
    that replay is proven).
- **ROUND 3 RESULT (feat/batch, 2026-12-22): THE BATCH REGIME —
  NEITHER EPOCH- NOR STEP-DRIVEN.** `--batch-size` flag added to
  dashi-exp (defaults untouched; the per-step SplitMix64 draw stream is
  B-independent, so every B=512 batch is PREFIXED by the B=64 batch's
  64 draws — draw order unchanged, unit-gated). det-gate re-run at the
  arm's flags (--batch-size 512 --wd 0.1, 2×300 steps): bit-identical
  PASS. Arm 5 `grok-b512` (wd=0.1, frac 0.4, B=512, grok-long's seeds,
  11,000 steps requested): the 6h hard deadline truncated it at 10,000
  steps / 5h51m (2.0-2.4 s/step under concurrent-agent load, niced,
  MemoryMax=4G; `analyze` recovered the verdict from the CSV — the
  designed deadline-truncation path). RESULT: **NO transition through
  10,000 steps = 1,361 epochs — 1.9× the 723-epoch mark where B=64
  crossed 90%** (val parked at 41.2% ± 0.2% from step 500 on). The
  epoch-driven hypothesis (transition at ~5,300 steps = 723 epochs) is
  REFUTED; step-driven is refuted too — matched-step comparison vs
  grok-long: congruent through the early plateau (val_loss 4.009 vs
  4.008 @ step 3000), then B=64's val loss fell to 3.42 by 10k (en
  route to 2.28 @ 30k) while B=512's is FLAT at ~4.00 for 9,500 steps
  — the val-loss-decline precursor of the B=64 transition is ABSENT;
  the arm is parked (closer in character to the wd=0.01 arm than to
  its own wd twin), not "the same trajectory, later". Memorization
  moved the OPPOSITE way: step 500 (68 epochs) vs B=64's step 1500 (25
  epochs) — earlier per step, later per epoch; batch size is an active
  variable in the dynamics (fixed lr at 8× batch shifts the
  noise-to-wd operating point; the classic batch-scaling coupling),
  not a data-throughput knob. Recorded next follow-ups: B=512 with lr
  rescaled (√8 or linear, the batch-scaling recipe), B=128/256 at
  fixed lr to bracket the transition-step scaling law, full-batch on
  smaller-p, wd sweep, transition-window checkpoint inspection.
  Artifacts: results/grok-b512.{csv,log} + det-gate record
  results/grok-detgate-b512.txt + 43 MB checkpoint stream (git-ignored);
  unit gates: B=512 batch purity + prefix property, d_loss=1/B
  accumulation == mean of per-pair grads at B ∈ {2,8,512}.
- **ROUND 4 RESULT (feat/scaling, 2026-12-23): THE BATCH-SCALING ARMS —
  THE TRANSITION IS EPOCH-DRIVEN TO B≈128, THEN BENDS TO EXTINCTION; THE
  lr-RESCALE REVIVES THE PRECURSOR.** Round 3's two recorded follow-ups,
  run ON FISHTANK (the experiment-host policy; the laptop is dev+smoke
  only) as three concurrent arms (niced, 4 GB caps each, 6 h hard
  timeout — all three completed their FULL step budgets, 4h08-4h27
  wall): `grok-b128` (B=128, lr 1e-3, 45k steps = 1,532 epochs),
  `grok-b256` (B=256, lr 1e-3, 22k steps = 1,496 epochs),
  `grok-b512-lrsqrt8` (B=512, lr 2.83e-3 = the √8 batch-scaling recipe,
  12k steps = 1,633 epochs). Same split/seeds/wd=0.1/frac=0.4 as every
  arm since round 1. det-gate per arm config ON fishtank first (2×300
  steps each, bit-identical PASS ×3). HOST-CLASS DISCIPLINE: these arms
  are fishtank-class; every run CSV now carries its provenance in the
  header comment (`host: fishtank.home.local x86_64 | glibc: (GNU libc)
  2.44 | rustc: 1.99.1` — the new `host_provenance()` line, written by
  RunOutput::create + det-gate/run logs); comparisons to the B=64/B=512
  laptop arms are BAND-class, and the fingerprint canary is still a
  recorded backlog item.
  - **Fixed-lr sweep: NEITHER step- nor epoch-driven — a BENDING law.**
    B=64 (laptop): transition at 42,500 steps = 723 epochs. B=128:
    **FIRED at 21,000 steps = 714 epochs** (0.99× B=64's epochs; local
    exponent 1.02 — epoch-driven almost exactly, and the 723-vs-714
    agreement is ACROSS host classes, a band-class consistency point).
    B=256: **FIRED at 17,500 steps = 1,190 epochs** (1.65× B=64's
    epochs; local exponent 128→256 collapses to 0.26 — steps fall only
    1.2× for 2× the batch). B=512 fixed-lr (laptop, round 3): parked.
    The PRECURSOR tells the same story progressively: B=64/128 show the
    monotone val-loss decline from the plateau onward; B=256 sits FLAT
    (~3.8-3.9) for the first ~11k steps (748 post-memorization epochs)
    before declining; B=512 never declines. Growing B at fixed lr
    stretches the parked phase until it engulfs the budget — **a
    critical batch sits between 256 and 512** at this lr/wd operating
    point. Final val: b128 99.9% @ 45k (S-curve 47.8% @ 17.5k → 97.9%
    @ 21k), b256 98.8% @ 22k (65.9% @ 16k → 91.1% @ 17.5k).
    Memorization meanwhile moves the OPPOSITE way (earlier per step,
    later per epoch: 1,500 steps/25.5 ep @ B=64 → 500 steps/68 ep @
    B=512) — batch accelerates memorization sub-linearly while
    retarding generalization.
  - **lr-rescale at B=512: PRECURSOR RESTORED, transition beyond
    budget.** Val loss falls monotonely 4.93 → 3.20 from step 1,000 —
    the B=64-class precursor that fixed-lr B=512 lacks (flat ~4.00 for
    9,500 steps). No S-curve by 12,000 steps = 1,633 epochs = 2.26× the
    723-epoch mark. Honest verdict: the arm is EN ROUTE, not parked —
    extrapolation (late slope ~0.13 val-loss/1k steps; the other arms'
    S-curves ignite from val loss ~2.4-3.1) puts the transition ~5-7k
    steps past the cutoff. Extend-to-20k is the recorded follow-up.
  - **Fishtank calibration (3 arms concurrent, feeds the capacity
    planner's host-class table)**: 0.342 s/step @ B=128, 0.670 @ B=256,
    1.306 @ B=512-lrsqrt8 (~2.6-2.7 ms/pair fwd+bwd, eval amortized) ≈
    1.5× the laptop's per-core rate (256 → ~380 pairs/s). det-gate-only
    rates: 0.307 / 0.583 / 1.328 s/step.
  - Artifacts: results/grok-b128.{csv,log,stdout.log},
    grok-b256.{...}, grok-b512-lrsqrt8.{...}, det-gate records
    grok-detgate-b{128,256}.txt + grok-detgate-b512-lrsqrt8.txt, and the
    launch driver grok-scaling-driver.{sh,log}. The three checkpoint
    streams (every 500 steps, ~350 MB total; b128/b256 pass through
    both transition windows) stay on fishtank (regenerable from config
    lines; the fishtank results-fishtank/ dir holds them).
  - Recorded next follow-ups: extend b512-lrsqrt8 to ~20k steps (the
    extrapolated transition sits inside it); the linear 8× lr rescale
    (0.008) as the other branch of the recipe; B=384 at fixed lr to
    bisect the critical batch; then round 3's unchanged items (wd
    sweep, full-batch on smaller-p, Fourier-mode decomposition of the
    l1.ffn readout). NOTE: the b128/b256 transition-window streams make
    the transition-inspection harness's first CROSS-BATCH comparison
    possible (does the l1.ffn-localized change look the same at B=128
    and B=256?) — inspect's plan loader is grok-long-specific today
    (generalizing it is the prerequisite).

- **PROBE90K RESULT (dashi #1, 2026-12-24): THE 90k WD-0.01 IGNITION
  PROBE — NEGATIVE. The drift never ignites; the wd bracket's negative
  is FINAL at this recipe.** The rung-2 recorded follow-up (d), run on
  fishtank as a deadline-capped overnight arm: the recorded arms10
  `grok-tinymlm-wd001` arm EXACTLY, with the single intended delta
  steps 45000 → 90000 (the cosine horizon = the run's own steps, so lr
  decays over 90k — the recorded "90k-step cosine at wd 0.01" probe).
  Protocol replicated in full: release binary @ main ca6d065 (the only
  .rs delta vs the fc88de7-era 45k arm is `#[kani::unwind]` bounds
  inside `mod kani_proofs` — zero release behavior, verified by diff),
  det-gate at the probe config PASS (2×300 steps bit-identical,
  138.4s), the step-0 eval row BIT-IDENTICAL to the 45k arm's (the
  shared-prefix cross-run check), fingerprint 0x4558c3d239152736 (the
  bit-class pair), Nice=15 + MemoryMax=4G under a transient systemd
  user SERVICE (survives ssh death — the Kani-round lesson; PID
  recorded, watched by active polling at the eval cadence, no
  blind sleeps), hard timeout 08:48 CET. The run COMPLETED 90,000
  steps in 4h23m10s (5.7 steps/s = 0.176 s/step — a new TinyMLM-B64
  fishtank point, lone CPU arm co-tenant with the #39 GPU battery vs
  0.199-0.200 under four-way load), no truncation.
  - **VERDICT — NO IGNITION, NO COLLAPSE, DRIFT-TO-ASYMPTOTE**:
    memorization at 19,750 (vs 16,250 @ 45k — the sustained higher lr
    delays lattice lock-in ~3.5k steps); final train 100%/CE 0.000194,
    val 22.83%/CE 7.2246; peak val 23.13% @ 88,000. The max 250-step
    val-acc jump over the whole run is 4.67 pts (vs the 10-45-pt
    one-interval jumps of every recorded transition — no S-curve
    anywhere); the wd01 arm's step-30k collapse never comes (the basin
    is stable). Val CE declines monotonely 9.29 → 8.60 @ 45k → 7.22 @
    90k with a DECELERATING tail (−0.88/−0.36/−0.14 nats per 15k
    window), ending at 1.58× uniform — an asymptote at a ~23-24%
    memorizer-with-drift, NOT the b512-lrsqrt8 "en route" signature
    (that arm sat at CE 2.31, the 2.4-3.1 ignition-band edge, with lr
    1.7e-3 of decay remaining; this one ends at CE 7.22 = 2.3-3× the
    band, at the 1e-5 lr floor where an extension runs at frozen
    dynamics).
  - **THE BRACKET'S NEGATIVE IS FINAL at wd 0.01** — the cosine family
    is exhausted there: 45k cosine 20.6% drift, 90k cosine 22.8%
    drift, halving 13.1% negative; the only calibrated 20% any TinyMLM
    arm reached (wd01's 20.4% @ CE 2.20) collapsed rather than
    igniting. Matched-step the 90k arm sits BEHIND the 45k arm through
    45k (val 17.5% vs 20.6% @ 45,000 — the doubled horizon trades
    matched-step drift for total drift, +2.2 pts past the 45k
    endpoint). No schedule search at this wd (three negative points,
    zero positives); the ladder's next move is the re-scoped bridge
    (#2), with collapse-window inspection + int8 activation quant +
    wd-warmup as the recorded alternates. Analyzer: "memorization
    step: 19750", "generalization step: none", "GROKKING SIGNATURE:
    NOT observed" (run stdout + the analyze re-run agree).
  - Artifacts: results/grok-tinymlm-wd001-90k.{csv,log,manifest},
    results/probe90k-tinymlm-wd001-90k.stdout.log,
    results/detgate-probe90k-tinymlm-wd001.txt,
    results/probe90k-driver.{sh,log}; the v2 store (180 dense @500 +
    18 resume-grade @5000 + sidecar, 497 MB) stays on fishtank
    (regenerable from the config line; every 500-step boundary of the
    drift is a resume/branch point). Issue #1 carries the launch +
    verdict comments with the full run fingerprint.
- **ROUND 6 RESULT (feat/arms10, 2026-12-23): THE B512 CROSSING + THE
  RECIPE — the √8-lr arm's transition captured in full (timeout at
  18,875 steps, 80.7% val / CE 0.83; ignition at 15,375 = 2,090
  epochs = 2.9× B=64's mark; a three-stage S-curve with a CONSOLIDATION
  phase 53-63% between ignition and the final climb 56→75→82.5%; the
  49-row prefix congruence vs the round-4 arm BIT-EXACT), and the
  linear 8× arm is a recorded negative (15k steps, NO transition, val
  42.6% flat CE ~3.4, unstable training — √8 is the right rescale,
  linear 8× too hot). The batch-scaling cost even correctly rescaled:
  ~3× more epochs than B=64 (~24× total compute). Follow-ups: the 90%
  completion run, B=448 if the bracket tightens, the cross arm's
  fine-sampled S-curve through the Fourier/SVD analyses (the
  consolidation phase is new territory), and the TinyMLM rung-2 items
  (below).
- **RUNG 2 RESULT (feat/arms10, 2026-12-23): THE TINYMLM WD BRACKET —
  the three-point sweep {0, 0.01, 0.1} is complete with NO
  stable-generalizing basin anywhere on it. wd0 memorizes stably
  (train 100% @ 16,250, val 15.0%, CE 11.28); wd001 memorizes at the
  same step and drifts to val 20.6% (CE 8.67 — an OVERCONFIDENT
  memorizer, 1.9× uniform: bracket comparisons must carry the CE, not
  just the acc; the two 20%-val arms are different states); wd01
  (round 1) never memorizes, climbs to val 20.4% at CE 2.20
  (calibrated), then collapses to uniform at 30k. The lr-halving lever
  at wd 0.01 is a recorded negative (val 13.1%). Follow-ups: the
  90k-step wd-0.01 ignition probe, collapse-window inspection of the
  wd01 fossil, int8 activation quant, wd-warmup.
- **ROUND 5 RESULT (feat/rung1, 2026-12-23): THE B=512 EXTENSION + THE
  B=384 CRITICAL-BATCH BISECT + THE FIRST CROSS-HOST FINGERPRINT DATA
  POINT.** Round 4's two recorded follow-ups, run ON FISHTANK
  concurrent with the TinyMLM rung-1 arms (four single-threaded arms,
  4 GB caps, niced, hard wall-clock timeouts sized so nothing ran past
  the session deadline — the designed truncation path; det-gate per arm
  config ON fishtank first, 2×300 steps bit-identical PASS ×4: 0.264
  s/step @ tinymlm-B64, 1.224 @ B=512, 0.952 @ B=384):
  - `grok-b512-lrsqrt8-20k` — the round-4 arm EXTENDED 12k→20k steps at
    the same config (B=512, lr 2.83e-3, wd 0.1, frac 0.4).
    **PREFIX CONGRUENCE VERIFIED**: the extension's trajectory through
    the round-4 cutoff is BIT-IDENTICAL to the committed
    results/grok-b512-lrsqrt8.csv (verified by diff over the full
    overlap — the free cross-run determinism check; constant-lr means
    `--steps` changes nothing before the old cutoff). **VERDICT —
    TRUNCATED MID-S-CURVE, the round-4 extrapolation CONFIRMED in
    flight**: the deadline cut the arm at 15,500 steps (2,108 epochs);
    the precursor decline continued past the round-4 cutoff (3.20 →
    2.31 @ 14,750) and the S-CURVE IGNITED inside the observed window —
    val acc 45.4% @ 15,250 → 55.1% @ 15,500 (val CE 1.72, one 250-step
    interval), the ignition shape the other arms show ~2.5-3.5k steps
    before their 90% crossings. The transition was NOT observed
    (truncation); the extrapolated crossing is ~17-17.5k (same shape
    class as B=256/384). En route, not parked — the √8-lr rescale
    generalizes; the crossing is a recorded follow-up (fresh 0→20k+
    run; grok arms have no resume capability yet, but the prefix
    replays bit-for-bit).
  - `grok-b384` — B=384, lr 1e-3 (fixed), wd 0.1, 20k steps = 2,039
    epochs requested: the critical-batch bisect between B=256
    (transitions, 1,190 epochs) and B=512 (parked). **VERDICT —
    TRANSITIONED at 19,000 steps = 1,938 epochs; the critical batch
    narrows to (384, 512).** The arm completed its FULL 20k budget
    (5h10m wall) inside the deadline: memorization at step 500,
    precursor ABSENT through ~13k steps (val CE flat ~4.0 — later than
    B=256's 11k turn), decline 13k→17k, then the cliff: 45.7% @ 17k →
    83.3% @ 17.5k → 97.4% @ 19k; final **98.4% val / CE 0.097 @ 20k**.
    The bending law's fourth point: 256→384 local step-exponent 0.21
    (steps 17.5k → 19k for 1.5× the batch — nearly flat) while EPOCHS
    grow superlinearly (1,190 → 1,938 = 2.68× B=64's 723);
    memorization stays at step 500 across both — batch accelerates
    memorization sub-linearly while retarding generalization
    super-linearly in epochs, until at B=512 fixed-lr the parked phase
    engulfs the budget. And the b512 √8 ignition at 2,108 epochs says
    the LR TERM, not the batch term, is what moves the critical batch.
  - **THE FIRST CROSS-HOST FINGERPRINT DATA POINT (the round-4 recorded
    backlog item, CLOSED)**: `dashi-exp fingerprint` on fishtank prints
    **0x4558c3d239152736 — IDENTICAL to the laptop's** (x86_64, glibc
    2.44 on both; rustc 1.99.1 fishtank vs 1.100.0 laptop — the canary
    is a libm+kernel battery, rustc-version-independent as designed).
    Confirmed EMPIRICALLY: the laptop-recorded 200-step grok-smoke
    chronology REGENERATES BYTE-IDENTICALLY on fishtank (data rows; the
    header differs only by the round-4 host-provenance line) — the
    first cross-host bit-replay PASS. Consequence: laptop↔fishtank
    comparisons upgrade from band-class to BIT-CLASS for this host
    pair; the round-4 "band-class" caution is retired for these two
    hosts (the GB10s remain a different class until fingerprinted).
  - Fishtank calibration (four-way concurrent arms, feeds the capacity
    planner's host-class table): **0.200 s/step @ TinyMLM-B64** (45k
    steps in 2h30m per arm — TinyMLM's first fishtank point), **0.93
    s/step @ B=384** (5h10m / 20k), **~1.23-1.25 s/step @ B=512**
    (306-311 s per 250-step interval in the tail; truncated at 15,500
    steps in the 5h22m deadline window) — all within ~5% of the round-4
    rate curve.
  - Artifacts: results/grok-b512-lrsqrt8-20k.{csv,log,stdout.log},
    grok-b384.{...}, grok-tinymlm-cos-{wd01,wd0}.{...},
    grok-detgate-{b512-lrsqrt8-20k,b384,tinymlm-cos-wd01,tinymlm-cos-wd0}.txt,
    the launch driver results/rung1-driver.{sh,log},
    results/grok-smoke-fishtank.{csv,log} (the cross-host replay
    record). Checkpoint streams (every 500 steps; b384/b512 pass
    through the transition/ignition windows, the tinymlm-wd01 stream
    spans its rise-and-collapse) stay on fishtank (regenerable from
    config lines).
  - Recorded next follow-ups: the b512 crossing itself (fresh ~20k run,
    or porting the grok stream to DSHK-v2 resume); the linear 8× lr
    rescale (0.008); B=448 if the bracket needs tightening; the
    TinyMLM rung-2 items (wd 0.01, collapse-window inspection); and
    the unchanged round-3/4 items (wd sweep, full-batch on smaller-p,
    Fourier-mode decomposition of the l1.ffn readout — the b384/b512
    streams add two more transition-window fossil records for the
    cross-batch inspection comparison, once inspect's plan loader
    generalizes past grok-long).


- **SCALE LADDER RUNG 0 (feat/tinymlm, 2026-12-22): TinyMLM — the
  MatMul-free architecture round.** The paper's forms (arXiv:2406.02528
  §6.3, fidelity-checked against the reference `mmfreelm` repo):
  - `dashi-kernels/src/ternary.rs` — BitNet absmean `weight_quant`
    (scale = mean|W| clamped ≥ 1e-5, code = clamp(round(W/scale)); the
    reference's guard and torch-vs-Rust tie-rounding divergence
    documented), the ternary accumulate + its exact transpose adjoint +
    the STE weight grad. The accumulate's PRODUCT form
    (`acc += code·x[j]`, code ∈ {-1,0,+1}) is bit-identical to the
    literal add/sub/skip for finite inputs and 6.3× faster than the
    branchy scalar form (auto-vectorizes; the branchy form mispredicted
    every element at ~50/50 codes and once consumed 91% of model
    runtime) — the reference PyTorch does the same (`F.linear` on the
    quantized weight); add/sub/skip is the ternary-HARDWARE
    realization. Transpose restructured row-major for cache —
    bit-identical, gated with a to_bits test.
  - `dashi-kernels/src/mlgru.rs` — the paper's MLGRU equations verbatim
    (f=σ(a_f), c=τ(a_c) with τ=SiLU, h=f⊙h_{t-1}+(1−f)⊙c, op=g⊙σ(h);
    single-head, h_{-1}=0): forward t-ascending; hand-written BPTT
    whose state-adjoint chain runs t-DESCENDING (mathematically forced
    — d_h_t receives f_{t+1}·d_h_{t+1}) while parameter gradients
    accumulate t-ascending. The forget-gate lower bound (paper §6.3.1's
    "omitted for brevity" cummax) is omitted here too — documented.
    σ/silu/silu' are glu.rs's single definitions, now pub(crate)-shared.
  - `dashi-model/src/tinymlm.rs` — TinyMLMConfig {vocab, d_model,
    n_layers, d_ff, max_seq, seed} + TinyMLM: pre-norm blocks
    (attn_norm → MLGRU → residual; ffn_norm → ternary SwiGLU (paper
    §6.3.2, NO biases there) → residual), each ternary projection
    preceded by its own learned RMSNorm (BitNet's stability
    requirement, the paper's Algorithm 1), embedding + lm_head f32
    (paper's framework; the released checkpoints ternarize lm_head —
    documented divergence), QAT latents in the flat ParamStore,
    quantized ONCE per forward with codes CACHED into the backward
    (never re-quantized). GATES: 10 unit tests incl. the end-to-end FD
    wiring check at 13 NON-latent probes (the STE is a definition, not
    the derivative — the true FD w.r.t. latents is ~0 a.e.; around the
    fixed codes the backward is exact, worst rel err 0.036 = the f32
    FD-noise class), QAT training smoke (repeating pattern memorized
    2.67 → 0.11 in 100 steps THROUGH the ternary bottleneck),
    per-step bit-determinism; kernels: 15 unit tests + 2 FD proptests
    (the BPTT future-share gate over every a_f/a_c/a_g element; the
    exact-adjoint transpose gate) + 5 staged Kani harnesses (ternary
    codes/scale invariants + bounded no-panic; integer-heavy, NOT run
    — laptop ban).
  - `dashi-model/src/lm.rs` — the `Lm` trait (forward /
    loss_and_backward / param_count / params_data{,_mut}) both models
    implement; `dashi-exp --model tiny|tinymlm` switches the grokking
    harness (defaults byte-identical: the default config's one_line()
    carries NO model field, unit-gated — recorded CSVs' replay gates
    keep passing).
  - RUNG-0 CONTROL (mod-97, frac 0.4, B=64, laptop smoke scale,
    capped+niced, det-gate 2×300 bit-identical PASS at every arm's
    config): the architecture TRAINS — position-1 ('=' constant)
    fully learned (CE 0.003 by step 500), position-0 partially
    structured, logits confident — but the ANSWER position does NOT
    leave chance in 3k steps at either recorded lr:
    `grok-tinymlm-smoke` (lr 1e-3, the TinyModel-tuned value, 22m35s):
    train/val response-CE flat at ~4.576/4.599 (uniform = 4.585),
    acc ~1% through 3000 steps; `grok-tinymlm-lr1e2` (lr 1e-2, the
    paper §6.4 large-lr ratio, 21m18s): same plateau with a mid-run
    degradation excursion (acc → 0 at 2250, recovered). A third arm
    `grok-tinymlm-wd0` (wd=0, lr=1e-3, 15m55s): same plateau (train CE
    4.565, acc 1.6% — marginally the best of the three, still nowhere
    near leaving chance). NO memorization of the answer position in any
    arm — the ternary lattice + recurrent mixer does not enter the
    memorization regime at the TinyModel recipe in 3k steps. Checkpoint
    streams relocated to the MAIN checkout's
    results/checkpoints-tinymlm-{smoke,lr1e2,wd0}/ (policy);
    CSVs+logs committed.
  - HONEST GAPS / first-real-arm needs: (a) ~~the paper trains with a
    cosine schedule + lr halving and observes the S-curve loss drop as
    lr→0 — dashi's AdamW is constant-lr; a schedule is a prerequisite
    for any TinyMLM arm that hopes to leave chance~~ CLOSED on
    feat/lrsched (2026-12-22): `LrSchedule` landed (cosine + halving +
    constant default bit-identical; see the LR SCHEDULES entry) — the
    scheduled first arm is now runnable as-configured; (b) int8
    ACTIVATION quantization (the fused BitLinear path) is NOT
    implemented (weights only — the task's scope); (c) the mlm
    checkpoint stream is loadable but there is no TinyMLM inspect
    harness (the feat/loop inspector is TinyModel-specific —
    forward_probe/attention machinery has no MLGRU analogue yet);
    (d) per-sequence quantization re-runs per batch element (64×/step)
    — a batched forward would amortize it (measured cost is now small:
    91% → 14% of runtime after the product-form fix);
    (e) first real arm proposal: fishtank, lr 4e-3 cosine + wd sweep
    {0, 0.01, 0.1} + 30-60k steps vs TinyModel at matched shape — the
    rung-0 question "does a recurrent token mixer grok" is OPEN, with
    the rung-0 answer "the recipe, not the architecture, is the
    current limiter" (training demonstrably works; only the answer
    position is stuck).

- **FOURIER DECOMPOSITION ROUND (feat/fourier, 2026-12-23): THE READOUT
  IN FREQUENCY SPACE — plateau = low-rank Fourier summation + corrupting
  residue; transition = global sharpening.**
  - **The stream, resurrected a third time.** Worktree pruning killed
    results/checkpoints-grok-long/ AGAIN; the regeneration ran on the
    recording host class (laptop, MemoryMax=4G hard cap + swap off, niced,
    detached under the user systemd manager — a foreground-wrapped launch
    is killed at the tool's ~28-min background cap, losing the first
    attempt at step 5750), 4h32m wall. REPLAY GATE PASS: the regenerated
    chronology is byte-identical to results/grok-long.csv (10,419 bytes,
    SHA-256 661ff3db…a30a3, the same hash as the previous resurrection).
    The stream (120 × step-NNNNNN.bin, 253 MB) is parked at the MAIN
    checkout's results/checkpoints-grok-long/ per the standing policy.
  - **Task 1 — the harness**: new dashi-exp module `fourier.rs` + the
    `fourier` subcommand. The OBJECT is the TARGET-ALIGNED ANSWER WAVE:
    w(δ) = response-position logit[(target+δ) mod 97] (the '=' token
    excluded) — alignment is load-bearing: per-probe |F_k| is
    shift-invariant but the absolute-token probe average is FLAT for any
    translation-covariant answer function. Hand-rolled f32 DFT over Z_p
    (twiddle table per residue, positions-ascending accumulation — the
    reduction order is the spec); DftTable gates: pure-frequency → one
    bin pair, DC, Parseval (f32 tol), full-inverse roundtrip. Analyses:
    coherent (DFT of the probe-mean wave) + incoherent (mean per-probe
    power) spectra; Nanda-style restricted loss/accuracy under the
    checkpoint's global best-k frequency ranking; the error-offset
    distribution's own DFT; the mean wave per checkpoint. Probe set =
    the inspection round's mixed_probe_pairs (500 val pairs, seed
    0x1AF_D05E); replay gate extracted into inspect::replay_gate and
    shared. Every output is a pure function of (recorded seeds,
    checkpoint bytes): two full runs on the real stream byte-identical
    on all five outputs. 8 new unit tests (27 in dashi-exp), full
    workspace cargo test green.
  - **Finding 1 — the plateau is a 6-mode approximation whose projection
    beats the model.** Structured power lives in k=24 ≫ k12 > k7 >
    k14/15/17 from step 2k (memorization) onward; k* (bins needed to
    come within 0.05 nats of full CE) = 6-7 at the plateau. The
    restricted-accuracy crossover: best-10-bin reconstruction = 81.4%
    argmax accuracy at step 30k vs the model's own 44.0% — the low-rank
    component is a far better summation than the argmax reveals; the
    plateau is a decent approximate-sum circuit wearing a corrupting
    residue. The aligned waves are near zero-mean (DC ≈ 45-65 vs k24
    ≈ 1500-2400) — the answer lives entirely in AC structure.
  - **Finding 2 — the transition is a global SHARPENING, not a frequency
    swap.** k24/12/7 REMAIN the top bins at 50k; what changes is spectral
    SHAPE: top-mode power falls 7× (k24 1531→323 over 37.5k→50k) toward
    the flat spectrum of a delta at δ=0. k* jumps 7 → 10 → 13 → 17 → 21
    → 30 across 39.5k-43k (4× in 3.5k steps after 7.5k near-flat) and
    keeps creeping (35→37) while val acc is parked at 99.6% —
    generalization continues after behavioral saturation. The full wave
    catches up to and then surpasses its own projection (rest_loss at
    k=10 is BELOW full at the plateau, ABOVE it post-transition).
  - **Finding 3 — the ±40/±41 signature is TWO objects.** (a) Fixed
    position bumps: the plateau mean wave has shoulders at exactly
    ±40/±41 (+41: 1.85 logits vs shelf ~1) — the recorded argmax-error
    signature visible directly in the readout; deflated by 45k, with a
    PERSISTENT ±41 residue (0.4-1.6 logits at 45k-50k) the model never
    fully removes. (b) A discrete k=40 RIPPLE: incoherent power at k=40
    runs 2-3× its neighbors k39/k41 (k41 NOT elevated) through the
    plateau, peaks at transition onset (37.5k: 887.7, the checkpoint's
    4th bin), decays to local parity by 50k. The error mass at ±40/±41
    tracks the k40 excess in time (both peak 30k-38k, both collapse by
    43k) — but they are mathematically DISTINCT (a fixed-position bump
    spreads power uniformly across k; a k=40 ripple is a 2.4-token
    oscillation): companions of the same reorganization, not one
    object. The naive "±40/±41 lobes ARE modes k=±40" reading is false.
  - Artifacts: results/fourier-{modes,error-modes,progress,waves}.csv +
    fourier-summary.md (committed, deterministic outputs; 44 checkpoints
    — 2k/10k/20k refs + every 500 from 30k-50k); article
    docs/content/docs/science/fourier-decomposition.md (weight 60).
  - Recorded next follow-ups: (1) bin-40 ABLATION of the plateau wave
    (is the k=40 ripple load-bearing for the error pattern?) — **LANDED
    2026-12-23, feat/fourier2** (see the FOURIER ANALYSIS ROUND entry);
    (2) SVD/rank trajectory of the 128-dim l1.ffn output across the
    window (connect the readout picture to the 79-83% localization) —
    **LANDED 2026-12-23, feat/fourier2** (same entry);
    (3) denser checkpoints through 39.5k-43.5k (bracket the k* jump at
    100 steps); (4) the same decomposition on the parked grok-b512 arm
    (does a no-transition readout carry the k=40 excess?).
- **FOURIER ANALYSIS ROUND (feat/fourier2, 2026-12-23): THE TWO RECORDED
  FOLLOW-UPS — the ripple is FUNCTIONAL, the lobes are INDEPENDENT, the
  transition is DIFFUSE.** Pure analysis over the existing fossil stream
  (read-only; replay gate PASS on both subcommands; two runs each
  byte-identical on every output). Two new subcommands:
  - **`ablate` (dashi-exp/src/fourier.rs)**: per-probe aligned waves →
    DFT → zero one bin → reconstruct, over plateau checkpoints
    20k/30k/37.5k + the 45k null control. Arms: `drop<K>` (all bins
    except K; K ∈ {39, 40, 41, ctrl}), `best10drop<K>` (the checkpoint's
    best-10-bin projection with K excluded), baselines model/full/best10.
    Control bin = median-incoherent-power bin excluding the targets (a
    deterministic stand-in for "a random mid-magnitude bin"). Gates:
    zeroing-a-bin == keep-set-exclusion BITWISE; ablated == wave −
    independent-projection-formula (1e-3); pure-frequency hand-checks
    (drop-40 deletes a pure k=40 wave, leaves pure k=24 untouched);
    end-to-end determinism on a synthetic stream; loud failures on
    missing checkpoints and out-of-range targets. **VERDICT 1: the k=40
    ripple is load-bearing structure, NOT corruption** — dropping it
    WORSENS the plateau reconstruction (acc 44.0→42.0% @30k,
    48.6→46.2% @37.5k; CE +0.14/+0.19 nats) while dropping k=39/k=41/ctrl
    leaves CE slightly BETTER (noise deletion trivially helps; only bin
    40's removal hurts); it ranks 4th-7th among the checkpoint's bins
    and excluding it from the best-10 projection costs −2.8/−3.2 points
    (81.4→78.6% @30k, 82.2→79.0% @37.5k). The transition removes a
    functional component; it does not clean up noise. **VERDICT 2: the
    ±40/±41 lobes are INDEPENDENT of the ripple** — drop-40 leaves lobe
    mass untouched (0.158→0.156 @30k, 0.146→0.134 @37.5k, inside the
    control scatter; the four lobe bins reshuffle ±0.6-1.6 probes by
    phase interaction, the total persists); the lobes live in the broad
    ~39-bin residue the best-10 projection deletes (0.082/0.060). The
    45k null control behaved (ΔCE +0.005, lobes unchanged). The
    corrupting residue is DIFFUSE — the one suspicious bin is the one
    innocent bin. Honest caveats recorded: whole-bin ablation cannot
    separate the 2-3× neighbor EXCESS from the functional baseline
    share (shrink-to-parity variant recorded); controls are
    position-matched, not magnitude-matched (the CE sign pattern bounds
    that confound).
  - **`svd` (NEW dashi-exp/src/svd.rs)**: the l1.ffn SVD/rank trajectory
    over 20k/30k/37.5k/40k/42.5k/45k + consecutive-pair deltas, l0.w_down
    as control, the inspection round's 128-pair probe set, resp + all
    scopes. Machinery: hand-rolled f64 Gram matrix of the smaller
    dimension + CYCLIC JACOBI eigendecomposition (fixed p<q sweep order,
    1e-13 relative off-diagonal tolerance, 60-sweep cap, exit residual
    REPORTED — max 7.7e-14, ≤12 sweeps); effective rank at 0.9/0.99
    cumulative energy; feature-space directions projected through each
    checkpoint's own lm_head (final RMSNorm skipped BY DESIGN — a
    direction has no meaningful RMS) restricted to the 97 sum tokens and
    decomposed with the fourier round's DftTable. Gates: Jacobi vs
    analytic 2×2; known-rank-3 synthetic recovery (in EIGENVALUE space —
    the sqrt amplifies round-off, a first-draft tolerance bug caught by
    the test itself); top-σ cross-check vs POWER ITERATION (500 fixed
    iterations, 1e-8 rel); Gram symmetry + both-sides eigenvalue
    agreement; the known-frequency direction-Fourier plumbing check
    (synthetic lm_head rows = pure k=24 wave → 95%+ share at bin 24);
    end-to-end determinism + loud failures. **VERDICT 3: the weights
    reorganize in SHAPE, not RANK** — l1.w_down eff rank flat through
    the transition (62-65 @0.9, 102-104 @0.99; l0 control 91-93), but σ₁
    falls 3.18→2.21 (−30%) while σ₂/σ₁ rises 0.80→0.99: the
    down-projection EQUALIZES, the weight-side face of the readout's own
    equalization. **VERDICT 4: the activation change is DIFFUSE —
    distributed sharpening, not a directional circuit flip** — resp-scope
    l1.ffn output deltas carry top-1 energy share 0.048-0.059 and eff
    rank 43-47 of 128 at every interval; the all-scope deltas are
    common-mode-dominated (top-1 0.63-0.80) with the MID-transition
    windows the most diffuse (eff rank @0.9 = 8 vs 2-3 pre/post — spread
    then re-compress); corroborating signature: the resp-scope output
    energy DIPS 40% at the 42.5k midpoint (σ₀ 9.1→5.8→11.4 across
    40k→42.5k→45k). **VERDICT 5: the Fourier connection is real** —
    k=12/k=24 are the recurring top bins of the FFN output's top
    directions at every checkpoint (shares 0.03-0.23, mixtures not pure
    modes), and the k=40 ripple is visible in the FFN's OWN basis at
    transition onset (37.5k: the 4th singular direction writes 18.1% of
    its readout power at k=40 — the strongest k=40 alignment anywhere;
    elevated through the 37.5k→42.5k delta directions as the transition
    removes it; background by 45k). The ripple is not a readout-side
    artifact.
  - Artifacts: results/bin40-ablation{,-offsets}.csv +
    bin40-ablation-summary.md, results/svd-trajectory{,-dirfourier}.csv +
    svd-trajectory-summary.md, results/analysis-summary.md (the joint
    honest read + next experiments — shrink-to-parity ablation, denser
    SVD through the transition, the parked b512 arm's spectrum, the ±41
    residue decomposition). Article
    docs/content/docs/science/fourier-decomposition.md extended (the
    ablation + SVD sections, the updated unknowns + next-experiment
    lists). cargo test green workspace-wide (46 dashi-exp tests, +13
    this round: 6 ablation + 7 svd).
- **SCALE LADDER RUNG 1 (feat/rung1, 2026-12-23): TinyMLM — THE
  SCHEDULE ARMS. THE CHANCE CEILING IS BROKEN (rung 0's recipe verdict
  CONFIRMED) — and the wd sweep's two points find OPPOSITE FAILURE
  MODES: wd0 memorizes stably without generalizing; wd01 never
  memorizes, climbs to 20.4% val through an unstable excursion regime,
  then COLLAPSES catastrophically back to uniform at step 30,000.** The
  recorded rung-1 recipe ran as two fishtank arms (concurrent with
  round 5's batch arms, 4 GB caps, niced, deadline-capped), each
  det-gated at its own config first (2×300 steps, bit-identical PASS,
  0.264 s/step):
  - `grok-tinymlm-cos-wd01`: `--model tinymlm --lr 0.004
    --lr-schedule cosine --warmup 500 --lr-min 1e-5 --wd 0.1 --frac 0.4
    --batch-size 64 --steps 45000 --eval-every 250` (~765 epochs; the
    cosine horizon is the run's own 45k steps — the paper §6.4 recipe);
  - `grok-tinymlm-cos-wd0`: the same with wd 0 — the sweep's second
    point; the wd-grokking coupling is the question.
  - **wd0 VERDICT — MEMORIZE-WITHOUT-GENERALIZE, STABLY**: train acc
    88% by 5,000, ≥99% at 16,250 (276 epochs — 9.3× TinyModel's 1,750
    at the same task/shape), absorbing from there on; final train
    100%/CE 0.00007, val acc 15.0%, val CE 11.28 (extreme overfit, the
    memorize-without-generalize state). Rung 0's "stuck at 1%" was a
    RECIPE artifact — same architecture/task, plus schedule + 4× lr,
    and the ternary lattice memorizes fine.
  - **wd01 VERDICT — THE EXCURSION REGIME AND THE COLLAPSE**: wd 0.1
    suppresses the memorization basin entirely (train never reaches
    99% — the analyzer reports "memorization step: none"); from
    ~11,000 the arm climbs through a violent oscillation whose
    envelope rises for 19k steps to **val acc 20.4% / train acc 24.5% /
    val CE 2.20 @ 29,750** — BELOW the 2.4-3.1 band where TinyModel
    S-curves ignite. At step 30,000 (lr ≈ 1.03e-3) the model falls off
    a cliff: one 250-step eval interval takes train CE 2.06 → 4.61
    (uniform), and it stays PINNED at chance for the remaining 15k
    steps as the cosine decays. A catastrophic un-learning event —
    plausibly a ternary code-flip avalanche (the 262k codes are one
    discrete global state) — recorded bit-replayable, with the
    every-500-step checkpoint stream spanning the whole
    rise-and-collapse window (the collapse-window fossil record).
  - **THE wd COUPLING FLIPS SIGN BETWEEN ARCHITECTURES**: TinyModel
    needs wd 0.1 to grok (0.01 parks); TinyMLM at this recipe gets
    MORE val structure from 0.1 (peak 20.4% vs 15.0%) but at a dose
    the lattice cannot hold — its basin is unstable; wd 0 holds the
    stable-but-non-generalizing solution. Two-point verdict: 0 too
    little, 0.1 too much; the interesting wd is between, and the
    margin is thin.
  - Fishtank TinyMLM calibration (capacity planner): **0.200 s/step**
    at B=64 under four-way concurrent load (45k steps in 2h30m/2h31m
    per arm).
  - Artifacts: results/grok-tinymlm-cos-{wd01,wd0}.{csv,log,stdout.log},
    results/grok-detgate-tinymlm-cos-{wd01,wd0}.txt; checkpoint
    streams (90 × 2.2 MB per arm) stay on fishtank.
  - Recorded next rung: (a) intermediate wd 0.01 + a wd-warmup variant
    at the same schedule (the sweep brackets a sign flip); (b)
    COLLAPSE-WINDOW INSPECTION — the wd01 29.5k-30k checkpoints are a
    fossil record of catastrophic un-learning, exactly the
    dashi-trains-tempura-inspects loop's subject (the TinyMLM inspect
    harness is the prerequisite; feat/loop's is TinyModel-specific);
    (c) the paper's untried recipe levers (int8 activation
    quantization, lr halving); (d) longer-horizon cosine at wd 0.01 —
    does a stable-generalizing basin exist for the
    recurrent-plus-ternary mixer on this task at all.

- **SCALE LADDER RUNG 2 (feat/arms10, 2026-12-23): TinyMLM — THE wd-SWEEP
  MIDDLE POINT + THE lr-HALVING LEVER. BRACKET VERDICT: wd 0.01 =
  MEMORIZE-WITHOUT-GENERALIZE at ~20% val, STABLY — no collapse, no
  grokking; the three-point wd bracket is COMPLETE with NO
  stable-generalizing basin anywhere on it, and the paper's lr-halving
  recipe lever is a recorded NEGATIVE at this wd.** Two more fishtank
  arms, run concurrent with the round-5 b512 arms (same discipline: 4 GB
  caps, niced, det-gate per arm ON fishtank first, 2×300 steps
  bit-identical PASS; host+arch provenance in the manifests,
  fingerprint 0x4558c3d239152736 — the bit-class host pair):
  - `grok-tinymlm-wd001` — rung-1 follow-up (a)'s first half: the
    recorded rung-1 recipe at the sweep's missing middle point —
    `--lr 0.004 --lr-schedule cosine --warmup 500 --lr-min 1e-5
    --wd 0.01 --frac 0.4 --batch-size 64 --steps 45000 --eval-every
    250` (~765 epochs).
  - `grok-tinymlm-halve-wd001` — rung-1 follow-up (c)'s halving half:
    the same config with `--lr-schedule halving --halve-every 5000`
    (lr 0.004 stepwise-halved to the 1e-5 floor by 45k).
  - **wd001 VERDICT — THE MEMORIZE BASIN HOLDS AND DRIFTS**: train ≥99%
    at step 16,250 — the SAME eval step as wd0 (wd 0.01 does not delay
    memorization at all under this recipe; wd 0.1 suppresses the basin
    entirely) — then a SLOW, NOISY val-acc climb 15.3% → 20.6% over the
    remaining 29k steps (peak 20.9% @ 43,750; STILL RISING at the 45k
    cutoff; 250-step deltas stdev 0.9 pts — drift, not the wd01 arm's
    violent-excursion oscillation class). Final train CE 0.000229 /
    acc 1.000; val acc 20.63% but val CE 8.67 ≈ 1.9× uniform
    (ln 97 ≈ 4.57): the val win is OVERCONFIDENT-MEMORIZER structure,
    not the calibrated climbing state the wd01 arm briefly held at its
    own 20.4% peak (val CE 2.20 there). NO collapse (the wd01 arm's
    step-30k cliff never comes — the basin is stable at wd 0.01) and NO
    grokking (analyzer: "generalization step: none", "GROKKING
    SIGNATURE: NOT observed").
  - **halve-wd001 VERDICT — FASTER MEMORIZATION, LESS STRUCTURE: the
    lr-halving lever is NEGATIVE at wd 0.01**: memorization fires EARLY
    at 10,250 (lr has halved twice → 1e-3; the decayed-lr arm locks the
    lattice in ~6k steps sooner than cosine) but the val climb is WORSE:
    13.13% final (vs 20.63%), peak 13.7% @ 38,000, val CE 9.70. The
    sustained high-lr stretch under the 45k cosine horizon is what buys
    the val structure; rapidly-decayed lr reproduces the wd0 arm's
    flat-memorizer shape (13% vs wd0's 15%) minus the drift. The
    schedule and wd levers are NOT independent knobs — both act on the
    same memorize-vs-explore balance (lower noise → earlier, shallower
    memorization), from opposite sides.
  - **THE THREE-POINT wd BRACKET (cosine recipe, mod-97 addition, frac
    0.4, B=64, 45k steps)**: wd 0 = memorize stably, val 15.0% flat;
    wd 0.01 = memorize stably, val drifting to 20.6%, no collapse; wd
    0.1 = never memorizes, unstable excursion to 20.4% (val CE 2.20 —
    the sweep's only CALIBRATED 20%) then catastrophic collapse to
    uniform at 30k. **No point groks and no point holds a
    stable-generalizing basin** — rung 1's "the interesting wd is
    between" hypothesis is REFUTED in its hopeful reading: the middle
    does not interpolate the wd01 excursion, it joins wd0's basin with
    a wd-pressure val drift on top. And the peak-val-acc comparison
    (20.4 vs 20.6) MISLEADS across arms — the two 20%s are DIFFERENT
    STATES (calibrated-climbing vs overconfident-memorizer, val CE
    2.20 vs 8.67); bracket comparisons must carry the CE alongside the
    acc.
  - Fishtank calibration: 0.199/0.199 s/step @ TinyMLM-B64 under
    four-way concurrent load (2h29m per 45k arm) — matches rung 1's
    0.200 point.
  - Artifacts: results/grok-tinymlm-{wd001,halve-wd001}.{csv,log,manifest},
    results/detgate-arms10-tinymlm-{wd001,halve-wd001}.txt,
    results/arms10-tinymlm-{wd001,halve-wd001}.stdout.log; checkpoint
    streams (every 500 steps; wd001's spans the memorize-and-drift
    window) stay on fishtank (regenerable from config lines).
  - Recorded next: (b) COLLAPSE-WINDOW INSPECTION (rung-1's fossil
    record, plus wd001's memorize-drift stream as the stable-basin
    control arm); (c)'s int8 activation quantization half; (d) REFINED —
    the wd001 drift was still rising at 45k, so a 90k-step cosine at
    wd 0.01 is the cheap "does the drift ever ignite" probe; rung-1
    (a)'s wd-warmup variant remains untested. The two B=512 arms of
    the same launch (b512-cross, b512-lin8 — round 5's "b512 crossing"
    and "linear 8× lr rescale" follow-ups) were still RUNNING at this
    entry; their analysis lands as its own round.

- **docs site**: Zola + adidoks (theme submodule, same as tempura),
  16 pages / 7 sections of teaching curriculum; `zola build` green locally,
  pages.yml deploys on docs/** pushes.

## Open items (do not assume done)

- **DECISION PENDING (2026-12-23, coordinator flagged)**: tempura's
  AGENTS.md moved from the flat "strongest proof everywhere" mandate
  to a RISK-TIERED model (Tier 0 full battery for state machines/wire
  formats/invariant-bearing structs; Tier 1 reference-gated for
  kernels/forwards; Tier 2 bisect+probe for perf/plumbing; a tracked
  verification-debt backlog replaces silent deferrals — see tempura's
  AGENTS.md "Formal Verification" section). dashi still carries the
  OLD flat mandate. The owner hasn't decided whether dashi mirrors
  the tiering. A new session should ASK before shipping either way;
  the coordinator's recommendation was to mirror it.
- **Kani round-10 window — COMPLETE, CROSS-ARCH (2026-12-23)**: the 12
  staged harnesses from the tinymlm/lrsched/store rounds, run under
  Kani 0.68/CBMC 6.11/CaDiCaL on BOTH hosts (fishtank x86 + gx10-a772
  aarch64), exact check-count parity where both ran:
  - dashi-opt crate (adamw + 4 schedule): 5/5 PASS as-staged, both
    hosts (46 s/50 s).
  - ternarize: PASS as-staged both hosts; ternary accumulate/
    transpose/weight-grad: FAIL as-staged at unwind(8) (16-iter setup
    loops, unwinding assertion), PASS at unwind(20) both hosts (28 s/
    39 s).
  - mlgru forward+backward: FAIL at (8) and (20); **PASS at unwind(84)
    BOTH hosts** (0/810 checks, 7 unreachable; 4108 s x86 / 9189 s
    aarch64).
  - magic-dispatch (dashi-exp) ×3: PATHOLOGICAL — as-staged the
    harnesses carry no annotation so CBMC never gets a bound
    (unbounded symex, 2900+ unwinding iterations; snapshots in
    asstaged-*-pathology-snapshot.txt); at --default-unwind 300 the
    256-byte-fill symex EXCEEDS 48G and dies at its own cap
    (journal-confirmed kernel oom-kill) — the canonical fix is harness
    RESTRUCTURING (smaller fixtures + explicit annotations), recorded;
    do not brute-force with larger caps.
  - CANONICAL FIXES COMMITTED (3f915fd): ternary unwind(20), mlgru
    unwind(84), each with the measured bound + do-not-lower comment.
  - Runbook notes: the 48G cap was needed just for goto-cc LINKING
    (33.4 GB anon-RSS at 32G OOM'd); long runs must launch as systemd
    SERVICE units, not `--scope` (a scope died with its caller's ssh
    session mid-run; the service relaunch survived). Logs:
    ~/kani-logs-r10 (fishtank), ~/dashi-kani-logs-gb10 (a772).

## Host state (2026-12-23, for a fresh session's pre-flight)

- **Laptop**: main checkout at 7145ce4, clean, single worktree (all
  branches merged + pruned). Checkpoint streams on disk (git-ignored,
  regenerable): checkpoints-grok-long (253 MB, the fossil record —
  every-500-steps through the transition), checkpoints-tinymlm-{smoke,
  lr1e2,wd0} (39 MB). Verus works here (capped); Kani BANNED here.
- **fishtank**: dashi clone at ca6d065 (== main, pulled + rebuilt for
  the probe90k arm; scratch dirs arms10-work/, rung1-arms/,
  probe90k-work/ + results-fishtank/ hold the arm CSVs/logs/stores —
  regenerable; the committed copies are in the repo's results/, the
  90k store adds 497 MB). Kani toolchain at ~/kani-0.68-root/ (isolated;
  tempura's 0.67 driver untouched at ~/.cargo/bin/cargo-kani).
- **gx10-a772**: dashi clone at ~/kani-dashi/dashi @ fc88de7 (pull
  before use; sibling tempura clone at ~/kani-dashi/tempura —
  bundle-synced, not a git repo). Kani logs at
  ~/dashi-kani-logs-gb10/ (24 MB). The dashi-inspect300-a772.service
  was deliberately stopped (box-protection: the 48G-capped
  inspect-unwind300 grind pushed available memory to 3.3 Gi — the
  verdict was already established by its x86 twin). d33b still
  off-limits per tempura's standing rule unless the owner re-confirms.
- **GB10s**: all three available per the owner (2026-12-21) but check
  load first — they run tempura's TP work. Bundle-sync only (no
  GitHub SSH); HTTPS egress works (crates.io, GitHub releases).
- **Cross-host fingerprint**: fishtank == laptop ==
  0x4558c3d239152736 (glibc 2.44; the canary is rustc-independent) —
  the pair is BIT-CLASS for replay. The GB10s are a DIFFERENT class
  (aarch64).
  The prior 13/13 cross-arch window (2026-12-22) stands unchanged:
  PASS on x86_64 (fishtank) AND aarch64 (gx10-a772), same-toolchain
  (Kani 0.68.0 / CBMC 6.11.0 / compiled-in CaDiCaL 3.0.0), EXACT
  check-count parity on every row (e.g. 413/449/819/757/751 checks,
  always 7 unreachable) — identical goto-program structure and verdicts
  across architectures. The full aarch64 sweep: ~33 min wall, serialized,
  peak RSS 2.6 GB vs the 32G cap, node memory never below 78 Gi free. One
  apparent divergence resolved as 0.67-era instrumentation drift, not an
  arch difference: the old x86 multi_head record (777/8) was 0.67-era;
  the 0.68 control on BOTH arches reads 751/7 — all 13 x86 results are
  now 0.68-on-record (multi_head under 0.68/CaDiCaL: 455 s vs 5195 s
  under 0.67/MiniSAT — the recorded 11x solver effect). Zero failures,
  zero OOB, zero NaN counterexamples on either arch — consistent with
  the entire round history: every failure ever observed was the CBMC
  expf-model subrange limit at over-canonical bounds, never a kernel
  bug. GB10 runbook (bundle-sync incl. the SIBLING FULL tempura
  requirement, isolated installs, cgroup memory.peak) in AGENTS.md.
  Logs: a772 ~/dashi-kani-logs-gb10/, fishtank ~/dashi-kani-logs/
  (x86068-*).
- ~~`TrainableLayer` impls for the remaining blocks + first model assembly
  (tiny transformer).~~ CLOSED across feat/blocks (Linear, RmsNormBlock,
  embedding / SiLU-GLU / softmax-CE free kernels) and feat/model (the
  attention block + the first model: TinyModel with loss, hand-wired
  backward and the training loop, gated).
- ~~Corpus pipeline beyond sharding: tokenized docs → deterministic batches,
  per-token loss chronology, dense checkpoint schedule.~~ CLOSED on
  feat/corpus (2026-12-21): `TokenCorpus`/`CorpusBatcher` (dashi-data) +
  `LossChronology`/`StepRecord`, `TinyModel::loss_per_position`, `DSHK`
  checkpoints with `CheckpointSchedule`, and `train_with_capture` — all
  gated, see the Verified state entries.
- ~~First science target: grokking on modular arithmetic at ~1-10M params,
  full trajectory capture, analyzed through tempura's trace machinery.~~
  PILOT LANDED 2026-12-22 (feat/grok, dashi-exp); ROUND 2 LANDED
  2026-12-22 (feat/grok2): the grokking TRANSITION IS RECORDED —
  generalization step 42,500 in the 60k-step wd=0.1 arm (val 41-48%
  plateau → 90% at 42.5k → 100% at 60k, train 100% throughout; first
  30k bit-identical to the pilot arm). The frac-0.3 arm is a recorded
  negative (plateau moved DOWN to ~31%). INSPECTION ROUND LANDED
  2026-12-22 (feat/loop): the lost stream regenerated byte-identically
  (replay gate PASS) and dissected — NOT a carry-switch; the change
  concentrates in l1.ffn; attention stable; plateau = uniformly
  approximate summation with a ±40/±41 error signature (see the
  INSPECTION ROUND entry above). ROUND 3 LANDED 2026-12-22
  (feat/batch): the B=512 arm — the transition is NEITHER epoch- nor
  step-driven (no transition through 1,361 epochs = 1.9× B=64's 723;
  val-loss precursor absent at matched steps; batch size is an active
  variable in the dynamics; see the ROUND 3 RESULT entry above).
  ROUND 4 LANDED 2026-12-23 (feat/scaling, fishtank): the
  batch-scaling arms — B=128 FIRED at 21k steps (714 epochs,
  epoch-matched to B=64's 723), B=256 FIRED at 17.5k steps (1,190
  epochs — the law bends, local exponent 1.02 → 0.26), and the √8
  lr-rescale at B=512 restored the val-loss precursor (4.93 → 3.20
  monotone vs flat 4.00 fixed-lr) without the transition firing inside
  12k steps (en route, extrapolated ~5-7k steps out); a critical batch
  sits between 256 and 512 at fixed lr; see the ROUND 4 RESULT entry
  above. FOURIER ROUND LANDED 2026-12-23 (feat/fourier): the readout
  decomposition — plateau = 6-bin Fourier approximation + corrupting
  residue (the best-10-bin projection is 81% vs the model's 44% argmax
  at 30k), transition = global sharpening (k* 7 → 35, spectrum
  equalizes toward a delta, k24/12/7 conserved), ±40/±41 = a
  fixed-position bump + a discrete k=40 ripple the transition removes
  (see the FOURIER DECOMPOSITION ROUND entry above). ROUND 5 LANDED
  2026-12-23 (feat/rung1, fishtank, the overnight round): B=384
  TRANSITIONED at 19,000 steps (1,938 epochs — the critical batch
  narrows to (384, 512), the bending law's fourth point) and the
  b512 √8-lr extension was truncated MID-S-CURVE at 15,500 steps
  (ignition recorded at ~15.3k, val 45→55% in one eval interval — the
  17-19k extrapolation confirmed in flight; 12k prefix congruence
  bit-verified). The TinyMLM rung-1 schedule arms ran in the same
  round: the chance ceiling is BROKEN (wd0 memorizes stably; wd01
  climbs to val 20.4% then collapses to uniform at step 30k); the
  FIRST CROSS-HOST FINGERPRINT data point landed with it (fishtank ==
  laptop, confirmed by a byte-identical cross-host replay — the pair
  upgrades to BIT-CLASS); see the ROUND 5 + RUNG 1 entries above.
  Remaining recorded follow-ups: the b512 crossing itself and the linear
  8× lr rescale (IN FLIGHT 2026-12-23 — the feat/arms10 launch's
  b512-cross and b512-lin8 arms, still running at the rung-2 write-up;
  their analysis lands as its own round), B=448 if the bracket needs
  tightening, the TinyMLM rung-2 items — intermediate wd 0.01 + lr
  halving CLOSED (feat/arms10, see the RUNG 2 entry), collapse-window
  inspection of the wd01 fossil record (plus wd001's memorize-drift
  stream as the stable-basin control), int8 activation quantization,
  wd-warmup, ~~the 90k-step wd-0.01 ignition probe~~ CLOSED 2026-12-24 (probe90k,
   dashi #1 — NEGATIVE: the drift never ignites; the bracket's negative
   is final at this recipe, see the PROBE90K RESULT entry) — the bin-40 ablation, the l1.ffn SVD/rank
  trajectory, full-batch on
  smaller-p, and a wd sweep.
- ~~TLA+ model of the DP step protocol (conservation: each gradient batch
  combined and applied exactly once per step; no double-apply; the
  tempura KvTransfer pattern).~~ CLOSED on feat/tla (2026-12-21):
  `DpStep.tla` — safety + liveness TLC-clean at N=2/3, non-vacuity via
  three broken companions; see the Verified state entry.
- ~~Verus modules (optimizer invariants, shape algebra) + drift detection,
  mirroring tempura's verus-verified/ discipline.~~ CLOSED on feat/verus
  (2026-12-22) — see the Verified state entry. The round-1 recorded
  follow-up — the backward-pass shape algebra (matmul/attention adjoint
  extents) + view_by_name — CLOSED on feat/verus2 (2026-12-22):
  `backward_shapes.rs` (50 proofs) + `view_by_name.rs` (13), 139 total,
  all verified; see the Verified state entry.
- GPU path on the GB10s: **cutile JIT probe COMPLETE — GO (2026-12-22,
  gx10-a772, all isolated)**. Evidence chain: nvcc 13.5 sm_121 device smoke
  PASS (GB10 reports sm=12.1; tileiras ships in the toolkit); cold-cache
  cutile JIT compile+launch PASS (`fused_mul_add` compiled via tileiras
  for the local device, checksum verified, 1.97 s); corroborating
  production evidence — tempura's tp-gpu2/ROUND-33 effort ALREADY
  compiles cutile for sm_121 on a772 (27 CUTILECUBIN entries, same
  morning). Contrast refined: `sm_120a`-suffixed PTX is REJECTED on
  sm_121 (as predicted), but tempura's plain `.target sm_120` PTX
  (q4k/q6k GEMV, mma128, mmq, streamk — the majority) LOADS and
  EXECUTES via driver JIT — a compatibility path only: trivial-data
  proof, no numeric validation, nothing tuned for GB10. Avoid the
  oxide-gemv/rustc-codegen-cuda backend (not probed, heavyweight).
  NEXT (recorded, greenfield): the training path needs backward passes
  in the cutile DSL (fwd+bwd kernels compile-at-runtime for sm_121 —
  proven), plus gradient accumulation and optimizer plumbing;
  sm_121-vs-5090 throughput unmeasured. Probe artifacts: ~/cutile-probe
  on a772 (pruned to source-only ~236 KB per the storage budget — the
  cutile-smoke seed crate, nvcc smoke, and the 5 PTX variants kept). NOTE: tempura's AGENTS.md still carries
  two stale claims the probe tripped over — "origin/main does not build
  on aarch64" (the port IS merged, 33875ca) and an unnuanced sm_120a
  warning; its owner session should refresh them.
- Cross-node DP: tp-ring `nixl` feature arm (NIXL 1.5.2 + UCX verbs stack at
  ~/.local/{nixl152,ucx123ib} on 9b99/a772) and/or the pure-Rust uverbs
  transport (tempura: 11.95 GB/s proven) — the real 3-node experiment arms.
- **Provable capacity planner (backlog, 2026-12-22)**: config in →
  (a) a VERIFIED cost envelope — per-step FLOPs, peak-memory bounds and
  collective byte volumes proven (Kani/Verus) against the actual op
  sequence, not estimated (building blocks landed: the Verus round-2
  shape algebra determines backward buffer extents; tp-ring's
  2(N−1)/N×params byte theorem; fixed-shape batches make per-step cost
  workload-exact); (b) calibrated wall-time — per-BOM efficiency factors
  from a bench suite (tempura's bench discipline is the template), error
  bars from systems variance only; (c) cached steps-to-target from the
  deterministic experiment archive — Layer-3 facts are exact-per-config,
  reusable forever, never re-measured. Turns the verification stack into
  an operational deliverable (fleet packing with provable memory
  envelopes, replay-based infra regression gates, retry economics).
  Depends on the item below.
- **The store proper: content-addressed chunks (backlog, 2026-12-22;
  DSHK v2 + fingerprint + BOM manifests — the round-1 components —
  LANDED feat/store; the BRANCH PRIMITIVE + the grokking arms' v2
  stream LANDED feat/store2, 2026-12-23, see the TRAJECTORY STORE
  ROUND 2 entry)**: what remains builds on resume AND branching. The branch primitive:
  within one run determinism makes the trajectory a LINE (no possibility
  tree); across runs a DAG emerges — identity edges (re-runs are
  bit-identical, dedup for free under content addressing), step-1
  branches (today's arms: wd/tf/batch deltas act on the first update),
  and step-N branches (the scientific instrument: "branch from
  checkpoint X, change one variable" — e.g. from the grok-long
  step-37.5k pre-transition fossil; RESUME makes this cheap now).
  Branch = (parent checkpoint, config delta, branch step), provenance
  carried in every artifact; prefix-sharing dedup only pays once step-N
  ablations exist — **the primitive itself is now LIVE (feat/store2):
  `--resume <resume-N.dshk> --parent-manifest <manifest>` plus changed
  flags, the citation in the segment's manifest, the demo gated
  end-to-end**. Needed for the capacity planner's retry economics,
  long arms on preemptible hosts, and the transition-branching
  experiments the inspection round will motivate.
  REFINEMENT (2026-12-22, git-for-trajectories design): content-addressed
  CHUNKS (hash-named; re-runs dedup free — verified by the grok-wd01/
  grok-long prefix identity; corrupted chunks fail their own hash —
  the record self-verifies); the RECIPE LEDGER (parent hash, config,
  seed, step range, HOST CLASS — libm makes rebuild host-class-critical
  or the graph silently forks) is the durable record and fits IN GIT
  (committed, bytes per chunk); the chunk BYTES ARE A CACHE — prunable/
  offloadable at will because chunks are pure functions of their
  recipes. Prune-with-rebuild is LOSSLESS (unlike git, where objects
  are irreducible authorship): pruning by current interpretation risks
  only compute, never truth — even a wrongly-pruned contradiction is
  rebuildable. The DATASET is content-addressed too (an input of the
  deterministic function, pinned in the recipe). No merges (trees
  only); diffs computed on demand, never stored. Prior art (DVC/MLflow/
  W&B) offloads but never prunes-and-rebuilds — regenerability is the
  dashi-specific mechanism. Rebuild economics come from the capacity
  planner's calibrated numbers (which chunks are cheap to prune).
  BOM DISCIPLINE (2026-12-22; the round-1 core LANDED feat/store —
  launch-time manifests + fingerprint + fail-closed replay gate, see the
  TRAJECTORY STORE ROUND 1 entry): the full hardware+software BOM (CPU
  model + FEATURE SET, glibc build, kernel, rustc, Cargo.lock, tp-ring
  commit; GPU: driver/CUDA/sm-arch/JIT versions; verification tool
  versions; dataset hash) is emitted BY THE DRIVER AT LAUNCH into the
  run manifest — never reconstructed afterward; the MODEL CARD carries
  only the identity hash + class fingerprint + a ledger pointer. The
  FINGERPRINT CANARY (fixed libm+kernel battery, hashed) is the
  store's first component: the BOM is the debuggable claim, the
  fingerprint is the empirical test of host-class equivalence. In
  dashi the BOM is FUNCTIONAL, not documentary — an incomplete
  manifest fails the replay gate, so completeness self-enforces.
  STILL OPEN from this design: the remaining BOM fields (CPU model +
  feature set, kernel version, Cargo.lock hash, tp-ring commit, GPU
  rows), the model-card layer, and input retrievability (retrieval
  paths or archives in the ledger — today's manifest hashes the
  dataset but does not record where to retrieve it).
  CLASS SEAMS (2026-12-22; seam RECORDING landed with the resume
  manifests): a run may change host class only via
  interruption+resume (a live process never changes class under you).
  Seams are LEGAL but must be recorded as the recipe's per-SEGMENT
  class map; a seam makes the run a new experiment identity, and
  milestones after it are BAND-class facts, not bit-class. Default:
  resume on the same class; a forced seam is a downgrade in claim
  precision. Heterogeneous DP worlds: the RANK-CLASS MAP is part of
  experiment identity (alongside world size) and such runs replay only
  on their own heterogeneous shape — argues for class-homogeneous
  fleets by default. A recorded seam doubles as a deliberate
  perturbation-robustness experiment (a ULP kick at step N). GPU
  classes carry their own fingerprint (GPU model + JIT versions).
  FLEET DISCIPLINE (2026-12-22): heterogeneity ACROSS roles and
  independent experiment families is a win (mutual verification — the
  cross-arch check-count parity caught the 0.67 instrumentation
  drift); homogeneity WITHIN a trajectory and within bit-compared
  arms. Speed asymmetry inside one DP world: unequal but FIXED data
  partitions (gradient buffers stay equal-sized, tp-ring symmetric;
  the partition is a recorded recipe parameter) — ADAPTIVE
  repartitioning imports wall-clock timing into the trajectory and is
  banned (calibrate once, pin, record). Precision is a config axis
  (recorded dtype policy, quality-gated arms — tempura's fp8-sim
  negative result is the standing caution), never a silent host
  property. The capacity planner's per-class calibration makes host
  assignment rational.
- **SCALE LADDER (post-inspection roadmap, 2026-12-22 — estimates are
  HAND-COMPUTED with wide error bars; the capacity planner replaces
  them with measured numbers FIRST)**. The model family: **Ternary MLM**
  (arXiv:2406.02528 — MLGRU recurrent token mixer + ternary {-1,0,+1}
  FFN, BitNet-style QAT with latent weights + STE): the
  maximal-verification architecture — ternary weight path is
  integer-decidable (Kani's showcase class), the element-wise
  recurrence pins fewer reduction orders and has no KV cache, the
  discrete weight space makes interpretability combinatorial-exact,
  and the memory claims (61% train / >10x inference) are exactly what
  a provable cost model should certify. THE LADDER: (0) TinyMLM at
  science scale vs TinyModel on mod-97 — does a recurrent token mixer
  grok, and where? — **RUNG 0 LANDED 2026-12-22 (feat/tinymlm): the
  architecture + kernels + harness flag + det-gates + two recorded
  arms; trains (easy structure learned) but the answer position stays
  at chance through 3k steps at both recorded lrs — see the SCALE
  LADDER RUNG 0 entry; the grokking question is OPEN pending the
  lr-schedule arms**; (1) 100M × 20B tokens ≈ 1.2e19 FLOPs ≈ 1-3 days
  fleet; (2) 370M × 30B ≈ 6.7e19 ≈ 1-3 weeks — the FLAGSHIP: the
  largest bit-deterministic, fully-provenanced ternary model ever
  trained, the program's scale-transfer test; (3) 1B × 50B ≈ 3e20 ≈
  campaign-scale (1-3 months). Fleet ceiling ≈ 150-250 TFLOPS
  sustained (5090 ~100-150 + 3× GB10 at a guessed 20-40% of their
  ~60-125 peak under greenfield cutile kernels — MEASURE before
  trusting any rung's wall-time). THE CHAT-USABLE CLIFF is ~2 OOM
  beyond the fleet: 1.5-3B ternary × ≥1T tokens ≈ 9e21-3.6e22 FLOPs ≈
  ~5 fleet-years, or roughly $0.5-1M rented — recorded as the
  explicit NON-GOAL (rental remains the path if ever wanted;
  provenance just pins the rented host class). DATA: a faithful
  100-500B-token slice of Granite's disclosed mixture (FineWeb/
  Dolma-class sources, public tokenizer), ~1-1.5 TB on fishtank
  /data — the GB10s (78 GB free) STREAM shards, never store them.
  THE LOOP: dashi exports GGUF in a tempura-supported ternary format
  (TQ1_0/TQ2_0/I2S) and tempura SERVES the artifact — dashi trains,
  tempura inspects + serves, both prove it; quality gates via
  tempura's ppl tooling. DEPENDENCY ORDER: capacity planner →
  deterministic GPU kernel stack (the long pole: MLGRU + ternary
  fwd/bwd in the cutile DSL with hand-pinned reduction orders,
  tempura's deterministic-GPU discipline transferred — months) →
  data pipeline → rung 1.

## Environment notes

- **REPO DIVERGENCE (2026-12-23, needs owner reconciliation — found by
  the scaling round)**: laptop main (@ 9413a6b, rounds loop+batch+
  policy) was never pushed; origin/main carries the fishtank Kani
  session's commits (@ ac2222d "kani: canonical exp-model-safe bounds")
  on top of round 2 only. The two lineages DIVERGE at 4d17c7d (round 2).
  The scaling arms ran on fishtank from a git bundle of feat/scaling
  (local branch `scaling-arms` in the fishtank clone) — the fishtank
  clone's working tree is on that branch, not origin/main. Nothing was
  pushed (per policy). Whoever merges next needs to reconcile BOTH
  lineages (the kani bounds commit is not in the laptop lineage; the
  loop/batch/scaling rounds are not on origin). UPDATE (2026-12-23
  afternoon): laptop main has since advanced again — 6ebf654 "policy:
  watcher discipline" prescribes the BROKEN `pgrep -f` waiter form
  (the arms10 zombie-waiter incident, same day); feat/arms10 carries
  the CORRECTED PID-based text in AGENTS.md — resolve that hunk toward
  feat/arms10, not 6ebf654.
- tempura main's aarch64 port IS merged (33875ca) — tempura's AGENTS.md line
  claiming otherwise is STALE; dashi depends on tp-ring only, which builds
  everywhere by design (engine-independent).
- All three GB10s are available for dashi work per the owner (2026-12-21);
  observe the single-instance + memory-check rules, and the tempura repo's
  own constraints when its jobs are running.
