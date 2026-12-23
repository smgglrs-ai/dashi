# Analysis summary — the two recorded follow-ups (feat/fourier2)

Both analyses run over the fossil stream (`results/checkpoints-grok-long/`,
120 checkpoints, replay gate PASS — the recorded chronology regenerated
byte-identically) with the fourier round's probe discipline. Every output is a
pure function of (recorded seeds, checkpoint bytes): two full runs of each
subcommand produced byte-identical files on all five outputs. Generated
artifacts: `bin40-ablation.csv`, `bin40-ablation-offsets.csv`,
`bin40-ablation-summary.md`, `svd-trajectory.csv`,
`svd-trajectory-dirfourier.csv`, `svd-trajectory-summary.md`.

## Task 1 — the bin-40 ablation: the ripple is FUNCTIONAL, the lobes are INDEPENDENT

Arms: `drop<K>` = the all-bin reconstruction with bin K zeroed (the projection
complement, gated bitwise + against an independent from-the-wave formula);
controls drop the neighbors k=39/k=41 and a deterministic mid-magnitude bin
(median incoherent power, per checkpoint: k=32/k=47/k=2/k=26). `best10drop<K>`
= the checkpoint's best-10-bin projection with K excluded. Checkpoints: 20k,
30k, 37.5k (plateau) + 45k (post-transition null).

**Verdict 1 — the k=40 ripple is load-bearing structure, not corruption.**
Dropping bin 40 WORSENS the plateau reconstruction: accuracy 44.0% → 42.0% at
30k and 48.6% → 46.2% at 37.5k, restricted CE +0.143/+0.189 nats — while
dropping k=39, k=41 or the control bin leaves accuracy unchanged and CE
slightly BETTER (removing noise bins trivially reduces CE; only bin 40's
removal hurts). Inside the best-10-bin projection the same story: k=40 ranks
7th (30k) and 4th (37.5k) among the checkpoint's bins, and excluding it costs
the projection −2.8/−3.2 points (81.4% → 78.6%, 82.2% → 79.0%); the other
targets are not in the top-10 at all (their best10drop arms are byte-identical
to best10). The ripple is a genuine component of the plateau's
approximate-sum readout — the transition later REMOVES a functional part, it
does not clean up noise.

**Verdict 2 — the ±40/±41 lobes and the ripple are confirmed independent.**
Removing bin 40 leaves the lobe mass untouched: 0.158 → 0.156 at 30k, 0.146 →
0.134 at 37.5k (inside the neighbor/control scatter of ±0.01). The per-offset
breakdown shows the four lobe bins reshuffle slightly (±0.006–0.016 between
+40/−40/+41/−41 — the ripple's phase interaction) but the total persists. The
lobes live in the broad ~39-bin residue that the best-10 projection deletes
(best10 lobe mass: 0.082/0.060), NOT in bin 40. The recorded suspicion is
confirmed: positional bumps and frequency-localized ripple are companions, not
one object — and the corrupting residue that costs the plateau model half its
argmax accuracy is DIFFUSE, not the ripple.

**Null control behaved:** at 45k the ablation is a near-no-op (accuracy
unchanged at 98.6%, ΔCE +0.005, lobes 0.006 → 0.006) — the ripple is already
gone and the ablation says so.

Honest caveats: the ablation deletes the WHOLE bin-40 content (the 2-3×
neighbor excess plus its baseline share) — a shrink-to-parity variant (keep the
neighbor-level magnitude, preserve phase) would isolate the excess itself; and
the controls are position-matched, not magnitude-matched (no non-answer bin
carries k=40's power). The CE sign pattern already bounds the magnitude
confound: every other dropped bin HELPS CE slightly, only k=40 hurts.

## Task 2 — the l1.ffn SVD/rank trajectory: a DIFFUSE transition, answer modes in the FFN's own basis

Method: singular values via the Gram matrix of the smaller dimension + cyclic
Jacobi (hand-rolled f64, fixed sweep order, 1e-13 relative tolerance — max exit
residual 7.7e-14, ≤ 12 sweeps, everything converged inside the cap; top-σ
cross-checked against power iteration). Checkpoints 20k/30k/37.5k/40k/42.5k/45k
+ consecutive-pair deltas; l0.w_down as the control matrix; the inspection
round's 128-pair probe set.

**Verdict 3 — the weight side reorganizes in SHAPE, not in RANK.** The l1
down-projection's effective rank is flat through the transition (62–65
directions @0.9 cumulative energy, 102–104 @0.99; the l0 control flat at
91–93/120–122). What changes is the spectrum's shape: σ₁ falls 3.18 → 2.21
(−30%) while σ₂/σ₁ rises 0.80 → 0.99 — the down-projection EQUALIZES, the
weight-side face of the readout's own spectral equalization. No rank-1 circuit
flip in weight space; a redistribution.

**Verdict 4 — the transition's activation change is DIFFUSE: distributed
sharpening, not a directional flip.** The response-position l1.ffn output
deltas carry top-1 energy share 0.048–0.059 and effective rank @0.9 ≈ 43–47
(of 128) at EVERY interval — the change the inspection round localized to
l1.ffn spreads across dozens of directions. (The all-position deltas are
dominated by a position common mode, top-1 share 0.63–0.80, eff rank @0.9
3–8; notably the mid-transition windows 30k→37.5k and 37.5k→40k are the MOST
diffuse — eff rank @0.9 = 8 — and the pre/post windows re-compress to 2–3:
the reorganization temporarily spreads, then settles.) A corroborating
mid-transition signature: the response-position output energy DIPS at 42.5k
(σ₀ 9.1 at 40k → 5.8 at 42.5k → 11.4 at 45k) — the FFN output shrinks ~40%
mid-reorganization and rebuilds.

**Verdict 5 — the Fourier connection is real: the answer modes AND the ripple
pass through the l1.ffn output subspace.** Projecting the top-8 feature-space
singular directions through each checkpoint's own lm_head (linear readout, no
final RMSNorm — a direction has no meaningful RMS) and decomposing over Z₉₇:
k=12 and k=24 are the recurring top bins of the FFN output's top directions at
every checkpoint (shares 0.03–0.23; no direction is a pure mode — each writes a
mixture, as expected from a 4-head/2-layer mixing). The k=40 ripple is visible
in the FFN's OWN basis precisely at transition onset: at 37.5k the 4th singular
direction of the response-position output writes 18.1% of its readout power at
k=40 — the strongest k=40 alignment anywhere in the table — and k=40 stays
elevated in the delta directions through 37.5k→42.5k (shares 0.07–0.10) as the
transition removes it. By 45k the output directions' k=40 shares are back at
background. The ripple is not a readout-side artifact: it lives in (or
survives through) the localized sublayer.

## The honest read

The plateau's k=40 ripple is a functional mid-ranked component of the
approximate-sum circuit — not the corruption, and not the lobes. The
transition is a DIFFUSE reorganization of l1.ffn (rank-stable weights
equalizing, activation change spread over ~45 directions, a mid-transition
energy dip) that sharpens the answer modes it already carries and removes the
ripple as a side effect of the same redistribution. What remains unexplained
after this round: the broad corrupting residue itself (what writes the ~39
noise bins?), the ±40/±41 positional lobes (confirmed NOT bin-40 — the fixed
position bump picture stands), and the persistent ±41 residue at 50k.

## Next experiments

1. **Shrink-to-parity ablation** — scale bin 40's coefficients to
   neighbor-level magnitude (keep phase): isolates the 2-3× EXCESS from the
   functional baseline component the whole-bin ablation shows is load-bearing.
2. **Denser SVD through 39.5k–43.5k** (100-step checkpoints): does the
   all-scope delta's diffuse spike (eff rank 8) resolve a sharper structure
   inside the 500-step window?
3. **The parked b512 arm's spectrum** — does a no-transition readout carry the
   k=40 excess and the same FFN-basis alignment?
4. **Decompose the ±41 persistent residue**: which FFN direction(s) write the
   45k–50k residual ±41 shoulders (project the readout residue, not the
   directions, into the FFN basis)?
5. **Per-head/per-position refinement** — centered spectra and per-head
   direction projections; the current top-1 directions mix everything by
   construction.
