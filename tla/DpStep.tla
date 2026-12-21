---------------------------- MODULE DpStep ----------------------------
(*
  Formal model of dashi's data-parallel training step (dashi-train:
  dp_step = GradientCombine then Optimizer::step), modeled after
  tempura's KvTransfer.tla (the declared template).

  Implementation: dashi-train/src/lib.rs (dp_step, RingCombine) over
  tempura's tp-ring collective (tempura/crates/tp-ring). The Rust side
  is gated bit-exact in-process against ring_reference; THIS model
  proves the PROTOCOL, not the float arithmetic: exact integer sums
  abstract the f32 reduction (order-faithfulness of the real ring is
  its own gates' job -- the reduction order IS the schedule there).

  Protocol structure (the ring allreduce, chunk-level):
    N ranks in a ring, succ(r) = (r+1) mod N. Each training step s,
    every rank runs the same sequential program:
      LocalGrad -> ring collective -> CompleteCombine -> ApplyOpt,
    but ranks interleave FREELY across the ring (and may skew by one
    training step: a fast rank can start step s+1's ring while a slow
    peer still applies step s -- in-flight segments are tagged with
    the sender's training step and are folded by the receiver only
    once it reaches that step, tp-ring's seq/tag machinery).
    The collective is 2N-2 global ring steps t = 0..2N-3: the first
    N-1 are REDUCE-SCATTER (receiver ADDS the arriving chunk), the
    last N-1 are ALLGATHER (receiver COPIES). At ring step t rank r
    sends chunk (r - t) mod N (tp-ring schedule.rs send_chunk). The
    load-bearing dependency: the send of step t is enabled only after
    the fold of step t-1 (the fold of t-1 is what delivers the last
    contribution to the chunk sent at t) -- this single guard
    reproduces the ring's pipeline; everything else (who owns which
    reduced chunk, when AG copies may overwrite RS partials) emerges
    and is what TLC checks.
    A rank whose sends AND folds are all done holds the complete
    combined gradient (every chunk's exact sum) and may apply its
    deterministic optimizer, which consumes the buffer and advances
    the rank to the next training step.

  Safety invariants (checked by TLC):
    - TypeOK, Conservation : every rank combines exactly one gradient
        batch and applies exactly one optimizer update per training
        step; the step counter advances exactly at apply.
    - NoEarlyApply          : the combine barrier is a precondition of
        apply; a "Combined" buffer has every ring step sent and folded.
    - Agreement             : all ranks' applied parameter updates used
        the SAME combined value; complete buffers agree pairwise.
    - NoGradientLoss        : every produced gradient batch is recorded
        exactly once and feeds exactly one combine (value-level:
        ApplyCorrect).
    - ApplyCorrect          : each rank's applied combined value is the
        exact per-chunk sum over ALL ranks' local gradients for that
        step -- no contribution dropped, none double-counted.
    - CombinedBufferFull    : a complete buffer holds exactly that sum.

  Liveness (weak fairness, see DpStepLiveness.cfg / DpStepN3Liveness.cfg):
    - StepCompletes : every training step eventually completes on every
        rank -- no rank waits forever for a collective that never
        finishes.
*)

EXTENDS Naturals, FiniteSets

CONSTANTS
    N,          \* world size (ranks = ring chunks), >= 2
    MaxSteps,   \* number of training steps modeled, >= 1
    GradVals    \* abstract per-(rank, chunk) gradient values

ASSUME N \in Nat /\ N >= 2
ASSUME MaxSteps \in Nat /\ MaxSteps >= 1
ASSUME IsFiniteSet(GradVals) /\ GradVals # {} /\ \A v \in GradVals : v \in Nat

-----------------------------------------------------------------------------
Rank == 0..N-1
Chunks == 0..N-1
Steps == 0..MaxSteps-1
RingSteps == 0..(2*N-3)

GradFuns == [Chunks -> GradVals]
GradMax == CHOOSE x \in GradVals : \A y \in GradVals : x >= y
MaxVal == N * GradMax

succ(r) == (r + 1) % N
pred(r) == (r + N - 1) % N

(* tp-ring schedule.rs: at global step t, rank r sends chunk (r-t) mod N. *)
SendChunkOf(r, t) == (r + N - (t % N)) % N
RecvChunkOf(r, t) == SendChunkOf(pred(r), t)

(* tp-ring schedule.rs phase_at: steps < N-1 reduce-scatter (add),
   steps >= N-1 allgather (copy) -- driver.rs reduce_stage_into_data /
   copy_stage_into_data. *)
IsReduceStep(t) == t < N - 1

-----------------------------------------------------------------------------
VARIABLES
    tstep,            \* [Rank -> 0..MaxSteps] rank r's current training step
    stage,            \* [Rank -> {"NeedGrad","InRing","Combined"}]
                      \*   the combined buffer state: empty / partial / complete
    data,             \* [Rank -> [Chunks -> 0..MaxVal]] the rank's buffer
    sent,             \* [Rank -> SUBSET RingSteps] ring steps sent (this collective)
    folded,           \* [Rank -> SUBSET RingSteps] ring steps folded (ditto)
    msgs,             \* segments in flight: <<dst, train step, ring step, value>>
    local_grads,      \* produced batches: <<train step, rank, chunk -> value>>
    combined_count,   \* [Rank -> 0..MaxSteps] collectives completed
    applied_count,    \* [Rank -> 0..MaxSteps] optimizer updates applied
    params            \* [Rank -> [Steps -> [Chunks -> 0..MaxVal]]]
                      \*   the per-step combined value each rank applied
                      \*   (the abstract parameter update -- determinism is
                      \*   equality of these across ranks)

vars == <<tstep, stage, data, sent, folded, msgs, local_grads,
          combined_count, applied_count, params>>

-----------------------------------------------------------------------------
Init ==
    /\ tstep = [r \in Rank |-> 0]
    /\ stage = [r \in Rank |-> "NeedGrad"]
    /\ data = [r \in Rank |-> [c \in Chunks |-> 0]]
    /\ sent = [r \in Rank |-> {}]
    /\ folded = [r \in Rank |-> {}]
    /\ msgs = {}
    /\ local_grads = {}
    /\ combined_count = [r \in Rank |-> 0]
    /\ applied_count = [r \in Rank |-> 0]
    /\ params = [r \in Rank |-> [s \in Steps |-> [c \in Chunks |-> 0]]]

-----------------------------------------------------------------------------
(* Rank r computes its local gradient batch for its current training step
   and seeds its buffer with it (RingCombine's copy_in). *)
LocalGrad(r) ==
    /\ stage[r] = "NeedGrad"
    /\ tstep[r] < MaxSteps
    /\ \E g \in GradFuns :
        /\ <<tstep[r], r, g>> \notin local_grads
        /\ local_grads' = local_grads \cup {<<tstep[r], r, g>>}
        /\ data' = [data EXCEPT ![r] = g]
        /\ stage' = [stage EXCEPT ![r] = "InRing"]
    /\ UNCHANGED <<tstep, sent, folded, msgs, combined_count,
                    applied_count, params>>

(* Rank r sends the chunk ring step t assigns it. Enabled once the fold of
   t-1 delivered the last contribution to that chunk (t = 0 is the rank's
   own contribution, always ready). ONE send per (rank, ring step, train
   step): the sent set gates it. *)
SendSegment(r, t) ==
    /\ stage[r] = "InRing"
    /\ t \in RingSteps
    /\ t \notin sent[r]
    /\ (t = 0 \/ (t - 1) \in folded[r])
    /\ msgs' = msgs \cup {<<succ(r), tstep[r], t, data[r][SendChunkOf(r, t)]>>}
    /\ sent' = [sent EXCEPT ![r] = @ \cup {t}]
    /\ UNCHANGED <<tstep, stage, data, folded, local_grads,
                    combined_count, applied_count, params>>

(* Rank r folds the segment for ring step t of ITS current training step:
   add during reduce-scatter, copy during allgather. Folds may happen in
   any order (each ring step touches a distinct chunk of the receiver);
   segments for a future training step wait in flight until the receiver
   reaches that step. *)
DeliverSegment(r, t) ==
    /\ stage[r] = "InRing"
    /\ t \in RingSteps
    /\ t \notin folded[r]
    /\ \E v \in 0..MaxVal :
        /\ <<r, tstep[r], t, v>> \in msgs
        /\ msgs' = msgs \ {<<r, tstep[r], t, v>>}
        /\ folded' = [folded EXCEPT ![r] = @ \cup {t}]
        /\ data' = [data EXCEPT ![r] = [data[r] EXCEPT ![RecvChunkOf(r, t)] =
                IF IsReduceStep(t) THEN data[r][RecvChunkOf(r, t)] + v ELSE v]]
    /\ UNCHANGED <<tstep, stage, sent, local_grads,
                    combined_count, applied_count, params>>

(* The collective is complete: every ring step sent AND folded. Both
   conditions are load-bearing -- a rank that has folded everything has
   transitively forced its own sends up to 2N-4, but its LAST segment
   (ring step 2N-3) still must ship before its successor can finish. *)
CompleteCombine(r) ==
    /\ stage[r] = "InRing"
    /\ sent[r] = RingSteps
    /\ folded[r] = RingSteps
    /\ stage' = [stage EXCEPT ![r] = "Combined"]
    /\ combined_count' = [combined_count EXCEPT ![r] = @ + 1]
    /\ UNCHANGED <<tstep, data, sent, folded, msgs, local_grads,
                    applied_count, params>>

(* Rank r applies its deterministic optimizer to the COMPLETE combined
   buffer, records the applied value, advances to the next training step
   and clears the combine state (the buffer is empty for the next step). *)
ApplyOpt(r) ==
    /\ stage[r] = "Combined"
    /\ applied_count' = [applied_count EXCEPT ![r] = @ + 1]
    /\ params' = [params EXCEPT ![r] = [params[r] EXCEPT ![tstep[r]] = data[r]]]
    /\ tstep' = [tstep EXCEPT ![r] = @ + 1]
    /\ stage' = [stage EXCEPT ![r] = "NeedGrad"]
    /\ data' = [data EXCEPT ![r] = [c \in Chunks |-> 0]]
    /\ sent' = [sent EXCEPT ![r] = {}]
    /\ folded' = [folded EXCEPT ![r] = {}]
    /\ UNCHANGED <<msgs, local_grads, combined_count>>

AllDone == \A r \in Rank : tstep[r] = MaxSteps

(* Terminal stuttering action: every rank has completed MaxSteps steps.
   Prevents a spurious deadlock report at the legitimate end state. *)
Done ==
    /\ AllDone
    /\ UNCHANGED vars

Next ==
    \/ \E r \in Rank : LocalGrad(r)
    \/ \E r \in Rank : \E t \in RingSteps : SendSegment(r, t)
    \/ \E r \in Rank : \E t \in RingSteps : DeliverSegment(r, t)
    \/ \E r \in Rank : CompleteCombine(r)
    \/ \E r \in Rank : ApplyOpt(r)
    \/ Done

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Expected per-chunk combined value: the exact sum over all ranks'
   local gradients for step s. Only meaningful once every rank produced
   its step-s batch (AllProduced); guards below keep CHOOSE unevaluated
   otherwise. *)
AllProduced(s) == \A q \in Rank : \E g \in GradFuns : <<s, q, g>> \in local_grads
GradOf(s, q) == CHOOSE g \in GradFuns : <<s, q, g>> \in local_grads
AddFuns(f, g) == [c \in Chunks |-> f[c] + g[c]]
ExpFun(s) ==
    LET F[k \in 0..N-1] == IF k = 0 THEN GradOf(s, 0) ELSE AddFuns(F[k-1], GradOf(s, k))
    IN F[N-1]

-----------------------------------------------------------------------------
TypeOK ==
    /\ tstep \in [Rank -> 0..MaxSteps]
    /\ stage \in [Rank -> {"NeedGrad", "InRing", "Combined"}]
    /\ data \in [Rank -> [Chunks -> 0..MaxVal]]
    /\ sent \in [Rank -> SUBSET RingSteps]
    /\ folded \in [Rank -> SUBSET RingSteps]
    /\ msgs \in SUBSET {<<r, s, t, v>> :
            r \in Rank, s \in Steps, t \in RingSteps, v \in 0..MaxVal}
    /\ local_grads \in SUBSET {<<s, r, g>> : s \in Steps, r \in Rank, g \in GradFuns}
    /\ \A s \in Steps : \A r \in Rank :
        Cardinality({g \in GradFuns : <<s, r, g>> \in local_grads}) <= 1
    /\ combined_count \in [Rank -> 0..MaxSteps]
    /\ applied_count \in [Rank -> 0..MaxSteps]
    /\ params \in [Rank -> [Steps -> [Chunks -> 0..MaxVal]]]

(* Every local gradient batch is combined exactly once per step and every
   rank applies exactly one optimizer update per step: the step counter
   advances exactly at apply, and a combine is at most one ahead of apply. *)
Conservation ==
    /\ \A r \in Rank : tstep[r] = applied_count[r]
    /\ \A r \in Rank : applied_count[r] <= combined_count[r]
    /\ \A r \in Rank :
        combined_count[r] = applied_count[r] + (IF stage[r] = "Combined" THEN 1 ELSE 0)

(* The combine barrier is a precondition of apply: while a collective is
   in flight (or no batch is produced) nothing is counted as combined;
   a "Combined" buffer has every ring step sent and folded. *)
NoEarlyApply ==
    \A r \in Rank :
        /\ (stage[r] # "Combined" => combined_count[r] = applied_count[r])
        /\ (stage[r] = "Combined" => /\ sent[r] = RingSteps
                                     /\ folded[r] = RingSteps)

(* Determinism contract, abstracted to equality: co-applied steps carry
   the same parameter update on every rank, and complete buffers agree
   pairwise across ranks in the same collective. *)
Agreement ==
    /\ \A r \in Rank : \A q \in Rank : \A s \in Steps :
        ((s < applied_count[r]) /\ (s < applied_count[q])) => params[r][s] = params[q][s]
    /\ \A r \in Rank : \A q \in Rank :
        ((stage[r] = "Combined") /\ (stage[q] = "Combined") /\ (tstep[r] = tstep[q]))
            => data[r] = data[q]

(* Every produced gradient batch is recorded exactly once and feeds the
   collective of its step; a rank mid-collective has its batch recorded;
   applying step s required every rank's step-s batch. *)
NoGradientLoss ==
    /\ \A r \in Rank :
        (stage[r] # "NeedGrad") => \E g \in GradFuns : <<tstep[r], r, g>> \in local_grads
    /\ \A r \in Rank : \A s \in Steps : (s < applied_count[r]) => AllProduced(s)

(* Value-level conservation: the combined value a rank applied is the
   exact per-chunk sum over all ranks' step-s local gradients. *)
ApplyCorrect ==
    \A r \in Rank : \A s \in Steps :
        ((s < applied_count[r]) /\ AllProduced(s)) => params[r][s] = ExpFun(s)

(* A complete combined buffer holds the exact sum (no partial combine may
   pose as complete). *)
CombinedBufferFull ==
    \A r \in Rank :
        ((stage[r] = "Combined") /\ AllProduced(tstep[r])) => data[r] = ExpFun(tstep[r])

Safety == TypeOK /\ Conservation /\ NoEarlyApply /\ Agreement
          /\ NoGradientLoss /\ ApplyCorrect /\ CombinedBufferFull

-----------------------------------------------------------------------------
(* Liveness: weak fairness on the five progress actions (the KvTransfer
   FairSpec pattern -- wrapper actions with existential rank/step binders).
   Fairness on LocalGrad is required too: the training loop always
   computes the next batch; without it a rank could stall at NeedGrad
   forever and drag the whole ring down. Enabledness is monotone here
   (guards only open as the ring progresses, and a pending send/fold
   blocks the stage from moving on), so weak fairness suffices. *)
GradAny == \E r \in Rank : LocalGrad(r)
SendAny == \E r \in Rank : \E t \in RingSteps : SendSegment(r, t)
DeliverAny == \E r \in Rank : \E t \in RingSteps : DeliverSegment(r, t)
CompleteAny == \E r \in Rank : CompleteCombine(r)
ApplyAny == \E r \in Rank : ApplyOpt(r)

FairSpec == Init /\ [][Next]_vars
    /\ WF_vars(GradAny)
    /\ WF_vars(SendAny)
    /\ WF_vars(DeliverAny)
    /\ WF_vars(CompleteAny)
    /\ WF_vars(ApplyAny)

(* Every training step eventually completes on every rank: no rank waits
   forever for a collective that never finishes. *)
StepCompletes ==
    \A r \in Rank : \A s \in Steps : (tstep[r] = s) ~> (tstep[r] = s + 1)

=============================================================================
