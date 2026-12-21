---------------------------- MODULE DpStepBroken ----------------------------
(*
  Deliberate protocol bug -- NON-VACUITY EVIDENCE for DpStep's safety
  invariants. Expected TLC result: FAILURE (CombinedBufferFull /
  ApplyCorrect violated). If the good model's invariants had no teeth,
  this mutation would pass; it must not.

  The mutation drops the ring's load-bearing data-dependency guard:
  BrokenSend allows a rank to send ring step t BEFORE the fold of
  step t-1 delivered the predecessor's contribution to that chunk.
  The victim's buffer then completes with a PARTIAL sum that looks
  structurally complete (all steps sent and folded), which is exactly
  the class of bug the agreement/conservation invariants exist for.
*)

EXTENDS DpStep

BrokenSend(r, t) ==
    /\ stage[r] = "InRing"
    /\ t \in RingSteps
    /\ t \notin sent[r]
    /\ msgs' = msgs \cup {<<succ(r), tstep[r], t, data[r][SendChunkOf(r, t)]>>}
    /\ sent' = [sent EXCEPT ![r] = @ \cup {t}]
    /\ UNCHANGED <<tstep, stage, data, folded, local_grads,
                    combined_count, applied_count, params>>

BrokenNext ==
    \/ \E r \in Rank : LocalGrad(r)
    \/ \E r \in Rank : \E t \in RingSteps : BrokenSend(r, t)
    \/ \E r \in Rank : \E t \in RingSteps : DeliverSegment(r, t)
    \/ \E r \in Rank : CompleteCombine(r)
    \/ \E r \in Rank : ApplyOpt(r)
    \/ Done

BrokenSpec == Init /\ [][BrokenNext]_vars

=============================================================================
