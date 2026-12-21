---------------------------- MODULE DpStepLossy ----------------------------
(*
  Transport fault injection -- NON-VACUITY EVIDENCE for the liveness
  arm, and a protocol observation in its own right.

  Expected TLC results, under the FULL fairness assumptions of the
  good spec:
    - all safety invariants PASS : a lost segment STALLS the ring, it
      never corrupts a sum -- a rank missing a fold can neither
      complete its buffer (folded < all) nor ship the dependent
      segments, and every peer's completion transitively depends on
      those, so nobody applies a half-combined gradient.
    - StepCompletes FAILS : weak fairness cannot force a fold whose
      message is gone. The counterexample exhibits a MID-COLLECTIVE
      stuck state, proving the fair spec's liveness is not vacuous --
      it holds in the good model because the protocol loses nothing,
      not because progress is structural.

  Stutter is included so the stall shows up as a liveness counterexample
  rather than a deadlock report.
*)

EXTENDS DpStep

LoseMsg ==
    \E m \in msgs :
        /\ msgs' = msgs \ {m}
        /\ UNCHANGED <<tstep, stage, data, sent, folded, local_grads,
                        combined_count, applied_count, params>>

Stutter == UNCHANGED vars

LossyNext == Next \/ LoseMsg \/ Stutter

LossyFairSpec == Init /\ [][LossyNext]_vars
    /\ WF_vars(GradAny)
    /\ WF_vars(SendAny)
    /\ WF_vars(DeliverAny)
    /\ WF_vars(CompleteAny)
    /\ WF_vars(ApplyAny)

=============================================================================
