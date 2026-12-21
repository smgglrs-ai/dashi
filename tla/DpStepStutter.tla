---------------------------- MODULE DpStepStutter ----------------------------
(*
  Fairness removed -- NON-VACUITY EVIDENCE for DpStep's liveness
  property. Expected TLC result: StepCompletes FAILS.

  The raw closure [][Next]_vars permits infinite stuttering (that is
  what the fairness conjuncts rule out), but TLC's state graph only
  contains explicit Next edges, so the no-fairness check needs a
  visible self-loop: Stutter re-adds it. With Stutter, TLC sees the
  infinite no-progress behaviors and StepCompletes -- which the fair
  spec satisfies -- must fail here. This demonstrates the state
  machine CAN stall without the fairness assumptions, i.e. the
  liveness gate is not vacuously true.
*)

EXTENDS DpStep

Stutter == UNCHANGED vars

StutterSpec == Init /\ [][(Next \/ Stutter)]_vars

=============================================================================
