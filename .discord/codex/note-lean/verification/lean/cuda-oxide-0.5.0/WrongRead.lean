import Broadcast

/-!
# A concrete wrong read accepted by the built-in safety checks

The witness follows blocks 0 through 17 in Broadcast.lean, taking the
in-bounds branch at block 15. It is specific to that generated snapshot.
-/

namespace NoTe
open CudaOxide.Mir.Program CudaOxide.Generated

set_option maxRecDepth 10000
set_option maxHeartbeats 300000

private def input : InputEnv := { scalar := fun _ => 0, sliceLen := fun _ => 2 }
private def lane : ThreadCtx := { bx := 0, by_ := 0, tx := 1, ty := 0 }

/-- Register and phase values along the candidate path. Reachability is checked below. -/
private def state : Nat → RegFile × (Nat × Nat)
  | 0 => (initialRegs mirFunc input, (0, 0))
  | n + 1 =>
    let b := mirFunc.blockAt n
    let s := state n
    let out := execStmts mirFunc input lane s.1 s.2 b.term b.stmts
    (bindBlockArgs out.1 out.1 (mirFunc.blockAt (n + 1)).args [], out.2.1)

private def reached (n : Nat) : Prop :=
  Reachable mirFunc input lane n (state n).1 (state n).2

private theorem prefixReachable (n : Nat) (hn : n ≤ 15) : reached n := by
  induction n with
  | zero => exact .entry (by decide)
  | succ n ih =>
    have edges : ∀ i : Fin 15, (mirFunc.blockAt i.val).term = .goto (i.val + 1) [] := by decide
    have size : mirFunc.blocks.length = 20 := rfl
    exact .stepGoto (ih (by omega)) rfl (edges ⟨n, by omega⟩) (by omega)

private def traceStep (n : Nat) :=
  let b := mirFunc.blockAt n
  execStmts mirFunc input lane (state n).1 (state n).2 b.term b.stmts

private theorem inBoundsBranch : (traceStep 15).1 8 = .bool false := by rfl

private theorem inside : reached 16 := by
  exact Reachable.stepCondFalse (b := 15) (fBlk := 16) (cond := 8) (tBlk := 19)
    (tArgs := []) (fArgs := []) (outRegs := (traceStep 15).1) (outPhases := (traceStep 15).2.1)
    (evs := (traceStep 15).2.2.1) (tevs := (traceStep 15).2.2.2)
    (prefixReachable 15 (by decide)) rfl rfl (by rw [inBoundsBranch]; decide) (by decide)

private theorem atRead : reached 17 :=
  Reachable.stepGoto (b := 16) (target := 17) (args := []) (outRegs := (traceStep 16).1)
    (outPhases := (traceStep 16).2.1) (evs := (traceStep 16).2.2.1) (tevs := (traceStep 16).2.2.2)
    inside rfl rfl (by decide)

/-- With two elements per slice, thread 1 reads input A at 0 instead of 1. -/
theorem wrongRead :
    ∃ env t e, mirFunc.validInput env ∧ mirFunc.validThread t ∧
      EmitsEvent mirFunc env t e ∧ e.space = .global ∧ e.bufId = 0 ∧
      e.isWrite = false ∧ e.index = 0 ∧ t.bx = 0 ∧ t.tx = 1 ∧
      e.index ≠ 256 * t.bx + t.tx := by
  let ev : MemEvent := { isWrite := false, space := .global, bufId := 0, index := 0, phase := 0 }
  refine ⟨input, lane, ev, ?_, ?_, ⟨17, (state 17).2, (state 17).1, atRead, ?_⟩,
    rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
  · simp [MirFunc.validInput, mirFunc, input, paramBoundsProp, reqRelsHold, ReqRel.holds,
      ReqExpr.eval, ReqExpr.checkedOk]
  · simp [MirFunc.validThread, mirFunc, lane]
  · change ev ∈ (traceStep 17).2.2.1
    exact List.Mem.head _
  · simp [lane, ev]

#print axioms wrongRead

end NoTe
