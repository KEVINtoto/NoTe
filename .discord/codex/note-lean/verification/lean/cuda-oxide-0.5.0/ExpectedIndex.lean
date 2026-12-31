import StaticLayout

/-!
# Thread-to-element correspondence for the 32 × 8 layout

Check this file against the generated StaticLayout module alone, as described
in README.md. This proves an index property for events that occur. Coverage
is a separate theorem in the generated file.
-/

namespace NoTe
open CudaOxide.Mir.Program CudaOxide.Proofs.Program CudaOxide.Generated

set_option maxHeartbeats 2000000

private theorem symbolicIndices :
    ∀ (env : InputEnv) (t : ThreadCtx) (havoc : Nat → Nat),
      mirFunc.validInput env → mirFunc.validThread t →
      symMemEvents.foldr (fun s rest =>
        (s.span = 1 ∧ s.elemDiv = 1 ∧
          (s.indexOpt.getD (.const 0)).eval env t havoc = 256 * t.bx + t.tx) ∧ rest) True := by
  unfold symMemEvents
  mir_vc mirFunc

/-- Every modeled access by a valid thread uses its linear index within the launch. -/
theorem expectedIndex (env : InputEnv) (t : ThreadCtx) (e : MemEvent)
    (hInput : mirFunc.validInput env) (hThread : mirFunc.validThread t)
    (hEvent : EmitsEvent mirFunc env t e) :
    e.index = 256 * t.bx + t.tx := by
  obtain ⟨havoc, s, hs, idx, k, hk, _, _, _, _, _, _, hIndex, hEventIndex, _⟩ :=
    emitsEvent_mem_collect mirFunc_valid hInput hThread hEvent
  rw [mirEvents_eq] at hs
  obtain ⟨span, divisor, base⟩ :=
    foldr_and_of_mem _ (symbolicIndices env t havoc hInput hThread) s hs
  rw [span] at hk
  have zero : k = 0 := by omega
  rw [hIndex] at base
  simpa [zero, divisor, ← hEventIndex] using base

#print axioms expectedIndex

end NoTe
