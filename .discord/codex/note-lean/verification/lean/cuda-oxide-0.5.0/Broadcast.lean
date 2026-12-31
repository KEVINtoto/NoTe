-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Generated line by line from PostMem2Reg dialect-mir (`CudaOxide.Mir.Program.MirFunc`).
import CudaOxide

set_option linter.unusedSimpArgs false
set_option maxRecDepth 65536
set_option maxHeartbeats 20000000

namespace CudaOxide.Generated
open CudaOxide.Proofs.Program
open CudaOxide.Proofs.ControlFlow

def mirFunc : CudaOxide.Mir.Program.MirFunc :=
  { domain := 1
  , blockDimX := 256
  , blockDimY := 1
  , clusterDimX := 1
  , u32Coords := false
  , params := [(.slice false), (.slice false), (.slice true)]
  , requires := [{ cmp := .ge, lhs := (.sliceLen 0), rhs := (.sliceLen 2) }, { cmp := .ge, lhs := (.sliceLen 1), rhs := (.sliceLen 2) }]
  , sharedDecls := []
  , numBarriers := 0
  , blocks := [
    { args := [⟨0, 0⟩, ⟨1, 0⟩, ⟨2, 0⟩], isLoopHeader := false, stmts := [(.assign 3 (.constInt 64 0))], term := (.goto 1 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 2 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 3 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 4 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 5 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 6 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 7 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 8 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 9 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 10 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 11 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 12 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.constBool false))], term := (.goto 13 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 4 (.sreg .tidX))], term := (.goto 14 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 5 (.intCast 64 4)), (.assign 6 (.sreg .ctaidX))], term := (.goto 15 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.intCast 64 6)), (.assign 12 (.constInt 64 256)), (.assign 13 (.binOp .mul 64 11 12)), (.assign 14 (.constInt 64 8)), (.assign 15 (.binOp .div 64 5 14)), (.assign 16 (.constInt 64 8)), (.assign 17 (.binOp .mul 64 15 16)), (.assign 18 (.binOp .add 64 13 17)), (.assign 19 (.constInt 64 8)), (.assign 20 (.binOp .rem 64 5 19)), (.assign 7 (.binOp .add 64 18 20)), (.assign 21 (.sliceLen 2)), (.assign 22 (.cmpOp .lt 7 21)), (.assign 8 (.notBool 22))], term := (.condBr 8 19 [] 16 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.sliceLen 0)), (.assign 12 (.constInt 64 0)), (.assign 13 (.cmpOp .lt 12 11)), (.assertCond 0 13)], term := (.goto 17 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.slicePtr 0)), (.assign 12 (.constInt 64 0)), (.assign 13 (.ptrOffset 11 12)), (.assign 9 (.load 13)), (.assign 14 (.sliceLen 1)), (.assign 15 (.cmpOp .lt 7 14)), (.assertCond 1 15)], term := (.goto 18 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 11 (.slicePtr 1)), (.assign 12 (.ptrOffset 11 7)), (.assign 13 (.load 12)), (.assign 10 .opaqueVal), (.assign 14 (.slicePtr 2)), (.assign 15 (.ptrOffset 14 7)), (.store 15 10)], term := (.goto 19 []) },
    { args := [], isLoopHeader := false, stmts := [], term := .ret }
    ]
  }

mir_def_sym_table mirFunc

theorem mirFunc_valid :
    CudaOxide.Proofs.Program.validSymFunc mirFunc symTable = true :=
  by first | exact mirValidWitness | mir_refl_rhs

theorem mirAllEvents_eq :
    CudaOxide.Proofs.Program.collectSymAllEventsWith mirFunc symSummary symTable = (symMemEvents, symAssertEvents, symTmemEvents) :=
  by mir_refl_rhs

theorem mirEvents_eq :
    CudaOxide.Proofs.Program.collectSymMemEvents mirFunc symTable = symMemEvents :=
  CudaOxide.Proofs.Program.collectSymMemEvents_of_all mirSummary_eq mirAllEvents_eq

theorem mirAsserts_eq :
    CudaOxide.Proofs.Program.collectSymAssertEvents mirFunc symTable = symAssertEvents :=
  CudaOxide.Proofs.Program.collectSymAssertEvents_of_all mirSummary_eq mirAllEvents_eq

theorem verify_no_oob_idx_param0 :
    CudaOxide.Contracts.Program.MirNoOobGlobal mirFunc 0 := by
  apply vcNoOobGlobal_of_table mirFunc_valid mirEvents_eq (by mir_bind_events)
  mir_vc mirFunc

theorem verify_no_oob_idx_param1 :
    CudaOxide.Contracts.Program.MirNoOobGlobal mirFunc 1 := by
  apply vcNoOobGlobal_of_table mirFunc_valid mirEvents_eq (by mir_bind_events)
  mir_vc mirFunc

theorem verify_no_oob_idx_param2 :
    CudaOxide.Contracts.Program.MirNoOobGlobal mirFunc 2 := by
  apply vcNoOobGlobal_of_table mirFunc_valid mirEvents_eq (by mir_bind_events)
  mir_vc mirFunc

theorem verify_disjoint_writes_param2 :
    CudaOxide.Contracts.Program.MirDisjointWrites mirFunc 2 := by
  apply vcDisjointWrites_of_table mirFunc_valid mirEvents_eq (by mir_bind_pairs)
  mir_vc mirFunc

theorem verify_writes_all_elems_param2 :
    CudaOxide.Contracts.Program.MirWritesAllElems mirFunc 2 := by
  apply vcWritesAllElems rfl (by mir_bind_writes)
  mir_vc mirFunc

theorem verify_assert_redundant_0 :
    CudaOxide.Contracts.Program.MirAssertRedundant mirFunc 0 := by
  apply vcAssertRedundant_of_table mirFunc_valid mirAsserts_eq (by mir_bind_asserts)
  mir_vc mirFunc

theorem verify_assert_redundant_1 :
    CudaOxide.Contracts.Program.MirAssertRedundant mirFunc 1 := by
  apply vcAssertRedundant_of_table mirFunc_valid mirAsserts_eq (by mir_bind_asserts)
  mir_vc mirFunc

#print axioms mirFunc_valid
#print axioms verify_no_oob_idx_param0
#print axioms verify_no_oob_idx_param1
#print axioms verify_no_oob_idx_param2
#print axioms verify_disjoint_writes_param2
#print axioms verify_writes_all_elems_param2
#print axioms verify_assert_redundant_0
#print axioms verify_assert_redundant_1

end CudaOxide.Generated
