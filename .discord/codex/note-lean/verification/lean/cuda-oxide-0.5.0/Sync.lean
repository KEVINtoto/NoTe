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
  , params := [(.scalar 32)]
  , requires := []
  , sharedDecls := []
  , numBarriers := 0
  , blocks := [
    { args := [⟨0, 32⟩], isLoopHeader := false, stmts := [(.assign 1 (.constInt 64 0))], term := (.goto 1 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 2 (.constBool false))], term := (.goto 2 []) },
    { args := [], isLoopHeader := false, stmts := [(.assign 2 (.constBool false))], term := (.goto 3 []) },
    { args := [], isLoopHeader := false, stmts := [.syncThreads], term := (.goto 4 []) },
    { args := [], isLoopHeader := false, stmts := [], term := .ret }
    ]
  }

cfg_def_mir_control_flow mirFunc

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

theorem mirUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith false mirFunc cfgUniVars cfgRfPtrs cfgUniSums cfgSuccChunks cfgRets cfgAllEdges cfgUniConds = true :=
  by mir_refl_rhs

theorem mirWarpUni_valid :
    CudaOxide.Proofs.ControlFlow.checkMirValidUniSetWith cfgWarpAllowDiv mirFunc cfgWarpVars cfgWarpRfPtrs cfgWarpSums cfgSuccChunks cfgRets cfgAllEdges cfgWarpUniConds = true :=
  by mir_prove_warp_uni mirUni_valid

theorem cfgDerived_eq :
    CudaOxide.Mir.ControlFlow.deriveControlFlowCfg mirFunc cfgUniConds cfgWarpUniConds = cfgDerived :=
  by mir_refl_rhs

theorem cfgBarriers_valid :
    CudaOxide.Proofs.ControlFlow.checkUniformBarriersWith cfgDerived cfgStateMap = true :=
  by mir_refl_rhs

theorem verify_uniform_barriers :
    CudaOxide.Contracts.ControlFlow.UniformBarriers mirFunc := by
  exact CudaOxide.Proofs.ControlFlow.uniform_barriers_of_certs mirUni_valid mirWarpUni_valid cfgBarriers_valid (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) (by mir_refl_rhs) cfgDerived_eq (by mir_refl_rhs)

#print axioms mirFunc_valid
#print axioms verify_uniform_barriers

end CudaOxide.Generated
