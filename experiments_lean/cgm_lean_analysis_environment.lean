import cgm_lean_analysis
import cgm_pedigree_collapse_analysis
import Batteries.Tactic.OpenPrivate

/- Machine-readable inventory from Lean's compiled environment, grouped by the
   module that owns each declaration. This includes private names and compiler
   auxiliaries that a source text scan cannot discover. -/
open Lean Elab Command

private def projectModules : Array Name := #[
  `cgm_common,
  `cgm_constants_analysis,
  `cgm_axiomatization_analysis,
  `cgm_axiomatization_data,
  `cgm_3D_6DoF_analysis,
  `cgm_Hilbert_Space_analysis,
  `cgm_holonomy_analysis,
  `hqvm_common,
  `hqvm_data,
  `hqvm_kernel_analysis,
  `hqvm_ym_gap_analysis,
  `cgm_pedigree_collapse_analysis,
  `hqvm_gyroscopic_dynamics_analysis,
  `cgm_lean_analysis
]

run_cmd do
  let env ← getEnv
  liftIO <| IO.println "CGM_ENV_BEGIN"
  for moduleName in projectModules do
    let some moduleIdx := env.moduleIdxForModule? moduleName
      | throwError "compiled environment is missing project module {moduleName}"
    let declarations := env.declsInModuleIdx moduleIdx
    liftIO <| IO.println s!"CGM_ENV_MODULE\t{moduleName}\t{declarations.length}"
    for declarationName in declarations do
      let kind := match env.find? declarationName with
        | none => "compiler_auxiliary"
        | some (.axiomInfo _) => "axiom"
        | some (.thmInfo _) => "theorem"
        | some (.defnInfo _) => "definition"
        | some (.opaqueInfo _) => "opaque"
        | some (.quotInfo _) => "quotient"
        | some (.inductInfo _) => "inductive"
        | some (.ctorInfo _) => "constructor"
        | some (.recInfo _) => "recursor"
      liftIO <| IO.println s!"CGM_ENV_DECL\t{moduleName}\t{kind}\t{declarationName}"
      if kind == "theorem" || kind == "opaque" || kind == "axiom" then
        let dependencies ← Lean.collectAxioms declarationName
        let axiomNames := String.intercalate "," (dependencies.toList.map toString)
        liftIO <| IO.println s!"CGM_ENV_AXIOMS\t{moduleName}\t{declarationName}\t{axiomNames}"
  liftIO <| IO.println "CGM_ENV_END"
