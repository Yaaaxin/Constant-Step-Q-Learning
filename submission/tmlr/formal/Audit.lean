import DecisionExponent
import Lean.Util.CollectAxioms

open Lean Elab Command

/- Inspect compiled proof dependencies, including transitive private lemmas. -/
run_cmd do
  let env ← getEnv
  let allow := #[`propext, `Classical.choice, `Quot.sound]
  let mut checked := 0
  for (name, info) in env.constants.toList do
    if (`DecisionExponent).isPrefixOf name then
      match info with
      | .thmInfo _ =>
        let axioms ← Lean.collectAxioms name
        for a in axioms do
          unless allow.contains a do
            throwError "{name} uses an unapproved axiom: {a}"
        checked := checked + 1
      | _ => pure ()
  if checked == 0 then
    throwError "No project theorem was audited"
  logInfo m!"Axiom audit passed for {checked} project theorems; only propext, Classical.choice, Quot.sound are allowed."
