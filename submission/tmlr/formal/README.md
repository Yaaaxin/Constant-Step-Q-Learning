# Scoped Lean formalization

Lean 4.19.0 and Mathlib v4.19.0 are pinned by `lean-toolchain`, `lakefile.lean` and `lake-manifest.json`. These sources formalize selected components of the written arguments; they introduce no new model, constant or experiment.

## Run

With elan, Git and Python installed, from this directory:

```sh
lake exe cache get
python verify.py
```

Keep `lake-manifest.json` unchanged to reproduce the pinned dependency revisions; `lake update` is not required. The cache download is optional but avoids rebuilding Mathlib. The initial setup needs network access. Do not include `.lake/` or toolchain binaries in the upload.

`verify.py` runs `lake build --wfail`, then checks the transitive axiom dependencies of the compiled project theorems in `Audit.lean`. Only `propext`, `Classical.choice` and `Quot.sound` are allowed. Proof placeholders and extra axioms cannot pass this audit. Fresh results and source SHA-256 hashes are written to `verification.json` and `verification.log`. Those outputs are generated locally, rather than supplied as evidence in place of running the checker.

## Correspondence with the paper

| Module | Written argument | Formalized scope |
| --- | --- | --- |
| `DecisionExponent/Arithmetic.lean` | Appendix A.6; RR algebra in Appendix C | Specified rational Chernoff expressions and the entropy-margin implication; RR factorization, including real powers. The impulse moments and entropy estimate are explicit inputs, not probability theorems derived here. |
| `DecisionExponent/LogCosh.lean` | Appendix A.6 | The global sixth-degree upper bound for log(cosh(x)), for all real x. |
| `DecisionExponent/ExactMemory.lean` | Appendix C, the c=2 memory calculation | Piecewise positive parts, both actual integrals, and J(2)=37/324. |
| `DecisionExponent/RREntry.lean` | Proposition 1 and its proof in Section 4.1 | Shared-innovation cancellation, max-drift slope bounds, and the scalar entry inequality for the stated update and step assumptions. |
| `DecisionExponent/Perturbation.lean` | Theorem 3 proof in Appendix C | Hilbert-space energy identities, completion-of-the-square bound, and candidate-control scaling feasibility under the explicitly stated assumptions. |
| `DecisionExponent/ODEEstimates.lean` | Theorem 3 proof in Appendix C | Positive-part Lipschitz bounds, generic kernel estimates, and a quadratic remainder for a solution of the stated fixed-point equation. |
| `DecisionExponent/ChangeOfMeasure.lean` | Finite-control argument in Appendix A.5 | Finite-product normalization and likelihood identities, event transfer and a lower bound conditional on explicit failure-probability inputs. |

`DecisionExponent.lean` imports all seven modules. `Audit.lean` audits all compiled theorems under the project namespace. The table is a correspondence of proof components, not a claim that the complete paper theorems have been formalized. Read `COVERAGE.md` for the missing mathematical connections. The Python/C++ rational-control certificates are checked separately with `python reproduce.py` from the supplement root.

AI tools assisted with English editing, selected mathematical calculations, and Lean formalization of selected proof components.
