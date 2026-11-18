# Anonymous TMLR submission

This directory keeps the anonymous submission separate from the named preprint.

## Build

Requirements: Python, Pandoc, XeLaTeX, BibTeX and xdvipdfmx, with the usual LaTeX mathematics and graphics packages. The official `tmlr.sty`, `tmlr.bst` and bundled `fancyhdr.sty` are included unchanged, under the upstream license in `TEMPLATE_LICENSE`.

From the repository root:

```sh
python submission/tmlr/build.py
python submission/tmlr/package.py
```

The outputs are:

- `submission/tmlr/output/pdf/coupled_q_learning_tmlr_anonymous.pdf`
- `submission/tmlr/dist/coupled_q_learning_tmlr_supplement.zip`

The manuscript source is `MANUSCRIPT.md`; `build.py` generates `manuscript.tex` and uses the official template in its anonymous review mode. If the figure PDFs are absent, the build regenerates them from the repository's saved data and fixed controls.

The supplement contains 24 certificate and illustration files plus a separate Lean project and its scope documentation. After extracting it, run `python reproduce.py` from its `supplement/` directory. Its README gives dependencies, expected exact values, optional checks and the scope of the archived numerical illustrations.

## Review record

`CORE_REVIEW.md` records the proof checks, the independent execution of the packaged certificate code, the scope edits and their limits. It is an internal preparation document and is not included in the supplementary ZIP.

The anonymous manuscript and supplement omit the author's name, institution, personal repository links and identifying commit hashes. The named preprint is unchanged. The first-page AI disclosure specifies assistance with English editing, selected mathematical calculations and Lean formalization of selected proof components. The same wording appears in both supplementary READMEs.

Only the anonymous PDF and supplementary ZIP are intended for upload. This directory does not automate an OpenReview submission.

## Lean components

`formal/` contains the scoped proof sources, pinned dependencies, reproduction entry point, and an English correspondence table. `formal/COVERAGE.md` lists the missing connections to full paper theorems. The supplement contains source only, without Git data, toolchains or dependency caches. Numerical certificates and Lean checking have separate commands and scopes.

The Lean workflow checks both the project sources and their copies extracted from the packaged supplement. `AI_FORMAL_REVIEW.md` records preparation checks and items for author review.
