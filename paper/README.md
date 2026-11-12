# First manuscript draft

Start with [MANUSCRIPT.md](MANUSCRIPT.md) or the [PDF](../output/pdf/coupled_q_learning_draft.pdf).
The main text is organized as separation theorem, mechanism and stationary exponent,
first-order correction, then the existing numerical illustrations. Appendix D records
one existing covariance-matched transfer result.

The research claims are frozen in [THEOREMS.md](THEOREMS.md). One independent proof-review
pass and its minimal fixes are recorded in [REVIEW.md](REVIEW.md). External human review
of STATIONARY.md sections 2--3 is pending. This is a substantive first draft, not a
submission-formatted or externally approved manuscript.

## Build and edit

```bash
python paper/build.py
```

The build reads existing phase data and the fixed certified control. It exports figures,
formats references, and generates the PDF; it runs no optimizer, simulation or test suite.
Dependencies are pandoc, XeLaTeX with the usual LaTeX packages, numpy and matplotlib.
The generated [LaTeX source](manuscript.tex) and vector PDF figures are included for
subsequent venue formatting. Edit the Markdown source and rebuild to keep the PDF and
LaTeX export aligned.

Remaining writing work is to tighten the exposition for a selected venue, align the
artifact links with the eventual release, and obtain the narrow probability review.
General J signs, stronger constants, further threshold experiments and additional models
are deliberately outside this draft.
