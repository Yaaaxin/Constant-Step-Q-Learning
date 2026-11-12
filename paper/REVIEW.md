# One-pass proof review and minimal resolutions

Source reviewed: STATIONARY.md at a1655577a992a1952e1ac71295a0a60ebe7bbeb0.
The reviewer received only the full proof draft and a request to report blocking ERROR
or GAP findings. It did not receive the preceding discussion. No numerical experiments,
new tests, or file edits were requested. This was a machine review, not external human
or formal verification.

The user's subsequent commit 2609fe18bb6e9e4d168bd58db39b2f40da43cabe is
the publication baseline. It independently resolves the binary-uniformity issue
and fills the arbitrary-step, infinite-past and convex-duality steps, together with
minor corrections. Those edits are retained in full; no further review round was opened.

## Findings and resolutions

1. **ERROR, standing assumptions:** without 0<=gamma<1, the frozen gamma=1 chain is a
   nondegenerate random walk and has no stationary probability law. Added assumption A0.
2. **ERROR, ratio after Theorem A:** both rates may be infinite and both probabilities
   may be zero, so V_F-V_R and p_R/p_F need not be defined. Restricted the ratio conclusion
   to finite V_R,V_F. The individual exponent statement retains infinite values.
3. **GAP, binary uniformity in Remark B.2:** a compact set of positive a does not keep
   the optimizer away from the feasibility boundary ar=integral |k|. Required a compact
   subset of strict feasibility; the physical epsilon->0 limit requires r<integral |k|.

The reviewer's overall assessment, with A0 imposed: no blocking issue found in Theorem A's
sandwich/window argument or in Gaussian Theorem B.

## Reference and scope clarification

Checked the corrected printing of Dembo--Zeitouni's second edition against the source
text: Theorem 5.1.2 is Mogulskii, Lemma 5.1.4 gives polygonal exponential equivalence,
Theorem 5.1.19 handles arbitrary step sizes, Exercise 5.1.22 gives a general fixed window,
Theorem 4.2.1 is contraction, and Theorem 4.2.13 transfers an LDP under exponential
equivalence. No standard theorem was reproved. The elementary terminal upper-margin
inequality in Lemma 1.3 is explicitly restricted to delta>0, the case used later.

## Stop rule

No more routine review/test cycle. General J signs, a new threshold example, threshold
scaling and model extensions are deferred. The frozen paper claims are in THEOREMS.md.
External human review is still pending and is limited to STATIONARY.md sections 2--3.
The user separately authorized scoped Lean formalization after the manuscript.
That first scoped pass now compiles and passes a transitive proof-axiom audit.
See ../formal/README.md and ../formal/COVERAGE.md; it is not a formalization of the
entire stationary or finite-control probability theorem.
