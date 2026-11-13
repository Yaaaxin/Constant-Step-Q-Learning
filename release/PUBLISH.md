# Zenodo v1 record information

This file is for filling the form, not for uploading as an attachment.

## Upload exactly two files

- coupled_q_learning_v1.pdf
- coupled_q_learning_supplement_v1.zip

The archive contains 24 necessary source, control, data and instruction files. Do not upload working notes, other proof drafts, audit logs, build caches or a second copy of the paper.

## Form values

- Title: Local Moment Agreement Does Not Preserve Decision Exponents in Coupled Q-Learning
- Resource type: Publication / Preprint
- Creator: Zheng, Yaxin
- Affiliation: Université Paris-Saclay, France
- Version: 1.0
- Language: English
- Publication date for this version: 13 November 2026
- Access: Public
- License for the paper, controls and data: CC BY 4.0
- Supplementary original code: MIT (see LICENSE.txt inside the archive)
- Keywords: Q-learning; constant step size; stochastic approximation; large deviations; Richardson-Romberg extrapolation; stationary distribution; decision error
- DOI: Let Zenodo assign a new DOI. No DOI has been reserved for this paper.

No ORCID, grant or acceptance information has been added without a supplied value.

## Description

We study wrong greedy decisions made from the last iterate of constant-step Q-learning at stationarity. For one learner, the frozen-policy model gives the exact error exponent in a class of finite MDPs with deterministic transitions, additive reward noise and synchronous sampling. Signed combinations of learners can behave differently. We give certified probability-ratio exponent bounds above 0.07315 in a bounded one-state model and above 0.0538 in a three-state cycle. Both comparisons also hold against a real ordinary learner with matched leading state-gap variances. For Gaussian noise, the high-discount exponent ratio tends to c/(c+1) in the scalar model and has limsup at most this value on every cycle of fixed length. The supplementary archive contains fixed controls, certificate code, saved numerical results, complete illustration models and a single reproduction command. This is a preprint and has not been peer reviewed. AI tools assisted with reasoning about key formulas.

## Source and checks

Release branch: release/zenodo-v1-20261113, based on 8293974c41b60e2f4dafd66fa668aa71053f0d37. Reference sources: paper/REFERENCE_AUDIT.md. Clean-package numerical checks: release/VALIDATION.json.

These files are prepared for review. No Zenodo record has been published.

