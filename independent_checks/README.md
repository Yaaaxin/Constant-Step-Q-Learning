
## 12 Nov, evening: the certificate of commit 879147c (PHASE.md section 3.1)

`python independent_checks/certificate_879147c.py` (about 10 minutes, output in `output_certificate_879147c.txt`). The user's tests already replay every cell of the flow with logarithmic crossing times, so I checked other things:

- **Model.** The discrete recursion of the real algorithm (steps α and 2α, noise replaced by the tilted mean of each cell) goes to the certified end point when α → 0, with an O(α) error: read-out −1.25e-4 at α = 1e-3, −5.1e-5 at α = 2e-4, certified ≤ −3.274e-5. So the ODE of the certificate (λ = 1/5 above 0, 1 below, forcing a + m) is the right limit, units included.
- **Uniformity over K.** Exact cell-by-cell flow in mpmath (30 digits), 305 starts in [0,2]²: largest read-out −3.27418235908e-5. It is attained at the corner (2, 0), so the box bound of the certificate is tight.
- **Cost** with logarithms instead of the series: 0.2299978585531937, inside the certified enclosure.
- **log cosh x ≤ x²/2 − x⁴/12 + x⁶/45**: I redid the proof by hand (T′ − 1 + T² = x⁶(85 − 20x² + 4x⁴)/225 > 0) and checked numerically, 60 digits near 0 and 400001 points on [0.2, 50].
- **Moments** 5/3, 2/7, 40/693 and 5/3, 10/27, 80/729 by quadrature (and by hand with Beta integrals). The bounds 0.3031531 and 0.3040977 are 1.6e-6 and 4.9e-6 below the exact Chernoff exponents of the limit filters (0.3031547, 0.3041027).
- The piecewise-constant extension of the probability lemma (SEPARATION.md section 4): read, no problem found.

Everything agrees. I did not check RELATED_WORK.md against the papers.
