# Second pass on the separation proofs (12 Nov, afternoon)

I redid the numbers of SEPARATION.md, GENERAL_C.md, TWO_STATE.md and ASYNCHRONOUS.md with other code, and I went again through every displayed formula by hand. This folder does not import anything from the rest of the repository. It is a check, not a proof: the probability lemma (SEPARATION section 4) is still only read, not formalised.

```bash
python independent_checks/formulas.py       # about 1 minute
python independent_checks/sim.py            # about 4 minutes
python independent_checks/asynchronous.py   # about 12 minutes
```

The outputs of my run are in the three `output_*.txt` files.

## What agrees

- **Sign of J(c).** Identity P1 − z^(c−1) Pc = (1 − z^(c−1)) (1 − (c+1)(z − z^c)/(c−1)) to 1e-13 on a grid, for 14 values of c between 1.001 and 500 (with √2, e, π). J(c) > 0 everywhere, the closed forms of D1 and Dc agree with a quadrature, the closed-form lower bound is below J. J goes to about 0.128 when c → 1 and like 1/c when c is large.
- **Theorem of GENERAL_C at the corner of its region** (γ = γ*, r² as large as allowed), c = 1.2, √2, 2, e, 5, 12, with j = the closed-form bound and with j ≈ J: the real ODE ends below −kε/2 and L − U ≥ Bγr² each time (the margins are a factor 2 to 10).
- **Theorem 3 of SEPARATION** at (γ, r²) = (1/50, γ/16) and three other points: same.
- **Theorem 2**: binary control from 5 corners of the box, 2g1 − g2 between −0.008533 and −0.008529; cost 0.273332 (certified bound 0.274739).
- **Two states**: 11 starting points in the box (asymmetric ones too), largest terminal RR gap −0.001356 (certified −0.001154); two-stream cost 0.346893 (certified 0.347529).
- **Asynchronous**: the covariance identity for each coordinate on 200 random symmetric A with unit diagonal, dimension 2 to 5 (residual 3e-16); k_α, β(α), w_var, k_min, β_var with exact fractions.
- **Simulations** written again in numpy, in the original Q units (max with Q_B = 0.5, B pairs really sampled in the asynchronous one): the error probabilities at α = 0.15 and 0.1 are within 1% of the saved C++ ones for the three models, and the frozen RR variance is 0.24037 against the formula 0.24043.

By hand I checked: contraction factors, second-moment bounds, the difference recursion and its weights, v_α and L (c = 2 and general c), the positive/negative/positive solution of the controlled ODE, D1 = 1/24, D2 = 16/81, the remainder (4k+1)ε², the entropy series, ∫u⁴ = 162/35 a³η⁴, H4(c), the two-state modes and L = 45/128, the time change of the asynchronous control. I found no error.

## Places where the text should say a bit more

1. **ASYNCHRONOUS section 3, the Jensen step.** The negative part that enters at time k is the one of the coordinate 1 − I_k, so it is not independent of I_k. The argument works after conditioning on I_k: given I_k = i the weight depends on (I_k, I_{k+1}, …) and the value on the past. The bound does not change, only the sentence.
2. **ASYNCHRONOUS section 4, variance-optimal weight.** The lemma of SEPARATION section 4 is written for a fixed read-out. Here the read-out (2 − α) g1 − (1 − α) g2 moves with α. One line is missing: on the compact box |h_α − h| ≤ Cα, so {h < −m/2} ⊂ {h_α < 0} for small α.
3. **SEPARATION section 4.** Say explicitly that the margin m is uniform over K (it is, by contraction), and that p_R = P_π(X_N ∈ E) with the chain started from π. The CLT part of Theorem 1 is a sketch.

## Two remarks on the numbers

- **The proved constants are far below what the simulations show.** Slopes of log(ratio) in 1/α on the saved files: 0.07 to 0.08 in the one-state model (proved 0.025), 0.08 to 0.10 with two states (proved 0.004). The control of the proof has the shape of the frozen optimal path, the real optimal path is surely different. A better control, found numerically and then certified the same way, should give a much bigger proved constant.
- **A free improvement of L.** With the exact log-MGF of the binary filter instead of the sub-Gaussian bound, the Chernoff exponent of frozen RR is 0.30315 (not 0.3) and 0.30410 for the plain learner at 2α/3; with two states 0.35287 (not 0.35156). So 0.0253 → 0.0284 and 0.0040 → 0.0053 without touching the control. It also explains why frozen RR / frozen covariance-matched plain is not 1 in the asynchronous table (1.006, 1.014, 1.030, 1.068): same covariance, but the kernels have different ∫k⁴, so the tails are a bit different. This part is not an effect of the max; real RR / frozen RR is the clean measure of it.
