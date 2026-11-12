# Decision-oriented extrapolation: direct comparison and path audit

The student-dilemma example does not show a finite-step benefit of the frozen-rate weight over the variance weight. All four tested steps favor the variance weight, with paired 95% intervals excluding equality. Both weights improve over RR on this example. The frozen-policy paths for all three estimators leave a learner policy cell before the combined estimator makes its first error. Consequently the computed rates are not certified rates for nonlinear Q-learning.

## Three weights and numerical rates

Two learners share the same uniform-action trajectory and use steps alpha and 2 alpha. The reported estimate is `(1+w) Q_alpha - w Q_2alpha`. We fix all three weights before simulation. The variance weight minimizes the leading stationary variance of the state-1 action gap; it is not the finite-alpha variance optimum. The rate weight is a local bounded refinement of the existing coarse scan, not a proof of a global optimum.

| Criterion | Weight w | Frozen-policy numerical rate | Leading gap variance / alpha |
|---|---:|---:|---:|
| RR | 1.00000000 | 0.49697831 | 26.661206 |
| variance | 0.63773896 | 0.53446927 | 24.911790 |
| rate | 0.72347216 | 0.53828625 | 25.009773 |

The gain over variance weighting is Delta I = 0.00381697. Ignoring every subleading term, this gives a probability ratio exp(-Delta I / alpha) = 0.9265 at alpha=0.05. This is a roughly 7% decrease in the exponent-only approximation, not a finite-step performance guarantee.

The solver uses the full finite-noise tilted Markov matrix. The analytic Perron-root Hessian is checked against independent finite differences. Changing the origin cutoff from 0.005 to 0.01 changes each rate by less than 3e-6. This quantifies a numerical sensitivity of the frozen model; it does not validate freezing the policy.

## Real Q-learning, paired simulations

| alpha | RR P(error) | Variance P(error) | Frozen-rate P(error) | Rate / variance | Paired bootstrap 95% interval |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.0374173 | 0.0161108 | 0.0192136 | 1.1926 | [1.1917, 1.1936] |
| 0.1 | 0.00229764 | 0.000862515 | 0.000994236 | 1.1527 | [1.1483, 1.1570] |
| 0.07 | 0.000233244 | 7.8682e-05 | 8.78812e-05 | 1.1169 | [1.1021, 1.1317] |
| 0.05 | 1.23449e-05 | 4.0062e-06 | 4.22408e-06 | 1.0544 | [1.0321, 1.0774] |

Total: 16,896,000,000 environment transitions. Alpha 0.2, 0.1 and 0.07 each use 512 independent runs of 3,000,000 steps. Alpha 0.05 uses 1,024 runs of 12,000,000 steps. All runs start at q*, discard 100,000 updates and observe every remaining update. Restart after absorption is uniform on states 1–4. The RNG and seeds are stored in the simulation JSON. Each trajectory drives all weights and also a frozen-policy pair. Confidence intervals resample entire independent runs, preserving temporal and cross-weight dependence.

The unextrapolated estimate is also retained as a diagnostic: at alpha=0.2 its error is 0.0151927, lower than either nonzero optimized weight. At the three smaller tested steps both optimized weights improve on the unextrapolated estimate. This comparison concerns stationarity, not time to learn from an arbitrary initialization.

The result is specific to this MDP, ratio 2 and the tested steps. It does not settle whether a rate-based weight can help at smaller steps or on other MDPs.

![Direct comparison](figures/weight_comparison.png)

## Finite-alpha predictions

The hybrid prediction combines exact mean/covariance equations for the frozen recursion with a saddlepoint approximation from its numerical rate curve. These are approximations of probabilities, not exact nonlinear probabilities. Additional rate-curve knots change the predictions by less than 0.4%, while discrepancies with simulation are much larger. Interpolation error does not explain the discrepancy.

| alpha | RR hybrid | Variance hybrid | Frozen-rate hybrid | Hybrid rate / variance |
|---:|---:|---:|---:|---:|
| 0.2 | 0.0366724 | 0.0139775 | 0.0172157 | 1.2317 |
| 0.1 | 0.00184139 | 0.000600583 | 0.000705241 | 1.1743 |
| 0.07 | 0.000175143 | 4.94564e-05 | 5.65684e-05 | 1.1438 |
| 0.05 | 8.41539e-06 | 1.94352e-06 | 2.15719e-06 | 1.1099 |
| 0.04 | 6.18326e-07 | 1.19401e-07 | 1.29503e-07 | 1.0846 |
| 0.03 | 8.39812e-09 | 1.1969e-09 | 1.25257e-09 | 1.0465 |
| 0.02 | 1.71095e-12 | 1.31702e-13 | 1.28832e-13 | 0.9782 |

At alpha=0.05, the frozen simulations give variance-weight error 2.247e-06 and rate-weight error 2.62351e-06. The corresponding nonlinear errors are 4.0062e-06 and 4.22408e-06. Thus even with the same trajectories, replacing max by the optimal action materially changes these tails.

The hybrid eventually favors the rate weight at alpha=0.02, where its predicted error is about 1e-13. There is no direct simulation validation at that step, and the policy-cell failure prevents interpreting this as a prediction certified for nonlinear Q-learning.

## Continuous optimal-path audit

We reconstruct the collocation cubic and solve for every zero and every interior extremum of all eight learner action gaps (four states times two learners). A zero of the combined estimator is checked separately. The combined estimator first reaches its boundary at the endpoint in every case. Nevertheless individual learners have already changed their greedy action.

| Criterion | Minimum Q_alpha state-1 gap | Minimum Q_2alpha state-1 gap | First learner switch before output |
|---|---:|---:|---:|
| RR | 0.337758 | -0.688316 | -9.587075 |
| variance | -0.493131 | -1.826895 | -10.358528 |
| rate | -0.425166 | -1.732960 | -10.881454 |

Times above are alpha-scaled. For example t=-10 corresponds to about 200 updates before the output error at alpha=0.05. In RR, the fast learner crosses the boundary and later returns to a correct greedy action; both endpoint gaps are positive. An endpoint-only check would therefore miss the failure. The rate-optimal path ends almost at a simultaneous tie of the two learners, but both have also crossed earlier. Other states remain in their optimal policy cells.

![Continuous path audit](figures/weight_path_audit.png)

Evaluating the original max-target Hamiltonian on the frozen paths gives nonzero residuals. This is a consistency diagnostic, not a corrected nonlinear rate. Passing a policy-cell audit would also not, by itself, prove a global minimum or a stationary large-deviation principle.

## Concurrent nonlinear-path work on main

While this paired study ran, main added a smoothed-max path calculation. The saved outputs at commit `51d0116f247ca27cac0a4ca8a2053a8da9050e30` contain the following fixed-weight candidates at temperature tau=0.03. These values were read and archived here, not independently recomputed or certified by this study.

| Fixed weight | w in concurrent run | Smoothed-max rate, tau=0.03 |
|---|---:|---:|
| RR | 1.000000 | 0.48605163 |
| variance | 0.637700 | 0.49795262 |
| rate | 0.724900 | 0.50407511 |

The concurrent rate point uses w=0.7249, whereas this paired study fixes w=0.723472. The nonlinear weight has not been re-optimized here. The concurrent RR solve at tau=0.1 failed before a tau=0.03 result was obtained, so continuation and numerical convergence still need validation. These candidate rates leave the observed finite-alpha comparison unchanged. The remaining task is to validate the nonlinear paths and their limiting rates, then optimize that model rather than assume the frozen optimum transfers.

## Interpretation and next decision

This historical comparison fixes the frozen-rate weight w=0.723472. It does not test the later real-max candidate near w=0.8 reported on main. Finite-alpha rankings also depend on subleading terms, so the variance weight winning these four tested steps is compatible with a larger limiting real-max rate at another weight. These data alone do not establish an eventual crossover or identify prefactors as the sole cause.

The direct comparison supports using the inexpensive variance weight on this example. A practical advantage from large-deviation weight selection has not been demonstrated. The finite-step results are compatible with a small leading-rate gain being outweighed by subleading terms. The additional mismatch between frozen and nonlinear simulation must be separated from that finite-step issue.

Before claiming a rate-optimal method for real Q-learning, validate the coupled nonlinear, piecewise-smooth path computation with policy switching, re-optimize its weight, and compare that choice against variance weighting at an equal simulation budget. Keep the broader analysis of Gaussian tail failure and objective mismatch; do not make the present example carry a claim of improved practical weight selection.

## Reproduce

Dependencies: the existing Python requirements, plus a C++17 compiler (`g++`) with OpenMP for the fast common-trajectory simulator. No extra Python packages are needed. From the repository root:

```bash
export OPENBLAS_NUM_THREADS=1
python verify_weight_comparison.py
python paired_weight_comparison.py rates
python paired_weight_comparison.py predict
python refine_weight_predictions.py
python paired_weight_comparison.py simulate
python audit_weight_paths.py
python verify_weight_results.py
python weight_comparison_report.py
```

The rates phase writes temporary collocation paths as NPZ files; the audit also writes CSV projections. The simulation phase writes every independent run to JSONL and preserves paired counts. The committed run data are gzip-compressed JSONL, which the verification script also reads directly. Re-run the rates phase to regenerate the full collocation NPZ files. The report and figures read only saved results. All pre-existing experiment files and results are retained.

## Verification

- Analytic gradients and Hessians versus finite differences, including the tilted-chain eigenvector derivatives.
- Compiled simulator replay versus the Python update on all 15 transition outcomes, with deliberately incorrect greedy actions, terminal rewards, and resets.
- Identical simulation output under different OpenMP thread counts.
- Exact frozen gap moments versus independent-run Monte Carlo: all five moments at all four steps lie within 2.3 marginal MC standard errors.
- Continuous cubic-gap evaluation versus direct projection, with maximum discrepancy below 5e-13.
- Synthetic path tests detect an interior negative margin with positive endpoints and do not misclassify an endpoint tie as an early switch.
- Paired Student intervals and a 5,000-resample independent-run bootstrap agree on the direction of all four comparisons.

Baseline source commit: `c89e3949833905c08e1d41fd675b10a1186887d6`. Results apply to the code and environment described above.
