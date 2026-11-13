# Reference audit for the Zenodo v1 preparation

Checked on 13 November 2026 against publisher records, official proceedings, author pages or author-deposited preprints.

All 41 cited works have an identifiable primary source. Bibliographic existence and the scope of the cited claim were checked. This is not a full re-review of every proof in these works. No third-party papers are bundled in the release.

## Corrections and scope decisions

- Added a primary URL to every entry and verified DOI links where included.
- Updated Prelimit Coupling to its Operations Research publication, 74(6):3342-3358 (2026), DOI 10.1287/opre.2024.1538. The text explicitly identifies arXiv v3 when citing Theorem 3.6(3). This result is about the mean bias, not all joint moments.
- Retained the 2023 SIGMETRICS extended abstract for Huo et al.; its DOI is linked by the official ACM proceedings TOC. The full arXiv version is also identified. The later journal publication is not needed to support the cited historical claim.
- Completed verified volume and page fields for Qu-Wierman, Mou et al., Chen et al., and the two ICML heavy-tail papers.
- Cited the English Mogulskii publication as 1977, DOI 10.1137/1121035. The publisher and [MathNet](https://www.mathnet.ru/php/archive.phtml?jrnid=tvp&option_lang=eng&paperid=3348&wshow=paper) distinguish it from the 1976 Russian original.
- Kept print-issue years for Li et al. (2024) and Chen et al. (2024), rather than their 2023 online-first dates.
- Removed the broad claim that stationary decision exponents had never been studied for constant-step Q-learning. The paper states its specific object instead.
- Replaced the blanket claim that finite-sample bounds are now sharp with a distinction between available bounds and results that prove sharpness in specified settings.
- Distinguished Gaussian approximations from rigorous stationary-limit results, and averaged-iterate CLTs from last-iterate results.
- RR in numerical probability is described as an application, not attributed an origin in 2007.

## Entry-by-entry source and cited use

| Citation key | Primary source | What it supports |
|---|---|---|
| zhang2024 | [Source](https://rlj.cs.umass.edu/2024/papers/Paper144.html) | Stationary convergence, bias expansion, averaged-iterate CLT and RR for Q-learning. |
| prelimit2026 | [Source](https://pubsonline.informs.org/doi/10.1287/opre.2024.1538) | Scaled stationary limits and Type-B mean-bias bounds. Theorem 3.6(3) refers to arXiv v3. |
| chen2025 | [Source](https://doi.org/10.1214/24-AAP2143) | Concentration for contractive SA with additive and multiplicative noise. |
| azizian2024 | [Source](https://proceedings.mlr.press/v235/azizian24a.html) | Long-run SGD distributions studied through large deviations. |
| dembo2010 | [Source](https://link.springer.com/book/10.1007/978-3-642-03311-7) | Second-edition source for Mogulskii, contraction and exponential equivalence. |
| dieuleveut2020 | [Source](https://doi.org/10.1214/19-AOS1850) | Constant-step SGD, Markov-chain methods, moment expansions and RR. |
| pages2007 | [Source](https://www.degruyterbrill.com/document/doi/10.1515/MCMA.2007.003/html) | Weak-error RR for Euler schemes; variance control through coupled increments. |
| durmus2016 | [Source](https://papers.nips.cc/paper_files/paper/2016/hash/03f544613917945245041ea1581df0c2-Abstract.html) | Correlated SG-MCMC chains and RR bias/mean-square-error guarantees. |
| huo2023 | [Source](https://www.sigmetrics.hosting.acm.org/opentoc/sigmetrics23toc.html) | Markovian linear SA, stationary bias expansion and multi-step RR. Official TOC links DOI 10.1145/3578338.3593526. |
| allmeier2024 | [Source](https://papers.nips.cc/paper_files/paper/2024/hash/f949c1f490beb42124a267b7476cd353-Abstract-Conference.html) | Bias calculation for constant-step SA with Markovian noise. |
| pflug1986 | [Source](https://epubs.siam.org/doi/10.1137/0324039) | Small-step limits of stationary distributions in constrained SA. |
| fort1999 | [Source](https://epubs.siam.org/doi/10.1137/S0363012997328610) | Invariant distributions of constant-step Markovian stochastic algorithms. |
| mandt2017 | [Source](https://jmlr.org/papers/v18/17-214.html) | Gaussian stationary approximation and Bayesian interpretation of constant-step SGD. |
| yu2021 | [Source](https://proceedings.neurips.cc/paper/2021/hash/21ce689121e39821d07d04faab328370-Abstract.html) | Averaged-iterate CLT and stationary-mean bias in non-convex SGD. |
| polyak1992 | [Source](https://epubs.siam.org/doi/10.1137/0330046) | Averaging in stochastic approximation. |
| bach2013 | [Source](https://proceedings.neurips.cc/paper/2013/hash/7fe1f8abaad094e0b5cb1b01d712f708-Abstract.html) | Constant-step averaged SGD for least squares without strong convexity. |
| watkins1992 | [Source](https://link.springer.com/article/10.1007/BF00992698) | Classical tabular Q-learning convergence. |
| tsitsiklis1994 | [Source](https://www.mit.edu/~jnt/Papers/J052-94-jnt-q.pdf) | Asynchronous SA and Q-learning convergence. |
| borkar2000 | [Source](https://epubs.siam.org/doi/10.1137/S0363012997331639) | ODE methods for SA and reinforcement learning convergence. |
| szepesvari1997 | [Source](https://papers.neurips.cc/paper_files/paper/1997/hash/cd0dce8fca267bf1fb86cf43e18d5598-Abstract.html) | Asymptotic Q-learning convergence rates. |
| evendar2003 | [Source](https://jmlr.org/papers/v5/evendar03a.html) | Q-learning convergence rates with decreasing learning rates. |
| beck2012 | [Source](https://www.sciencedirect.com/science/article/abs/pii/S016769111200179X) | First-moment bounds for constant-step Q-learning; not cited as a sharp minimax result. |
| wainwright2019 | [Source](https://arxiv.org/abs/1905.06265) | Cone-contractive SA and sharp sup-norm Q-learning bounds. |
| qu2020 | [Source](https://proceedings.mlr.press/v125/qu20a.html) | Finite-time asynchronous SA and Q-learning bounds. |
| chen2024lyapunov | [Source](https://pubsonline.informs.org/doi/10.1287/opre.2022.0249) | Generalized-Moreau-envelope finite-sample analysis for Markovian SA. |
| li2024 | [Source](https://pubsonline.informs.org/doi/10.1287/opre.2023.2450) | Matching Q-learning sample-complexity bounds for specified synchronous settings. |
| thrun1993 | [Source](https://publications.ri.cmu.edu/issues-in-using-function-approximation-for-reinforcement-learning) | Overestimation from the max with function approximation. |
| hasselt2010 | [Source](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html) | Double Q-learning and estimation bias. |
| mou2020 | [Source](https://proceedings.mlr.press/v125/mou20a.html) | Polyak-Ruppert averaging and concentration for linear SA. |
| durmus2021 | [Source](https://proceedings.neurips.cc/paper_files/paper/2021/hash/fc95fa5740ba01a870cfa52f671fe1e4-Abstract.html) | High-probability bounds for fixed-step linear SA, including limits of exponential concentration. |
| hodgkinson2021 | [Source](https://proceedings.mlr.press/v139/hodgkinson21a.html) | Heavy-tailed stationary behavior caused by multiplicative noise. |
| gurbuzbalaban2021 | [Source](https://proceedings.mlr.press/v139/gurbuzbalaban21a.html) | Heavy-tailed stationary laws in SGD. |
| farahmand2011 | [Source](https://proceedings.neurips.cc/paper/2011/hash/013d407166ec4fa56eb1e1f8cbe183b9-Abstract.html) | Role of the action gap in policy quality. |
| bellemare2016 | [Source](https://ojs.aaai.org/index.php/AAAI/article/view/10303) | Action-gap-increasing operators. Publisher search record and author preprint arXiv:1512.04860 corroborate the record. |
| glynn2004 | [Source](https://web.stanford.edu/~glynn/papers/2004/GJuneja04.html) | Large-deviation rates for false selection in ordinal optimization. |
| audibert2010 | [Source](https://www.microsoft.com/en-us/research/publication/best-arm-identification-multi-armed-bandits/) | Best-arm identification; also checked against the official COLT 2010 accepted-paper list. |
| kaufmann2016 | [Source](https://www.jmlr.org/papers/v17/kaufman16a.html) | Best-arm complexity and probability-of-error guarantees. |
| freidlin2012 | [Source](https://link.springer.com/book/10.1007/978-3-642-25847-3) | Classical small-random-perturbation and quasipotential theory; third edition. |
| dupuis1989 | [Source](https://epubs.siam.org/doi/10.1137/0327059) | Large deviations for stochastic approximation. |
| kushner2003 | [Source](https://link.springer.com/book/10.1007/b97441) | Second-edition SA and recursive-algorithm background. |
| mogulskii1977 | [Source](https://epubs.siam.org/doi/10.1137/1121035) | Path LDP for random walks. English publication: 1977; original Russian paper: 1976, as confirmed by MathNet. |
