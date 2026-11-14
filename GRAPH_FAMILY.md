# High-discount separation on any finite deterministic graph (draft, 14 Nov)

Status: draft, not reviewed by anybody. Numbers checked by `graph_family_check.py` (exact fractions for the ten-state example). Not in the submission.

## Setting

Optimal stopping on a deterministic graph. Each state $i$ has a continue action A, which goes to $f(i)$ with reward $\mu_i+\sigma Z_i$, and a stop action B with a deterministic reward $b_i$. The $Z_i$ are independent standard Gaussians, synchronous sampling, A optimal in every state with gap $\Delta_i>0$. The map $f$ is arbitrary: branches, long chains, several cycles. Let $m_i$ be the length of the cycle that state $i$ finally enters. Error event: full policy error, all states (tree states too). $a=1-\gamma$, limit $\alpha\to0$ first.

This is in the class of Theorem 2, so every exponent below is the value of the variational problem.

## Claims

(G1) Equal gaps $\Delta_i=\Delta$, $r=\Delta/\sigma$, $m_*=\min_i m_i$:
$$I_{F,RR}=\tfrac{c+1}{c}\,a\,m_*r^2\,(1+O(a)),\qquad I_{R,RR}\le a\,m_*r^2e^{2\kappa_ca}\quad(1-\gamma\le\log\tfrac{c+3}4/\kappa_c),$$
so $\limsup_{\gamma\uparrow1}I_{R,RR}/I_{F,RR}\le c/(c+1)$.

(G2) Unequal gaps. $B=\min_i m_i\Delta_i^2$. If a cycle $C$ has equal gaps $\Delta_C$, $A=|C|\Delta_C^2$. Then
$$\limsup_{\gamma\uparrow1}\frac{I_{R,RR}}{I_{F,RR}}\le\frac c{c+1}\frac AB .$$
Note $B\le A$ always (the states of $C$ are in the minimum), so the condition $A/B<(c+1)/c$ says: no state has a frozen bottleneck that is cheaper than the controlled cycle by more than the factor $(c+1)/c$.

(G3) The same bounds hold with the real plain learner at step $c\alpha/(c+1)$ in place of frozen RR: its exponent is $\frac{c+1}c aB(1+O(a))$, by Corollary 1 and the variance below. This is the natural reference. Matching instead "the largest marginal variance" makes the plain exponent equal to the frozen RR exponent by construction, so it says nothing more than real/frozen.

## Proof

*Frozen side.* $P_{i,f(i)}=1$, $M=I-\gamma P$. Let $\Pi$ be the spectral projection of $P$ at the eigenvalue 1; it is the Cesaro limit of $P^t$, so $\Pi_{ij}=1/m_i$ when $j$ is on the cycle of $i$, and $0$ otherwise. $P\Pi=\Pi P=\Pi$, hence $M\Pi=a\Pi$ and $e^{-bMt}\Pi=e^{-bat}\Pi$. On the range of $I-\Pi$ the eigenvalues of $P$ are the roots of unity $\omega\ne1$ of the cycles (simple) and $0$ (nilpotent tree part, Jordan blocks up to the tree depth). So the eigenvalues of $M$ there have real part $\ge\min(1-\cos(2\pi/m),\,1-\gamma\cos(2\pi/m))\ge\min_m(1-\cos(2\pi/m))\cdot\gamma>0$ uniformly for $\gamma$ near 1, and $\|e^{-bMt}(I-\Pi)\|\le K(1+t)^{d}e^{-\delta bt}$ with $K,\delta,d$ fixed by the graph. Then
$$\Sigma_{bb'}=\frac{bb'}{r^2}\int_0^\infty e^{-bMt}e^{-b'M^\top t}dt=\frac{bb'}{r^2}\frac{\Pi\Pi^\top}{(b+b')a}+O(1),\qquad(\Pi\Pi^\top)_{ii}=\frac1{m_i}.$$
Plain: $\sigma^2_{P,i}=1/(2ar^2m_i)+O(1)$. RR: $[c^2\Sigma_{11}-2c\Sigma_{1c}+\Sigma_{cc}]_{ii}/(c-1)^2$, the slow part is $\frac{1}{ar^2m_i(c-1)^2}(\tfrac{c^2}2-\tfrac{2c^2}{1+c}+\tfrac{c^2}{2c})=\frac{c}{(c+1)}\frac1{2ar^2m_i}$. The frozen model is linear Gaussian, so the value of $\{h_i\le0\}$ is $1/(2\sigma_{RR,i}^2)$ and the value of the union is the minimum over $i$ (Lemma B.11 + Cauchy-Schwarz, as in Theorem 5). With gaps: replace $r^2$ by $\Delta_i^2/\sigma^2$ in state $i$.

*Real side.* Take the cycle $C$ (shortest one in G1). Its states only look at states of $C$, so its dynamics do not see the rest of the graph. With equal gaps on $C$, normalise $y_i=(Q(i,A)-b_i)/\Delta_C$: since $\max(Q(f(i),A),b_{f(i)})=b_{f(i)}+\Delta_C(y_{f(i)})_+$ and the equilibrium is $y=1$, the drift is $a+\xi_i-y_i+\gamma(y_{f(i)})_+$, the homogeneous cycle of Section 2.3 with $r=\Delta_C/\sigma$, whatever the $\mu_i$ and $b_i$. Put the control of Theorem 4 on the channels of $C$ and no tilt elsewhere. Step 3 of Theorem 5 gives RR gaps $\le0$ on all of $C$ at time 0, so the full policy is wrong, with cost $|C|$ times the one-state cost. Theorem 2 turns this into the upper bound on the real exponent.

*Ratio.* Divide. For G3 use Corollary 1 for the plain learner.

## Finite discount factor: the leading form is not enough

The $O(a)$ correction depends on the graph (tree depth) and always lowers the frozen exponent in the checks. On 30 random graphs with up to 12 states, $I_{F,RR}/(\frac{c+1}c a m_*)$ is in $[0.833,1]$ at $\gamma=.99$, $[0.978,1]$ at $.999$, $[0.998,1]$ at $.9999$. So a strict separation at a fixed $\gamma$ needs the exact Lyapunov value, not the leading formula.

## Ten-state example (exact)

$f=(1,2,0,0,3,3,1,6,6,8)$: a 3-cycle with branches and a chain of depth 3. $\gamma=99/100$, $c=2$, $r=1$, Gaussian.
- Frozen RR exponent $=1/(2\max_i\sigma^2_{RR,i})=0.03954666285\ldots$ (exact fraction in `results/graph_family_check.json`). The worst state is the tree state 9; the plain learner has its largest variance on the cycle (states 0-2).
- The leading form would give $0.045$: the tree lowers the frozen exponent by 12%.
- Real RR $\le 3a\,4^{a}<3a\cdot\frac{103}{100}=0.0309$ (because $(103/100)^{50}>4$).
- Hence $\lim\alpha\log(p_R/p_F)=V_F-V_R>0.008647$. Uses Theorems 2 and 4 (analytic control), no optimiser.
- Replay on the real 20-dimensional pair: RR gaps at the end $-0.0051$ on the cycle, positive on the tree.

## Sampled transitions (plan, not done)

$(1-\delta)$ the old successor, $\delta$ a random jump, transitions sampled in the update. Coupling with the $\delta=0$ chain: the difference $e$ is driven every step with probability $\delta$ by a term $\alpha\gamma(Q(j)-Q(f(i)))$. With bounded rewards this is bounded, and by contraction the stationary $e$ has mean $O(\delta/a)$ and, for a fixed margin $\eta$, $\limsup\alpha\log P(\|e\|>\eta)\le-J(\eta,\delta)$ with $J\to\infty$ as $\delta\to0$ (Chernoff for Bernoulli($\delta$) counts). Real side: keep the strict margin of the certificate. Frozen side: frozen model of the perturbed MDP (its $Q^*$ moves by $O(\delta)$, the optimal policy does not change for small $\delta$), coupled the same way, then the Chernoff bound with the threshold relaxed by $\eta$. This gives $\liminf\alpha\log(p_R/p_F)>0$ for small $\delta>0$ in the two certified binary examples, without Theorem 2. It needs bounded rewards; for the Gaussian graph theorem it would need more work. The admissible $\delta$ will be small.

## Two more general statements (14 Nov, draft)

**One-sided law (pathwise, very general).** Stopping structure: the competing action B does not bootstrap (terminal, deterministic or learned from terminal rewards only). Then for ANY transitions (also sampled), any sampling scheme (also asynchronous), any noise and every step $\alpha\le1$: with the same samples and the same start, $Q^R_n(s,A)\ge Q^F_n(s,A)$ for all $n$, because $\max(Q(s',A),Q(s',B))\ge Q(s',\pi^*(s'))$ and the update is increasing for $\alpha\le1$. So for every read-out with nonnegative weights (one learner, a convex combination of learners, Polyak or tail averages of one learner) a real error implies a frozen error, and $p_R^\alpha\le p_F^\alpha$ at every $\alpha$. The linearization can only be conservative; negative weights are necessary for the failure. Not pathwise in general MDPs, where the competing action also bootstraps.

**Separation criterion (class of Theorem 2, any deterministic MDP).** If some control $v$ with cost $<V_F$ puts the real read-out strictly inside the error set, then $V_R<V_F$ (Theorem 2; the open error set and continuity of the real control-to-path map). For Gaussian noise the frozen minimizer is explicit, $v^*=-\Delta_ik_i/\|k_i\|^2$ (impulse response of the worst gap), so one ODE solve tests an instance; with interval arithmetic it becomes a certificate. `separation_criterion_check.py`: on 40 random stopping graphs the test fires in 40-90% of the cases for $\gamma\le.8$ and less often near 1 (9/40 and 4/40 at $\gamma=.99$); at high $\gamma$ the real optimal path is far from the frozen one (one-state at $\gamma=.95$: the test does not fire, but Theorem 4 gives a large separation). So the criterion covers moderate discount factors and G1/G2 cover high ones. When it does not fire nothing is concluded. The single-learner read-out never enters the error set, as the one-sided law says.

A theorem "every signed combination separates on every MDP" is false: if every action terminates there is no bootstrap and real = frozen. The right form is: negative weights are necessary (general), and sufficient on explicit families and under a checkable criterion.
