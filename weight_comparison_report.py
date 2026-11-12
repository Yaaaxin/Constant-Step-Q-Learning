"""Generate the comparison note and scientific figures from saved numbers."""
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from paired_weight_comparison import HERE,RES,PREFIX,load

COLORS={'RR':'#7b3294','variance':'#2166ac','rate':'#d95f02'}
LABELS={'RR':'RR (w=1)','variance':'Variance weight','rate':'Frozen-rate weight'}


def report():
    rates,pred,sim,audit,diagnostics=[load(n) for n in ['rates','prediction','simulation','audit','diagnostics']]
    figdir=HERE/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(15.5,4.7),constrained_layout=True)
    points={d['w']:d['I'] for d in rates['evaluations']}
    archive=json.loads((RES/'extrapolate_results.json').read_text())['rate_first_scan_c2']
    for w,row in archive.items():
        if .5<=float(w)<=1.25 and row['I'] is not None:
            points.setdefault(float(w),row['I'])
    xx=np.array(sorted(points));yy=np.array([points[w] for w in xx])
    axes[0].plot(xx,yy,color='0.5',lw=1.2)
    for name in COLORS:
        row=rates['methods'][name]
        axes[0].scatter(row['w'],row['frozen_policy_rate'],s=50,color=COLORS[name],label=f"{LABELS[name]}: {row['w']:.3f}",zorder=3)
    axes[0].set(xlim=(.55,1.04),ylim=(.49,.545),xlabel='Extrapolation weight w',ylabel='Frozen-policy rate I(w)',title='A small gain in the exponent')
    axes[0].legend(fontsize=8,loc='lower left')
    alphas=sorted(float(a) for a in sim['results'])
    inv=1/np.array(alphas)
    for name in COLORS:
        rows=[sim['results'][str(a)]['models']['real']['methods'][name] for a in alphas]
        axes[1].errorbar(inv,[r['p'] for r in rows],yerr=[1.96*r['se'] for r in rows],fmt='o-',ms=4,color=COLORS[name],label=LABELS[name])
        axes[1].plot(inv,[pred['methods'][name]['predictions'][str(a)]['hybrid'] for a in alphas],'--',color=COLORS[name],lw=1)
    axes[1].set(yscale='log',xlabel='1 / alpha',ylabel='P(wrong action in state 1)',title='Real Q-learning vs hybrid prediction')
    axes[1].legend(fontsize=8)
    axes[1].text(.03,.03,'Solid: real simulation; dashed: frozen-model hybrid\nError bars: 95% independent-run intervals',transform=axes[1].transAxes,fontsize=7)
    vals=[];lower=[];upper=[]
    for a in alphas:
        pair=sim['results'][str(a)]['models']['real']['paired']['rate_minus_variance']
        lo,hi=diagnostics[str(a)]['rate_to_variance_ratio_bootstrap95']
        vals.append(pair['probability_ratio']);lower.append(pair['probability_ratio']-lo);upper.append(hi-pair['probability_ratio'])
    axes[2].errorbar(inv,vals,yerr=[lower,upper],fmt='o-',color=COLORS['rate'],capsize=3)
    axes[2].axhline(1,color='0.3',ls='--',lw=1)
    axes[2].set(xlabel='1 / alpha',ylabel='P(rate weight) / P(variance weight)',
                title='Variance weight wins at tested steps\nPaired 95% bootstrap intervals')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(figdir/'weight_comparison.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True,constrained_layout=True)
    for ax,name in zip(axes,COLORS):
        with (RES/(PREFIX+'path_'+name+'.csv')).open() as file:
            rows=list(csv.DictReader(file))
        time=np.array([float(r['time_before_output']) for r in rows])
        for label,color,style,title in [('Q_alpha_state1','#2166ac','-','Q_alpha'),
            ('Q_2alpha_state1','#b2182b','-','Q_2alpha'),
            ('combined_state1_gap','0.25','--','Combined estimate')]:
            gap=np.array([float(r[label]) for r in rows])
            ax.plot(time,gap,style,color=color,lw=1.7,label=title)
            if label!='combined_state1_gap':ax.fill_between(time,gap,0,where=gap<0,color=color,alpha=.15)
        first=min(m['first_zero_time_before_output'] for m in audit['methods'][name]['margins'].values() if m['early_switch'])
        ax.axvline(first,color='0.5',ls=':',lw=1)
        ax.axhline(0,color='0.4',lw=.8)
        ax.set(title=f"{LABELS[name]}: w={rates['methods'][name]['w']:.6f}; first learner switch at t={first:.2f}",
               ylabel='Optimal minus other action',xlim=(-20,0),ylim=(-2.3,7))
        ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=3,loc='upper right')
    axes[-1].set_xlabel('Time before combined decision error (alpha-scaled time)')
    fig.suptitle('All three frozen-policy paths cross a learner policy boundary early',fontsize=13)
    fig.savefig(figdir/'weight_path_audit.png',dpi=160);plt.close(fig)

    lines=['# Decision-oriented extrapolation: direct comparison and path audit','',
      'The student-dilemma example does not show a finite-step benefit of the frozen-rate weight over the variance weight. All four tested steps favor the variance weight, with paired 95% intervals excluding equality. Both weights improve over RR on this example. The frozen-policy paths for all three estimators leave a learner policy cell before the combined estimator makes its first error. Consequently the computed rates are not certified rates for nonlinear Q-learning.','',
      '## Three weights and numerical rates','',
      'Two learners share the same uniform-action trajectory and use steps alpha and 2 alpha. The reported estimate is `(1+w) Q_alpha - w Q_2alpha`. We fix all three weights before simulation. The variance weight minimizes the leading stationary variance of the state-1 action gap; it is not the finite-alpha variance optimum. The rate weight is a local bounded refinement of the existing coarse scan, not a proof of a global optimum.','',
      '| Criterion | Weight w | Frozen-policy numerical rate | Leading gap variance / alpha |',
      '|---|---:|---:|---:|']
    for n in COLORS:
        row=rates['methods'][n];lines.append(f"| {n} | {row['w']:.8f} | {row['frozen_policy_rate']:.8f} | {row['leading_variance']:.6f} |")
    delta=rates['rate_gain_over_variance']
    lines += ['',f'The gain over variance weighting is Delta I = {delta:.8f}. Ignoring every subleading term, this gives a probability ratio exp(-Delta I / alpha) = {np.exp(-delta/.05):.4f} at alpha=0.05. This is a roughly 7% decrease in the exponent-only approximation, not a finite-step performance guarantee.','',
      'The solver uses the full finite-noise tilted Markov matrix. The analytic Perron-root Hessian is checked against independent finite differences. Changing the origin cutoff from 0.005 to 0.01 changes each rate by less than 3e-6. This quantifies a numerical sensitivity of the frozen model; it does not validate freezing the policy.','',
      '## Real Q-learning, paired simulations','',
      '| alpha | RR P(error) | Variance P(error) | Frozen-rate P(error) | Rate / variance | Paired bootstrap 95% interval |',
      '|---:|---:|---:|---:|---:|---:|']
    for a in sorted(alphas,reverse=True):
        row=sim['results'][str(a)]['models']['real'];m=row['methods'];pair=row['paired']['rate_minus_variance']
        lo,hi=diagnostics[str(a)]['rate_to_variance_ratio_bootstrap95']
        lines.append(f"| {a:g} | {m['RR']['p']:.6g} | {m['variance']['p']:.6g} | {m['rate']['p']:.6g} | {pair['probability_ratio']:.4f} | [{lo:.4f}, {hi:.4f}] |")
    transitions=sum(len(b['alphas'])*b['runs']*b['steps'] for b in sim['budgets'])
    lines += ['',f'Total: {transitions:,} environment transitions. Alpha 0.2, 0.1 and 0.07 each use 512 independent runs of 3,000,000 steps. Alpha 0.05 uses 1,024 runs of 12,000,000 steps. All runs start at q*, discard 100,000 updates and observe every remaining update. Restart after absorption is uniform on states 1–4. The RNG and seeds are stored in the simulation JSON. Each trajectory drives all weights and also a frozen-policy pair. Confidence intervals resample entire independent runs, preserving temporal and cross-weight dependence.','',
      'The unextrapolated estimate is also retained as a diagnostic: at alpha=0.2 its error is 0.0151927, lower than either nonzero optimized weight. At the three smaller tested steps both optimized weights improve on the unextrapolated estimate. This comparison concerns stationarity, not time to learn from an arbitrary initialization.','',
      'The result is specific to this MDP, ratio 2 and the tested steps. It does not settle whether a rate-based weight can help at smaller steps or on other MDPs.','',
      '![Direct comparison](figures/weight_comparison.png)','',
      '## Finite-alpha predictions','',
      'The hybrid prediction combines exact mean/covariance equations for the frozen recursion with a saddlepoint approximation from its numerical rate curve. These are approximations of probabilities, not exact nonlinear probabilities. Additional rate-curve knots change the predictions by less than 0.4%, while discrepancies with simulation are much larger. Interpolation error does not explain the discrepancy.','',
      '| alpha | RR hybrid | Variance hybrid | Frozen-rate hybrid | Hybrid rate / variance |',
      '|---:|---:|---:|---:|---:|']
    for a in sorted(float(a) for a in pred['methods']['RR']['predictions'])[::-1]:
        values={n:pred['methods'][n]['predictions'][str(a)]['hybrid'] for n in COLORS}
        lines.append(f"| {a:g} | {values['RR']:.6g} | {values['variance']:.6g} | {values['rate']:.6g} | {values['rate']/values['variance']:.4f} |")
    lines += ['',
      'At alpha=0.05, the frozen simulations give variance-weight error %.6g and rate-weight error %.6g. The corresponding nonlinear errors are %.6g and %.6g. Thus even with the same trajectories, replacing max by the optimal action materially changes these tails.' % tuple(sim['results']['0.05']['models'][model]['methods'][n]['p'] for model in ['linear','real'] for n in ['variance','rate']),
      '',
      'The hybrid eventually favors the rate weight at alpha=0.02, where its predicted error is about 1e-13. There is no direct simulation validation at that step, and the policy-cell failure prevents interpreting this as a prediction certified for nonlinear Q-learning.','',
      '## Continuous optimal-path audit','',
      'We reconstruct the collocation cubic and solve for every zero and every interior extremum of all eight learner action gaps (four states times two learners). A zero of the combined estimator is checked separately. The combined estimator first reaches its boundary at the endpoint in every case. Nevertheless individual learners have already changed their greedy action.','',
      '| Criterion | Minimum Q_alpha state-1 gap | Minimum Q_2alpha state-1 gap | First learner switch before output |',
      '|---|---:|---:|---:|']
    for name in COLORS:
        row=audit['methods'][name];m=row['margins']
        first=min(v['first_zero_time_before_output'] for v in m.values() if v['early_switch'])
        lines.append(f"| {name} | {m['Q_alpha_state1']['minimum_gap']:.6f} | {m['Q_2alpha_state1']['minimum_gap']:.6f} | {first:.6f} |")
    lines += ['',
      'Times above are alpha-scaled. For example t=-10 corresponds to about 200 updates before the output error at alpha=0.05. In RR, the fast learner crosses the boundary and later returns to a correct greedy action; both endpoint gaps are positive. An endpoint-only check would therefore miss the failure. The rate-optimal path ends almost at a simultaneous tie of the two learners, but both have also crossed earlier. Other states remain in their optimal policy cells.','',
      '![Continuous path audit](figures/weight_path_audit.png)','',
      'Evaluating the original max-target Hamiltonian on the frozen paths gives nonzero residuals. This is a consistency diagnostic, not a corrected nonlinear rate. Passing a policy-cell audit would also not, by itself, prove a global minimum or a stationary large-deviation principle.','',
      '## Interpretation and next decision','',
      'The direct comparison supports using the inexpensive variance weight on this example. A practical advantage from large-deviation weight selection has not been demonstrated. The finite-step results are compatible with a small leading-rate gain being outweighed by subleading terms. The additional mismatch between frozen and nonlinear simulation must be separated from that finite-step issue.','',
      'Before claiming a rate-optimal method for real Q-learning, validate the coupled nonlinear, piecewise-smooth path computation with policy switching, re-optimize its weight, and compare that choice against variance weighting at an equal simulation budget. Keep the broader analysis of Gaussian tail failure and objective mismatch; do not make the present example carry a claim of improved practical weight selection.','',
      '## Reproduce','',
      'Dependencies: the existing Python requirements, plus a C++17 compiler (`g++`) with OpenMP for the fast common-trajectory simulator. No extra Python packages are needed. From the repository root:','',
      '```bash',
      'export OPENBLAS_NUM_THREADS=1',
      'python verify_weight_comparison.py',
      'python paired_weight_comparison.py rates',
      'python paired_weight_comparison.py predict',
      'python refine_weight_predictions.py',
      'python paired_weight_comparison.py simulate',
      'python audit_weight_paths.py',
      'python verify_weight_results.py',
      'python weight_comparison_report.py',
      '```','',
      'The rates phase writes temporary collocation paths as NPZ files; the audit also writes CSV projections. The simulation phase writes every independent run to JSONL and preserves paired counts. The committed run data are gzip-compressed JSONL, which the verification script also reads directly. Re-run the rates phase to regenerate the full collocation NPZ files. The report and figures read only saved results. All pre-existing experiment files and results are retained.','',
      '## Verification','',
      '- Analytic gradients and Hessians versus finite differences, including the tilted-chain eigenvector derivatives.',
      '- Compiled simulator replay versus the Python update on all 15 transition outcomes, with deliberately incorrect greedy actions, terminal rewards, and resets.',
      '- Identical simulation output under different OpenMP thread counts.',
      '- Exact frozen gap moments versus independent-run Monte Carlo: all five moments at all four steps lie within 2.3 marginal MC standard errors.',
      '- Continuous cubic-gap evaluation versus direct projection, with maximum discrepancy below 5e-13.',
      '- Synthetic path tests detect an interior negative margin with positive endpoints and do not misclassify an endpoint tie as an early switch.',
      '- Paired Student intervals and a 5,000-resample independent-run bootstrap agree on the direction of all four comparisons.','',
      f'Baseline source commit: `{rates["base_commit"]}`. Results apply to the code and environment described above.','']
    concurrent_path=RES/(PREFIX+'concurrent_maxpath.json')
    if concurrent_path.exists():
        concurrent=json.loads(concurrent_path.read_text())
        section=['## Concurrent nonlinear-path work on main','',
          'While this paired study ran, main added a smoothed-max path calculation. The saved outputs at commit `'+concurrent['source_commit']+'` contain the following fixed-weight candidates at temperature tau=0.03. These values were read and archived here, not independently recomputed or certified by this study.','',
          '| Fixed weight | w in concurrent run | Smoothed-max rate, tau=0.03 |',
          '|---|---:|---:|']
        for name in ['RR','variance','rate']:
            row=concurrent['maxpath']['2.0'][name]
            section.append(f"| {name} | {row['w']:.6f} | {row['I_max_tau0.03']:.8f} |")
        section+=['',
          'The concurrent rate point uses w=0.7249, whereas this paired study fixes w=0.723472. The nonlinear weight has not been re-optimized here. The concurrent RR solve at tau=0.1 failed before a tau=0.03 result was obtained, so continuation and numerical convergence still need validation. These candidate rates leave the observed finite-alpha comparison unchanged. The remaining task is to validate the nonlinear paths and their limiting rates, then optimize that model rather than assume the frozen optimum transfers.','']
        at=lines.index('## Interpretation and next decision')
        lines[at:at]=section
    (HERE/'WEIGHT_COMPARISON.md').write_text('\n'.join(lines))
    print('Wrote WEIGHT_COMPARISON.md and two figures',flush=True)


if __name__=='__main__':
    report()
