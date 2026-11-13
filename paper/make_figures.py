"""Format existing phase data and the saved certified control for the manuscript.

No path optimization, simulation, new parameter points, or numerical validation is run.
"""
from fractions import Fraction as F
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import certify_phase as cert


def save(fig,path):
    fig.savefig(path.with_suffix('.svg'),bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    plt.close(fig)


def main():
    out=ROOT/'paper/figures';out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.labelsize':10,'legend.fontsize':9,
                         'svg.fonttype':'none','pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    data=json.loads((ROOT/'results/phase_results.json').read_text())['diagram']
    fig,ax=plt.subplots(figsize=(6.4,2.9))
    u=np.linspace(0,3,401)
    variance=(1+u)**2/2-4*u*(1+u)/3+u*u
    ax.plot(u,1/(2*variance),color='black',lw=1.8,label='Frozen: analytic')
    for gamma,color in [(0.2,'#4e3982'),(0.5,'#336a91'),(0.8,'#148b85'),(0.95,'#76a71c')]:
        rows=sorted((float(key.split('|')[2]),row['KR']) for key,row in data.items()
                    if float(key.split('|')[0])==2 and float(key.split('|')[1])==gamma)
        x,y=np.array(rows).T
        ax.plot(x,y,'o-',ms=3.2,lw=1.3,color=color,label=fr'Real candidate: $\gamma={gamma}$')
    ax.axvline(1,color='#888888',lw=.8,ls=':')
    ax.set(xlim=(0,3),xlabel=r'Relative weight $u=w(c-1)$',ylabel=r'Normalized action $K=I/(ar^2)$')
    ax.grid(axis='y',alpha=.18);ax.legend(loc='upper right',frameon=False)
    fig.tight_layout();save(fig,out/'paper_phase')

    raw=json.loads(cert.CONTROL.read_text());dt=F(raw['dt'])
    decays=[(cert.exp_negative(b*cert.A*dt),cert.exp_negative(b*dt)) for b in (1,2)]
    boxes=[[F(1),F(1)],[F(1),F(1)]]
    trace=[[1.,1.]]
    for n in raw['mean_numerators']:
        forcing=cert.A+F(n,raw['mean_denominator'])
        for j,(ep,en) in enumerate(decays):
            lo,hi=boxes[j]
            boxes[j]=[cert.down(cert.flow_point(lo,forcing,ep,en)[0]),
                      cert.up(cert.flow_point(hi,forcing,ep,en)[1])]
        trace.append([float(sum(row)/2) for row in boxes])
    trace=np.array(trace);t=(np.arange(len(trace))-len(trace)+1)*float(dt)
    h=2*trace[:,0]-trace[:,1]
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.6))
    mask=t>=-5
    axes[0].plot(t[mask],trace[mask,0],color='#27668d',lw=1.6,label=r'Slow gap $g_1$')
    axes[0].plot(t[mask],trace[mask,1],color='#b84641',lw=1.6,ls='--',label=r'Fast gap $g_2$')
    axes[0].set(xlabel='Time before output',ylabel='Constituent gap')
    axes[0].legend(frameon=False,loc='upper right')
    near=t>=-.5
    axes[1].plot(t[near],h[near],color='#574280',lw=1.6)
    axes[1].plot([0],[h[-1]],'o',color='#b84641',ms=4)
    axes[1].annotate(fr'$h(0)={h[-1]:.2g}$',xy=(0,h[-1]),xytext=(-.43,.0014),
                     fontsize=9,arrowprops={'arrowstyle':'-','lw':.7})
    axes[1].set(xlabel='Time before output',ylabel=r'RR gap $2g_1-g_2$',ylim=(-.0005,.004))
    for ax in axes:ax.axhline(0,color='#555555',lw=.7);ax.grid(alpha=.15)
    fig.tight_layout();save(fig,out/'paper_control')

    # Three-state cycle: replay of the saved control from the equilibrium (display only).
    from scipy.integrate import solve_ivp
    raw=json.loads((ROOT/'controls/three_state_control.json').read_text())
    gam=float(F(raw['gamma']));a3=1-gam;T3=raw['T'];cell=float(F(raw['cell_dt']))
    means=np.array(raw['mean_numerators'],dtype=float)/raw['mean_denominator']
    def rhs(t,g):
        m=means[min(max(int((t+T3)/cell),0),len(means)-1)]
        x=g.reshape(2,3)
        return ((a3+m-x+gam*np.maximum(np.roll(x,-1,axis=1),0))*np.array([1.,2.])[:,None]).ravel()
    sol=solve_ivp(rhs,(-T3,0),np.ones(6),method='DOP853',rtol=1e-9,atol=1e-11,max_step=cell/3,dense_output=True)
    t=np.linspace(-12,0,601);g=sol.sol(t).reshape(2,3,-1);h=2*g[0]-g[1]
    colors=['#b84641','#27668d','#76a71c']
    fig,axes=plt.subplots(1,3,figsize=(6.6,2.5))
    tc=-T3+(np.arange(len(means))+.5)*cell;mc=tc>=-12
    for i in range(3):
        axes[0].plot(tc[mc],means[mc,i],color=colors[i],lw=1.3,label=f'state {i}')
        axes[1].plot(t,g[0,i],color=colors[i],lw=1.3)
        axes[1].plot(t,g[1,i],color=colors[i],lw=1.1,ls='--')
        axes[2].plot(t,h[i],color=colors[i],lw=1.3)
    axes[0].set(xlabel='Time before output',ylabel='Control mean');axes[0].legend(frameon=False,loc='upper left',fontsize=8)
    axes[1].set(xlabel='Time before output',ylabel='Constituent gaps')
    axes[2].set(xlabel='Time before output',ylabel=r'RR gaps $2g_{1,i}-g_{2,i}$')
    for ax in axes:ax.axhline(0,color='#555555',lw=.7);ax.grid(alpha=.15)
    fig.tight_layout();save(fig,out/'paper_three_state')


if __name__=='__main__':main()
