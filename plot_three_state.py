"""Plot saved numerical trajectories; this performs no new path search."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent
r=json.loads((ROOT/'results/three_state_search.json').read_text())
c=json.loads((ROOT/'controls/three_state_control.json').read_text())
t=np.array(r['replay']['times']);g=np.array(r['replay']['gaps'])
u=np.array(c['mean_numerators'])/c['mean_denominator']
tu=-240+(np.arange(len(u))+.5)/10
colors=['#336b95','#ca6b36','#41805c']
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'svg.fonttype':'none'})
fig,axes=plt.subplots(3,1,figsize=(7,8),sharex=True)
for i,color in enumerate(colors):
    mask=tu>=-12;axes[0].plot(tu[mask],u[mask,i],color=color,label=f'State {i}')
    mask=t>=-12
    axes[1].plot(t[mask],g[0,i,mask],color=color)
    axes[1].plot(t[mask],g[1,i,mask],color=color,ls='--')
    axes[2].plot(t[mask],2*g[0,i,mask]-g[1,i,mask],color=color)
for ax in axes:ax.axhline(0,color='#777',lw=.7);ax.grid(alpha=.15)
axes[0].set(ylabel='Tilted sign mean');axes[0].legend(ncol=3,frameon=False)
axes[1].set(ylabel='Constituent gap');axes[1].text(.02,.08,'Solid: slow learner; dashed: fast learner',transform=axes[1].transAxes,fontsize=9)
axes[2].set(ylabel='RR gap',xlabel='Physical time before the decision',xlim=(-12,0))
axes[2].annotate('Certified state-0 upper: -0.01385',xy=(0,-.01385),xytext=(-11,.17),
                 arrowprops={'arrowstyle':'->','lw':.8},fontsize=9)
fig.suptitle('Three-state cycle: independent rewards, shared learner samples',fontsize=12)
fig.tight_layout()
fig.savefig(ROOT/'figures/three_state_path.svg',bbox_inches='tight')
fig.savefig(ROOT/'tmp/three_state_path.png',dpi=140,bbox_inches='tight')
