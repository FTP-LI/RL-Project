"""Independent lookup example. Draw 677 raw-policy history versus previous target feedback."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'records/reports/stand-package-feedback'
with np.load(out/'samples.npz') as z:d=dict(z)
with np.load(out/'outputs.npz') as z:y=dict(z)
with np.load(out/'controller.npz') as z:ctrl=dict(z)
i,=np.flatnonzero((d['role']=='entry-wait')&(d['world']==677))
steps=d['entry'][i]+np.arange(24,51)
prev=d['prev'][i,24:]
bad=prev+np.clip(np.clip(d['home']+y['sent'][i,24:],*d['limits'].T)-prev,-.04,.04)
bad[:,11]+=d['hip'][i,24:]
fig,axes=plt.subplots(2,1,figsize=(9,5.5),sharex=True,layout='constrained')
for j,(ax,idx,title) in enumerate(zip(axes,[4,10],['Left ankle','Right hip roll'])):
    ax.plot(steps,d['cmd'][i,24:,idx],color='#153b5c',lw=3,label='Simulation')
    ax.plot(steps,ctrl['cmd'][i,:,idx],color='#13a17c',marker='o',ms=4,lw=0,label='Replayed controller')
    ax.plot(steps,bad[:,idx],color='#b44e17',ls='--',marker='.',ms=4,label='Previous target as history')
    ax.set_ylabel('Target (rad)')
    ax.set_title(title,loc='left',fontsize=11)
    k=[388,392][j];ax.axvline(k,color='#7D8790',ls=':')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.22)
axes[1].set_xticks(steps[::2]);axes[1].set_xlabel('World 677    /    Wait    /    control step')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
fig.savefig(out/'feedback.png',dpi=125)
