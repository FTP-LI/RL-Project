"""Measured components, pitch requests and feedback from the two original controllers."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv,numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-return-axes'
with (out/'axes.csv').open() as f:rows=list(csv.DictReader(f))
fig,axes=plt.subplots(4,2,figsize=(11.2,9),sharex=True,layout='constrained')
series=[('vertical','Vertical component (rad/s)'),('horizontal','Horizontal magnitude (rad/s)'),
        ('left_bw','Left load (body weights)'),('right_bw','Right load (body weights)'),
        ('pitch_sum','Sum of hip pitch targets (rad)'),('Hz_mNms','Angular momentum Z (mN m s)'),
        ('right_rate','Right hip pitch speed (rad/s)'),('head_rel','Head and neck relative term (rad/s)')]
for ax,(key,title) in zip(axes.flat,series):
    for role,c,ls in [('selected-first','#056e7a','-'),('selected-repeat','#bd4b23','--')]:
        data=[r for r in rows if r['role']==role and r['stage']=='rise-hip-slew' and r['world']=='677' and 388<=int(r['k'])<=418]
        x=[int(r['k']) for r in data];y=[float(r[key]) for r in data]
        ax.plot(x,y,label=role,lw=2,c=c,ls=ls)
    ax.axvspan(403,407,color='#8fc8b3',alpha=.19)
    ax.axvline(408,color='.25',lw=1,ls=':')
    if key=='pitch_sum':ax.axhline(.45,c='.35',ls=':')
    if key in ('vertical','Hz_mNms','right_rate','head_rel'):ax.axhline(0,c='.5',lw=.8)
    ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    ax.set_title(title,loc='left',fontsize=11)
    ax.set_xticks([388,393,398,403,408,413,418])
axes[0,0].legend(loc='lower right',fontsize=8,frameon=False)
for ax in axes[-1]:ax.set_xlabel('Control step (20 ms)')
fig.savefig(out/'axes.png',dpi=125);plt.close(fig)
