"""Draw timing differences for every route; units are milliseconds on logged paths."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-gate-timing'
with (out/'timing.csv').open() as f:events=list(csv.DictReader(f))
fig,axes=plt.subplots(1,3,figsize=(10,4.5),layout='constrained',sharex=True,sharey=True)
for i,(role,title) in enumerate(zip(['selected-first','selected-repeat','entry-wait'],['Original A','Original B','Wait'])):
    ax=axes[i]
    group=[r for r in events if r['role']==role]
    ax.axvline(0,color='#5B6575',lw=1.2)
    for name,dy,color,label in [('single',-.16,'#14638A','Current sample'),('mean',.16,'#B74D1E','Five samples')]:
        x=[20*(int(r[name])-int(r['true'])) for r in group]
        y=np.arange(8)+dy
        ax.hlines(y,0,x,color=color,lw=2)
        ax.scatter(x,y,color=color,s=28,label=label)
    ax.set_title(title,loc='left',weight='bold',fontsize=11)
    ax.spines[['top','right','left']].set_visible(False)
    ax.set_yticks(range(8),[v['world'] for v in group])
    ax.set_xticks(range(-400,501,200))
    ax.set_xlim(-430,530)
    ax.grid(axis='x',alpha=.2)
axes[0].invert_yaxis();axes[0].set_ylabel('Scenario')
fig.supxlabel('First eligible time relative to true tilt (ms)     /     earlier < 0 < later',fontsize=10)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=2,frameon=False)
fig.savefig(out/'timing.png',dpi=130)
