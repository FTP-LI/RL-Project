"""Compare right ankle requests, sent commands and physical angles by handoff time."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-ankle-blend'
with (out/'ankle.csv').open() as f:rows=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(3,2,figsize=(9.4,6.3),layout='constrained',sharex='col')
for j,(w,start,end,t) in enumerate([('465',0,25,14),('167',27,40,32)]):
    for arm,lab,c,ls in zip(('selected-first','selected-repeat','early-integral'),('Original A','Original B','Half gain'),('#36569d','#008471','#b34c18'),('-','--','-')):
        seq=[r for r in rows if r['world']==w and r['role']==arm and start<=int(r['offset'])<=end]
        for i,(key,label) in enumerate([('raw','Policy'),('target','Sent'),('angle','Measured')]):
            ax=axes[i,j]
            ax.plot([int(r['offset']) for r in seq],[float(r[key]) for r in seq],color=c,ls=ls,marker='.',label=lab)
            if j==0:ax.set_ylabel(label+' (rad)')
    for ax in axes[:,j]:
        ax.axvline(t,ls=':',lw=1,color='#333333')
        ax.grid(axis='y',alpha=.22)
    axes[0,j].set_title('Case '+w+(' | transition' if j==0 else ' | full standing policy'))
    axes[2,j].set_xlabel('Controls after handoff (20 ms each)')
axes[0,0].legend(ncol=3,loc='upper left',fontsize=8,columnspacing=.7,handlelength=1.8)
fig.savefig(out/'ankle.png',dpi=136)
