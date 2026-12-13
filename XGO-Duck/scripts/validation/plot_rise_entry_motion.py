"""Use the same speed limit and window on both handoffs."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-motion'
with (out/'motion.csv').open() as f:rows=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(9.2,4.9),layout='constrained',sharex='col')
for j,(w,budget) in enumerate([('297',40),('677',54)]):
    for arm,lab,c,ls in zip(('selected-first','selected-repeat','early-integral'),('Original A','Original B','Half gain'),('#36569d','#008471','#b34c18'),('-','--','-')):
        seq=[r for r in rows if r['world']==w and r['role']==arm]
        for i,(key,label) in enumerate([('pitch','Pitch (deg)'),('speed','Speed (rad/s)')]):
            ax=axes[i,j]
            ax.plot([int(r['offset']) for r in seq],[float(r[key]) for r in seq],color=c,ls=ls,label=lab,lw=1.45)
            if j==0:ax.set_ylabel(label)
    for ax in axes[:,j]:
        ax.axvspan(budget,100,color='#b34c18',alpha=.08)
        ax.axvline(0,ls=':',lw=1,color='#333333')
        ax.grid(axis='y',alpha=.22)
        ax.set_xlim(-10,100)
    axes[0,j].set_title('Case '+w+' | half-gain scoring from +'+str(budget))
    axes[1,j].axhline(1,ls=':',color='#2f343c')
    axes[1,j].set_xlabel('Controls after handoff (20 ms each)')
for i in range(2):
    lo,hi=zip(*(ax.get_ylim() for ax in axes[i]))
    for ax in axes[i]:ax.set_ylim(min(lo),max(hi))
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
fig.savefig(out/'entry.png',dpi=125)
