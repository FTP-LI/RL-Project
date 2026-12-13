from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-gain-midpoint'
with (out/'history.csv').open() as f:rows=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(8.5,4.6),layout='constrained',sharex=True,sharey=True)
for j,w in enumerate(['297','677']):
    for i,(arm,lab) in enumerate([('selected-first','Original A'),('early-integral','Half gain')]):
        seq=[r for r in rows if r['world']==w and r['role']==arm]
        ax=axes[i,j]
        for key,label,c,ls in [('measured_peak','Recorded','#36569d','-'),('midpoint_peak','Fixed-history replay','#b34c18','--')]:
            ax.plot([int(r['clock']) for r in seq],[float(r[key]) for r in seq],marker='.',color=c,ls=ls,label=label)
        ax.axhline(.12,ls=':',lw=1,color='#333333')
        ax.axvline(352,ls=':',lw=1,color='#333333')
        ax.set_title(w+' | '+lab)
        if j==0:ax.set_ylabel('Peak (rad)')
        if i==1:ax.set_xlabel('Path clock')
        ax.grid(axis='y',alpha=.22)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
fig.savefig(out/'gain.png',dpi=120)
