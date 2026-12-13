"""Inspect the delivered command, the early integral and real-time foot loads."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-early-integral'
with (out/'early.csv').open() as f:rows=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(9.8,5.5),layout='constrained',sharex='col')
for j,w in enumerate(('297','677')):
    for role,c,ls,label in zip(('selected-first','selected-repeat','early-integral'),
      ('#36569d','#df6129','#01796e'),('-','--','-.'),('Original A','Original B','Half early gain')):
        sample=[p for p in rows if p['world']==w and p['role']==role]
        for i,values in enumerate(([float(r['peak']) for r in sample],
                [min(float(r['left_bw']),float(r['right_bw'])) for r in sample])):
            axes[i,j].plot([int(r['k']) for r in sample],values,c=c,label=label,ls=ls,lw=1.8)
    axes[0,j].axhline(.12,c='#666',ls=':',lw=1.)
    axes[0,j].set(title=f'World {w}',ylim=(0,.152),ylabel='Peak correction (rad)')
    axes[0,j].legend(frameon=False,loc='upper left',fontsize=8,ncol=3)
    axes[1,j].set(ylabel='Lighter foot load (body weights)',xlabel='Control step')
    axes[1,j].set_ylim(bottom=0)
fig.savefig(out/'feedback.png',dpi=125)
plt.close(fig)
