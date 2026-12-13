"""Show ankle goals and measured positions in the pre-registered tilt windows."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-outward-turn'
with (out/'motion.csv').open() as f:traces=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(10,5.45),layout='constrained',sharex='col')
for j,(w,start,end) in enumerate([('167',27,40),('465',20,25)]):
    for arm,lab,c,ls in zip(('selected-first','selected-repeat','early-integral'),('Original A','Original B','Half gain'),('#36569d','#008471','#b34c18'),('-','--','-')):
        seq=[r for r in traces if r['role']==arm and r['world']==w]
        times=[int(x['offset']) for x in seq]
        for i,key in enumerate(('right_ankle_goal','right_ankle_q')):
            ax=axes[i,j]
            ax.plot(times,[float(x[key]) for x in seq],c=c,label=lab,lw=1.9,ls=ls)
    for i in range(2):
        ax=axes[i,j]
        ax.axvspan(start,end,color='#f9d9aa',alpha=.5)
        ax.set(xlim=(0,end+5),ylim=(-1.4,0.1),ylabel=('Target' if i==0 else 'Measured')+' (rad)')
    axes[0,j].set_title(f'World {w}    Right ankle')
    axes[1,j].set_xlabel('Steps since standing handoff')
    axes[0,j].legend(ncol=3,fontsize=8,loc='upper left',frameon=False)
fig.savefig(out/'ankle.png',dpi=128)
plt.close(fig)
