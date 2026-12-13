"""Show absolute step, time since handoff and local hip movement on separate axes."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-yaw-window'
with (out/'angles.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['role']=='early-integral']
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(10.2,6),layout='constrained')
for j,xkey in enumerate(['k','offset']):
    ax=axes[0,j]
    lo,hi=(372,415) if not j else (24,62)
    for w,col,ls in zip(('297','677','439'),('#ad4118','#087a6f','#3459a2'),('-','--','-.')):
        seq=[r for r in rows if r['world']==w and lo<=int(r[xkey])<=hi]
        ax.plot([int(r[xkey]) for r in seq],[float(r['speed']) for r in seq],color=col,label=w,lw=1.9,ls=ls)
    ax.axhline(1,c='#444',ls=':',lw=1)
    if not j:ax.axvspan(401,hi,color='#f6d6a2',alpha=.45)
    ax.set(xlim=(lo,hi),ylabel='Body speed (rad/s)',xlabel=['Control step','Steps after standing handoff'][j])
    ax.legend(frameon=False,fontsize=9,ncol=3)
seq=[r for r in rows if r['world']=='297' and 392<=int(r['k'])<=410]
for j,(pairs,units) in enumerate([([('right_target','Right target'),('right_angle','Right measured'),('left_angle','Left measured'),('left_target','Left target')],'Hip yaw (rad)'),
               ([('wz','Body z'),('right_velocity','Right hip yaw'),('left_velocity','Left hip yaw')],'Angular velocity (rad/s)')]):
    ax=axes[1,j]
    for (key,label),c,ls in zip(pairs,('#ad4118','#087a6f','#3459a2','#6d3b91'),('-','--','-.',':')):
        ax.plot([int(x['k']) for x in seq],[float(x[key]) for x in seq],color=c,label=label,ls=ls,lw=1.8)
    ax.axhline(0,c='#555',ls=':',lw=.85)
    ax.axvspan(402.5,409.5,color='#f6d6a2',alpha=.45)
    ax.set(xlabel='297    Control step',ylabel=units,xticks=[392,395,397,399,403,406,409],xlim=(392,410))
    ax.legend(frameon=False,ncol=2,fontsize=8,loc='lower left' if not j else 'upper left')
    ax.set_ylim(*[(-.21,.2),(-1.6,1.04)][j])
fig.savefig(out/'aligned.png',dpi=128)
plt.close(fig)
