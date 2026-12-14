"""Draw solver-scale contact comparisons and a separate full-window control pair."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parents[2]/'records/reports'
def table(f):
    with f.open() as h:return list(csv.DictReader(h))
def clean(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.18)
colors=['#00697a','#d98617','#943682']
for folder,title in [('rise-right-edge','Left hip yaw'),('rise-right-roll','Right hip roll')]:
    out=base/folder
    rows=table(out/'edge.csv');parts=table(out/'relative-velocity.csv')
    fig,axs=plt.subplots(2,2,figsize=(11,5.8),layout='constrained')
    for ax,(items,k,ylabel,start,stop) in zip(axs.flat,[(parts,'right_hip_roll','Right hip roll contribution (mm/s)',112,156),
            (rows,'tilt_deg','Slope between fixed points (deg)',112,156),
            (rows,'far_gap_um','Far point height (µm)',156,184),
            (rows,'far_Mz_mNm','Far contact moment (mN m)',156,184)]):
        for role,color,ls,mark in zip(['wait-a','wait-b','limit'],colors,['-','--','-'],['o','x','^']):
            x,y=zip(*[(int(row['ms']),float(row[k])) for row in items if row['role']==role and start<=int(row['ms'])<=stop])
            ax.plot(x,y,c=color,ls=ls,marker=mark,ms=4,label=title+' limit' if role=='limit' else role)
        ax.axvspan(124 if start==112 else 168,136 if start==112 else 172,color='#dfaf57',alpha=.15)
        if k=='far_gap_um':ax.axhline(0,color='.3',lw=.8)
        ax.set_title(ylabel,loc='left')
        ax.set_xticks(x);clean(ax)
    for ax in axs[1]:ax.set_xlabel('Time after step 388 (ms)')
    axs[0,0].legend(loc='upper left',frameon=False,fontsize=9)
    fig.savefig(out/'comparison.png',dpi=120);plt.close(fig)
out=base/'rise-late-window'
rows=table(out/'pair-677.csv')
fig,axes=plt.subplots(3,1,figsize=(10,7),layout='constrained',sharex=True)
for ax,(field,ylabel,limit) in zip(axes,[('speed','Trunk speed (rad/s)',1),('tilt_deg','Inclination (deg)',15),('left','Left foot contact',None)]):
    for role,c,ls in zip(['selected-first','selected-repeat'],colors,['-','--']):
        x,y=zip(*[(int(row['k']),float(row[field])) for row in rows if row['role']==role and 350<=int(row['k'])<=432])
        ax.plot(x,y,label=role,c=c,ls=ls,lw=2,drawstyle='steps-post' if field=='left' else 'default')
    ax.axvspan(401,432,color='#f4bd55',alpha=.12)
    ax.axvline(353,color='.4',ls=':')
    if limit:ax.axhline(limit,color='.3',ls=':',lw=.9)
    else:ax.set_yticks([0,1],['off','on']);ax.set_ylim(-.2,1.2)
    ax.set_title(ylabel,loc='left');clean(ax)
axes[0].legend(frameon=False)
axes[-1].set_xticks([353,360,368,378,388,395,401,408,418,425,432])
axes[-1].set_xlabel('Control step (20 ms)')
fig.savefig(out/'pair-677.png',dpi=122)
