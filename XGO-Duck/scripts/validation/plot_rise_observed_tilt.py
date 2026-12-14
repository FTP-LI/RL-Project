"""Observed versus true tilt at the logged first eligibility time."""
import csv
from pathlib import Path
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-observed-tilt'
with (out/'events.csv').open() as f:rows=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(10,5.6),layout='constrained')
for j,stage in enumerate(['rise-entry-tilt','rise-entry-wait']):
    block=sorted([r for r in rows if r['stage']==stage],key=lambda v:float(v['true_deg']))
    x=np.arange(1,len(block)+1)
    y=np.array([float(r['true_deg']) for r in block])
    for i,key in enumerate(['instant_deg','mean_deg']):
        z=np.array([float(r[key]) for r in block]);ax=axes[i,j]
        ax.axhline(15.5,color='#6b7280',ls=':',lw=1)
        ax.vlines(x,y,z,color='#c4cad2',lw=1)
        ax.plot(x,y,color='#374866',lw=1.5,marker='.',label='Simulated tilt')
        match=(z<=15.5)==(y<=15.5)
        for mask,c,m,l in [(match,'#008471','o','Same decision'),(~match,'#b34222','X','Different decision')]:
            ax.scatter(x[mask],z[mask],color=c,marker=m,s=26,label=l,zorder=3)
        ax.set_ylim(5,20);ax.set_xlim(.2,len(x)+.8)
        ax.text(.03,.91,f'{match.sum()}/{len(x)} agree',transform=ax.transAxes,fontsize=9)
        ax.grid(axis='y',alpha=.18)
        if i==0:ax.set_title(['Tilt check','Wait 80 ms'][j])
        if j==0:ax.set_ylabel(['Single sample (deg)','5-sample mean (deg)'][i])
        if i==1:ax.set_xlabel('Events ordered by simulated tilt')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
fig.savefig(out/'comparison.png',dpi=132)
