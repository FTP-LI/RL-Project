"""Plot simultaneous foot loads and motor signals around handoff for the fixed cases."""
from pathlib import Path
import csv
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-wait'
with (out/'loads.csv').open() as f:rows=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(3,3,figsize=(11,6.7),layout='constrained')
for col,w in enumerate([297,439,677]):
    for r,arm in enumerate(['selected-first','selected-repeat','entry-wait']):
        ax=axes[r,col]
        z=[v for v in rows if int(v['world'])==w and v['role']==arm]
        if not z:continue
        start=int(z[0]['eligible'])
        z=[v for v in z if -6<=int(v['k'])-start<=50]
        step=np.array([int(v['k']) for v in z])-start
        for key,c,l in [('left_bw','#205799','Left'),('right_bw','#b6401b','Right'),('head_bw','#008070','Head')]:
            ax.plot(step,[float(v[key]) for v in z],color=c,lw=1.25,label=l)
        ax.axhline(.1,color='k',ls=':',lw=1)
        ax.axvline(0,ls=':',color='#777777',lw=1)
        if z[0]['entry']:
            lag=int(z[0]['entry'])-start
            ax.axvline(lag,ls='--',color='#322a52',lw=1.15)
            ax.axvspan(0,lag,color='#e9d0a1',alpha=.38)
        ax.set_xlim(-6,50);ax.set_ylim(bottom=-.035);ax.grid(axis='y',alpha=.17)
        if not r:ax.set_title(f'World {w}')
        if not col:ax.set_ylabel(['Original A (BW)','Original B (BW)','Wait (BW)'][r])
        if r==2:ax.set_xlabel('Steps from first eligibility')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
fig.savefig(out/'loads.png',dpi=126)
