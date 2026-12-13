"""Align contact flags and body tilt by standing entry. No added simulation steps."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-foot-return'
with (out/'contact.csv').open() as f:rows=list(csv.DictReader(f))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,3,figsize=(11.5,5.1),layout='constrained',sharex='col',height_ratios=[2,1])
for j,world in enumerate(['167','465','677']):
    a,b=axes[:,j]
    for role,lab,color,ls in zip(['selected-first','selected-repeat','early-integral'],['Original A','Original B','Half gain'],['#345892','#118073','#b64719'],['--','-.','-']):
        seq=[r for r in rows if r['role']==role and r['world']==world and int(r['offset'])>=0]
        a.plot([int(x['offset']) for x in seq],[float(x['tilt_deg']) for x in seq],c=color,label=lab,ls=ls,lw=1.9)
    a.axhline(15,ls=':',lw=1,color='#666')
    a.set(title='World '+world,ylim=(0,76),xlim=(-.5,61))
    if not j:a.set_ylabel('Tilt (deg)')
    if j==2:a.legend(frameon=False,loc='upper left')
    for idx,(side,how) in enumerate([('right','fresh'),('right','cached'),('left','fresh'),('left','cached')]):
        b.axhline(idx,c='#e5e6e9',lw=.9)
        pts=[int(x['offset']) for x in seq if x[side+'_'+how]=='0']
        b.scatter(pts,[idx]*len(pts),marker='s',s=15,c='#b64719' if how=='fresh' else '#3b5e91',zorder=3)
    pts=[int(x['offset']) for x in seq if x['head']=='1']
    b.scatter(pts,[4]*len(pts),marker='s',s=15,c='#53425d')
    b.set(ylim=(-.6,4.6),xlabel='Steps after handoff',yticks=range(5),yticklabels=['R fresh','R cached','L fresh','L cached','Head on'] if not j else ['']*5)
    if j<2:
        for chart in (a,b):
            chart.axvline([40,25][j],c='#999',ls=':',lw=1)
fig.savefig(out/'alignment.png',dpi=125)
plt.close(fig)
