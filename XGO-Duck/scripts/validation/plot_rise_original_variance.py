"""Each column is a historical original run. Keep A/B pairs together."""
from pathlib import Path
import csv,json
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-original-variance'
spec=json.loads((root/'configs/experiments/rise_original_variance.json').read_bytes())
ids=spec['fixed']
apply_figure_style(sizes=(11,10,9))
fig,ax=plt.subplots(figsize=(7.7,4.65),layout='constrained')
mat=[]
for name in spec['groups']:
    with (out.parent/name/'worlds.csv').open() as f:rows=list(csv.DictReader(f))
    for role in spec['arms']:
        group={int(x['world']):int(x['complete']) for x in rows if x['role']==role}
        mat.append([group[i] for i in ids])
a=np.array(mat).T
for i,w in enumerate(ids):
    for j,v in enumerate(a[i]):
        ax.add_patch(plt.Rectangle((j-.47,i-.45),.94,.90,color='#ceede7' if v else '#ffdcc4'))
        ax.text(j,i,'Pass' if v else 'Miss',ha='center',va='center',color='#005746' if v else '#883304')
    ax.text(6,i,str(sum(a[i]))+'/6',ha='center',va='center')
for k in [1.5,3.5]:ax.axvline(k,color='#5c6570',lw=.8)
ax.set(xlim=(-.5,6.5),ylim=(7.5,-.5),xticks=range(7),xticklabels=['A','B','A','B','A','B','Total'],yticks=range(8),yticklabels=ids,ylabel='Fixed case')
ax.tick_params(length=0)
for k,l in enumerate(['Sole margin','Early gain','Integral memory']):
    ax.text(2*k+.5,-.80,l,ha='center',va='bottom')
for side in ax.spines.values():side.set_visible(False)
fig.savefig(out/'pairs.png',dpi=124)
