from pathlib import Path
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-refresh-trace'
with np.load(out/'differences.npz') as archive:d=dict(archive)
tags=d['tags'].tolist()
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
points=['post5','after176','pre6','post6']
for key,col,label in [('native','#36569d','Sort at integration'),('sorted','#008471','Sort at integration and refresh')]:
    ax=axes[0]
    vals=[np.count_nonzero(d[key+'_qacc'][tags.index(t)]) for t in points]
    ax.plot(points,vals,'o-',color=col,lw=1.6,label=label)
    for i,v in enumerate(vals):ax.text(i,v+(36 if key=='native' else -68),str(v),ha='center',color=col)
    ax=axes[1]
    ids=[tags.index('post'+str(i)) for i in range(1,21)]
    ax.plot(np.arange(1,21)*4,(d[key+'_rate'][ids]>2e-5).sum(1),color=col,lw=1.6,marker='.',ms=6)
axes[0].set(title='Acceleration mismatch',ylabel='Cases with any difference',xlabel='First control boundary',ylim=(0,990),xlim=(-.3,3.3))
axes[1].set(title='Body angular rate',ylabel='Cases above threshold',xlabel='Time from restore (ms)',xticks=[4,20,40,60,80])
for ax in axes:ax.grid(axis='y',alpha=.22)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
fig.savefig(out/'boundary.png',dpi=126)
