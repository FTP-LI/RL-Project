from pathlib import Path
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-refresh-horizon'
with np.load(out/'differences.npz') as archive:d=dict(archive)
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(9.6,5.6),layout='constrained')
t=np.arange(176,301)
for j,name in enumerate(['rate','angle']):
    for key,col,label in [('original','#36569d','Sort at integration'),('ordered','#008471','Sort at integration and refresh')]:
        delta=d[key+'_'+name]
        axes[0,j].plot(t,(delta>2e-5).sum(1),color=col,lw=1.4,label=label)
        axes[1,j].plot(t,np.quantile(delta,.95,axis=1),color=col,lw=1.4)
    axes[0,j].set_title(['Body angular rate','Joint position'][j])
    axes[0,j].set_ylabel('Cases above threshold')
    axes[1,j].set(xlabel='Control step',ylabel=['95th percentile (rad/s)','95th percentile (rad)'][j],yscale='log')
    for ax in axes[:,j]:
        ax.set_xlim(175,300)
        ax.grid(axis='y',alpha=.24)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
fig.savefig(out/'horizon.png',dpi=124)
