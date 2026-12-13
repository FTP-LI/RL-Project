"""Keep matched and native comparisons in separate panels."""
import csv
from pathlib import Path
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-matched-graph'
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(1,2,figsize=(9,3.7),layout='constrained',sharey=True)
for i,(folder,title) in enumerate([(out.parent/'rise-contact-order','Native vs. sorted'),(out,'Matched capture')]):
    with (folder/'summary.csv').open() as f:rows=list(csv.DictReader(f))
    ax=axes[i]
    for name,col,label in [('original','#36569d','Original order'),('ordered','#008471','Sorted contacts')]:
        values=[int(r['over']) for r in rows if r['mode']==name]
        ax.plot(range(4,21,4),values,marker='o',color=col,label=label)
        ax.text(20.55,values[-1],str(values[-1]),color=col,va='center',weight='bold')
    ax.set(ylim=(-5,220),xlim=(3,23),title=title,xticks=[4,8,12,16,20],xlabel='Time from restore (ms)')
    ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('Cases above threshold (out of 896)')
axes[0].legend(loc='upper left',fontsize=9)
fig.savefig(out/'orders.png',dpi=135)
