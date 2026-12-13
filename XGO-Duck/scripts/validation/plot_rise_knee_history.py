"""Draw the left knee policy and the actual target on the same clocks."""
from recount_rise_knee_history import OUT, csv
from plot_roll_neck_ablation import plt, apply_figure_style
def main():
    apply_figure_style()
    with (OUT/'history.csv').open() as f:rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,1,figsize=(9.3,5.8),layout='constrained',sharex=True,sharey=True)
    for ax,w in zip(axs,('404','439')):
        u=[r for r in rows if r['role']=='knee-reversal' and r['world']==w and int(r['dt'])>=16]
        for k,label,c in [('left_raw','Policy target','#8b4d9a'),('target','Sent','#14689d'),('measured','Measured','#0d7960')]:
            ax.plot([int(r['dt']) for r in u],[float(r[k]) for r in u],lw=1.8,c=c,label=label)
        for k,label,c,marker in [('replace','Memory replaced','#6d717f','|'),('changed','Sent value affected','#c94516','o')]:
            v=[r for r in u if r['replace']=='1' and (k=='replace' or abs(float(r['limited'])-float(r['limited_kept']))>2e-5)]
            ax.scatter([int(r['dt']) for r in v],[float(r['target']) for r in v],marker=marker,s=80,**(dict(edgecolors=c,facecolors='none') if marker=='o' else dict(color=c)),linewidth=1.6,label=label,zorder=4)
        ax.axvspan(19,22,color='#eed3a0',alpha=.4)
        ax.axvline(24,c='#555',ls=':',lw=1)
        ax.set(xlim=(16,60),ylabel='Left knee (rad)',title='Case '+w+'   /   knee reversal')
        ax.grid(axis='y',alpha=.2)
    axs[1].set_xlabel('Steps since handoff (20 ms each)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',ncol=5,fontsize=9,frameon=False)
    fig.savefig(OUT/'commands.png',dpi=145)
if __name__=='__main__':main()
