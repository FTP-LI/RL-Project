"""Show the 1 ms load shift at step 625 without changing the score."""
from plot_roll_neck_ablation import apply_figure_style,plt,ROOT
import csv

out=ROOT/'records/reports/roll-nominal-load'
def main():
    apply_figure_style(sizes=(11,10,9))
    with (out/'substeps.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(3,1,layout='constrained',sharex=True,figsize=(8.4,5.6))
    for arm,color,label in [('original-a','#176582','A'),('original-b','#cf562b','B')]:
        r=[t for t in rows if t['arm']==arm and t['world']=='85' and 494<=int(t['ms'])<=506]
        ms=[int(t['ms']) for t in r]
        for ax,(k,scale,lab) in zip(axes,[('head_bw',1,'Head load (BW)'),('head_floor_pre_mm',1000,'Mesh gap (µm)'),('head_speed',1,'Head pitch (rad/s)')]):
            ax.plot(ms,[scale*float(t[k]) for t in r],color=color,marker='o' if label=='A' else 's',ms=4,label=label,lw=1.6)
            ax.set_ylabel(lab)
    for ax in axes:
        ax.axvline(500,color='#324354',ls=':',lw=1.1,zorder=0)
        ax.axvline(501,color='#324354',ls='--',lw=1.1,zorder=0)
        ax.set_xticks(range(494,507))
    axes[0].legend(ncol=2,frameon=False,loc='lower left')
    axes[0].set_title('World 85   /   Step 625 ends at 500 ms')
    axes[1].axhline(0,color='grey',lw=.7)
    axes[2].set_xlabel('Solver interval ending at (ms)')
    fig.savefig(out/'timing.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':main()
