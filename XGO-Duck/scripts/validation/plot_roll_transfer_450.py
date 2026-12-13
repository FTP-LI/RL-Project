"""Show onset of the unsupported transition beside the pose used at step 642."""
from plot_roll_neck_ablation import apply_figure_style,plt,ROOT
import csv

out=ROOT/'records/reports/roll-transfer-450'
def main():
    apply_figure_style(sizes=(11,10,9))
    with (out/'landing.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,2,figsize=(9,5),sharex=True,sharey=True,layout='constrained')
    for ax,arm in zip(axes.flat,['original-a','original-b','candidate-a','candidate-b']):
        v=[r for r in rows if r['arm']==arm and 827<=int(r['ms'])<=863]
        x=[int(r['ms']) for r in v]
        empty=[int(r['ms']) for r in v if int(r['contacts'])==0]
        ax.axvspan(min(empty)-.5,max(empty)+.5,color='#f7d6cb')
        ax.axvline(841,color='#372736',ls=':',lw=1.4,label='Step 642')
        for side,color in [('left','#10757a'),('right','#b84d20')]:
            ax.plot(x,[float(r[side+'_bw']) for r in v],marker='.',markersize=4,color=color,label=side.title())
        ax.set_title(arm.replace('candidate','Right hip').replace('-',' ').title())
        ax.set_xlim(827,863)
    for ax in axes[:,0]:ax.set_ylabel('Foot load (BW)')
    for ax in axes[1]:ax.set_xlabel('Solver interval ending at (ms)')
    axes[0,0].legend(frameon=False,loc='upper left',fontsize=8)
    fig.savefig(out/'feet.png',dpi=140)
    plt.close(fig)
if __name__=='__main__':main()
