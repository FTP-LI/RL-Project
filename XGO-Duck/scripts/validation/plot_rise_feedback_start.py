"""Plot the reconstructed command timing and observed support after standing handoff."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt

out=Path(__file__).resolve().parents[2]/'records/reports/rise-feedback-start'
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
def main():
    apply_figure_style(sizes=(11,10,9))
    t=read('timeline.csv')
    h=read('handoff.csv')
    fig,axes=plt.subplots(2,2,figsize=(10,5.8),layout='constrained')
    colors=['#165493','#d95e14','#00796b']
    for ax,w,hit,joint in zip(axes[0],('297','677'),(316,313),('Left knee','Left ankle')):
        for role,c,sty,lab in zip(('selected-first','selected-repeat'),colors,('-','--'),('Original A','Original B')):
            group=[r for r in t if r['world']==w and r['role']==role and int(r['clock'])<375]
            ax.plot([int(r['k']) for r in group],[float(r['max_integral']) for r in group],label=lab,color=c,ls=sty,lw=2)
        ax.axvline(hit,c='#666',lw=.9,ls=':')
        ax.axhline(.12,c='#666',lw=.9,ls=':')
        ax.set(title=f'{w}   {joint} reaches limit at step {hit}',ylabel='Peak correction (rad)',xlabel='Control step',ylim=(-.008,.138))
        ax.legend(loc='upper left',frameon=False)
    for ax,key,lab,cut in zip(axes[1],('speed_rad_s','tilt_deg'),('Angular speed (rad/s)','Tilt (deg)'),(1,15)):
        for w,col,sty in zip(('218','316','863'),colors,('-','--','-.')):
            rows=[r for r in h if r['world']==w]
            ax.plot([int(r['offset'])*20 for r in rows],[float(r[key]) for r in rows],color=col,ls=sty,label=w,lw=2)
        ax.axvline(300,c='#666',lw=.9,ls=':')
        ax.axhline(cut,c='#666',lw=.9,ls=':')
        ax.set(xlabel='Time since standing handoff (ms)',ylabel=lab,xlim=(0,400))
        ax.legend(frameon=False,loc='upper left',ncol=3)
    fig.savefig(out/'timing.png',dpi=126)
    plt.close(fig)
if __name__=='__main__':main()
