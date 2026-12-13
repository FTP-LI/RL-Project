"""Plot the archived body rates, right hip motion and paired marker speeds."""
from pathlib import Path
import csv
from plot_roll_neck_ablation import apply_figure_style,plt
from matplotlib.text import Text
out=Path(__file__).resolve().parents[2]/"records/reports/standing-yaw-onset"
def main():
    with (out/"motion.csv").open() as f:rows=list(csv.DictReader(f))
    apply_figure_style(sizes=(11,10,9))
    fig,ax=plt.subplots(3,1,figsize=(10,7.6),layout="constrained",sharex=True)
    for w,c,ls in [(677,"#b54721","-"),(316,"#145f8d","--"),(223,"#147958","-.")]:
        sub=[r for r in rows if int(r["world"])==w and r["role"]=="neck-release" and 370<=int(r["state"])<=403]
        ks=[int(r["state"]) for r in sub]
        for i,field in enumerate(["yaw","right_rate","foot"]):
            v=[min(float(r["left_foot_m_s"]),float(r["right_foot_m_s"])) if i==2 else float(r[field]) for r in sub]
            ax[i].plot(ks,v,color=c,ls=ls,label=f"Case {w}",lw=1.8)
    for a,title,units in zip(ax,("Body yaw rate","Right hip yaw rate","Slower of the two foot markers"),("rad/s","rad/s","m/s")):
        a.set_title(title);a.set_ylabel(units)
        for k in (383,403):a.axvline(k,color="0.45",ls=":",lw=.9)
        a.margins(x=.02,y=.1)
    ax[0].axhline(-1,color="0.45",ls=":",lw=1)
    ax[2].set_xlabel("State step (20 ms)")
    ax[2].set_xticks([370,375,380,383,386,390,395,400,403])
    fig.legend(*ax[0].get_legend_handles_labels(),loc="outside upper center",ncols=3)
    for a in ax:
        lo,hi=a.yaxis.get_view_interval()
        a.set_yticks([t for t in a.yaxis.get_ticklocs() if lo<=t<=hi])
    fig.set_dpi(140);fig.canvas.draw()
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert all(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max) for b in boxes)
    assert not any(b.overlaps(c) for i,b in enumerate(boxes) for c in boxes[:i])
    fig.savefig(out/"yaw.png",dpi=140);plt.close(fig)
if __name__=="__main__":main()
