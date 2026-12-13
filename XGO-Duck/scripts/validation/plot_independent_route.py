"""Plot all assigned cases and the measured motion in the final twenty seconds."""
import csv
from pathlib import Path
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
from matplotlib.text import Text
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/standing-transfer-independent"

def load(src):
    with src.open() as f:return list(csv.DictReader(f))

def main():
    apply_figure_style(sizes=(11,10,9))
    dev=load(OUT.parent/"online-standing-transfer/commands.csv")
    held=load(OUT/"commands.csv")
    motion=load(OUT/"independent-axis.csv")
    cmds=[r["command"] for r in held]
    groups=[[int(r["complete"]) for r in dev if r["role"]==k] for k in ("selected-first","selected-repeat")]
    groups.append([int(r["complete"]) for r in held])
    assert all([r["command"] for r in dev if r["role"]==k]==cmds for k in ("selected-first","selected-repeat"))
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.5),layout="constrained")
    a=axes[0,0]
    x=np.arange(7)
    for row,off,color,label,style in zip(groups,[-.2,0,.2],["#4181ae","#b25522","#006c54"],["Development A","Development B","Independent"],["o","s","D"]):
        a.scatter(x+off,row,s=36,c=color,marker=style,label=label)
    a.axhline(122,color="0.35",lw=1,ls=":")
    a.set_xticks(x,["Stand","Fwd","Back","Turn L","Turn R","Side L","Side R"])
    a.set(ylabel="Complete cases (of 128)",ylim=(121.35,128.5),title="Full route by command")
    a.set_yticks([122,123,124,125,126,127])
    a.legend(loc="upper center",ncols=3,fontsize=8)
    for a,ids,title,unit in [(axes[0,1],[1,2],"Forward and backward","m/s"),(axes[1,0],[3,4],"Left and right turns","rad/s"),(axes[1,1],[5,6],"Left and right sidesteps","m/s")]:
        for i,c,label in zip(ids,["#245e86","#b25522"],["Forward","Backward"] if 1 in ids else ["Left","Right"]):
            sub=[r for r in motion if r["command"]==cmds[i]]
            assert len(sub)==20
            a.plot([int(r["second"]) for r in sub],[float(r["speed"]) for r in sub],label=label,color=c,lw=1.8)
            a.axhline(float(sub[0]["target"]),ls=":",lw=1.2,color=c if 1 in ids else ".4")
        a.set(xlabel="Time in command (s)",ylabel="Speed along command ("+unit+")",title=title,xlim=(.5,20.5))
        a.set_xticks([1,5,10,15,20]);a.set_ylim(0,a.get_ylim()[1]*1.26)
        a.legend(loc="upper center",ncols=2,fontsize=9)
    for a in axes.flat:
        lo,hi=a.yaxis.get_view_interval()
        a.set_yticks([t for t in a.yaxis.get_ticklocs() if lo<=t<=hi])
    fig.set_dpi(130);fig.canvas.draw()
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert all(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max) for b in boxes)
    assert not any(b.overlaps(c) for i,b in enumerate(boxes) for c in boxes[:i])
    fig.savefig(OUT/"route.png",dpi=130);plt.close(fig)
if __name__=="__main__":main()
