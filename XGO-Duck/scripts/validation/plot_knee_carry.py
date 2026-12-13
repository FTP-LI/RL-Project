"""Show measured knee target gap, yaw and speed during the hold transition."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.text import Text
from plot_roll_neck_ablation import apply_figure_style

ROOT=Path(__file__).resolve().parents[2]

def draw(folder,stage):
    with (folder/"motion.csv").open() as f:
        rows=list(csv.DictReader(f))
    apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,3,figsize=(11.8,5.8),layout="constrained",dpi=130)
    labels=["One packet A","One packet B","Extended feedback"]
    styles=[("#21638c","-"),("#ca6715","--"),("#713569","-.")]
    for i,w in enumerate([176,677]):
        for j,name in enumerate(["first-support-a","first-support-b",stage.removeprefix("getup-")]):
            x=[r for r in rows if int(r["world"])==w and r["role"]==name and int(r["control"])<=415]
            time=[int(r["control"]) for r in x]
            assert time==list(range(392,416))
            for ax,key,title in zip(axes[i],["left_gap_rad","yaw_rad_s","speed_rad_s"],
                     ["Left knee target gap (rad)","Yaw rate (rad/s)","Angular speed (rad/s)"]):
                y=[float(r[key]) if r[key] else float("nan") for r in x]
                ax.plot(time,y,styles[j][1],color=styles[j][0],label=labels[j],linewidth=1.7)
                if j==2:
                    ax.plot([k for k,r in zip(time,x) if int(r["delivered"])],
                            [v for v,r in zip(y,x) if int(r["delivered"])],"o",color=styles[j][0],ms=4)
                    ax.axvline(401,color="#737373",ls=":",lw=1)
                    ax.set_xticks([392,397,401,406,411,415])
                    ax.set_title(str(w)+" | "+title)
                    if i==1:ax.set_xlabel("Control step")
        axes[i,2].axhline(1,color="#737373",ls=":",lw=1)
        axes[i,1].axhline(0,color="#737373",ls=":",lw=1)
        axes[i,0].set_ylim(bottom=0)
        axes[i,2].set_ylim(bottom=0)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside upper center",ncol=3,frameon=False)
    fig.canvas.draw()
    for ax in axes.flat:
        lo,hi=ax.get_ylim()
        ax.set_yticks([t for t in ax.get_yticks() if lo<=t<=hi])
    fig.canvas.draw()
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert all(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max) for b in boxes)
    assert not any(b.overlaps(c) for i,b in enumerate(boxes) for c in boxes[:i])
    fig.savefig(folder/"gap-and-speed.png")
    plt.close(fig)

if __name__=="__main__":
    stage="getup-standing-knee-carry"
    draw(ROOT/"records/reports"/stage,stage)
