"""Read back the 1 ms head loads and export a reproducible world-244 figure."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
try:
    from kernel import apply_figure_style
except ImportError:
    def apply_figure_style(**kwargs):
        mpl.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})

ROOT=Path(__file__).resolve().parents[2]
STAGE="roll-midturn-neck-ablation-resume"
OUT=ROOT/"records/reports"/STAGE
ARMS=("original-a","original-b","zero-neck-offset")

def draw():
    apply_figure_style(sizes=(11,10,9))
    with (OUT/"world-244-load.csv").open() as stream:
        data=list(csv.DictReader(stream))
    fig,ax=plt.subplots(figsize=(8,3.4),layout="constrained")
    x=[int(r["ms"]) for r in data]
    for key,color,style,label in zip(ARMS,("#336489","#c87520","#633572"),("-","--","-."),("Original A","Original B","No neck offset")):
        ax.plot(x,[float(r[key]) for r in data],color=color,lw=1.6,ls=style,label=label)
    ax.set(xlabel="Time from roll entry (ms)",ylabel="Head force / body weight",title="World 244 | Head support during the five control intervals")
    ax.set_xlim(540,640)
    ax.set_ylim(0,ax.get_ylim()[1]*1.23)
    ax.legend(ncol=3,loc="upper center",frameon=False)
    fig.savefig(OUT/"world-244-load.png",dpi=160)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    boxes=[t.get_window_extent(renderer) for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    assert all(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max) for b in boxes)
    assert not any(b.overlaps(c) for i,b in enumerate(boxes) for c in boxes[:i])
    plt.close(fig)

def main():
    series={}
    groups=[]
    for arm in ARMS:
        source=STAGE if arm==ARMS[-1] else "roll-midturn-solved-loads"
        folder=ROOT/"records/evaluations"/source/"selected-repeat"/arm
        result=json.loads((folder/"result.json").read_bytes())
        groups.append(set(result["admitted"]))
        with np.load(folder/"solver-window.npz") as z:
            np.testing.assert_allclose(z["before"][::20],z["quaternion"][:-1],atol=5e-5,rtol=0)
            np.testing.assert_allclose(z["after"][19::20],z["quaternion"][1:],atol=5e-5,rtol=0)
            t=z["elapsed_ms"]
            series[arm]=z["normal_bw"][(t>=540)&(t<=640),244,1]
            assert len(series[arm])==101
    with (OUT/"world-244-load.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["ms",*ARMS])
        writer.writerows(zip(range(540,641),*series.values()))
    a,b,c=groups
    print("gains",len(c-a-b),"losses",len((a&b)-c),"discordant",len(a^b))
    print("head loaded ms",[(k,int((v[1:]>.01).sum())) for k,v in series.items()])
    draw()
if __name__=="__main__":
    import sys
    if "--from-csv" in sys.argv:draw()
    else:main()
