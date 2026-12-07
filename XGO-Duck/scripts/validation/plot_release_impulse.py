"""Show cumulative measured impulses and the velocity change of the whole robot."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_figure_style

OUT = Path(__file__).resolve().parents[2]/"records/reports/getup-ground-reaction"


def main():
    with (OUT/"head-release-impulse.csv").open() as f:
        records = list(csv.DictReader(f))
    apply_figure_style(font="DejaVu Sans",sizes=(10,9,8))
    fig, ax = plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True,layout="constrained")
    for axes,world in zip(ax.flat,("133","174","109","121")):
        subset = [r for r in records if r["world"]==world]
        for role,style in (("original-a","-"),("original-b","--")):
            rows = [r for r in subset if r["role"]==role]
            times = [0]+[int(r["ms"]) for r in rows]
            for key,label,color in (("left_m_s","Left foot","#2b7199"),("right_m_s","Right foot","#b55f26"),
                                    ("predicted_delta_m_s","All contacts","#549069"),("observed","Measured COM","#24272a")):
                values=[0.]+[(float(r["final_m_s"])-float(r["initial_m_s"]) if key=="observed" else float(r[key])) for r in rows]
                axes.plot(times,values,style,color=color,lw=1.3,label=label if role=="original-a" else None,
                          alpha=.85 if role=="original-a" else .7)
        axes.axhline(0,color="#777777",lw=.5)
        axes.set_title("Scene "+world+(" · settled" if world in ("109","121") else " · unsettled"))
    for a in ax[-1]:a.set_xlabel("Time after head release (ms)")
    for a in ax[:,0]:a.set_ylabel("Forward velocity change (m/s)")
    ax[0,0].legend(fontsize=8)
    fig.savefig(OUT/"head-release-impulse.png",dpi=200);plt.close(fig)


if __name__=="__main__":
    main()
