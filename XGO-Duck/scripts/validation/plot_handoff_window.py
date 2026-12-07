"""Plot forward/lateral COM speed and tilt on the same handoff clock for paired trials."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_figure_style

OUT=Path(__file__).resolve().parents[2]/"records/reports/getup-path-window"


def main():
    with (OUT/"handoff.csv").open() as f:rows=list(csv.DictReader(f))
    apply_figure_style(font="DejaVu Sans",sizes=(10,9,8))
    fig,axes=plt.subplots(2,3,figsize=(10,5.5),layout="constrained",sharex=True)
    for i,world in enumerate(("133","109")):
        for j,(field,label) in enumerate((("forward_m_s","Forward COM speed (m/s)"),("lateral_m_s","Lateral COM speed (m/s)"),("tilt_deg","Trunk tilt (deg)"))):
            ax=axes[i,j]
            for role,title,color,ls in (("original-a","Original A","#286e91","-"),("original-b","Original B","#20303a","--"),("path-window","Later handoff","#b85620","-")):
                group=[r for r in rows if r["world"]==world and r["role"]==role]
                ax.plot([int(r["ms"]) for r in group],[float(r[field]) for r in group],label=title,color=color,ls=ls,lw=1.4)
            ax.axvline(600,lw=.7,ls=":",color="#777")
            ax.axhline(0,lw=.6,color="#999")
            if i==0:ax.set_title(label)
            if j==0:ax.set_ylabel("Scene "+world)
            if i==1:ax.set_xlabel("Time from standing request (ms)")
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/"handoff-motion.png",dpi=200);plt.close(fig)


if __name__=="__main__":main()
