"""Compare neck angle and COM speed with the span of the two original releases."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_figure_style

OUT=Path(__file__).resolve().parents[2]/"records/reports/getup-supported-neck-slew-training"


def main():
    with (OUT/"neck-response.csv").open() as f:rows=list(csv.DictReader(f))
    worlds=sorted({int(r["world"]) for r in rows})
    apply_figure_style(font="DejaVu Sans",sizes=(11,10,9))
    fig,axes=plt.subplots(2,len(worlds),figsize=(3.3*len(worlds),5.1),sharex=True,sharey="row",squeeze=False,layout="constrained")
    for col,w in enumerate(worlds):
        group=[r for r in rows if int(r["world"])==w and int(r["ms"])<=200]
        branches=[[r for r in group if r["role"]==role] for role in ("original-a","original-b","supported-neck-slew")]
        time=np.array([int(r["ms"]) for r in branches[0]])
        for j,(field,unit) in enumerate((("neck_angle_rad","Neck angle change (mrad)"),("com_forward_m_s","COM speed change (mm/s)"))):
            ax=axes[j,col]
            a,b,c=np.array([[float(r[field]) for r in branch] for branch in branches])*1000
            ax.axhline(0,color="#797979",lw=.8)
            ax.plot(time,b-a,color="#545d63",ls="--",label="Original B minus A")
            ax.plot(time,c-a,color="#186e94",label="Candidate minus A")
            if j==0:ax.set_title(f"Scene {w}")
            if col==0:ax.set_ylabel(unit)
            if j==1:ax.set_xlabel("Time from first change (ms)")
    axes[0,-1].legend(loc="best",fontsize=8)
    fig.savefig(OUT/"response.png",dpi=300)
    plt.close(fig)


if __name__=="__main__":main()
