"""Show how far each foot and the COM move during a recovery step in a common world frame."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import apply_figure_style

ROOT=Path(__file__).resolve().parents[2]


def main(official=False,runtime=False,moving_edge=False,zero_speed=False):
    folder=ROOT/"records/reports"/("getup-walk-zero-request" if zero_speed else "getup-moving-edge-capture" if moving_edge else "getup-runtime-capture-step" if runtime else "getup-official-capture-step" if official else "getup-capture-step-training")
    with (folder/"foot-motion.csv").open() as f:rows=list(csv.DictReader(f))
    with (folder/"foot-events.csv").open() as f:events=list(csv.DictReader(f))
    apply_figure_style(font="DejaVu Sans",sizes=(11,10,9))
    fig,axes=plt.subplots(2,3,figsize=(9.4,5.2),layout="constrained",sharex=True,sharey=True)
    candidate="zero-speed-walk" if zero_speed else "moving-front-preview" if moving_edge else "runtime-forward-capture" if runtime else "official-forward-capture" if official else "forward-capture-step"
    for i,w in enumerate((47,133)):
        for j,role in enumerate(("original-a","original-b",candidate)):
            ax=axes[i,j]
            samples=[r for r in rows if int(r["world"])==w and r["role"]==role]
            t=np.array([int(r["ms"]) for r in samples])
            for key,label,color in (("com_forward_mm","COM","#303030"),("left_forward_mm","Left foot","#1c70a2"),("right_forward_mm","Right foot","#3f8548")):
                ax.plot(t,[float(r[key]) for r in samples],lw=1.4,label=label,color=color)
            heads=[r["head_ms"] for r in events if int(r["world"])==w and r["role"]==role and r["head_ms"]]
            if heads:ax.axvline(int(heads[0]),ls=":",color="#a1422d",lw=1.1)
            ax.axhline(0,lw=.6,color="#999999")
            if j==0:ax.set_ylabel(f"Scene {w}\nForward travel (mm)")
            if i==0:ax.set_title(("Original A","Original B","Zero speed" if zero_speed else "Moving front" if moving_edge else "Kit runtime" if runtime else "Official forward" if official else "Forward request")[j])
            if i==1:ax.set_xlabel("Time from shared fork (ms)" if moving_edge else "Time from request (ms)")
    axes[0,0].legend(loc="best",fontsize=8)
    fig.savefig(folder/"foot-and-com-travel.png",dpi=300)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--official",action="store_true");p.add_argument("--runtime",action="store_true");p.add_argument("--moving-edge",action="store_true");p.add_argument("--zero-speed",action="store_true");main(**vars(p.parse_args()))
