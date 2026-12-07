"""Draw measured load histories for the world that lost final support under changed history."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figure_style import apply_figure_style


def main(com_wait=False):
    apply_figure_style(font="DejaVu Sans", sizes=(11,10,9))
    root=Path(__file__).resolve().parents[2]/"records/reports/getup-stand-history-training"
    if com_wait:root=root.with_name("getup-stand-forward-speed-training")
    folder=root/("seed-1262-world-47" if com_wait else "seed-1263-world-406")
    change="wait-forward-speed" if com_wait else "first-stand-history"
    label_change="Wait on forward speed" if com_wait else "Changed first history"
    fig,axes=plt.subplots(3,1,figsize=(8,5.9),sharex=True,sharey=True,layout="constrained")
    maximum=0.
    for ax,role,label in zip(axes,("original-a","original-b",change),
                             ("Original A","Original B",label_change)):
        with np.load(folder/(role+".npz")) as data:
            samples=data["measurements"]
        t=np.arange(1,len(samples)+1)*.004
        for idx,name,color in ((2,"Head","#ad3926"),(3,"Left foot","#205f92"),(4,"Right foot","#2a7952")):
            ax.plot(t,samples[:,idx],lw=1,label=name,color=color)
        ax.set_title(label,loc="left")
        ax.set_ylabel("Load (BW)")
        maximum=max(maximum,float(samples[:,2:5].max()))
        ax.set_xlim(0,t[-1])
    axes[0].set_ylim(0,1.06*maximum)
    axes[0].legend(loc="upper right",ncol=3)
    axes[-1].set_xlabel("Time from common snapshot (s)")
    axes[-1].axvline(.396 if com_wait else 1.040,ls=":",color="#453740",lw=.9)
    axes[-1].axvline(.500 if com_wait else 1.232,ls=":",color="#453740",lw=.9)
    fig.savefig(root/("world47-support-loads.png" if com_wait else "world406-support-loads.png"),dpi=300)
    plt.close(fig)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--com-wait",action="store_true")
    main(parser.parse_args().com_wait)
