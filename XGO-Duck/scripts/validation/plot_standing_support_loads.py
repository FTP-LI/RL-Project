"""Draw measured load histories for the world that lost final support under changed history."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figure_style import apply_figure_style


def main():
    apply_figure_style(font="DejaVu Sans", sizes=(11,10,9))
    root=Path(__file__).resolve().parents[2]/"records/reports/getup-stand-history-training"
    folder=root/"seed-1263-world-406"
    fig,axes=plt.subplots(3,1,figsize=(8,5.9),sharex=True,sharey=True,layout="constrained")
    maximum=0.
    for ax,role,label in zip(axes,("original-a","original-b","first-stand-history"),
                             ("Original A","Original B","Changed first history")):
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
    axes[-1].set_xlabel("Time since first standing command (s)")
    axes[-1].axvline(1.040,ls=":",color="#453740",lw=.9)
    axes[-1].axvline(1.232,ls=":",color="#453740",lw=.9)
    fig.savefig(root/"world406-support-loads.png",dpi=300)
    plt.close(fig)


if __name__=="__main__":main()
