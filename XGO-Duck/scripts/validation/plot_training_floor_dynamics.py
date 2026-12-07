"""Compare solved loads and trunk tilt using the shared entry replay clock."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from kernel import apply_figure_style

folder=Path("records/reports/getup-training-floor-entry-dynamics")
apply_figure_style()
fig,axes=plt.subplots(3,2,figsize=(10,6.5),sharex=True,sharey="row",layout="constrained")
for col,seed in enumerate((1262,1263)):
    axes[0,col].set_title(f"Seed {seed}")
    for arm,label,color,style in (("original","Original","#586e84","-"),("original-repeat","Repeat","#8294a8",":"),("floor-zero","Clearance target","#bd551b","-")):
        r=np.genfromtxt(folder/f"seed-{seed}-{arm}.csv",delimiter=",",names=True)
        groups=np.unique(r["control"])
        groups=groups[groups>=375]
        for ax,field in zip(axes[:,col],("head_bw","right_bw","tilt_deg")):
            y=[r[field][r["control"]==k].mean() for k in groups]
            ax.plot(groups,y,color=color,linestyle=style,linewidth=1.15,label=label)
            ax.axvline(386 if seed==1263 else 385,color="0.8",linewidth=.4) if arm=="original" else None
        axes[2,col].set_xlabel("Control step (20 ms)")
for ax,label in zip(axes[:,0],("Head load (body weights)","Right foot load (body weights)","Trunk tilt (degrees)")):
    ax.set_ylabel(label)
axes[0,0].legend(fontsize=8)
fig.savefig(folder/"load-and-tilt.png",dpi=150)
