"""Compare physically measured orientation and support in both training examples."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from kernel import apply_figure_style

parser=argparse.ArgumentParser()
parser.add_argument("--standing-ankle",action="store_true")
parser.add_argument("--first-supported",action="store_true")
args=parser.parse_args();ankle=args.standing_ankle;first=args.first_supported
folder=Path(__file__).resolve().parents[2]/"records/reports"/("getup-training-first-supported" if first else "getup-training-standing-ankle" if ankle else "getup-measured-path-integral")
arms=("two-first","two-repeat","first-supported") if first else ("existing-first","existing-repeat","standing-ankle") if ankle else ("no-integral-first","no-integral-repeat","leg-integral")
data=np.genfromtxt(folder/"control-signals.csv",names=True,delimiter=",",dtype=None,encoding="utf8")
apply_figure_style()
fig,axes=plt.subplots(2,3,figsize=(13,6),sharex=True,sharey="row",layout="constrained")
for col,arm in enumerate(arms):
    for row,seed in enumerate((1262,1263)):
        s=data[(data["seed"]==seed)&(data["arm"]==arm)]
        ax=axes[row,col]
        for field,label,color in (("head_bw","Head","#a63926"),("left_bw","Left foot","#40668a"),("right_bw","Right foot","#168650")):
            ax.plot(s["control"],s[field],color=color,label=label,linewidth=1)
        ax.set_ylim(0,2);ax.set_xlabel("Control step")
        if not col:ax.set_ylabel(f"Seed {seed}\nGround force / body weight")
        if not row:ax.set_title(("Original A","Original B","First supported sample" if first else "Standing ankle brake" if ankle else "Leg tracking integral")[col])
        rot=ax.twinx()
        rot.plot(s["control"],s["tilt_deg"],color="#333333",linestyle=":",linewidth=1)
        rot.set_ylim(0,90)
        if col==2:rot.set_ylabel("Trunk tilt (deg), dotted")
        if not row and not col:ax.legend(fontsize=8)
fig.savefig(folder/"matched-feedback.png",dpi=145)
