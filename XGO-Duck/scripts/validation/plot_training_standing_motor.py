"""Plot the recorded left knee signals for the two independent training starts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from kernel import apply_figure_style

folder=Path(__file__).resolve().parents[2]/"records/reports/getup-training-standing-motor"
data=np.genfromtxt(folder/"left-knee-samples.csv",delimiter=",",names=True,dtype=None,encoding="utf8")
apply_figure_style()
fig, axes=plt.subplots(2,2,sharex=True,sharey="row",layout="constrained",figsize=(9,5.8))
for col,seed in enumerate((1262,1263)):
    r=data[(data["seed"]==seed)&(data["arm"]=="trained-first")]
    for ax in axes[:,col]: ax.axvspan(100,120,color="#e7ecf1")
    for field,label,color in (("requested_rad","Policy request","#b75a17"),("delivered_rad","Sent target","#31587b"),("measured_rad","Measured knee","#24704b")):
        axes[0,col].plot(r["elapsed_ms"],r[field],label=label,color=color)
    for field,label,color in (("actuator_nm","Motor","#31587b"),("constraint_nm","Constraint","#b75a17")):
        axes[1,col].plot(r["elapsed_ms"],r[field],label=label,color=color)
    axes[0,col].set_title(f"Training seed {seed}")
    axes[1,col].set_xlabel("Time after handoff (ms)")
axes[0,0].set_ylabel("Left knee angle (rad)")
axes[1,0].set_ylabel("Joint torque (N m)")
for ax in axes[:,0]:ax.legend(fontsize=8)
fig.savefig(folder/"left-knee-response.png",dpi=150)
