"""Show the observed sequence, with independent axes for command, support and motion."""
from pathlib import Path
import csv
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-entry-wait'
with (out/'loads.csv').open() as f:z=[r for r in csv.DictReader(f) if r['role']=='entry-wait' and r['world']=='677' and 379<=int(r['k'])<=410]
def val(key):return np.array([float(v[key]) for v in z])
t=val('k')
assert t[val('right_bw')<.1].tolist()==[394,395]
assert t[val('body_speed')>1].tolist()==list(range(392,403))
apply_figure_style(sizes=(11,10,9))
fig,a=plt.subplots(3,1,figsize=(9,6.7),sharex=True,layout='constrained')
for ax,lines,title,unit in [
        (a[0],[('hip_request','Policy request','#2457a3'),('hip_target','Sent target','#b0401d'),('hip_position','Measured angle','#007863')],'Left hip roll','Angle (rad)'),
        (a[1],[('left_bw','Left foot','#2457a3'),('right_bw','Right foot','#b0401d')],'Foot support','Body weight'),
        (a[2],[('body_speed','Angular speed','#6b3297'),('body_z','Z component','#007863')],'Trunk rotation','Speed (rad/s)')]:
    for key,label,color in lines:ax.plot(t,val(key),marker='.',ms=5,lw=1.45,color=color,label=label)
    ax.set(title=title,ylabel=unit,xlim=(379,410))
    ax.axvspan(393.5,395.5,color='#e9c09d',alpha=.4)
    ax.axvline(401,color='#414759',ls='--',lw=1)
    ax.grid(axis='y',alpha=.21)
    ax.legend(loc='upper left',fontsize=8,ncol=3,frameon=False)
a[0].set_ylim(-.29,.5)
a[1].set_ylim(-.05,1.34)
a[1].axhline(.1,color='#666666',ls=':',lw=1)
a[2].set_ylim(-3.7,4.9)
a[2].axhline(1,color='#666666',ls=':',lw=1)
a[2].set_xticks([379,382,385,388,390,392,394,396,398,401,403,406,410])
a[2].set_xlabel('Control step')
fig.savefig(out/'onset.png',dpi=130)
