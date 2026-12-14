"""Plot measured loads, collision mesh distance and yaw moments at 4 ms."""
from pathlib import Path
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-yaw-impulse'
with (out/'substeps.csv').open() as h:rows=list(csv.DictReader(h))
fig,axes=plt.subplots(2,2,figsize=(11,6),layout='constrained')
for ax,(key,label,a,b) in zip(axes.flat,[
    ('right_Fz','Right foot load (N)',108,148),('right_min_x_mm','Right foot, min. X from COM (mm)',152,192),
    ('right_gap_um','Lowest mesh point (µm)',108,148),('net_Nm','Net yaw moment (mN m)',152,192)]):
    for role,color,ls,marker in [('wait-a','#005b68','-','o'),('wait-b','#d78300','--','x'),('limit','#943682','-','^')]:
        xs,ys=zip(*[(float(x['ms']),float(x[key])) for x in rows if x['role']==role and a<=int(x['ms'])<=b])
        ax.plot(xs,np.array(ys)*(1000 if key=='net_Nm' else 1),color=color,label=role,ls=ls,marker=marker,ms=5)
    ax.axvspan(120 if a<120 else 160,140 if a<120 else 180,color='#f0bf62',alpha=.14)
    if key!='right_min_x_mm':ax.axhline(0,color='#303030',lw=.8)
    ax.grid(axis='y',alpha=.18)
    ax.set_xticks(xs)
    ax.set_title(label,loc='left')
    ax.spines[['top','right']].set_visible(False)
for ax in axes[1]:ax.set_xlabel('Time from control step 388 (ms)')
axes[0,0].legend(frameon=False,ncol=3,fontsize=9,loc='upper left')
fig.savefig(out/'contact.png',dpi=125)
