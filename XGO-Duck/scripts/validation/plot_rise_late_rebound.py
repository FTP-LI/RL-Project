from pathlib import Path
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-late-rebound'
with np.load(out/'aligned.npz') as z:x=dict(z)
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,2,figsize=(10.5,5.8),layout='constrained')
t=np.arange(-10,66)
for i,(label,c,ls) in enumerate([('677 / tilt check','#b0401d','-'),('677 / earlier pass','#2457a3','--'),('439 / tilt check','#008370',':')]):
    for a,values in zip(axes.flat,[x['target'][i,:,1],x['q'][i,:,3],x['rate'][i,:,2],np.linalg.norm(x['rate'][i],axis=1)]):
        a.plot(t,values,color=c,ls=ls,label=label,lw=1.65)
for i,(ax,title) in enumerate(zip(axes.flat,['Left hip roll target','Left knee position','Body angular velocity, z','Body angular speed'])):
    ax.set(title=title,xlim=(10,55),ylabel='rad' if i<2 else 'rad/s')
    ax.axvline(24,color='#909090',ls=':',lw=1)
    ax.axvspan(46,47,color='#c2b492',alpha=.4)
    if i>=2:ax.set_xlabel('Steps from standing handoff')
    ax.grid(axis='y',alpha=.23)
axes[1,1].axhline(1,color='k',lw=1,ls=':')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
fig.savefig(out/'rebound.png',dpi=128)
