"""Show the per-pair angular-rate peak and the tilt at transition without pooling roles."""
from pathlib import Path
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
out=Path(__file__).resolve().parents[2]/'records/reports/rise-hold-alignment'
with np.load(out/'excerpt.npz') as z:x=dict(z)
vel=x['angular_velocity']
tilt=np.degrees(np.arccos((1-2*(x['qpos'][...,4:6].astype(float)**2).sum(-1)).clip(-1,1)))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(2,3,figsize=(10.2,5.5),layout='constrained')
for j,w in enumerate([297,439,677]):
    top,bot=axes[:,j]
    for i,c in enumerate(['#435997','#b15b23','#8860a5']):
        m=2*i
        d=np.abs(vel[m,:125,j]-vel[m+1,:125,j]).max(1)
        top.plot(np.arange(176,301),d,color=c,lw=1.05,label=['Foot clearance','Lower gain','Memory'][i])
        top.scatter(d.argmax()+176,d.max(),s=14,color=c)
    top.set(title=f'World {w}',xlabel='Control step',ylim=(-.018,.70))
    for u in range(6):
        t=int(x['entry'][u,j])-176
        ok=bool(x['complete'][u,j])
        bot.plot(np.arange(-3,13),tilt[u,t-3:t+13,j],color='#00816a' if ok else '#be5729',
                 lw=2 if ok else 1.1,ls='-' if ok else '--',label='Passed' if ok else 'Missed')
    bot.axhline(15,color='#222932',lw=.9,ls=':')
    bot.axvline(0,color='#818990',lw=.8)
    bot.set(xlabel='Steps from standing handoff',ylim=(5,17.5),xticks=[-3,0,3,6,9,12])
    for ax in (top,bot):ax.grid(axis='y',alpha=.2)
axes[0,0].set_ylabel('Pair difference (rad/s)')
axes[1,0].set_ylabel('Tilt (deg)')
legend={}
for ax in axes[:,0]:
    lines,labels=ax.get_legend_handles_labels()
    legend.update(zip(labels,lines))
fig.legend(legend.values(),legend.keys(),loc='outside lower center',ncol=5)
fig.savefig(out/'alignment.png',dpi=130)
