"""Compare tilt, speed and hold score in the original coordinate system."""
import csv,json
from pathlib import Path
import numpy as np
from plot_roll_neck_ablation import apply_figure_style,plt
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-entry-wait'
with (out/'motion.csv').open() as f:motion=list(csv.DictReader(f))
with (out/'handoff.csv').open() as f:entry=list(csv.DictReader(f))
with np.load(out/'conditions.npz') as z:bad=z['flags'];names=z['arms']
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(3,3,figsize=(11.4,6.6),height_ratios=[3,3,1.65],layout='constrained')
for j,w in enumerate([297,439,677]):
    angle,speed,score=axes[:,j]
    for i,(arm,label,col,style) in enumerate(zip(names,['Original A','Original B','Wait 80 ms'],['#3b5baa','#ca5b21','#007665'],['-','--','-'])):
        rows=[r for r in motion if int(r['world'])==w and r['role']==arm]
        assert [int(r['k']) for r in rows]==list(range(176,551))
        t=next((r['entry'] for r in entry if int(r['world'])==w and r['role']==arm),None)
        k=np.arange(176,551)
        y=np.array([float(r['tilt_deg']) for r in rows])
        if t:
            t=int(t)
            angle.scatter(t,y[t-176],color=col,marker=['o','s','^'][i],s=26,zorder=5)
        angle.plot(k,y,label=label,color=col,ls=style,lw=1.35)
        speed.plot(k,[float(r['speed_rad_s']) for r in rows],color=col,ls=style,lw=1.05)
        flags=bad[i,-150:,w]
        h=2-i
        score.barh(h,150,left=401,color='#d1eade',height=.7)
        if np.any(flags):
            score.barh(np.full(int((flags!=0).sum()),h),1,left=np.arange(401,551)[flags!=0],color='#b14123',height=.7)
        score.text(555,h,str(int((flags==0).sum())),fontsize=9,va='center')
    angle.set(title=f'World {w}',xlim=(335,400),xticks=[340,360,380,400])
    angle.axhline(15,ls=':',color='k',lw=1)
    speed.set(xlim=(375,450),xticks=[380,400,420,440])
    speed.axhline(1,ls=':',color='k',lw=1)
    speed.axvline(401,ls='--',color='grey',lw=.9)
    score.set(xlim=(401,575),xticks=[401,450,500,550],yticks=[0,1,2],yticklabels=['Wait','B','A'],xlabel='Control step')
    for a in [angle,speed]:a.grid(axis='y',alpha=.2)
axes[0,0].set_ylabel('Tilt (deg)')
axes[1,0].set_ylabel('Angular speed (rad/s)')
axes[2,0].set_ylabel('Hold')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
fig.savefig(out/'hold.png',dpi=128)
